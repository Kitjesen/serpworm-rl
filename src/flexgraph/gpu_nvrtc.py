"""Universal Topology-Driven CUDA C++ Codegen -> NVRTC GPU Physics Solver (`backend='gpu_nvrtc'`).

Compiles ANY ``RigidFlexGraph`` + ``ComposableSDFWorld`` into a specialized, disk-cached
1-thread-per-env SoA CUDA C++ kernel via ``serpworm.physics.rom_nvrtc.NvrtcModule``
(zero ``nvcc``, native ``sm_120`` / Blackwell CUBIN execution on PyTorch's active CUDA stream).

Supports:
  * Generic rigid bodies (free + fixed, world-fixed or R I R^T rotated inertia + COM gyro)
  * Generic corotational Euler-Bernoulli, Timoshenko, and DER beams (E >= 1, clamped-clamped,
    fixed-base, free cantilever) via O(1)-register sequential 6x6 Block-Thomas Schur elimination
    + packed Cholesky rigid Schur solve + parallel back-substitution
  * Generic ``CondensedBundleRom`` static-condensation bundles with cubic stiffening & bow contact
  * Multi-waypoint tendons (crank, legacy_wrap, capstan, linear) with Capstan friction & torque derating
  * All 7 joint types (stop_gap, cable_spring, spherical, weld, prismatic, revolute, connector_revolute)
    with optional implicit 12x12 Schur coupling, limits, deadband, and static friction
  * Unified ``AnisotropicPatchContact`` (ratchet_wheel + T_0 needle clutch, anisotropic_scale,
    isotropic_pad) with Kelvin OR Hunt-Crossley + Bekker elasto-plastic rutting + pivot damping
  * Beam interior-node implicit SDF contact + Py-DiSMech C2 smooth barrier self-contact
  * Full ``ComposableSDFWorld`` codegen (HeightField, SplineTube, Box, Sphere, Capsule, Cylinder,
    VoxelGrid, Union, SmoothUnion, Difference, Intersection)
  * Persistent SoA GPU state with zero-copy PyTorch tensor views exposing the exact ``GraphSchurSolver`` API
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from typing import Any

import torch

from flexgraph.contact import CONTACT_MODE_MAP, ContactState
from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import (
    beam_local_matrices,
    compute_section_properties,
    midpoint_frame,
    quat_conj,
    quat_log,
    quat_mul,
    quat_rotate,
    quat_to_mat,
    skew,
    stable_logq,
)
from flexgraph.sdf_world import (
    BoxObstacleSDF,
    CapsuleSDF,
    ComposableSDFWorld,
    CylinderSDF,
    DifferenceSDF,
    GridHeightFieldSDF,
    HeightFieldSDF,
    IntersectionSDF,
    SDFPrimitive,
    SmoothUnionSDF,
    SphereSDF,
    SplineTubeSDF,
    UnionSDF,
    VoxelGridSDF,
)
from flexgraph.shared_kernels import load_common_cuh
from flexgraph.solver import CondensedBundleRom, _apply_timoshenko_shear
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'FlexGraphGpuSolver',
    'is_gpu_nvrtc_available',
]

_MODULE_CACHE: dict[tuple[str, int], NvrtcModule] = {}

# Exact 26-entry symmetric sparse layout of 12x12 Euler-Bernoulli / Timoshenko local matrices
_SPARSE26_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
    (0, 6), (1, 7), (2, 8), (3, 9), (4, 10), (5, 11),
    (6, 6), (7, 7), (8, 8), (9, 9), (10, 10), (11, 11),
    (1, 5), (2, 4),
    (1, 11), (2, 10),
    (5, 7), (4, 8),
    (7, 11), (8, 10),
)

_TENDON_MODE_MAP = {'crank': 0, 'legacy_wrap': 1, 'capstan': 2, 'linear': 3}
_JOINT_TYPE_MAP = {
    'stop_gap': 0,
    'cable_spring': 1,
    'spherical': 2,
    'weld': 3,
    'prismatic': 4,
    'revolute': 5,
    'connector_revolute': 5,
}


def is_gpu_nvrtc_available() -> bool:
    """Return True when a CUDA GPU and bundled NVRTC driver runtime are available."""
    return bool(is_nvrtc_available())


def _load_common_cuh() -> str:
    return load_common_cuh()


def _pack_sparse26(mat12: torch.Tensor) -> list[float]:
    return [float(mat12[r, c].item()) for r, c in _SPARSE26_PAIRS]


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


_GRID_HFIELD_DEVICE_CUH = """
#if FG_USE_FP64
#define _ghf_floor(x) floor(x)
#else
#define _ghf_floor(x) floorf(x)
#endif

__device__ __forceinline__ real_t _ghf_at(const real_t* h, int nx, int ny, int ix, int iy) {
    int cx = (ix < 0) ? 0 : ((ix >= nx) ? (nx - 1) : ix);
    int cy = (iy < 0) ? 0 : ((iy >= ny) ? (ny - 1) : iy);
    return __ldg(h + (cx * ny + cy));
}

__device__ __forceinline__ void _ghf_cr_w(real_t t, real_t w[4], real_t dw[4]) {
    real_t t2 = t * t;
    real_t t3 = t2 * t;
    w[0] = R(-0.5) * t + t2 - R(0.5) * t3;
    w[1] = R(1.0) - R(2.5) * t2 + R(1.5) * t3;
    w[2] = R(0.5) * t + R(2.0) * t2 - R(1.5) * t3;
    w[3] = R(-0.5) * t2 + R(0.5) * t3;
    dw[0] = R(-0.5) + R(2.0) * t - R(1.5) * t2;
    dw[1] = R(-5.0) * t + R(4.5) * t2;
    dw[2] = R(0.5) + R(4.0) * t - R(4.5) * t2;
    dw[3] = R(-1.0) * t + R(1.5) * t2;
}

__device__ __forceinline__ SdfHit sdf_grid_hfield(
    real_t px, real_t py, real_t pz,
    const real_t* h, const real_t* mat_grid, int nx, int ny,
    real_t x0, real_t x1, real_t y0, real_t y1, real_t z_off,
    int is_bicubic, int has_mats, int default_mat_id
) {
    real_t span_x = r_max(x1 - x0, R(1e-12));
    real_t span_y = r_max(y1 - y0, R(1e-12));
    real_t dx = span_x / (real_t)(nx - 1);
    real_t dy = span_y / (real_t)(ny - 1);
    bool in_x = (px >= x0 && px <= x1);
    bool in_y = (py >= y0 && py <= y1);
    real_t fx = r_clamp((px - x0) / span_x, R(0.0), R(1.0)) * (real_t)(nx - 1);
    real_t fy = r_clamp((py - y0) / span_y, R(0.0), R(1.0)) * (real_t)(ny - 1);
    int ix = (int)_ghf_floor(fx);
    if (ix > nx - 2) ix = nx - 2;
    if (ix < 0) ix = 0;
    int iy = (int)_ghf_floor(fy);
    if (iy > ny - 2) iy = ny - 2;
    if (iy < 0) iy = 0;
    real_t tx = fx - (real_t)ix;
    real_t ty = fy - (real_t)iy;
    real_t zh = R(0.0), hx = R(0.0), hy = R(0.0);
    if (is_bicubic == 0) {
        real_t h00 = _ghf_at(h, nx, ny, ix, iy);
        real_t h10 = _ghf_at(h, nx, ny, ix + 1, iy);
        real_t h01 = _ghf_at(h, nx, ny, ix, iy + 1);
        real_t h11 = _ghf_at(h, nx, ny, ix + 1, iy + 1);
        zh = (R(1.0) - tx) * (R(1.0) - ty) * h00
           + tx * (R(1.0) - ty) * h10
           + (R(1.0) - tx) * ty * h01
           + tx * ty * h11;
        hx = ((R(1.0) - ty) * (h10 - h00) + ty * (h11 - h01)) / dx;
        hy = ((R(1.0) - tx) * (h01 - h00) + tx * (h11 - h10)) / dy;
    } else {
        real_t wx[4], dwx[4], wy[4], dwy[4];
        _ghf_cr_w(tx, wx, dwx);
        _ghf_cr_w(ty, wy, dwy);
        real_t hx_raw = R(0.0), hy_raw = R(0.0);
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                real_t hab = _ghf_at(h, nx, ny, ix + a - 1, iy + b - 1);
                zh += (wx[a] * wy[b]) * hab;
                hx_raw += (dwx[a] * wy[b]) * hab;
                hy_raw += (wx[a] * dwy[b]) * hab;
            }
        }
        hx = hx_raw / dx;
        hy = hy_raw / dy;
    }
    if (!in_x) hx = R(0.0);
    if (!in_y) hy = R(0.0);
    real_t inv_n = R(1.0) / r_sqrt(R(1.0) + hx * hx + hy * hy);
    SdfHit res;
    res.phi = (pz - (z_off + zh)) * inv_n;
    res.normal[0] = -hx * inv_n;
    res.normal[1] = -hy * inv_n;
    res.normal[2] = inv_n;
    real_t inv_tx = R(1.0) / r_sqrt(R(1.0) + hx * hx);
    res.tangent[0] = inv_tx;
    res.tangent[1] = R(0.0);
    res.tangent[2] = hx * inv_tx;
    res.arc_s = px;
    if (has_mats != 0 && mat_grid != nullptr) {
        int jmx = (int)_ghf_floor(fx + R(0.5));
        if (jmx < 0) jmx = 0;
        if (jmx >= nx) jmx = nx - 1;
        int jmy = (int)_ghf_floor(fy + R(0.5));
        if (jmy < 0) jmy = 0;
        if (jmy >= ny) jmy = ny - 1;
        res.mat_id = (int)(mat_grid[jmx * ny + jmy] + R(0.5));
    } else {
        res.mat_id = default_mat_id;
    }
    return res;
}
"""


def _encode_grid_hfield(cg: Any, prim: GridHeightFieldSDF) -> tuple[int, int, int, int, int, int, int]:
    """Pack a GridHeightFieldSDF into constant float buffer ``cg`` and return metadata."""
    h = prim.heights.detach().cpu()
    nx, ny = int(h.shape[0]), int(h.shape[1])
    x0, x1 = prim.x_range
    y0, y1 = prim.y_range
    meta_off = cg._alloc([x0, x1, y0, y1, prim.z_offset])
    h_off = cg._alloc(h.reshape(-1).tolist())
    is_bicubic = 1 if prim.interpolation == 'bicubic' else 0
    has_mats = 1 if prim.mat_ids is not None else 0
    m_off = cg._alloc(prim.mat_ids.detach().cpu().reshape(-1).tolist()) if prim.mat_ids is not None else 0
    return meta_off, h_off, m_off, nx, ny, is_bicubic, has_mats


# ---------------------------------------------------------------------------
# ComposableSDFWorld -> Specialized CUDA C++ Device Function Codegen
# ---------------------------------------------------------------------------
class _SdfCodegen:
    """Emit specialized CUDA C++ device code for any ``ComposableSDFWorld`` primitive tree."""

    def __init__(self) -> None:
        self.buf: list[float] = []
        self.tmp_id: int = 0
        self.has_voxel: bool = False
        self.has_grid_hfield: bool = False

    def _alloc(self, vals: list[float]) -> int:
        off = len(self.buf)
        self.buf.extend(float(v) for v in vals)
        return off

    def _next_var(self) -> str:
        self.tmp_id += 1
        return f'sdf_h{self.tmp_id}'

    def _emit_prim(self, prim: SDFPrimitive, lines: list[str]) -> str:
        v = self._next_var()
        if isinstance(prim, HeightFieldSDF):
            off = self._alloc([
                prim.slope_x, prim.slope_y, prim.wave_amp_m,
                prim.wave_kx, prim.wave_ky, prim.z_offset_m,
            ])
            lines.append(
                f'    SdfHit {v} = sdf_heightfield(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)});'
            )
            return v
        if isinstance(prim, BoxObstacleSDF):
            c = prim.center.detach().cpu().tolist()
            b = prim.half_extents.detach().cpu().tolist()
            off = self._alloc([c[0], c[1], c[2], b[0], b[1], b[2]])
            lines.append(
                f'    SdfHit {v} = sdf_box(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)});'
            )
            return v
        if isinstance(prim, SphereSDF):
            c = prim.center.detach().cpu().tolist()
            off = self._alloc([c[0], c[1], c[2], prim.radius_m])
            intr = 'true' if prim.interior else 'false'
            lines.append(
                f'    SdfHit {v} = sdf_sphere(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], {int(prim.mat_id)}, {intr});'
            )
            return v
        if isinstance(prim, CapsuleSDF):
            a = prim.a.detach().cpu().tolist()
            ab = prim.ab.detach().cpu().tolist()
            td = prim.tan_dir.detach().cpu().tolist()
            off = self._alloc([
                a[0], a[1], a[2], ab[0], ab[1], ab[2],
                prim.ab_len2, prim.seg_len, td[0], td[1], td[2], prim.radius_m,
            ])
            lines.append(
                f'    SdfHit {v} = sdf_capsule(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], sb[{off+8}], sb[{off+9}], sb[{off+10}], sb[{off+11}], {int(prim.mat_id)});'
            )
            return v
        if isinstance(prim, CylinderSDF):
            c = prim.center.detach().cpu().tolist()
            ax = prim.axis.detach().cpu().tolist()
            off = self._alloc([c[0], c[1], c[2], ax[0], ax[1], ax[2], prim.radius_m, prim.half_height_m])
            lines.append(
                f'    SdfHit {v} = sdf_cylinder(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], {int(prim.mat_id)});'
            )
            return v
        if isinstance(prim, SplineTubeSDF):
            K = int(prim._seg_a.shape[0])
            seg_a = prim._seg_a.detach().cpu().tolist()
            seg_ab = prim._seg_ab.detach().cpu().tolist()
            seg_l2 = prim._seg_len2.detach().cpu().tolist()
            seg_tan = prim._seg_tan.detach().cpu().tolist()
            arc = prim._arc.detach().cpu().tolist()
            rad = prim._r.detach().cpu().tolist()
            meta_off = self._alloc([prim._total_len, prim.funnel_len_m, prim.funnel_flare_m])
            seg_flat: list[float] = []
            for k in range(K):
                seg_flat.extend([
                    seg_a[k][0], seg_a[k][1], seg_a[k][2],
                    seg_ab[k][0], seg_ab[k][1], seg_ab[k][2],
                    seg_l2[k],
                    seg_tan[k][0], seg_tan[k][1], seg_tan[k][2],
                    arc[k], arc[k + 1], rad[k], rad[k + 1],
                ])
            seg_off = self._alloc(seg_flat)
            awo = 'true' if prim.active_window_only else 'false'
            lines.append(
                f'    SdfHit {v} = sdf_spline_tube(px, py, pz, sb + {seg_off}, {K}, '
                f'sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], {int(prim.mat_id)}, {awo});'
            )
            return v
        if isinstance(prim, GridHeightFieldSDF):
            self.has_grid_hfield = True
            meta_off, h_off, m_off, nx, ny, is_bicubic, has_mats = _encode_grid_hfield(self, prim)
            m_ptr = f'sb + {m_off}' if has_mats else 'nullptr'
            lines.append(
                f'    SdfHit {v} = sdf_grid_hfield(px, py, pz, sb + {h_off}, {m_ptr}, {nx}, {ny}, '
                f'sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], sb[{meta_off+3}], sb[{meta_off+4}], '
                f'{is_bicubic}, {has_mats}, {int(prim.mat_id)});'
            )
            return v
        if isinstance(prim, VoxelGridSDF):
            self.has_voxel = True
            grid = prim._grid.detach().cpu()
            nx, ny, nz = int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2])
            bmin = prim._bmin.detach().cpu().tolist()
            bmax = prim._bmax.detach().cpu().tolist()
            meta_off = self._alloc([bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]])
            grid_off = self._alloc(grid.reshape(-1).tolist())
            lines.append(
                f'    SdfHit {v} = sdf_voxel_grid(px, py, pz, sb + {grid_off}, {nx}, {ny}, {nz}, '
                f'sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], '
                f'sb[{meta_off+3}], sb[{meta_off+4}], sb[{meta_off+5}], {int(prim.mat_id)});'
            )
            return v
        if isinstance(prim, UnionSDF):
            cur = self._emit_prim(prim.primitives[0], lines)
            for child in prim.primitives[1:]:
                nxt = self._emit_prim(child, lines)
                lines.append(f'    {cur} = sdf_union({cur}, {nxt});')
            return cur
        if isinstance(prim, SmoothUnionSDF):
            va = self._emit_prim(prim.prim_a, lines)
            vb = self._emit_prim(prim.prim_b, lines)
            k_off = self._alloc([prim.k])
            lines.append(f'    SdfHit {v} = sdf_smooth_union({va}, {vb}, sb[{k_off}]);')
            return v
        if isinstance(prim, DifferenceSDF):
            va = self._emit_prim(prim.base, lines)
            vb = self._emit_prim(prim.cut, lines)
            lines.append(f'    SdfHit {v} = sdf_difference({va}, {vb});')
            return v
        if isinstance(prim, IntersectionSDF):
            va = self._emit_prim(prim.prim_a, lines)
            vb = self._emit_prim(prim.prim_b, lines)
            lines.append(f'    SdfHit {v} = sdf_intersection({va}, {vb});')
            return v
        raise ValueError(f'Unsupported SDFPrimitive in FlexGraphGpuSolver: {type(prim).__name__}')

    def emit(self, world: ComposableSDFWorld) -> tuple[str, list[float]]:
        lines: list[str] = []
        if not world.primitives:
            lines.append('    return sdf_empty(px, py, pz);')
        else:
            cur = self._emit_prim(world.primitives[0], lines)
            for prim in world.primitives[1:]:
                nxt = self._emit_prim(prim, lines)
                lines.append(f'    {cur} = sdf_union({cur}, {nxt});')
            lines.append(f'    return {cur};')

        voxel_helper = ''
        if self.has_voxel:
            voxel_helper = """
__device__ __forceinline__ real_t _vox_sample(
    real_t px, real_t py, real_t pz,
    const real_t* g, int nx, int ny, int nz,
    real_t bx0, real_t by0, real_t bz0, real_t bx1, real_t by1, real_t bz1
) {
    real_t fx = r_clamp((px - bx0) / r_max(bx1 - bx0, EPS_SAFE), R(0.0), R(1.0)) * (real_t)(nx - 1);
    real_t fy = r_clamp((py - by0) / r_max(by1 - by0, EPS_SAFE), R(0.0), R(1.0)) * (real_t)(ny - 1);
    real_t fz = r_clamp((pz - bz0) / r_max(bz1 - bz0, EPS_SAFE), R(0.0), R(1.0)) * (real_t)(nz - 1);
    int x0 = (int)fx, y0 = (int)fy, z0 = (int)fz;
    int x1 = (x0 + 1 < nx) ? (x0 + 1) : (nx - 1);
    int y1 = (y0 + 1 < ny) ? (y0 + 1) : (ny - 1);
    int z1 = (z0 + 1 < nz) ? (z0 + 1) : (nz - 1);
    real_t tx = fx - (real_t)x0, ty = fy - (real_t)y0, tz = fz - (real_t)z0;
    auto at = [&](int ix, int iy, int iz) -> real_t { return g[(ix * ny + iy) * nz + iz]; };
    real_t c00 = at(x0,y0,z0)*(R(1.0)-tz) + at(x0,y0,z1)*tz;
    real_t c01 = at(x0,y1,z0)*(R(1.0)-tz) + at(x0,y1,z1)*tz;
    real_t c10 = at(x1,y0,z0)*(R(1.0)-tz) + at(x1,y0,z1)*tz;
    real_t c11 = at(x1,y1,z0)*(R(1.0)-tz) + at(x1,y1,z1)*tz;
    real_t c0 = c00*(R(1.0)-ty) + c01*ty;
    real_t c1 = c10*(R(1.0)-ty) + c11*ty;
    return c0*(R(1.0)-tx) + c1*tx;
}

__device__ __forceinline__ SdfHit sdf_voxel_grid(
    real_t px, real_t py, real_t pz,
    const real_t* g, int nx, int ny, int nz,
    real_t bx0, real_t by0, real_t bz0, real_t bx1, real_t by1, real_t bz1, int mat_id
) {
    SdfHit h;
    h.phi = _vox_sample(px, py, pz, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1);
    const real_t eps = R(1e-4);
    real_t gx = (_vox_sample(px + eps, py, pz, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1)
               - _vox_sample(px - eps, py, pz, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1)) / (R(2.0) * eps);
    real_t gy = (_vox_sample(px, py + eps, pz, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1)
               - _vox_sample(px, py - eps, pz, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1)) / (R(2.0) * eps);
    real_t gz = (_vox_sample(px, py, pz + eps, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1)
               - _vox_sample(px, py, pz - eps, g, nx, ny, nz, bx0, by0, bz0, bx1, by1, bz1)) / (R(2.0) * eps);
    real_t gr[3] = {gx, gy, gz};
    unit3(gr, h.normal);
    h.arc_s = -px;
    h.tangent[0] = R(-1.0); h.tangent[1] = R(0.0); h.tangent[2] = R(0.0);
    h.mat_id = mat_id;
    return h;
}
"""
        ghf_helper = _GRID_HFIELD_DEVICE_CUH if self.has_grid_hfield else ''
        fn = (
            voxel_helper
            + ghf_helper
            + '\n__device__ __forceinline__ SdfHit sdf_world_query('
            + 'real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) {\n'
            + '\n'.join(lines)
            + '\n}\n'
        )
        return fn, (self.buf if self.buf else [0.0])


# ---------------------------------------------------------------------------
# Topology-Driven CUDA Kernel Generator
# ---------------------------------------------------------------------------
def _generate_cuda_source(
    *,
    use_fp64: bool,
    P: int,
    D: int,
    n_free: int,
    n_beams: int,
    n_elem_total: int,
    n_rom: int,
    n_tendons: int,
    n_tendon_groups: int,
    n_joints: int,
    n_sites: int,
    n_act: int,
    n_mats: int,
    route_pairs: bool,
    n_pairs: int,
    world_fixed_inertia: bool,
    has_body_com: bool,
    implicit_contact: bool,
    use_kelvin_normal: bool,
    enable_self_contact: bool,
    enable_body_collision: bool,
    n_bc_pairs: int,
    has_beam_contact: bool,
    jnt_mask: int,
    jnt_has_imp: bool,
    use_strain_jacobian: bool = False,
    use_geometric_stiffness: bool = False,
    project_corot_hessian_spd: bool = False,
    newton_iters: int = 1,
    sdf_code: str,
) -> str:
    n_int = D - P
    n_free_dof = 6 * n_free
    newton_iters_i = max(int(newton_iters), 1)
    schur_tri = (n_pairs * 78) if route_pairs else (n_free_dof * (n_free_dof + 1) // 2)
    use_stack_schur = (not route_pairs) and (0 < n_free_dof <= 18)

    header = f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}
#define FG_P {P}
#define FG_D {D}
#define FG_N_INT {n_int}
#define FG_N_FREE {n_free}
#define FG_N_FREE_DOF {n_free_dof}
#define FG_N_BEAMS {n_beams}
#define FG_N_ELEM_TOTAL {n_elem_total}
#define FG_N_ROM {n_rom}
#define FG_N_TENDONS {n_tendons}
#define FG_N_TENDON_GROUPS {n_tendon_groups}
#define FG_N_JOINTS {n_joints}
#define FG_JNT_MASK {jnt_mask}
#define FG_JNT_HAS_IMP {1 if jnt_has_imp else 0}
#define FG_N_SITES {n_sites}
#define FG_N_ACT {n_act}
#define FG_N_MATS {n_mats}
#define FG_ROUTE_PAIRS {1 if route_pairs else 0}
#define FG_N_PAIRS {n_pairs}
#define FG_SCHUR_TRI {max(schur_tri, 1)}
#define FG_USE_STACK_SCHUR {1 if use_stack_schur else 0}
#define FG_WORLD_FIXED_INERTIA {1 if world_fixed_inertia else 0}
#define FG_HAS_BODY_COM {1 if has_body_com else 0}
#define FG_IMPLICIT_CONTACT {1 if implicit_contact else 0}
#define FG_USE_KELVIN_NORMAL {1 if use_kelvin_normal else 0}
#define FG_ENABLE_SELF_CONTACT {1 if enable_self_contact else 0}
#define FG_ENABLE_BODY_COL {1 if enable_body_collision else 0}
#define FG_N_BC_PAIRS {n_bc_pairs}
#define FG_HAS_BEAM_CONTACT {1 if has_beam_contact else 0}
#define FG_USE_STRAIN_JAC {1 if use_strain_jacobian else 0}
#define FG_USE_KGEO {1 if use_geometric_stiffness else 0}
#define FG_PROJ_COROT_SPD {1 if project_corot_hessian_spd else 0}
#define FG_NEWTON_ITERS {newton_iters_i}
""" + _load_common_cuh() + f"""

{sdf_code}

// SoA indexing helpers (global env index `e` with batch stride `B`)
__device__ __forceinline__ real_t& x_at(real_t* x, int d, int c, int e, int B) {{
    return x[(d * 7 + c) * B + e];
}}
__device__ __forceinline__ real_t x_at_c(const real_t* x, int d, int c, int e, int B) {{
    return x[(d * 7 + c) * B + e];
}}
__device__ __forceinline__ real_t& v_at(real_t* v, int d, int c, int e, int B) {{
    return v[(d * 6 + c) * B + e];
}}
__device__ __forceinline__ real_t v_at_c(const real_t* v, int d, int c, int e, int B) {{
    return v[(d * 6 + c) * B + e];
}}
__device__ __forceinline__ real_t& rhs_at(real_t* r, int d, int c, int tid, int wsB) {{
    return r[(d * 6 + c) * wsB + tid];
}}

__device__ __forceinline__ void fg_update_x_trial_from_vk(
    int e, int B, int tid, int wsB, real_t h,
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ rest_poses,
    const real_t* __restrict__ x_soa,
    const real_t* __restrict__ ws_v_k,
    real_t* __restrict__ ws_x_trial
) {{
    for (int d = 0; d < FG_D; ++d) {{
        bool is_fixed_body = (d < FG_P) && (body_meta_i[d] != 0);
        if (is_fixed_body) {{
            #pragma unroll
            for (int c = 0; c < 7; ++c) ws_x_trial[(d * 7 + c) * wsB + tid] = rest_poses[d * 7 + c];
        }} else {{
            real_t vk[6];
            #pragma unroll
            for (int c = 0; c < 6; ++c) vk[c] = ws_v_k[(d * 6 + c) * wsB + tid];
            ws_x_trial[(d * 7 + 0) * wsB + tid] = x_at_c(x_soa, d, 0, e, B) + h * vk[0];
            ws_x_trial[(d * 7 + 1) * wsB + tid] = x_at_c(x_soa, d, 1, e, B) + h * vk[1];
            ws_x_trial[(d * 7 + 2) * wsB + tid] = x_at_c(x_soa, d, 2, e, B) + h * vk[2];
            real_t q_old[4] = {{
                x_at_c(x_soa, d, 3, e, B), x_at_c(x_soa, d, 4, e, B),
                x_at_c(x_soa, d, 5, e, B), x_at_c(x_soa, d, 6, e, B)
            }};
            real_t q_new[4];
            qexp_step(q_old, vk + 3, h, q_new);
            ws_x_trial[(d * 7 + 3) * wsB + tid] = q_new[0];
            ws_x_trial[(d * 7 + 4) * wsB + tid] = q_new[1];
            ws_x_trial[(d * 7 + 5) * wsB + tid] = q_new[2];
            ws_x_trial[(d * 7 + 6) * wsB + tid] = q_new[3];
        }}
    }}
}}

__device__ __forceinline__ void scatter_rigid_sym6(
    real_t* ws_A, int tid, int wsB, int body_id,
    const int* __restrict__ body_meta_i, const real_t B6[36]
) {{
#if FG_ROUTE_PAIRS
    if (body_meta_i[body_id] != 0) return;
    int pid = body_meta_i[2 * FG_P + FG_N_FREE + body_id];
    int slot = body_meta_i[3 * FG_P + FG_N_FREE + body_id];
    scatter_sym6_to_packed(ws_A + (pid * 78) * wsB + tid, wsB, slot * 6, B6);
#else
    int fi = body_meta_i[FG_P + body_id];
    if (fi >= 0) {{
        scatter_sym6_to_packed(ws_A + tid, wsB, fi * 6, B6);
    }}
#endif
}}

__device__ __forceinline__ void scatter_rigid_off6(
    real_t* ws_A, int tid, int wsB, int body_a, int body_b,
    const int* __restrict__ body_meta_i, const real_t Kab[36]
) {{
#if FG_ROUTE_PAIRS
    if (body_meta_i[body_a] != 0 || body_meta_i[body_b] != 0) return;
    int pid = body_meta_i[2 * FG_P + FG_N_FREE + body_a];
    int sa = body_meta_i[3 * FG_P + FG_N_FREE + body_a];
    int sb = body_meta_i[3 * FG_P + FG_N_FREE + body_b];
    scatter_off6_to_packed(ws_A + (pid * 78) * wsB + tid, wsB, sa * 6, sb * 6, Kab);
#else
    int fa = body_meta_i[FG_P + body_a];
    int fb = body_meta_i[FG_P + body_b];
    if (fa >= 0 && fb >= 0) {{
        scatter_off6_to_packed(ws_A + tid, wsB, fa * 6, fb * 6, Kab);
    }}
#endif
}}

__device__ __forceinline__ void mat6x6_mul(const real_t A[36], const real_t B[36], real_t C[36]) {{
    for (int r = 0; r < 6; ++r) {{
        for (int c = 0; c < 6; ++c) {{
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += A[r * 6 + k] * B[k * 6 + c];
            C[r * 6 + c] = s;
        }}
    }}
}}

__device__ __forceinline__ void mat6x6_trans_mul(const real_t A[36], const real_t B[36], real_t C[36]) {{
    for (int r = 0; r < 6; ++r) {{
        for (int c = 0; c < 6; ++c) {{
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += A[k * 6 + r] * B[k * 6 + c];
            C[r * 6 + c] = s;
        }}
    }}
}}

extern "C" __global__ void flexgraph_reset_kernel(
    int B,
    const uint8_t* __restrict__ mask,
    const real_t* __restrict__ rest_poses,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ v_soa,
    real_t* __restrict__ act_state_soa,
    real_t* __restrict__ act_target_soa,
    real_t* __restrict__ ten_tens_soa,
    real_t* __restrict__ jnt_torq_soa,
    real_t* __restrict__ site_norm_soa,
    real_t* __restrict__ body_col_force_soa,
    real_t* __restrict__ sc_energy,
    real_t* __restrict__ rut_soa,
    real_t* __restrict__ mem_soa,
    real_t* __restrict__ spin_soa,
    real_t* __restrict__ angle_soa,
    real_t* __restrict__ play_soa,
    uint8_t* __restrict__ failed_mask
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    if (mask != nullptr && mask[e] == 0) return;
    for (int d = 0; d < FG_D; ++d) {{
        for (int c = 0; c < 7; ++c) x_at(x_soa, d, c, e, B) = rest_poses[d * 7 + c];
        for (int c = 0; c < 6; ++c) v_at(v_soa, d, c, e, B) = R(0.0);
    }}
    for (int a = 0; a < FG_N_ACT; ++a) {{
        act_state_soa[a * B + e] = R(0.0);
        act_target_soa[a * B + e] = R(0.0);
    }}
    for (int t = 0; t < FG_N_TENDONS; ++t) ten_tens_soa[t * B + e] = R(0.0);
    for (int j = 0; j < FG_N_JOINTS; ++j) jnt_torq_soa[j * B + e] = R(0.0);
    for (int p = 0; p < FG_P; ++p) body_col_force_soa[p * B + e] = R(0.0);
    for (int m = 0; m < FG_N_SITES; ++m) {{
        site_norm_soa[m * B + e] = R(0.0);
        rut_soa[m * B + e] = R(0.0);
        mem_soa[(m * 3 + 0) * B + e] = R(0.0);
        mem_soa[(m * 3 + 1) * B + e] = R(0.0);
        mem_soa[(m * 3 + 2) * B + e] = R(0.0);
        spin_soa[m * B + e] = R(0.0);
        angle_soa[m * B + e] = R(0.0);
        play_soa[m * B + e] = R(0.0);
    }}
    sc_energy[e] = R(0.0);
    failed_mask[e] = 0;
}}

__device__ __forceinline__ real_t fg_get_x(const real_t* x_base, int x_str, int d, int c) {{
    return x_base[(d * 7 + c) * x_str];
}}
__device__ __forceinline__ real_t fg_get_v(const real_t* v_base, int v_str, int d, int c) {{
    return v_base[(d * 6 + c) * v_str];
}}

__device__ __forceinline__ void fg_eval_beam_elem(
    const real_t x0[7], const real_t x1[7],
    const real_t v0_n[6], const real_t v1_n[6],
    const real_t v0_k[6], const real_t v1_k[6],
    const real_t grav[3],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    const real_t* ef,
    real_t h, real_t baked_dt,
    real_t e_scale, real_t bm_ra, real_t bm_rb,
    real_t rhs0_out[6], real_t rhs1_out[6],
    real_t A00[36], real_t A01[36], real_t A11[36]
) {{
#if FG_USE_STRAIN_JAC || FG_USE_KGEO
    beam_elem_eval_kgeo_26(
        x0, x1, v0_n, v1_n, v0_k, v1_k, grav,
        ca, has_ca, cb, has_cb,
        ef[0], ef + 1, ef + 13, ef + 39,
        h, e_scale, bm_ra, bm_rb,
        (FG_USE_KGEO != 0), (FG_PROJ_COROT_SPD != 0),
        rhs0_out, rhs1_out, A00, A01, A11
    );
#else
    beam_elem_eval_26(
        x0, x1, v0_n, v1_n, grav,
        ca, has_ca, cb, has_cb,
        ef[0], ef + 1, ef + 13, ef + 39, ef + 65,
        h, baked_dt, e_scale, bm_ra, bm_rb,
        rhs0_out, rhs1_out, A00, A01, A11
    );
#if FG_NEWTON_ITERS > 1
    beam_elem_legacy_vk_residual_26(
        x0, x1, v0_k, v1_k,
        ca, has_ca, cb, has_cb,
        ef[0], ef + 13, ef + 39,
        h, e_scale, bm_ra, bm_rb,
        rhs0_out, rhs1_out
    );
#endif
#endif
}}

#if FG_N_TENDON_GROUPS > 0
__device__ __noinline__ void fg_eval_tendons(
    int e, int B, int tid, int wsB, real_t h,
    const real_t* x_base, int x_str,
    const real_t* v_base, int v_str,
    const int* __restrict__ ten_grp_i,
    const real_t* __restrict__ ten_grp_f,
    const int* __restrict__ ten_meta_i,
    const real_t* __restrict__ ten_meta_f,
    const int* __restrict__ ten_wp_b,
    const real_t* __restrict__ ten_wp_l,
    const real_t* __restrict__ ten_stiff_scale,
    const real_t* __restrict__ ten_slack_delta,
    real_t* __restrict__ act_state_soa,
    const real_t* __restrict__ act_target_soa,
    real_t* __restrict__ ten_tens_soa,
    real_t* __restrict__ ws_rhs,
    real_t* __restrict__ ws_ten_sv,
    bool eval_servo,
    bool add_rhs,
    bool commit_state
) {{
    for (int g = 0; g < FG_N_TENDON_GROUPS; ++g) {{
        const int* gi = ten_grp_i + g * 4;
        const real_t* gf = ten_grp_f + g * 8;
        int act_id = gi[0];
        int dmode = gi[1];
        int tid_start = gi[2];
        int tid_count = gi[3];
        real_t r = gf[0], gd = gf[1], exp_cap = gf[3];
        real_t spd_lim = gf[4], db = gf[5], tlim = gf[6], alpha_w = gf[7];

        real_t sv_new = R(0.0);
        real_t pull_frac = R(0.0);
        if (eval_servo) {{
            real_t sv = act_state_soa[act_id * B + e];
            real_t tgt = act_target_soa[act_id * B + e];
            real_t ten_sum = R(0.0);
            for (int k = 0; k < tid_count; ++k) {{
                int orig_tid = ten_meta_i[(tid_start + k) * 3 + 2];
                ten_sum += ten_tens_soa[orig_tid * B + e];
            }}
            real_t load = R(0.0);
            if (dmode == 0 || dmode == 1) {{
                real_t chord = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv), R(1e-18)));
                real_t lever = (dmode == 0)
                                   ? r_min(r * gd * r_abs(r_sin(sv)) / chord, r)
                                   : ((sv <= alpha_w) ? (r * gd * r_sin(sv) / chord) : r);
                load = ten_sum * lever * exp_cap;
            }} else if (dmode == 2) {{
                load = ten_sum * r * exp_cap;
            }} else {{
                load = ten_sum * R(0.01) * exp_cap;
            }}

            real_t s_max = spd_lim * h;
            real_t raw_err = tgt - sv;
            real_t eff_err = r_sign(raw_err) * r_max(r_abs(raw_err) - db, R(0.0));
            real_t inc = r_clamp(eff_err, -s_max, s_max);
            if (inc > R(0.0)) {{
                inc *= r_clamp(R(1.0) - load / r_max(tlim, R(1e-9)), R(0.0), R(1.0));
            }}
            real_t sv_vel = inc / h;
            sv_new = sv + inc;
            pull_frac = r_tanh(r_max(sv_vel, R(0.0)) / R(0.35));
            if (ws_ten_sv != nullptr) {{
                ws_ten_sv[(g * 2 + 0) * wsB + tid] = sv_new;
                ws_ten_sv[(g * 2 + 1) * wsB + tid] = pull_frac;
            }}
        }} else {{
            sv_new = ws_ten_sv[(g * 2 + 0) * wsB + tid];
            pull_frac = ws_ten_sv[(g * 2 + 1) * wsB + tid];
        }}
        if (commit_state) {{
            act_state_soa[act_id * B + e] = sv_new;
        }}

        real_t takeup = R(0.0);
        if (dmode == 0) {{
            real_t chord2 = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv_new), R(1e-18)));
            takeup = chord2 - (gd - r);
        }} else if (dmode == 1) {{
            real_t chord2 = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv_new), R(1e-18)));
            real_t base = (sv_new <= alpha_w)
                              ? chord2
                              : (r_sqrt(r_max(gd * gd - r * r, R(0.0))) + r * (sv_new - alpha_w));
            takeup = base - (gd - r);
        }} else if (dmode == 2) {{
            takeup = r * sv_new;
        }} else {{
            takeup = sv_new;
        }}

        for (int k = 0; k < tid_count; ++k) {{
            int t_id = tid_start + k;
            int wp_s = ten_meta_i[t_id * 3 + 0];
            int wp_n = ten_meta_i[t_id * 3 + 1];
            int orig_tid = ten_meta_i[t_id * 3 + 2];
            const real_t* tf = ten_meta_f + t_id * 5;
            real_t rest_l = (tf[0] + tf[1] + ten_slack_delta[e]) - takeup;
            real_t k_ten = tf[2] * ten_stiff_scale[e], c_ten = tf[3], c_mu = tf[4];

            real_t total_len = R(0.0), total_spd = R(0.0);
            real_t prev_p[3], prev_v[3];
            for (int w = 0; w < wp_n; ++w) {{
                int bi = ten_wp_b[wp_s + w];
                const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                real_t qb[4] = {{
                    fg_get_x(x_base, x_str, bi, 3), fg_get_x(x_base, x_str, bi, 4),
                    fg_get_x(x_base, x_str, bi, 5), fg_get_x(x_base, x_str, bi, 6)
                }};
                real_t arm[3]; qrot(qb, lp, arm);
                real_t cur_p[3] = {{
                    fg_get_x(x_base, x_str, bi, 0) + arm[0],
                    fg_get_x(x_base, x_str, bi, 1) + arm[1],
                    fg_get_x(x_base, x_str, bi, 2) + arm[2]
                }};
                real_t wb[3] = {{
                    fg_get_v(v_base, v_str, bi, 3),
                    fg_get_v(v_base, v_str, bi, 4),
                    fg_get_v(v_base, v_str, bi, 5)
                }};
                real_t wxr[3]; cross3(wb, arm, wxr);
                real_t cur_v[3] = {{
                    fg_get_v(v_base, v_str, bi, 0) + wxr[0],
                    fg_get_v(v_base, v_str, bi, 1) + wxr[1],
                    fg_get_v(v_base, v_str, bi, 2) + wxr[2]
                }};
                if (w > 0) {{
                    real_t dl[3] = {{cur_p[0] - prev_p[0], cur_p[1] - prev_p[1], cur_p[2] - prev_p[2]}};
                    real_t sl = norm3(dl);
                    real_t inv = R(1.0) / r_max(sl, EPS_NORM);
                    real_t dh[3] = {{dl[0] * inv, dl[1] * inv, dl[2] * inv}};
                    real_t dv[3] = {{cur_v[0] - prev_v[0], cur_v[1] - prev_v[1], cur_v[2] - prev_v[2]}};
                    total_len += sl;
                    total_spd += dot3(dv, dh);
                }}
                prev_p[0] = cur_p[0]; prev_p[1] = cur_p[1]; prev_p[2] = cur_p[2];
                prev_v[0] = cur_v[0]; prev_v[1] = cur_v[1]; prev_v[2] = cur_v[2];
            }}
            real_t ext = total_len - rest_l;
            real_t c_eff = c_ten + R(12.0) * c_mu;
            real_t ten_raw = (ext >= R(0.0)) ? r_max(k_ten * ext + c_eff * total_spd, R(0.0)) : R(0.0);
            real_t ten_eff = ten_raw * r_exp(-c_mu * pull_frac);
            if (commit_state) {{
                ten_tens_soa[orig_tid * B + e] = ten_eff;
            }}

            if (add_rhs && ten_eff > R(0.0)) {{
                int prev_bi = -1;
                real_t prev_arm[3];
                for (int w = 0; w < wp_n; ++w) {{
                    int bi = ten_wp_b[wp_s + w];
                    const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                    real_t qb[4] = {{
                        fg_get_x(x_base, x_str, bi, 3), fg_get_x(x_base, x_str, bi, 4),
                        fg_get_x(x_base, x_str, bi, 5), fg_get_x(x_base, x_str, bi, 6)
                    }};
                    real_t arm[3]; qrot(qb, lp, arm);
                    real_t cur_p[3] = {{
                        fg_get_x(x_base, x_str, bi, 0) + arm[0],
                        fg_get_x(x_base, x_str, bi, 1) + arm[1],
                        fg_get_x(x_base, x_str, bi, 2) + arm[2]
                    }};
                    if (w > 0) {{
                        real_t dl[3] = {{cur_p[0] - prev_p[0], cur_p[1] - prev_p[1], cur_p[2] - prev_p[2]}};
                        real_t sl = norm3(dl);
                        real_t inv = ten_eff / r_max(sl, EPS_NORM);
                        real_t fk[3] = {{dl[0] * inv, dl[1] * inv, dl[2] * inv}};
                        real_t ta[3], tb[3];
                        cross3(prev_arm, fk, ta);
                        cross3(arm, fk, tb);
                        for (int c = 0; c < 3; ++c) {{
                            rhs_at(ws_rhs, prev_bi, c, tid, wsB) += fk[c];
                            rhs_at(ws_rhs, bi, c, tid, wsB) -= fk[c];
                            rhs_at(ws_rhs, prev_bi, 3 + c, tid, wsB) += ta[c];
                            rhs_at(ws_rhs, bi, 3 + c, tid, wsB) -= tb[c];
                        }}
                    }}
                    prev_bi = bi;
                    prev_p[0] = cur_p[0]; prev_p[1] = cur_p[1]; prev_p[2] = cur_p[2];
                    prev_arm[0] = arm[0]; prev_arm[1] = arm[1]; prev_arm[2] = arm[2];
                }}
            }}
        }}
    }}
}}
#endif

#if FG_N_JOINTS > 0
__device__ __noinline__ void fg_eval_joints(
    int e, int B, int tid, int wsB, real_t h,
    const int* __restrict__ body_meta_i,
    const real_t* x_base, int x_str,
    const real_t* v_base, int v_str,
    const int* __restrict__ jnt_meta_i,
    const real_t* __restrict__ jnt_meta_f,
    const real_t* __restrict__ jnt_kp_scale,
    const real_t* __restrict__ jnt_kd_scale,
    real_t* __restrict__ act_state_soa,
    const real_t* __restrict__ act_target_soa,
    real_t* __restrict__ jnt_torq_soa,
    real_t* __restrict__ ws_rhs,
    real_t* __restrict__ ws_schur_A,
    bool add_rhs_A,
    bool commit_state
) {{
    for (int jid = 0; jid < FG_N_JOINTS; ++jid) {{
        const int* ji = jnt_meta_i + jid * 7;
        const real_t* jf = jnt_meta_f + jid * 28;
        int ba = ji[0], bb = ji[1], jtype = ji[2], act_idx = ji[3];
        bool imp = (ji[4] != 0), has_ab = (ji[5] != 0);
        bool imp_no_damp = imp && (FG_NEWTON_ITERS <= 1);
        bool has_lim = ((ji[6] & 1) != 0), comp_ok = ((ji[6] & 2) != 0);

        real_t pa[3] = {{fg_get_x(x_base, x_str, ba, 0), fg_get_x(x_base, x_str, ba, 1), fg_get_x(x_base, x_str, ba, 2)}};
        real_t pb[3] = {{fg_get_x(x_base, x_str, bb, 0), fg_get_x(x_base, x_str, bb, 1), fg_get_x(x_base, x_str, bb, 2)}};
        real_t qa[4] = {{fg_get_x(x_base, x_str, ba, 3), fg_get_x(x_base, x_str, ba, 4), fg_get_x(x_base, x_str, ba, 5), fg_get_x(x_base, x_str, ba, 6)}};
        real_t qb[4] = {{fg_get_x(x_base, x_str, bb, 3), fg_get_x(x_base, x_str, bb, 4), fg_get_x(x_base, x_str, bb, 5), fg_get_x(x_base, x_str, bb, 6)}};
        real_t va[3] = {{fg_get_v(v_base, v_str, ba, 0), fg_get_v(v_base, v_str, ba, 1), fg_get_v(v_base, v_str, ba, 2)}};
        real_t wa[3] = {{fg_get_v(v_base, v_str, ba, 3), fg_get_v(v_base, v_str, ba, 4), fg_get_v(v_base, v_str, ba, 5)}};
        real_t vb[3] = {{fg_get_v(v_base, v_str, bb, 0), fg_get_v(v_base, v_str, bb, 1), fg_get_v(v_base, v_str, bb, 2)}};
        real_t wb[3] = {{fg_get_v(v_base, v_str, bb, 3), fg_get_v(v_base, v_str, bb, 4), fg_get_v(v_base, v_str, bb, 5)}};
        real_t Ra[9], Rb[9];
        qto_mat(qa, Ra);
        qto_mat(qb, Rb);

        real_t kp = jf[13] * jnt_kp_scale[e], kd = jf[14] * jnt_kd_scale[e], k_pos = jf[15], c_pos = jf[16];
        real_t k_align = jf[17], c_align = jf[18], tlim = jf[19], slim = jf[20];
        real_t sf = r_max(jf[21], R(0.0)), stop_gap = jf[22], k_stop = jf[23];
        real_t db = r_max(jf[24], R(0.0)), lim_lo = jf[25], lim_hi = jf[26];

#if FG_JNT_MASK & 1
        if (jtype == 0) {{
            if (add_rhs_A) {{
                real_t sep[3] = {{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}};
                real_t ax[3] = {{-Ra[0], -Ra[3], -Ra[6]}};
                real_t gap = dot3(sep, ax);
                real_t pmag = k_stop * r_max(stop_gap - gap, R(0.0));
                if (pmag > R(0.0)) {{
                    real_t push[3] = {{pmag * ax[0], pmag * ax[1], pmag * ax[2]}};
                    real_t tau[3]; cross3(sep, push, tau);
                    for (int c = 0; c < 3; ++c) {{
                        rhs_at(ws_rhs, bb, c, tid, wsB) += push[c];
                        rhs_at(ws_rhs, ba, c, tid, wsB) -= push[c];
                        rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= tau[c];
                    }}
                }}
            }}
            continue;
        }}
#endif
#if (FG_JNT_MASK & ~1)
        real_t arm_a[3], arm_b[3] = {{R(0.0), R(0.0), R(0.0)}};
        qrot(qa, jf + 0, arm_a);
        real_t sep[3] = {{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}};
        real_t err[3], relv[3], eff_a[3];
        if (has_ab) {{
            qrot(qb, jf + 3, arm_b);
            real_t waxa[3], wbxb[3];
            cross3(wa, arm_a, waxa);
            cross3(wb, arm_b, wbxb);
            for (int c = 0; c < 3; ++c) {{
                err[c] = (pb[c] + arm_b[c]) - (pa[c] + arm_a[c]);
                relv[c] = (vb[c] + wbxb[c]) - (va[c] + waxa[c]);
                eff_a[c] = arm_a[c];
            }}
        }} else {{
            real_t waxs[3]; cross3(wa, sep, waxs);
            for (int c = 0; c < 3; ++c) {{
                err[c] = sep[c] - arm_a[c];
                relv[c] = vb[c] - va[c] - waxs[c];
                eff_a[c] = sep[c];
            }}
        }}

#if FG_JNT_MASK & 2
        if (jtype == 1) {{
            if (add_rhs_A) {{
                real_t dv[3] = {{
                    (pb[0] + (has_ab ? arm_b[0] : R(0.0))) - (pa[0] + arm_a[0]),
                    (pb[1] + (has_ab ? arm_b[1] : R(0.0))) - (pa[1] + arm_a[1]),
                    (pb[2] + (has_ab ? arm_b[2] : R(0.0))) - (pa[2] + arm_a[2]),
                }};
                real_t dl = r_max(norm3(dv), EPS_SAFE);
                real_t dh[3] = {{dv[0] / dl, dv[1] / dl, dv[2] / dl}};
                real_t ext = dl - stop_gap;
                if (comp_ok || ext > R(0.0)) {{
                    real_t spd = dot3(relv, dh);
                    real_t fm = k_stop * ext + c_pos * spd;
                    real_t fc[3] = {{fm * dh[0], fm * dh[1], fm * dh[2]}};
                    real_t ta[3], tb[3];
                    cross3(has_ab ? arm_a : sep, fc, ta);
                    for (int c = 0; c < 3; ++c) {{
                        rhs_at(ws_rhs, bb, c, tid, wsB) -= fc[c];
                        rhs_at(ws_rhs, ba, c, tid, wsB) += fc[c];
                        rhs_at(ws_rhs, ba, 3 + c, tid, wsB) += ta[c];
                    }}
                    if (has_ab) {{
                        cross3(arm_b, fc, tb);
                        for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, tid, wsB) -= tb[c];
                    }}
                }}
            }}
            continue;
        }}
#endif

#if (FG_JNT_MASK & ~3)
        const real_t* ax_loc = jf + 6;
        real_t axis_a[3], axis_b[3];
        for (int r = 0; r < 3; ++r) {{
            axis_a[r] = Ra[r * 3 + 0] * ax_loc[0] + Ra[r * 3 + 1] * ax_loc[1] + Ra[r * 3 + 2] * ax_loc[2];
            axis_b[r] = Rb[r * 3 + 0] * ax_loc[0] + Rb[r * 3 + 1] * ax_loc[1] + Rb[r * 3 + 2] * ax_loc[2];
        }}
        real_t omega[3] = {{wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2]}};

#if FG_JNT_MASK & 4
        if (jtype == 2) {{
            if (add_rhs_A) {{
                real_t fp[3];
                for (int c = 0; c < 3; ++c) fp[c] = imp_no_damp ? (-k_pos * err[c]) : (-k_pos * err[c] - c_pos * relv[c]);
                real_t ta[3], tb[3];
                cross3(eff_a, fp, ta);
                for (int c = 0; c < 3; ++c) {{
                    rhs_at(ws_rhs, bb, c, tid, wsB) += fp[c];
                    rhs_at(ws_rhs, ba, c, tid, wsB) -= fp[c];
                    rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= ta[c];
                }}
                if (has_ab) {{
                    cross3(arm_b, fp, tb);
                    for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tb[c];
                }}
                if (!imp_no_damp) {{
                    for (int c = 0; c < 3; ++c) {{
                        real_t tc = -c_align * omega[c];
                        rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tc;
                        rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= tc;
                    }}
                }}
#if FG_JNT_HAS_IMP
                if (imp) {{
                    real_t kp_eff = h * (h * k_pos + c_pos);
                    real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                    real_t Kaa[36], Kbb[36], Kab[36];
                    assemble_pos_12x12(eff_a, arm_b, has_ab, km, Kaa, Kbb, Kab);
                    real_t kal = h * c_align;
                    for (int c = 0; c < 3; ++c) {{
                        Kaa[(3 + c) * 6 + (3 + c)] += kal;
                        Kbb[(3 + c) * 6 + (3 + c)] += kal;
                        Kab[(3 + c) * 6 + (3 + c)] -= kal;
                    }}
                    scatter_rigid_sym6(ws_schur_A, tid, wsB, ba, body_meta_i, Kaa);
                    scatter_rigid_sym6(ws_schur_A, tid, wsB, bb, body_meta_i, Kbb);
                    scatter_rigid_off6(ws_schur_A, tid, wsB, ba, bb, body_meta_i, Kab);
                }}
#endif
            }}
            continue;
        }}
#endif

#if FG_JNT_MASK & 8
        if (jtype == 3) {{
            if (add_rhs_A) {{
                real_t qca[4], qab[4], qct[4], qe[4], ql[3], rot_err[3];
                qconj(qa, qca);
                qmul(qca, qb, qab);
                qconj(jf + 9, qct);
                qmul(qab, qct, qe);
                qlog(qe, ql);
                qrot(qa, ql, rot_err);
                real_t fp[3], tr[3];
                for (int c = 0; c < 3; ++c) {{
                    fp[c] = imp_no_damp ? (-k_pos * err[c]) : (-k_pos * err[c] - c_pos * relv[c]);
                    tr[c] = imp_no_damp ? (-k_align * rot_err[c]) : (-k_align * rot_err[c] - c_align * omega[c]);
                }}
                real_t ta[3], tb[3];
                cross3(eff_a, fp, ta);
                for (int c = 0; c < 3; ++c) {{
                    rhs_at(ws_rhs, bb, c, tid, wsB) += fp[c];
                    rhs_at(ws_rhs, ba, c, tid, wsB) -= fp[c];
                    rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= ta[c] + tr[c];
                    rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tr[c];
                }}
                if (has_ab) {{
                    cross3(arm_b, fp, tb);
                    for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tb[c];
                }}
#if FG_JNT_HAS_IMP
                if (imp) {{
                    real_t kp_eff = h * (h * k_pos + c_pos);
                    real_t kr_eff = h * (h * k_align + c_align);
                    real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                    real_t Kaa[36], Kbb[36], Kab[36];
                    assemble_pos_12x12(eff_a, arm_b, has_ab, km, Kaa, Kbb, Kab);
                    for (int c = 0; c < 3; ++c) {{
                        Kaa[(3 + c) * 6 + (3 + c)] += kr_eff;
                        Kbb[(3 + c) * 6 + (3 + c)] += kr_eff;
                        Kab[(3 + c) * 6 + (3 + c)] -= kr_eff;
                    }}
                    scatter_rigid_sym6(ws_schur_A, tid, wsB, ba, body_meta_i, Kaa);
                    scatter_rigid_sym6(ws_schur_A, tid, wsB, bb, body_meta_i, Kbb);
                    scatter_rigid_off6(ws_schur_A, tid, wsB, ba, bb, body_meta_i, Kab);
                }}
#endif
            }}
            continue;
        }}
#endif

#if FG_JNT_MASK & 16
        if (jtype == 4) {{
            real_t q_slide = dot3(err, axis_a);
            real_t rate_ax = dot3(relv, axis_a);
            real_t err_perp[3], relv_perp[3];
            for (int c = 0; c < 3; ++c) {{
                err_perp[c] = err[c] - q_slide * axis_a[c];
                relv_perp[c] = relv[c] - rate_ax * axis_a[c];
            }}
            real_t qca[4], qrel[4], ql[3], rot_err[3];
            qconj(qa, qca); qmul(qca, qb, qrel); qlog(qrel, ql); qrot(qa, ql, rot_err);
            real_t tgt = (act_idx >= 0) ? act_target_soa[act_idx * B + e] : R(0.0);
            if (commit_state && act_idx >= 0) act_state_soa[act_idx * B + e] = q_slide;
            real_t raw_e = tgt - q_slide;
            real_t eff_e = r_sign(raw_e) * r_max(r_abs(raw_e) - db, R(0.0));
            real_t raw_f = kp * eff_e - kd * rate_ax;
            real_t f_ax = r_clamp(r_sign(raw_f) * r_max(r_abs(raw_f) - sf, R(0.0)), -tlim, tlim);
            real_t cap = tlim;
            if (slim > R(0.0)) {{
                if (f_ax * rate_ax > R(0.0)) cap = tlim * r_clamp(R(1.0) - r_abs(rate_ax) / slim, R(0.0), R(1.0));
                f_ax = r_clamp(f_ax, -cap, cap);
            }}
            real_t f_lim = R(0.0), k_lim_on = R(0.0);
            if (has_lim) {{
                real_t plo = r_max(lim_lo - q_slide, R(0.0));
                real_t phi = r_max(q_slide - lim_hi, R(0.0));
                f_lim = k_stop * (plo - phi);
                if (plo > R(0.0) || phi > R(0.0)) k_lim_on = k_stop;
            }}
            if (commit_state) jnt_torq_soa[jid * B + e] = f_ax + f_lim;
            if (!add_rhs_A) continue;
            real_t ftot[3], trot[3];
            if (!imp_no_damp) {{
                for (int c = 0; c < 3; ++c) {{
                    ftot[c] = (f_ax + f_lim) * axis_a[c] - k_pos * err_perp[c] - c_pos * relv_perp[c];
                    trot[c] = -k_align * rot_err[c] - c_align * omega[c];
                }}
            }} else {{
                real_t raw_el = kp * eff_e;
                real_t f_el = r_clamp(r_sign(raw_el) * r_max(r_abs(raw_el) - sf, R(0.0)), -tlim, tlim);
                if (slim > R(0.0) && f_el * rate_ax > R(0.0)) {{
                    real_t cap_el = tlim * r_clamp(R(1.0) - r_abs(rate_ax) / slim, R(0.0), R(1.0));
                    f_el = r_clamp(f_el, -cap_el, cap_el);
                }}
                for (int c = 0; c < 3; ++c) {{
                    ftot[c] = (f_el + f_lim) * axis_a[c] - k_pos * err_perp[c];
                    trot[c] = -k_align * rot_err[c];
                }}
            }}
            real_t ta[3], tb[3];
            cross3(eff_a, ftot, ta);
            for (int c = 0; c < 3; ++c) {{
                rhs_at(ws_rhs, bb, c, tid, wsB) += ftot[c];
                rhs_at(ws_rhs, ba, c, tid, wsB) -= ftot[c];
                rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= ta[c] + trot[c];
                rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += trot[c];
            }}
            if (has_ab) {{
                cross3(arm_b, ftot, tb);
                for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tb[c];
            }}
#if FG_JNT_HAS_IMP
            if (imp) {{
                real_t unsat = (r_abs(raw_f) <= cap && r_abs(raw_f) > sf) ? R(1.0) : R(0.0);
                real_t k_ax_tr = h * (kd + h * (kp * unsat + k_lim_on));
                real_t kp_perp = h * (h * k_pos + c_pos);
                real_t km[9];
                for (int r = 0; r < 3; ++r) {{
                    for (int c = 0; c < 3; ++c) {{
                        real_t aa = axis_a[r] * axis_a[c];
                        real_t id = (r == c) ? R(1.0) : R(0.0);
                        km[r * 3 + c] = k_ax_tr * aa + kp_perp * (id - aa);
                    }}
                }}
                real_t Kaa[36], Kbb[36], Kab[36];
                assemble_pos_12x12(eff_a, arm_b, has_ab, km, Kaa, Kbb, Kab);
                real_t kr_eff = h * (h * k_align + c_align);
                for (int c = 0; c < 3; ++c) {{
                    Kaa[(3 + c) * 6 + (3 + c)] += kr_eff;
                    Kbb[(3 + c) * 6 + (3 + c)] += kr_eff;
                    Kab[(3 + c) * 6 + (3 + c)] -= kr_eff;
                }}
                scatter_rigid_sym6(ws_schur_A, tid, wsB, ba, body_meta_i, Kaa);
                scatter_rigid_sym6(ws_schur_A, tid, wsB, bb, body_meta_i, Kbb);
                scatter_rigid_off6(ws_schur_A, tid, wsB, ba, bb, body_meta_i, Kab);
            }}
#endif
            continue;
        }}
#endif

#if FG_JNT_MASK & 32
        real_t qca[4], qrel[4], ql[3];
        qconj(qa, qca); qmul(qca, qb, qrel); qlog(qrel, ql);
        real_t ang = dot3(ql, ax_loc);
        real_t rate = dot3(omega, axis_a);
        real_t tgt = (act_idx >= 0) ? act_target_soa[act_idx * B + e] : R(0.0);
        if (commit_state && act_idx >= 0) act_state_soa[act_idx * B + e] = ang;
        real_t raw_e = tgt - ang;
        real_t eff_e = r_sign(raw_e) * r_max(r_abs(raw_e) - db, R(0.0));
        real_t raw_t = kp * eff_e - kd * rate;
        real_t tau = r_clamp(r_sign(raw_t) * r_max(r_abs(raw_t) - sf, R(0.0)), -tlim, tlim);
        real_t cap = tlim;
        if (slim > R(0.0)) {{
            if (tau * rate > R(0.0)) cap = tlim * r_clamp(R(1.0) - r_abs(rate) / slim, R(0.0), R(1.0));
            tau = r_clamp(tau, -cap, cap);
        }}
        real_t tau_lim = R(0.0), k_lim_on = R(0.0);
        if (has_lim) {{
            real_t plo = r_max(lim_lo - ang, R(0.0));
            real_t phi = r_max(ang - lim_hi, R(0.0));
            real_t klv = r_max(R(20.0) * k_align, R(100.0));
            tau_lim = klv * (plo - phi);
            if (plo > R(0.0) || phi > R(0.0)) k_lim_on = klv;
        }}
        if (commit_state) jnt_torq_soa[jid * B + e] = tau + tau_lim;
        if (!add_rhs_A) continue;
        real_t ax_ba[3]; cross3(axis_b, axis_a, ax_ba);

        if (!imp_no_damp) {{
            real_t fp[3], trq[3], ta[3], tb[3];
            for (int c = 0; c < 3; ++c) {{
                fp[c] = -k_pos * err[c] - c_pos * relv[c];
                trq[c] = (tau + tau_lim) * axis_a[c] + k_align * ax_ba[c] - c_align * (omega[c] - axis_a[c] * rate);
            }}
            cross3(eff_a, fp, ta);
            for (int c = 0; c < 3; ++c) {{
                rhs_at(ws_rhs, bb, c, tid, wsB) += fp[c];
                rhs_at(ws_rhs, ba, c, tid, wsB) -= fp[c];
                rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= ta[c] + trq[c];
                rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += trq[c];
            }}
            if (has_ab) {{
                cross3(arm_b, fp, tb);
                for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tb[c];
            }}
        }} else {{
            real_t fp[3], ta[3], tb[3];
            for (int c = 0; c < 3; ++c) fp[c] = -k_pos * err[c];
            cross3(eff_a, fp, ta);
            real_t raw_el = kp * eff_e;
            real_t tau_el = r_clamp(r_sign(raw_el) * r_max(r_abs(raw_el) - sf, R(0.0)), -tlim, tlim);
            if (slim > R(0.0) && tau_el * rate > R(0.0)) {{
                real_t cap_el = tlim * r_clamp(R(1.0) - r_abs(rate) / slim, R(0.0), R(1.0));
                tau_el = r_clamp(tau_el, -cap_el, cap_el);
            }}
            real_t trq[3];
            for (int c = 0; c < 3; ++c) trq[c] = (tau_el + tau_lim) * axis_a[c] + k_align * ax_ba[c];
            for (int c = 0; c < 3; ++c) {{
                rhs_at(ws_rhs, bb, c, tid, wsB) += fp[c];
                rhs_at(ws_rhs, ba, c, tid, wsB) -= fp[c];
                rhs_at(ws_rhs, ba, 3 + c, tid, wsB) -= ta[c] + trq[c];
                rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += trq[c];
            }}
            if (has_ab) {{
                cross3(arm_b, fp, tb);
                for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, tid, wsB) += tb[c];
            }}
        }}
#if FG_JNT_HAS_IMP
        if (imp) {{
            real_t kp_eff = h * (h * k_pos + c_pos);
            real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
            real_t Kaa[36], Kbb[36], Kab[36];
            assemble_pos_12x12(eff_a, arm_b, has_ab, km, Kaa, Kbb, Kab);
            real_t unsat = (r_abs(raw_t) <= cap && r_abs(raw_t) > sf) ? R(1.0) : R(0.0);
            real_t k_ax = h * (kd + h * (kp * unsat + k_lim_on));
            real_t k_al = h * (h * k_align + c_align);
            for (int r = 0; r < 3; ++r) {{
                for (int c = 0; c < 3; ++c) {{
                    real_t aa = axis_a[r] * axis_a[c];
                    real_t id = (r == c) ? R(1.0) : R(0.0);
                    real_t kr = k_ax * aa + k_al * (id - aa);
                    Kaa[(3 + r) * 6 + (3 + c)] += kr;
                    Kbb[(3 + r) * 6 + (3 + c)] += kr;
                    Kab[(3 + r) * 6 + (3 + c)] -= kr;
                }}
            }}
            scatter_rigid_sym6(ws_schur_A, tid, wsB, ba, body_meta_i, Kaa);
            scatter_rigid_sym6(ws_schur_A, tid, wsB, bb, body_meta_i, Kbb);
            scatter_rigid_off6(ws_schur_A, tid, wsB, ba, bb, body_meta_i, Kab);
        }}
#endif
#endif
#endif
#endif
    }}
}}
#endif

#if FG_N_SITES > 0
__device__ __noinline__ void fg_eval_sites(
    int e, int B, int tid, int wsB, real_t h,
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ mat_table_f,
    const real_t* __restrict__ sdf_buf,
    const real_t* x_base, int x_str,
    const real_t* v_base, int v_str,
    const int* __restrict__ site_meta_i,
    const real_t* __restrict__ site_meta_f,
    const real_t* __restrict__ site_muf_soa,
    const real_t* __restrict__ site_mur_soa,
    const real_t* __restrict__ site_mul_soa,
    const real_t* __restrict__ site_roll_soa,
    const real_t* __restrict__ site_backlash_soa,
    const real_t* __restrict__ site_statr_soa,
    const real_t* __restrict__ site_clutch_soa,
    real_t* __restrict__ site_norm_soa,
    real_t* __restrict__ rut_soa,
    real_t* __restrict__ mem_soa,
    real_t* __restrict__ spin_soa,
    real_t* __restrict__ angle_soa,
    real_t* __restrict__ play_soa,
    real_t* __restrict__ ws_rhs,
    real_t* __restrict__ ws_schur_A,
    bool add_rhs_A,
    bool commit_state
) {{
    for (int m = 0; m < FG_N_SITES; ++m) {{
        const int* si = site_meta_i + m * 3;
        const real_t* sf = site_meta_f + m * 13;
        int ow = si[0], mode_id = si[1];
        bool sdf_only = (si[2] != 0);
        bool is_wheel = (mode_id == 0);

        real_t po[3] = {{fg_get_x(x_base, x_str, ow, 0), fg_get_x(x_base, x_str, ow, 1), fg_get_x(x_base, x_str, ow, 2)}};
        real_t qo[4] = {{fg_get_x(x_base, x_str, ow, 3), fg_get_x(x_base, x_str, ow, 4), fg_get_x(x_base, x_str, ow, 5), fg_get_x(x_base, x_str, ow, 6)}};
        real_t vo[3] = {{fg_get_v(v_base, v_str, ow, 0), fg_get_v(v_base, v_str, ow, 1), fg_get_v(v_base, v_str, ow, 2)}};
        real_t wo[3] = {{fg_get_v(v_base, v_str, ow, 3), fg_get_v(v_base, v_str, ow, 4), fg_get_v(v_base, v_str, ow, 5)}};

        real_t offset[3], axle_w[3], fwd_w[3];
        qrot(qo, sf + 0, offset);
        qrot(qo, sf + 3, axle_w);
        qrot(qo, sf + 6, fwd_w);
        real_t rad_m = sf[9], prad_m = sf[10], wmass = sf[11], piv_mu = sf[12];

        SdfHit qc = sdf_world_query(po[0] + offset[0], po[1] + offset[1], po[2] + offset[2], sdf_buf);
        real_t rim_dir[3];
        if (is_wheel) {{
            real_t d_na = dot3(qc.normal, axle_w);
            real_t rraw[3] = {{qc.normal[0] - axle_w[0] * d_na, qc.normal[1] - axle_w[1] * d_na, qc.normal[2] - axle_w[2] * d_na}};
            real_t rn = norm3(rraw);
            if (rn > R(1e-8)) {{
                real_t inv = R(1.0) / r_max(rn, EPS_NORM);
                rim_dir[0] = rraw[0] * inv; rim_dir[1] = rraw[1] * inv; rim_dir[2] = rraw[2] * inv;
            }} else {{
                rim_dir[0] = qc.normal[0]; rim_dir[1] = qc.normal[1]; rim_dir[2] = qc.normal[2];
            }}
        }} else {{
            rim_dir[0] = qc.normal[0]; rim_dir[1] = qc.normal[1]; rim_dir[2] = qc.normal[2];
        }}
        real_t rim_w[3] = {{-rad_m * rim_dir[0], -rad_m * rim_dir[1], -rad_m * rim_dir[2]}};
        real_t arm_w[3] = {{offset[0] + rim_w[0], offset[1] + rim_w[1], offset[2] + rim_w[2]}};
        SdfHit qp = sdf_world_query(po[0] + arm_w[0], po[1] + arm_w[1], po[2] + arm_w[2], sdf_buf);
        real_t pen = -qp.phi;
        int mid = qp.mat_id;
        if (mid < 0) mid = 0;
        if (mid >= FG_N_MATS) mid = FG_N_MATS - 1;
        const real_t* mp = mat_table_f + mid * 9;
        real_t mu_s = sdf_only ? R(0.0) : mp[6];

        real_t wxr[3]; cross3(wo, arm_w, wxr);
        real_t vel_site[3] = {{vo[0] + wxr[0], vo[1] + wxr[1], vo[2] + wxr[2]}};
        real_t rim_pass[3] = {{is_wheel ? rim_w[0] : R(0.0), is_wheel ? rim_w[1] : R(0.0), is_wheel ? rim_w[2] : R(0.0)}};

        real_t st_rut = rut_soa[m * B + e];
        real_t st_mem[3] = {{mem_soa[(m * 3 + 0) * B + e], mem_soa[(m * 3 + 1) * B + e], mem_soa[(m * 3 + 2) * B + e]}};
        real_t st_spin = spin_soa[m * B + e];
        real_t st_angle = angle_soa[m * B + e];
        real_t st_play = play_soa[m * B + e];

        real_t fw[3], tw[3], K6[36], norm_n;
#if FG_NEWTON_ITERS > 1
        eval_arpc_site_newton(
#else
        eval_arpc_site(
#endif
            pen, qp.normal, vel_site, wo, arm_w, rim_pass, axle_w, fwd_w,
            mode_id, rad_m, prad_m,
            site_muf_soa[m * B + e] * mu_s,
            site_mur_soa[m * B + e] * mu_s,
            site_mul_soa[m * B + e] * mu_s,
            site_roll_soa[m * B + e],
            wmass,
            site_backlash_soa[m * B + e],
            site_statr_soa[m * B + e],
            piv_mu,
            site_clutch_soa[m * B + e],
            mp[0], mp[1], mp[2], mp[3], mp[4], mp[5],
            FG_USE_KELVIN_NORMAL != 0,
            FG_IMPLICIT_CONTACT != 0,
            h,
            st_rut, st_mem, st_spin, st_angle, st_play,
            fw, tw, K6, norm_n
        );

        if (commit_state) {{
            rut_soa[m * B + e] = st_rut;
            mem_soa[(m * 3 + 0) * B + e] = st_mem[0];
            mem_soa[(m * 3 + 1) * B + e] = st_mem[1];
            mem_soa[(m * 3 + 2) * B + e] = st_mem[2];
            spin_soa[m * B + e] = st_spin;
            angle_soa[m * B + e] = st_angle;
            play_soa[m * B + e] = st_play;
            site_norm_soa[m * B + e] = norm_n;
        }}

        if (add_rhs_A) {{
            for (int c = 0; c < 3; ++c) {{
                rhs_at(ws_rhs, ow, c, tid, wsB) += fw[c];
                rhs_at(ws_rhs, ow, 3 + c, tid, wsB) += tw[c];
            }}
            if (FG_IMPLICIT_CONTACT) {{
                scatter_rigid_sym6(ws_schur_A, tid, wsB, ow, body_meta_i, K6);
            }}
        }}
    }}
}}
#endif

extern "C" __global__ void flexgraph_step_kernel(
    int B, int env_offset, int wsB, int steps, real_t h, real_t baked_dt, real_t sc_stiffness,
    real_t bc_k, real_t bc_c, real_t bc_mu,
    // Static descriptors
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t* __restrict__ mat_table_f,
    const real_t* __restrict__ sdf_buf,
    const int* __restrict__ beam_meta_i,
    const int* __restrict__ beam_nodes_flat,
    const int* __restrict__ int_beam_owner,
    const real_t* __restrict__ beam_static_f,
    const real_t* __restrict__ elem_static_f,
    const real_t* __restrict__ int_node_radii,
    const int* __restrict__ rom_meta_i,
    const real_t* __restrict__ rom_static_f,
    const real_t* __restrict__ rom_uv_f,
    const int* __restrict__ ten_grp_i,
    const real_t* __restrict__ ten_grp_f,
    const int* __restrict__ ten_meta_i,
    const real_t* __restrict__ ten_meta_f,
    const int* __restrict__ ten_wp_b,
    const real_t* __restrict__ ten_wp_l,
    const int* __restrict__ jnt_meta_i,
    const real_t* __restrict__ jnt_meta_f,
    const int* __restrict__ site_meta_i,
    const real_t* __restrict__ site_meta_f,
    const int* __restrict__ bc_pairs_i,
    const real_t* __restrict__ bc_radii_f,
    // Per-env DR-mutable SoA tables
    const real_t* __restrict__ body_mass_soa,
    const real_t* __restrict__ site_muf_soa,
    const real_t* __restrict__ site_mur_soa,
    const real_t* __restrict__ site_mul_soa,
    const real_t* __restrict__ site_roll_soa,
    const real_t* __restrict__ site_backlash_soa,
    const real_t* __restrict__ site_statr_soa,
    const real_t* __restrict__ site_clutch_soa,
    const real_t* __restrict__ beam_stiff_scale,
    const real_t* __restrict__ ten_stiff_scale,
    const real_t* __restrict__ ten_slack_delta,
    const real_t* __restrict__ jnt_kp_scale,
    const real_t* __restrict__ jnt_kd_scale,
    // Persistent mutable SoA state
    real_t* __restrict__ x_soa,
    real_t* __restrict__ v_soa,
    real_t* __restrict__ act_state_soa,
    const real_t* __restrict__ act_target_soa,
    real_t* __restrict__ ten_tens_soa,
    real_t* __restrict__ jnt_torq_soa,
    real_t* __restrict__ site_norm_soa,
    real_t* __restrict__ body_col_force_soa,
    real_t* __restrict__ sc_energy,
    real_t* __restrict__ rut_soa,
    real_t* __restrict__ mem_soa,
    real_t* __restrict__ spin_soa,
    real_t* __restrict__ angle_soa,
    real_t* __restrict__ play_soa,
    uint8_t* __restrict__ failed_mask,
    uint8_t* __restrict__ failed_any,
    // Coalesced SoA scratch workspace (stride = wsB)
    real_t* __restrict__ ws_rhs,
    real_t* __restrict__ ws_int_K,
    real_t* __restrict__ ws_beam_z,
    real_t* __restrict__ ws_schur_A,
    real_t* __restrict__ ws_schur_r,
    real_t* __restrict__ ws_newton
) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= wsB) return;
    int e = env_offset + tid;
    if (e >= B) return;
    if (failed_mask[e] != 0) return;

    const real_t grav[3] = {{body_static_f[0], body_static_f[1], body_static_f[2]}};
    const real_t* body_mass_s = body_static_f + 3;
    const real_t* body_ra = body_mass_s + FG_P;
    const real_t* body_inert_loc = body_ra + FG_P;
    const real_t* body_com_loc = body_inert_loc + FG_P * 9;
    const real_t* rest_poses = body_com_loc + FG_P * 3;

#if FG_NEWTON_ITERS > 1
    real_t* ws_v_k = ws_newton;
    real_t* ws_x_trial = ws_newton + (FG_D * 6) * wsB;
    real_t* ws_v_prev = ws_newton + (FG_D * 13) * wsB;
    real_t* ws_endr = ws_newton + (FG_D * 19) * wsB;
    real_t* ws_ten_sv = ws_newton + (FG_D * 19 + FG_P * 6) * wsB;
#if FG_USE_FP64
    const real_t NEWTON_RES_TOL = R(1e-10);
    const real_t RES_GROW_SLACK = R(1.0) + R(1e-6);
#else
    const real_t NEWTON_RES_TOL = R(1e-5);
    const real_t RES_GROW_SLACK = R(1.0) + R(1e-3);
#endif
#endif

    for (int step_i = 0; step_i < steps; ++step_i) {{
        bool env_failed = false;

#if FG_NEWTON_ITERS > 1
        for (int d = 0; d < FG_D; ++d) {{
            bool is_fix = (d < FG_P) && (body_meta_i[d] != 0);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                real_t vn0 = is_fix ? R(0.0) : v_at_c(v_soa, d, c, e, B);
                ws_v_k[(d * 6 + c) * wsB + tid] = vn0;
                ws_v_prev[(d * 6 + c) * wsB + tid] = vn0;
            }}
        }}
        fg_update_x_trial_from_vk(e, B, tid, wsB, h, body_meta_i, rest_poses, x_soa, ws_v_k, ws_x_trial);
        const real_t* x_cur = ws_x_trial + tid;
        const real_t* v_cur = ws_v_k + tid;
        const int x_str = wsB;
        const int v_str = wsB;
        real_t prev_res = R(-1.0);
        int ls_halvings = 0;
        int newton_steps_taken = 0;
        const int max_evals = FG_NEWTON_ITERS * 7 + 1;
        for (int eval_i = 0; eval_i < max_evals; ++eval_i) {{
            env_failed = false;
            real_t res_sq = R(0.0);
            for (int idx = 0; idx < FG_P * 6; ++idx) ws_endr[idx * wsB + tid] = R(0.0);
#else
        const real_t* x_cur = x_soa + e;
        const real_t* v_cur = v_soa + e;
        const int x_str = B;
        const int v_str = B;
        {{
#endif

        // Zero rigid body f_ext (stored in ws_rhs[0..P-1]), body_col_force_soa, and rigid Schur matrix ws_schur_A
        for (int p = 0; p < FG_P; ++p) {{
            body_col_force_soa[p * B + e] = R(0.0);
            #pragma unroll
            for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, tid, wsB) = R(0.0);
        }}
        for (int idx = 0; idx < FG_SCHUR_TRI; ++idx) {{
            ws_schur_A[idx * wsB + tid] = R(0.0);
        }}

        // -----------------------------------------------------------------
        // 1. Tendons (grouped by actuator_idx)
        // -----------------------------------------------------------------
#if FG_N_TENDON_GROUPS > 0
        fg_eval_tendons(
            e, B, tid, wsB, h, x_cur, x_str, v_cur, v_str,
            ten_grp_i, ten_grp_f, ten_meta_i, ten_meta_f, ten_wp_b, ten_wp_l,
            ten_stiff_scale, ten_slack_delta,
            act_state_soa, act_target_soa, ten_tens_soa, ws_rhs,
#if FG_NEWTON_ITERS > 1
            ws_ten_sv, (eval_i == 0), true, false
#else
            nullptr, true, true, true
#endif
        );
#endif

        // -----------------------------------------------------------------
        // 2. Joints (all 7 joint types + optional implicit 12x12 coupling)
        // -----------------------------------------------------------------
#if FG_N_JOINTS > 0
        fg_eval_joints(
            e, B, tid, wsB, h, body_meta_i, x_cur, x_str, v_cur, v_str,
            jnt_meta_i, jnt_meta_f, jnt_kp_scale, jnt_kd_scale,
            act_state_soa, act_target_soa, jnt_torq_soa, ws_rhs, ws_schur_A,
            true, (FG_NEWTON_ITERS <= 1)
        );
#endif

        // -----------------------------------------------------------------
        // 3. Contact Sites (Unified AnisotropicPatchContact vs ComposableSDFWorld)
        // -----------------------------------------------------------------
#if FG_N_SITES > 0
        fg_eval_sites(
            e, B, tid, wsB, h, body_meta_i, mat_table_f, sdf_buf, x_cur, x_str, v_cur, v_str,
            site_meta_i, site_meta_f, site_muf_soa, site_mur_soa, site_mul_soa,
            site_roll_soa, site_backlash_soa, site_statr_soa, site_clutch_soa,
            site_norm_soa, rut_soa, mem_soa, spin_soa, angle_soa, play_soa,
            ws_rhs, ws_schur_A, true, (FG_NEWTON_ITERS <= 1)
        );
#endif

        // -----------------------------------------------------------------
        // 3b. Dynamic Non-Adjacent Body-Body Collision (Sphere-Sphere)
        // -----------------------------------------------------------------
#if FG_ENABLE_BODY_COL && FG_N_BC_PAIRS > 0
        {{
            real_t inv_dt = R(1.0) / r_max(h, R(1e-12));
            real_t k_bc = r_max(bc_k, R(0.0));
            real_t c_bc = r_max(bc_c, R(0.0));
            real_t mu_bc = r_max(bc_mu, R(0.0));
            const real_t v_reg_bc = R(0.015);
            real_t w_n = k_bc * h * h + c_bc * h;
            for (int bc = 0; bc < FG_N_BC_PAIRS; ++bc) {{
                int bi = bc_pairs_i[bc * 2 + 0];
                int bj = bc_pairs_i[bc * 2 + 1];
                real_t ri = bc_radii_f[bc * 2 + 0];
                real_t rj = bc_radii_f[bc * 2 + 1];
                real_t dx = fg_get_x(x_cur, x_str, bi, 0) - fg_get_x(x_cur, x_str, bj, 0);
                real_t dy = fg_get_x(x_cur, x_str, bi, 1) - fg_get_x(x_cur, x_str, bj, 1);
                real_t dz = fg_get_x(x_cur, x_str, bi, 2) - fg_get_x(x_cur, x_str, bj, 2);
                real_t dist = r_sqrt(dx * dx + dy * dy + dz * dz);
                real_t pen = (ri + rj) - dist;
                if (pen <= R(0.0) || dist < R(1e-12)) continue;
                real_t inv_d = R(1.0) / dist;
                real_t n[3] = {{dx * inv_d, dy * inv_d, dz * inv_d}};
                real_t arm_i_s = -ri + R(0.5) * pen;
                real_t arm_j_s =  rj - R(0.5) * pen;
                real_t arm_i[3] = {{arm_i_s * n[0], arm_i_s * n[1], arm_i_s * n[2]}};
                real_t arm_j[3] = {{arm_j_s * n[0], arm_j_s * n[1], arm_j_s * n[2]}};

                real_t vi[6], vj[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{
                    vi[c] = fg_get_v(v_cur, v_str, bi, c);
                    vj[c] = fg_get_v(v_cur, v_str, bj, c);
                }}
                real_t wi_arm[3], wj_arm[3];
                cross3(vi + 3, arm_i, wi_arm);
                cross3(vj + 3, arm_j, wj_arm);
                real_t v_rel[3] = {{
                    (vi[0] + wi_arm[0]) - (vj[0] + wj_arm[0]),
                    (vi[1] + wi_arm[1]) - (vj[1] + wj_arm[1]),
                    (vi[2] + wi_arm[2]) - (vj[2] + wj_arm[2]),
                }};
                real_t vn = dot3(v_rel, n);
                real_t fn_val = r_max(k_bc * pen - c_bc * vn, R(0.0));
                if (fn_val <= R(0.0)) continue;

                bool free_i = (body_meta_i[bi] == 0);
                bool free_j = (body_meta_i[bj] == 0);
#if FG_IMPLICIT_CONTACT && FG_ROUTE_PAIRS
                real_t m_i_eff = free_i ? body_mass_soa[((bi * 6 + 0) * 6 + 0) * B + e] : R(0.0);
                real_t m_j_eff = free_j ? body_mass_soa[((bj * 6 + 0) * 6 + 0) * B + e] : R(0.0);
                real_t inv_m_i = (free_i && m_i_eff > EPS_SAFE) ? (R(1.0) / m_i_eff) : R(0.0);
                real_t inv_m_j = (free_j && m_j_eff > EPS_SAFE) ? (R(1.0) / m_j_eff) : R(0.0);
                real_t fn_eff = fn_val / (R(1.0) + w_n * (inv_m_i + inv_m_j));
#else
                real_t fn_eff = fn_val;
#endif
                body_col_force_soa[bi * B + e] += fn_eff;
                body_col_force_soa[bj * B + e] += fn_eff;

                real_t vt[3] = {{v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]}};
                real_t vt_mag = norm3(vt);
                real_t th = r_tanh(vt_mag / v_reg_bc);
                real_t inv_vt = (vt_mag > R(1e-9)) ? (th / vt_mag) : (R(1.0) / v_reg_bc);
                real_t f_tot[3] = {{
                    fn_eff * n[0] - mu_bc * fn_eff * inv_vt * vt[0],
                    fn_eff * n[1] - mu_bc * fn_eff * inv_vt * vt[1],
                    fn_eff * n[2] - mu_bc * fn_eff * inv_vt * vt[2],
                }};
                real_t f_neg[3] = {{-f_tot[0], -f_tot[1], -f_tot[2]}};
                real_t tau_i[3], tau_j[3];
                cross3(arm_i, f_tot, tau_i);
                cross3(arm_j, f_neg, tau_j);
                real_t wi[6] = {{f_tot[0], f_tot[1], f_tot[2], tau_i[0], tau_i[1], tau_i[2]}};
                real_t wj[6] = {{f_neg[0], f_neg[1], f_neg[2], tau_j[0], tau_j[1], tau_j[2]}};

#if FG_IMPLICIT_CONTACT && !FG_ROUTE_PAIRS
                real_t ct = (mu_bc * fn_eff / v_reg_bc) * r_max(R(1.0) - th * th, R(0.0));
                real_t w_t = ct * h;

                real_t K_ii[36], K_jj[36], K_ij[36];
                #pragma unroll
                for (int i = 0; i < 36; ++i) {{ K_ii[i] = R(0.0); K_jj[i] = R(0.0); K_ij[i] = R(0.0); }}
                for (int r = 0; r < 3; ++r) {{
                    for (int c = 0; c < 3; ++c) {{
                        real_t nn = n[r] * n[c];
                        real_t id = (r == c) ? R(1.0) : R(0.0);
                        real_t kv = w_n * nn + w_t * (id - nn);
                        K_ii[r * 6 + c] = kv;
                        K_jj[r * 6 + c] = kv;
                        K_ij[r * 6 + c] = kv;
                    }}
                }}
                apply_clamp_congruence_6x6(K_ii, arm_i, true, arm_i, true);
                apply_clamp_congruence_6x6(K_jj, arm_j, true, arm_j, true);
                apply_clamp_congruence_6x6(K_ij, arm_i, true, arm_j, true);
                #pragma unroll
                for (int i = 0; i < 36; ++i) K_ij[i] = -K_ij[i];

                if (free_i) {{
                    for (int r = 0; r < 6; ++r) {{
                        real_t kv = R(0.0);
#if FG_NEWTON_ITERS <= 1
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) kv += K_ii[r * 6 + c] * vi[c] + K_ij[r * 6 + c] * vj[c];
                        rhs_at(ws_rhs, bi, r, tid, wsB) += wi[r] + kv * inv_dt;
#else
                        rhs_at(ws_rhs, bi, r, tid, wsB) += wi[r];
#endif
                    }}
                    scatter_rigid_sym6(ws_schur_A, tid, wsB, bi, body_meta_i, K_ii);
                }}
                if (free_j) {{
                    for (int r = 0; r < 6; ++r) {{
#if FG_NEWTON_ITERS <= 1
                        real_t kv = R(0.0);
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) kv += K_ij[c * 6 + r] * vi[c] + K_jj[r * 6 + c] * vj[c];
                        rhs_at(ws_rhs, bj, r, tid, wsB) += wj[r] + kv * inv_dt;
#else
                        rhs_at(ws_rhs, bj, r, tid, wsB) += wj[r];
#endif
                    }}
                    scatter_rigid_sym6(ws_schur_A, tid, wsB, bj, body_meta_i, K_jj);
                }}
                if (free_i && free_j) {{
                    scatter_rigid_off6(ws_schur_A, tid, wsB, bi, bj, body_meta_i, K_ij);
                }}
#else
                if (free_i) {{
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) rhs_at(ws_rhs, bi, r, tid, wsB) += wi[r];
                }}
                if (free_j) {{
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) rhs_at(ws_rhs, bj, r, tid, wsB) += wj[r];
                }}
#endif
            }}
        }}
#endif

        // -----------------------------------------------------------------
        // 4. Rigid Body Inertia RHS & Diagonal Mass Matrix Assembly
        // -----------------------------------------------------------------
        for (int p = 0; p < FG_P; ++p) {{
            // Convert f_ext -> h * f_ext
            real_t rp[6];
            #pragma unroll
            for (int c = 0; c < 6; ++c) rp[c] = h * rhs_at(ws_rhs, p, c, tid, wsB);
            real_t vg[6] = {{
                v_at_c(v_soa, p, 0, e, B) + h * grav[0],
                v_at_c(v_soa, p, 1, e, B) + h * grav[1],
                v_at_c(v_soa, p, 2, e, B) + h * grav[2],
                v_at_c(v_soa, p, 3, e, B),
                v_at_c(v_soa, p, 4, e, B),
                v_at_c(v_soa, p, 5, e, B),
            }};
            real_t ra_p = body_ra[p];
            real_t vk_p[6];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
#if FG_NEWTON_ITERS > 1
                vk_p[c] = fg_get_v(v_cur, v_str, p, c);
                vg[c] -= (R(1.0) + h * ra_p) * vk_p[c];
#else
                vk_p[c] = vg[c];
#endif
            }}
            real_t M6[36];
#if FG_WORLD_FIXED_INERTIA
            for (int r = 0; r < 6; ++r) {{
                real_t s = R(0.0);
                for (int c = 0; c < 6; ++c) {{
                    real_t mval = body_mass_soa[((p * 6 + r) * 6 + c) * B + e];
                    M6[r * 6 + c] = (R(1.0) + h * ra_p) * mval;
                    s += mval * vg[c];
                }}
                rp[r] += s;
            }}
#else
            {{
                real_t qp[4] = {{
                    fg_get_x(x_cur, x_str, p, 3), fg_get_x(x_cur, x_str, p, 4),
                    fg_get_x(x_cur, x_str, p, 5), fg_get_x(x_cur, x_str, p, 6)
                }};
                real_t wp[3] = {{vk_p[3], vk_p[4], vk_p[5]}};
                real_t Rb[9]; qto_mat(qp, Rb);
                real_t m0 = body_mass_s[p];
                real_t m_eff = body_mass_soa[((p * 6 + 0) * 6 + 0) * B + e];
                real_t m_scale = (m0 > EPS_SAFE) ? (m_eff / m0) : R(1.0);
                // I_w = R_b @ (I_loc * m_scale) @ R_b^T
                const real_t* Il = body_inert_loc + p * 9;
                real_t tmp[9], Iw[9];
                for (int r = 0; r < 3; ++r) {{
                    for (int c = 0; c < 3; ++c) {{
                        tmp[r * 3 + c] = m_scale * (Rb[r*3+0]*Il[0*3+c] + Rb[r*3+1]*Il[1*3+c] + Rb[r*3+2]*Il[2*3+c]);
                    }}
                }}
                for (int r = 0; r < 3; ++r) {{
                    for (int c = 0; c < 3; ++c) {{
                        Iw[r * 3 + c] = tmp[r*3+0]*Rb[c*3+0] + tmp[r*3+1]*Rb[c*3+1] + tmp[r*3+2]*Rb[c*3+2];
                    }}
                }}
                real_t pm_w[36];
                #pragma unroll
                for (int i = 0; i < 36; ++i) pm_w[i] = R(0.0);
                pm_w[0 * 6 + 0] = m_eff; pm_w[1 * 6 + 1] = m_eff; pm_w[2 * 6 + 2] = m_eff;
                for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) pm_w[(3+r)*6 + (3+c)] = Iw[r*3+c];

                real_t Iww[3] = {{
                    Iw[0]*wp[0] + Iw[1]*wp[1] + Iw[2]*wp[2],
                    Iw[3]*wp[0] + Iw[4]*wp[1] + Iw[5]*wp[2],
                    Iw[6]*wp[0] + Iw[7]*wp[1] + Iw[8]*wp[2],
                }};
                real_t gyro_ang[3]; cross3(wp, Iww, gyro_ang);
#if FG_HAS_BODY_COM
                {{
                    const real_t* cl = body_com_loc + p * 3;
                    if (cl[0]*cl[0] + cl[1]*cl[1] + cl[2]*cl[2] > R(1e-24)) {{
                        real_t cw[3]; qrot(qp, cl, cw);
                        real_t cx = cw[0], cy = cw[1], cz = cw[2];
                        pm_w[0*6+4] = m_eff * cz;  pm_w[0*6+5] = -m_eff * cy;
                        pm_w[1*6+3] = -m_eff * cz; pm_w[1*6+5] = m_eff * cx;
                        pm_w[2*6+3] = m_eff * cy;  pm_w[2*6+4] = -m_eff * cx;
                        pm_w[3*6+1] = -m_eff * cz; pm_w[3*6+2] = m_eff * cy;
                        pm_w[4*6+0] = m_eff * cz;  pm_w[4*6+2] = -m_eff * cx;
                        pm_w[5*6+0] = -m_eff * cy; pm_w[5*6+1] = m_eff * cx;
                        real_t c2 = cx*cx + cy*cy + cz*cz;
                        for (int r = 0; r < 3; ++r) {{
                            for (int c = 0; c < 3; ++c) {{
                                real_t id = (r == c) ? c2 : R(0.0);
                                pm_w[(3+r)*6 + (3+c)] += m_eff * (id - cw[r] * cw[c]);
                            }}
                        }}
                        real_t cc[3], wcc[3], cwcc[3];
                        cross3(wp, cw, cc);
                        cross3(wp, cc, wcc);
                        cross3(cw, wcc, cwcc);
                        for (int c = 0; c < 3; ++c) {{
                            rp[c] -= h * m_eff * wcc[c];
                            gyro_ang[c] += m_eff * cwcc[c];
                        }}
                    }}
                }}
#endif
                rp[3] -= h * gyro_ang[0]; rp[4] -= h * gyro_ang[1]; rp[5] -= h * gyro_ang[2];
                for (int r = 0; r < 6; ++r) {{
                    real_t s = R(0.0);
                    for (int c = 0; c < 6; ++c) {{
                        s += pm_w[r * 6 + c] * vg[c];
                        M6[r * 6 + c] = (R(1.0) + h * ra_p) * pm_w[r * 6 + c];
                    }}
                    rp[r] += s;
                }}
            }}
#endif
            for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, tid, wsB) = rp[c];
            scatter_rigid_sym6(ws_schur_A, tid, wsB, p, body_meta_i, M6);
        }}

        // -----------------------------------------------------------------
        // 5. Beam Interior Node Contacts (SDF + Optional C2 Self-Contact)
        // -----------------------------------------------------------------
#if FG_N_INT > 0
        {{
            for (int ii = 0; ii < FG_N_INT; ++ii) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, FG_P + ii, c, tid, wsB) = R(0.0);
#if FG_HAS_BEAM_CONTACT || FG_ENABLE_SELF_CONTACT
                #pragma unroll
                for (int k = 0; k < 6; ++k) ws_int_K[(ii * 6 + k) * wsB + tid] = R(0.0);
#endif
            }}
#if FG_HAS_BEAM_CONTACT
            {{
                for (int s = 0; s < FG_N_BEAMS; ++s) {{
                    const int* bm = beam_meta_i + s * 7;
                    if (bm[5] == 0) continue;
                    int body_b = bm[1], E_n = bm[2], node_off = bm[4];
                    int n_int_b = (body_b < 0) ? E_n : (E_n - 1);
                    real_t r_node = beam_static_f[s * 17 + 14];
                    for (int j = 0; j < n_int_b; ++j) {{
                        int nid = beam_nodes_flat[node_off + 1 + j];
                        int rel_id = nid - FG_P;
                        real_t px = fg_get_x(x_cur, x_str, nid, 0);
                        real_t py = fg_get_x(x_cur, x_str, nid, 1);
                        real_t pz = fg_get_x(x_cur, x_str, nid, 2);
                        SdfHit q = sdf_world_query(px, py, pz, sdf_buf);
                        real_t pen = r_max(r_node - q.phi, R(0.0));
                        if (pen > R(0.0)) {{
                            int mid = q.mat_id;
                            if (mid < 0) mid = 0;
                            if (mid >= FG_N_MATS) mid = FG_N_MATS - 1;
                            const real_t* mp = mat_table_f + mid * 9;
                            real_t kw = mp[7] * R(0.20), cw = R(4.0);
                            real_t vel[3] = {{
                                fg_get_v(v_cur, v_str, nid, 0),
                                fg_get_v(v_cur, v_str, nid, 1),
                                fg_get_v(v_cur, v_str, nid, 2)
                            }};
                            real_t vn = dot3(vel, q.normal);
                            real_t fn = r_max(kw * pen - cw * vn, R(0.0));
                            if (fn > R(0.0)) {{
                                real_t vt[3] = {{vel[0] - vn*q.normal[0], vel[1] - vn*q.normal[1], vel[2] - vn*q.normal[2]}};
                                real_t vtn = norm3(vt);
                                const real_t vreg = R(0.015);
                                real_t muw = R(0.25) * mp[6];
                                real_t th = r_tanh(vtn / vreg);
                                real_t inv_vt = (vtn > EPS_SAFE) ? (th / vtn) : (R(1.0) / vreg);
                                real_t ft[3] = {{-muw * fn * vt[0] * inv_vt, -muw * fn * vt[1] * inv_vt, -muw * fn * vt[2] * inv_vt}};
                                real_t ftot[3] = {{fn * q.normal[0] + ft[0], fn * q.normal[1] + ft[1], fn * q.normal[2] + ft[2]}};
                                if (FG_IMPLICIT_CONTACT) {{
                                    real_t cte = (muw * fn / vreg) * r_max(R(1.0) - th * th, R(0.0));
#if FG_NEWTON_ITERS <= 1
                                    for (int c = 0; c < 3; ++c) ftot[c] += cw * vn * q.normal[c] + cte * vt[c];
#endif
                                    real_t wni = h * (h * kw + cw);
                                    real_t wti = h * cte;
                                    const real_t* n = q.normal;
                                    ws_int_K[(rel_id*6 + 0)*wsB + tid] += wni*n[0]*n[0] + wti*(R(1.0) - n[0]*n[0]);
                                    ws_int_K[(rel_id*6 + 1)*wsB + tid] += (wni - wti)*n[0]*n[1];
                                    ws_int_K[(rel_id*6 + 2)*wsB + tid] += (wni - wti)*n[0]*n[2];
                                    ws_int_K[(rel_id*6 + 3)*wsB + tid] += wni*n[1]*n[1] + wti*(R(1.0) - n[1]*n[1]);
                                    ws_int_K[(rel_id*6 + 4)*wsB + tid] += (wni - wti)*n[1]*n[2];
                                    ws_int_K[(rel_id*6 + 5)*wsB + tid] += wni*n[2]*n[2] + wti*(R(1.0) - n[2]*n[2]);
                                }}
                                for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, nid, c, tid, wsB) += h * ftot[c];
                            }}
                        }}
                    }}
                }}
            }}
#endif
#if FG_ENABLE_SELF_CONTACT && (FG_N_BEAMS > 1) && (FG_N_INT >= 2)
            {{
                real_t e_sum = R(0.0);
                const real_t delta = R(0.002);
                const real_t k1 = R(15.0) / delta;
                for (int i = 0; i < FG_N_INT; ++i) {{
                    int bi = int_beam_owner[i];
                    real_t ri = int_node_radii[i];
                    real_t pi[3] = {{
                        fg_get_x(x_cur, x_str, FG_P + i, 0),
                        fg_get_x(x_cur, x_str, FG_P + i, 1),
                        fg_get_x(x_cur, x_str, FG_P + i, 2)
                    }};
                    for (int j = i + 1; j < FG_N_INT; ++j) {{
                        if (int_beam_owner[j] == bi) continue;
                        real_t two_h = ri + int_node_radii[j];
                        real_t cutoff = two_h + delta;
                        real_t dx = pi[0] - fg_get_x(x_cur, x_str, FG_P + j, 0);
                        real_t dy = pi[1] - fg_get_x(x_cur, x_str, FG_P + j, 1);
                        real_t dz = pi[2] - fg_get_x(x_cur, x_str, FG_P + j, 2);
                        real_t d2 = dx*dx + dy*dy + dz*dz;
                        if (d2 >= cutoff * cutoff) continue;
                        real_t d = r_max(r_sqrt(d2), R(1e-9));
                        real_t n[3] = {{dx / d, dy / d, dz / d}};
                        real_t inner = r_max(two_h - delta, R(1e-6));
                        real_t gap = two_h - d;
                        real_t e_p, f_mag, k_rad;
                        if (d <= inner) {{
                            e_p = R(0.5) * sc_stiffness * gap * gap;
                            f_mag = sc_stiffness * gap;
                            k_rad = sc_stiffness;
                        }} else {{
                            real_t z = r_clamp(k1 * gap, R(-40.0), R(40.0));
                            real_t softp = ((z > R(20.0)) ? z : r_log1p(r_exp(z))) / k1;
                            real_t sig = R(1.0) / (R(1.0) + r_exp(-z));
                            e_p = R(0.5) * sc_stiffness * softp * softp;
                            f_mag = sc_stiffness * softp * sig;
                            k_rad = sc_stiffness * (sig * sig + k1 * softp * sig * (R(1.0) - sig));
                        }}
                        e_sum += e_p;
                        real_t hkr = h * h * k_rad;
                        for (int c = 0; c < 3; ++c) {{
                            rhs_at(ws_rhs, FG_P + i, c, tid, wsB) += h * f_mag * n[c];
                            rhs_at(ws_rhs, FG_P + j, c, tid, wsB) -= h * f_mag * n[c];
                        }}
                        real_t k00 = hkr*n[0]*n[0], k01 = hkr*n[0]*n[1], k02 = hkr*n[0]*n[2];
                        real_t k11 = hkr*n[1]*n[1], k12 = hkr*n[1]*n[2], k22 = hkr*n[2]*n[2];
                        ws_int_K[(i*6+0)*wsB+tid] += k00; ws_int_K[(j*6+0)*wsB+tid] += k00;
                        ws_int_K[(i*6+1)*wsB+tid] += k01; ws_int_K[(j*6+1)*wsB+tid] += k01;
                        ws_int_K[(i*6+2)*wsB+tid] += k02; ws_int_K[(j*6+2)*wsB+tid] += k02;
                        ws_int_K[(i*6+3)*wsB+tid] += k11; ws_int_K[(j*6+3)*wsB+tid] += k11;
                        ws_int_K[(i*6+4)*wsB+tid] += k12; ws_int_K[(j*6+4)*wsB+tid] += k12;
                        ws_int_K[(i*6+5)*wsB+tid] += k22; ws_int_K[(j*6+5)*wsB+tid] += k22;
                    }}
                }}
                sc_energy[e] = e_sum;
            }}
#endif
        }}
#endif

        // -----------------------------------------------------------------
        // 6. Optional CondensedBundleRom Super-Elements
        // -----------------------------------------------------------------
#if FG_N_ROM > 0
        for (int rb_i = 0; rb_i < FG_N_ROM; ++rb_i) {{
            const int* rmi = rom_meta_i + rb_i * 6;
            int ba = rmi[0], bb = rmi[1];
            bool cubic_nl = (rmi[2] != 0), con_en = (rmi[3] != 0);
            int n_uv = rmi[4], uv_off = rmi[5];
            // Layout per ROM: rest_len, ra, rb, nl_alpha, bow_r, mid_arch(3), u_rest(12), K(144), M(144) = 308
            const real_t* rmf = rom_static_f + rb_i * 308;
            real_t rest_len = rmf[0], ra = rmf[1], rb = rmf[2], nl_alpha = rmf[3], bow_r = rmf[4];
            const real_t* mid_arch = rmf + 5;
            const real_t* u_rest = rmf + 8;
            const real_t* K12 = rmf + 20;
            const real_t* M12 = rmf + 164;

            real_t pa[3] = {{fg_get_x(x_cur, x_str, ba, 0), fg_get_x(x_cur, x_str, ba, 1), fg_get_x(x_cur, x_str, ba, 2)}};
            real_t pb[3] = {{fg_get_x(x_cur, x_str, bb, 0), fg_get_x(x_cur, x_str, bb, 1), fg_get_x(x_cur, x_str, bb, 2)}};
            real_t qa[4] = {{fg_get_x(x_cur, x_str, ba, 3), fg_get_x(x_cur, x_str, ba, 4), fg_get_x(x_cur, x_str, ba, 5), fg_get_x(x_cur, x_str, ba, 6)}};
            real_t qb[4] = {{fg_get_x(x_cur, x_str, bb, 3), fg_get_x(x_cur, x_str, bb, 4), fg_get_x(x_cur, x_str, bb, 5), fg_get_x(x_cur, x_str, bb, 6)}};
            real_t center[3], r_mid[4], inv_r[4];
            midpoint_frame(pa, pb, qa, qb, rest_len, center, r_mid);
            qconj(r_mid, inv_r);
            real_t Rm[9]; qto_mat(r_mid, Rm);

            real_t dpa[3] = {{pa[0]-center[0], pa[1]-center[1], pa[2]-center[2]}};
            real_t dpb[3] = {{pb[0]-center[0], pb[1]-center[1], pb[2]-center[2]}};
            real_t qra[4], qrb[4], du[12];
            qmul(inv_r, qa, qra); qmul(inv_r, qb, qrb);
            qrot(inv_r, dpa, du + 0); qlog(qra, du + 3);
            qrot(inv_r, dpb, du + 6); qlog(qrb, du + 9);
            for (int k = 0; k < 12; ++k) du[k] -= u_rest[k];

            real_t nl_fac = R(1.0);
            if (cubic_nl) {{
                real_t dx0 = du[6]-du[0], dx1 = du[7]-du[1], dx2 = du[8]-du[2];
                nl_fac = R(1.0) + nl_alpha * (dx0*dx0 + dx1*dx1 + dx2*dx2);
            }}
            nl_fac *= beam_stiff_scale[e];
            real_t cM = R(1.0) + h * ra, cK = (h * rb + h * h) * nl_fac;
            real_t vg[12] = {{
                v_at_c(v_soa, ba, 0, e, B) + h*grav[0], v_at_c(v_soa, ba, 1, e, B) + h*grav[1], v_at_c(v_soa, ba, 2, e, B) + h*grav[2],
                v_at_c(v_soa, ba, 3, e, B),             v_at_c(v_soa, ba, 4, e, B),             v_at_c(v_soa, ba, 5, e, B),
                v_at_c(v_soa, bb, 0, e, B) + h*grav[0], v_at_c(v_soa, bb, 1, e, B) + h*grav[1], v_at_c(v_soa, bb, 2, e, B) + h*grav[2],
                v_at_c(v_soa, bb, 3, e, B),             v_at_c(v_soa, bb, 4, e, B),             v_at_c(v_soa, bb, 5, e, B),
            }};
            real_t vk_loc[12];
#if FG_NEWTON_ITERS > 1
            for (int c = 0; c < 6; ++c) {{
                real_t vka = fg_get_v(v_cur, v_str, ba, c);
                real_t vkb = fg_get_v(v_cur, v_str, bb, c);
                vg[c]     -= cM * vka;
                vg[6 + c] -= cM * vkb;
            }}
            for (int sl = 0; sl < 4; ++sl) {{
                int b_sl = (sl < 2) ? ba : bb;
                int c_off = (sl & 1) * 3;
                real_t vw0 = fg_get_v(v_cur, v_str, b_sl, c_off + 0);
                real_t vw1 = fg_get_v(v_cur, v_str, b_sl, c_off + 1);
                real_t vw2 = fg_get_v(v_cur, v_str, b_sl, c_off + 2);
                for (int i = 0; i < 3; ++i) {{
                    vk_loc[sl*3+i] = Rm[0*3+i]*vw0 + Rm[1*3+i]*vw1 + Rm[2*3+i]*vw2;
                }}
            }}
#endif
            real_t v_loc[12];
            for (int sl = 0; sl < 4; ++sl) {{
                for (int i = 0; i < 3; ++i) {{
                    v_loc[sl*3+i] = Rm[0*3+i]*vg[sl*3+0] + Rm[1*3+i]*vg[sl*3+1] + Rm[2*3+i]*vg[sl*3+2];
                }}
            }}
            real_t f_loc[12];
            real_t cDamp_rom = h * rb * nl_fac;
            for (int r = 0; r < 12; ++r) {{
                real_t s = R(0.0);
                for (int c = 0; c < 12; ++c) {{
                    s += M12[r*12+c]*v_loc[c] - h * nl_fac * K12[r*12+c]*du[c];
#if FG_NEWTON_ITERS > 1
                    s -= cDamp_rom * K12[r*12+c] * vk_loc[c];
#endif
                }}
                f_loc[r] = s;
            }}
            real_t rhs12[12];
            for (int sl = 0; sl < 4; ++sl) {{
                for (int i = 0; i < 3; ++i) {{
                    rhs12[sl*3+i] = Rm[i*3+0]*f_loc[sl*3+0] + Rm[i*3+1]*f_loc[sl*3+1] + Rm[i*3+2]*f_loc[sl*3+2];
                }}
            }}
            // World endA_12x12 = diag(R,R,R,R) @ ((1+h*ra)*M12 + (h*rb+h^2)*nl_fac*K12) @ diag(R^T,...)
            real_t Aaa[36], Aab[36], Abb[36];
            auto rot_block_6 = [&](int r0, int c0, real_t out[36]) {{
                for (int br = 0; br < 2; ++br) {{
                    for (int bc = 0; bc < 2; ++bc) {{
                        real_t tmp3[9];
                        for (int i = 0; i < 3; ++i) {{
                            for (int j = 0; j < 3; ++j) {{
                                real_t s = R(0.0);
                                for (int k = 0; k < 3; ++k) {{
                                    int gr = r0 + br*3 + k, gc = c0 + bc*3 + j;
                                    s += Rm[i*3+k] * (cM * M12[gr*12+gc] + cK * K12[gr*12+gc]);
                                }}
                                tmp3[i*3+j] = s;
                            }}
                        }}
                        for (int i = 0; i < 3; ++i) {{
                            for (int j = 0; j < 3; ++j) {{
                                out[(br*3+i)*6 + (bc*3+j)] = tmp3[i*3+0]*Rm[j*3+0] + tmp3[i*3+1]*Rm[j*3+1] + tmp3[i*3+2]*Rm[j*3+2];
                            }}
                        }}
                    }}
                }}
            }};
            rot_block_6(0, 0, Aaa);
            rot_block_6(0, 6, Aab);
            rot_block_6(6, 6, Abb);

            if (con_en && n_uv > 0) {{
                real_t arch_w[3]; qrot(r_mid, mid_arch, arch_w);
                real_t va0[3] = {{fg_get_v(v_cur, v_str, ba, 0), fg_get_v(v_cur, v_str, ba, 1), fg_get_v(v_cur, v_str, ba, 2)}};
                real_t vb0[3] = {{fg_get_v(v_cur, v_str, bb, 0), fg_get_v(v_cur, v_str, bb, 1), fg_get_v(v_cur, v_str, bb, 2)}};
                for (int ui = 0; ui < n_uv; ++ui) {{
                    real_t u_p = rom_uv_f[uv_off + ui];
                    real_t w0 = R(1.0) - u_p, w1 = u_p, bw = R(4.0) * w0 * w1;
                    real_t pu[3] = {{w0*pa[0]+w1*pb[0]+bw*arch_w[0], w0*pa[1]+w1*pb[1]+bw*arch_w[1], w0*pa[2]+w1*pb[2]+bw*arch_w[2]}};
                    SdfHit qs = sdf_world_query(pu[0], pu[1], pu[2], sdf_buf);
                    real_t pen = r_max(bow_r - qs.phi, R(0.0));
                    if (pen > R(0.0)) {{
                        int mid = qs.mat_id;
                        if (mid < 0) mid = 0;
                        if (mid >= FG_N_MATS) mid = FG_N_MATS - 1;
                        const real_t* mp = mat_table_f + mid * 9;
                        real_t ku = mp[7] * R(0.25), cu = R(4.0);
                        real_t vu[3] = {{w0*va0[0]+w1*vb0[0], w0*va0[1]+w1*vb0[1], w0*va0[2]+w1*vb0[2]}};
                        real_t vnu = dot3(vu, qs.normal);
                        real_t fnu = r_max(ku * pen - cu * vnu, R(0.0));
                        real_t vtu[3] = {{vu[0]-vnu*qs.normal[0], vu[1]-vnu*qs.normal[1], vu[2]-vnu*qs.normal[2]}};
                        real_t vtm = norm3(vtu);
                        real_t muu = R(0.25) * mp[6];
                        real_t inv_vt = R(1.0) / r_max(vtm, R(0.015));
                        real_t fu[3] = {{
                            fnu*qs.normal[0] - muu*fnu*vtu[0]*inv_vt,
                            fnu*qs.normal[1] - muu*fnu*vtu[1]*inv_vt,
                            fnu*qs.normal[2] - muu*fnu*vtu[2]*inv_vt,
                        }};
                        if (FG_IMPLICIT_CONTACT) {{
                            real_t ctu = (vtm <= R(0.015)) ? (muu * fnu / R(0.015)) : R(0.0);
#if FG_NEWTON_ITERS <= 1
                            for (int c = 0; c < 3; ++c) fu[c] += cu * vnu * qs.normal[c] + ctu * vtu[c];
#endif
                            real_t wnu = h * (h * ku + cu), wtu = h * ctu;
                            for (int r = 0; r < 3; ++r) {{
                                for (int c = 0; c < 3; ++c) {{
                                    real_t nn = qs.normal[r] * qs.normal[c];
                                    real_t id = (r == c) ? R(1.0) : R(0.0);
                                    real_t kij = wnu * nn + wtu * (id - nn);
                                    Aaa[r*6+c] += (w0*w0) * kij;
                                    Aab[r*6+c] += (w0*w1) * kij;
                                    Abb[r*6+c] += (w1*w1) * kij;
                                }}
                            }}
                        }}
                        for (int c = 0; c < 3; ++c) {{
                            rhs12[0 + c] += w0 * h * fu[c];
                            rhs12[6 + c] += w1 * h * fu[c];
                        }}
                    }}
                }}
            }}
            for (int c = 0; c < 6; ++c) {{
                rhs_at(ws_rhs, ba, c, tid, wsB) += rhs12[c];
                rhs_at(ws_rhs, bb, c, tid, wsB) += rhs12[6 + c];
            }}
            scatter_rigid_sym6(ws_schur_A, tid, wsB, ba, body_meta_i, Aaa);
            scatter_rigid_sym6(ws_schur_A, tid, wsB, bb, body_meta_i, Abb);
            scatter_rigid_off6(ws_schur_A, tid, wsB, ba, bb, body_meta_i, Aab);
        }}
#endif

        // -----------------------------------------------------------------
        // 7. Stage 1: Exact O(1)-Register Beam Assembly & Sequential Schur Elimination
        // -----------------------------------------------------------------
#if FG_N_BEAMS > 0
        for (int s = 0; s < FG_N_BEAMS; ++s) {{
            const int* bm = beam_meta_i + s * 7;
            int body_a = bm[0], body_b = bm[1], E_n = bm[2];
            int elem_off = bm[3], node_off = bm[4], z_slot_off = bm[6];
            bool is_cant = (body_b < 0);
            const real_t* ca = beam_static_f + s * 17;
            const real_t* cb = ca + 7;
            real_t bm_ra = ca[15], bm_rb = ca[16];
            real_t e_scale = beam_stiff_scale[e];

            // Element 0
            int n0 = beam_nodes_flat[node_off + 0];
            int n1 = beam_nodes_flat[node_off + 1];
            real_t x0[7], x1[7], v0_n[6], v1_n[6], v0_k[6], v1_k[6];
            #pragma unroll
            for (int c = 0; c < 7; ++c) {{
                x0[c] = fg_get_x(x_cur, x_str, n0, c);
                x1[c] = fg_get_x(x_cur, x_str, n1, c);
            }}
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                v0_n[c] = v_at_c(v_soa, n0, c, e, B);
                v1_n[c] = v_at_c(v_soa, n1, c, e, B);
#if FG_NEWTON_ITERS > 1
                v0_k[c] = fg_get_v(v_cur, v_str, n0, c);
                v1_k[c] = fg_get_v(v_cur, v_str, n1, c);
#else
                v0_k[c] = R(0.0);
                v1_k[c] = R(0.0);
#endif
            }}

            const real_t* ef0 = elem_static_f + elem_off * 91;
            real_t r0_e[6], r1_e[6], A00[36], A01[36], A11[36];
            fg_eval_beam_elem(
                x0, x1, v0_n, v1_n, v0_k, v1_k, grav,
                ca, true, cb, (!is_cant && E_n == 1),
                ef0, h, baked_dt, e_scale, bm_ra, bm_rb,
                r0_e, r1_e, A00, A01, A11
            );
            for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_a, c, tid, wsB) += r0_e[c];

            if (!is_cant && E_n == 1) {{
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, tid, wsB) += r1_e[c];
                scatter_rigid_sym6(ws_schur_A, tid, wsB, body_a, body_meta_i, A00);
                scatter_rigid_sym6(ws_schur_A, tid, wsB, body_b, body_meta_i, A11);
                scatter_rigid_off6(ws_schur_A, tid, wsB, body_a, body_b, body_meta_i, A01);
                continue;
            }}

            int m_int = is_cant ? E_n : (E_n - 1);
            real_t endA_aa[36], C_a[36], D_cur[36], endr_a[6], r_cur[6], prev_r1_e[6];
            #pragma unroll
            for (int i = 0; i < 36; ++i) {{ endA_aa[i] = A00[i]; C_a[i] = A01[i]; D_cur[i] = A11[i]; }}
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                endr_a[c] = R(0.0);
                r_cur[c] = rhs_at(ws_rhs, n1, c, tid, wsB) + r1_e[c];
                prev_r1_e[c] = r1_e[c];
            }}

            real_t endA_ab[36], endA_bb[36], endr_b[6];
            for (int ii = 0; ii < m_int; ++ii) {{
                int nid_cur = beam_nodes_flat[node_off + 1 + ii];
                int rel_cur = nid_cur - FG_P;
                bool has_next_elem = (!is_cant) || (ii < E_n - 1);

                real_t rhs1_next[6], U_i[36], A11_next[36];
                real_t rhs0_next_raw[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
                if (has_next_elem) {{
                    int na = nid_cur;
                    int nb = beam_nodes_flat[node_off + 2 + ii];
                    real_t xa[7], xb[7], va_n[6], vb_n[6], va_k[6], vb_k[6];
                    #pragma unroll
                    for (int c = 0; c < 7; ++c) {{
                        xa[c] = fg_get_x(x_cur, x_str, na, c);
                        xb[c] = fg_get_x(x_cur, x_str, nb, c);
                    }}
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        va_n[c] = v_at_c(v_soa, na, c, e, B);
                        vb_n[c] = v_at_c(v_soa, nb, c, e, B);
#if FG_NEWTON_ITERS > 1
                        va_k[c] = fg_get_v(v_cur, v_str, na, c);
                        vb_k[c] = fg_get_v(v_cur, v_str, nb, c);
#else
                        va_k[c] = R(0.0);
                        vb_k[c] = R(0.0);
#endif
                    }}
                    const real_t* efn = elem_static_f + (elem_off + ii + 1) * 91;
                    real_t A00_next[36];
                    fg_eval_beam_elem(
                        xa, xb, va_n, vb_n, va_k, vb_k, grav,
                        ca, false, cb, (!is_cant && ii == m_int - 1),
                        efn, h, baked_dt, e_scale, bm_ra, bm_rb,
                        rhs0_next_raw, rhs1_next, A00_next, U_i, A11_next
                    );
                    for (int c = 0; c < 6; ++c) r_cur[c] += rhs0_next_raw[c];
                    for (int k = 0; k < 36; ++k) D_cur[k] += A00_next[k];
                    if (!is_cant && ii == m_int - 1) {{
                        for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, tid, wsB) += rhs1_next[c];
                    }}
                }}

#if FG_NEWTON_ITERS > 1
                for (int c = 0; c < 6; ++c) {{
                    real_t raw_nid = rhs_at(ws_rhs, nid_cur, c, tid, wsB) + prev_r1_e[c] + rhs0_next_raw[c];
                    res_sq += raw_nid * raw_nid;
                    prev_r1_e[c] = has_next_elem ? rhs1_next[c] : R(0.0);
                }}
#endif

                if (FG_HAS_BEAM_CONTACT || FG_ENABLE_SELF_CONTACT) {{
                    real_t k00 = ws_int_K[(rel_cur*6+0)*wsB+tid];
                    real_t k01 = ws_int_K[(rel_cur*6+1)*wsB+tid];
                    real_t k02 = ws_int_K[(rel_cur*6+2)*wsB+tid];
                    real_t k11 = ws_int_K[(rel_cur*6+3)*wsB+tid];
                    real_t k12 = ws_int_K[(rel_cur*6+4)*wsB+tid];
                    real_t k22 = ws_int_K[(rel_cur*6+5)*wsB+tid];
                    D_cur[0*6+0] += k00; D_cur[0*6+1] += k01; D_cur[0*6+2] += k02;
                    D_cur[1*6+0] += k01; D_cur[1*6+1] += k11; D_cur[1*6+2] += k12;
                    D_cur[2*6+0] += k02; D_cur[2*6+1] += k12; D_cur[2*6+2] += k22;
                }}

                real_t L6[21];
                if (!chol6_factor(D_cur, L6)) {{
                    env_failed = true;
                    break;
                }}
                real_t p_i[6], Q_a[36], Q_u[36];
                chol6_solve_vec(L6, r_cur, p_i);
                chol6_solve_mat6_trans(L6, C_a, Q_a);
                if (has_next_elem) {{
                    chol6_solve_mat6(L6, U_i, Q_u);
                }} else {{
                    #pragma unroll
                    for (int k = 0; k < 36; ++k) Q_u[k] = R(0.0);
                }}

                // Store (p_i[6], Q_a[36], Q_u[36]) into coalesced SoA workspace for Stage 3
                int zbase = (z_slot_off + ii) * 78;
                #pragma unroll
                for (int c = 0; c < 6; ++c) ws_beam_z[(zbase + c) * wsB + tid] = p_i[c];
                for (int k = 0; k < 36; ++k) ws_beam_z[(zbase + 6 + k) * wsB + tid] = Q_a[k];
                if (has_next_elem) {{
                    for (int k = 0; k < 36; ++k) ws_beam_z[(zbase + 42 + k) * wsB + tid] = Q_u[k];
                }}

                // Update endA_aa -= C_a @ Q_a, endr_a -= C_a @ p_i
                real_t tmp6[36];
                mat6x6_mul(C_a, Q_a, tmp6);
                for (int k = 0; k < 36; ++k) endA_aa[k] -= tmp6[k];
                for (int r = 0; r < 6; ++r) {{
                    real_t acc = R(0.0);
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) acc += C_a[r * 6 + c] * p_i[c];
                    endr_a[r] -= acc;
                }}

                if (ii < m_int - 1) {{
                    int nid_next = beam_nodes_flat[node_off + 2 + ii];
                    real_t C_next[36], UtQu[36];
                    mat6x6_mul(C_a, Q_u, C_next);
                    mat6x6_trans_mul(U_i, Q_u, UtQu);
                    for (int k = 0; k < 36; ++k) {{
                        C_a[k] = -C_next[k];
                        D_cur[k] = A11_next[k] - UtQu[k];
                    }}
                    for (int r = 0; r < 6; ++r) {{
                        real_t acc = R(0.0);
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) acc += U_i[c * 6 + r] * p_i[c];
                        r_cur[r] = (rhs_at(ws_rhs, nid_next, r, tid, wsB) + rhs1_next[r]) - acc;
                    }}
                }} else if (!is_cant) {{
                    real_t CaQu[36], UtQu[36];
                    mat6x6_mul(C_a, Q_u, CaQu);
                    mat6x6_trans_mul(U_i, Q_u, UtQu);
                    for (int k = 0; k < 36; ++k) {{
                        endA_ab[k] = -CaQu[k];
                        endA_bb[k] = A11_next[k] - UtQu[k];
                    }}
                    for (int r = 0; r < 6; ++r) {{
                        real_t acc = R(0.0);
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) acc += U_i[c * 6 + r] * p_i[c];
                        endr_b[r] = -acc;
                    }}
                }}
            }}

            if (env_failed) break;
#if FG_NEWTON_ITERS > 1
            for (int c = 0; c < 6; ++c) ws_endr[(body_a * 6 + c) * wsB + tid] += endr_a[c];
#else
            for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_a, c, tid, wsB) += endr_a[c];
#endif
            scatter_rigid_sym6(ws_schur_A, tid, wsB, body_a, body_meta_i, endA_aa);
            if (!is_cant) {{
#if FG_NEWTON_ITERS > 1
                for (int c = 0; c < 6; ++c) ws_endr[(body_b * 6 + c) * wsB + tid] += endr_b[c];
#else
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, tid, wsB) += endr_b[c];
#endif
                scatter_rigid_sym6(ws_schur_A, tid, wsB, body_b, body_meta_i, endA_bb);
                scatter_rigid_off6(ws_schur_A, tid, wsB, body_a, body_b, body_meta_i, endA_ab);
            }}
        }}
#endif

#if FG_NEWTON_ITERS > 1
        // Finish uneliminated rigid residual norm & check acceptance / step damping
        for (int p = 0; p < FG_P; ++p) {{
            bool is_free_p = (body_meta_i[p] == 0);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                if (is_free_p) {{
                    real_t rr = rhs_at(ws_rhs, p, c, tid, wsB);
                    res_sq += rr * rr;
                }}
                rhs_at(ws_rhs, p, c, tid, wsB) += ws_endr[(p * 6 + c) * wsB + tid];
            }}
        }}
        real_t res_norm = r_sqrt(res_sq);
        bool valid_eval = (!env_failed) && r_isfinite(res_norm);
        if (!valid_eval && eval_i == 0) {{
            env_failed = true;
            break;
        }}
        bool is_accepted = valid_eval && (prev_res < R(0.0) || res_norm <= prev_res * RES_GROW_SLACK);
        if (!is_accepted) {{
            if (ls_halvings < 6) {{
                env_failed = false;
                ls_halvings += 1;
                for (int d = 0; d < FG_D; ++d) {{
                    bool is_fix = (d < FG_P) && (body_meta_i[d] != 0);
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        ws_v_k[(d * 6 + c) * wsB + tid] = is_fix
                            ? R(0.0)
                            : R(0.5) * (ws_v_k[(d * 6 + c) * wsB + tid] + ws_v_prev[(d * 6 + c) * wsB + tid]);
                    }}
                }}
                fg_update_x_trial_from_vk(e, B, tid, wsB, h, body_meta_i, rest_poses, x_soa, ws_v_k, ws_x_trial);
                continue;
            }} else {{
                env_failed = false;
                for (int d = 0; d < FG_D; ++d) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        ws_v_k[(d * 6 + c) * wsB + tid] = ws_v_prev[(d * 6 + c) * wsB + tid];
                    }}
                }}
                fg_update_x_trial_from_vk(e, B, tid, wsB, h, body_meta_i, rest_poses, x_soa, ws_v_k, ws_x_trial);
                break;
            }}
        }}
        prev_res = res_norm;
        ls_halvings = 0;
        for (int d = 0; d < FG_D; ++d) {{
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                ws_v_prev[(d * 6 + c) * wsB + tid] = ws_v_k[(d * 6 + c) * wsB + tid];
            }}
        }}
        if (res_norm < NEWTON_RES_TOL || newton_steps_taken >= FG_NEWTON_ITERS) {{
            break;
        }}
#endif

        // -----------------------------------------------------------------
        // 8. Stage 2: Adaptive Rigid Schur Cholesky Solve
        // -----------------------------------------------------------------
#if FG_N_FREE > 0
        if (!env_failed) {{
#if FG_ROUTE_PAIRS
            {{
                const int* pair_bodies = body_meta_i + 4 * FG_P + FG_N_FREE;
                for (int pid = 0; pid < FG_N_PAIRS; ++pid) {{
                    int ba = pair_bodies[pid * 2 + 0];
                    int bb = pair_bodies[pid * 2 + 1];
                    real_t S12[78], r12[12];
                    for (int k = 0; k < 78; ++k) S12[k] = ws_schur_A[(pid * 78 + k) * wsB + tid];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        r12[c] = rhs_at(ws_rhs, ba, c, tid, wsB);
                        r12[6 + c] = rhs_at(ws_rhs, bb, c, tid, wsB);
                    }}
                    if (!chol_packed_solve_strided(12, S12, r12, 1)) {{
                        env_failed = true;
                        break;
                    }}
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        rhs_at(ws_rhs, ba, c, tid, wsB) = r12[c];
                        rhs_at(ws_rhs, bb, c, tid, wsB) = r12[6 + c];
                    }}
                }}
            }}
#elif FG_USE_STACK_SCHUR
            {{
                constexpr int S_SZ = (FG_N_FREE_DOF * (FG_N_FREE_DOF + 1)) / 2;
                real_t S_loc[S_SZ];
                real_t r_loc[FG_N_FREE_DOF];
                const int* free_ids = body_meta_i + 2 * FG_P;
                for (int k = 0; k < S_SZ; ++k) S_loc[k] = ws_schur_A[k * wsB + tid];
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) r_loc[fi * 6 + c] = rhs_at(ws_rhs, p, c, tid, wsB);
                }}
                if (!chol_packed_solve_strided(FG_N_FREE_DOF, S_loc, r_loc, 1)) {{
                    env_failed = true;
                }} else {{
                    for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                        int p = free_ids[fi];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, tid, wsB) = r_loc[fi * 6 + c];
                    }}
                }}
            }}
#else
            {{
                const int* free_ids = body_meta_i + 2 * FG_P;
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_schur_r[(fi * 6 + c) * wsB + tid] = rhs_at(ws_rhs, p, c, tid, wsB);
                }}
                if (!chol_packed_solve_strided(FG_N_FREE_DOF, ws_schur_A + tid, ws_schur_r + tid, wsB)) {{
                    env_failed = true;
                }} else {{
                    for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                        int p = free_ids[fi];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, tid, wsB) = ws_schur_r[(fi * 6 + c) * wsB + tid];
                    }}
                }}
            }}
#endif
        }}
#endif

        // Zero fixed body slots in ws_rhs[0..P-1]
        for (int p = 0; p < FG_P; ++p) {{
            if (body_meta_i[p] != 0) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, tid, wsB) = R(0.0);
            }}
        }}

        // -----------------------------------------------------------------
        // 9. Stage 3: Beam Interior Back-Substitution
        // -----------------------------------------------------------------
#if FG_N_BEAMS > 0 && FG_N_INT > 0
        if (!env_failed) {{
            for (int s = 0; s < FG_N_BEAMS; ++s) {{
                const int* bm = beam_meta_i + s * 7;
                int body_a = bm[0], body_b = bm[1], E_n = bm[2], node_off = bm[4], z_slot_off = bm[6];
                bool is_cant = (body_b < 0);
                int m_int = is_cant ? E_n : (E_n - 1);
                if (m_int <= 0) continue;

                real_t va[6], v_next[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{
                    va[c] = rhs_at(ws_rhs, body_a, c, tid, wsB);
                    v_next[c] = is_cant ? R(0.0) : rhs_at(ws_rhs, body_b, c, tid, wsB);
                }}
                for (int ii = m_int - 1; ii >= 0; --ii) {{
                    int nid = beam_nodes_flat[node_off + 1 + ii];
                    int zbase = (z_slot_off + ii) * 78;
                    bool has_next = (!is_cant) || (ii < m_int - 1);
                    real_t vi[6];
                    for (int r = 0; r < 6; ++r) {{
                        real_t val = ws_beam_z[(zbase + r) * wsB + tid];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) {{
                            val -= ws_beam_z[(zbase + 6 + r * 6 + c) * wsB + tid] * va[c];
                        }}
                        if (has_next) {{
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) {{
                                val -= ws_beam_z[(zbase + 42 + r * 6 + c) * wsB + tid] * v_next[c];
                            }}
                        }}
                        vi[r] = val;
                    }}
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        rhs_at(ws_rhs, nid, c, tid, wsB) = vi[c];
                        v_next[c] = vi[c];
                    }}
                }}
            }}
        }}
#endif

#if FG_NEWTON_ITERS > 1
        if (env_failed) {{
            if (newton_steps_taken > 0) {{
                env_failed = false;
                for (int d = 0; d < FG_D; ++d) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_v_k[(d * 6 + c) * wsB + tid] = ws_v_prev[(d * 6 + c) * wsB + tid];
                }}
                fg_update_x_trial_from_vk(e, B, tid, wsB, h, body_meta_i, rest_poses, x_soa, ws_v_k, ws_x_trial);
            }}
            break;
        }}
        for (int d = 0; d < FG_D; ++d) {{
            bool is_fix = (d < FG_P) && (body_meta_i[d] != 0);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                real_t dv_dc = rhs_at(ws_rhs, d, c, tid, wsB);
                if (!r_isfinite(dv_dc)) env_failed = true;
                ws_v_k[(d * 6 + c) * wsB + tid] = is_fix ? R(0.0) : (ws_v_k[(d * 6 + c) * wsB + tid] + dv_dc);
            }}
        }}
        if (env_failed) {{
            if (newton_steps_taken > 0) {{
                env_failed = false;
                for (int d = 0; d < FG_D; ++d) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_v_k[(d * 6 + c) * wsB + tid] = ws_v_prev[(d * 6 + c) * wsB + tid];
                }}
                fg_update_x_trial_from_vk(e, B, tid, wsB, h, body_meta_i, rest_poses, x_soa, ws_v_k, ws_x_trial);
            }}
            break;
        }}
        newton_steps_taken += 1;
        fg_update_x_trial_from_vk(e, B, tid, wsB, h, body_meta_i, rest_poses, x_soa, ws_v_k, ws_x_trial);
        }}  // end Newton loop

        // Finiteness check + commit converged (ws_v_k, ws_x_trial)
        for (int d = 0; d < FG_D; ++d) {{
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                if (!r_isfinite(ws_v_k[(d * 6 + c) * wsB + tid])) env_failed = true;
            }}
            #pragma unroll
            for (int c = 0; c < 7; ++c) {{
                if (!r_isfinite(ws_x_trial[(d * 7 + c) * wsB + tid])) env_failed = true;
            }}
        }}
        if (env_failed) {{
            failed_mask[e] = 1;
            failed_any[0] = 1;
            break;
        }}
        for (int d = 0; d < FG_D; ++d) {{
            bool is_fixed_body = (d < FG_P) && (body_meta_i[d] != 0);
            if (is_fixed_body) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) v_at(v_soa, d, c, e, B) = R(0.0);
                #pragma unroll
                for (int c = 0; c < 7; ++c) x_at(x_soa, d, c, e, B) = rest_poses[d * 7 + c];
            }} else {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) v_at(v_soa, d, c, e, B) = ws_v_k[(d * 6 + c) * wsB + tid];
                #pragma unroll
                for (int c = 0; c < 7; ++c) x_at(x_soa, d, c, e, B) = ws_x_trial[(d * 7 + c) * wsB + tid];
            }}
        }}
#if FG_N_TENDON_GROUPS > 0
        fg_eval_tendons(
            e, B, tid, wsB, h, x_soa + e, B, v_soa + e, B,
            ten_grp_i, ten_grp_f, ten_meta_i, ten_meta_f, ten_wp_b, ten_wp_l,
            ten_stiff_scale, ten_slack_delta,
            act_state_soa, act_target_soa, ten_tens_soa, ws_rhs,
            ws_ten_sv, false, false, true
        );
#endif
#if FG_N_JOINTS > 0
        fg_eval_joints(
            e, B, tid, wsB, h, body_meta_i, x_soa + e, B, v_soa + e, B,
            jnt_meta_i, jnt_meta_f, jnt_kp_scale, jnt_kd_scale,
            act_state_soa, act_target_soa, jnt_torq_soa, ws_rhs, ws_schur_A,
            false, true
        );
#endif
#if FG_N_SITES > 0
        fg_eval_sites(
            e, B, tid, wsB, h, body_meta_i, mat_table_f, sdf_buf, x_soa + e, B, v_soa + e, B,
            site_meta_i, site_meta_f, site_muf_soa, site_mur_soa, site_mul_soa,
            site_roll_soa, site_backlash_soa, site_statr_soa, site_clutch_soa,
            site_norm_soa, rut_soa, mem_soa, spin_soa, angle_soa, play_soa,
            ws_rhs, ws_schur_A, false, true
        );
#endif
#else
        }}  // end single-step scope

        // Finiteness check + SE(3) exponential map update
        for (int d = 0; d < FG_D; ++d) {{
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                if (!r_isfinite(rhs_at(ws_rhs, d, c, tid, wsB))) env_failed = true;
            }}
            #pragma unroll
            for (int c = 0; c < 7; ++c) {{
                if (!r_isfinite(x_at(x_soa, d, c, e, B))) env_failed = true;
            }}
        }}
        if (env_failed) {{
            failed_mask[e] = 1;
            failed_any[0] = 1;
            break;
        }}

        for (int d = 0; d < FG_D; ++d) {{
            bool is_fixed_body = (d < FG_P) && (body_meta_i[d] != 0);
            if (is_fixed_body) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) v_at(v_soa, d, c, e, B) = R(0.0);
                #pragma unroll
                for (int c = 0; c < 7; ++c) x_at(x_soa, d, c, e, B) = rest_poses[d * 7 + c];
            }} else {{
                real_t vn[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{
                    vn[c] = rhs_at(ws_rhs, d, c, tid, wsB);
                    v_at(v_soa, d, c, e, B) = vn[c];
                }}
                x_at(x_soa, d, 0, e, B) += h * vn[0];
                x_at(x_soa, d, 1, e, B) += h * vn[1];
                x_at(x_soa, d, 2, e, B) += h * vn[2];
                real_t q_old[4] = {{x_at(x_soa, d, 3, e, B), x_at(x_soa, d, 4, e, B), x_at(x_soa, d, 5, e, B), x_at(x_soa, d, 6, e, B)}};
                real_t q_new[4];
                qexp_step(q_old, vn + 3, h, q_new);
                x_at(x_soa, d, 3, e, B) = q_new[0];
                x_at(x_soa, d, 4, e, B) = q_new[1];
                x_at(x_soa, d, 5, e, B) = q_new[2];
                x_at(x_soa, d, 6, e, B) = q_new[3];
            }}
        }}
#endif
    }}
}}
"""
    return header


# ---------------------------------------------------------------------------
# Universal NVRTC GPU Solver Class (Exact GraphSchurSolver Drop-In API)
# ---------------------------------------------------------------------------
class FlexGraphGpuSolver:
    """Universal topology-driven NVRTC GPU solver exposing the exact ``GraphSchurSolver`` API."""

    BLOCK_THREADS: int = 64
    MAX_WS_BYTES: int = 256 * 1024 * 1024  # Cap scratch workspace to 256 MB (exact 4096-env waves on multi-beam graphs)

    def __init__(
        self,
        graph: RigidFlexGraph,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.001,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float64,
        implicit_contact: bool = True,
        use_kelvin_normal: bool = False,
        enable_self_contact: bool = False,
        self_contact_stiffness: float = 1500.0,
        enable_body_collision: bool = False,
        body_collision_k: float = 2500.0,
        body_collision_c: float = 12.0,
        body_collision_mu: float = 0.40,
        world_fixed_inertia: bool | None = None,
        use_cuda_graph: bool = False,
        use_strain_jacobian: bool = False,
        use_geometric_stiffness: bool = False,
        project_corot_hessian_spd: bool = False,
        newton_iters: int = 1,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC driver runtime required for FlexGraphGpuSolver')

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if dtype not in (torch.float64, torch.float32):
            raise ValueError(f'FlexGraphGpuSolver supports float64 or float32, got {dtype}')

        self.graph = graph
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.batch = int(batch)
        self.dt = float(dt)
        self._baked_dt = float(dt)
        self.device = dev
        self.dtype = dtype
        self.active_backend: str = 'gpu_nvrtc'
        self.implicit_contact = bool(implicit_contact)
        self.use_kelvin_normal = bool(use_kelvin_normal)
        self.enable_self_contact = bool(enable_self_contact) or any(
            getattr(b, 'enable_self_contact', False) for b in graph.beams
        )
        self.self_contact_stiffness = float(self_contact_stiffness)
        self.enable_body_collision = bool(enable_body_collision)
        self.body_collision_k = float(body_collision_k)
        self.body_collision_c = float(body_collision_c)
        self.body_collision_mu = float(body_collision_mu)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.use_strain_jacobian = bool(use_strain_jacobian)
        self.use_geometric_stiffness = bool(use_geometric_stiffness)
        self.project_corot_hessian_spd = bool(project_corot_hessian_spd)
        self.newton_iters = max(1, int(newton_iters))
        self._cuda_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}

        has_nonuniform_inertia = any(
            (getattr(b, 'inertia_mat3', None) is not None)
            or (tuple(getattr(b, 'com_local', (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0))
            for b in graph.bodies
        )
        if world_fixed_inertia is not None:
            self.world_fixed_inertia = bool(world_fixed_inertia)
        else:
            default_wfi = (graph.metadata.get('archetype') == 'serpworm') and (not has_nonuniform_inertia)
            self.world_fixed_inertia = bool(graph.metadata.get('world_fixed_inertia', default_wfi))

        self.sparsity = graph.analyze_sparsity()
        self.route = self.sparsity.recommended_route
        self.P = len(graph.bodies)
        self.fixed_mask = torch.tensor([b.fixed for b in graph.bodies], device=self.device, dtype=torch.bool)
        self.free_body_ids = torch.where(~self.fixed_mask)[0]
        self.n_free = int(self.free_body_ids.numel())

        # Optional CondensedBundleRom bundles (computed in FP64 on CPU then packed for GPU)
        self.rom_bundles: list[CondensedBundleRom] = []
        rom_beam_ids: set[int] = set()
        for rg in getattr(graph, 'rom_groups', ()):
            if rg.enabled and rg.body_a >= 0 and rg.body_b >= 0 and rg.beam_indices:
                self.rom_bundles.append(CondensedBundleRom(rg, graph, device=torch.device('cpu'), dtype=torch.float64))
                rom_beam_ids.update(int(idx) for idx in rg.beam_indices)

        # Build exact global node array matching GraphSchurSolver ordering
        poses: list[list[float]] = [list(b.rest_pose_7d) for b in graph.bodies]
        beam_node_lists: list[tuple[int, list[int]]] = []
        int_beam_owner_list: list[int] = []
        int_node_radii_list: list[float] = []
        for sid, beam in enumerate(graph.beams):
            if sid in rom_beam_ids:
                continue
            nds = [int(beam.body_a)]
            n_e = int(beam.n_elem)
            node_r = float(getattr(beam, 'contact_node_radius_m', 0.002))
            if beam.body_b >= 0:
                for j in range(1, n_e):
                    nds.append(len(poses))
                    poses.append(list(beam.node_poses_7d[j]))
                    int_beam_owner_list.append(sid)
                    int_node_radii_list.append(node_r)
                nds.append(int(beam.body_b))
            else:
                for j in range(1, n_e + 1):
                    nds.append(len(poses))
                    poses.append(list(beam.node_poses_7d[j]))
                    int_beam_owner_list.append(sid)
                    int_node_radii_list.append(node_r)
            beam_node_lists.append((sid, nds))

        self.D = len(poses)
        self.n_int = self.D - self.P
        self.n_beams = len(beam_node_lists)
        self.n_actuators = len(graph.actuators)
        self.n_tendons = len(graph.tendons)
        self.n_joints = len(graph.joints)
        self.n_sites = len(graph.contact_sites)

        self._compile_and_allocate(
            poses=poses,
            beam_node_lists=beam_node_lists,
            int_beam_owner_list=int_beam_owner_list,
            int_node_radii_list=int_node_radii_list,
        )

    def _compile_and_allocate(
        self,
        *,
        poses: list[list[float]],
        beam_node_lists: list[tuple[int, list[int]]],
        int_beam_owner_list: list[int],
        int_node_radii_list: list[float],
    ) -> None:
        graph = self.graph
        dev, dt_t = self.device, self.dtype
        B, P, D = self.batch, self.P, self.D

        # 1. Rigid body static metadata & mass matrices
        free_map = [-1] * P
        free_ids: list[int] = []
        for p, bd in enumerate(graph.bodies):
            if not bd.fixed:
                free_map[p] = len(free_ids)
                free_ids.append(p)
        route_pairs = (self.route == 'block_diagonal_pairs') and bool(self.sparsity.components)
        n_pairs = len(self.sparsity.components) if route_pairs else 0
        pair_id_of = [0] * P
        pair_slot_of = [0] * P
        pair_bodies_flat: list[int] = []
        if route_pairs:
            for pid, comp in enumerate(self.sparsity.components):
                a_p, b_p = int(comp[0]), int(comp[1])
                pair_id_of[a_p] = pid
                pair_slot_of[a_p] = 0
                pair_id_of[b_p] = pid
                pair_slot_of[b_p] = 1
                pair_bodies_flat.extend([a_p, b_p])

        body_meta_i_list = (
            [1 if b.fixed else 0 for b in graph.bodies]
            + free_map
            + free_ids
            + pair_id_of
            + pair_slot_of
            + pair_bodies_flat
        )
        self._body_meta_i = torch.tensor(body_meta_i_list, device=dev, dtype=torch.int32)

        grav_src = self.world.gravity_m_s2 if self.world is not None else graph.gravity
        if grav_src == (0.0, 0.0, -9.81) and graph.gravity != (0.0, 0.0, -9.81):
            grav_src = graph.gravity

        beam0_alpha = float(graph.beams[0].rayleigh_alpha) if graph.beams else 0.05
        pm_cpu = torch.zeros((P, 6, 6), dtype=torch.float64)
        eye3 = torch.eye(3, dtype=torch.float64)
        mass_s: list[float] = []
        ra_list: list[float] = []
        inert_flat: list[float] = []
        com_flat: list[float] = []
        has_body_com = False
        for i, bd in enumerate(graph.bodies):
            m_i = float(bd.mass_kg)
            mass_s.append(m_i)
            imat3 = getattr(bd, 'inertia_mat3', None)
            if imat3 is not None and len(imat3) == 9:
                I_b = torch.tensor(imat3, dtype=torch.float64).reshape(3, 3)
            else:
                I_b = torch.diag(torch.tensor(bd.inertia_diag, dtype=torch.float64))
            c_b = torch.tensor(getattr(bd, 'com_local', (0.0, 0.0, 0.0)), dtype=torch.float64)
            inert_flat.extend(I_b.reshape(-1).tolist())
            com_flat.extend(c_b.tolist())
            pm_cpu[i, :3, :3] = m_i * eye3
            pm_cpu[i, 3:, 3:] = I_b
            if float((c_b * c_b).sum().item()) > 1e-18:
                has_body_com = True
                S_c = skew(c_b)
                pm_cpu[i, :3, 3:] = -m_i * S_c
                pm_cpu[i, 3:, :3] = m_i * S_c
                pm_cpu[i, 3:, 3:] = I_b + m_i * ((c_b * c_b).sum() * eye3 - c_b[:, None] * c_b[None, :])
            b_alpha = float(getattr(bd, 'rayleigh_alpha', 0.05))
            ra_list.append(b_alpha if abs(b_alpha - 0.05) > 1e-9 else beam0_alpha)

        rest_flat = [float(v) for row in poses for v in row]
        self._rest_poses_flat = torch.tensor(rest_flat, device=dev, dtype=dt_t)
        self._body_static_f = torch.tensor(
            [float(grav_src[0]), float(grav_src[1]), float(grav_src[2])]
            + mass_s + ra_list + inert_flat + com_flat + rest_flat,
            device=dev, dtype=dt_t,
        )

        # 2. Material profiles & SDF world codegen
        mats = self.world.materials
        mat_flat: list[float] = []
        for m in mats:
            mat_flat.extend([
                float(m.hc_k), float(m.hc_alpha), float(m.soil_exp), float(m.unload_ratio),
                float(m.rut_relax_m), float(m.rut_lat_k), float(m.mu_scale),
                float(m.linear_kn), float(m.linear_cn),
            ])
        self._mat_table_f = torch.tensor(mat_flat if mat_flat else [0.0] * 9, device=dev, dtype=dt_t)
        sdf_cg = _SdfCodegen()
        sdf_code, sdf_vals = sdf_cg.emit(self.world)
        self._sdf_buf = torch.tensor(sdf_vals, device=dev, dtype=dt_t)

        # 3. Beams & elements (exact FP64 local matrices & rest strains, packed into 26-entry sparse form)
        rest_t64 = torch.tensor(poses, dtype=torch.float64)
        beam_meta_i: list[int] = []
        beam_nodes_flat: list[int] = []
        beam_static_f: list[float] = []
        elem_static_f: list[float] = []
        elem_cursor = 0
        z_cursor = 0
        has_beam_contact = False

        for sid, nds in beam_node_lists:
            bm = graph.beams[sid]
            n_e = int(bm.n_elem)
            is_cant = bm.body_b < 0
            n_int_b = n_e if is_cant else (n_e - 1)
            if bm.enable_node_contact:
                has_beam_contact = True
            beam_meta_i.extend([
                int(bm.body_a), int(bm.body_b), n_e, elem_cursor,
                len(beam_nodes_flat), 1 if bm.enable_node_contact else 0, z_cursor,
            ])
            beam_nodes_flat.extend(nds)
            beam_static_f.extend([float(v) for v in bm.clamp_a_7d])
            beam_static_f.extend([float(v) for v in bm.clamp_b_7d])
            beam_static_f.append(float(bm.contact_node_radius_m))
            beam_static_f.append(float(bm.rayleigh_alpha))
            beam_static_f.append(float(bm.rayleigh_beta))

            lens = torch.tensor(bm.element_lengths_m, dtype=torch.float64)
            A_v, Iy_v, Iz_v, J_v = compute_section_properties(
                bm.section_type, bm.width_m, bm.thickness_m, bm.radius_m, bm.area_m2, bm.iy_m4, bm.iz_m4, bm.j_m4
            )
            ts_compat = bool(bm.thin_shell_compat and (getattr(bm, 'formulation', '') != 'discrete_elastic_rod'))
            K_e, M_e = beam_local_matrices(
                lens,
                torch.full((n_e,), A_v, dtype=torch.float64),
                torch.full((n_e,), Iy_v, dtype=torch.float64),
                torch.full((n_e,), Iz_v, dtype=torch.float64),
                torch.full((n_e,), J_v, dtype=torch.float64),
                torch.full((n_e,), bm.youngs_modulus_pa, dtype=torch.float64),
                torch.full((n_e,), bm.poisson_ratio, dtype=torch.float64),
                torch.full((n_e,), bm.density_kg_m3, dtype=torch.float64),
                thin_shell_compat=torch.full((n_e,), ts_compat, dtype=torch.bool),
                width_m=torch.full((n_e,), bm.width_m, dtype=torch.float64),
            )
            if getattr(bm, 'formulation', 'corotational_euler_bernoulli') == 'corotational_timoshenko':
                K_e = _apply_timoshenko_shear(
                    K_e, lens,
                    torch.full((n_e,), bm.youngs_modulus_pa, dtype=torch.float64),
                    torch.full((n_e,), bm.poisson_ratio, dtype=torch.float64),
                    torch.full((n_e,), A_v, dtype=torch.float64),
                    torch.full((n_e,), Iy_v, dtype=torch.float64),
                    torch.full((n_e,), Iz_v, dtype=torch.float64),
                    float(getattr(bm, 'shear_ky', 5.0 / 6.0)),
                    float(getattr(bm, 'shear_kz', 5.0 / 6.0)),
                )
            h_dt = self.dt
            A_e = (1.0 + h_dt * float(bm.rayleigh_alpha)) * M_e + (h_dt * float(bm.rayleigh_beta) + h_dt * h_dt) * K_e

            ca_t = torch.tensor(bm.clamp_a_7d, dtype=torch.float64)
            cb_t = torch.tensor(bm.clamp_b_7d, dtype=torch.float64)
            pf = float(bm.prestress_frac)
            for ei in range(n_e):
                x0 = rest_t64[nds[ei]]
                x1 = rest_t64[nds[ei + 1]]
                q0 = quat_mul(x0[3:], ca_t[3:]) if ei == 0 else x0[3:]
                q1 = quat_mul(x1[3:], cb_t[3:]) if (not is_cant and ei == n_e - 1) else x1[3:]
                o0 = quat_rotate(x0[3:], ca_t[:3]) if ei == 0 else torch.zeros(3, dtype=torch.float64)
                o1 = quat_rotate(x1[3:], cb_t[:3]) if (not is_cant and ei == n_e - 1) else torch.zeros(3, dtype=torch.float64)
                p_pair = torch.stack((x0[:3] + o0, x1[:3] + o1), dim=0)
                q_pair = torch.stack((q0, q1), dim=0)
                center, r_m = midpoint_frame(p_pair, q_pair, lens[ei])
                inv_r = quat_conj(r_m)
                log_fn = stable_logq if (self.use_strain_jacobian or self.use_geometric_stiffness) else quat_log
                u_r = torch.cat((
                    quat_rotate(inv_r, p_pair[0] - center),
                    log_fn(quat_mul(inv_r, q0)),
                    quat_rotate(inv_r, p_pair[1] - center),
                    log_fn(quat_mul(inv_r, q1)),
                ), dim=-1)
                if pf > 0.0:
                    flat = torch.zeros(12, dtype=torch.float64)
                    flat[0] = -0.5 * float(lens[ei].item())
                    flat[6] = +0.5 * float(lens[ei].item())
                    u_r = (1.0 - pf) * u_r + pf * flat
                elem_static_f.append(float(lens[ei].item()))
                elem_static_f.extend(u_r.tolist())
                elem_static_f.extend(_pack_sparse26(K_e[ei]))
                elem_static_f.extend(_pack_sparse26(M_e[ei]))
                elem_static_f.extend(_pack_sparse26(A_e[ei]))
            elem_cursor += n_e
            z_cursor += n_int_b

        self._beam_meta_i = torch.tensor(beam_meta_i if beam_meta_i else [0], device=dev, dtype=torch.int32)
        self._beam_nodes_flat = torch.tensor(beam_nodes_flat if beam_nodes_flat else [0], device=dev, dtype=torch.int32)
        self._int_beam_owner = torch.tensor(int_beam_owner_list if int_beam_owner_list else [0], device=dev, dtype=torch.int32)
        self._beam_static_f = torch.tensor(beam_static_f if beam_static_f else [0.0], device=dev, dtype=dt_t)
        self._elem_static_f = torch.tensor(elem_static_f if elem_static_f else [0.0], device=dev, dtype=dt_t)
        self._int_node_radii = torch.tensor(int_node_radii_list if int_node_radii_list else [0.0], device=dev, dtype=dt_t)

        # 4. CondensedBundleRom descriptors
        rom_meta_i: list[int] = []
        rom_static_f: list[float] = []
        rom_uv_f: list[float] = []
        for rom in self.rom_bundles:
            uv_off = len(rom_uv_f)
            rom_uv_f.extend(float(u) for u in rom.contact_uv)
            rom_meta_i.extend([
                rom.body_a, rom.body_b, 1 if rom.use_cubic_nl else 0,
                1 if rom._contact_enabled else 0, len(rom.contact_uv), uv_off,
            ])
            rom_static_f.extend([
                float(rom.rest_len), float(rom.rayleigh_alpha), float(rom.rayleigh_beta),
                float(rom.nl_stiff_alpha), float(rom.bow_radius_m),
            ])
            rom_static_f.extend(rom.mid_arch_loc.tolist())
            rom_static_f.extend(rom.u_rest.tolist())
            rom_static_f.extend(rom.K_loc.reshape(-1).tolist())
            rom_static_f.extend(rom.M_loc.reshape(-1).tolist())
        self._rom_meta_i = torch.tensor(rom_meta_i if rom_meta_i else [0], device=dev, dtype=torch.int32)
        self._rom_static_f = torch.tensor(rom_static_f if rom_static_f else [0.0], device=dev, dtype=dt_t)
        self._rom_uv_f = torch.tensor(rom_uv_f if rom_uv_f else [0.0], device=dev, dtype=dt_t)

        # 5. Tendon descriptors (grouped by actuator_idx, re-indexed contiguously for O(1) group scan)
        by_act: dict[int, list[int]] = {}
        for tid, ten in enumerate(graph.tendons):
            by_act.setdefault(int(ten.actuator_idx), []).append(tid)
        # Note: preserve original tid indices! If a group has non-contiguous tids we reorder? No, in all graphs tids per act are contiguous; verify and build indirection if needed.
        ten_grp_i: list[int] = []
        ten_grp_f: list[float] = []
        # Check contiguity of tids per actuator group
        ten_order: list[int] = []
        for act_id, tids in by_act.items():
            t0 = graph.tendons[tids[0]]
            r_h, g_d = float(t0.horn_radius_m), float(t0.guide_dist_m)
            cap_mt = float(t0.capstan_mu_theta)
            alpha_w = math.acos(min(1.0, max(-1.0, r_h / max(g_d, 1e-12))))
            start = len(ten_order)
            ten_order.extend(tids)
            ten_grp_i.extend([act_id, _TENDON_MODE_MAP.get(t0.drive_mode, 3), start, len(tids)])
            ten_grp_f.extend([
                r_h, g_d, cap_mt, math.exp(cap_mt),
                float(t0.speed_limit_rad_s), float(t0.deadband_rad), float(t0.torque_limit_nm), alpha_w,
            ])
        # Build tendon tables ordered by ten_order (and note if ten_order == range(n_tendons), 1-to-1!)
        self._ten_order = ten_order
        self._ten_identity_order = (ten_order == list(range(self.n_tendons)))
        ten_meta_i: list[int] = []
        ten_meta_f: list[float] = []
        ten_wp_b: list[int] = []
        ten_wp_l: list[float] = []
        for orig_tid in ten_order:
            ten = graph.tendons[orig_tid]
            ten_meta_i.extend([len(ten_wp_b), len(ten.waypoints), int(orig_tid)])
            ten_meta_f.extend([
                float(ten.rest_length_m), float(ten.slack_m), float(ten.stiffness_n_m),
                float(ten.damping_ns_m), float(ten.capstan_mu_theta),
            ])
            for b_idx, l_xyz in ten.waypoints:
                ten_wp_b.append(int(b_idx))
                ten_wp_l.extend([float(l_xyz[0]), float(l_xyz[1]), float(l_xyz[2])])
        self._ten_grp_i = torch.tensor(ten_grp_i if ten_grp_i else [0], device=dev, dtype=torch.int32)
        self._ten_grp_f = torch.tensor(ten_grp_f if ten_grp_f else [0.0], device=dev, dtype=dt_t)
        self._ten_meta_i = torch.tensor(ten_meta_i if ten_meta_i else [0], device=dev, dtype=torch.int32)
        self._ten_meta_f = torch.tensor(ten_meta_f if ten_meta_f else [0.0], device=dev, dtype=dt_t)
        self._ten_wp_b = torch.tensor(ten_wp_b if ten_wp_b else [0], device=dev, dtype=torch.int32)
        self._ten_wp_l = torch.tensor(ten_wp_l if ten_wp_l else [0.0], device=dev, dtype=dt_t)

        # 6. Joint descriptors
        jnt_meta_i: list[int] = []
        jnt_meta_f: list[float] = []
        jnt_mask = 0
        jnt_has_imp = False
        for jt in graph.joints:
            ab_tup = tuple(getattr(jt, 'anchor_b', (0.0, 0.0, 0.0)))
            has_ab = any(abs(v) > 1e-12 for v in ab_tup)
            ax = torch.tensor(jt.axis_local, dtype=torch.float64)
            ax = ax / ax.norm().clamp_min(1e-12)
            has_lim = jt.limits is not None
            comp_ok = bool(getattr(jt, 'compression_allowed', False))
            flags = (1 if has_lim else 0) | (2 if comp_ok else 0)
            jcode = _JOINT_TYPE_MAP.get(jt.joint_type, 5)
            jnt_mask |= 1 << jcode
            if jt.implicit_coupling:
                jnt_has_imp = True
            jnt_meta_i.extend([
                int(jt.body_a), int(jt.body_b), jcode,
                int(jt.actuator_idx), 1 if jt.implicit_coupling else 0, 1 if has_ab else 0, flags,
            ])
            rel_q = tuple(getattr(jt, 'rel_pose_quat', (0.0, 0.0, 0.0, 1.0)))
            lim_lo = float(jt.limits[0]) if has_lim else 0.0
            lim_hi = float(jt.limits[1]) if has_lim else 0.0
            jnt_meta_f.extend([
                float(jt.anchor_a[0]), float(jt.anchor_a[1]), float(jt.anchor_a[2]),
                float(ab_tup[0]), float(ab_tup[1]), float(ab_tup[2]),
                float(ax[0].item()), float(ax[1].item()), float(ax[2].item()),
                float(rel_q[0]), float(rel_q[1]), float(rel_q[2]), float(rel_q[3]),
                float(jt.kp), float(jt.kd), float(jt.k_pos), float(jt.c_pos),
                float(jt.k_align), float(jt.c_align), float(jt.tau_max), float(jt.omega_max),
                float(jt.tau_static_fric), float(jt.stop_gap_m), float(jt.k_stop),
                float(getattr(jt, 'deadband', 0.0)), lim_lo, lim_hi, 0.0,
            ])
        self._jnt_meta_i = torch.tensor(jnt_meta_i if jnt_meta_i else [0], device=dev, dtype=torch.int32)
        self._jnt_meta_f = torch.tensor(jnt_meta_f if jnt_meta_f else [0.0], device=dev, dtype=dt_t)

        # 7. Contact site static + per-env DR-mutable SoA tables
        site_meta_i: list[int] = []
        site_meta_f: list[float] = []
        for s in graph.contact_sites:
            site_meta_i.extend([
                int(s.owner_body), int(CONTACT_MODE_MAP[s.contact_mode]),
                1 if bool(getattr(s, 'sdf_only', False)) else 0,
            ])
            site_meta_f.extend([
                float(s.local_pos[0]), float(s.local_pos[1]), float(s.local_pos[2]),
                float(s.axle_local[0]), float(s.axle_local[1]), float(s.axle_local[2]),
                float(s.fwd_local[0]), float(s.fwd_local[1]), float(s.fwd_local[2]),
                float(s.radius_m), float(s.patch_radius_m), float(s.wheel_mass_kg), float(s.pivot_mu),
            ])
        self._site_meta_i = torch.tensor(site_meta_i if site_meta_i else [0], device=dev, dtype=torch.int32)
        self._site_meta_f = torch.tensor(site_meta_f if site_meta_f else [0.0], device=dev, dtype=dt_t)

        # Precompute non-adjacent rigid-body sphere pairs for dynamic body-body collision
        adj_pairs: set[tuple[int, int]] = set()
        for jt in self.graph.joints:
            a_i, b_i = int(jt.body_a), int(jt.body_b)
            if a_i >= 0 and b_i >= 0:
                adj_pairs.add((min(a_i, b_i), max(a_i, b_i)))
        for bm in self.graph.beams:
            if int(bm.body_b) >= 0:
                a_i, b_i = int(bm.body_a), int(bm.body_b)
                adj_pairs.add((min(a_i, b_i), max(a_i, b_i)))
        bc_pairs: list[tuple[int, int]] = []
        bc_radii: list[float] = []
        if self.enable_body_collision:
            for i in range(P):
                ri = float(self.graph.bodies[i].collision_radius_m)
                if ri <= 0.0:
                    continue
                for j in range(i + 1, P):
                    rj = float(self.graph.bodies[j].collision_radius_m)
                    if rj <= 0.0:
                        continue
                    if self.graph.bodies[i].fixed and self.graph.bodies[j].fixed:
                        continue
                    if (i, j) not in adj_pairs:
                        bc_pairs.append((i, j))
                        bc_radii.extend([ri, rj])
        n_bc_pairs = len(bc_pairs)
        self._bc_pairs_i = torch.tensor(
            [v for pair in bc_pairs for v in pair] if bc_pairs else [0, 0],
            device=dev,
            dtype=torch.int32,
        )
        self._bc_radii_f = torch.tensor(
            bc_radii if bc_radii else [0.0, 0.0],
            device=dev,
            dtype=dt_t,
        )

        # 8. Persistent SoA state tensors + zero-copy PyTorch views matching GraphSchurSolver API!
        self._body_mass_soa = pm_cpu.to(device=dev, dtype=dt_t)[..., None].expand(P, 6, 6, B).contiguous()
        self.body_mass = self._body_mass_soa.permute(3, 0, 1, 2)  # (B, P, 6, 6)

        rest_dev = rest_t64.to(device=dev, dtype=dt_t)
        self.rest = rest_dev[None].expand(B, D, 7).contiguous()
        self._x_soa = rest_dev[..., None].expand(D, 7, B).contiguous()
        self._v_soa = torch.zeros((D, 6, B), device=dev, dtype=dt_t)
        self.x = self._x_soa.permute(2, 0, 1)  # (B, D, 7) zero-copy view
        self.v = self._v_soa.permute(2, 0, 1)  # (B, D, 6) zero-copy view

        self._act_state_soa = torch.zeros((self.n_actuators, B), device=dev, dtype=dt_t)
        self._act_target_soa = torch.zeros((self.n_actuators, B), device=dev, dtype=dt_t)
        self.act_state = self._act_state_soa.T
        self.act_target = self._act_target_soa.T

        self._ten_tens_soa = torch.zeros((self.n_tendons, B), device=dev, dtype=dt_t)
        self.tendon_tensions = self._ten_tens_soa.T
        self._jnt_torq_soa = torch.zeros((self.n_joints, B), device=dev, dtype=dt_t)
        self.joint_torques = self._jnt_torq_soa.T

        M = self.n_sites
        self._site_norm_soa = torch.zeros((M, B), device=dev, dtype=dt_t)
        self.last_site_normal = self._site_norm_soa.T
        self._body_col_force_soa = torch.zeros((P, B), device=dev, dtype=dt_t)
        self.last_body_col_force = self._body_col_force_soa.T
        self.last_self_contact_energy = torch.zeros((B,), device=dev, dtype=dt_t)

        self._rut_soa = torch.zeros((M, B), device=dev, dtype=dt_t)
        self._mem_soa = torch.zeros((M, 3, B), device=dev, dtype=dt_t)
        self._spin_soa = torch.zeros((M, B), device=dev, dtype=dt_t)
        self._angle_soa = torch.zeros((M, B), device=dev, dtype=dt_t)
        self._play_soa = torch.zeros((M, B), device=dev, dtype=dt_t)
        self.contact_state = ContactState(
            rut=self._rut_soa.T,
            memory=self._mem_soa.permute(2, 0, 1),
            spin=self._spin_soa.T,
            angle=self._angle_soa.T,
            ratchet_play=self._play_soa.T,
        )

        def _site_soa(vals: list[float]) -> torch.Tensor:
            if M == 0:
                return torch.zeros((0, B), device=dev, dtype=dt_t)
            return torch.tensor(vals, device=dev, dtype=dt_t)[:, None].expand(M, B).contiguous()

        self._site_muf_soa = _site_soa([s.mu_fwd for s in graph.contact_sites])
        self._site_mur_soa = _site_soa([s.mu_rev for s in graph.contact_sites])
        self._site_mul_soa = _site_soa([s.mu_lat for s in graph.contact_sites])
        self._site_roll_soa = _site_soa([s.rolling for s in graph.contact_sites])
        self._site_backlash_soa = _site_soa([s.backlash_rad for s in graph.contact_sites])
        self._site_statr_soa = _site_soa([s.static_mu_ratio for s in graph.contact_sites])
        self._site_clutch_soa = _site_soa([float(getattr(s, 'clutch_drag_nm', 0.0)) for s in graph.contact_sites])
        self._site_muf = self._site_muf_soa.T
        self._site_mur = self._site_mur_soa.T
        self._site_mul = self._site_mul_soa.T
        self._site_roll = self._site_roll_soa.T
        self._site_backlash = self._site_backlash_soa.T
        self._site_statr = self._site_statr_soa.T
        self._site_clutch_drag = self._site_clutch_soa.T

        self._beam_stiff_scale = torch.ones((B,), device=dev, dtype=dt_t)
        self._ten_stiff_scale = torch.ones((B,), device=dev, dtype=dt_t)
        self._ten_slack_delta = torch.zeros((B,), device=dev, dtype=dt_t)
        self._jnt_kp_scale = torch.ones((B,), device=dev, dtype=dt_t)
        self._jnt_kd_scale = torch.ones((B,), device=dev, dtype=dt_t)

        # Immutable baseline snapshots for zero-sync GPU domain randomization
        self._base_body_mass_soa0 = self._body_mass_soa[..., 0].clone()
        if self.n_sites > 0:
            self._base_site_muf0 = self._site_muf_soa[:, 0].clone()
            self._base_site_mur0 = self._site_mur_soa[:, 0].clone()
            self._base_site_mul0 = self._site_mul_soa[:, 0].clone()
            self._base_site_roll0 = self._site_roll_soa[:, 0].clone()
            self._base_site_clutch0 = self._site_clutch_soa[:, 0].clone()

        self._failed_mask_u8 = torch.zeros((B,), device=dev, dtype=torch.uint8)
        self.failed_mask = self._failed_mask_u8.view(torch.bool)
        self._failed_any_u8 = torch.zeros((), device=dev, dtype=torch.uint8)
        self.failed = self._failed_any_u8.view(torch.bool)

        # 9. Compile & cache topology-specialized NVRTC CUDA C++ module
        use_fp64 = (dt_t == torch.float64)
        src = _generate_cuda_source(
            use_fp64=use_fp64,
            P=P,
            D=D,
            n_free=self.n_free,
            n_beams=self.n_beams,
            n_elem_total=elem_cursor,
            n_rom=len(self.rom_bundles),
            n_tendons=self.n_tendons,
            n_tendon_groups=len(by_act),
            n_joints=self.n_joints,
            n_sites=M,
            n_act=self.n_actuators,
            n_mats=max(len(mats), 1),
            route_pairs=route_pairs,
            n_pairs=n_pairs,
            world_fixed_inertia=self.world_fixed_inertia,
            has_body_com=has_body_com,
            implicit_contact=self.implicit_contact,
            use_kelvin_normal=self.use_kelvin_normal,
            enable_self_contact=self.enable_self_contact,
            enable_body_collision=self.enable_body_collision and (n_bc_pairs > 0),
            n_bc_pairs=n_bc_pairs,
            has_beam_contact=has_beam_contact,
            jnt_mask=jnt_mask,
            jnt_has_imp=jnt_has_imp,
            use_strain_jacobian=self.use_strain_jacobian,
            use_geometric_stiffness=self.use_geometric_stiffness,
            project_corot_hessian_spd=self.project_corot_hessian_spd,
            newton_iters=self.newton_iters,
            sdf_code=sdf_code,
        )
        src_hash = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
        max_e_pa = max((float(b.youngs_modulus_pa) for b in graph.beams), default=0.0)
        stiff_fp32_guard = (not use_fp64) and (max_e_pa >= 1e10)
        self.fp32_conditioning_warning: bool = bool(stiff_fp32_guard)
        prec_tag = 'fp64' if use_fp64 else ('fp32_exact' if stiff_fp32_guard else 'fp32')
        mod_key = f'fg_nvrtc_{prec_tag}_{src_hash}'
        with torch.cuda.device(dev):
            dev_idx = dev.index if dev.index is not None else int(torch.cuda.current_device())
            cache_key = (mod_key, dev_idx)
            mod = _MODULE_CACHE.get(cache_key)
            if mod is None:
                opts: tuple[str, ...] = () if (use_fp64 or stiff_fp32_guard) else ('--use_fast_math',)
                mod = NvrtcModule(src, mod_key, extra_opts=opts, use_cache=True)
                mod.func('flexgraph_step_kernel')
                mod.func('flexgraph_reset_kernel')
                _MODULE_CACHE[cache_key] = mod
        self._mod = mod
        self.topology_hash: str = src_hash

        # 10. Allocate coalesced SoA scratch workspace (chunked automatically if B * per_env > 256 MiB)
        elem_bytes = 8 if use_fp64 else 4
        n_free_dof = 6 * self.n_free
        schur_tri = (n_pairs * 78) if route_pairs else max(n_free_dof * (n_free_dof + 1) // 2, 1)
        need_int_k = (self.n_int > 0) and (has_beam_contact or self.enable_self_contact)
        newton_reals = (
            max(D * 19 + P * 6 + len(by_act) * 2, 1)
            if self.newton_iters > 1
            else 0
        )
        per_env_reals = (
            D * 6
            + (self.n_int * 6 if need_int_k else 0)
            + self.n_int * 78
            + schur_tri
            + max(n_free_dof, 1)
            + newton_reals
        )
        per_env_bytes = max(per_env_reals * elem_bytes, 1)
        raw_chunk = max(self.BLOCK_THREADS, self.MAX_WS_BYTES // per_env_bytes)
        aligned_chunk = max(self.BLOCK_THREADS, (raw_chunk // self.BLOCK_THREADS) * self.BLOCK_THREADS)
        if aligned_chunk > 4096:
            aligned_chunk = 4096
        self._ws_chunk = min(B, aligned_chunk)
        wsB = self._ws_chunk
        self._ws_rhs = torch.empty((D * 6, wsB), device=dev, dtype=dt_t)
        self._ws_int_K = torch.empty((max(self.n_int * 6, 1) if need_int_k else 1, wsB), device=dev, dtype=dt_t)
        self._ws_beam_z = torch.empty((max(self.n_int * 78, 1), wsB), device=dev, dtype=dt_t)
        self._ws_schur_A = torch.empty((schur_tri, wsB), device=dev, dtype=dt_t)
        self._ws_schur_r = torch.empty((max(n_free_dof, 1), wsB), device=dev, dtype=dt_t)
        self._ws_newton = (
            torch.empty((newton_reals, wsB), device=dev, dtype=dt_t)
            if self.newton_iters > 1
            else torch.empty((1, 1), device=dev, dtype=dt_t)
        )

        # Pre-bind static pointer list for minimal Python overhead in step()
        self._static_ptrs = [
            _ptr(self._body_meta_i), _ptr(self._body_static_f), _ptr(self._mat_table_f), _ptr(self._sdf_buf),
            _ptr(self._beam_meta_i), _ptr(self._beam_nodes_flat), _ptr(self._int_beam_owner),
            _ptr(self._beam_static_f), _ptr(self._elem_static_f), _ptr(self._int_node_radii),
            _ptr(self._rom_meta_i), _ptr(self._rom_static_f), _ptr(self._rom_uv_f),
            _ptr(self._ten_grp_i), _ptr(self._ten_grp_f), _ptr(self._ten_meta_i), _ptr(self._ten_meta_f),
            _ptr(self._ten_wp_b), _ptr(self._ten_wp_l),
            _ptr(self._jnt_meta_i), _ptr(self._jnt_meta_f),
            _ptr(self._site_meta_i), _ptr(self._site_meta_f),
            _ptr(self._bc_pairs_i), _ptr(self._bc_radii_f),
            _ptr(self._body_mass_soa),
            _ptr(self._site_muf_soa), _ptr(self._site_mur_soa), _ptr(self._site_mul_soa),
            _ptr(self._site_roll_soa), _ptr(self._site_backlash_soa), _ptr(self._site_statr_soa),
            _ptr(self._site_clutch_soa),
            _ptr(self._beam_stiff_scale), _ptr(self._ten_stiff_scale), _ptr(self._ten_slack_delta),
            _ptr(self._jnt_kp_scale), _ptr(self._jnt_kd_scale),
            _ptr(self._x_soa), _ptr(self._v_soa),
            _ptr(self._act_state_soa), _ptr(self._act_target_soa),
            _ptr(self._ten_tens_soa), _ptr(self._jnt_torq_soa), _ptr(self._site_norm_soa),
            _ptr(self._body_col_force_soa), _ptr(self.last_self_contact_energy),
            _ptr(self._rut_soa), _ptr(self._mem_soa), _ptr(self._spin_soa),
            _ptr(self._angle_soa), _ptr(self._play_soa),
            _ptr(self._failed_mask_u8), _ptr(self._failed_any_u8),
            _ptr(self._ws_rhs), _ptr(self._ws_int_K), _ptr(self._ws_beam_z),
            _ptr(self._ws_schur_A), _ptr(self._ws_schur_r), _ptr(self._ws_newton),
        ]

    def _launch_reset(self, mask_u8: torch.Tensor | None) -> None:
        B = self.batch
        blocks = (B + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            _ptr(mask_u8),
            _ptr(self._rest_poses_flat),
            _ptr(self._x_soa),
            _ptr(self._v_soa),
            _ptr(self._act_state_soa),
            _ptr(self._act_target_soa),
            _ptr(self._ten_tens_soa),
            _ptr(self._jnt_torq_soa),
            _ptr(self._site_norm_soa),
            _ptr(self._body_col_force_soa),
            _ptr(self.last_self_contact_energy),
            _ptr(self._rut_soa),
            _ptr(self._mem_soa),
            _ptr(self._spin_soa),
            _ptr(self._angle_soa),
            _ptr(self._play_soa),
            _ptr(self._failed_mask_u8),
        ]
        self._mod.launch('flexgraph_reset_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def reset(self) -> None:
        self._launch_reset(None)
        self._failed_any_u8.zero_()

    def reset_envs(self, env_mask: torch.Tensor) -> None:
        """Selectively reset only environments where ``env_mask`` is True on GPU."""
        mask_u8 = torch.as_tensor(env_mask, device=self.device, dtype=torch.uint8).reshape(-1).contiguous()
        if mask_u8.numel() != self.batch:
            raise ValueError(f'env_mask length {mask_u8.numel()} does not match batch size {self.batch}')
        self._launch_reset(mask_u8)
        self.failed.copy_(self.failed_mask.any())

    def apply_domain_rand(
        self,
        env_mask: torch.Tensor | list[bool],
        *,
        mass_scale: torch.Tensor | list[float] | float | None = None,
        mu_scale: torch.Tensor | list[float] | float | None = None,
        rolling_scale: torch.Tensor | list[float] | float | None = None,
        clutch_drag: torch.Tensor | list[float] | float | None = None,
        beam_stiffness_scale: torch.Tensor | list[float] | float | None = None,
        tendon_stiffness_scale: torch.Tensor | list[float] | float | None = None,
        tendon_slack_delta: torch.Tensor | list[float] | float | None = None,
        joint_kp_scale: torch.Tensor | list[float] | float | None = None,
        joint_kd_scale: torch.Tensor | list[float] | float | None = None,
    ) -> None:
        """Apply per-environment domain randomization in-place without CPU-GPU synchronization."""
        dev = self.device
        dt_t = self.dtype
        B = self.batch
        mask = torch.as_tensor(env_mask, device=dev, dtype=torch.bool).reshape(-1)
        if mask.shape != (B,):
            raise ValueError(f'env_mask shape {tuple(mask.shape)} != {(B,)}')

        def _to_full(val: torch.Tensor | list[float] | float | None) -> torch.Tensor | None:
            if val is None:
                return None
            if isinstance(val, (int, float)):
                return torch.full((B,), float(val), device=dev, dtype=dt_t)
            t = torch.as_tensor(val, device=dev, dtype=dt_t).reshape(-1)
            if t.numel() == 1:
                return t.expand(B)
            if t.numel() == B:
                return t
            ids = torch.where(mask)[0]
            nb = int(ids.numel())
            if t.numel() == nb:
                out = torch.zeros((B,), device=dev, dtype=dt_t)
                if nb > 0:
                    out[ids] = t
                return out
            raise ValueError(f'DR tensor length {t.numel()} matches neither batch {B} nor masked {nb}')

        ms_b = _to_full(mass_scale)
        if ms_b is not None:
            self._body_mass_soa.copy_(
                torch.where(
                    mask[None, None, None, :],
                    self._base_body_mass_soa0[:, :, :, None] * ms_b[None, None, None, :],
                    self._body_mass_soa,
                )
            )
        if self.n_sites > 0:
            m2 = mask[None, :]
            mu_b = _to_full(mu_scale)
            if mu_b is not None:
                mu2 = mu_b[None, :]
                self._site_muf_soa.copy_(torch.where(m2, self._base_site_muf0[:, None] * mu2, self._site_muf_soa))
                self._site_mur_soa.copy_(torch.where(m2, self._base_site_mur0[:, None] * mu2, self._site_mur_soa))
                self._site_mul_soa.copy_(torch.where(m2, self._base_site_mul0[:, None] * mu2, self._site_mul_soa))
            rl_b = _to_full(rolling_scale)
            if rl_b is not None:
                self._site_roll_soa.copy_(torch.where(m2, self._base_site_roll0[:, None] * rl_b[None, :], self._site_roll_soa))
            cd_b = _to_full(clutch_drag)
            if cd_b is not None:
                self._site_clutch_soa.copy_(torch.where(m2, cd_b[None, :], self._site_clutch_soa))
        for dst, val in (
            (self._beam_stiff_scale, beam_stiffness_scale),
            (self._ten_stiff_scale, tendon_stiffness_scale),
            (self._ten_slack_delta, tendon_slack_delta),
            (self._jnt_kp_scale, joint_kp_scale),
            (self._jnt_kd_scale, joint_kd_scale),
        ):
            v_b = _to_full(val)
            if v_b is not None:
                dst.copy_(torch.where(mask, v_b, dst))

    def _launch_step_chunks(self, n_steps: int) -> None:
        c_scalar = ctypes.c_double if self.dtype == torch.float64 else ctypes.c_float
        B = self.batch
        chunk = self._ws_chunk
        for env_off in range(0, B, chunk):
            wsB = min(chunk, B - env_off)
            blocks = (wsB + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            args = [
                ctypes.c_int(B),
                ctypes.c_int(env_off),
                ctypes.c_int(wsB),
                ctypes.c_int(n_steps),
                c_scalar(self.dt),
                c_scalar(self._baked_dt),
                c_scalar(self.self_contact_stiffness),
                c_scalar(self.body_collision_k),
                c_scalar(self.body_collision_c),
                c_scalar(self.body_collision_mu),
                *self._static_ptrs,
            ]
            self._mod.launch('flexgraph_step_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def step(self, targets: torch.Tensor | None = None, steps: int = 1) -> None:
        """Advance all ``B`` environments by ``steps`` implicit substeps in a fused NVRTC kernel."""
        if targets is not None and self.n_actuators > 0:
            tgt = torch.as_tensor(targets, device=self.device, dtype=self.dtype)
            if tgt.ndim == 1:
                tgt = tgt[None].expand(self.batch, -1)
            self.act_target.copy_(tgt)

        n_steps = int(steps)
        if n_steps <= 0:
            return

        if not self.use_cuda_graph:
            self._launch_step_chunks(n_steps)
            return

        cg_key = (
            n_steps,
            self.dt,
            self.self_contact_stiffness,
            self.body_collision_k,
            self.body_collision_c,
            self.body_collision_mu,
            self.use_strain_jacobian,
            self.use_geometric_stiffness,
            self.project_corot_hessian_spd,
            self.newton_iters,
        )
        graph = self._cuda_graphs.get(cg_key)
        if graph is None:
            mutable_tensors = (
                self._x_soa,
                self._v_soa,
                self._act_state_soa,
                self._ten_tens_soa,
                self._jnt_torq_soa,
                self._site_norm_soa,
                self._body_col_force_soa,
                self.last_self_contact_energy,
                self._rut_soa,
                self._mem_soa,
                self._spin_soa,
                self._angle_soa,
                self._play_soa,
                self._failed_mask_u8,
                self._failed_any_u8,
            )
            saved = [t.clone() for t in mutable_tensors]
            try:
                warmup_stream = torch.cuda.Stream(device=self.device)
                warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(warmup_stream):
                    for _ in range(2):
                        self._launch_step_chunks(n_steps)
                torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)

                for t, s in zip(mutable_tensors, saved):
                    t.copy_(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._launch_step_chunks(n_steps)
                for t, s in zip(mutable_tensors, saved):
                    t.copy_(s)
            except Exception:
                for t, s in zip(mutable_tensors, saved):
                    t.copy_(s)
                raise
            if len(self._cuda_graphs) >= 8:
                self._cuda_graphs.pop(next(iter(self._cuda_graphs)))
            self._cuda_graphs[cg_key] = graph

        graph.replay()

    def close(self) -> None:
        """Release cached CUDA Graphs for drop-in parity with ``RustGraphSolverBackend``."""
        self._cuda_graphs.clear()
