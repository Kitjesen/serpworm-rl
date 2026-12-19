"""NVRTC GPU 3D Stable Neo-Hookean Tetrahedral FEM & 2D Thin-Shell/Cloth Solvers.

Zero-``nvcc`` CUDA C++ kernels compiled natively for ``sm_120`` (Blackwell) and older
architectures via ``serpworm.physics.rom_nvrtc.NvrtcModule`` on PyTorch's active CUDA stream.

Features:
  * ``SoftTetGpuSolver``: Batched ``B``-env 3D Stable Neo-Hookean (Smith et al. 2018)
    tetrahedral FEM — strictly inversion-safe for ``J <= 0``, exact small-strain Lamé
    parameters ``(mu, lam)`` from ``(E, nu)``, frame-invariant Kelvin-Voigt strain-rate
    damping + Rayleigh damping, vertex pinning, ``ComposableSDFWorld`` collision/Coulomb
    friction, and two-way rigid-body sphere/capsule impulse coupling.
  * ``ClothShellGpuSolver``: Batched ``B``-env 2D thin-shell / cloth solver with
    structural stretch + cross-hinge shear + exact Grinspun/Bridson dihedral bending +
    per-triangle aerodynamic drag + pinning + ``ComposableSDFWorld`` & two-way rigid-body
    coupling.
  * Built-in watertight mesh generators: ``make_tet_box``, ``make_tet_cube_sphere``,
    ``make_cloth_grid``.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from typing import Sequence

import torch

from flexgraph.gpu_nvrtc import _SdfCodegen, _load_common_cuh, is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import NvrtcModule

__all__ = [
    'SoftTetGpuSolver',
    'ClothShellGpuSolver',
    'MultiSoftContactGpuSolver',
    'make_tet_box',
    'make_tet_cube_sphere',
    'make_cloth_grid',
    'extract_cloth_topology',
    'extract_tet_surface_faces',
    'extract_surface_edges',
    'load_tet_mesh',
]

_CONTINUUM_MOD_CACHE: dict[str, NvrtcModule] = {}


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _compile_continuum_module(
    source: str,
    prefix: str,
    *,
    use_fp64: bool,
    kernel_names: Sequence[str],
    fast_math: bool = False,
) -> NvrtcModule:
    """Compile and cache an NVRTC module keyed strictly by CUDA source SHA-256 and math mode."""
    use_fm = (not use_fp64) and bool(fast_math)
    opts: tuple[str, ...] = ('--use_fast_math',) if use_fm else ()
    digest = hashlib.sha256(source.encode('utf-8')).hexdigest()[:14]
    mode_tag = 'fp64' if use_fp64 else ('fp32fm' if use_fm else 'fp32')
    key = f'{prefix}_{mode_tag}_{digest}'
    mod = _CONTINUUM_MOD_CACHE.get(key)
    if mod is None:
        # Keep strict IEEE arithmetic by default unless FP32 fast_math=True is explicitly requested
        mod = NvrtcModule(source, key, extra_opts=opts, use_cache=True)
        for kn in kernel_names:
            mod.func(kn)
        _CONTINUUM_MOD_CACHE[key] = mod
    return mod


def _build_continuum_preamble(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    """Build shared CUDA header with ``real_t``, ``atomic_add_real``, ``sdf_world_query``, and rigid contact."""
    sdf_cg = _SdfCodegen()
    sdf_code, sdf_vals = sdf_cg.emit(world)

    header = f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}
""" + _load_common_cuh() + f"""

__device__ __forceinline__ void atomic_add_real(real_t* addr, real_t val) {{
#if FG_USE_FP64
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {{
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    }} while (assumed != old);
#endif
#else
    atomicAdd(addr, val);
#endif
}}

{sdf_code}

// Shared exact Newton's 3rd law rigid-body contact impulse helper (sphere or capsule)
// Computes contact impulse J applied TO the continuum node/particle (mass m_i) and
// returns equal-and-opposite impulse -J & torque r_b x (-J) for the rigid body.
__device__ __forceinline__ bool eval_rigid_contact_impulse(
    const real_t px[3], const real_t pv[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t closest_axis[3], real_t r_b, real_t m_b,
    real_t dt, real_t mu, real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3]
) {{
    real_t diff[3] = {{px[0] - closest_axis[0], px[1] - closest_axis[1], px[2] - closest_axis[2]}};
    real_t d2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
    real_t r_sum = r_b + r_i;
    if (!r_isfinite(d2) || d2 >= r_sum * r_sum) return false;

    real_t d = r_sqrt(r_max(d2, R(0.0)));
    real_t n[3];
    if (d > EPS_SAFE) {{
        real_t inv_d = R(1.0) / d;
        n[0] = diff[0] * inv_d;
        n[1] = diff[1] * inv_d;
        n[2] = diff[2] * inv_d;
    }} else {{
        n[0] = R(0.0); n[1] = R(0.0); n[2] = R(1.0);
    }}
    real_t pen = r_sum - d;

    // Contact point on rigid body surface and lever arm from body center
    real_t pc[3] = {{
        closest_axis[0] + r_b * n[0],
        closest_axis[1] + r_b * n[1],
        closest_axis[2] + r_b * n[2]
    }};
    r_lever[0] = pc[0] - bx[0];
    r_lever[1] = pc[1] - bx[1];
    r_lever[2] = pc[2] - bx[2];

    // Surface velocity of rigid body at contact point: v_b = V + omega x r_lever
    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t vb[3] = {{bv_lin[0] + wxr[0], bv_lin[1] + wxr[1], bv_lin[2] + wxr[2]}};

    real_t vrel[3] = {{pv[0] - vb[0], pv[1] - vb[1], pv[2] - vb[2]}};
    real_t vn = dot3(vrel, n);

    real_t w_i = (m_i > EPS_SAFE) ? (R(1.0) / m_i) : R(0.0);
    real_t w_b = (m_b > EPS_SAFE && m_b < R(1e12)) ? (R(1.0) / m_b) : R(0.0);
    real_t w_sum = w_i + w_b;
    if (w_sum <= EPS_SAFE) return false;
    real_t m_eff = R(1.0) / w_sum;

    real_t Jn = R(0.0);
    if (k_user > R(0.0)) {{
        // Penalty spring-damper capped cleanly to avoid explicit overshoot
        real_t k_cap = R(0.35) * m_eff / r_max(dt * dt, R(1e-12));
        real_t k_eff = r_min(k_user, k_cap);
        real_t c_eff = (c_user >= R(0.0)) ? r_min(c_user, R(0.8) * m_eff / r_max(dt, R(1e-9)))
                                          : (R(1.2) * r_sqrt(k_eff * m_eff));
        real_t fn = k_eff * pen - c_eff * vn;
        if (fn > R(0.0)) Jn = fn * dt;
    }} else {{
        // Exact impulse-based contact with Baumgarte position bias + restitution
        real_t v_bias = r_min(R(0.25) * pen / r_max(dt, R(1e-9)), R(1.5));
        real_t v_bounce = (vn < R(0.0)) ? (-restitution * vn) : R(0.0);
        real_t dv_n = r_max(v_bias, v_bounce) - vn;
        if (dv_n > R(0.0)) Jn = m_eff * dv_n;
    }}
    if (Jn <= R(0.0)) return false;

    // Tangential Coulomb friction impulse
    real_t vt[3] = {{vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]}};
    real_t vt_mag = norm3(vt);
    real_t Jt[3] = {{R(0.0), R(0.0), R(0.0)}};
    if (mu > R(0.0) && vt_mag > EPS_SAFE) {{
        real_t jt_mag = r_min(mu * Jn, R(0.5) * m_eff * vt_mag);
        real_t s = -jt_mag / vt_mag;
        Jt[0] = s * vt[0];
        Jt[1] = s * vt[1];
        Jt[2] = s * vt[2];
    }}

    J_out[0] = Jn * n[0] + Jt[0];
    J_out[1] = Jn * n[1] + Jt[1];
    J_out[2] = Jn * n[2] + Jt[2];
    return true;
}}

// Fast OBB sphere-overlap test for symmetric multi-pad pinching
__device__ __forceinline__ bool obb_point_overlaps(
    const real_t px[3], real_t r_i,
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3]
) {{
    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);
    real_t dp[3] = {{px[0] - box_p[0], px[1] - box_p[1], px[2] - box_p[2]}};
    real_t pl[3] = {{
        R_m[0] * dp[0] + R_m[3] * dp[1] + R_m[6] * dp[2],
        R_m[1] * dp[0] + R_m[4] * dp[1] + R_m[7] * dp[2],
        R_m[2] * dp[0] + R_m[5] * dp[1] + R_m[8] * dp[2]
    }};
    real_t dl0 = pl[0] - r_clamp(pl[0], -box_h[0], box_h[0]);
    real_t dl1 = pl[1] - r_clamp(pl[1], -box_h[1], box_h[1]);
    real_t dl2 = pl[2] - r_clamp(pl[2], -box_h[2], box_h[2]);
    real_t d2 = dl0 * dl0 + dl1 * dl1 + dl2 * dl2;
    return r_isfinite(d2) && (d2 < r_i * r_i);
}}

// Shared exact Newton's 3rd law oriented-box (OBB) rigid-body contact impulse helper.
// box_q is unit quaternion in (x, y, z, w) convention matching UnifiedGpuWorld.
__device__ __forceinline__ bool eval_rigid_obb_contact_impulse(
    const real_t px[3], const real_t pv[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3], real_t m_b,
    real_t dt, real_t mu, real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3], real_t push_out[3],
    real_t vt_share = R(1.0)
) {{
    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);

    real_t dp[3] = {{px[0] - box_p[0], px[1] - box_p[1], px[2] - box_p[2]}};
    real_t pl[3] = {{
        R_m[0] * dp[0] + R_m[3] * dp[1] + R_m[6] * dp[2],
        R_m[1] * dp[0] + R_m[4] * dp[1] + R_m[7] * dp[2],
        R_m[2] * dp[0] + R_m[5] * dp[1] + R_m[8] * dp[2]
    }};
    real_t ql[3] = {{
        r_clamp(pl[0], -box_h[0], box_h[0]),
        r_clamp(pl[1], -box_h[1], box_h[1]),
        r_clamp(pl[2], -box_h[2], box_h[2])
    }};
    real_t dl[3] = {{pl[0] - ql[0], pl[1] - ql[1], pl[2] - ql[2]}};
    real_t d2 = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {{R(0.0), R(0.0), R(1.0)}};
    real_t ql_surf[3] = {{ql[0], ql[1], ql[2]}};
    real_t pen = R(0.0);
    if (d2 > EPS_PIVOT) {{
        real_t d = r_sqrt(d2);
        if (d >= r_i) return false;
        real_t inv_d = R(1.0) / d;
        nl[0] = dl[0] * inv_d; nl[1] = dl[1] * inv_d; nl[2] = dl[2] * inv_d;
        pen = r_i - d;
    }} else {{
        real_t px_d = box_h[0] - r_abs(pl[0]);
        real_t py_d = box_h[1] - r_abs(pl[1]);
        real_t pz_d = box_h[2] - r_abs(pl[2]);
        int k = (px_d <= py_d && px_d <= pz_d) ? 0 : ((py_d <= pz_d) ? 1 : 2);
        real_t pk = (k == 0) ? px_d : ((k == 1) ? py_d : pz_d);
        real_t sgn = (pl[k] >= R(0.0)) ? R(1.0) : R(-1.0);
        nl[0] = (k == 0) ? sgn : R(0.0);
        nl[1] = (k == 1) ? sgn : R(0.0);
        nl[2] = (k == 2) ? sgn : R(0.0);
        ql_surf[0] = pl[0]; ql_surf[1] = pl[1]; ql_surf[2] = pl[2];
        ql_surf[k] = sgn * box_h[k];
        pen = r_i + pk;
    }}

    real_t n[3] = {{
        R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2],
        R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2],
        R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2]
    }};
    real_t pc[3] = {{
        box_p[0] + R_m[0] * ql_surf[0] + R_m[1] * ql_surf[1] + R_m[2] * ql_surf[2],
        box_p[1] + R_m[3] * ql_surf[0] + R_m[4] * ql_surf[1] + R_m[5] * ql_surf[2],
        box_p[2] + R_m[6] * ql_surf[0] + R_m[7] * ql_surf[1] + R_m[8] * ql_surf[2]
    }};
    r_lever[0] = pc[0] - bx[0];
    r_lever[1] = pc[1] - bx[1];
    r_lever[2] = pc[2] - bx[2];
    push_out[0] = pen * n[0];
    push_out[1] = pen * n[1];
    push_out[2] = pen * n[2];

    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t vb[3] = {{bv_lin[0] + wxr[0], bv_lin[1] + wxr[1], bv_lin[2] + wxr[2]}};
    real_t vrel[3] = {{pv[0] - vb[0], pv[1] - vb[1], pv[2] - vb[2]}};
    real_t vn = dot3(vrel, n);

    real_t w_i = (m_i > EPS_SAFE) ? (R(1.0) / m_i) : R(0.0);
    real_t w_b = (m_b > EPS_SAFE && m_b < R(1e12)) ? (R(1.0) / m_b) : R(0.0);
    real_t w_sum = w_i + w_b;
    if (w_sum <= EPS_SAFE) return false;
    real_t m_eff = R(1.0) / w_sum;

    real_t Jn = R(0.0);
    if (k_user > R(0.0)) {{
        real_t k_cap = R(0.35) * m_eff / r_max(dt * dt, R(1e-12));
        real_t k_eff = r_min(k_user, k_cap);
        real_t c_eff = (c_user >= R(0.0)) ? r_min(c_user, R(0.8) * m_eff / r_max(dt, R(1e-9)))
                                          : (R(1.2) * r_sqrt(k_eff * m_eff));
        real_t fn = k_eff * pen - c_eff * vn;
        if (fn > R(0.0)) Jn = fn * dt;
    }} else {{
        real_t v_bias = r_min(R(0.30) * pen / r_max(dt, R(1e-9)), R(1.5));
        real_t v_bounce = (vn < R(0.0)) ? (-restitution * vn) : R(0.0);
        real_t dv_n = r_max(v_bias, v_bounce) - vn;
        if (dv_n > R(0.0)) Jn = m_eff * dv_n;
    }}
    if (Jn <= R(0.0)) return false;

    real_t vt[3] = {{vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]}};
    real_t vt_mag = norm3(vt);
    real_t Jt[3] = {{R(0.0), R(0.0), R(0.0)}};
    if (mu > R(0.0) && vt_mag > EPS_SAFE) {{
        real_t jt_mag = r_min(mu * Jn, R(0.95) * vt_share * m_eff * vt_mag);
        real_t s = -jt_mag / vt_mag;
        Jt[0] = s * vt[0];
        Jt[1] = s * vt[1];
        Jt[2] = s * vt[2];
    }}

    J_out[0] = Jn * n[0] + Jt[0];
    J_out[1] = Jn * n[1] + Jt[1];
    J_out[2] = Jn * n[2] + Jt[2];
    return true;
}}
"""
    return header, sdf_vals


# ---------------------------------------------------------------------------
# Built-in Watertight Mesh Generators
# ---------------------------------------------------------------------------
def _orient_tets_positive(verts: torch.Tensor, tets: torch.Tensor) -> torch.Tensor:
    """Ensure every tetrahedron has strictly positive signed volume."""
    v0 = verts[tets[:, 0]]
    v1 = verts[tets[:, 1]]
    v2 = verts[tets[:, 2]]
    v3 = verts[tets[:, 3]]
    vol6 = torch.sum(torch.linalg.cross(v1 - v0, v2 - v0, dim=-1) * (v3 - v0), dim=-1)
    neg = vol6 < 0.0
    out = tets.clone()
    if neg.any():
        tmp = out[neg, 2].clone()
        out[neg, 2] = out[neg, 3]
        out[neg, 3] = tmp
    return out


def extract_tet_surface_faces(tets: torch.Tensor) -> torch.Tensor:
    """Extract outward-CCW boundary surface triangles ``[F_surf, 3]`` (int32) of a positively-oriented tet mesh."""
    t_cpu = tets.detach().to(device='cpu', dtype=torch.int64).reshape(-1, 4)
    face_map: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for row in t_cpu.tolist():
        i0, i1, i2, i3 = row[0], row[1], row[2], row[3]
        # For det(v1-v0, v2-v0, v3-v0) > 0, each face below has outward-pointing CCW normal:
        for tri in ((i0, i2, i1), (i0, i1, i3), (i1, i2, i3), (i0, i3, i2)):
            key = tuple(sorted(tri))
            counts[key] = counts.get(key, 0) + 1
            face_map[key] = tri
    surf = [face_map[k] for k, c in counts.items() if c == 1]
    if not surf:
        return torch.zeros((0, 3), dtype=torch.int32)
    return torch.tensor(surf, dtype=torch.int32)


def extract_surface_edges(faces: torch.Tensor) -> torch.Tensor:
    """Extract unique undirected edges ``[E_surf, 2]`` (int32) from triangle indices ``[F, 3]``."""
    f_cpu = faces.detach().to(device='cpu', dtype=torch.int64).reshape(-1, 3)
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in f_cpu.tolist():
        edge_set.add((a, b) if a < b else (b, a))
        edge_set.add((b, c) if b < c else (c, b))
        edge_set.add((c, a) if c < a else (a, c))
    if not edge_set:
        return torch.zeros((0, 2), dtype=torch.int32)
    return torch.tensor(sorted(edge_set), dtype=torch.int32)


def load_tet_mesh(
    path: str,
    *,
    scale: float = 1.0,
    center: tuple[float, float, float] | None = None,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = 'cpu',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load an external CAD/FEM tetrahedral mesh (VTK/MSH/XDMF/ABAQUS) via ``meshio``.

    Extracts ``tetra`` (or corner nodes of ``tetra10``) cells, compacts unused vertices,
    applies optional uniform scaling and centering, and guarantees positively oriented
    tetrahedron winding.
    """
    import meshio
    import numpy as np

    mesh = meshio.read(str(path))
    tet_blocks: list[np.ndarray] = []
    for cb in mesh.cells:
        if cb.type == 'tetra':
            tet_blocks.append(np.asarray(cb.data, dtype=np.int64))
        elif cb.type == 'tetra10':
            tet_blocks.append(np.asarray(cb.data, dtype=np.int64)[:, :4])
    if not tet_blocks:
        raise ValueError(f'Mesh file {path!r} contains no tetra or tetra10 cells')

    raw_tets = np.concatenate(tet_blocks, axis=0)
    used_verts, inverse = np.unique(raw_tets.reshape(-1), return_inverse=True)
    pts = np.asarray(mesh.points[used_verts], dtype=np.float64) * float(scale)
    if center is not None:
        pts = pts - pts.mean(axis=0, keepdims=True) + np.asarray(center, dtype=np.float64).reshape(1, 3)

    v_t = torch.tensor(pts, dtype=torch.float64)
    t_t = torch.tensor(inverse.reshape(-1, 4), dtype=torch.int32)
    t_t = _orient_tets_positive(v_t, t_t)
    return v_t.to(device=device, dtype=dtype).contiguous(), t_t.to(device=device).contiguous()


def make_tet_box(
    nx: int,
    ny: int,
    nz: int,
    size: float | tuple[float, float, float] = 0.1,
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    center: tuple[float, float, float] | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a watertight, conformal 5-tet alternating-parity tetrahedral box mesh.

    Returns ``(verts [V, 3], tets [T, 4])`` with strictly positive signed volumes and
    exact total volume ``sx * sy * sz``.
    """
    nx, ny, nz = int(nx), int(ny), int(nz)
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f'nx, ny, nz must be >= 1, got {(nx, ny, nz)}')
    if isinstance(size, (int, float)):
        sx = sy = sz = float(size)
    else:
        sx, sy, sz = float(size[0]), float(size[1]), float(size[2])

    if center is not None:
        ox = float(center[0]) - 0.5 * sx
        oy = float(center[1]) - 0.5 * sy
        oz = float(center[2]) - 0.5 * sz
    else:
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])

    xs = torch.linspace(ox, ox + sx, nx + 1, dtype=dtype)
    ys = torch.linspace(oy, oy + sy, ny + 1, dtype=dtype)
    zs = torch.linspace(oz, oz + sz, nz + 1, dtype=dtype)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    verts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3).contiguous()

    def vid(ix: int, iy: int, iz: int) -> int:
        return (ix * (ny + 1) + iy) * (nz + 1) + iz

    tet_list: list[tuple[int, int, int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                v000 = vid(ix, iy, iz)
                v100 = vid(ix + 1, iy, iz)
                v010 = vid(ix, iy + 1, iz)
                v110 = vid(ix + 1, iy + 1, iz)
                v001 = vid(ix, iy, iz + 1)
                v101 = vid(ix + 1, iy, iz + 1)
                v011 = vid(ix, iy + 1, iz + 1)
                v111 = vid(ix + 1, iy + 1, iz + 1)
                if ((ix + iy + iz) & 1) == 0:
                    tet_list.extend([
                        (v000, v101, v110, v011),  # central tet (vol = 1/3)
                        (v100, v110, v000, v101),  # corner v100
                        (v010, v000, v110, v011),  # corner v010
                        (v001, v101, v000, v011),  # corner v001
                        (v111, v011, v110, v101),  # corner v111
                    ])
                else:
                    tet_list.extend([
                        (v100, v010, v001, v111),  # central tet (mirrored parity)
                        (v000, v100, v010, v001),  # corner v000
                        (v110, v010, v100, v111),  # corner v110
                        (v101, v100, v001, v111),  # corner v101
                        (v011, v001, v010, v111),  # corner v011
                    ])

    tets = torch.tensor(tet_list, dtype=torch.int32)
    tets = _orient_tets_positive(verts, tets)
    return verts, tets


def make_tet_cube_sphere(
    radius: float = 0.05,
    div: int = 4,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a watertight tetrahedral sphere via the elliptical cube-to-sphere map."""
    div = int(div)
    if div < 2:
        raise ValueError(f'div must be >= 2, got {div}')
    r = float(radius)
    cube_v, tets = make_tet_box(div, div, div, size=2.0, center=(0.0, 0.0, 0.0), dtype=dtype)
    u, v, w = cube_v[:, 0], cube_v[:, 1], cube_v[:, 2]
    u2, v2, w2 = u * u, v * v, w * w
    sx = u * torch.sqrt((1.0 - 0.5 * v2 - 0.5 * w2 + (v2 * w2) / 3.0).clamp_min(0.0))
    sy = v * torch.sqrt((1.0 - 0.5 * w2 - 0.5 * u2 + (w2 * u2) / 3.0).clamp_min(0.0))
    sz = w * torch.sqrt((1.0 - 0.5 * u2 - 0.5 * v2 + (u2 * v2) / 3.0).clamp_min(0.0))
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    verts = torch.stack((cx + r * sx, cy + r * sy, cz + r * sz), dim=-1).contiguous()
    tets = _orient_tets_positive(verts, tets)
    return verts, tets


def make_cloth_grid(
    nx: int,
    ny: int,
    size: float | tuple[float, float] = 0.4,
    *,
    z: float = 0.4,
    origin: tuple[float, float] | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a horizontal triangular cloth grid with alternating diagonals and +Z normals."""
    nx, ny = int(nx), int(ny)
    if nx < 1 or ny < 1:
        raise ValueError(f'nx, ny must be >= 1, got {(nx, ny)}')
    if isinstance(size, (int, float)):
        sx = sy = float(size)
    else:
        sx, sy = float(size[0]), float(size[1])
    if origin is not None:
        ox, oy = float(origin[0]), float(origin[1])
    else:
        ox = float(center[0]) - 0.5 * sx
        oy = float(center[1]) - 0.5 * sy

    xs = torch.linspace(ox, ox + sx, nx + 1, dtype=dtype)
    ys = torch.linspace(oy, oy + sy, ny + 1, dtype=dtype)
    gx, gy = torch.meshgrid(xs, ys, indexing='ij')
    gz = torch.full_like(gx, float(z))
    verts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3).contiguous()

    def vid(ix: int, iy: int) -> int:
        return ix * (ny + 1) + iy

    tris: list[tuple[int, int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            v00 = vid(ix, iy)
            v10 = vid(ix + 1, iy)
            v01 = vid(ix, iy + 1)
            v11 = vid(ix + 1, iy + 1)
            if ((ix + iy) & 1) == 0:
                tris.append((v00, v10, v11))
                tris.append((v00, v11, v01))
            else:
                tris.append((v00, v10, v01))
                tris.append((v10, v11, v01))
    return verts, torch.tensor(tris, dtype=torch.int32)


def extract_cloth_topology(
    verts: torch.Tensor,
    tris: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract unique structural + cross-hinge shear edges and dihedral bending hinges.

    Returns:
        ``edges [E, 2]`` (int32), ``edge_rest [E]`` (float64), ``edge_is_shear [E]`` (int32),
        ``hinges [H, 4]`` (int32: ``(i0, i1, i2, i3)``), ``hinge_rest_theta [H]`` (float64),
        ``hinge_scale [H]`` (float64: ``L^2 / (A1 + A2)`` Discrete-Shells factor).
    """
    v_cpu = verts.detach().to(device='cpu', dtype=torch.float64)
    t_cpu = tris.detach().to(device='cpu', dtype=torch.int64)

    edge_to_opp: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    struct_edges: set[tuple[int, int]] = set()
    for f in range(t_cpu.shape[0]):
        a, b, c = int(t_cpu[f, 0]), int(t_cpu[f, 1]), int(t_cpu[f, 2])
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            struct_edges.add(key)
            edge_to_opp.setdefault(key, []).append((u, v, opp))

    hinges_list: list[tuple[int, int, int, int]] = []
    hinge_theta_list: list[float] = []
    hinge_scale_list: list[float] = []
    shear_edges: set[tuple[int, int]] = set()

    for key, adj in edge_to_opp.items():
        if len(adj) != 2:
            continue
        # Orient shared edge (i0, i1) from first triangle so tri0=(i0,i1,i2), tri1=(i1,i0,i3)
        i0, i1, i2 = adj[0]
        _, _, i3 = adj[1]
        if i2 == i3:
            continue
        hinges_list.append((i0, i1, i2, i3))

        x0, x1, x2, x3 = v_cpu[i0], v_cpu[i1], v_cpu[i2], v_cpu[i3]
        e = x1 - x0
        L = float(torch.linalg.vector_norm(e).item())
        e_hat = e / max(L, 1e-12)
        n1 = torch.linalg.cross(x1 - x0, x2 - x0)
        n2 = torch.linalg.cross(x3 - x0, x1 - x0)
        a1 = float(torch.linalg.vector_norm(n1).item())
        a2 = float(torch.linalg.vector_norm(n2).item())
        n1_hat = n1 / max(a1, 1e-12)
        n2_hat = n2 / max(a2, 1e-12)
        sin_t = float(torch.dot(torch.linalg.cross(n1_hat, n2_hat), e_hat).item())
        cos_t = float(torch.dot(n1_hat, n2_hat).item())
        hinge_theta_list.append(math.atan2(sin_t, cos_t))
        # Discrete shells factor: 3 * L^2 / (A1 + A2), with A_k = 0.5 * a_k => 6 * L^2 / (a1 + a2)
        hinge_scale_list.append(6.0 * (L * L) / max(a1 + a2, 1e-12))

        skey = (i2, i3) if i2 < i3 else (i3, i2)
        if skey not in struct_edges:
            shear_edges.add(skey)

    all_edges: list[tuple[int, int]] = []
    is_shear: list[int] = []
    for u, v in sorted(struct_edges):
        all_edges.append((u, v))
        is_shear.append(0)
    for u, v in sorted(shear_edges):
        all_edges.append((u, v))
        is_shear.append(1)

    edges_t = torch.tensor(all_edges, dtype=torch.int32)
    edge_is_shear_t = torch.tensor(is_shear, dtype=torch.int32)
    if edges_t.shape[0] > 0:
        d = v_cpu[edges_t[:, 1].long()] - v_cpu[edges_t[:, 0].long()]
        edge_rest_t = torch.linalg.vector_norm(d, dim=-1)
    else:
        edge_rest_t = torch.zeros((0,), dtype=torch.float64)

    if hinges_list:
        hinges_t = torch.tensor(hinges_list, dtype=torch.int32)
        hinge_theta_t = torch.tensor(hinge_theta_list, dtype=torch.float64)
        hinge_scale_t = torch.tensor(hinge_scale_list, dtype=torch.float64)
    else:
        hinges_t = torch.zeros((0, 4), dtype=torch.int32)
        hinge_theta_t = torch.zeros((0,), dtype=torch.float64)
        hinge_scale_t = torch.zeros((0,), dtype=torch.float64)

    return edges_t, edge_rest_t, edge_is_shear_t, hinges_t, hinge_theta_t, hinge_scale_t


# ---------------------------------------------------------------------------
# Shared CUDA Device Helpers & Kernels (XPBD, Attachments, Self-Collision)
# ---------------------------------------------------------------------------
_CONTINUUM_SHARED_CUDA = r"""
__device__ __forceinline__ real_t cont_floor(real_t x) {
#if FG_USE_FP64
    return floor(x);
#else
    return floorf(x);
#endif
}

__device__ __forceinline__ uint32_t cont_spatial_hash(int ix, int iy, int iz, uint32_t mask) {
    uint32_t h = ((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u);
    return h & mask;
}

__device__ __forceinline__ void cont_mat3_mul(const real_t A[9], const real_t B[9], real_t C[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c]
                         + A[r * 3 + 1] * B[1 * 3 + c]
                         + A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

__device__ __forceinline__ void cont_rotate_tensor(const real_t R_m[9], const real_t T_in[9], real_t T_out[9]) {
    real_t tmp[9];
    cont_mat3_mul(R_m, T_in, tmp);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            T_out[r * 3 + c] = tmp[r * 3 + 0] * R_m[c * 3 + 0]
                             + tmp[r * 3 + 1] * R_m[c * 3 + 1]
                             + tmp[r * 3 + 2] * R_m[c * 3 + 2];
        }
    }
}

__device__ __forceinline__ bool cont_inv3x3(const real_t A[9], real_t Ainv[9]) {
    real_t c00 = A[4] * A[8] - A[5] * A[7];
    real_t c01 = A[5] * A[6] - A[3] * A[8];
    real_t c02 = A[3] * A[7] - A[4] * A[6];
    real_t det = A[0] * c00 + A[1] * c01 + A[2] * c02;
    if (!r_isfinite(det) || r_abs(det) <= EPS_PIVOT) return false;
    real_t inv_d = R(1.0) / det;
    Ainv[0] = c00 * inv_d;
    Ainv[1] = (A[2] * A[7] - A[1] * A[8]) * inv_d;
    Ainv[2] = (A[1] * A[5] - A[2] * A[4]) * inv_d;
    Ainv[3] = c01 * inv_d;
    Ainv[4] = (A[0] * A[8] - A[2] * A[6]) * inv_d;
    Ainv[5] = (A[2] * A[3] - A[0] * A[5]) * inv_d;
    Ainv[6] = c02 * inv_d;
    Ainv[7] = (A[1] * A[6] - A[0] * A[7]) * inv_d;
    Ainv[8] = (A[0] * A[4] - A[1] * A[3]) * inv_d;
    return true;
}

__device__ __forceinline__ bool cont_is_excluded(
    int i, int j,
    const int* __restrict__ excl_offsets,
    const int* __restrict__ excl_ids
) {
    int lo = excl_offsets[i];
    int hi = excl_offsets[i + 1] - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int val = excl_ids[mid];
        if (val == j) return true;
        if (val < j) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

__device__ __forceinline__ bool eval_xpbd_rigid_contact_disp(
    const real_t px[3], const real_t x_prev_i[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t closest_axis[3], real_t r_b, real_t m_b,
    real_t dt_sub, real_t mu, real_t k_user,
    real_t dx_out[3], real_t p_contact[3]
) {
    real_t diff[3] = {px[0] - closest_axis[0], px[1] - closest_axis[1], px[2] - closest_axis[2]};
    real_t d2 = dot3(diff, diff);
    real_t r_sum = r_b + r_i;
    if (!r_isfinite(d2) || d2 >= r_sum * r_sum) return false;

    real_t d = r_sqrt(r_max(d2, R(0.0)));
    real_t n[3];
    if (d > EPS_SAFE) {
        real_t inv_d = R(1.0) / d;
        n[0] = diff[0] * inv_d; n[1] = diff[1] * inv_d; n[2] = diff[2] * inv_d;
    } else {
        n[0] = R(0.0); n[1] = R(0.0); n[2] = R(1.0);
    }
    real_t pen = r_sum - d;
    p_contact[0] = closest_axis[0] + r_b * n[0];
    p_contact[1] = closest_axis[1] + r_b * n[1];
    p_contact[2] = closest_axis[2] + r_b * n[2];
    real_t r_lever[3] = {p_contact[0] - bx[0], p_contact[1] - bx[1], p_contact[2] - bx[2]};

    real_t w_i = (m_i > EPS_SAFE) ? (R(1.0) / m_i) : R(0.0);
    real_t w_b = (m_b > EPS_SAFE && m_b < R(1e12)) ? (R(1.0) / m_b) : R(0.0);
    real_t alpha_c = (k_user > R(0.0)) ? (R(1.0) / r_max(k_user * dt_sub * dt_sub, R(1e-18))) : R(0.0);
    real_t denom = w_i + w_b + alpha_c;
    if (denom <= EPS_PIVOT || w_i <= EPS_PIVOT) return false;

    real_t relax = (w_b > R(0.0)) ? R(0.5) : R(1.0);
    real_t dn = relax * pen * (w_i / denom);

    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t dx_b[3] = {
        dt_sub * (bv_lin[0] + wxr[0]),
        dt_sub * (bv_lin[1] + wxr[1]),
        dt_sub * (bv_lin[2] + wxr[2]),
    };
    real_t dx_rel[3] = {
        (px[0] - x_prev_i[0]) - dx_b[0],
        (px[1] - x_prev_i[1]) - dx_b[1],
        (px[2] - x_prev_i[2]) - dx_b[2],
    };
    real_t dx_n = dot3(dx_rel, n);
    real_t dx_t[3] = {dx_rel[0] - dx_n * n[0], dx_rel[1] - dx_n * n[1], dx_rel[2] - dx_n * n[2]};
    real_t dx_t_mag = norm3(dx_t);

    dx_out[0] = dn * n[0];
    dx_out[1] = dn * n[1];
    dx_out[2] = dn * n[2];
    if (mu > R(0.0) && dx_t_mag > EPS_SAFE) {
        real_t fric = r_min(mu * dn, dx_t_mag * (w_i / r_max(w_i + w_b, EPS_PIVOT)));
        real_t s = -fric / dx_t_mag;
        dx_out[0] += s * dx_t[0];
        dx_out[1] += s * dx_t[1];
        dx_out[2] += s * dx_t[2];
    }
    return true;
}

__device__ __forceinline__ bool eval_xpbd_rigid_obb_contact_disp(
    const real_t px[3], const real_t x_prev_i[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3], real_t m_b,
    real_t dt_sub, real_t mu, real_t k_user, real_t vt_share,
    real_t dx_out[3], real_t p_contact[3]
) {
    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);

    real_t dp[3] = {px[0] - box_p[0], px[1] - box_p[1], px[2] - box_p[2]};
    real_t pl[3] = {
        R_m[0] * dp[0] + R_m[3] * dp[1] + R_m[6] * dp[2],
        R_m[1] * dp[0] + R_m[4] * dp[1] + R_m[7] * dp[2],
        R_m[2] * dp[0] + R_m[5] * dp[1] + R_m[8] * dp[2]
    };
    real_t ql[3] = {
        r_clamp(pl[0], -box_h[0], box_h[0]),
        r_clamp(pl[1], -box_h[1], box_h[1]),
        r_clamp(pl[2], -box_h[2], box_h[2])
    };
    real_t dl[3] = {pl[0] - ql[0], pl[1] - ql[1], pl[2] - ql[2]};
    real_t d2 = dot3(dl, dl);
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {R(0.0), R(0.0), R(1.0)};
    real_t ql_surf[3] = {ql[0], ql[1], ql[2]};
    real_t pen = R(0.0);
    if (d2 > EPS_PIVOT) {
        real_t d = r_sqrt(d2);
        if (d >= r_i) return false;
        real_t inv_d = R(1.0) / d;
        nl[0] = dl[0] * inv_d; nl[1] = dl[1] * inv_d; nl[2] = dl[2] * inv_d;
        pen = r_i - d;
    } else {
        real_t px_d = box_h[0] - r_abs(pl[0]);
        real_t py_d = box_h[1] - r_abs(pl[1]);
        real_t pz_d = box_h[2] - r_abs(pl[2]);
        int k = (px_d <= py_d && px_d <= pz_d) ? 0 : ((py_d <= pz_d) ? 1 : 2);
        real_t pk = (k == 0) ? px_d : ((k == 1) ? py_d : pz_d);
        real_t sgn = (pl[k] >= R(0.0)) ? R(1.0) : R(-1.0);
        nl[0] = (k == 0) ? sgn : R(0.0);
        nl[1] = (k == 1) ? sgn : R(0.0);
        nl[2] = (k == 2) ? sgn : R(0.0);
        ql_surf[0] = pl[0]; ql_surf[1] = pl[1]; ql_surf[2] = pl[2];
        ql_surf[k] = sgn * box_h[k];
        pen = r_i + pk;
    }

    real_t n[3] = {
        R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2],
        R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2],
        R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2]
    };
    p_contact[0] = box_p[0] + R_m[0] * ql_surf[0] + R_m[1] * ql_surf[1] + R_m[2] * ql_surf[2];
    p_contact[1] = box_p[1] + R_m[3] * ql_surf[0] + R_m[4] * ql_surf[1] + R_m[5] * ql_surf[2];
    p_contact[2] = box_p[2] + R_m[6] * ql_surf[0] + R_m[7] * ql_surf[1] + R_m[8] * ql_surf[2];
    real_t r_lever[3] = {p_contact[0] - bx[0], p_contact[1] - bx[1], p_contact[2] - bx[2]};

    real_t w_i = (m_i > EPS_SAFE) ? (R(1.0) / m_i) : R(0.0);
    real_t w_b = (m_b > EPS_SAFE && m_b < R(1e12)) ? (R(1.0) / m_b) : R(0.0);
    real_t alpha_c = (k_user > R(0.0)) ? (R(1.0) / r_max(k_user * dt_sub * dt_sub, R(1e-18))) : R(0.0);
    real_t denom = w_i + w_b + alpha_c;
    if (denom <= EPS_PIVOT || w_i <= EPS_PIVOT) return false;

    real_t relax = (w_b > R(0.0)) ? R(0.5) : R(1.0);
    real_t dn = relax * vt_share * pen * (w_i / denom);

    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t dx_b[3] = {
        dt_sub * (bv_lin[0] + wxr[0]),
        dt_sub * (bv_lin[1] + wxr[1]),
        dt_sub * (bv_lin[2] + wxr[2]),
    };
    real_t dx_rel[3] = {
        (px[0] - x_prev_i[0]) - dx_b[0],
        (px[1] - x_prev_i[1]) - dx_b[1],
        (px[2] - x_prev_i[2]) - dx_b[2],
    };
    real_t dx_n = dot3(dx_rel, n);
    real_t dx_t[3] = {dx_rel[0] - dx_n * n[0], dx_rel[1] - dx_n * n[1], dx_rel[2] - dx_n * n[2]};
    real_t dx_t_mag = norm3(dx_t);

    dx_out[0] = dn * n[0];
    dx_out[1] = dn * n[1];
    dx_out[2] = dn * n[2];
    if (mu > R(0.0) && dx_t_mag > EPS_SAFE) {
        real_t fric = r_min(mu * dn, vt_share * dx_t_mag * (w_i / r_max(w_i + w_b, EPS_PIVOT)));
        real_t s = -fric / dx_t_mag;
        dx_out[0] += s * dx_t[0];
        dx_out[1] += s * dx_t[1];
        dx_out[2] += s * dx_t[2];
    }
    return true;
}

__device__ __forceinline__ void solve_body_attachments_device(
    int B, int V, int N_b, int N_att_bodies, int N_att,
    int mode, int n_sweeps,
    real_t dt_sub, real_t dt_wrench,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ body_inv_w6x6,
    real_t* __restrict__ bx_cur,
    real_t* __restrict__ bq_cur,
    real_t* __restrict__ bv_cur,
    real_t* __restrict__ lam_att,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ wrench_out,
    real_t* __restrict__ att_wrench_out,
    real_t* __restrict__ soft_tau_ext
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N_att_bodies) return;
    int e = tid / N_att_bodies;
    int slot = tid - e * N_att_bodies;
    int b = att_body_ids[slot];
    if (b < 0 || b >= N_b) return;

    int b_idx = e * N_b + b;
    real_t bx0[3] = {bx_0[b_idx * 3 + 0], bx_0[b_idx * 3 + 1], bx_0[b_idx * 3 + 2]};
    real_t bq0[4] = {bq_0[b_idx * 4 + 0], bq_0[b_idx * 4 + 1], bq_0[b_idx * 4 + 2], bq_0[b_idx * 4 + 3]};
    unit4(bq0, bq0);
    real_t q0_conj[4];
    qconj(bq0, q0_conj);

    real_t Iw0_inv[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) Iw0_inv[k] = binvI_0[b_idx * 9 + k];

    bool has_w6 = (body_inv_w6x6 != nullptr);
    real_t Wvv0[9], Wvw0[9], Www0[9];
    real_t w_trace = R(0.0);
    if (has_w6) {
        const real_t* W0 = body_inv_w6x6 + b_idx * 36;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                Wvv0[r * 3 + c] = W0[r * 6 + c];
                Wvw0[r * 3 + c] = W0[r * 6 + (3 + c)];
                Www0[r * 3 + c] = W0[(3 + r) * 6 + (3 + c)];
            }
        }
        w_trace = Wvv0[0] + Wvv0[4] + Wvv0[8] + Www0[0] + Www0[4] + Www0[8];
    }

    real_t bx[3] = {bx_cur[b_idx * 3 + 0], bx_cur[b_idx * 3 + 1], bx_cur[b_idx * 3 + 2]};
    real_t bq[4] = {bq_cur[b_idx * 4 + 0], bq_cur[b_idx * 4 + 1], bq_cur[b_idx * 4 + 2], bq_cur[b_idx * 4 + 3]};
    unit4(bq, bq);
    real_t bv[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) bv[k] = bv_cur[b_idx * 6 + k];

    real_t mb = body_m[b_idx];
    bool is_free = has_w6 ? (r_isfinite(w_trace) && w_trace > EPS_PIVOT) : (mb > EPS_SAFE && mb < R(1e12));
    real_t inv_m_b = (!has_w6 && is_free) ? (R(1.0) / mb) : R(0.0);

    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub * inv_dt_w;
    int start = att_body_offsets[slot];
    int end = att_body_offsets[slot + 1];

    real_t w_acc[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
    real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};

    int sweeps = (mode == 0) ? 1 : ((n_sweeps > 0) ? n_sweeps : 1);
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int k = start; k < end; ++k) {
            int vi = att_vert_ids[k];
            int v_off = (e * V + vi) * 3;
            bool pinned = (has_pins && pin_mask[e * V + vi] != 0);
            real_t w_v = pinned ? R(0.0) : (R(1.0) / r_max(m_v[vi], EPS_SAFE));
            real_t alpha_tilde = att_compliance[k] * inv_dt_sub * inv_dt_sub;
            real_t diag_base = w_v + (has_w6 ? R(0.0) : inv_m_b) + alpha_tilde;
            if (!has_w6 && diag_base <= EPS_PIVOT) continue;
            if (has_w6 && (w_v + alpha_tilde) <= EPS_PIVOT && !is_free) continue;

            real_t r_loc[3] = {
                att_local_offsets[k * 3 + 0],
                att_local_offsets[k * 3 + 1],
                att_local_offsets[k * 3 + 2],
            };

            real_t bx_use[3], bq_use[4];
            if (mode == 0) {
                bx_use[0] = bx[0]; bx_use[1] = bx[1]; bx_use[2] = bx[2];
                bq_use[0] = bq[0]; bq_use[1] = bq[1]; bq_use[2] = bq[2]; bq_use[3] = bq[3];
            } else {
                bx_use[0] = bx[0] + dt_sub * bv[0];
                bx_use[1] = bx[1] + dt_sub * bv[1];
                bx_use[2] = bx[2] + dt_sub * bv[2];
                qexp_step(bq, bv + 3, dt_sub, bq_use);
            }

            real_t q_rel[4], R_rel[9];
            qmul(bq_use, q0_conj, q_rel);
            unit4(q_rel, q_rel);
            qto_mat(q_rel, R_rel);

            real_t I_wb_inv[9], Wvv_cur[9], Wvw_cur[9], Www_cur[9];
            if (has_w6) {
                if (is_free) {
                    cont_rotate_tensor(R_rel, Wvv0, Wvv_cur);
                    cont_rotate_tensor(R_rel, Wvw0, Wvw_cur);
                    cont_rotate_tensor(R_rel, Www0, Www_cur);
                } else {
                    #pragma unroll
                    for (int m = 0; m < 9; ++m) { Wvv_cur[m] = R(0.0); Wvw_cur[m] = R(0.0); Www_cur[m] = R(0.0); }
                }
            } else if (is_free) {
                cont_rotate_tensor(R_rel, Iw0_inv, I_wb_inv);
            } else {
                #pragma unroll
                for (int m = 0; m < 9; ++m) I_wb_inv[m] = R(0.0);
            }

            real_t r_w[3];
            qrot(bq_use, r_loc, r_w);
            real_t p_tgt[3] = {bx_use[0] + r_w[0], bx_use[1] + r_w[1], bx_use[2] + r_w[2]};

            real_t xv[3];
            if (mode == 0) {
                xv[0] = x[v_off + 0]; xv[1] = x[v_off + 1]; xv[2] = x[v_off + 2];
            } else {
                xv[0] = x[v_off + 0] + dt_sub * v[v_off + 0];
                xv[1] = x[v_off + 1] + dt_sub * v[v_off + 1];
                xv[2] = x[v_off + 2] + dt_sub * v[v_off + 2];
            }

            real_t C[3] = {xv[0] - p_tgt[0], xv[1] - p_tgt[1], xv[2] - p_tgt[2]};
            real_t Rx[9] = {
                 R(0.0), -r_w[2],  r_w[1],
                 r_w[2],  R(0.0), -r_w[0],
                -r_w[1],  r_w[0],  R(0.0),
            };
            int lam_off = (e * N_att + k) * 3;
            real_t rhs[3] = {
                -(C[0] + alpha_tilde * lam_att[lam_off + 0]),
                -(C[1] + alpha_tilde * lam_att[lam_off + 1]),
                -(C[2] + alpha_tilde * lam_att[lam_off + 2]),
            };
            real_t d_lam[3];

            if (has_w6) {
                real_t Wvw_T[9];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) Wvw_T[r * 3 + c] = Wvw_cur[c * 3 + r];
                }
                real_t cross_r[9], cross_l[9], tmp_w[9], rot_t[9], W_tot[9], W_norm[9], W_norm_inv[9];
                cont_mat3_mul(Wvw_cur, Rx, cross_r);
                cont_mat3_mul(Rx, Wvw_T, cross_l);
                cont_mat3_mul(Www_cur, Rx, tmp_w);
                cont_mat3_mul(Rx, tmp_w, rot_t);
                #pragma unroll
                for (int m = 0; m < 9; ++m) W_tot[m] = Wvv_cur[m] + cross_r[m] - cross_l[m] - rot_t[m];
                real_t diag_v = w_v + alpha_tilde;
                W_tot[0] += diag_v; W_tot[4] += diag_v; W_tot[8] += diag_v;
                W_tot[1] = W_tot[3] = R(0.5) * (W_tot[1] + W_tot[3]);
                W_tot[2] = W_tot[6] = R(0.5) * (W_tot[2] + W_tot[6]);
                W_tot[5] = W_tot[7] = R(0.5) * (W_tot[5] + W_tot[7]);

                real_t w_scale = (W_tot[0] + W_tot[4] + W_tot[8]) / R(3.0);
                if (w_scale <= EPS_PIVOT) continue;
                real_t inv_scale = R(1.0) / w_scale;
                #pragma unroll
                for (int m = 0; m < 9; ++m) W_norm[m] = W_tot[m] * inv_scale;
                if (!cont_inv3x3(W_norm, W_norm_inv)) {
                    W_norm[0] += R(1e-8); W_norm[4] += R(1e-8); W_norm[8] += R(1e-8);
                    if (!cont_inv3x3(W_norm, W_norm_inv)) {
                        d_lam[0] = (W_tot[0] > EPS_PIVOT) ? (rhs[0] / W_tot[0]) : R(0.0);
                        d_lam[1] = (W_tot[4] > EPS_PIVOT) ? (rhs[1] / W_tot[4]) : R(0.0);
                        d_lam[2] = (W_tot[8] > EPS_PIVOT) ? (rhs[2] / W_tot[8]) : R(0.0);
                    } else {
                        #pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            d_lam[r] = inv_scale * (
                                W_norm_inv[r * 3 + 0] * rhs[0]
                              + W_norm_inv[r * 3 + 1] * rhs[1]
                              + W_norm_inv[r * 3 + 2] * rhs[2]
                            );
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        d_lam[r] = inv_scale * (
                            W_norm_inv[r * 3 + 0] * rhs[0]
                          + W_norm_inv[r * 3 + 1] * rhs[1]
                          + W_norm_inv[r * 3 + 2] * rhs[2]
                        );
                    }
                }
            } else {
                // W = (w_v + inv_m_b + alpha_tilde)*I - [r_w]_x * I_wb_inv * [r_w]_x
                real_t tmp[9], rot_t[9], W_norm[9], W_norm_inv[9];
                cont_mat3_mul(I_wb_inv, Rx, tmp);
                cont_mat3_mul(Rx, tmp, rot_t);
                real_t inv_diag = R(1.0) / diag_base;
                #pragma unroll
                for (int m = 0; m < 9; ++m) W_norm[m] = -rot_t[m] * inv_diag;
                W_norm[0] += R(1.0);
                W_norm[4] += R(1.0);
                W_norm[8] += R(1.0);
                W_norm[1] = W_norm[3] = R(0.5) * (W_norm[1] + W_norm[3]);
                W_norm[2] = W_norm[6] = R(0.5) * (W_norm[2] + W_norm[6]);
                W_norm[5] = W_norm[7] = R(0.5) * (W_norm[5] + W_norm[7]);
                if (cont_inv3x3(W_norm, W_norm_inv)) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        d_lam[r] = inv_diag * (
                            W_norm_inv[r * 3 + 0] * rhs[0]
                          + W_norm_inv[r * 3 + 1] * rhs[1]
                          + W_norm_inv[r * 3 + 2] * rhs[2]
                        );
                    }
                } else {
                    d_lam[0] = inv_diag * rhs[0];
                    d_lam[1] = inv_diag * rhs[1];
                    d_lam[2] = inv_diag * rhs[2];
                }
            }

            lam_att[lam_off + 0] += d_lam[0];
            lam_att[lam_off + 1] += d_lam[1];
            lam_att[lam_off + 2] += d_lam[2];

            if (w_v > R(0.0)) {
                if (mode == 0) {
                    atomic_add_real(x + v_off + 0, w_v * d_lam[0]);
                    atomic_add_real(x + v_off + 1, w_v * d_lam[1]);
                    atomic_add_real(x + v_off + 2, w_v * d_lam[2]);
                } else {
                    real_t dv_s = w_v * inv_dt_sub;
                    atomic_add_real(v + v_off + 0, dv_s * d_lam[0]);
                    atomic_add_real(v + v_off + 1, dv_s * d_lam[1]);
                    atomic_add_real(v + v_off + 2, dv_s * d_lam[2]);
                }
            }

            if (is_free) {
                real_t neg_d[3] = {-d_lam[0], -d_lam[1], -d_lam[2]};
                real_t tau_imp[3], dx_b[3], dth[3];
                cross3(r_w, neg_d, tau_imp);
                if (has_w6) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        dx_b[r] = (Wvv_cur[r * 3 + 0] * neg_d[0] + Wvv_cur[r * 3 + 1] * neg_d[1] + Wvv_cur[r * 3 + 2] * neg_d[2])
                                + (Wvw_cur[r * 3 + 0] * tau_imp[0] + Wvw_cur[r * 3 + 1] * tau_imp[1] + Wvw_cur[r * 3 + 2] * tau_imp[2]);
                        dth[r]  = (Wvw_cur[0 * 3 + r] * neg_d[0] + Wvw_cur[1 * 3 + r] * neg_d[1] + Wvw_cur[2 * 3 + r] * neg_d[2])
                                + (Www_cur[r * 3 + 0] * tau_imp[0] + Www_cur[r * 3 + 1] * tau_imp[1] + Www_cur[r * 3 + 2] * tau_imp[2]);
                    }
                } else {
                    dx_b[0] = inv_m_b * neg_d[0];
                    dx_b[1] = inv_m_b * neg_d[1];
                    dx_b[2] = inv_m_b * neg_d[2];
                    dth[0] = I_wb_inv[0] * tau_imp[0] + I_wb_inv[1] * tau_imp[1] + I_wb_inv[2] * tau_imp[2];
                    dth[1] = I_wb_inv[3] * tau_imp[0] + I_wb_inv[4] * tau_imp[1] + I_wb_inv[5] * tau_imp[2];
                    dth[2] = I_wb_inv[6] * tau_imp[0] + I_wb_inv[7] * tau_imp[1] + I_wb_inv[8] * tau_imp[2];
                }

                if (mode == 0) {
                    bx[0] += dx_b[0]; bx[1] += dx_b[1]; bx[2] += dx_b[2];
                    bv[0] += dx_b[0] * inv_dt_sub;
                    bv[1] += dx_b[1] * inv_dt_sub;
                    bv[2] += dx_b[2] * inv_dt_sub;
                    real_t bq_next[4];
                    qexp_step(bq, dth, R(1.0), bq_next);
                    bq[0] = bq_next[0]; bq[1] = bq_next[1]; bq[2] = bq_next[2]; bq[3] = bq_next[3];
                    bv[3] += dth[0] * inv_dt_sub;
                    bv[4] += dth[1] * inv_dt_sub;
                    bv[5] += dth[2] * inv_dt_sub;
                } else {
                    bv[0] += dx_b[0] * inv_dt_sub;
                    bv[1] += dx_b[1] * inv_dt_sub;
                    bv[2] += dx_b[2] * inv_dt_sub;
                    bv[3] += dth[0] * inv_dt_sub;
                    bv[4] += dth[1] * inv_dt_sub;
                    bv[5] += dth[2] * inv_dt_sub;
                }
            }

            real_t F_b[3] = {-d_lam[0] * inv_dt_scale, -d_lam[1] * inv_dt_scale, -d_lam[2] * inv_dt_scale};
            real_t p_ref[3];
            if (mode == 0) {
                p_ref[0] = p_tgt[0]; p_ref[1] = p_tgt[1]; p_ref[2] = p_tgt[2];
            } else {
                p_ref[0] = x[v_off + 0]; p_ref[1] = x[v_off + 1]; p_ref[2] = x[v_off + 2];
            }
            real_t r_tau[3] = {p_ref[0] - bx0[0], p_ref[1] - bx0[1], p_ref[2] - bx0[2]};
            real_t tau_b[3];
            cross3(r_tau, F_b, tau_b);
            w_acc[0] += F_b[0]; w_acc[1] += F_b[1]; w_acc[2] += F_b[2];
            w_acc[3] += tau_b[0]; w_acc[4] += tau_b[1]; w_acc[5] += tau_b[2];

            if (soft_tau_ext) {
                real_t J_v[3] = {d_lam[0] * inv_dt_sub, d_lam[1] * inv_dt_sub, d_lam[2] * inv_dt_sub};
                real_t stau[3];
                cross3(p_ref, J_v, stau);
                stau_acc[0] += stau[0]; stau_acc[1] += stau[1]; stau_acc[2] += stau[2];
                simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
            }
        }
    }

    if (mode == 0) {
        bx_cur[b_idx * 3 + 0] = bx[0]; bx_cur[b_idx * 3 + 1] = bx[1]; bx_cur[b_idx * 3 + 2] = bx[2];
        bq_cur[b_idx * 4 + 0] = bq[0]; bq_cur[b_idx * 4 + 1] = bq[1]; bq_cur[b_idx * 4 + 2] = bq[2]; bq_cur[b_idx * 4 + 3] = bq[3];
    }
    if (is_free) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) bv_cur[b_idx * 6 + k] = bv[k];
    }

    real_t* wdst = wrench_out + b_idx * 6;
    #pragma unroll
    for (int k = 0; k < 6; ++k) atomic_add_real(wdst + k, w_acc[k]);

    if (att_wrench_out) {
        real_t* awdst = att_wrench_out + b_idx * 6;
        #pragma unroll
        for (int k = 0; k < 6; ++k) atomic_add_real(awdst + k, w_acc[k]);
    }
    if (soft_tau_ext) {
        real_t* stdst = soft_tau_ext + e * 6;
        atomic_add_real(stdst + 0, stau_acc[0]);
        atomic_add_real(stdst + 1, stau_acc[1]);
        atomic_add_real(stdst + 2, stau_acc[2]);
        atomic_add_real(stdst + 3, simp_acc[0]);
        atomic_add_real(stdst + 4, simp_acc[1]);
        atomic_add_real(stdst + 5, simp_acc[2]);
    }
}

__device__ __forceinline__ void couple_bodies_vertex_device(
    int B, int V, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t vertex_radius, real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    int has_pins, int has_att,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ vert_att_body,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    if (has_pins && pin_mask[idx] != 0) return;

    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;
    int att_b = has_att ? vert_att_body[vi] : -1;
    real_t m_i = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m_i;

    real_t px[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));

    for (int b = 0; b < N_b; ++b) {
        if (b == att_b) continue;
        int b_idx = e * N_b + b;
        real_t rb = body_r[b_idx];
        if (rb <= R(0.0)) continue;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, m_i, vertex_radius,
                bx, bv, bv + 3, bx, rb, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    for (int c = 0; c < N_c; ++c) {
        int owner = cap_owner[c];
        if (owner < 0 || owner >= N_b || owner == att_b) continue;
        real_t rc = cap_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_c + c;
        const real_t* ca = cap_a + c_idx * 3;
        const real_t* cb = cap_b + c_idx * 3;
        real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap[3] = {px[0] - ca[0], px[1] - ca[1], px[2] - ca[2]};
        real_t ab2 = dot3(ab, ab);
        real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};

        int b_idx = e * N_b + owner;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, m_i, vertex_radius,
                bx, bv, bv + 3, closest, rc, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    if (N_box > 0) {
        int n_ov = 0;
        for (int k = 0; k < N_box; ++k) {
            int owner = box_owner[k];
            if (owner < 0 || owner >= N_b || owner == att_b) continue;
            int k_idx = e * N_box + k;
            if (obb_point_overlaps(px, vertex_radius, box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3)) {
                n_ov += 1;
            }
        }
        if (n_ov > 0) {
            real_t pv0[3] = {pv[0], pv[1], pv[2]};
            real_t J_sum[3] = {R(0.0), R(0.0), R(0.0)};
            real_t dx_corr[3] = {R(0.0), R(0.0), R(0.0)};
            real_t vt_share = R(1.0) / (real_t)n_ov;
            real_t push_w = R(0.35) * vt_share;
            int n_box_hits = 0;
            for (int k = 0; k < N_box; ++k) {
                int owner = box_owner[k];
                if (owner < 0 || owner >= N_b || owner == att_b) continue;
                int k_idx = e * N_box + k;
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3], push[3];
                if (eval_rigid_obb_contact_impulse(
                        px, pv0, m_i, vertex_radius,
                        bx, bv, bv + 3,
                        box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                        dt_imp, mu, restitution, k_user, c_user, J, r_lev, push, vt_share)) {
                    J_sum[0] += J[0];
                    J_sum[1] += J[1];
                    J_sum[2] += J[2];
                    dx_corr[0] += push_w * push[0];
                    dx_corr[1] += push_w * push[1];
                    dx_corr[2] += push_w * push[2];
                    n_box_hits += 1;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t tau[3];
                    cross3(r_lev, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]);
                    atomic_add_real(wdst + 1, neg_F[1]);
                    atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]);
                    atomic_add_real(wdst + 4, tau[1]);
                    atomic_add_real(wdst + 5, tau[2]);
                }
            }
            if (n_box_hits > 0) {
                pv[0] += J_sum[0] * inv_m;
                pv[1] += J_sum[1] * inv_m;
                pv[2] += J_sum[2] * inv_m;
                x[off + 0] = px[0] + dx_corr[0];
                x[off + 1] = px[1] + dx_corr[1];
                x[off + 2] = px[2] + dx_corr[2];
            }
        }
    }

    v[off + 0] = pv[0];
    v[off + 1] = pv[1];
    v[off + 2] = pv[2];
}

extern "C" __global__ void continuum_advance_virtual_bodies_kernel(
    int total_b,
    real_t dt_sub,
    real_t* __restrict__ bx_cur,      // [B, N_b, 3]
    real_t* __restrict__ bq_cur,      // [B, N_b, 4]
    const real_t* __restrict__ bv_cur // [B, N_b, 6]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_b) return;
    int off3 = idx * 3;
    int off4 = idx * 4;
    int off6 = idx * 6;
    bx_cur[off3 + 0] += dt_sub * bv_cur[off6 + 0];
    bx_cur[off3 + 1] += dt_sub * bv_cur[off6 + 1];
    bx_cur[off3 + 2] += dt_sub * bv_cur[off6 + 2];
    real_t q[4] = {bq_cur[off4 + 0], bq_cur[off4 + 1], bq_cur[off4 + 2], bq_cur[off4 + 3]};
    real_t qn[4];
    qexp_step(q, bv_cur + off6 + 3, dt_sub, qn);
    bq_cur[off4 + 0] = qn[0];
    bq_cur[off4 + 1] = qn[1];
    bq_cur[off4 + 2] = qn[2];
    bq_cur[off4 + 3] = qn[3];
}

extern "C" __global__ void continuum_apply_substep_wrench_kernel(
    int B, int N_b,
    real_t dt_tot,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ body_inv_w6x6,
    const real_t* __restrict__ bq_cur,
    const real_t* __restrict__ substep_wrench,
    real_t* __restrict__ bv_cur
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N_b) return;

    const real_t* w = substep_wrench + idx * 6;
    real_t jx = dt_tot * w[0];
    real_t jy = dt_tot * w[1];
    real_t jz = dt_tot * w[2];
    real_t tx = dt_tot * w[3];
    real_t ty = dt_tot * w[4];
    real_t tz = dt_tot * w[5];

    real_t q0[4] = {bq_0[idx * 4 + 0], bq_0[idx * 4 + 1], bq_0[idx * 4 + 2], bq_0[idx * 4 + 3]};
    real_t qc[4] = {bq_cur[idx * 4 + 0], bq_cur[idx * 4 + 1], bq_cur[idx * 4 + 2], bq_cur[idx * 4 + 3]};
    real_t q0c[4], qrel[4], R_rel[9];
    unit4(q0, q0);
    unit4(qc, qc);
    qconj(q0, q0c);
    qmul(qc, q0c, qrel);
    unit4(qrel, qrel);
    qto_mat(qrel, R_rel);

    real_t* bv = bv_cur + idx * 6;
    if (body_inv_w6x6 != nullptr) {
        const real_t* W0 = body_inv_w6x6 + idx * 36;
        real_t Wvv0[9], Wvw0[9], Www0[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                Wvv0[r * 3 + c] = W0[r * 6 + c];
                Wvw0[r * 3 + c] = W0[r * 6 + (3 + c)];
                Www0[r * 3 + c] = W0[(3 + r) * 6 + (3 + c)];
            }
        }
        real_t tr = Wvv0[0] + Wvv0[4] + Wvv0[8] + Www0[0] + Www0[4] + Www0[8];
        if (!r_isfinite(tr) || tr <= EPS_PIVOT) return;
        real_t Wvv[9], Wvw[9], Www[9];
        cont_rotate_tensor(R_rel, Wvv0, Wvv);
        cont_rotate_tensor(R_rel, Wvw0, Wvw);
        cont_rotate_tensor(R_rel, Www0, Www);
        bv[0] += Wvv[0]*jx + Wvv[1]*jy + Wvv[2]*jz + Wvw[0]*tx + Wvw[1]*ty + Wvw[2]*tz;
        bv[1] += Wvv[3]*jx + Wvv[4]*jy + Wvv[5]*jz + Wvw[3]*tx + Wvw[4]*ty + Wvw[5]*tz;
        bv[2] += Wvv[6]*jx + Wvv[7]*jy + Wvv[8]*jz + Wvw[6]*tx + Wvw[7]*ty + Wvw[8]*tz;
        bv[3] += Wvw[0]*jx + Wvw[3]*jy + Wvw[6]*jz + Www[0]*tx + Www[1]*ty + Www[2]*tz;
        bv[4] += Wvw[1]*jx + Wvw[4]*jy + Wvw[7]*jz + Www[3]*tx + Www[4]*ty + Www[5]*tz;
        bv[5] += Wvw[2]*jx + Wvw[5]*jy + Wvw[8]*jz + Www[6]*tx + Www[7]*ty + Www[8]*tz;
        return;
    }

    real_t mb = body_m[idx];
    if (mb <= EPS_SAFE || mb >= R(1e12)) return;
    real_t inv_m = R(1.0) / mb;
    bv[0] += jx * inv_m;
    bv[1] += jy * inv_m;
    bv[2] += jz * inv_m;

    real_t Iw[9];
    cont_rotate_tensor(R_rel, binvI_0 + idx * 9, Iw);

    bv[3] += Iw[0] * tx + Iw[1] * ty + Iw[2] * tz;
    bv[4] += Iw[3] * tx + Iw[4] * ty + Iw[5] * tz;
    bv[5] += Iw[6] * tx + Iw[7] * ty + Iw[8] * tz;
}

extern "C" __global__ void continuum_xpbd_sdf_contact_kernel(
    int B, int V, int N_b, int N_c, int N_box,
    real_t dt_sub, real_t dt_wrench,
    real_t sdf_mu, real_t vertex_radius,
    real_t body_mu, real_t k_user,
    int has_pins, int has_att,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const int* __restrict__ vert_att_body,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bx_cur,
    const real_t* __restrict__ bv_cur,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ body_wrench,
    real_t* __restrict__ substep_wrench,
    real_t* __restrict__ soft_tau_ext,
    int* __restrict__ sdf_hit_flag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;

    if (has_pins && pin_mask[idx] != 0) {
        x[off + 0] = pin_pos[off + 0];
        x[off + 1] = pin_pos[off + 1];
        x[off + 2] = pin_pos[off + 2];
        return;
    }

    real_t px[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t xp[3] = {x_prev[off + 0], x_prev[off + 1], x_prev[off + 2]};
    real_t m_i = r_max(m_v[vi], EPS_SAFE);

    if (N_b > 0 || N_c > 0 || N_box > 0) {
        int att_b = has_att ? vert_att_body[vi] : -1;
        real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
        real_t inv_dt_scale = inv_dt_sub / r_max(dt_wrench, R(1e-12));
        real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
        real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};

        for (int b = 0; b < N_b; ++b) {
            if (b == att_b) continue;
            int b_idx = e * N_b + b;
            real_t rb = body_r[b_idx];
            if (rb <= R(0.0)) continue;
            const real_t* bx = bx_cur + b_idx * 3;
            const real_t* bx0 = bx_0 + b_idx * 3;
            const real_t* bv = bv_cur + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t dx_h[3], pc[3];
            if (eval_xpbd_rigid_contact_disp(
                    px, xp, m_i, vertex_radius,
                    bx, bv, bv + 3, bx, rb, mb,
                    dt_sub, body_mu, k_user, dx_h, pc)) {
                px[0] += dx_h[0]; px[1] += dx_h[1]; px[2] += dx_h[2];
                real_t F_b[3] = {
                    -dx_h[0] * m_i * inv_dt_scale,
                    -dx_h[1] * m_i * inv_dt_scale,
                    -dx_h[2] * m_i * inv_dt_scale,
                };
                real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                real_t tau0[3], tauc[3];
                cross3(r0, F_b, tau0);
                cross3(rc_lev, F_b, tauc);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, F_b[0]);
                atomic_add_real(wdst + 1, F_b[1]);
                atomic_add_real(wdst + 2, F_b[2]);
                atomic_add_real(wdst + 3, tau0[0]);
                atomic_add_real(wdst + 4, tau0[1]);
                atomic_add_real(wdst + 5, tau0[2]);
                if (substep_wrench) {
                    real_t* sw = substep_wrench + b_idx * 6;
                    atomic_add_real(sw + 0, F_b[0]);
                    atomic_add_real(sw + 1, F_b[1]);
                    atomic_add_real(sw + 2, F_b[2]);
                    atomic_add_real(sw + 3, tauc[0]);
                    atomic_add_real(sw + 4, tauc[1]);
                    atomic_add_real(sw + 5, tauc[2]);
                }
                if (soft_tau_ext) {
                    real_t J_v[3] = {
                        dx_h[0] * m_i * inv_dt_sub,
                        dx_h[1] * m_i * inv_dt_sub,
                        dx_h[2] * m_i * inv_dt_sub,
                    };
                    real_t st[3];
                    cross3(pc, J_v, st);
                    stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
                    simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
                }
            }
        }

        for (int c = 0; c < N_c; ++c) {
            int owner = cap_owner[c];
            if (owner < 0 || owner >= N_b || owner == att_b) continue;
            real_t rc = cap_r[c];
            if (rc <= R(0.0)) continue;
            int c_idx = e * N_c + c;
            const real_t* ca = cap_a + c_idx * 3;
            const real_t* cb = cap_b + c_idx * 3;
            real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
            real_t ap[3] = {px[0] - ca[0], px[1] - ca[1], px[2] - ca[2]};
            real_t ab2 = dot3(ab, ab);
            real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
            real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};

            int b_idx = e * N_b + owner;
            const real_t* bx = bx_cur + b_idx * 3;
            const real_t* bx0 = bx_0 + b_idx * 3;
            const real_t* bv = bv_cur + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t dx_h[3], pc[3];
            if (eval_xpbd_rigid_contact_disp(
                    px, xp, m_i, vertex_radius,
                    bx, bv, bv + 3, closest, rc, mb,
                    dt_sub, body_mu, k_user, dx_h, pc)) {
                px[0] += dx_h[0]; px[1] += dx_h[1]; px[2] += dx_h[2];
                real_t F_b[3] = {
                    -dx_h[0] * m_i * inv_dt_scale,
                    -dx_h[1] * m_i * inv_dt_scale,
                    -dx_h[2] * m_i * inv_dt_scale,
                };
                real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                real_t tau0[3], tauc[3];
                cross3(r0, F_b, tau0);
                cross3(rc_lev, F_b, tauc);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, F_b[0]);
                atomic_add_real(wdst + 1, F_b[1]);
                atomic_add_real(wdst + 2, F_b[2]);
                atomic_add_real(wdst + 3, tau0[0]);
                atomic_add_real(wdst + 4, tau0[1]);
                atomic_add_real(wdst + 5, tau0[2]);
                if (substep_wrench) {
                    real_t* sw = substep_wrench + b_idx * 6;
                    atomic_add_real(sw + 0, F_b[0]);
                    atomic_add_real(sw + 1, F_b[1]);
                    atomic_add_real(sw + 2, F_b[2]);
                    atomic_add_real(sw + 3, tauc[0]);
                    atomic_add_real(sw + 4, tauc[1]);
                    atomic_add_real(sw + 5, tauc[2]);
                }
                if (soft_tau_ext) {
                    real_t J_v[3] = {
                        dx_h[0] * m_i * inv_dt_sub,
                        dx_h[1] * m_i * inv_dt_sub,
                        dx_h[2] * m_i * inv_dt_sub,
                    };
                    real_t st[3];
                    cross3(pc, J_v, st);
                    stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
                    simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
                }
            }
        }

        if (N_box > 0) {
            int n_ov = 0;
            for (int k = 0; k < N_box; ++k) {
                int owner = box_owner[k];
                if (owner < 0 || owner >= N_b || owner == att_b) continue;
                int k_idx = e * N_box + k;
                if (obb_point_overlaps(px, vertex_radius, box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3)) {
                    n_ov += 1;
                }
            }
            if (n_ov > 0) {
                real_t px0[3] = {px[0], px[1], px[2]};
                real_t dx_sum[3] = {R(0.0), R(0.0), R(0.0)};
                real_t vt_share = R(1.0) / (real_t)n_ov;
                int n_hits = 0;
                for (int k = 0; k < N_box; ++k) {
                    int owner = box_owner[k];
                    if (owner < 0 || owner >= N_b || owner == att_b) continue;
                    int k_idx = e * N_box + k;
                    int b_idx = e * N_b + owner;
                    const real_t* bx = bx_cur + b_idx * 3;
                    const real_t* bx0 = bx_0 + b_idx * 3;
                    const real_t* bv = bv_cur + b_idx * 6;
                    real_t mb = body_m[b_idx];
                    real_t dx_h[3], pc[3];
                    if (eval_xpbd_rigid_obb_contact_disp(
                            px0, xp, m_i, vertex_radius,
                            bx, bv, bv + 3,
                            box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                            dt_sub, body_mu, k_user, vt_share, dx_h, pc)) {
                        dx_sum[0] += dx_h[0];
                        dx_sum[1] += dx_h[1];
                        dx_sum[2] += dx_h[2];
                        n_hits += 1;
                        real_t F_b[3] = {
                            -dx_h[0] * m_i * inv_dt_scale,
                            -dx_h[1] * m_i * inv_dt_scale,
                            -dx_h[2] * m_i * inv_dt_scale,
                        };
                        real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                        real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                        real_t tau0[3], tauc[3];
                        cross3(r0, F_b, tau0);
                        cross3(rc_lev, F_b, tauc);
                        real_t* wdst = body_wrench + b_idx * 6;
                        atomic_add_real(wdst + 0, F_b[0]);
                        atomic_add_real(wdst + 1, F_b[1]);
                        atomic_add_real(wdst + 2, F_b[2]);
                        atomic_add_real(wdst + 3, tau0[0]);
                        atomic_add_real(wdst + 4, tau0[1]);
                        atomic_add_real(wdst + 5, tau0[2]);
                        if (substep_wrench) {
                            real_t* sw = substep_wrench + b_idx * 6;
                            atomic_add_real(sw + 0, F_b[0]);
                            atomic_add_real(sw + 1, F_b[1]);
                            atomic_add_real(sw + 2, F_b[2]);
                            atomic_add_real(sw + 3, tauc[0]);
                            atomic_add_real(sw + 4, tauc[1]);
                            atomic_add_real(sw + 5, tauc[2]);
                        }
                        if (soft_tau_ext) {
                            real_t J_v[3] = {
                                dx_h[0] * m_i * inv_dt_sub,
                                dx_h[1] * m_i * inv_dt_sub,
                                dx_h[2] * m_i * inv_dt_sub,
                            };
                            real_t st[3];
                            cross3(pc, J_v, st);
                            stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
                            simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
                        }
                    }
                }
                if (n_hits > 0) {
                    px[0] = px0[0] + dx_sum[0];
                    px[1] = px0[1] + dx_sum[1];
                    px[2] = px0[2] + dx_sum[2];
                }
            }
        }

        if (soft_tau_ext && (
                stau_acc[0] != R(0.0) || stau_acc[1] != R(0.0) || stau_acc[2] != R(0.0)
                || simp_acc[0] != R(0.0) || simp_acc[1] != R(0.0) || simp_acc[2] != R(0.0))) {
            atomic_add_real(soft_tau_ext + e * 6 + 0, stau_acc[0]);
            atomic_add_real(soft_tau_ext + e * 6 + 1, stau_acc[1]);
            atomic_add_real(soft_tau_ext + e * 6 + 2, stau_acc[2]);
            atomic_add_real(soft_tau_ext + e * 6 + 3, simp_acc[0]);
            atomic_add_real(soft_tau_ext + e * 6 + 4, simp_acc[1]);
            atomic_add_real(soft_tau_ext + e * 6 + 5, simp_acc[2]);
        }
    }

    SdfHit hit = sdf_world_query(px[0], px[1], px[2], sdf_buf);
    real_t pen = vertex_radius - hit.phi;
    if (pen > R(0.0)) {
        if (sdf_hit_flag) sdf_hit_flag[e] = 1;
        real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
        px[0] += pen * nx;
        px[1] += pen * ny;
        px[2] += pen * nz;
        real_t dx[3] = {px[0] - xp[0], px[1] - xp[1], px[2] - xp[2]};
        real_t dn = dx[0] * nx + dx[1] * ny + dx[2] * nz;
        real_t dtx = dx[0] - dn * nx;
        real_t dty = dx[1] - dn * ny;
        real_t dtz = dx[2] - dn * nz;
        real_t dt_mag = r_sqrt(dtx * dtx + dty * dty + dtz * dtz);
        if (sdf_mu > R(0.0) && dt_mag > EPS_SAFE) {
            real_t fric = r_min(sdf_mu * pen, dt_mag);
            real_t sc = -fric / dt_mag;
            px[0] += sc * dtx;
            px[1] += sc * dty;
            px[2] += sc * dtz;
        }
    }

    x[off + 0] = px[0];
    x[off + 1] = px[1];
    x[off + 2] = px[2];
}

extern "C" __global__ void continuum_compute_ang_mom_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    int has_ext_f, int has_aero,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ f_aero,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    real_t* __restrict__ L_out,
    real_t* __restrict__ soft_tau_ext,
    int* __restrict__ sdf_hit_flag
) {
    int e = blockIdx.x;
    if (e >= B) return;
    int tid = threadIdx.x;

    __shared__ real_t s_L[6 * 256];
    real_t lx = R(0.0), ly = R(0.0), lz = R(0.0);
    real_t px_sum = R(0.0), py_sum = R(0.0), pz_sum = R(0.0);
    for (int vi = tid; vi < V; vi += 256) {
        int off = (e * V + vi) * 3;
        real_t m = r_max(m_v[vi], EPS_SAFE);
        real_t px = x[off + 0], py = x[off + 1], pz = x[off + 2];
        real_t fx = m * gx + (has_ext_f ? ext_f[off + 0] : R(0.0)) + (has_aero ? f_aero[off + 0] : R(0.0));
        real_t fy = m * gy + (has_ext_f ? ext_f[off + 1] : R(0.0)) + (has_aero ? f_aero[off + 1] : R(0.0));
        real_t fz = m * gz + (has_ext_f ? ext_f[off + 2] : R(0.0)) + (has_aero ? f_aero[off + 2] : R(0.0));
        real_t qx = m * v[off + 0] + dt_sub * fx;
        real_t qy = m * v[off + 1] + dt_sub * fy;
        real_t qz = m * v[off + 2] + dt_sub * fz;
        px_sum += qx; py_sum += qy; pz_sum += qz;
        lx += py * qz - pz * qy;
        ly += pz * qx - px * qz;
        lz += px * qy - py * qx;
    }
    s_L[0 * 256 + tid] = lx;
    s_L[1 * 256 + tid] = ly;
    s_L[2 * 256 + tid] = lz;
    s_L[3 * 256 + tid] = px_sum;
    s_L[4 * 256 + tid] = py_sum;
    s_L[5 * 256 + tid] = pz_sum;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_L[k * 256 + tid] += s_L[k * 256 + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        L_out[e * 6 + 0] = s_L[0 * 256];
        L_out[e * 6 + 1] = s_L[1 * 256];
        L_out[e * 6 + 2] = s_L[2 * 256];
        L_out[e * 6 + 3] = s_L[3 * 256];
        L_out[e * 6 + 4] = s_L[4 * 256];
        L_out[e * 6 + 5] = s_L[5 * 256];
        #pragma unroll
        for (int k = 0; k < 6; ++k) soft_tau_ext[e * 6 + k] = R(0.0);
        sdf_hit_flag[e] = 0;
    }
}

extern "C" __global__ void continuum_xpbd_angular_fix_kernel(
    int B, int V,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ L_start,
    const real_t* __restrict__ soft_tau_ext,
    const int* __restrict__ sdf_hit_flag,
    const real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int e = blockIdx.x;
    if (e >= B) return;
    if (sdf_hit_flag[e] != 0) return;
    int tid = threadIdx.x;

    __shared__ real_t s_buf[10 * 256];
    __shared__ real_t s_xcm[3];
    __shared__ real_t s_dv[3];
    __shared__ real_t s_dL[3];
    __shared__ real_t s_dw[3];
    __shared__ int s_ok;
    __shared__ int s_ok_lin;

    real_t ms = R(0.0), mx = R(0.0), my = R(0.0), mz = R(0.0);
    real_t pxs = R(0.0), pys = R(0.0), pzs = R(0.0);
    real_t lx = R(0.0), ly = R(0.0), lz = R(0.0);
    for (int vi = tid; vi < V; vi += 256) {
        int off = (e * V + vi) * 3;
        real_t m = r_max(m_v[vi], EPS_SAFE);
        real_t px = x[off + 0], py = x[off + 1], pz = x[off + 2];
        real_t vx = m * v[off + 0], vy = m * v[off + 1], vz = m * v[off + 2];
        ms += m;
        mx += m * px; my += m * py; mz += m * pz;
        pxs += vx; pys += vy; pzs += vz;
        lx += py * vz - pz * vy;
        ly += pz * vx - px * vz;
        lz += px * vy - py * vx;
    }
    s_buf[0 * 256 + tid] = ms;
    s_buf[1 * 256 + tid] = mx;
    s_buf[2 * 256 + tid] = my;
    s_buf[3 * 256 + tid] = mz;
    s_buf[4 * 256 + tid] = lx;
    s_buf[5 * 256 + tid] = ly;
    s_buf[6 * 256 + tid] = lz;
    s_buf[7 * 256 + tid] = pxs;
    s_buf[8 * 256 + tid] = pys;
    s_buf[9 * 256 + tid] = pzs;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 10; ++k) s_buf[k * 256 + tid] += s_buf[k * 256 + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        real_t m_tot = s_buf[0];
        s_ok = 0;
        s_ok_lin = 0;
        if (m_tot > EPS_SAFE) {
            real_t inv_m = R(1.0) / m_tot;
            s_xcm[0] = s_buf[1 * 256] * inv_m;
            s_xcm[1] = s_buf[2 * 256] * inv_m;
            s_xcm[2] = s_buf[3 * 256] * inv_m;
            real_t dP[3] = {
                (L_start[e * 6 + 3] + soft_tau_ext[e * 6 + 3]) - s_buf[7 * 256],
                (L_start[e * 6 + 4] + soft_tau_ext[e * 6 + 4]) - s_buf[8 * 256],
                (L_start[e * 6 + 5] + soft_tau_ext[e * 6 + 5]) - s_buf[9 * 256],
            };
            real_t dp2 = dP[0] * dP[0] + dP[1] * dP[1] + dP[2] * dP[2];
            if (r_isfinite(dp2) && dp2 > R(0.0)) {
                s_dv[0] = dP[0] * inv_m;
                s_dv[1] = dP[1] * inv_m;
                s_dv[2] = dP[2] * inv_m;
                s_ok_lin = 1;
            } else {
                s_dv[0] = R(0.0); s_dv[1] = R(0.0); s_dv[2] = R(0.0);
                dP[0] = R(0.0); dP[1] = R(0.0); dP[2] = R(0.0);
            }
            real_t dL_lin[3];
            cross3(s_xcm, dP, dL_lin);
            s_dL[0] = (L_start[e * 6 + 0] + soft_tau_ext[e * 6 + 0]) - (s_buf[4 * 256] + dL_lin[0]);
            s_dL[1] = (L_start[e * 6 + 1] + soft_tau_ext[e * 6 + 1]) - (s_buf[5 * 256] + dL_lin[1]);
            s_dL[2] = (L_start[e * 6 + 2] + soft_tau_ext[e * 6 + 2]) - (s_buf[6 * 256] + dL_lin[2]);
            real_t dl2 = s_dL[0] * s_dL[0] + s_dL[1] * s_dL[1] + s_dL[2] * s_dL[2];
            if (r_isfinite(dl2) && dl2 > R(0.0)) s_ok = 1;
        }
    }
    __syncthreads();
    if (!s_ok && !s_ok_lin) return;
    if (!s_ok) {
        real_t dv_c[3] = {s_dv[0], s_dv[1], s_dv[2]};
        for (int vi = tid; vi < V; vi += 256) {
            int off = (e * V + vi) * 3;
            v[off + 0] += dv_c[0];
            v[off + 1] += dv_c[1];
            v[off + 2] += dv_c[2];
        }
        return;
    }

    real_t ixx = R(0.0), iyy = R(0.0), izz = R(0.0);
    real_t ixy = R(0.0), ixz = R(0.0), iyz = R(0.0);
    for (int vi = tid; vi < V; vi += 256) {
        int off = (e * V + vi) * 3;
        real_t m = r_max(m_v[vi], EPS_SAFE);
        real_t rx = x[off + 0] - s_xcm[0];
        real_t ry = x[off + 1] - s_xcm[1];
        real_t rz = x[off + 2] - s_xcm[2];
        real_t r2 = rx * rx + ry * ry + rz * rz;
        ixx += m * (r2 - rx * rx);
        iyy += m * (r2 - ry * ry);
        izz += m * (r2 - rz * rz);
        ixy -= m * rx * ry;
        ixz -= m * rx * rz;
        iyz -= m * ry * rz;
    }
    s_buf[0 * 256 + tid] = ixx;
    s_buf[1 * 256 + tid] = iyy;
    s_buf[2 * 256 + tid] = izz;
    s_buf[3 * 256 + tid] = ixy;
    s_buf[4 * 256 + tid] = ixz;
    s_buf[5 * 256 + tid] = iyz;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_buf[k * 256 + tid] += s_buf[k * 256 + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_ok = 0;
        real_t I00 = s_buf[0 * 256], I11 = s_buf[1 * 256], I22 = s_buf[2 * 256];
        real_t I01 = s_buf[3 * 256], I02 = s_buf[4 * 256], I12 = s_buf[5 * 256];
        real_t tr = I00 + I11 + I22;
        if (tr > EPS_PIVOT && r_isfinite(tr)) {
            real_t inv_tr = R(1.0) / tr;
            real_t reg = R(1e-12);
            real_t I_n[9] = {
                I00 * inv_tr + reg, I01 * inv_tr,       I02 * inv_tr,
                I01 * inv_tr,       I11 * inv_tr + reg, I12 * inv_tr,
                I02 * inv_tr,       I12 * inv_tr,       I22 * inv_tr + reg,
            };
            real_t I_n_inv[9];
            if (cont_inv3x3(I_n, I_n_inv)) {
                s_dw[0] = inv_tr * (I_n_inv[0] * s_dL[0] + I_n_inv[1] * s_dL[1] + I_n_inv[2] * s_dL[2]);
                s_dw[1] = inv_tr * (I_n_inv[3] * s_dL[0] + I_n_inv[4] * s_dL[1] + I_n_inv[5] * s_dL[2]);
                s_dw[2] = inv_tr * (I_n_inv[6] * s_dL[0] + I_n_inv[7] * s_dL[1] + I_n_inv[8] * s_dL[2]);
                if (r_isfinite(s_dw[0]) && r_isfinite(s_dw[1]) && r_isfinite(s_dw[2])) s_ok = 1;
            }
        }
    }
    __syncthreads();
    if (!s_ok) {
        if (s_ok_lin) {
            real_t dv_c[3] = {s_dv[0], s_dv[1], s_dv[2]};
            for (int vi = tid; vi < V; vi += 256) {
                int off = (e * V + vi) * 3;
                v[off + 0] += dv_c[0];
                v[off + 1] += dv_c[1];
                v[off + 2] += dv_c[2];
            }
        }
        return;
    }

    real_t dv_c[3] = {s_dv[0], s_dv[1], s_dv[2]};
    real_t dw[3] = {s_dw[0], s_dw[1], s_dw[2]};
    for (int vi = tid; vi < V; vi += 256) {
        int off = (e * V + vi) * 3;
        real_t r[3] = {x[off + 0] - s_xcm[0], x[off + 1] - s_xcm[1], x[off + 2] - s_xcm[2]};
        real_t dv[3];
        cross3(dw, r, dv);
        v[off + 0] += dv_c[0] + dv[0];
        v[off + 1] += dv_c[1] + dv[1];
        v[off + 2] += dv_c[2] + dv[2];
    }
}

extern "C" __global__ void continuum_self_col_clear_hash_kernel(
    int total_buckets,
    int* __restrict__ cell_head
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_buckets) return;
    cell_head[idx] = -1;
}

extern "C" __global__ void continuum_self_col_insert_hash_kernel(
    int B, int V, int M_buckets,
    real_t inv_cell_size,
    const real_t* __restrict__ x,
    int* __restrict__ cell_head,
    int* __restrict__ cell_next,
    int* __restrict__ cell_coord
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int i = idx - e * V;
    int off = idx * 3;

    int ix = (int)cont_floor(x[off + 0] * inv_cell_size);
    int iy = (int)cont_floor(x[off + 1] * inv_cell_size);
    int iz = (int)cont_floor(x[off + 2] * inv_cell_size);
    cell_coord[off + 0] = ix;
    cell_coord[off + 1] = iy;
    cell_coord[off + 2] = iz;

    uint32_t b = cont_spatial_hash(ix, iy, iz, (uint32_t)(M_buckets - 1));
    int old = atomicExch(cell_head + e * M_buckets + (int)b, i);
    cell_next[idx] = old;
}

extern "C" __global__ void continuum_self_col_xpbd_dx_kernel(
    int B, int V, int M_buckets,
    real_t d_min, real_t relax, real_t mu_self,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ excl_offsets,
    const int* __restrict__ excl_ids,
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ x_prev,
    const real_t* __restrict__ x,
    real_t* __restrict__ dx_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        dx_out[off + 0] = R(0.0); dx_out[off + 1] = R(0.0); dx_out[off + 2] = R(0.0);
        return;
    }

    int e = idx / V;
    int i = idx - e * V;
    int pbase = e * V;
    int hbase = e * M_buckets;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t xpi[3] = {x_prev[off + 0], x_prev[off + 1], x_prev[off + 2]};
    real_t w_i = R(1.0) / r_max(m_v[i], EPS_SAFE);
    int ix = cell_coord[off + 0];
    int iy = cell_coord[off + 1];
    int iz = cell_coord[off + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t d_min2 = d_min * d_min;

    real_t dx_acc[3] = {R(0.0), R(0.0), R(0.0)};
    for (int ox = -1; ox <= 1; ++ox) {
        int cx = ix + ox;
        for (int oy = -1; oy <= 1; ++oy) {
            int cy = iy + oy;
            for (int oz = -1; oz <= 1; ++oz) {
                int cz = iz + oz;
                uint32_t b = cont_spatial_hash(cx, cy, cz, mask);
                for (int j = cell_head[hbase + (int)b]; j != -1; j = cell_next[pbase + j]) {
                    if (j == i) continue;
                    int j_idx = pbase + j;
                    int joff = j_idx * 3;
                    if (cell_coord[joff + 0] != cx || cell_coord[joff + 1] != cy || cell_coord[joff + 2] != cz) {
                        continue;
                    }
                    if (cont_is_excluded(i, j, excl_offsets, excl_ids)) continue;

                    real_t d[3] = {xi[0] - x[joff + 0], xi[1] - x[joff + 1], xi[2] - x[joff + 2]};
                    real_t d2 = dot3(d, d);
                    if (!r_isfinite(d2) || d2 >= d_min2) continue;

                    real_t w_j = (has_pins && pin_mask[j_idx] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[j], EPS_SAFE));
                    real_t w_sum = w_i + w_j;
                    if (w_sum <= EPS_PIVOT) continue;

                    real_t n[3], pen;
                    if (d2 > EPS_PIVOT) {
                        real_t dist = r_sqrt(d2);
                        real_t inv_d = R(1.0) / dist;
                        n[0] = d[0] * inv_d; n[1] = d[1] * inv_d; n[2] = d[2] * inv_d;
                        pen = d_min - dist;
                    } else {
                        n[0] = R(0.0); n[1] = R(0.0); n[2] = (i < j) ? R(1.0) : R(-1.0);
                        pen = d_min;
                    }

                    real_t sc = relax * (w_i / w_sum);
                    dx_acc[0] += sc * pen * n[0];
                    dx_acc[1] += sc * pen * n[1];
                    dx_acc[2] += sc * pen * n[2];

                    if (mu_self > R(0.0)) {
                        real_t dx_rel[3] = {
                            (xi[0] - xpi[0]) - (x[joff + 0] - x_prev[joff + 0]),
                            (xi[1] - xpi[1]) - (x[joff + 1] - x_prev[joff + 1]),
                            (xi[2] - xpi[2]) - (x[joff + 2] - x_prev[joff + 2]),
                        };
                        real_t dx_n = dot3(dx_rel, n);
                        real_t dx_t[3] = {dx_rel[0] - dx_n * n[0], dx_rel[1] - dx_n * n[1], dx_rel[2] - dx_n * n[2]};
                        real_t dx_t_mag = norm3(dx_t);
                        if (dx_t_mag > EPS_SAFE) {
                            real_t fric = r_min(mu_self * pen, R(0.5) * dx_t_mag);
                            real_t fs = -sc * fric / dx_t_mag;
                            dx_acc[0] += fs * dx_t[0];
                            dx_acc[1] += fs * dx_t[1];
                            dx_acc[2] += fs * dx_t[2];
                        }
                    }
                }
            }
        }
    }

    dx_out[off + 0] = dx_acc[0];
    dx_out[off + 1] = dx_acc[1];
    dx_out[off + 2] = dx_acc[2];
}

extern "C" __global__ void continuum_apply_dx_kernel(
    int total_v3,
    const real_t* __restrict__ dx_in,
    real_t* __restrict__ x
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v3) return;
    x[idx] += dx_in[idx];
}

extern "C" __global__ void continuum_self_col_explicit_kernel(
    int B, int V, int M_buckets,
    real_t d_min, real_t dt_sub, real_t mu_self,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ excl_offsets,
    const int* __restrict__ excl_ids,
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    real_t* __restrict__ dx_out,
    real_t* __restrict__ dv_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        dx_out[off + 0] = R(0.0); dx_out[off + 1] = R(0.0); dx_out[off + 2] = R(0.0);
        dv_out[off + 0] = R(0.0); dv_out[off + 1] = R(0.0); dv_out[off + 2] = R(0.0);
        return;
    }

    int e = idx / V;
    int i = idx - e * V;
    int pbase = e * V;
    int hbase = e * M_buckets;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t w_i = R(1.0) / r_max(m_v[i], EPS_SAFE);
    int ix = cell_coord[off + 0];
    int iy = cell_coord[off + 1];
    int iz = cell_coord[off + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t d_min2 = d_min * d_min;
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));

    real_t dx_acc[3] = {R(0.0), R(0.0), R(0.0)};
    real_t dv_acc[3] = {R(0.0), R(0.0), R(0.0)};
    for (int ox = -1; ox <= 1; ++ox) {
        int cx = ix + ox;
        for (int oy = -1; oy <= 1; ++oy) {
            int cy = iy + oy;
            for (int oz = -1; oz <= 1; ++oz) {
                int cz = iz + oz;
                uint32_t b = cont_spatial_hash(cx, cy, cz, mask);
                for (int j = cell_head[hbase + (int)b]; j != -1; j = cell_next[pbase + j]) {
                    if (j == i) continue;
                    int j_idx = pbase + j;
                    int joff = j_idx * 3;
                    if (cell_coord[joff + 0] != cx || cell_coord[joff + 1] != cy || cell_coord[joff + 2] != cz) {
                        continue;
                    }
                    if (cont_is_excluded(i, j, excl_offsets, excl_ids)) continue;

                    real_t d[3] = {xi[0] - x[joff + 0], xi[1] - x[joff + 1], xi[2] - x[joff + 2]};
                    real_t d2 = dot3(d, d);
                    if (!r_isfinite(d2) || d2 >= d_min2) continue;

                    real_t w_j = (has_pins && pin_mask[j_idx] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[j], EPS_SAFE));
                    real_t w_sum = w_i + w_j;
                    if (w_sum <= EPS_PIVOT) continue;

                    real_t n[3], pen;
                    if (d2 > EPS_PIVOT) {
                        real_t dist = r_sqrt(d2);
                        real_t inv_d = R(1.0) / dist;
                        n[0] = d[0] * inv_d; n[1] = d[1] * inv_d; n[2] = d[2] * inv_d;
                        pen = d_min - dist;
                    } else {
                        n[0] = R(0.0); n[1] = R(0.0); n[2] = (i < j) ? R(1.0) : R(-1.0);
                        pen = d_min;
                    }

                    real_t alpha_i = w_i / w_sum;
                    real_t relax = R(0.5);
                    dx_acc[0] += relax * alpha_i * pen * n[0];
                    dx_acc[1] += relax * alpha_i * pen * n[1];
                    dx_acc[2] += relax * alpha_i * pen * n[2];

                    real_t v_rel[3] = {vi[0] - v[joff + 0], vi[1] - v[joff + 1], vi[2] - v[joff + 2]};
                    real_t vn = dot3(v_rel, n);
                    real_t m_eff = R(1.0) / w_sum;
                    real_t dv_n_rel = r_max(R(0.0), -vn + R(0.25) * pen * inv_dt);
                    real_t jn = relax * m_eff * dv_n_rel;
                    if (jn > R(0.0)) {
                        dv_acc[0] += jn * w_i * n[0];
                        dv_acc[1] += jn * w_i * n[1];
                        dv_acc[2] += jn * w_i * n[2];
                        if (mu_self > R(0.0)) {
                            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
                            real_t vt_mag = norm3(vt);
                            if (vt_mag > EPS_SAFE) {
                                real_t jt = r_min(mu_self * jn, R(0.5) * m_eff * vt_mag);
                                real_t fs = -jt * w_i / vt_mag;
                                dv_acc[0] += fs * vt[0];
                                dv_acc[1] += fs * vt[1];
                                dv_acc[2] += fs * vt[2];
                            }
                        }
                    }
                }
            }
        }
    }

    dx_out[off + 0] = dx_acc[0]; dx_out[off + 1] = dx_acc[1]; dx_out[off + 2] = dx_acc[2];
    dv_out[off + 0] = dv_acc[0]; dv_out[off + 1] = dv_acc[1]; dv_out[off + 2] = dv_acc[2];
}

extern "C" __global__ void continuum_apply_dx_dv_kernel(
    int total_v3,
    const real_t* __restrict__ dx_in,
    const real_t* __restrict__ dv_in,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v3) return;
    x[idx] += dx_in[idx];
    v[idx] += dv_in[idx];
}

__device__ __forceinline__ void integrate_vel_vertex_device(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ f,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        v[off + 0] = R(0.0);
        v[off + 1] = R(0.0);
        v[off + 2] = R(0.0);
        return;
    }
    int e = idx / V;
    int vi = idx - e * V;
    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t fx = f[off + 0] + m * gx + (has_ext_f ? ext_f[off + 0] : R(0.0));
    real_t fy = f[off + 1] + m * gy + (has_ext_f ? ext_f[off + 1] : R(0.0));
    real_t fz = f[off + 2] + m * gz + (has_ext_f ? ext_f[off + 2] : R(0.0));
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * damp;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

__device__ __forceinline__ void advance_x_sdf_vertex_device(
    int B, int V,
    real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        x[off + 0] = pin_pos[off + 0];
        x[off + 1] = pin_pos[off + 1];
        x[off + 2] = pin_pos[off + 2];
        v[off + 0] = R(0.0);
        v[off + 1] = R(0.0);
        v[off + 2] = R(0.0);
        return;
    }
    int e = idx / V;
    int vi = idx - e * V;
    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t vx = v[off + 0], vy = v[off + 1], vz = v[off + 2];
    real_t px = x[off + 0] + dt_sub * vx;
    real_t py = x[off + 1] + dt_sub * vy;
    real_t pz = x[off + 2] + dt_sub * vz;

    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    real_t pen = vertex_radius - hit.phi;
    if (pen > R(0.0)) {
        real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
        real_t vn = vx * nx + vy * ny + vz * nz;
        real_t k_cap = R(0.4) * m / r_max(dt_sub * dt_sub, R(1e-12));
        real_t k_eff = r_min(sdf_k, k_cap);
        real_t c_eff = r_min(sdf_c, R(0.8) * m / r_max(dt_sub, R(1e-9)));
        real_t fn = r_max(R(0.0), k_eff * pen - c_eff * vn);
        real_t jn = fn * dt_sub;
        if (vn < R(0.0)) jn = r_max(jn, -m * vn);

        real_t vtx = vx - vn * nx;
        real_t vty = vy - vn * ny;
        real_t vtz = vz - vn * nz;
        real_t vt_mag = r_sqrt(vtx * vtx + vty * vty + vtz * vtz);
        if (vt_mag > EPS_SAFE && sdf_mu > R(0.0) && jn > R(0.0)) {
            real_t dv_fric = r_min(sdf_mu * jn * inv_m, vt_mag);
            real_t s = (vt_mag - dv_fric) / vt_mag;
            vtx *= s; vty *= s; vtz *= s;
        }
        real_t vn_new = r_max(vn + jn * inv_m, R(0.0));
        vx = vtx + vn_new * nx;
        vy = vty + vn_new * ny;
        vz = vtz + vn_new * nz;
        px += pen * nx;
        py += pen * ny;
        pz += pen * nz;
    }

    x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

__device__ __forceinline__ void closest_point_point_triangle(
    const real_t p[3], const real_t a[3], const real_t b[3], const real_t c[3],
    real_t out_q[3], real_t out_bary[3]
) {
    real_t ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    real_t ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    real_t ap[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    real_t d1 = dot3(ab, ap);
    real_t d2 = dot3(ac, ap);
    if (d1 <= R(0.0) && d2 <= R(0.0)) {
        out_bary[0] = R(1.0); out_bary[1] = R(0.0); out_bary[2] = R(0.0);
        out_q[0] = a[0]; out_q[1] = a[1]; out_q[2] = a[2];
        return;
    }

    real_t bp[3] = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
    real_t d3 = dot3(ab, bp);
    real_t d4 = dot3(ac, bp);
    if (d3 >= R(0.0) && d4 <= d3) {
        out_bary[0] = R(0.0); out_bary[1] = R(1.0); out_bary[2] = R(0.0);
        out_q[0] = b[0]; out_q[1] = b[1]; out_q[2] = b[2];
        return;
    }

    real_t vc = d1 * d4 - d3 * d2;
    if (vc <= R(0.0) && d1 >= R(0.0) && d3 <= R(0.0)) {
        real_t v = d1 / r_max(d1 - d3, EPS_PIVOT);
        out_bary[0] = R(1.0) - v; out_bary[1] = v; out_bary[2] = R(0.0);
        out_q[0] = a[0] + v * ab[0]; out_q[1] = a[1] + v * ab[1]; out_q[2] = a[2] + v * ab[2];
        return;
    }

    real_t cp[3] = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
    real_t d5 = dot3(ab, cp);
    real_t d6 = dot3(ac, cp);
    if (d6 >= R(0.0) && d5 <= d6) {
        out_bary[0] = R(0.0); out_bary[1] = R(0.0); out_bary[2] = R(1.0);
        out_q[0] = c[0]; out_q[1] = c[1]; out_q[2] = c[2];
        return;
    }

    real_t vb = d5 * d2 - d1 * d6;
    if (vb <= R(0.0) && d2 >= R(0.0) && d6 <= R(0.0)) {
        real_t w = d2 / r_max(d2 - d6, EPS_PIVOT);
        out_bary[0] = R(1.0) - w; out_bary[1] = R(0.0); out_bary[2] = w;
        out_q[0] = a[0] + w * ac[0]; out_q[1] = a[1] + w * ac[1]; out_q[2] = a[2] + w * ac[2];
        return;
    }

    real_t va = d3 * d6 - d5 * d4;
    if (va <= R(0.0) && (d4 - d3) >= R(0.0) && (d5 - d6) >= R(0.0)) {
        real_t w = (d4 - d3) / r_max((d4 - d3) + (d5 - d6), EPS_PIVOT);
        out_bary[0] = R(0.0); out_bary[1] = R(1.0) - w; out_bary[2] = w;
        out_q[0] = b[0] + w * (c[0] - b[0]);
        out_q[1] = b[1] + w * (c[1] - b[1]);
        out_q[2] = b[2] + w * (c[2] - b[2]);
        return;
    }

    real_t denom = R(1.0) / r_max(va + vb + vc, EPS_PIVOT);
    real_t v = vb * denom;
    real_t w = vc * denom;
    real_t u = R(1.0) - v - w;
    out_bary[0] = u; out_bary[1] = v; out_bary[2] = w;
    out_q[0] = u * a[0] + v * b[0] + w * c[0];
    out_q[1] = u * a[1] + v * b[1] + w * c[1];
    out_q[2] = u * a[2] + v * b[2] + w * c[2];
}

__device__ __forceinline__ real_t closest_points_segment_segment(
    const real_t p1[3], const real_t q1[3],
    const real_t p2[3], const real_t q2[3],
    real_t* out_s, real_t* out_t,
    real_t c1[3], real_t c2[3]
) {
    real_t d1[3] = {q1[0] - p1[0], q1[1] - p1[1], q1[2] - p1[2]};
    real_t d2[3] = {q2[0] - p2[0], q2[1] - p2[1], q2[2] - p2[2]};
    real_t r[3]  = {p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]};
    real_t a = dot3(d1, d1);
    real_t e = dot3(d2, d2);
    real_t f = dot3(d2, r);
    real_t s, t;

    if (a <= EPS_PIVOT && e <= EPS_PIVOT) {
        s = t = R(0.0);
    } else if (a <= EPS_PIVOT) {
        s = R(0.0);
        t = r_clamp(f / e, R(0.0), R(1.0));
    } else {
        real_t c = dot3(d1, r);
        if (e <= EPS_PIVOT) {
            t = R(0.0);
            s = r_clamp(-c / a, R(0.0), R(1.0));
        } else {
            real_t b = dot3(d1, d2);
            real_t denom = a * e - b * b;
            if (denom > EPS_PIVOT) {
                s = r_clamp((b * f - c * e) / denom, R(0.0), R(1.0));
            } else {
                s = R(0.5);
            }
            t = (b * s + f) / e;
            if (t < R(0.0)) {
                t = R(0.0);
                s = r_clamp(-c / a, R(0.0), R(1.0));
            } else if (t > R(1.0)) {
                t = R(1.0);
                s = r_clamp((b - c) / a, R(0.0), R(1.0));
            }
        }
    }
    *out_s = s;
    *out_t = t;
    c1[0] = p1[0] + s * d1[0]; c1[1] = p1[1] + s * d1[1]; c1[2] = p1[2] + s * d1[2];
    c2[0] = p2[0] + t * d2[0]; c2[1] = p2[1] + t * d2[1]; c2[2] = p2[2] + t * d2[2];
    real_t diff[3] = {c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2]};
    return dot3(diff, diff);
}

__device__ __forceinline__ bool obb_local_point_pen(
    const real_t pl[3], const real_t box_h[3], real_t r_pad,
    real_t nl_out[3], real_t ql_surf_out[3], real_t* pen_out
) {
    real_t ql[3] = {
        r_clamp(pl[0], -box_h[0], box_h[0]),
        r_clamp(pl[1], -box_h[1], box_h[1]),
        r_clamp(pl[2], -box_h[2], box_h[2]),
    };
    real_t dl[3] = {pl[0] - ql[0], pl[1] - ql[1], pl[2] - ql[2]};
    real_t d2 = dot3(dl, dl);
    if (!r_isfinite(d2)) return false;
    if (d2 > EPS_PIVOT) {
        real_t d = r_sqrt(d2);
        if (d >= r_pad) return false;
        real_t inv_d = R(1.0) / d;
        nl_out[0] = dl[0] * inv_d; nl_out[1] = dl[1] * inv_d; nl_out[2] = dl[2] * inv_d;
        ql_surf_out[0] = ql[0]; ql_surf_out[1] = ql[1]; ql_surf_out[2] = ql[2];
        *pen_out = r_pad - d;
        return true;
    }
    real_t px_d = box_h[0] - r_abs(pl[0]);
    real_t py_d = box_h[1] - r_abs(pl[1]);
    real_t pz_d = box_h[2] - r_abs(pl[2]);
    int k = (px_d <= py_d && px_d <= pz_d) ? 0 : ((py_d <= pz_d) ? 1 : 2);
    real_t pk = (k == 0) ? px_d : ((k == 1) ? py_d : pz_d);
    real_t sgn = (pl[k] >= R(0.0)) ? R(1.0) : R(-1.0);
    nl_out[0] = (k == 0) ? sgn : R(0.0);
    nl_out[1] = (k == 1) ? sgn : R(0.0);
    nl_out[2] = (k == 2) ? sgn : R(0.0);
    ql_surf_out[0] = pl[0]; ql_surf_out[1] = pl[1]; ql_surf_out[2] = pl[2];
    ql_surf_out[k] = sgn * box_h[k];
    *pen_out = r_pad + pk;
    return (*pen_out > R(0.0));
}

__device__ __forceinline__ bool clip_seg_tri_prism(
    const real_t ea[3], const real_t eb[3],
    const real_t t0[3], const real_t t1[3], const real_t t2[3],
    const real_t n_unit[3],
    real_t* out_tlo, real_t* out_thi
) {
    real_t d[3] = {eb[0] - ea[0], eb[1] - ea[1], eb[2] - ea[2]};
    real_t lo = R(0.0), hi = R(1.0);
    const real_t* va[3] = {t0, t1, t2};
    const real_t* vb[3] = {t1, t2, t0};
    for (int edge = 0; edge < 3; ++edge) {
        real_t ev[3] = {vb[edge][0] - va[edge][0], vb[edge][1] - va[edge][1], vb[edge][2] - va[edge][2]};
        real_t en[3];
        cross3(n_unit, ev, en);
        real_t num = (va[edge][0] - ea[0]) * en[0] + (va[edge][1] - ea[1]) * en[1] + (va[edge][2] - ea[2]) * en[2];
        real_t den = dot3(d, en);
        if (r_abs(den) <= EPS_PIVOT) {
            if (num > R(0.0)) return false;
        } else {
            real_t t_hit = num / den;
            if (den > R(0.0)) {
                if (t_hit > lo) lo = t_hit;
            } else {
                if (t_hit < hi) hi = t_hit;
            }
            if (lo > hi) return false;
        }
    }
    *out_tlo = lo;
    *out_thi = hi;
    return true;
}

__device__ __forceinline__ void apply_surface_bary_impulse(
    int b_idx, real_t dt_sub, real_t inv_dt_sub, real_t inv_dt_scale,
    real_t mu, real_t k_user, real_t pen,
    const real_t n_soft[3], const real_t pc_w[3],
    const real_t w_k[3], const real_t m_k[3], const real_t b_k[3],
    const int o_k[3],
    const real_t* __restrict__ bx_0, const real_t* __restrict__ bx_cur,
    const real_t* __restrict__ bv_cur, real_t mb,
    const real_t* __restrict__ bq_0, const real_t* __restrict__ bq_cur,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ body_wrench,
    real_t* __restrict__ substep_wrench,
    real_t stau_acc[3], real_t simp_acc[3], int has_stau
) {
    real_t w_soft = w_k[0] * b_k[0] * b_k[0] + w_k[1] * b_k[1] * b_k[1] + w_k[2] * b_k[2] * b_k[2];
    if (w_soft <= EPS_PIVOT) return;
    real_t w_b_lin = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
    const real_t* bx = bx_cur + b_idx * 3;
    const real_t* bv = bv_cur + b_idx * 6;
    real_t r_lev[3] = {pc_w[0] - bx[0], pc_w[1] - bx[1], pc_w[2] - bx[2]};

    real_t Iw[9];
    bool has_rot = (w_b_lin > R(0.0) && binvI_0 != nullptr);
    if (has_rot) {
        if (bq_0 != nullptr && bq_cur != nullptr) {
            real_t q0_b[4] = {bq_0[b_idx * 4 + 0], bq_0[b_idx * 4 + 1], bq_0[b_idx * 4 + 2], bq_0[b_idx * 4 + 3]};
            real_t qc_b[4] = {bq_cur[b_idx * 4 + 0], bq_cur[b_idx * 4 + 1], bq_cur[b_idx * 4 + 2], bq_cur[b_idx * 4 + 3]};
            real_t q0c[4], qrel[4], R_rel[9];
            unit4(q0_b, q0_b);
            unit4(qc_b, qc_b);
            qconj(q0_b, q0c);
            qmul(qc_b, q0c, qrel);
            unit4(qrel, qrel);
            qto_mat(qrel, R_rel);
            cont_rotate_tensor(R_rel, binvI_0 + b_idx * 9, Iw);
        } else {
            #pragma unroll
            for (int m = 0; m < 9; ++m) Iw[m] = binvI_0[b_idx * 9 + m];
        }
    }
    real_t rn[3];
    cross3(r_lev, n_soft, rn);
    real_t w_rot_n = R(0.0);
    if (has_rot) {
        w_rot_n = rn[0] * (Iw[0] * rn[0] + Iw[1] * rn[1] + Iw[2] * rn[2])
                + rn[1] * (Iw[3] * rn[0] + Iw[4] * rn[1] + Iw[5] * rn[2])
                + rn[2] * (Iw[6] * rn[0] + Iw[7] * rn[1] + Iw[8] * rn[2]);
    }
    real_t w_b_n = w_b_lin + r_max(w_rot_n, R(0.0));

    real_t alpha_c = (k_user > R(0.0)) ? (R(1.0) / r_max(k_user * dt_sub * dt_sub, R(1e-18))) : R(0.0);
    real_t denom = w_soft + w_b_n + alpha_c;
    if (denom <= EPS_PIVOT) return;

    real_t relax = (w_b_lin > R(0.0)) ? R(0.25) : R(0.6);
    real_t d_lam = relax * pen / denom;

    real_t ft_vec[3] = {R(0.0), R(0.0), R(0.0)};
    if (mu > R(0.0)) {
        real_t dx_tri[3] = {R(0.0), R(0.0), R(0.0)};
        for (int a = 0; a < 3; ++a) {
            int oa = o_k[a];
            dx_tri[0] += b_k[a] * (x[oa + 0] - x_prev[oa + 0]);
            dx_tri[1] += b_k[a] * (x[oa + 1] - x_prev[oa + 1]);
            dx_tri[2] += b_k[a] * (x[oa + 2] - x_prev[oa + 2]);
        }
        real_t wxr[3];
        cross3(bv + 3, r_lev, wxr);
        real_t dx_b[3] = {dt_sub * (bv[0] + wxr[0]), dt_sub * (bv[1] + wxr[1]), dt_sub * (bv[2] + wxr[2])};
        real_t dx_rel[3] = {dx_tri[0] - dx_b[0], dx_tri[1] - dx_b[1], dx_tri[2] - dx_b[2]};
        real_t dx_n = dot3(dx_rel, n_soft);
        real_t dx_t[3] = {dx_rel[0] - dx_n * n_soft[0], dx_rel[1] - dx_n * n_soft[1], dx_rel[2] - dx_n * n_soft[2]};
        real_t dt_mag = norm3(dx_t);
        if (dt_mag > EPS_SAFE) {
            real_t inv_dt_m = R(1.0) / dt_mag;
            real_t t_hat[3] = {dx_t[0] * inv_dt_m, dx_t[1] * inv_dt_m, dx_t[2] * inv_dt_m};
            real_t w_rot_t = R(0.0);
            if (has_rot) {
                real_t rt[3];
                cross3(r_lev, t_hat, rt);
                w_rot_t = rt[0] * (Iw[0] * rt[0] + Iw[1] * rt[1] + Iw[2] * rt[2])
                        + rt[1] * (Iw[3] * rt[0] + Iw[4] * rt[1] + Iw[5] * rt[2])
                        + rt[2] * (Iw[6] * rt[0] + Iw[7] * rt[1] + Iw[8] * rt[2]);
            }
            real_t w_b_t = w_b_lin + r_max(w_rot_t, R(0.0));
            real_t fric_lam = r_min(mu * d_lam, relax * dt_mag / r_max(w_soft + w_b_t, EPS_PIVOT));
            ft_vec[0] = -fric_lam * t_hat[0];
            ft_vec[1] = -fric_lam * t_hat[1];
            ft_vec[2] = -fric_lam * t_hat[2];
        }
    }

    real_t imp_lam[3] = {
        d_lam * n_soft[0] + ft_vec[0],
        d_lam * n_soft[1] + ft_vec[1],
        d_lam * n_soft[2] + ft_vec[2],
    };

    real_t imp_soft_tot[3] = {R(0.0), R(0.0), R(0.0)};
    bool all_free = (b_k[0] <= R(0.0) || w_k[0] > R(0.0))
                 && (b_k[1] <= R(0.0) || w_k[1] > R(0.0))
                 && (b_k[2] <= R(0.0) || w_k[2] > R(0.0));
    for (int a = 0; a < 3; ++a) {
        if (w_k[a] <= R(0.0) || b_k[a] <= R(0.0)) continue;
        int oa = o_k[a];
        real_t s = w_k[a] * b_k[a];
        real_t dxa[3] = {s * imp_lam[0], s * imp_lam[1], s * imp_lam[2]};
        atomic_add_real(x + oa + 0, dxa[0]);
        atomic_add_real(x + oa + 1, dxa[1]);
        atomic_add_real(x + oa + 2, dxa[2]);
        real_t j_a[3] = {
            dxa[0] * m_k[a] * inv_dt_sub,
            dxa[1] * m_k[a] * inv_dt_sub,
            dxa[2] * m_k[a] * inv_dt_sub,
        };
        imp_soft_tot[0] += j_a[0];
        imp_soft_tot[1] += j_a[1];
        imp_soft_tot[2] += j_a[2];
    }

    real_t F_b[3];
    if (all_free) {
        real_t inv_dt_w = inv_dt_scale / inv_dt_sub;
        F_b[0] = -imp_soft_tot[0] * inv_dt_w;
        F_b[1] = -imp_soft_tot[1] * inv_dt_w;
        F_b[2] = -imp_soft_tot[2] * inv_dt_w;
    } else {
        F_b[0] = -imp_lam[0] * inv_dt_scale;
        F_b[1] = -imp_lam[1] * inv_dt_scale;
        F_b[2] = -imp_lam[2] * inv_dt_scale;
    }

    const real_t* bx0 = bx_0 + b_idx * 3;
    real_t r0[3] = {pc_w[0] - bx0[0], pc_w[1] - bx0[1], pc_w[2] - bx0[2]};
    real_t rc[3] = {pc_w[0] - bx[0],  pc_w[1] - bx[1],  pc_w[2] - bx[2]};
    real_t tau0[3], tauc[3];
    cross3(r0, F_b, tau0);
    cross3(rc, F_b, tauc);
    real_t* wdst = body_wrench + b_idx * 6;
    atomic_add_real(wdst + 0, F_b[0]);
    atomic_add_real(wdst + 1, F_b[1]);
    atomic_add_real(wdst + 2, F_b[2]);
    atomic_add_real(wdst + 3, tau0[0]);
    atomic_add_real(wdst + 4, tau0[1]);
    atomic_add_real(wdst + 5, tau0[2]);
    if (substep_wrench) {
        real_t* sw = substep_wrench + b_idx * 6;
        atomic_add_real(sw + 0, F_b[0]);
        atomic_add_real(sw + 1, F_b[1]);
        atomic_add_real(sw + 2, F_b[2]);
        atomic_add_real(sw + 3, tauc[0]);
        atomic_add_real(sw + 4, tauc[1]);
        atomic_add_real(sw + 5, tauc[2]);
    }
    if (has_stau) {
        real_t st[3];
        cross3(pc_w, imp_soft_tot, st);
        stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
        simp_acc[0] += imp_soft_tot[0]; simp_acc[1] += imp_soft_tot[1]; simp_acc[2] += imp_soft_tot[2];
    }
}

extern "C" __global__ void continuum_xpbd_surface_vf_kernel(
    int B, int V, int F_s, int N_b, int N_c, int N_box,
    real_t dt_sub, real_t dt_wrench,
    real_t vertex_radius, real_t body_mu, real_t k_user,
    int has_pins, int has_att, int is_two_sided,
    const int* __restrict__ surf_faces,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ vert_att_body,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bx_cur,
    const real_t* __restrict__ bv_cur,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ bq_cur,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ body_wrench,
    real_t* __restrict__ substep_wrench,
    real_t* __restrict__ soft_tau_ext
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * F_s) return;
    if (N_b <= 0 || (N_c <= 0 && N_box <= 0)) return;
    int e = tid / F_s;
    int fi = tid - e * F_s;
    int base = e * V;

    int vi[3] = {surf_faces[fi * 3 + 0], surf_faces[fi * 3 + 1], surf_faces[fi * 3 + 2]};
    real_t w_k[3], m_k[3];
    int o_k[3];
    real_t vx_pos[3][3];
    for (int a = 0; a < 3; ++a) {
        int id = vi[a];
        m_k[a] = r_max(m_v[id], EPS_SAFE);
        w_k[a] = (has_pins && pin_mask[base + id] != 0) ? R(0.0) : (R(1.0) / m_k[a]);
        o_k[a] = (base + id) * 3;
        vx_pos[a][0] = x[o_k[a] + 0];
        vx_pos[a][1] = x[o_k[a] + 1];
        vx_pos[a][2] = x[o_k[a] + 2];
    }
    if (w_k[0] + w_k[1] + w_k[2] <= EPS_PIVOT) return;

    real_t e01[3] = {vx_pos[1][0] - vx_pos[0][0], vx_pos[1][1] - vx_pos[0][1], vx_pos[1][2] - vx_pos[0][2]};
    real_t e02[3] = {vx_pos[2][0] - vx_pos[0][0], vx_pos[2][1] - vx_pos[0][1], vx_pos[2][2] - vx_pos[0][2]};
    real_t e12[3] = {vx_pos[2][0] - vx_pos[1][0], vx_pos[2][1] - vx_pos[1][1], vx_pos[2][2] - vx_pos[1][2]};
    real_t n_raw[3];
    cross3(e01, e02, n_raw);
    real_t n_mag = norm3(n_raw);
    if (n_mag <= EPS_PIVOT) return;
    real_t inv_n = R(1.0) / n_mag;
    real_t n_tri[3] = {n_raw[0] * inv_n, n_raw[1] * inv_n, n_raw[2] * inv_n};
    real_t max_e = r_sqrt(r_max(dot3(e01, e01), r_max(dot3(e02, e02), dot3(e12, e12))));
    real_t max_pen = r_min(R(0.03), R(0.45) * max_e + vertex_radius);

    int att0 = has_att ? vert_att_body[vi[0]] : -1;
    int att1 = has_att ? vert_att_body[vi[1]] : -1;
    int att2 = has_att ? vert_att_body[vi[2]] : -1;
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub / r_max(dt_wrench, R(1e-12));
    real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
    real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};
    int has_stau = (soft_tau_ext != nullptr) ? 1 : 0;

    for (int c = 0; c < N_c; ++c) {
        int owner = cap_owner[c];
        if (owner < 0 || owner >= N_b || owner == att0 || owner == att1 || owner == att2) continue;
        real_t rc = cap_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_c + c;
        int b_idx = e * N_b + owner;
        real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
        if (bq_0 != nullptr && bq_cur != nullptr) {
            real_t q0_b[4] = {bq_0[b_idx * 4 + 0], bq_0[b_idx * 4 + 1], bq_0[b_idx * 4 + 2], bq_0[b_idx * 4 + 3]};
            real_t qc_b[4] = {bq_cur[b_idx * 4 + 0], bq_cur[b_idx * 4 + 1], bq_cur[b_idx * 4 + 2], bq_cur[b_idx * 4 + 3]};
            real_t q0c[4];
            unit4(q0_b, q0_b);
            unit4(qc_b, qc_b);
            qconj(q0_b, q0c);
            qmul(qc_b, q0c, q_rel);
            unit4(q_rel, q_rel);
        }
        const real_t* bx0_o = bx_0 + b_idx * 3;
        const real_t* bxc_o = bx_cur + b_idx * 3;
        const real_t* ca_raw = cap_a + c_idx * 3;
        const real_t* cb_raw = cap_b + c_idx * 3;
        real_t va[3] = {ca_raw[0] - bx0_o[0], ca_raw[1] - bx0_o[1], ca_raw[2] - bx0_o[2]};
        real_t vb[3] = {cb_raw[0] - bx0_o[0], cb_raw[1] - bx0_o[1], cb_raw[2] - bx0_o[2]};
        real_t ra[3], rb[3];
        qrot(q_rel, va, ra);
        qrot(q_rel, vb, rb);
        real_t ca[3] = {bxc_o[0] + ra[0], bxc_o[1] + ra[1], bxc_o[2] + ra[2]};
        real_t cb[3] = {bxc_o[0] + rb[0], bxc_o[1] + rb[1], bxc_o[2] + rb[2]};
        real_t c_mid[3] = {R(0.5) * (ca[0] + cb[0]), R(0.5) * (ca[1] + cb[1]), R(0.5) * (ca[2] + cb[2])};
        real_t n_eff[3] = {n_tri[0], n_tri[1], n_tri[2]};
        if (is_two_sided) {
            real_t dm[3] = {c_mid[0] - vx_pos[0][0], c_mid[1] - vx_pos[0][1], c_mid[2] - vx_pos[0][2]};
            if (dot3(dm, n_eff) < R(0.0)) { n_eff[0] = -n_eff[0]; n_eff[1] = -n_eff[1]; n_eff[2] = -n_eff[2]; }
        }
        real_t tlo, thi;
        real_t best_pen = R(0.0);
        real_t best_b[3] = {R(0.0), R(0.0), R(0.0)};
        real_t best_pc[3] = {R(0.0), R(0.0), R(0.0)};
        if (clip_seg_tri_prism(ca, cb, vx_pos[0], vx_pos[1], vx_pos[2], n_eff, &tlo, &thi)) {
            real_t ts[3] = {tlo, R(0.5) * (tlo + thi), thi};
            for (int m = 0; m < 3; ++m) {
                real_t pt[3] = {
                    ca[0] + ts[m] * (cb[0] - ca[0]),
                    ca[1] + ts[m] * (cb[1] - ca[1]),
                    ca[2] + ts[m] * (cb[2] - ca[2]),
                };
                real_t q_tmp[3], b_tmp[3];
                closest_point_point_triangle(pt, vx_pos[0], vx_pos[1], vx_pos[2], q_tmp, b_tmp);
                if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                    real_t dvec[3] = {pt[0] - q_tmp[0], pt[1] - q_tmp[1], pt[2] - q_tmp[2]};
                    real_t s = dot3(dvec, n_eff);
                    real_t pen = (rc + vertex_radius) - s;
                    if (pen > best_pen && s > -r_max(rc, max_pen)) {
                        best_pen = pen;
                        best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                        best_pc[0] = q_tmp[0] + vertex_radius * n_eff[0];
                        best_pc[1] = q_tmp[1] + vertex_radius * n_eff[1];
                        best_pc[2] = q_tmp[2] + vertex_radius * n_eff[2];
                    }
                }
            }
        }
        for (int endp = 0; endp < 2; ++endp) {
            const real_t* pt = (endp == 0) ? ca : cb;
            real_t q_tmp[3], b_tmp[3];
            closest_point_point_triangle(pt, vx_pos[0], vx_pos[1], vx_pos[2], q_tmp, b_tmp);
            if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                real_t dvec[3] = {pt[0] - q_tmp[0], pt[1] - q_tmp[1], pt[2] - q_tmp[2]};
                real_t s = dot3(dvec, n_eff);
                real_t pen = (rc + vertex_radius) - s;
                if (pen > best_pen && s > -r_max(rc, max_pen)) {
                    best_pen = pen;
                    best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                    best_pc[0] = q_tmp[0] + vertex_radius * n_eff[0];
                    best_pc[1] = q_tmp[1] + vertex_radius * n_eff[1];
                    best_pc[2] = q_tmp[2] + vertex_radius * n_eff[2];
                }
            }
        }
        if (best_pen > R(0.0)) {
            real_t n_soft[3] = {-n_eff[0], -n_eff[1], -n_eff[2]};
            apply_surface_bary_impulse(
                b_idx, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, best_pen,
                n_soft, best_pc, w_k, m_k, best_b, o_k,
                bx_0, bx_cur, bv_cur, body_m[b_idx], bq_0, bq_cur, binvI_0, x_prev, x,
                body_wrench, substep_wrench, stau_acc, simp_acc, has_stau
            );
        }
    }

    for (int k = 0; k < N_box; ++k) {
        int owner = box_owner[k];
        if (owner < 0 || owner >= N_b || owner == att0 || owner == att1 || owner == att2) continue;
        int k_idx = e * N_box + k;
        int b_idx = e * N_b + owner;
        real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
        if (bq_0 != nullptr && bq_cur != nullptr) {
            real_t q0_b[4] = {bq_0[b_idx * 4 + 0], bq_0[b_idx * 4 + 1], bq_0[b_idx * 4 + 2], bq_0[b_idx * 4 + 3]};
            real_t qc_b[4] = {bq_cur[b_idx * 4 + 0], bq_cur[b_idx * 4 + 1], bq_cur[b_idx * 4 + 2], bq_cur[b_idx * 4 + 3]};
            real_t q0c[4];
            unit4(q0_b, q0_b);
            unit4(qc_b, qc_b);
            qconj(q0_b, q0c);
            qmul(qc_b, q0c, q_rel);
            unit4(q_rel, q_rel);
        }
        const real_t* bx0_o = bx_0 + b_idx * 3;
        const real_t* bxc_o = bx_cur + b_idx * 3;
        const real_t* bp_raw = box_p + k_idx * 3;
        real_t dv_b[3] = {bp_raw[0] - bx0_o[0], bp_raw[1] - bx0_o[1], bp_raw[2] - bx0_o[2]};
        real_t dr_b[3];
        qrot(q_rel, dv_b, dr_b);
        real_t bp[3] = {bxc_o[0] + dr_b[0], bxc_o[1] + dr_b[1], bxc_o[2] + dr_b[2]};
        const real_t* bq = box_q + k_idx * 4;
        const real_t* bh = box_h + k * 3;

        real_t bq_cur_box[4], qn[4], R_m[9];
        qmul(q_rel, bq, bq_cur_box);
        unit4(bq_cur_box, qn);
        qto_mat(qn, R_m);

        real_t ltri[3][3];
        for (int a = 0; a < 3; ++a) {
            real_t d[3] = {vx_pos[a][0] - bp[0], vx_pos[a][1] - bp[1], vx_pos[a][2] - bp[2]};
            ltri[a][0] = R_m[0] * d[0] + R_m[3] * d[1] + R_m[6] * d[2];
            ltri[a][1] = R_m[1] * d[0] + R_m[4] * d[1] + R_m[7] * d[2];
            ltri[a][2] = R_m[2] * d[0] + R_m[5] * d[1] + R_m[8] * d[2];
        }
        real_t n_loc[3] = {
            R_m[0] * n_tri[0] + R_m[3] * n_tri[1] + R_m[6] * n_tri[2],
            R_m[1] * n_tri[0] + R_m[4] * n_tri[1] + R_m[7] * n_tri[2],
            R_m[2] * n_tri[0] + R_m[5] * n_tri[1] + R_m[8] * n_tri[2],
        };
        real_t tri_mid_l[3] = {
            (ltri[0][0] + ltri[1][0] + ltri[2][0]) / R(3.0),
            (ltri[0][1] + ltri[1][1] + ltri[2][1]) / R(3.0),
            (ltri[0][2] + ltri[1][2] + ltri[2][2]) / R(3.0),
        };
        real_t s_center = -(tri_mid_l[0] * n_loc[0] + tri_mid_l[1] * n_loc[1] + tri_mid_l[2] * n_loc[2]);
        if (is_two_sided) {
            if (s_center < R(0.0)) {
                n_loc[0] = -n_loc[0]; n_loc[1] = -n_loc[1]; n_loc[2] = -n_loc[2];
                s_center = -s_center;
            }
        } else {
            real_t min_half = r_min(bh[0], r_min(bh[1], bh[2]));
            if (s_center < -r_max(R(0.005), R(0.5) * min_half)) continue;
        }

        real_t best_pen = R(0.0);
        real_t best_b[3] = {R(0.0), R(0.0), R(0.0)};
        real_t best_ql[3] = {R(0.0), R(0.0), R(0.0)};
        // Test all 8 OBB corners
        for (int ci = 0; ci < 8; ++ci) {
            real_t ck[3] = {
                (ci & 1) ? bh[0] : -bh[0],
                (ci & 2) ? bh[1] : -bh[1],
                (ci & 4) ? bh[2] : -bh[2],
            };
            real_t q_tmp[3], b_tmp[3];
            closest_point_point_triangle(ck, ltri[0], ltri[1], ltri[2], q_tmp, b_tmp);
            if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                real_t dv[3] = {ck[0] - q_tmp[0], ck[1] - q_tmp[1], ck[2] - q_tmp[2]};
                real_t s = dot3(dv, n_loc);
                real_t pen = vertex_radius - s;
                if (pen > best_pen && s > -max_pen) {
                    best_pen = pen;
                    best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                    best_ql[0] = q_tmp[0]; best_ql[1] = q_tmp[1]; best_ql[2] = q_tmp[2];
                }
            }
        }
        // Test all 12 OBB edges clipped to triangle prism
        for (int ax = 0; ax < 3; ++ax) {
            int a1 = (ax + 1) % 3;
            int a2 = (ax + 2) % 3;
            for (int m = 0; m < 4; ++m) {
                real_t ea[3], eb[3];
                ea[ax] = -bh[ax]; eb[ax] = bh[ax];
                ea[a1] = eb[a1] = (m & 1) ? bh[a1] : -bh[a1];
                ea[a2] = eb[a2] = (m & 2) ? bh[a2] : -bh[a2];
                real_t tlo, thi;
                if (!clip_seg_tri_prism(ea, eb, ltri[0], ltri[1], ltri[2], n_loc, &tlo, &thi)) continue;
                real_t t_mid = R(0.5) * (tlo + thi);
                real_t pt[3] = {
                    ea[0] + t_mid * (eb[0] - ea[0]),
                    ea[1] + t_mid * (eb[1] - ea[1]),
                    ea[2] + t_mid * (eb[2] - ea[2]),
                };
                real_t q_tmp[3], b_tmp[3];
                closest_point_point_triangle(pt, ltri[0], ltri[1], ltri[2], q_tmp, b_tmp);
                if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                    real_t dv[3] = {pt[0] - q_tmp[0], pt[1] - q_tmp[1], pt[2] - q_tmp[2]};
                    real_t s = dot3(dv, n_loc);
                    real_t pen = vertex_radius - s;
                    if (pen > best_pen && s > -max_pen) {
                        best_pen = pen;
                        best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                        best_ql[0] = q_tmp[0]; best_ql[1] = q_tmp[1]; best_ql[2] = q_tmp[2];
                    }
                }
            }
        }

        if (best_pen > R(0.0)) {
            real_t n_w[3] = {
                R_m[0] * n_loc[0] + R_m[1] * n_loc[1] + R_m[2] * n_loc[2],
                R_m[3] * n_loc[0] + R_m[4] * n_loc[1] + R_m[5] * n_loc[2],
                R_m[6] * n_loc[0] + R_m[7] * n_loc[1] + R_m[8] * n_loc[2],
            };
            real_t n_soft[3] = {-n_w[0], -n_w[1], -n_w[2]};
            real_t pc_w[3] = {
                bp[0] + R_m[0] * best_ql[0] + R_m[1] * best_ql[1] + R_m[2] * best_ql[2],
                bp[1] + R_m[3] * best_ql[0] + R_m[4] * best_ql[1] + R_m[5] * best_ql[2],
                bp[2] + R_m[6] * best_ql[0] + R_m[7] * best_ql[1] + R_m[8] * best_ql[2],
            };
            int b_idx = e * N_b + owner;
            apply_surface_bary_impulse(
                b_idx, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, best_pen,
                n_soft, pc_w, w_k, m_k, best_b, o_k,
                bx_0, bx_cur, bv_cur, body_m[b_idx], bq_0, bq_cur, binvI_0, x_prev, x,
                body_wrench, substep_wrench, stau_acc, simp_acc, has_stau
            );
        }
    }

    if (has_stau && (
            stau_acc[0] != R(0.0) || stau_acc[1] != R(0.0) || stau_acc[2] != R(0.0)
            || simp_acc[0] != R(0.0) || simp_acc[1] != R(0.0) || simp_acc[2] != R(0.0))) {
        atomic_add_real(soft_tau_ext + e * 6 + 0, stau_acc[0]);
        atomic_add_real(soft_tau_ext + e * 6 + 1, stau_acc[1]);
        atomic_add_real(soft_tau_ext + e * 6 + 2, stau_acc[2]);
        atomic_add_real(soft_tau_ext + e * 6 + 3, simp_acc[0]);
        atomic_add_real(soft_tau_ext + e * 6 + 4, simp_acc[1]);
        atomic_add_real(soft_tau_ext + e * 6 + 5, simp_acc[2]);
    }
}

extern "C" __global__ void continuum_xpbd_surface_ee_kernel(
    int B, int V, int E_s, int N_b, int N_c, int N_box,
    real_t dt_sub, real_t dt_wrench,
    real_t vertex_radius, real_t body_mu, real_t k_user,
    int has_pins, int has_att,
    const int* __restrict__ surf_edges,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ vert_att_body,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bx_cur,
    const real_t* __restrict__ bv_cur,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ bq_cur,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ body_wrench,
    real_t* __restrict__ substep_wrench,
    real_t* __restrict__ soft_tau_ext
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * E_s) return;
    if (N_b <= 0 || (N_c <= 0 && N_box <= 0)) return;
    int e = tid / E_s;
    int ei = tid - e * E_s;
    int base = e * V;

    int ia = surf_edges[ei * 2 + 0];
    int ib = surf_edges[ei * 2 + 1];
    real_t ma = r_max(m_v[ia], EPS_SAFE);
    real_t mb_v = r_max(m_v[ib], EPS_SAFE);
    real_t wa = (has_pins && pin_mask[base + ia] != 0) ? R(0.0) : (R(1.0) / ma);
    real_t wb = (has_pins && pin_mask[base + ib] != 0) ? R(0.0) : (R(1.0) / mb_v);
    if (wa + wb <= EPS_PIVOT) return;

    int oa = (base + ia) * 3;
    int ob = (base + ib) * 3;
    real_t xa[3] = {x[oa + 0], x[oa + 1], x[oa + 2]};
    real_t xb[3] = {x[ob + 0], x[ob + 1], x[ob + 2]};
    int atta = has_att ? vert_att_body[ia] : -1;
    int attb = has_att ? vert_att_body[ib] : -1;

    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub / r_max(dt_wrench, R(1e-12));
    real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
    real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};
    int has_stau = (soft_tau_ext != nullptr) ? 1 : 0;

    real_t w_k[3] = {wa, wb, R(0.0)};
    real_t m_k[3] = {ma, mb_v, R(1.0)};
    int o_k[3] = {oa, ob, oa};

    for (int c = 0; c < N_c; ++c) {
        int owner = cap_owner[c];
        if (owner < 0 || owner >= N_b || owner == atta || owner == attb) continue;
        real_t rc = cap_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_c + c;
        int b_idx = e * N_b + owner;
        real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
        if (bq_0 != nullptr && bq_cur != nullptr) {
            real_t q0_b[4] = {bq_0[b_idx * 4 + 0], bq_0[b_idx * 4 + 1], bq_0[b_idx * 4 + 2], bq_0[b_idx * 4 + 3]};
            real_t qc_b[4] = {bq_cur[b_idx * 4 + 0], bq_cur[b_idx * 4 + 1], bq_cur[b_idx * 4 + 2], bq_cur[b_idx * 4 + 3]};
            real_t q0c[4];
            unit4(q0_b, q0_b);
            unit4(qc_b, qc_b);
            qconj(q0_b, q0c);
            qmul(qc_b, q0c, q_rel);
            unit4(q_rel, q_rel);
        }
        const real_t* bx0_o = bx_0 + b_idx * 3;
        const real_t* bxc_o = bx_cur + b_idx * 3;
        const real_t* ca_raw = cap_a + c_idx * 3;
        const real_t* cb_raw = cap_b + c_idx * 3;
        real_t va[3] = {ca_raw[0] - bx0_o[0], ca_raw[1] - bx0_o[1], ca_raw[2] - bx0_o[2]};
        real_t vb[3] = {cb_raw[0] - bx0_o[0], cb_raw[1] - bx0_o[1], cb_raw[2] - bx0_o[2]};
        real_t ra[3], rb[3];
        qrot(q_rel, va, ra);
        qrot(q_rel, vb, rb);
        real_t ca[3] = {bxc_o[0] + ra[0], bxc_o[1] + ra[1], bxc_o[2] + ra[2]};
        real_t cb[3] = {bxc_o[0] + rb[0], bxc_o[1] + rb[1], bxc_o[2] + rb[2]};
        real_t ts, tc, cs_p[3], cc_p[3];
        real_t d2 = closest_points_segment_segment(xa, xb, ca, cb, &ts, &tc, cs_p, cc_p);
        if (ts <= R(1e-3) || ts >= R(1.0 - 1e-3)) continue;
        real_t r_sum = rc + vertex_radius;
        if (!r_isfinite(d2) || d2 >= r_sum * r_sum) continue;
        real_t d = r_sqrt(r_max(d2, R(0.0)));
        if (d <= EPS_SAFE) continue;
        real_t inv_d = R(1.0) / d;
        real_t n_soft[3] = {(cs_p[0] - cc_p[0]) * inv_d, (cs_p[1] - cc_p[1]) * inv_d, (cs_p[2] - cc_p[2]) * inv_d};
        real_t pc_w[3] = {cc_p[0] + rc * n_soft[0], cc_p[1] + rc * n_soft[1], cc_p[2] + rc * n_soft[2]};
        real_t b_k[3] = {R(1.0) - ts, ts, R(0.0)};
        apply_surface_bary_impulse(
            b_idx, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, r_sum - d,
            n_soft, pc_w, w_k, m_k, b_k, o_k,
            bx_0, bx_cur, bv_cur, body_m[b_idx], bq_0, bq_cur, binvI_0, x_prev, x,
            body_wrench, substep_wrench, stau_acc, simp_acc, has_stau
        );
    }

    for (int k = 0; k < N_box; ++k) {
        int owner = box_owner[k];
        if (owner < 0 || owner >= N_b || owner == atta || owner == attb) continue;
        int k_idx = e * N_box + k;
        int b_idx = e * N_b + owner;
        real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
        if (bq_0 != nullptr && bq_cur != nullptr) {
            real_t q0_b[4] = {bq_0[b_idx * 4 + 0], bq_0[b_idx * 4 + 1], bq_0[b_idx * 4 + 2], bq_0[b_idx * 4 + 3]};
            real_t qc_b[4] = {bq_cur[b_idx * 4 + 0], bq_cur[b_idx * 4 + 1], bq_cur[b_idx * 4 + 2], bq_cur[b_idx * 4 + 3]};
            real_t q0c[4];
            unit4(q0_b, q0_b);
            unit4(qc_b, qc_b);
            qconj(q0_b, q0c);
            qmul(qc_b, q0c, q_rel);
            unit4(q_rel, q_rel);
        }
        const real_t* bx0_o = bx_0 + b_idx * 3;
        const real_t* bxc_o = bx_cur + b_idx * 3;
        const real_t* bp_raw = box_p + k_idx * 3;
        real_t dv_b[3] = {bp_raw[0] - bx0_o[0], bp_raw[1] - bx0_o[1], bp_raw[2] - bx0_o[2]};
        real_t dr_b[3];
        qrot(q_rel, dv_b, dr_b);
        real_t bp[3] = {bxc_o[0] + dr_b[0], bxc_o[1] + dr_b[1], bxc_o[2] + dr_b[2]};
        const real_t* bq = box_q + k_idx * 4;
        const real_t* bh = box_h + k * 3;

        real_t bq_cur_box[4], qn[4], R_m[9];
        qmul(q_rel, bq, bq_cur_box);
        unit4(bq_cur_box, qn);
        qto_mat(qn, R_m);

        real_t da[3] = {xa[0] - bp[0], xa[1] - bp[1], xa[2] - bp[2]};
        real_t db[3] = {xb[0] - bp[0], xb[1] - bp[1], xb[2] - bp[2]};
        real_t la[3] = {
            R_m[0] * da[0] + R_m[3] * da[1] + R_m[6] * da[2],
            R_m[1] * da[0] + R_m[4] * da[1] + R_m[7] * da[2],
            R_m[2] * da[0] + R_m[5] * da[1] + R_m[8] * da[2],
        };
        real_t lb[3] = {
            R_m[0] * db[0] + R_m[3] * db[1] + R_m[6] * db[2],
            R_m[1] * db[0] + R_m[4] * db[1] + R_m[7] * db[2],
            R_m[2] * db[0] + R_m[5] * db[1] + R_m[8] * db[2],
        };

        real_t ld[3] = {lb[0] - la[0], lb[1] - la[1], lb[2] - la[2]};
        real_t tlo = R(0.0), thi = R(1.0);
        bool slab_ok = true;
        for (int c = 0; c < 3; ++c) {
            real_t bound = bh[c] + vertex_radius;
            if (r_abs(ld[c]) <= EPS_PIVOT) {
                if (la[c] < -bound || la[c] > bound) { slab_ok = false; break; }
            } else {
                real_t inv = R(1.0) / ld[c];
                real_t t1 = (-bound - la[c]) * inv;
                real_t t2 = (bound - la[c]) * inv;
                if (t1 > t2) { real_t tmp = t1; t1 = t2; t2 = tmp; }
                if (t1 > tlo) tlo = t1;
                if (t2 < thi) thi = t2;
                if (tlo > thi) { slab_ok = false; break; }
            }
        }
        if (!slab_ok) continue;

        real_t best_pen = R(0.0);
        real_t best_ts = R(0.5);
        real_t best_nl[3] = {R(0.0), R(0.0), R(1.0)};
        real_t best_ql[3] = {R(0.0), R(0.0), R(0.0)};

        for (int s_i = 0; s_i < 3; ++s_i) {
            real_t al = (s_i == 0) ? R(0.2) : ((s_i == 1) ? R(0.5) : R(0.8));
            real_t ts = tlo + al * (thi - tlo);
            if (ts <= R(1e-3) || ts >= R(1.0 - 1e-3)) continue;
            real_t pl[3] = {la[0] + ts * ld[0], la[1] + ts * ld[1], la[2] + ts * ld[2]};
            real_t nl[3], ql[3], pen;
            if (obb_local_point_pen(pl, bh, vertex_radius, nl, ql, &pen) && pen > best_pen) {
                best_pen = pen; best_ts = ts;
                best_nl[0] = nl[0]; best_nl[1] = nl[1]; best_nl[2] = nl[2];
                best_ql[0] = ql[0]; best_ql[1] = ql[1]; best_ql[2] = ql[2];
            }
        }
        // Analytical closest points to all 12 OBB edges (catches crossed thin blade edges strictly inside edge)
        for (int ax = 0; ax < 3; ++ax) {
            int a1 = (ax + 1) % 3;
            int a2 = (ax + 2) % 3;
            for (int m = 0; m < 4; ++m) {
                real_t ea[3], eb[3];
                ea[ax] = -bh[ax]; eb[ax] = bh[ax];
                ea[a1] = eb[a1] = (m & 1) ? bh[a1] : -bh[a1];
                ea[a2] = eb[a2] = (m & 2) ? bh[a2] : -bh[a2];
                real_t ts, to, c1[3], c2[3];
                closest_points_segment_segment(la, lb, ea, eb, &ts, &to, c1, c2);
                if (ts <= R(1e-3) || ts >= R(1.0 - 1e-3)) continue;
                real_t nl[3], ql[3], pen;
                if (obb_local_point_pen(c1, bh, vertex_radius, nl, ql, &pen) && pen > best_pen) {
                    best_pen = pen; best_ts = ts;
                    best_nl[0] = nl[0]; best_nl[1] = nl[1]; best_nl[2] = nl[2];
                    best_ql[0] = ql[0]; best_ql[1] = ql[1]; best_ql[2] = ql[2];
                }
            }
        }

        if (best_pen > R(0.0)) {
            real_t n_soft[3] = {
                R_m[0] * best_nl[0] + R_m[1] * best_nl[1] + R_m[2] * best_nl[2],
                R_m[3] * best_nl[0] + R_m[4] * best_nl[1] + R_m[5] * best_nl[2],
                R_m[6] * best_nl[0] + R_m[7] * best_nl[1] + R_m[8] * best_nl[2],
            };
            real_t pc_w[3] = {
                bp[0] + R_m[0] * best_ql[0] + R_m[1] * best_ql[1] + R_m[2] * best_ql[2],
                bp[1] + R_m[3] * best_ql[0] + R_m[4] * best_ql[1] + R_m[5] * best_ql[2],
                bp[2] + R_m[6] * best_ql[0] + R_m[7] * best_ql[1] + R_m[8] * best_ql[2],
            };
            real_t b_k[3] = {R(1.0) - best_ts, best_ts, R(0.0)};
            int b_idx = e * N_b + owner;
            apply_surface_bary_impulse(
                b_idx, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, best_pen,
                n_soft, pc_w, w_k, m_k, b_k, o_k,
                bx_0, bx_cur, bv_cur, body_m[b_idx], bq_0, bq_cur, binvI_0, x_prev, x,
                body_wrench, substep_wrench, stau_acc, simp_acc, has_stau
            );
        }
    }

    if (has_stau && (
            stau_acc[0] != R(0.0) || stau_acc[1] != R(0.0) || stau_acc[2] != R(0.0)
            || simp_acc[0] != R(0.0) || simp_acc[1] != R(0.0) || simp_acc[2] != R(0.0))) {
        atomic_add_real(soft_tau_ext + e * 6 + 0, stau_acc[0]);
        atomic_add_real(soft_tau_ext + e * 6 + 1, stau_acc[1]);
        atomic_add_real(soft_tau_ext + e * 6 + 2, stau_acc[2]);
        atomic_add_real(soft_tau_ext + e * 6 + 3, simp_acc[0]);
        atomic_add_real(soft_tau_ext + e * 6 + 4, simp_acc[1]);
        atomic_add_real(soft_tau_ext + e * 6 + 5, simp_acc[2]);
    }
}
"""


# ---------------------------------------------------------------------------
# CUDA Kernels: 3D Stable Neo-Hookean Tetrahedral FEM
# ---------------------------------------------------------------------------
def _generate_soft_tet_cuda_source(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    preamble, sdf_vals = _build_continuum_preamble(world, use_fp64)
    body = r"""
extern "C" __global__ void soft_tet_clear_forces_kernel(
    int total_v,
    real_t* __restrict__ f_buf
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v) return;
    int off = idx * 3;
    f_buf[off + 0] = R(0.0);
    f_buf[off + 1] = R(0.0);
    f_buf[off + 2] = R(0.0);
}

extern "C" __global__ void soft_tet_neohookean_forces_kernel(
    int B, int V, int T,
    real_t mu, real_t lam_phys, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    const int* __restrict__ tets,      // [T, 4]
    const real_t* __restrict__ Bm,     // [T, 9] row-major 3x3
    const real_t* __restrict__ V0,     // [T]
    const real_t* __restrict__ m_v,    // [V]
    const real_t* __restrict__ x,      // [B, V, 3]
    const real_t* __restrict__ v,      // [B, V, 3]
    real_t* __restrict__ f             // [B, V, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * T) return;
    int e = tid / T;
    int t = tid - e * T;

    int i0 = tets[t * 4 + 0];
    int i1 = tets[t * 4 + 1];
    int i2 = tets[t * 4 + 2];
    int i3 = tets[t * 4 + 3];
    int base = e * V;

    const real_t* x0 = x + (base + i0) * 3;
    const real_t* x1 = x + (base + i1) * 3;
    const real_t* x2 = x + (base + i2) * 3;
    const real_t* x3 = x + (base + i3) * 3;

    const real_t* v0 = v + (base + i0) * 3;
    const real_t* v1 = v + (base + i1) * 3;
    const real_t* v2 = v + (base + i2) * 3;
    const real_t* v3 = v + (base + i3) * 3;

    // Deformed edge matrix Ds (columns are x1-x0, x2-x0, x3-x0)
    real_t Ds[9], dDs[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        Ds[r * 3 + 0] = x1[r] - x0[r];
        Ds[r * 3 + 1] = x2[r] - x0[r];
        Ds[r * 3 + 2] = x3[r] - x0[r];
        dDs[r * 3 + 0] = v1[r] - v0[r];
        dDs[r * 3 + 1] = v2[r] - v0[r];
        dDs[r * 3 + 2] = v3[r] - v0[r];
    }

    const real_t* Bmt = Bm + t * 9;
    real_t F[9], Fdot[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                         + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                         + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            Fdot[r * 3 + c] = dDs[r * 3 + 0] * Bmt[0 * 3 + c]
                            + dDs[r * 3 + 1] * Bmt[1 * 3 + c]
                            + dDs[r * 3 + 2] * Bmt[2 * 3 + c];
        }
    }

    // Columns of F for division-free determinant & cofactor (inversion-safe for all J <= 0!)
    real_t f0[3] = {F[0], F[3], F[6]};
    real_t f1[3] = {F[1], F[4], F[7]};
    real_t f2[3] = {F[2], F[5], F[8]};
    real_t c0[3], c1[3], c2[3];
    cross3(f1, f2, c0);
    cross3(f2, f0, c1);
    cross3(f0, f1, c2);
    real_t J = dot3(f0, c0);

    // Smith et al. (2018) Stable Neo-Hookean First Piola-Kirchhoff stress:
    // P = mu * F + lam_snh * (J - alpha_snh) * cof(F), exact Lamé at F = I
    real_t jc = lam_snh * (J - alpha_snh);
    real_t P[9];
    P[0] = mu * F[0] + jc * c0[0]; P[1] = mu * F[1] + jc * c1[0]; P[2] = mu * F[2] + jc * c2[0];
    P[3] = mu * F[3] + jc * c0[1]; P[4] = mu * F[4] + jc * c1[1]; P[5] = mu * F[5] + jc * c2[1];
    P[6] = mu * F[6] + jc * c0[2]; P[7] = mu * F[7] + jc * c1[2]; P[8] = mu * F[8] + jc * c2[2];

    real_t vol = V0[t];

    // Frame-invariant Kelvin-Voigt strain-rate damping: Edot = 0.5*(F^T Fdot + Fdot^T F)
    if (kelvin_beta > R(0.0)) {
        // CFL-guard explicit viscosity so severe inversion recovery never oscillates
        real_t bm_n2 = R(0.0);
        #pragma unroll
        for (int k = 0; k < 9; ++k) bm_n2 += Bmt[k] * Bmt[k];
        real_t m_min = r_min(r_min(m_v[i0], m_v[i1]), r_min(m_v[i2], m_v[i3]));
        real_t k_est = vol * (lam_snh + R(2.0) * mu) * r_max(bm_n2, R(1e-12));
        real_t beta_cap = R(0.18) * m_min / r_max(dt_sub * k_est, R(1e-12));
        real_t beta_eff = r_min(kelvin_beta, beta_cap);

        real_t Edot[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                real_t a = F[0 * 3 + r] * Fdot[0 * 3 + c]
                         + F[1 * 3 + r] * Fdot[1 * 3 + c]
                         + F[2 * 3 + r] * Fdot[2 * 3 + c];
                real_t b = Fdot[0 * 3 + r] * F[0 * 3 + c]
                         + Fdot[1 * 3 + r] * F[1 * 3 + c]
                         + Fdot[2 * 3 + r] * F[2 * 3 + c];
                Edot[r * 3 + c] = R(0.5) * (a + b);
            }
        }
        real_t tr_ed = Edot[0] + Edot[4] + Edot[8];
        real_t mu_d = beta_eff * mu;
        real_t lam_d = beta_eff * lam_phys;
        real_t Sd[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) Sd[k] = R(2.0) * mu_d * Edot[k];
        Sd[0] += lam_d * tr_ed;
        Sd[4] += lam_d * tr_ed;
        Sd[8] += lam_d * tr_ed;

        // P_damp = F * Sd (frame-invariant; vanishes identically under pure rigid rotation)
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                P[r * 3 + c] += F[r * 3 + 0] * Sd[0 * 3 + c]
                              + F[r * 3 + 1] * Sd[1 * 3 + c]
                              + F[r * 3 + 2] * Sd[2 * 3 + c];
            }
        }
    }

    // Nodal forces H = -V0 * P * Bm^T; columns 0,1,2 -> vertices i1, i2, i3; i0 = -(f1+f2+f3)
    real_t f1_v[3], f2_v[3], f3_v[3], f0_v[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        f1_v[r] = -vol * (P[r * 3 + 0] * Bmt[0 * 3 + 0] + P[r * 3 + 1] * Bmt[0 * 3 + 1] + P[r * 3 + 2] * Bmt[0 * 3 + 2]);
        f2_v[r] = -vol * (P[r * 3 + 0] * Bmt[1 * 3 + 0] + P[r * 3 + 1] * Bmt[1 * 3 + 1] + P[r * 3 + 2] * Bmt[1 * 3 + 2]);
        f3_v[r] = -vol * (P[r * 3 + 0] * Bmt[2 * 3 + 0] + P[r * 3 + 1] * Bmt[2 * 3 + 1] + P[r * 3 + 2] * Bmt[2 * 3 + 2]);
        f0_v[r] = -(f1_v[r] + f2_v[r] + f3_v[r]);
    }

    int idx0 = (base + i0) * 3;
    int idx1 = (base + i1) * 3;
    int idx2 = (base + i2) * 3;
    int idx3 = (base + i3) * 3;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(f + idx0 + r, f0_v[r]);
        atomic_add_real(f + idx1 + r, f1_v[r]);
        atomic_add_real(f + idx2 + r, f2_v[r]);
        atomic_add_real(f + idx3 + r, f3_v[r]);
    }
}

extern "C" __global__ void soft_tet_integrate_sdf_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,       // [V]
    const uint8_t* __restrict__ pin_mask, // [B, V] or null
    const real_t* __restrict__ pin_pos,   // [B, V, 3] or null
    const real_t* __restrict__ ext_f,     // [B, V, 3] or null
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ f,         // [B, V, 3]
    real_t* __restrict__ x,               // [B, V, 3]
    real_t* __restrict__ v                // [B, V, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;

    if (has_pins && pin_mask[idx] != 0) {
        x[off + 0] = pin_pos[off + 0];
        x[off + 1] = pin_pos[off + 1];
        x[off + 2] = pin_pos[off + 2];
        v[off + 0] = R(0.0);
        v[off + 1] = R(0.0);
        v[off + 2] = R(0.0);
        return;
    }

    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t fx = f[off + 0] + m * gx + (has_ext_f ? ext_f[off + 0] : R(0.0));
    real_t fy = f[off + 1] + m * gy + (has_ext_f ? ext_f[off + 1] : R(0.0));
    real_t fz = f[off + 2] + m * gz + (has_ext_f ? ext_f[off + 2] : R(0.0));

    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * damp;

    // Optional speed safety limiter (disabled when max_speed <= 0)
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    real_t px = x[off + 0] + dt_sub * vx;
    real_t py = x[off + 1] + dt_sub * vy;
    real_t pz = x[off + 2] + dt_sub * vz;

    // SDF environment collision + Coulomb friction
    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    real_t pen = vertex_radius - hit.phi;
    if (pen > R(0.0)) {
        real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
        real_t vn = vx * nx + vy * ny + vz * nz;

        // Push out softly + exact normal penalty impulse + zero inward velocity
        real_t k_cap = R(0.4) * m / r_max(dt_sub * dt_sub, R(1e-12));
        real_t k_eff = r_min(sdf_k, k_cap);
        real_t c_eff = r_min(sdf_c, R(0.8) * m / r_max(dt_sub, R(1e-9)));
        real_t fn = r_max(R(0.0), k_eff * pen - c_eff * vn);
        real_t jn = fn * dt_sub;
        if (vn < R(0.0)) {
            jn = r_max(jn, -m * vn);
        }

        // Tangential Coulomb friction
        real_t vtx = vx - vn * nx;
        real_t vty = vy - vn * ny;
        real_t vtz = vz - vn * nz;
        real_t vt_mag = r_sqrt(vtx * vtx + vty * vty + vtz * vtz);
        if (vt_mag > EPS_SAFE && sdf_mu > R(0.0) && jn > R(0.0)) {
            real_t dv_fric = r_min(sdf_mu * jn * inv_m, vt_mag);
            real_t s = (vt_mag - dv_fric) / vt_mag;
            vtx *= s; vty *= s; vtz *= s;
        }
        real_t vn_new = r_max(vn + jn * inv_m, R(0.0));
        vx = vtx + vn_new * nx;
        vy = vty + vn_new * ny;
        vz = vtz + vn_new * nz;

        // Hard non-penetration projection so vertices never tunnel through SDF walls
        px += pen * nx;
        py += pen * ny;
        pz += pen * nz;
    }

    x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

extern "C" __global__ void soft_tet_integrate_vel_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ f,
    real_t* __restrict__ v
) {
    integrate_vel_vertex_device(
        B, V, dt_sub, gx, gy, gz, rayleigh_alpha, max_speed,
        has_pins, has_ext_f, m_v, pin_mask, ext_f, f, v
    );
}

extern "C" __global__ void soft_tet_advance_x_sdf_kernel(
    int B, int V,
    real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    advance_x_sdf_vertex_device(
        B, V, dt_sub, sdf_k, sdf_c, sdf_mu, vertex_radius,
        has_pins, m_v, pin_mask, pin_pos, sdf_buf, x, v
    );
}

extern "C" __global__ void soft_tet_couple_bodies_kernel(
    int B, int V, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t vertex_radius, real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    int has_pins, int has_att,
    const real_t* __restrict__ m_v,        // [V]
    const uint8_t* __restrict__ pin_mask,  // [B, V] or null
    const int* __restrict__ vert_att_body, // [V] or null
    const real_t* __restrict__ body_x,     // [B, N_b, 3]
    const real_t* __restrict__ body_v,     // [B, N_b, 6]
    const real_t* __restrict__ body_r,     // [B, N_b]
    const real_t* __restrict__ body_m,     // [B, N_b]
    const real_t* __restrict__ cap_a,      // [B, N_c, 3] or null
    const real_t* __restrict__ cap_b,      // [B, N_c, 3] or null
    const real_t* __restrict__ cap_r,      // [N_c] or null
    const int* __restrict__ cap_owner,     // [N_c] or null
    const real_t* __restrict__ box_p,      // [B, N_box, 3] or null
    const real_t* __restrict__ box_q,      // [B, N_box, 4] (xyzw) or null
    const real_t* __restrict__ box_h,      // [N_box, 3] or null
    const int* __restrict__ box_owner,     // [N_box] or null
    real_t* __restrict__ x,                // [B, V, 3]
    real_t* __restrict__ v,                // [B, V, 3]
    real_t* __restrict__ body_wrench       // [B, N_b, 6]
) {
    couple_bodies_vertex_device(
        B, V, N_b, N_c, N_box, dt_imp, dt_wrench,
        vertex_radius, mu, restitution, k_user, c_user,
        has_pins, has_att, m_v, pin_mask, vert_att_body,
        body_x, body_v, body_r, body_m,
        cap_a, cap_b, cap_r, cap_owner,
        box_p, box_q, box_h, box_owner,
        x, v, body_wrench
    );
}

extern "C" __global__ void soft_tet_xpbd_predict_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        real_t px = pin_pos[off + 0], py = pin_pos[off + 1], pz = pin_pos[off + 2];
        x_prev[off + 0] = px; x_prev[off + 1] = py; x_prev[off + 2] = pz;
        x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
        v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
        return;
    }

    int e = idx / V;
    int vi = idx - e * V;
    real_t x0 = x[off + 0], y0 = x[off + 1], z0 = x[off + 2];
    x_prev[off + 0] = x0; x_prev[off + 1] = y0; x_prev[off + 2] = z0;

    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t fx = m * gx + (has_ext_f ? ext_f[off + 0] : R(0.0));
    real_t fy = m * gy + (has_ext_f ? ext_f[off + 1] : R(0.0));
    real_t fz = m * gz + (has_ext_f ? ext_f[off + 2] : R(0.0));
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);

    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * damp;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    x[off + 0] = x0 + dt_sub * vx;
    x[off + 1] = y0 + dt_sub * vy;
    x[off + 2] = z0 + dt_sub * vz;
}

struct ContMat3 { real_t m[9]; };

__device__ __noinline__ ContMat3 cont_polar_so3_fallback_r(
    real_t f0, real_t f1, real_t f2,
    real_t f3, real_t f4, real_t f5,
    real_t f6, real_t f7, real_t f8
) {
    real_t F[9] = {f0, f1, f2, f3, f4, f5, f6, f7, f8};
    ContMat3 R_ret;
    real_t* R_out = R_ret.m;
#if FG_USE_FP64
    const real_t jac_eps = 1e-15;
    const real_t sig_eps = 1e-12;
    const real_t norm_floor = 1e-24;
    const real_t tau_big = 1e15;
    const int n_sweeps = 8;
#else
    const real_t jac_eps = 1e-7f;
    const real_t sig_eps = 1e-6f;
    const real_t norm_floor = 1e-14f;
    const real_t tau_big = 1e7f;
    const int n_sweeps = 6;
#endif
    real_t C[9];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            C[i * 3 + j] = F[0 * 3 + i] * F[0 * 3 + j]
                         + F[1 * 3 + i] * F[1 * 3 + j]
                         + F[2 * 3 + i] * F[2 * 3 + j];
        }
    }
    real_t V[9] = {R(1.0), R(0.0), R(0.0), R(0.0), R(1.0), R(0.0), R(0.0), R(0.0), R(1.0)};

    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
        const int p_list[3] = {0, 0, 1};
        const int q_list[3] = {1, 2, 2};
        #pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            int p = p_list[pair];
            int q = q_list[pair];
            real_t apq = C[p * 3 + q];
            if (r_abs(apq) <= jac_eps) continue;
            real_t tau = (C[q * 3 + q] - C[p * 3 + p]) / (R(2.0) * apq);
            real_t t;
            if (r_abs(tau) > tau_big) {
                t = R(0.5) / tau;
            } else if (tau >= R(0.0)) {
                t = R(1.0) / (tau + r_sqrt(R(1.0) + tau * tau));
            } else {
                t = R(-1.0) / (-tau + r_sqrt(R(1.0) + tau * tau));
            }
            real_t c = R(1.0) / r_sqrt(R(1.0) + t * t);
            real_t s = t * c;

            C[p * 3 + p] -= t * apq;
            C[q * 3 + q] += t * apq;
            C[p * 3 + q] = R(0.0);
            C[q * 3 + p] = R(0.0);

            int r = 3 - p - q;
            real_t crp = C[r * 3 + p], crq = C[r * 3 + q];
            real_t crp_n = c * crp - s * crq;
            real_t crq_n = s * crp + c * crq;
            C[r * 3 + p] = crp_n;
            C[p * 3 + r] = crp_n;
            C[r * 3 + q] = crq_n;
            C[q * 3 + r] = crq_n;

            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                real_t vkp = V[k * 3 + p], vkq = V[k * 3 + q];
                V[k * 3 + p] = c * vkp - s * vkq;
                V[k * 3 + q] = s * vkp + c * vkq;
            }
        }
    }

    real_t U[9];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            U[i * 3 + j] = F[i * 3 + 0] * V[0 * 3 + j]
                         + F[i * 3 + 1] * V[1 * 3 + j]
                         + F[i * 3 + 2] * V[2 * 3 + j];
        }
    }

    real_t sig[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        sig[j] = r_sqrt(r_max(U[0 * 3 + j] * U[0 * 3 + j] + U[1 * 3 + j] * U[1 * 3 + j] + U[2 * 3 + j] * U[2 * 3 + j], R(0.0)));
    }

    int parity = 0;
    const int s_a[3] = {0, 1, 0};
    const int s_b[3] = {1, 2, 1};
    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        int a = s_a[pass], b = s_b[pass];
        if (sig[a] < sig[b]) {
            real_t tmp_s = sig[a]; sig[a] = sig[b]; sig[b] = tmp_s;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                real_t tu = U[k * 3 + a]; U[k * 3 + a] = U[k * 3 + b]; U[k * 3 + b] = tu;
                real_t tv = V[k * 3 + a]; V[k * 3 + a] = V[k * 3 + b]; V[k * 3 + b] = tv;
            }
            parity ^= 1;
        }
    }
    if (parity != 0) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            U[k * 3 + 2] = -U[k * 3 + 2];
            V[k * 3 + 2] = -V[k * 3 + 2];
        }
    }

    if (sig[0] <= sig_eps) {
        R_out[0] = R(1.0); R_out[1] = R(0.0); R_out[2] = R(0.0);
        R_out[3] = R(0.0); R_out[4] = R(1.0); R_out[5] = R(0.0);
        R_out[6] = R(0.0); R_out[7] = R(0.0); R_out[8] = R(1.0);
        return R_ret;
    }

    real_t inv_s0 = R(1.0) / sig[0];
    real_t u0[3] = {U[0] * inv_s0, U[3] * inv_s0, U[6] * inv_s0};
    real_t u1[3];
    bool u1_ok = false;
    if (sig[1] > sig_eps) {
        real_t p01 = u0[0] * U[1] + u0[1] * U[4] + u0[2] * U[7];
        u1[0] = U[1] - p01 * u0[0];
        u1[1] = U[4] - p01 * u0[1];
        u1[2] = U[7] - p01 * u0[2];
        real_t n1 = r_sqrt(dot3(u1, u1));
        if (n1 > sig_eps) {
            real_t inv_n1 = R(1.0) / n1;
            u1[0] *= inv_n1; u1[1] *= inv_n1; u1[2] *= inv_n1;
            u1_ok = true;
        }
    }
    if (!u1_ok) {
        int axis = 0;
        if (r_abs(u0[1]) < r_abs(u0[axis])) axis = 1;
        if (r_abs(u0[2]) < r_abs(u0[axis])) axis = 2;
        real_t e_ax[3] = {R(0.0), R(0.0), R(0.0)};
        e_ax[axis] = R(1.0);
        cross3(u0, e_ax, u1);
        real_t n1 = r_sqrt(r_max(dot3(u1, u1), norm_floor));
        real_t inv_n1 = R(1.0) / n1;
        u1[0] *= inv_n1; u1[1] *= inv_n1; u1[2] *= inv_n1;
    }
    real_t u2[3];
    cross3(u0, u1, u2);

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            R_out[r * 3 + c] = u0[r] * V[c * 3 + 0] + u1[r] * V[c * 3 + 1] + u2[r] * V[c * 3 + 2];
        }
    }
    return R_ret;
}

__device__ __forceinline__ void cont_polar_so3_fast_r(const real_t F[9], real_t R_out[9]) {
#if FG_USE_FP64
    const int max_it = 8;
    const real_t eps_conv = 1e-26;
    const real_t eps_tr = 1e-12;
#else
    const int max_it = 5;
    const real_t eps_conv = 1e-11f;
    const real_t eps_tr = 1e-6f;
#endif
    real_t f0[3] = {F[0], F[3], F[6]};
    real_t f1[3] = {F[1], F[4], F[7]};
    real_t f2[3] = {F[2], F[5], F[8]};

    real_t qx = R(0.0), qy = R(0.0), qz = R(0.0), qw = R(1.0);
    real_t r0[3] = {R(1.0), R(0.0), R(0.0)};
    real_t r1[3] = {R(0.0), R(1.0), R(0.0)};
    real_t r2[3] = {R(0.0), R(0.0), R(1.0)};

    real_t s00 = R(0.0), s11 = R(0.0), s22 = R(0.0);
    bool converged = false;
    for (int it = 0; it < max_it; ++it) {
        s00 = dot3(r0, f0);
        s11 = dot3(r1, f1);
        s22 = dot3(r2, f2);
        real_t tr = s00 + s11 + s22;
        if (!r_isfinite(tr) || tr <= R(0.25)) {
            ContMat3 Rb = cont_polar_so3_fallback_r(
                F[0], F[1], F[2], F[3], F[4], F[5], F[6], F[7], F[8]
            );
            #pragma unroll
            for (int k = 0; k < 9; ++k) R_out[k] = Rb.m[k];
            return;
        }
        real_t nx = (r0[1] * f0[2] - r0[2] * f0[1])
                  + (r1[1] * f1[2] - r1[2] * f1[1])
                  + (r2[1] * f2[2] - r2[2] * f2[1]);
        real_t ny = (r0[2] * f0[0] - r0[0] * f0[2])
                  + (r1[2] * f1[0] - r1[0] * f1[2])
                  + (r2[2] * f2[0] - r2[0] * f2[2]);
        real_t nz = (r0[0] * f0[1] - r0[1] * f0[0])
                  + (r1[0] * f1[1] - r1[1] * f1[0])
                  + (r2[0] * f2[1] - r2[1] * f2[0]);

        real_t inv_d = R(1.5) / (tr + eps_tr);
        real_t wx = nx * inv_d, wy = ny * inv_d, wz = nz * inv_d;
        real_t w2 = wx * wx + wy * wy + wz * wz;
        if (w2 <= eps_conv) {
            converged = true;
            break;
        }
        if (w2 > R(1.0)) {
            real_t sc = R(1.0) / r_sqrt(w2);
            wx *= sc; wy *= sc; wz *= sc;
        }
        real_t hx = R(0.5) * wx, hy = R(0.5) * wy, hz = R(0.5) * wz;
        real_t nqx = qx + hx * qw + hy * qz - hz * qy;
        real_t nqy = qy + hy * qw + hz * qx - hx * qz;
        real_t nqz = qz + hz * qw + hx * qy - hy * qx;
        real_t nqw = qw - hx * qx - hy * qy - hz * qz;
        real_t q2 = nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw;
        real_t inv_q = R(1.0) / r_sqrt(r_max(q2, R(1e-24)));
        qx = nqx * inv_q; qy = nqy * inv_q; qz = nqz * inv_q; qw = nqw * inv_q;

        real_t xx = qx * qx, yy = qy * qy, zz = qz * qz;
        real_t xy = qx * qy, xz = qx * qz, yz = qy * qz;
        real_t wxq = qw * qx, wyq = qw * qy, wzq = qw * qz;
        r0[0] = R(1.0) - R(2.0) * (yy + zz);
        r0[1] = R(2.0) * (xy + wzq);
        r0[2] = R(2.0) * (xz - wyq);
        r1[0] = R(2.0) * (xy - wzq);
        r1[1] = R(1.0) - R(2.0) * (xx + zz);
        r1[2] = R(2.0) * (yz + wxq);
        r2[0] = R(2.0) * (xz + wyq);
        r2[1] = R(2.0) * (yz - wxq);
        r2[2] = R(1.0) - R(2.0) * (xx + yy);
    }

    if (!converged) {
        s00 = dot3(r0, f0);
        s11 = dot3(r1, f1);
        s22 = dot3(r2, f2);
        real_t tr = s00 + s11 + s22;
        real_t nx = (r0[1] * f0[2] - r0[2] * f0[1])
                  + (r1[1] * f1[2] - r1[2] * f1[1])
                  + (r2[1] * f2[2] - r2[2] * f2[1]);
        real_t ny = (r0[2] * f0[0] - r0[0] * f0[2])
                  + (r1[2] * f1[0] - r1[0] * f1[2])
                  + (r2[2] * f2[0] - r2[0] * f2[2]);
        real_t nz = (r0[0] * f0[1] - r0[1] * f0[0])
                  + (r1[0] * f1[1] - r1[1] * f1[0])
                  + (r2[0] * f2[1] - r2[1] * f2[0]);
        real_t inv_d = R(1.5) / (tr + eps_tr);
        real_t w2 = (nx * nx + ny * ny + nz * nz) * (inv_d * inv_d);
        if (!r_isfinite(tr) || tr <= R(0.25) || w2 > eps_conv * R(16.0)) {
            ContMat3 Rb = cont_polar_so3_fallback_r(
                F[0], F[1], F[2], F[3], F[4], F[5], F[6], F[7], F[8]
            );
            #pragma unroll
            for (int k = 0; k < 9; ++k) R_out[k] = Rb.m[k];
            return;
        }
    }

    real_t s01 = dot3(r0, f1);
    real_t s02 = dot3(r0, f2);
    real_t s12 = dot3(r1, f2);
    real_t m2 = s00 * s11 - s01 * s01;
    real_t detS = s00 * (s11 * s22 - s12 * s12)
                - s01 * (s01 * s22 - s12 * s02)
                + s02 * (s01 * s12 - s11 * s02);
    if (!(s00 > R(0.0) && m2 > R(0.0) && detS > R(0.0))) {
        ContMat3 Rb = cont_polar_so3_fallback_r(
            F[0], F[1], F[2], F[3], F[4], F[5], F[6], F[7], F[8]
        );
        #pragma unroll
        for (int k = 0; k < 9; ++k) R_out[k] = Rb.m[k];
        return;
    }

    R_out[0] = r0[0]; R_out[1] = r1[0]; R_out[2] = r2[0];
    R_out[3] = r0[1]; R_out[4] = r1[1]; R_out[5] = r2[1];
    R_out[6] = r0[2]; R_out[7] = r1[2]; R_out[8] = r2[2];
}

__device__ __forceinline__ void soft_tet_xpbd_solve_one_tet(
    int t,
    real_t mu, real_t lam_phys,
    real_t xpbd_omega, real_t xpbd_gamma, real_t dt_sub,
    int has_pins, int use_elem_vol,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask_env,
    const real_t* __restrict__ x_prev_env,
    real_t* x_env,
    real_t* lam_D_tet,
    real_t* lam_H_tet
) {
    int i0 = tets[t * 4 + 0];
    int i1 = tets[t * 4 + 1];
    int i2 = tets[t * 4 + 2];
    int i3 = tets[t * 4 + 3];

    real_t w0 = (has_pins && pin_mask_env[i0] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i0], EPS_SAFE));
    real_t w1 = (has_pins && pin_mask_env[i1] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i1], EPS_SAFE));
    real_t w2 = (has_pins && pin_mask_env[i2] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i2], EPS_SAFE));
    real_t w3 = (has_pins && pin_mask_env[i3] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i3], EPS_SAFE));
    if (w0 + w1 + w2 + w3 <= EPS_PIVOT) return;

    int o0 = i0 * 3;
    int o1 = i1 * 3;
    int o2 = i2 * 3;
    int o3 = i3 * 3;

    real_t x0[3] = {x_env[o0 + 0], x_env[o0 + 1], x_env[o0 + 2]};
    real_t x1[3] = {x_env[o1 + 0], x_env[o1 + 1], x_env[o1 + 2]};
    real_t x2[3] = {x_env[o2 + 0], x_env[o2 + 1], x_env[o2 + 2]};
    real_t x3[3] = {x_env[o3 + 0], x_env[o3 + 1], x_env[o3 + 2]};

    real_t xp0[3], xp1[3], xp2[3], xp3[3];
    if (xpbd_gamma > R(0.0)) {
        xp0[0] = x_prev_env[o0 + 0]; xp0[1] = x_prev_env[o0 + 1]; xp0[2] = x_prev_env[o0 + 2];
        xp1[0] = x_prev_env[o1 + 0]; xp1[1] = x_prev_env[o1 + 1]; xp1[2] = x_prev_env[o1 + 2];
        xp2[0] = x_prev_env[o2 + 0]; xp2[1] = x_prev_env[o2 + 1]; xp2[2] = x_prev_env[o2 + 2];
        xp3[0] = x_prev_env[o3 + 0]; xp3[1] = x_prev_env[o3 + 1]; xp3[2] = x_prev_env[o3 + 2];
    }

    const real_t* Bmt_g = Bm + t * 9;
    real_t Bmt[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) Bmt[k] = Bmt_g[k];

    real_t G1[3] = {Bmt[0], Bmt[1], Bmt[2]};
    real_t G2[3] = {Bmt[3], Bmt[4], Bmt[5]};
    real_t G3[3] = {Bmt[6], Bmt[7], Bmt[8]};
    real_t G0[3] = {-(G1[0] + G2[0] + G3[0]), -(G1[1] + G2[1] + G3[1]), -(G1[2] + G2[2] + G3[2])};

    real_t vol = V0[t];
    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t g_fac = R(1.0) + xpbd_gamma;

    // Step A: Corotated 3x3 shape projection C_shape = F - R with modulus 2*mu
    if (mu > R(0.0)) {
        real_t Ds[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            Ds[r * 3 + 0] = x1[r] - x0[r];
            Ds[r * 3 + 1] = x2[r] - x0[r];
            Ds[r * 3 + 2] = x3[r] - x0[r];
        }
        real_t F[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                             + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                             + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            }
        }
        real_t R_rot[9];
        cont_polar_so3_fast_r(F, R_rot);

        real_t MC[9];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                MC[a * 3 + b] = w0 * G0[a] * G0[b] + w1 * G1[a] * G1[b] + w2 * G2[a] * G2[b] + w3 * G3[a] * G3[b];
            }
        }
        real_t alpha_C = R(1.0) / r_max(R(2.0) * mu * vol * dt2, R(1e-24));
        real_t A[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) A[k] = g_fac * MC[k];
        A[0] += alpha_C;
        A[4] += alpha_C;
        A[8] += alpha_C;

        real_t a_scale = (A[0] + A[4] + A[8]) * (R(1.0) / R(3.0));
        real_t A_norm[9], A_norm_inv[9];
        bool inv_ok = false;
        real_t inv_scale = R(0.0);
        if (r_isfinite(a_scale) && a_scale > EPS_PIVOT) {
            inv_scale = R(1.0) / a_scale;
            #pragma unroll
            for (int k = 0; k < 9; ++k) A_norm[k] = A[k] * inv_scale;
            inv_ok = cont_inv3x3(A_norm, A_norm_inv);
        }

        if (inv_ok) {
            real_t dF_sym[9];
            if (xpbd_gamma > R(0.0)) {
                real_t Ds_p[9];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    Ds_p[r * 3 + 0] = xp1[r] - xp0[r];
                    Ds_p[r * 3 + 1] = xp2[r] - xp0[r];
                    Ds_p[r * 3 + 2] = xp3[r] - xp0[r];
                }
                real_t dF[9];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        real_t fp = Ds_p[r * 3 + 0] * Bmt[0 * 3 + c]
                                  + Ds_p[r * 3 + 1] * Bmt[1 * 3 + c]
                                  + Ds_p[r * 3 + 2] * Bmt[2 * 3 + c];
                        dF[r * 3 + c] = F[r * 3 + c] - fp;
                    }
                }
                real_t E_inc[9];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        E_inc[i * 3 + j] = R_rot[0 * 3 + i] * dF[0 * 3 + j]
                                         + R_rot[1 * 3 + i] * dF[1 * 3 + j]
                                         + R_rot[2 * 3 + i] * dF[2 * 3 + j];
                    }
                }
                real_t S_inc[9];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        S_inc[i * 3 + j] = R(0.5) * (E_inc[i * 3 + j] + E_inc[j * 3 + i]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        dF_sym[r * 3 + c] = R_rot[r * 3 + 0] * S_inc[0 * 3 + c]
                                          + R_rot[r * 3 + 1] * S_inc[1 * 3 + c]
                                          + R_rot[r * 3 + 2] * S_inc[2 * 3 + c];
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 9; ++k) dF_sym[k] = R(0.0);
            }

            real_t om_sc = xpbd_omega * inv_scale;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                real_t lF_r[3] = {lam_D_tet[r * 3 + 0], lam_D_tet[r * 3 + 1], lam_D_tet[r * 3 + 2]};
                real_t b[3] = {
                    -((F[r * 3 + 0] - R_rot[r * 3 + 0]) + alpha_C * lF_r[0] + xpbd_gamma * dF_sym[r * 3 + 0]),
                    -((F[r * 3 + 1] - R_rot[r * 3 + 1]) + alpha_C * lF_r[1] + xpbd_gamma * dF_sym[r * 3 + 1]),
                    -((F[r * 3 + 2] - R_rot[r * 3 + 2]) + alpha_C * lF_r[2] + xpbd_gamma * dF_sym[r * 3 + 2]),
                };
                real_t dl[3] = {
                    om_sc * (A_norm_inv[0] * b[0] + A_norm_inv[1] * b[1] + A_norm_inv[2] * b[2]),
                    om_sc * (A_norm_inv[3] * b[0] + A_norm_inv[4] * b[1] + A_norm_inv[5] * b[2]),
                    om_sc * (A_norm_inv[6] * b[0] + A_norm_inv[7] * b[1] + A_norm_inv[8] * b[2]),
                };
                if (r_isfinite(dl[0]) && r_isfinite(dl[1]) && r_isfinite(dl[2])) {
                    lam_D_tet[r * 3 + 0] = lF_r[0] + dl[0];
                    lam_D_tet[r * 3 + 1] = lF_r[1] + dl[1];
                    lam_D_tet[r * 3 + 2] = lF_r[2] + dl[2];
                    if (w0 > R(0.0)) x0[r] += w0 * dot3(dl, G0);
                    if (w1 > R(0.0)) x1[r] += w1 * dot3(dl, G1);
                    if (w2 > R(0.0)) x2[r] += w2 * dot3(dl, G2);
                    if (w3 > R(0.0)) x3[r] += w3 * dot3(dl, G3);
                }
            }
        }
    }

    // Step B: Hydrostatic volume projection C_H = J - 1 with modulus lam_phys
    if (lam_phys > R(0.0)) {
        real_t Ds[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            Ds[r * 3 + 0] = x1[r] - x0[r];
            Ds[r * 3 + 1] = x2[r] - x0[r];
            Ds[r * 3 + 2] = x3[r] - x0[r];
        }
        real_t F[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                             + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                             + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            }
        }
        real_t f0[3] = {F[0], F[3], F[6]};
        real_t f1[3] = {F[1], F[4], F[7]};
        real_t f2[3] = {F[2], F[5], F[8]};
        real_t c0[3], c1[3], c2[3];
        cross3(f1, f2, c0);
        cross3(f2, f0, c1);
        cross3(f0, f1, c2);
        real_t J = dot3(f0, c0);

        real_t gH1[3], gH2[3], gH3[3], gH0[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            gH1[r] = c0[r] * G1[0] + c1[r] * G1[1] + c2[r] * G1[2];
            gH2[r] = c0[r] * G2[0] + c1[r] * G2[1] + c2[r] * G2[2];
            gH3[r] = c0[r] * G3[0] + c1[r] * G3[1] + c2[r] * G3[2];
            gH0[r] = -(gH1[r] + gH2[r] + gH3[r]);
        }

        real_t mH = w0 * dot3(gH0, gH0) + w1 * dot3(gH1, gH1) + w2 * dot3(gH2, gH2) + w3 * dot3(gH3, gH3);
        if (use_elem_vol) {
            real_t alpha_H = R(1.0) / r_max(lam_phys * vol * dt2, R(1e-24));
            real_t dgH = R(0.0);
            if (xpbd_gamma > R(0.0)) {
                real_t dx0[3] = {x0[0] - xp0[0], x0[1] - xp0[1], x0[2] - xp0[2]};
                real_t dx1[3] = {x1[0] - xp1[0], x1[1] - xp1[1], x1[2] - xp1[2]};
                real_t dx2[3] = {x2[0] - xp2[0], x2[1] - xp2[1], x2[2] - xp2[2]};
                real_t dx3[3] = {x3[0] - xp3[0], x3[1] - xp3[1], x3[2] - xp3[2]};
                dgH = dot3(gH0, dx0) + dot3(gH1, dx1) + dot3(gH2, dx2) + dot3(gH3, dx3);
            }

            real_t lH = lam_H_tet[0];
            real_t denom = g_fac * mH + alpha_H;
            if (r_isfinite(denom) && denom > EPS_PIVOT) {
                real_t d_lH = xpbd_omega * (-((J - R(1.0)) + alpha_H * lH + xpbd_gamma * dgH)) / denom;
                if (r_isfinite(d_lH)) {
                    lam_H_tet[0] = lH + d_lH;
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        if (w0 > R(0.0)) x0[r] += w0 * d_lH * gH0[r];
                        if (w1 > R(0.0)) x1[r] += w1 * d_lH * gH1[r];
                        if (w2 > R(0.0)) x2[r] += w2 * d_lH * gH2[r];
                        if (w3 > R(0.0)) x3[r] += w3 * d_lH * gH3[r];
                    }
                }
            }
        } else if (J < R(0.20)) {
            if (r_isfinite(mH) && mH > EPS_PIVOT) {
                real_t d_lH = xpbd_omega * (R(0.20) - J) / mH;
                if (r_isfinite(d_lH)) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        if (w0 > R(0.0)) x0[r] += w0 * d_lH * gH0[r];
                        if (w1 > R(0.0)) x1[r] += w1 * d_lH * gH1[r];
                        if (w2 > R(0.0)) x2[r] += w2 * d_lH * gH2[r];
                        if (w3 > R(0.0)) x3[r] += w3 * d_lH * gH3[r];
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (w0 > R(0.0)) x_env[o0 + r] = x0[r];
        if (w1 > R(0.0)) x_env[o1 + r] = x1[r];
        if (w2 > R(0.0)) x_env[o2 + r] = x2[r];
        if (w3 > R(0.0)) x_env[o3 + r] = x3[r];
    }
}

extern "C" __global__ void soft_tet_xpbd_color_kernel(
    int B, int V, int T, int color_start, int color_count,
    real_t mu, real_t lam_phys,
    real_t xpbd_omega, real_t xpbd_gamma, real_t dt_sub,
    int has_pins, int use_elem_vol,
    const int* __restrict__ color_ids,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ lam_D,
    real_t* __restrict__ lam_H
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * color_count) return;
    int e = tid / color_count;
    int li = tid - e * color_count;
    int t = color_ids[color_start + li];
    int base = e * V;
    soft_tet_xpbd_solve_one_tet(
        t, mu, lam_phys, xpbd_omega, xpbd_gamma, dt_sub, has_pins, use_elem_vol,
        tets, Bm, V0, m_v,
        has_pins ? (pin_mask + base) : nullptr,
        x_prev + base * 3,
        x + base * 3,
        lam_D + (e * T + t) * 9,
        lam_H + (e * T + t)
    );
}

extern "C" __global__ void soft_tet_anp_gather_kernel(
    int B, int V, int T,
    int has_pins,
    const int* __restrict__ tets,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ v_val,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x,
    real_t* __restrict__ anp_vol,
    real_t* __restrict__ anp_denom
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * T) return;
    int e = tid / T;
    int t = tid - e * T;
    int base = e * V;

    int i0 = tets[t * 4 + 0];
    int i1 = tets[t * 4 + 1];
    int i2 = tets[t * 4 + 2];
    int i3 = tets[t * 4 + 3];

    int o0 = (base + i0) * 3;
    int o1 = (base + i1) * 3;
    int o2 = (base + i2) * 3;
    int o3 = (base + i3) * 3;

    real_t e1[3] = {x[o1+0] - x[o0+0], x[o1+1] - x[o0+1], x[o1+2] - x[o0+2]};
    real_t e2[3] = {x[o2+0] - x[o0+0], x[o2+1] - x[o0+1], x[o2+2] - x[o0+2]};
    real_t e3[3] = {x[o3+0] - x[o0+0], x[o3+1] - x[o0+1], x[o3+2] - x[o0+2]};

    real_t c1[3], c2[3], c3[3];
    cross3(e2, e3, c1);
    cross3(e3, e1, c2);
    cross3(e1, e2, c3);
    real_t inv6 = R(1.0) / R(6.0);
    real_t vol_t = dot3(e1, c1) * inv6;
    real_t qv = R(0.25) * vol_t;

    real_t g1[3] = {c1[0] * inv6, c1[1] * inv6, c1[2] * inv6};
    real_t g2[3] = {c2[0] * inv6, c2[1] * inv6, c2[2] * inv6};
    real_t g3[3] = {c3[0] * inv6, c3[1] * inv6, c3[2] * inv6};
    real_t g0[3] = {-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])};

    real_t w0 = (has_pins && pin_mask[base + i0] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i0], EPS_SAFE));
    real_t w1 = (has_pins && pin_mask[base + i1] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i1], EPS_SAFE));
    real_t w2 = (has_pins && pin_mask[base + i2] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i2], EPS_SAFE));
    real_t w3 = (has_pins && pin_mask[base + i3] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i3], EPS_SAFE));

    real_t s_tet = R(0.25) * (
        v_val[i0] * w0 * dot3(g0, g0)
      + v_val[i1] * w1 * dot3(g1, g1)
      + v_val[i2] * w2 * dot3(g2, g2)
      + v_val[i3] * w3 * dot3(g3, g3)
    );

    atomic_add_real(anp_vol + base + i0, qv);
    atomic_add_real(anp_vol + base + i1, qv);
    atomic_add_real(anp_vol + base + i2, qv);
    atomic_add_real(anp_vol + base + i3, qv);
    atomic_add_real(anp_denom + base + i0, s_tet);
    atomic_add_real(anp_denom + base + i1, s_tet);
    atomic_add_real(anp_denom + base + i2, s_tet);
    atomic_add_real(anp_denom + base + i3, s_tet);
}

extern "C" __global__ void soft_tet_anp_solve_kernel(
    int B, int V,
    real_t lam_phys, real_t dt_sub, real_t anp_relax,
    const real_t* __restrict__ v0_nodal,
    const real_t* __restrict__ anp_vol,
    const real_t* __restrict__ anp_denom,
    real_t* __restrict__ lam_anp,
    real_t* __restrict__ anp_pinc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int vi = idx - (idx / V) * V;
    real_t v0 = r_max(v0_nodal[vi], R(1e-18));
    real_t J_bar = anp_vol[idx] / v0;
    real_t C_i = J_bar - R(1.0);
    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t alpha_t = R(1.0) / r_max(lam_phys * v0 * dt2, R(1e-24));
    real_t ad = anp_denom[idx];
    real_t denom = (ad / (v0 * v0)) + alpha_t;
    real_t l_prev = lam_anp[idx];
    real_t d_lam = R(0.0);
    if (r_isfinite(denom) && denom > R(1e-30) && ad > R(1e-30)) {
        d_lam = anp_relax * (-(C_i + alpha_t * l_prev)) / denom;
        if (!r_isfinite(d_lam)) d_lam = R(0.0);
    }
    lam_anp[idx] = l_prev + d_lam;
    anp_pinc[idx] = d_lam / v0;
}

extern "C" __global__ void soft_tet_anp_scatter_kernel(
    int B, int V, int T,
    int has_pins,
    const int* __restrict__ tets,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ anp_pinc,
    const real_t* __restrict__ x,
    real_t* __restrict__ dx_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * T) return;
    int e = tid / T;
    int t = tid - e * T;
    int base = e * V;

    int i0 = tets[t * 4 + 0];
    int i1 = tets[t * 4 + 1];
    int i2 = tets[t * 4 + 2];
    int i3 = tets[t * 4 + 3];

    real_t p_avg = R(0.25) * (
        anp_pinc[base + i0]
      + anp_pinc[base + i1]
      + anp_pinc[base + i2]
      + anp_pinc[base + i3]
    );
    if (!r_isfinite(p_avg) || r_abs(p_avg) <= R(1e-30)) return;

    int o0 = (base + i0) * 3;
    int o1 = (base + i1) * 3;
    int o2 = (base + i2) * 3;
    int o3 = (base + i3) * 3;

    real_t e1[3] = {x[o1+0] - x[o0+0], x[o1+1] - x[o0+1], x[o1+2] - x[o0+2]};
    real_t e2[3] = {x[o2+0] - x[o0+0], x[o2+1] - x[o0+1], x[o2+2] - x[o0+2]};
    real_t e3[3] = {x[o3+0] - x[o0+0], x[o3+1] - x[o0+1], x[o3+2] - x[o0+2]};

    real_t c1[3], c2[3], c3[3];
    cross3(e2, e3, c1);
    cross3(e3, e1, c2);
    cross3(e1, e2, c3);
    real_t inv6 = R(1.0) / R(6.0);
    real_t g1[3] = {c1[0] * inv6, c1[1] * inv6, c1[2] * inv6};
    real_t g2[3] = {c2[0] * inv6, c2[1] * inv6, c2[2] * inv6};
    real_t g3[3] = {c3[0] * inv6, c3[1] * inv6, c3[2] * inv6};
    real_t g0[3] = {-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])};

    real_t w0 = (has_pins && pin_mask[base + i0] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i0], EPS_SAFE));
    real_t w1 = (has_pins && pin_mask[base + i1] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i1], EPS_SAFE));
    real_t w2 = (has_pins && pin_mask[base + i2] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i2], EPS_SAFE));
    real_t w3 = (has_pins && pin_mask[base + i3] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i3], EPS_SAFE));

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (w0 > R(0.0)) atomic_add_real(dx_out + o0 + r, w0 * p_avg * g0[r]);
        if (w1 > R(0.0)) atomic_add_real(dx_out + o1 + r, w1 * p_avg * g1[r]);
        if (w2 > R(0.0)) atomic_add_real(dx_out + o2 + r, w2 * p_avg * g2[r]);
        if (w3 > R(0.0)) atomic_add_real(dx_out + o3 + r, w3 * p_avg * g3[r]);
    }
}

extern "C" __global__ void soft_tet_xpbd_finalize_kernel(
    int B, int V,
    real_t dt_sub, real_t max_speed,
    int has_pins,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        x[off + 0] = pin_pos[off + 0];
        x[off + 1] = pin_pos[off + 1];
        x[off + 2] = pin_pos[off + 2];
        v[off + 0] = R(0.0);
        v[off + 1] = R(0.0);
        v[off + 2] = R(0.0);
        return;
    }
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t vx = (x[off + 0] - x_prev[off + 0]) * inv_dt;
    real_t vy = (x[off + 1] - x_prev[off + 1]) * inv_dt;
    real_t vz = (x[off + 2] - x_prev[off + 2]) * inv_dt;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

extern "C" __global__ void soft_tet_kelvin_damping_kernel(
    int B, int V, int T,
    real_t mu, real_t lam_phys, real_t lam_snh,
    real_t kelvin_beta, real_t dt_sub,
    int has_pins,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    real_t* __restrict__ dv_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * T || kelvin_beta <= R(0.0)) return;
    int e = tid / T;
    int t = tid - e * T;

    int i0 = tets[t * 4 + 0];
    int i1 = tets[t * 4 + 1];
    int i2 = tets[t * 4 + 2];
    int i3 = tets[t * 4 + 3];
    int base = e * V;

    const real_t* x0 = x + (base + i0) * 3;
    const real_t* x1 = x + (base + i1) * 3;
    const real_t* x2 = x + (base + i2) * 3;
    const real_t* x3 = x + (base + i3) * 3;
    const real_t* v0 = v + (base + i0) * 3;
    const real_t* v1 = v + (base + i1) * 3;
    const real_t* v2 = v + (base + i2) * 3;
    const real_t* v3 = v + (base + i3) * 3;

    real_t Ds[9], dDs[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        Ds[r * 3 + 0] = x1[r] - x0[r];
        Ds[r * 3 + 1] = x2[r] - x0[r];
        Ds[r * 3 + 2] = x3[r] - x0[r];
        dDs[r * 3 + 0] = v1[r] - v0[r];
        dDs[r * 3 + 1] = v2[r] - v0[r];
        dDs[r * 3 + 2] = v3[r] - v0[r];
    }

    const real_t* Bmt = Bm + t * 9;
    real_t F[9], Fdot[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                         + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                         + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            Fdot[r * 3 + c] = dDs[r * 3 + 0] * Bmt[0 * 3 + c]
                            + dDs[r * 3 + 1] * Bmt[1 * 3 + c]
                            + dDs[r * 3 + 2] * Bmt[2 * 3 + c];
        }
    }

    real_t vol = V0[t];
    real_t bm_n2 = R(0.0);
    #pragma unroll
    for (int k = 0; k < 9; ++k) bm_n2 += Bmt[k] * Bmt[k];
    real_t m_min = r_min(r_min(m_v[i0], m_v[i1]), r_min(m_v[i2], m_v[i3]));
    real_t k_est = vol * (lam_snh + R(2.0) * mu) * r_max(bm_n2, R(1e-12));
    real_t beta_cap = R(0.025) * m_min / r_max(dt_sub * k_est, R(1e-12));
    real_t beta_eff = r_min(kelvin_beta, beta_cap);

    real_t Edot[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a = F[0 * 3 + r] * Fdot[0 * 3 + c]
                     + F[1 * 3 + r] * Fdot[1 * 3 + c]
                     + F[2 * 3 + r] * Fdot[2 * 3 + c];
            real_t b = Fdot[0 * 3 + r] * F[0 * 3 + c]
                     + Fdot[1 * 3 + r] * F[1 * 3 + c]
                     + Fdot[2 * 3 + r] * F[2 * 3 + c];
            Edot[r * 3 + c] = R(0.5) * (a + b);
        }
    }
    real_t tr_ed = Edot[0] + Edot[4] + Edot[8];
    real_t mu_d = beta_eff * mu;
    real_t lam_d = beta_eff * lam_phys;
    real_t Sd[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) Sd[k] = R(2.0) * mu_d * Edot[k];
    Sd[0] += lam_d * tr_ed;
    Sd[4] += lam_d * tr_ed;
    Sd[8] += lam_d * tr_ed;

    real_t Pd[9];
    cont_mat3_mul(F, Sd, Pd);

    real_t f1_v[3], f2_v[3], f3_v[3], f0_v[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        f1_v[r] = -vol * (Pd[r * 3 + 0] * Bmt[0 * 3 + 0] + Pd[r * 3 + 1] * Bmt[0 * 3 + 1] + Pd[r * 3 + 2] * Bmt[0 * 3 + 2]);
        f2_v[r] = -vol * (Pd[r * 3 + 0] * Bmt[1 * 3 + 0] + Pd[r * 3 + 1] * Bmt[1 * 3 + 1] + Pd[r * 3 + 2] * Bmt[1 * 3 + 2]);
        f3_v[r] = -vol * (Pd[r * 3 + 0] * Bmt[2 * 3 + 0] + Pd[r * 3 + 1] * Bmt[2 * 3 + 1] + Pd[r * 3 + 2] * Bmt[2 * 3 + 2]);
        f0_v[r] = -(f1_v[r] + f2_v[r] + f3_v[r]);
    }

    real_t inv_m0 = (has_pins && pin_mask[base + i0] != 0) ? R(0.0) : (dt_sub / r_max(m_v[i0], EPS_SAFE));
    real_t inv_m1 = (has_pins && pin_mask[base + i1] != 0) ? R(0.0) : (dt_sub / r_max(m_v[i1], EPS_SAFE));
    real_t inv_m2 = (has_pins && pin_mask[base + i2] != 0) ? R(0.0) : (dt_sub / r_max(m_v[i2], EPS_SAFE));
    real_t inv_m3 = (has_pins && pin_mask[base + i3] != 0) ? R(0.0) : (dt_sub / r_max(m_v[i3], EPS_SAFE));
    int idx0 = (base + i0) * 3;
    int idx1 = (base + i1) * 3;
    int idx2 = (base + i2) * 3;
    int idx3 = (base + i3) * 3;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (inv_m0 > R(0.0)) atomic_add_real(dv_out + idx0 + r, inv_m0 * f0_v[r]);
        if (inv_m1 > R(0.0)) atomic_add_real(dv_out + idx1 + r, inv_m1 * f1_v[r]);
        if (inv_m2 > R(0.0)) atomic_add_real(dv_out + idx2 + r, inv_m2 * f2_v[r]);
        if (inv_m3 > R(0.0)) atomic_add_real(dv_out + idx3 + r, inv_m3 * f3_v[r]);
    }
}

__device__ __forceinline__ bool _vbd_solve_sym3x3(
    real_t a00, real_t a01, real_t a02,
    real_t a11, real_t a12, real_t a22,
    const real_t g[3], real_t dx[3]
) {
    real_t d0 = a00;
    if (!(d0 > EPS_PIVOT) || !r_isfinite(d0)) return false;
    real_t l10 = a01 / d0;
    real_t l20 = a02 / d0;
    real_t d1 = a11 - l10 * a01;
    if (!(d1 > EPS_PIVOT) || !r_isfinite(d1)) return false;
    real_t l21 = (a12 - l20 * a01) / d1;
    real_t d2 = a22 - l20 * a02 - l21 * l21 * d1;
    if (!(d2 > EPS_PIVOT) || !r_isfinite(d2)) return false;
    real_t y0 = -g[0];
    real_t y1 = -g[1] - l10 * y0;
    real_t y2 = -g[2] - l20 * y0 - l21 * y1;
    real_t z2 = y2 / d2;
    real_t z1 = y1 / d1 - l21 * z2;
    real_t z0 = y0 / d0 - l10 * z1 - l20 * z2;
    if (!r_isfinite(z0) || !r_isfinite(z1) || !r_isfinite(z2)) return false;
    dx[0] = z0; dx[1] = z1; dx[2] = z2;
    return true;
}

__device__ __forceinline__ size_t _vbd_smem_align8(size_t off) {
    return (off + 7u) & ~((size_t)7u);
}

__device__ __forceinline__ void soft_tet_vbd_predict_one_vertex(
    int has_pins, int has_ext_f, int has_cheb,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t damp, real_t max_speed,
    real_t m_vi, uint8_t pin_flag,
    const real_t* pin_pos_vo,
    const real_t* ext_f_vo,
    real_t* x_prev_vo,
    real_t* x_tilde_vo,
    real_t* x_cheb_prev_vo,
    real_t* x_vo,
    real_t* v_vo
) {
    if (has_pins && pin_flag != 0) {
        real_t px = pin_pos_vo[0], py = pin_pos_vo[1], pz = pin_pos_vo[2];
        x_prev_vo[0] = px; x_prev_vo[1] = py; x_prev_vo[2] = pz;
        x_tilde_vo[0] = px; x_tilde_vo[1] = py; x_tilde_vo[2] = pz;
        if (has_cheb && x_cheb_prev_vo != nullptr) {
            x_cheb_prev_vo[0] = px; x_cheb_prev_vo[1] = py; x_cheb_prev_vo[2] = pz;
        }
        x_vo[0] = px; x_vo[1] = py; x_vo[2] = pz;
        v_vo[0] = R(0.0); v_vo[1] = R(0.0); v_vo[2] = R(0.0);
        return;
    }

    real_t x0 = x_vo[0], y0 = x_vo[1], z0 = x_vo[2];
    x_prev_vo[0] = x0; x_prev_vo[1] = y0; x_prev_vo[2] = z0;

    real_t m = r_max(m_vi, EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t fx = m * gx + (has_ext_f ? ext_f_vo[0] : R(0.0));
    real_t fy = m * gy + (has_ext_f ? ext_f_vo[1] : R(0.0));
    real_t fz = m * gz + (has_ext_f ? ext_f_vo[2] : R(0.0));

    real_t vx = (v_vo[0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v_vo[1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v_vo[2] + dt_sub * fz * inv_m) * damp;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    real_t tx = x0 + dt_sub * vx;
    real_t ty = y0 + dt_sub * vy;
    real_t tz = z0 + dt_sub * vz;
    x_tilde_vo[0] = tx; x_tilde_vo[1] = ty; x_tilde_vo[2] = tz;
    x_vo[0] = tx; x_vo[1] = ty; x_vo[2] = tz;
    if (has_cheb && x_cheb_prev_vo != nullptr) {
        x_cheb_prev_vo[0] = tx; x_cheb_prev_vo[1] = ty; x_cheb_prev_vo[2] = tz;
    }
}

__device__ __forceinline__ void soft_tet_vbd_solve_one_vertex(
    int vi,
    real_t m_vi,
    const real_t* yi_vo,
    const real_t* xpi_vo,
    real_t mu, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    const int* __restrict__ v2t_ptr,
    const int* __restrict__ v2t_tet,
    const int* __restrict__ v2t_loc,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ xp_env,
    real_t* x_env
) {
    int off = vi * 3;
    real_t xi[3] = {x_env[off + 0], x_env[off + 1], x_env[off + 2]};
    real_t yi[3] = {yi_vo[0], yi_vo[1], yi_vo[2]};
    real_t xpi[3] = {xpi_vo[0], xpi_vo[1], xpi_vo[2]};

    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_h2 = inv_dt * inv_dt;
    real_t w_m = r_max(m_vi, EPS_SAFE) * inv_h2;

    real_t g[3] = {w_m * (xi[0] - yi[0]), w_m * (xi[1] - yi[1]), w_m * (xi[2] - yi[2])};
    real_t H00 = w_m, H01 = R(0.0), H02 = R(0.0);
    real_t H11 = w_m, H12 = R(0.0), H22 = w_m;

    real_t kd_inv_dt = (kelvin_beta > R(0.0)) ? (kelvin_beta * inv_dt) : R(0.0);
    real_t h_scale = R(1.0) + kd_inv_dt;

    int ps = v2t_ptr[vi];
    int pe = v2t_ptr[vi + 1];
    for (int idx_e = ps; idx_e < pe; ++idx_e) {
        int t = v2t_tet[idx_e];
        int loc = v2t_loc[idx_e];
        int i0 = tets[t * 4 + 0];
        int i1 = tets[t * 4 + 1];
        int i2 = tets[t * 4 + 2];
        int i3 = tets[t * 4 + 3];
        const real_t* x0 = x_env + i0 * 3;
        const real_t* x1 = x_env + i1 * 3;
        const real_t* x2 = x_env + i2 * 3;
        const real_t* x3 = x_env + i3 * 3;

        real_t Ds[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            Ds[r * 3 + 0] = x1[r] - x0[r];
            Ds[r * 3 + 1] = x2[r] - x0[r];
            Ds[r * 3 + 2] = x3[r] - x0[r];
        }
        const real_t* Bmt = Bm + t * 9;
        real_t F[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                             + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                             + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            }
        }
        real_t f0[3] = {F[0], F[3], F[6]};
        real_t f1[3] = {F[1], F[4], F[7]};
        real_t f2[3] = {F[2], F[5], F[8]};
        real_t c0[3], c1[3], c2[3];
        cross3(f1, f2, c0);
        cross3(f2, f0, c1);
        cross3(f0, f1, c2);
        real_t J = dot3(f0, c0);
        real_t jc = lam_snh * (J - alpha_snh);

        real_t gk[3];
        if (loc == 0) {
            gk[0] = -(Bmt[0] + Bmt[3] + Bmt[6]);
            gk[1] = -(Bmt[1] + Bmt[4] + Bmt[7]);
            gk[2] = -(Bmt[2] + Bmt[5] + Bmt[8]);
        } else {
            int rb = (loc - 1) * 3;
            gk[0] = Bmt[rb + 0];
            gk[1] = Bmt[rb + 1];
            gk[2] = Bmt[rb + 2];
        }

        real_t vol = V0[t];
        real_t ck[3] = {
            c0[0] * gk[0] + c1[0] * gk[1] + c2[0] * gk[2],
            c0[1] * gk[0] + c1[1] * gk[1] + c2[1] * gk[2],
            c0[2] * gk[0] + c1[2] * gk[1] + c2[2] * gk[2],
        };
        real_t Fgk[3] = {
            F[0] * gk[0] + F[1] * gk[1] + F[2] * gk[2],
            F[3] * gk[0] + F[4] * gk[1] + F[5] * gk[2],
            F[6] * gk[0] + F[7] * gk[1] + F[8] * gk[2],
        };
        g[0] += vol * (mu * Fgk[0] + jc * ck[0]);
        g[1] += vol * (mu * Fgk[1] + jc * ck[1]);
        g[2] += vol * (mu * Fgk[2] + jc * ck[2]);

        if (kd_inv_dt > R(0.0)) {
            const real_t* xp0 = xp_env + i0 * 3;
            const real_t* xp1 = xp_env + i1 * 3;
            const real_t* xp2 = xp_env + i2 * 3;
            const real_t* xp3 = xp_env + i3 * 3;
            real_t Dsp[9], Fp[9];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                Dsp[r * 3 + 0] = xp1[r] - xp0[r];
                Dsp[r * 3 + 1] = xp2[r] - xp0[r];
                Dsp[r * 3 + 2] = xp3[r] - xp0[r];
            }
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    Fp[r * 3 + c] = Dsp[r * 3 + 0] * Bmt[0 * 3 + c]
                                  + Dsp[r * 3 + 1] * Bmt[1 * 3 + c]
                                  + Dsp[r * 3 + 2] * Bmt[2 * 3 + c];
                }
            }
            real_t fp0[3] = {Fp[0], Fp[3], Fp[6]};
            real_t fp1[3] = {Fp[1], Fp[4], Fp[7]};
            real_t fp2[3] = {Fp[2], Fp[5], Fp[8]};
            real_t cp0[3];
            cross3(fp1, fp2, cp0);
            real_t Jp = dot3(fp0, cp0);
            real_t Fpgk[3] = {
                Fp[0] * gk[0] + Fp[1] * gk[1] + Fp[2] * gk[2],
                Fp[3] * gk[0] + Fp[4] * gk[1] + Fp[5] * gk[2],
                Fp[6] * gk[0] + Fp[7] * gk[1] + Fp[8] * gk[2],
            };
            real_t kd_w = vol * kd_inv_dt;
            real_t dJ_d = lam_snh * (J - Jp);
            g[0] += kd_w * (mu * (Fgk[0] - Fpgk[0]) + dJ_d * ck[0]);
            g[1] += kd_w * (mu * (Fgk[1] - Fpgk[1]) + dJ_d * ck[1]);
            g[2] += kd_w * (mu * (Fgk[2] - Fpgk[2]) + dJ_d * ck[2]);
        }

        real_t gk2 = dot3(gk, gk);
        real_t ed = vol * h_scale * mu * gk2;
        real_t lv = vol * h_scale * lam_snh;
        H00 += ed + lv * ck[0] * ck[0];
        H11 += ed + lv * ck[1] * ck[1];
        H22 += ed + lv * ck[2] * ck[2];
        H01 += lv * ck[0] * ck[1];
        H02 += lv * ck[0] * ck[2];
        H12 += lv * ck[1] * ck[2];
    }

    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    bool in_contact = (hit.phi < vertex_radius) && (sdf_k > R(0.0));
    if (in_contact) {
        real_t d = vertex_radius - hit.phi;
        real_t* n = hit.normal;
        real_t kc = sdf_k;
        g[0] -= kc * d * n[0];
        g[1] -= kc * d * n[1];
        g[2] -= kc * d * n[2];

        real_t u[3] = {xi[0] - xpi[0], xi[1] - xpi[1], xi[2] - xpi[2]};
        real_t un = dot3(u, n);
        real_t kd_c = (sdf_c > R(0.0)) ? (sdf_c * inv_dt) : R(0.0);
        if (kd_c > R(0.0)) {
            g[0] += kd_c * un * n[0];
            g[1] += kd_c * un * n[1];
            g[2] += kd_c * un * n[2];
        }
        real_t hn = kc + kd_c;
        H00 += hn * n[0] * n[0];
        H11 += hn * n[1] * n[1];
        H22 += hn * n[2] * n[2];
        H01 += hn * n[0] * n[1];
        H02 += hn * n[0] * n[2];
        H12 += hn * n[1] * n[2];

        if (sdf_mu > R(0.0)) {
            real_t uT[3] = {u[0] - un * n[0], u[1] - un * n[1], u[2] - un * n[2]};
            real_t s2 = dot3(uT, uT);
            real_t eps_v = dt_sub * R(1e-3);
            real_t eps2 = eps_v * eps_v;
            real_t denom2 = s2 + eps2;
            real_t denom = r_sqrt(denom2);
            real_t kf = (sdf_mu * kc * d) / denom;
            real_t kf_tan = (kf * R(0.999)) / denom2;
            g[0] += kf * uT[0];
            g[1] += kf * uT[1];
            g[2] += kf * uT[2];
            H00 += kf * (R(1.0) - n[0] * n[0]) - kf_tan * uT[0] * uT[0];
            H11 += kf * (R(1.0) - n[1] * n[1]) - kf_tan * uT[1] * uT[1];
            H22 += kf * (R(1.0) - n[2] * n[2]) - kf_tan * uT[2] * uT[2];
            H01 -= kf * n[0] * n[1] + kf_tan * uT[0] * uT[1];
            H02 -= kf * n[0] * n[2] + kf_tan * uT[0] * uT[2];
            H12 -= kf * n[1] * n[2] + kf_tan * uT[1] * uT[2];
        }
    }

    real_t dx[3];
    if (_vbd_solve_sym3x3(H00, H01, H02, H11, H12, H22, g, dx)) {
        x_env[off + 0] = xi[0] + dx[0];
        x_env[off + 1] = xi[1] + dx[1];
        x_env[off + 2] = xi[2] + dx[2];
    }
}

__device__ __forceinline__ void soft_tet_vbd_cheb_one_vertex(
    real_t omega, real_t vertex_radius, real_t sdf_k,
    const real_t* __restrict__ sdf_buf,
    const real_t* xk_vo,
    real_t* xkm1_vo,
    real_t* x_vo
) {
    real_t gx = x_vo[0], gy = x_vo[1], gz = x_vo[2];
    real_t xk0 = xk_vo[0], xk1 = xk_vo[1], xk2 = xk_vo[2];
    real_t km0 = xkm1_vo[0], km1 = xkm1_vo[1], km2 = xkm1_vo[2];
    if (sdf_k > R(0.0)) {
        SdfHit hit = sdf_world_query(gx, gy, gz, sdf_buf);
        if (hit.phi < vertex_radius) {
            xkm1_vo[0] = gx; xkm1_vo[1] = gy; xkm1_vo[2] = gz;
            return;
        }
    }
    xkm1_vo[0] = xk0; xkm1_vo[1] = xk1; xkm1_vo[2] = xk2;
    x_vo[0] = km0 + omega * (gx - km0);
    x_vo[1] = km1 + omega * (gy - km1);
    x_vo[2] = km2 + omega * (gz - km2);
}

__device__ __forceinline__ void soft_tet_vbd_finalize_one_vertex(
    int has_pins, uint8_t pin_flag,
    real_t inv_dt, real_t max_speed,
    const real_t* pin_pos_vo,
    const real_t* x_prev_vo,
    real_t* x_vo,
    real_t* v_vo
) {
    if (has_pins && pin_flag != 0) {
        x_vo[0] = pin_pos_vo[0];
        x_vo[1] = pin_pos_vo[1];
        x_vo[2] = pin_pos_vo[2];
        v_vo[0] = R(0.0);
        v_vo[1] = R(0.0);
        v_vo[2] = R(0.0);
        return;
    }
    real_t vx = (x_vo[0] - x_prev_vo[0]) * inv_dt;
    real_t vy = (x_vo[1] - x_prev_vo[1]) * inv_dt;
    real_t vz = (x_vo[2] - x_prev_vo[2]) * inv_dt;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v_vo[0] = vx; v_vo[1] = vy; v_vo[2] = vz;
}

extern "C" __global__ void soft_tet_vbd_predict_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    real_t* __restrict__ x_prev,
    real_t* __restrict__ x_tilde,
    real_t* __restrict__ x_cheb_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    int vi = idx - (idx / V) * V;
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    uint8_t pf = has_pins ? pin_mask[idx] : 0;
    soft_tet_vbd_predict_one_vertex(
        has_pins, has_ext_f, (x_cheb_prev != nullptr) ? 1 : 0,
        dt_sub, gx, gy, gz, damp, max_speed,
        m_v[vi], pf,
        has_pins ? (pin_pos + off) : nullptr,
        has_ext_f ? (ext_f + off) : nullptr,
        x_prev + off, x_tilde + off,
        (x_cheb_prev != nullptr) ? (x_cheb_prev + off) : nullptr,
        x + off, v + off
    );
}

extern "C" __global__ void soft_tet_vbd_color_kernel(
    int B, int V, int color_start, int color_count,
    real_t mu, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    int has_pins,
    const int* __restrict__ color_ids,
    const int* __restrict__ v2t_ptr,
    const int* __restrict__ v2t_tet,
    const int* __restrict__ v2t_loc,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_prev,
    const real_t* __restrict__ x_tilde,
    real_t* __restrict__ x
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * color_count) return;
    int e = tid / color_count;
    int li = tid - e * color_count;
    int vi = color_ids[color_start + li];
    int base = e * V;
    if (has_pins && pin_mask[base + vi] != 0) return;

    int off = (base + vi) * 3;
    soft_tet_vbd_solve_one_vertex(
        vi, m_v[vi], x_tilde + off, x_prev + off,
        mu, lam_snh, alpha_snh, kelvin_beta, dt_sub,
        sdf_k, sdf_c, sdf_mu, vertex_radius,
        v2t_ptr, v2t_tet, v2t_loc, tets, Bm, V0, sdf_buf,
        x_prev + base * 3, x + base * 3
    );
}

extern "C" __global__ void soft_tet_vbd_cheb_kernel(
    int B, int V, real_t omega, real_t vertex_radius, real_t sdf_k,
    int has_pins,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_k,
    real_t* __restrict__ x_km1,
    real_t* __restrict__ x
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) return;
    soft_tet_vbd_cheb_one_vertex(
        omega, vertex_radius, sdf_k, sdf_buf,
        x_k + off, x_km1 + off, x + off
    );
}

extern "C" __global__ void soft_tet_vbd_fused_mega_kernel(
    int B, int V, int n_colors,
    int n_sub, int vbd_iters,
    int has_pins, int has_ext_f, int use_cheb,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    real_t mu, real_t lam_snh, real_t alpha_snh, real_t kelvin_beta,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    double vbd_cheb_rho,
    const int* __restrict__ v_color_offsets,
    const int* __restrict__ v_color_ids,
    const int* __restrict__ v2t_ptr,
    const int* __restrict__ v2t_tet,
    const int* __restrict__ v2t_loc,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x_prev_glb,
    real_t* __restrict__ x_tilde_glb,
    real_t* __restrict__ x_cheb_glb,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int e = blockIdx.x;
    if (e >= B) return;
    int tid = threadIdx.x;
    int bd = blockDim.x;

    extern __shared__ unsigned char smem_raw[];
    size_t off_b = 0;
    real_t* s_x = (real_t*)(smem_raw + off_b);      off_b = _vbd_smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    real_t* s_xp = (real_t*)(smem_raw + off_b);     off_b = _vbd_smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    real_t* s_xtilde = (real_t*)(smem_raw + off_b); off_b = _vbd_smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    real_t* s_v = (real_t*)(smem_raw + off_b);      off_b = _vbd_smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    real_t* s_mv = (real_t*)(smem_raw + off_b);     off_b = _vbd_smem_align8(off_b + (size_t)V * sizeof(real_t));
    real_t* s_xk = nullptr;
    real_t* s_xkm1 = nullptr;
    if (use_cheb) {
        s_xk = (real_t*)(smem_raw + off_b);   off_b = _vbd_smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
        s_xkm1 = (real_t*)(smem_raw + off_b); off_b = _vbd_smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    }
    uint8_t* s_pin_mask = nullptr;
    if (has_pins) {
        s_pin_mask = (uint8_t*)(smem_raw + off_b); off_b = _vbd_smem_align8(off_b + (size_t)V);
    }

    int base_v = e * V;
    int base_v3 = base_v * 3;
    real_t* x_env = x + base_v3;
    real_t* v_env = v + base_v3;
    real_t* xp_glb_env = x_prev_glb + base_v3;
    real_t* xtilde_glb_env = x_tilde_glb + base_v3;
    real_t* xcheb_glb_env = (use_cheb && x_cheb_glb != nullptr) ? (x_cheb_glb + base_v3) : nullptr;
    const real_t* pin_pos_env = has_pins ? (pin_pos + base_v3) : nullptr;
    const real_t* ext_f_env = has_ext_f ? (ext_f + base_v3) : nullptr;

    for (int i = tid; i < 3 * V; i += bd) {
        s_x[i] = x_env[i];
        s_v[i] = v_env[i];
    }
    for (int i = tid; i < V; i += bd) {
        s_mv[i] = m_v[i];
        if (has_pins) s_pin_mask[i] = pin_mask[base_v + i];
    }
    __syncthreads();

    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    double rho2_d = __dmul_rn(vbd_cheb_rho, vbd_cheb_rho);

    for (int sub = 0; sub < n_sub; ++sub) {
        for (int vi = tid; vi < V; vi += bd) {
            int vo = vi * 3;
            uint8_t pf = has_pins ? s_pin_mask[vi] : 0;
            soft_tet_vbd_predict_one_vertex(
                has_pins, has_ext_f, use_cheb,
                dt_sub, gx, gy, gz, damp, max_speed,
                s_mv[vi], pf,
                has_pins ? (pin_pos_env + vo) : nullptr,
                has_ext_f ? (ext_f_env + vo) : nullptr,
                s_xp + vo, s_xtilde + vo,
                use_cheb ? (s_xkm1 + vo) : nullptr,
                s_x + vo, s_v + vo
            );
        }
        __syncthreads();

        double omega_d = 1.0;
        for (int it = 0; it < vbd_iters; ++it) {
            real_t omega_cheb = R(1.0);
            if (use_cheb) {
                if (it == 0) omega_d = 1.0;
                else if (it == 1) omega_d = __ddiv_rn(2.0, __dsub_rn(2.0, rho2_d));
                else omega_d = __ddiv_rn(4.0, __dsub_rn(4.0, __dmul_rn(rho2_d, omega_d)));
                omega_cheb = (real_t)omega_d;
                if (it > 0) {
                    for (int i = tid; i < 3 * V; i += bd) s_xk[i] = s_x[i];
                    __syncthreads();
                }
            }

            for (int c = 0; c < n_colors; ++c) {
                int c0 = v_color_offsets[c];
                int c1 = v_color_offsets[c + 1];
                for (int idx = c0 + tid; idx < c1; idx += bd) {
                    int vi = v_color_ids[idx];
                    if (has_pins && s_pin_mask[vi] != 0) continue;
                    int vo = vi * 3;
                    soft_tet_vbd_solve_one_vertex(
                        vi, s_mv[vi], s_xtilde + vo, s_xp + vo,
                        mu, lam_snh, alpha_snh, kelvin_beta, dt_sub,
                        sdf_k, sdf_c, sdf_mu, vertex_radius,
                        v2t_ptr, v2t_tet, v2t_loc, tets, Bm, V0, sdf_buf,
                        s_xp, s_x
                    );
                }
                __syncthreads();
            }

            if (use_cheb && it > 0) {
                for (int vi = tid; vi < V; vi += bd) {
                    if (has_pins && s_pin_mask[vi] != 0) continue;
                    int vo = vi * 3;
                    soft_tet_vbd_cheb_one_vertex(
                        omega_cheb, vertex_radius, sdf_k, sdf_buf,
                        s_xk + vo, s_xkm1 + vo, s_x + vo
                    );
                }
                __syncthreads();
            }
        }

        for (int vi = tid; vi < V; vi += bd) {
            int vo = vi * 3;
            uint8_t pf = has_pins ? s_pin_mask[vi] : 0;
            soft_tet_vbd_finalize_one_vertex(
                has_pins, pf, inv_dt, max_speed,
                has_pins ? (pin_pos_env + vo) : nullptr,
                s_xp + vo, s_x + vo, s_v + vo
            );
        }
        __syncthreads();
    }

    for (int i = tid; i < 3 * V; i += bd) {
        x_env[i] = s_x[i];
        v_env[i] = s_v[i];
        xp_glb_env[i] = s_xp[i];
        xtilde_glb_env[i] = s_xtilde[i];
        if (xcheb_glb_env != nullptr) {
            xcheb_glb_env[i] = s_xkm1[i];
        }
    }
}

extern "C" __global__ void soft_tet_attachment_kernel(
    int B, int V, int N_b, int N_att_bodies, int N_att,
    int mode, int n_sweeps,
    real_t dt_sub, real_t dt_wrench,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ body_inv_w6x6,
    real_t* __restrict__ bx_cur,
    real_t* __restrict__ bq_cur,
    real_t* __restrict__ bv_cur,
    real_t* __restrict__ lam_att,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ wrench_out,
    real_t* __restrict__ att_wrench_out,
    real_t* __restrict__ soft_tau_ext
) {
    solve_body_attachments_device(
        B, V, N_b, N_att_bodies, N_att, mode, n_sweeps,
        dt_sub, dt_wrench, has_pins, m_v, pin_mask,
        att_body_ids, att_body_offsets, att_vert_ids,
        att_local_offsets, att_compliance, body_m,
        bx_0, bq_0, binvI_0, body_inv_w6x6, bx_cur, bq_cur, bv_cur, lam_att,
        x, v, wrench_out, att_wrench_out, soft_tau_ext
    );
}

// ---------------------------------------------------------------------------
// Block-Per-Env Shared-Memory Fused SoftTet XPBD Mega-Kernel Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ size_t smem_align8(size_t off) {
    return (off + 7u) & ~((size_t)7u);
}

__device__ __noinline__ void fused_env_ang_mom_start(
    int e, int V, int tid,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    int has_ext_f,
    const real_t* __restrict__ s_mv,
    const real_t* __restrict__ ext_f_env,
    const real_t* __restrict__ s_x,
    const real_t* __restrict__ v_env,
    real_t* s_red,
    real_t* s_L_start,
    real_t* s_stau,
    int* s_sdf_hit
) {
    int bd = blockDim.x;
    real_t lx = R(0.0), ly = R(0.0), lz = R(0.0);
    real_t px_sum = R(0.0), py_sum = R(0.0), pz_sum = R(0.0);
    for (int vi = tid; vi < V; vi += bd) {
        int off = vi * 3;
        real_t m = r_max(s_mv[vi], EPS_SAFE);
        real_t px = s_x[off + 0], py = s_x[off + 1], pz = s_x[off + 2];
        real_t fx = m * gx + (has_ext_f ? ext_f_env[off + 0] : R(0.0));
        real_t fy = m * gy + (has_ext_f ? ext_f_env[off + 1] : R(0.0));
        real_t fz = m * gz + (has_ext_f ? ext_f_env[off + 2] : R(0.0));
        real_t qx = m * v_env[off + 0] + dt_sub * fx;
        real_t qy = m * v_env[off + 1] + dt_sub * fy;
        real_t qz = m * v_env[off + 2] + dt_sub * fz;
        px_sum += qx; py_sum += qy; pz_sum += qz;
        lx += py * qz - pz * qy;
        ly += pz * qx - px * qz;
        lz += px * qy - py * qx;
    }
    s_red[0 * bd + tid] = lx;
    s_red[1 * bd + tid] = ly;
    s_red[2 * bd + tid] = lz;
    s_red[3 * bd + tid] = px_sum;
    s_red[4 * bd + tid] = py_sum;
    s_red[5 * bd + tid] = pz_sum;
    __syncthreads();

    for (int s = bd >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_red[k * bd + tid] += s_red[k * bd + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            s_L_start[k] = s_red[k * bd];
            s_stau[k] = R(0.0);
        }
        *s_sdf_hit = 0;
    }
    __syncthreads();
}

__device__ __noinline__ void fused_env_ang_fix(
    int V, int tid,
    const real_t* __restrict__ s_mv,
    const real_t* s_L_start,
    const real_t* s_stau,
    const real_t* __restrict__ s_x,
    real_t* v_env,
    real_t* s_red
) {
    int bd = blockDim.x;
    __shared__ real_t s_xcm[3];
    __shared__ real_t s_dv[3];
    __shared__ real_t s_dL[3];
    __shared__ real_t s_dw[3];
    __shared__ int s_ok;
    __shared__ int s_ok_lin;

    real_t ms = R(0.0), mx = R(0.0), my = R(0.0), mz = R(0.0);
    real_t pxs = R(0.0), pys = R(0.0), pzs = R(0.0);
    real_t lx = R(0.0), ly = R(0.0), lz = R(0.0);
    for (int vi = tid; vi < V; vi += bd) {
        int off = vi * 3;
        real_t m = r_max(s_mv[vi], EPS_SAFE);
        real_t px = s_x[off + 0], py = s_x[off + 1], pz = s_x[off + 2];
        real_t vx = m * v_env[off + 0], vy = m * v_env[off + 1], vz = m * v_env[off + 2];
        ms += m;
        mx += m * px; my += m * py; mz += m * pz;
        pxs += vx; pys += vy; pzs += vz;
        lx += py * vz - pz * vy;
        ly += pz * vx - px * vz;
        lz += px * vy - py * vx;
    }
    s_red[0 * bd + tid] = ms;
    s_red[1 * bd + tid] = mx;
    s_red[2 * bd + tid] = my;
    s_red[3 * bd + tid] = mz;
    s_red[4 * bd + tid] = lx;
    s_red[5 * bd + tid] = ly;
    s_red[6 * bd + tid] = lz;
    s_red[7 * bd + tid] = pxs;
    s_red[8 * bd + tid] = pys;
    s_red[9 * bd + tid] = pzs;
    __syncthreads();

    for (int s = bd >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 10; ++k) s_red[k * bd + tid] += s_red[k * bd + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        real_t m_tot = s_red[0];
        s_ok = 0;
        s_ok_lin = 0;
        if (m_tot > EPS_SAFE) {
            real_t inv_m = R(1.0) / m_tot;
            s_xcm[0] = s_red[1 * bd] * inv_m;
            s_xcm[1] = s_red[2 * bd] * inv_m;
            s_xcm[2] = s_red[3 * bd] * inv_m;
            real_t dP[3] = {
                (s_L_start[3] + s_stau[3]) - s_red[7 * bd],
                (s_L_start[4] + s_stau[4]) - s_red[8 * bd],
                (s_L_start[5] + s_stau[5]) - s_red[9 * bd],
            };
            real_t dp2 = dP[0] * dP[0] + dP[1] * dP[1] + dP[2] * dP[2];
            if (r_isfinite(dp2) && dp2 > R(0.0)) {
                s_dv[0] = dP[0] * inv_m;
                s_dv[1] = dP[1] * inv_m;
                s_dv[2] = dP[2] * inv_m;
                s_ok_lin = 1;
            } else {
                s_dv[0] = R(0.0); s_dv[1] = R(0.0); s_dv[2] = R(0.0);
                dP[0] = R(0.0); dP[1] = R(0.0); dP[2] = R(0.0);
            }
            real_t dL_lin[3];
            cross3(s_xcm, dP, dL_lin);
            s_dL[0] = (s_L_start[0] + s_stau[0]) - (s_red[4 * bd] + dL_lin[0]);
            s_dL[1] = (s_L_start[1] + s_stau[1]) - (s_red[5 * bd] + dL_lin[1]);
            s_dL[2] = (s_L_start[2] + s_stau[2]) - (s_red[6 * bd] + dL_lin[2]);
            real_t dl2 = s_dL[0] * s_dL[0] + s_dL[1] * s_dL[1] + s_dL[2] * s_dL[2];
            if (r_isfinite(dl2) && dl2 > R(0.0)) s_ok = 1;
        }
    }
    __syncthreads();
    if (!s_ok && !s_ok_lin) return;
    if (!s_ok) {
        real_t dv_c[3] = {s_dv[0], s_dv[1], s_dv[2]};
        for (int vi = tid; vi < V; vi += bd) {
            int off = vi * 3;
            v_env[off + 0] += dv_c[0];
            v_env[off + 1] += dv_c[1];
            v_env[off + 2] += dv_c[2];
        }
        return;
    }

    real_t ixx = R(0.0), iyy = R(0.0), izz = R(0.0);
    real_t ixy = R(0.0), ixz = R(0.0), iyz = R(0.0);
    for (int vi = tid; vi < V; vi += bd) {
        int off = vi * 3;
        real_t m = r_max(s_mv[vi], EPS_SAFE);
        real_t rx = s_x[off + 0] - s_xcm[0];
        real_t ry = s_x[off + 1] - s_xcm[1];
        real_t rz = s_x[off + 2] - s_xcm[2];
        real_t r2 = rx * rx + ry * ry + rz * rz;
        ixx += m * (r2 - rx * rx);
        iyy += m * (r2 - ry * ry);
        izz += m * (r2 - rz * rz);
        ixy -= m * rx * ry;
        ixz -= m * rx * rz;
        iyz -= m * ry * rz;
    }
    s_red[0 * bd + tid] = ixx;
    s_red[1 * bd + tid] = iyy;
    s_red[2 * bd + tid] = izz;
    s_red[3 * bd + tid] = ixy;
    s_red[4 * bd + tid] = ixz;
    s_red[5 * bd + tid] = iyz;
    __syncthreads();

    for (int s = bd >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_red[k * bd + tid] += s_red[k * bd + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_ok = 0;
        real_t I00 = s_red[0 * bd], I11 = s_red[1 * bd], I22 = s_red[2 * bd];
        real_t I01 = s_red[3 * bd], I02 = s_red[4 * bd], I12 = s_red[5 * bd];
        real_t tr = I00 + I11 + I22;
        if (tr > EPS_PIVOT && r_isfinite(tr)) {
            real_t inv_tr = R(1.0) / tr;
            real_t reg = R(1e-12);
            real_t I_n[9] = {
                I00 * inv_tr + reg, I01 * inv_tr,       I02 * inv_tr,
                I01 * inv_tr,       I11 * inv_tr + reg, I12 * inv_tr,
                I02 * inv_tr,       I12 * inv_tr,       I22 * inv_tr + reg,
            };
            real_t I_n_inv[9];
            if (cont_inv3x3(I_n, I_n_inv)) {
                s_dw[0] = inv_tr * (I_n_inv[0] * s_dL[0] + I_n_inv[1] * s_dL[1] + I_n_inv[2] * s_dL[2]);
                s_dw[1] = inv_tr * (I_n_inv[3] * s_dL[0] + I_n_inv[4] * s_dL[1] + I_n_inv[5] * s_dL[2]);
                s_dw[2] = inv_tr * (I_n_inv[6] * s_dL[0] + I_n_inv[7] * s_dL[1] + I_n_inv[8] * s_dL[2]);
                if (r_isfinite(s_dw[0]) && r_isfinite(s_dw[1]) && r_isfinite(s_dw[2])) s_ok = 1;
            }
        }
    }
    __syncthreads();
    if (!s_ok) {
        if (s_ok_lin) {
            real_t dv_c[3] = {s_dv[0], s_dv[1], s_dv[2]};
            for (int vi = tid; vi < V; vi += bd) {
                int off = vi * 3;
                v_env[off + 0] += dv_c[0];
                v_env[off + 1] += dv_c[1];
                v_env[off + 2] += dv_c[2];
            }
        }
        return;
    }

    real_t dv_c[3] = {s_dv[0], s_dv[1], s_dv[2]};
    real_t dw[3] = {s_dw[0], s_dw[1], s_dw[2]};
    for (int vi = tid; vi < V; vi += bd) {
        int off = vi * 3;
        real_t r[3] = {s_x[off + 0] - s_xcm[0], s_x[off + 1] - s_xcm[1], s_x[off + 2] - s_xcm[2]};
        real_t dv[3];
        cross3(dw, r, dv);
        v_env[off + 0] += dv_c[0] + dv[0];
        v_env[off + 1] += dv_c[1] + dv[1];
        v_env[off + 2] += dv_c[2] + dv[2];
    }
}

__device__ __noinline__ void fused_env_sdf_and_vertex_contact(
    int e, int V, int N_b, int N_c, int N_box, int tid,
    real_t dt_sub, real_t dt_wrench,
    real_t sdf_mu, real_t vertex_radius,
    real_t body_mu, real_t k_user,
    int has_pins, int has_att, int preserve_ang,
    const real_t* __restrict__ s_mv,
    const uint8_t* __restrict__ s_pin_mask,
    const real_t* __restrict__ pin_pos_env,
    const int* __restrict__ s_vab,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ bx_0_env,
    const real_t* __restrict__ s_bx_cur,
    const real_t* __restrict__ s_bv_cur,
    const real_t* __restrict__ body_r_env,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ cap_a_env,
    const real_t* __restrict__ cap_b_env,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p_env,
    const real_t* __restrict__ box_q_env,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ s_xp,
    real_t* s_x,
    real_t* s_w_out,
    real_t* s_sub_w,
    real_t* s_stau,
    int* s_sdf_hit
) {
    int bd = blockDim.x;
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub / r_max(dt_wrench, R(1e-12));
    bool has_bodies = (N_b > 0 || N_c > 0 || N_box > 0);
    for (int vi = tid; vi < V; vi += bd) {
        int off = vi * 3;
        if (has_pins && s_pin_mask[vi] != 0) {
            s_x[off + 0] = pin_pos_env[off + 0];
            s_x[off + 1] = pin_pos_env[off + 1];
            s_x[off + 2] = pin_pos_env[off + 2];
            continue;
        }
        real_t px[3] = {s_x[off + 0], s_x[off + 1], s_x[off + 2]};
        real_t xp[3] = {s_xp[off + 0], s_xp[off + 1], s_xp[off + 2]};
        real_t m_i = r_max(s_mv[vi], EPS_SAFE);

        if (has_bodies) {
            int att_b = has_att ? s_vab[vi] : -1;
            real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
            real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};

            for (int b = 0; b < N_b; ++b) {
                if (b == att_b) continue;
                real_t rb = body_r_env[b];
                if (rb <= R(0.0)) continue;
                const real_t* bx = s_bx_cur + b * 3;
                const real_t* bx0 = bx_0_env + b * 3;
                const real_t* bv = s_bv_cur + b * 6;
                real_t mb = body_m_env[b];
                real_t dx_h[3], pc[3];
                if (eval_xpbd_rigid_contact_disp(
                        px, xp, m_i, vertex_radius,
                        bx, bv, bv + 3, bx, rb, mb,
                        dt_sub, body_mu, k_user, dx_h, pc)) {
                    px[0] += dx_h[0]; px[1] += dx_h[1]; px[2] += dx_h[2];
                    real_t F_b[3] = {
                        -dx_h[0] * m_i * inv_dt_scale,
                        -dx_h[1] * m_i * inv_dt_scale,
                        -dx_h[2] * m_i * inv_dt_scale,
                    };
                    real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                    real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                    real_t tau0[3], tauc[3];
                    cross3(r0, F_b, tau0);
                    cross3(rc_lev, F_b, tauc);
                    real_t* wdst = s_w_out + b * 6;
                    atomic_add_real(wdst + 0, F_b[0]); atomic_add_real(wdst + 1, F_b[1]); atomic_add_real(wdst + 2, F_b[2]);
                    atomic_add_real(wdst + 3, tau0[0]); atomic_add_real(wdst + 4, tau0[1]); atomic_add_real(wdst + 5, tau0[2]);
                    real_t* sw = s_sub_w + b * 6;
                    atomic_add_real(sw + 0, F_b[0]); atomic_add_real(sw + 1, F_b[1]); atomic_add_real(sw + 2, F_b[2]);
                    atomic_add_real(sw + 3, tauc[0]); atomic_add_real(sw + 4, tauc[1]); atomic_add_real(sw + 5, tauc[2]);
                    if (preserve_ang) {
                        real_t J_v[3] = {dx_h[0] * m_i * inv_dt_sub, dx_h[1] * m_i * inv_dt_sub, dx_h[2] * m_i * inv_dt_sub};
                        real_t st[3]; cross3(pc, J_v, st);
                        stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
                        simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
                    }
                }
            }

            for (int c = 0; c < N_c; ++c) {
                int owner = cap_owner[c];
                if (owner < 0 || owner >= N_b || owner == att_b) continue;
                real_t rc = cap_r[c];
                if (rc <= R(0.0)) continue;
                const real_t* ca = cap_a_env + c * 3;
                const real_t* cb = cap_b_env + c * 3;
                real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                real_t ap[3] = {px[0] - ca[0], px[1] - ca[1], px[2] - ca[2]};
                real_t ab2 = dot3(ab, ab);
                real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};
                const real_t* bx = s_bx_cur + owner * 3;
                const real_t* bx0 = bx_0_env + owner * 3;
                const real_t* bv = s_bv_cur + owner * 6;
                real_t mb = body_m_env[owner];
                real_t dx_h[3], pc[3];
                if (eval_xpbd_rigid_contact_disp(
                        px, xp, m_i, vertex_radius,
                        bx, bv, bv + 3, closest, rc, mb,
                        dt_sub, body_mu, k_user, dx_h, pc)) {
                    px[0] += dx_h[0]; px[1] += dx_h[1]; px[2] += dx_h[2];
                    real_t F_b[3] = {
                        -dx_h[0] * m_i * inv_dt_scale,
                        -dx_h[1] * m_i * inv_dt_scale,
                        -dx_h[2] * m_i * inv_dt_scale,
                    };
                    real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                    real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                    real_t tau0[3], tauc[3];
                    cross3(r0, F_b, tau0);
                    cross3(rc_lev, F_b, tauc);
                    real_t* wdst = s_w_out + owner * 6;
                    atomic_add_real(wdst + 0, F_b[0]); atomic_add_real(wdst + 1, F_b[1]); atomic_add_real(wdst + 2, F_b[2]);
                    atomic_add_real(wdst + 3, tau0[0]); atomic_add_real(wdst + 4, tau0[1]); atomic_add_real(wdst + 5, tau0[2]);
                    real_t* sw = s_sub_w + owner * 6;
                    atomic_add_real(sw + 0, F_b[0]); atomic_add_real(sw + 1, F_b[1]); atomic_add_real(sw + 2, F_b[2]);
                    atomic_add_real(sw + 3, tauc[0]); atomic_add_real(sw + 4, tauc[1]); atomic_add_real(sw + 5, tauc[2]);
                    if (preserve_ang) {
                        real_t J_v[3] = {dx_h[0] * m_i * inv_dt_sub, dx_h[1] * m_i * inv_dt_sub, dx_h[2] * m_i * inv_dt_sub};
                        real_t st[3]; cross3(pc, J_v, st);
                        stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
                        simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
                    }
                }
            }

            if (N_box > 0) {
                int n_ov = 0;
                for (int k = 0; k < N_box; ++k) {
                    int owner = box_owner[k];
                    if (owner < 0 || owner >= N_b || owner == att_b) continue;
                    if (obb_point_overlaps(px, vertex_radius, box_p_env + k * 3, box_q_env + k * 4, box_h + k * 3)) {
                        n_ov += 1;
                    }
                }
                if (n_ov > 0) {
                    real_t px0[3] = {px[0], px[1], px[2]};
                    real_t dx_sum[3] = {R(0.0), R(0.0), R(0.0)};
                    real_t vt_share = R(1.0) / (real_t)n_ov;
                    int n_hits = 0;
                    for (int k = 0; k < N_box; ++k) {
                        int owner = box_owner[k];
                        if (owner < 0 || owner >= N_b || owner == att_b) continue;
                        const real_t* bx = s_bx_cur + owner * 3;
                        const real_t* bx0 = bx_0_env + owner * 3;
                        const real_t* bv = s_bv_cur + owner * 6;
                        real_t mb = body_m_env[owner];
                        real_t dx_h[3], pc[3];
                        if (eval_xpbd_rigid_obb_contact_disp(
                                px0, xp, m_i, vertex_radius,
                                bx, bv, bv + 3,
                                box_p_env + k * 3, box_q_env + k * 4, box_h + k * 3, mb,
                                dt_sub, body_mu, k_user, vt_share, dx_h, pc)) {
                            dx_sum[0] += dx_h[0]; dx_sum[1] += dx_h[1]; dx_sum[2] += dx_h[2];
                            n_hits += 1;
                            real_t F_b[3] = {
                                -dx_h[0] * m_i * inv_dt_scale,
                                -dx_h[1] * m_i * inv_dt_scale,
                                -dx_h[2] * m_i * inv_dt_scale,
                            };
                            real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                            real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                            real_t tau0[3], tauc[3];
                            cross3(r0, F_b, tau0);
                            cross3(rc_lev, F_b, tauc);
                            real_t* wdst = s_w_out + owner * 6;
                            atomic_add_real(wdst + 0, F_b[0]); atomic_add_real(wdst + 1, F_b[1]); atomic_add_real(wdst + 2, F_b[2]);
                            atomic_add_real(wdst + 3, tau0[0]); atomic_add_real(wdst + 4, tau0[1]); atomic_add_real(wdst + 5, tau0[2]);
                            real_t* sw = s_sub_w + owner * 6;
                            atomic_add_real(sw + 0, F_b[0]); atomic_add_real(sw + 1, F_b[1]); atomic_add_real(sw + 2, F_b[2]);
                            atomic_add_real(sw + 3, tauc[0]); atomic_add_real(sw + 4, tauc[1]); atomic_add_real(sw + 5, tauc[2]);
                            if (preserve_ang) {
                                real_t J_v[3] = {dx_h[0] * m_i * inv_dt_sub, dx_h[1] * m_i * inv_dt_sub, dx_h[2] * m_i * inv_dt_sub};
                                real_t st[3]; cross3(pc, J_v, st);
                                stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
                                simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
                            }
                        }
                    }
                    if (n_hits > 0) {
                        px[0] = px0[0] + dx_sum[0];
                        px[1] = px0[1] + dx_sum[1];
                        px[2] = px0[2] + dx_sum[2];
                    }
                }
            }

            if (preserve_ang && (
                    stau_acc[0] != R(0.0) || stau_acc[1] != R(0.0) || stau_acc[2] != R(0.0)
                    || simp_acc[0] != R(0.0) || simp_acc[1] != R(0.0) || simp_acc[2] != R(0.0))) {
                atomic_add_real(s_stau + 0, stau_acc[0]); atomic_add_real(s_stau + 1, stau_acc[1]); atomic_add_real(s_stau + 2, stau_acc[2]);
                atomic_add_real(s_stau + 3, simp_acc[0]); atomic_add_real(s_stau + 4, simp_acc[1]); atomic_add_real(s_stau + 5, simp_acc[2]);
            }
        }

        SdfHit hit = sdf_world_query(px[0], px[1], px[2], sdf_buf);
        real_t pen = vertex_radius - hit.phi;
        if (pen > R(0.0)) {
            *s_sdf_hit = 1;
            real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
            px[0] += pen * nx;
            px[1] += pen * ny;
            px[2] += pen * nz;
            real_t dx[3] = {px[0] - xp[0], px[1] - xp[1], px[2] - xp[2]};
            real_t dn = dx[0] * nx + dx[1] * ny + dx[2] * nz;
            real_t dtx = dx[0] - dn * nx;
            real_t dty = dx[1] - dn * ny;
            real_t dtz = dx[2] - dn * nz;
            real_t dt_mag = r_sqrt(dtx * dtx + dty * dty + dtz * dtz);
            if (sdf_mu > R(0.0) && dt_mag > EPS_SAFE) {
                real_t fric = r_min(sdf_mu * pen, dt_mag);
                real_t sc = -fric / dt_mag;
                px[0] += sc * dtx;
                px[1] += sc * dty;
                px[2] += sc * dtz;
            }
        }
        s_x[off + 0] = px[0];
        s_x[off + 1] = px[1];
        s_x[off + 2] = px[2];
    }
}

__device__ __forceinline__ void fused_apply_surface_bary_impulse(
    int owner, real_t dt_sub, real_t inv_dt_sub, real_t inv_dt_scale,
    real_t mu, real_t k_user, real_t pen,
    const real_t n_soft[3], const real_t pc_w[3],
    const real_t w_k[3], const real_t m_k[3], const real_t b_k[3],
    const int o_k[3],
    const real_t* __restrict__ bx_0_env, const real_t* __restrict__ s_bx_cur,
    const real_t* __restrict__ s_bv_cur, real_t mb,
    const real_t* __restrict__ bq_0_env, const real_t* __restrict__ s_bq_cur,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ s_xp,
    real_t* s_x,
    real_t* s_w_out,
    real_t* s_sub_w,
    real_t stau_acc[3], real_t simp_acc[3], int preserve_ang
) {
    real_t w_soft = w_k[0] * b_k[0] * b_k[0] + w_k[1] * b_k[1] * b_k[1] + w_k[2] * b_k[2] * b_k[2];
    if (w_soft <= EPS_PIVOT) return;
    real_t w_b_lin = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
    const real_t* bx = s_bx_cur + owner * 3;
    const real_t* bv = s_bv_cur + owner * 6;
    real_t r_lev[3] = {pc_w[0] - bx[0], pc_w[1] - bx[1], pc_w[2] - bx[2]};

    real_t Iw[9];
    bool has_rot = (w_b_lin > R(0.0) && binvI_0_env != nullptr);
    if (has_rot) {
        if (bq_0_env != nullptr && s_bq_cur != nullptr) {
            real_t q0_b[4] = {bq_0_env[owner * 4 + 0], bq_0_env[owner * 4 + 1], bq_0_env[owner * 4 + 2], bq_0_env[owner * 4 + 3]};
            real_t qc_b[4] = {s_bq_cur[owner * 4 + 0], s_bq_cur[owner * 4 + 1], s_bq_cur[owner * 4 + 2], s_bq_cur[owner * 4 + 3]};
            real_t q0c[4], qrel[4], R_rel[9];
            unit4(q0_b, q0_b);
            unit4(qc_b, qc_b);
            qconj(q0_b, q0c);
            qmul(qc_b, q0c, qrel);
            unit4(qrel, qrel);
            qto_mat(qrel, R_rel);
            cont_rotate_tensor(R_rel, binvI_0_env + owner * 9, Iw);
        } else {
            #pragma unroll
            for (int m = 0; m < 9; ++m) Iw[m] = binvI_0_env[owner * 9 + m];
        }
    }
    real_t rn[3];
    cross3(r_lev, n_soft, rn);
    real_t w_rot_n = R(0.0);
    if (has_rot) {
        w_rot_n = rn[0] * (Iw[0] * rn[0] + Iw[1] * rn[1] + Iw[2] * rn[2])
                + rn[1] * (Iw[3] * rn[0] + Iw[4] * rn[1] + Iw[5] * rn[2])
                + rn[2] * (Iw[6] * rn[0] + Iw[7] * rn[1] + Iw[8] * rn[2]);
    }
    real_t w_b_n = w_b_lin + r_max(w_rot_n, R(0.0));

    real_t alpha_c = (k_user > R(0.0)) ? (R(1.0) / r_max(k_user * dt_sub * dt_sub, R(1e-18))) : R(0.0);
    real_t denom = w_soft + w_b_n + alpha_c;
    if (denom <= EPS_PIVOT) return;

    real_t relax = (w_b_lin > R(0.0)) ? R(0.25) : R(0.6);
    real_t d_lam = relax * pen / denom;

    real_t ft_vec[3] = {R(0.0), R(0.0), R(0.0)};
    if (mu > R(0.0)) {
        real_t dx_tri[3] = {R(0.0), R(0.0), R(0.0)};
        for (int a = 0; a < 3; ++a) {
            int oa = o_k[a];
            dx_tri[0] += b_k[a] * (s_x[oa + 0] - s_xp[oa + 0]);
            dx_tri[1] += b_k[a] * (s_x[oa + 1] - s_xp[oa + 1]);
            dx_tri[2] += b_k[a] * (s_x[oa + 2] - s_xp[oa + 2]);
        }
        real_t wxr[3];
        cross3(bv + 3, r_lev, wxr);
        real_t dx_b[3] = {dt_sub * (bv[0] + wxr[0]), dt_sub * (bv[1] + wxr[1]), dt_sub * (bv[2] + wxr[2])};
        real_t dx_rel[3] = {dx_tri[0] - dx_b[0], dx_tri[1] - dx_b[1], dx_tri[2] - dx_b[2]};
        real_t dx_n = dot3(dx_rel, n_soft);
        real_t dx_t[3] = {dx_rel[0] - dx_n * n_soft[0], dx_rel[1] - dx_n * n_soft[1], dx_rel[2] - dx_n * n_soft[2]};
        real_t dt_mag = norm3(dx_t);
        if (dt_mag > EPS_SAFE) {
            real_t inv_dt_m = R(1.0) / dt_mag;
            real_t t_hat[3] = {dx_t[0] * inv_dt_m, dx_t[1] * inv_dt_m, dx_t[2] * inv_dt_m};
            real_t w_rot_t = R(0.0);
            if (has_rot) {
                real_t rt[3];
                cross3(r_lev, t_hat, rt);
                w_rot_t = rt[0] * (Iw[0] * rt[0] + Iw[1] * rt[1] + Iw[2] * rt[2])
                        + rt[1] * (Iw[3] * rt[0] + Iw[4] * rt[1] + Iw[5] * rt[2])
                        + rt[2] * (Iw[6] * rt[0] + Iw[7] * rt[1] + Iw[8] * rt[2]);
            }
            real_t w_b_t = w_b_lin + r_max(w_rot_t, R(0.0));
            real_t fric_lam = r_min(mu * d_lam, relax * dt_mag / r_max(w_soft + w_b_t, EPS_PIVOT));
            ft_vec[0] = -fric_lam * t_hat[0];
            ft_vec[1] = -fric_lam * t_hat[1];
            ft_vec[2] = -fric_lam * t_hat[2];
        }
    }

    real_t imp_lam[3] = {
        d_lam * n_soft[0] + ft_vec[0],
        d_lam * n_soft[1] + ft_vec[1],
        d_lam * n_soft[2] + ft_vec[2],
    };

    real_t imp_soft_tot[3] = {R(0.0), R(0.0), R(0.0)};
    bool all_free = (b_k[0] <= R(0.0) || w_k[0] > R(0.0))
                 && (b_k[1] <= R(0.0) || w_k[1] > R(0.0))
                 && (b_k[2] <= R(0.0) || w_k[2] > R(0.0));
    for (int a = 0; a < 3; ++a) {
        if (w_k[a] <= R(0.0) || b_k[a] <= R(0.0)) continue;
        int oa = o_k[a];
        real_t s = w_k[a] * b_k[a];
        real_t dxa[3] = {s * imp_lam[0], s * imp_lam[1], s * imp_lam[2]};
        atomic_add_real(s_x + oa + 0, dxa[0]);
        atomic_add_real(s_x + oa + 1, dxa[1]);
        atomic_add_real(s_x + oa + 2, dxa[2]);
        real_t j_a[3] = {
            dxa[0] * m_k[a] * inv_dt_sub,
            dxa[1] * m_k[a] * inv_dt_sub,
            dxa[2] * m_k[a] * inv_dt_sub,
        };
        imp_soft_tot[0] += j_a[0]; imp_soft_tot[1] += j_a[1]; imp_soft_tot[2] += j_a[2];
    }

    real_t F_b[3];
    if (all_free) {
        real_t inv_dt_w = inv_dt_scale / inv_dt_sub;
        F_b[0] = -imp_soft_tot[0] * inv_dt_w;
        F_b[1] = -imp_soft_tot[1] * inv_dt_w;
        F_b[2] = -imp_soft_tot[2] * inv_dt_w;
    } else {
        F_b[0] = -imp_lam[0] * inv_dt_scale;
        F_b[1] = -imp_lam[1] * inv_dt_scale;
        F_b[2] = -imp_lam[2] * inv_dt_scale;
    }

    const real_t* bx0 = bx_0_env + owner * 3;
    real_t r0[3] = {pc_w[0] - bx0[0], pc_w[1] - bx0[1], pc_w[2] - bx0[2]};
    real_t rc[3] = {pc_w[0] - bx[0],  pc_w[1] - bx[1],  pc_w[2] - bx[2]};
    real_t tau0[3], tauc[3];
    cross3(r0, F_b, tau0);
    cross3(rc, F_b, tauc);
    real_t* wdst = s_w_out + owner * 6;
    atomic_add_real(wdst + 0, F_b[0]); atomic_add_real(wdst + 1, F_b[1]); atomic_add_real(wdst + 2, F_b[2]);
    atomic_add_real(wdst + 3, tau0[0]); atomic_add_real(wdst + 4, tau0[1]); atomic_add_real(wdst + 5, tau0[2]);
    real_t* sw = s_sub_w + owner * 6;
    atomic_add_real(sw + 0, F_b[0]); atomic_add_real(sw + 1, F_b[1]); atomic_add_real(sw + 2, F_b[2]);
    atomic_add_real(sw + 3, tauc[0]); atomic_add_real(sw + 4, tauc[1]); atomic_add_real(sw + 5, tauc[2]);
    if (preserve_ang) {
        real_t st[3];
        cross3(pc_w, imp_soft_tot, st);
        stau_acc[0] += st[0]; stau_acc[1] += st[1]; stau_acc[2] += st[2];
        simp_acc[0] += imp_soft_tot[0]; simp_acc[1] += imp_soft_tot[1]; simp_acc[2] += imp_soft_tot[2];
    }
}

__device__ __noinline__ void fused_env_surface_vf_contact(
    int F_s, int N_b, int N_c, int N_box, int tid,
    real_t dt_sub, real_t dt_wrench,
    real_t vertex_radius, real_t body_mu, real_t k_user,
    int has_pins, int has_att, int preserve_ang,
    const int* __restrict__ surf_faces,
    const real_t* __restrict__ s_mv,
    const uint8_t* __restrict__ s_pin_mask,
    const int* __restrict__ s_vab,
    const real_t* __restrict__ bx_0_env,
    const real_t* __restrict__ s_bx_cur,
    const real_t* __restrict__ s_bv_cur,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ bq_0_env,
    const real_t* __restrict__ s_bq_cur,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ cap_a_env,
    const real_t* __restrict__ cap_b_env,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p_env,
    const real_t* __restrict__ box_q_env,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ s_xp,
    real_t* s_x,
    real_t* s_w_out,
    real_t* s_sub_w,
    real_t* s_stau
) {
    int bd = blockDim.x;
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub / r_max(dt_wrench, R(1e-12));

    for (int fi = tid; fi < F_s; fi += bd) {
        int vi[3] = {surf_faces[fi * 3 + 0], surf_faces[fi * 3 + 1], surf_faces[fi * 3 + 2]};
        real_t w_k[3], m_k[3];
        int o_k[3];
        real_t vx_pos[3][3];
        for (int a = 0; a < 3; ++a) {
            int id = vi[a];
            m_k[a] = r_max(s_mv[id], EPS_SAFE);
            w_k[a] = (has_pins && s_pin_mask[id] != 0) ? R(0.0) : (R(1.0) / m_k[a]);
            o_k[a] = id * 3;
            vx_pos[a][0] = s_x[o_k[a] + 0];
            vx_pos[a][1] = s_x[o_k[a] + 1];
            vx_pos[a][2] = s_x[o_k[a] + 2];
        }
        if (w_k[0] + w_k[1] + w_k[2] <= EPS_PIVOT) continue;

        real_t e01[3] = {vx_pos[1][0] - vx_pos[0][0], vx_pos[1][1] - vx_pos[0][1], vx_pos[1][2] - vx_pos[0][2]};
        real_t e02[3] = {vx_pos[2][0] - vx_pos[0][0], vx_pos[2][1] - vx_pos[0][1], vx_pos[2][2] - vx_pos[0][2]};
        real_t e12[3] = {vx_pos[2][0] - vx_pos[1][0], vx_pos[2][1] - vx_pos[1][1], vx_pos[2][2] - vx_pos[1][2]};
        real_t n_raw[3];
        cross3(e01, e02, n_raw);
        real_t n_mag = norm3(n_raw);
        if (n_mag <= EPS_PIVOT) continue;
        real_t inv_n = R(1.0) / n_mag;
        real_t n_tri[3] = {n_raw[0] * inv_n, n_raw[1] * inv_n, n_raw[2] * inv_n};
        real_t max_e = r_sqrt(r_max(dot3(e01, e01), r_max(dot3(e02, e02), dot3(e12, e12))));
        real_t max_pen = r_min(R(0.03), R(0.45) * max_e + vertex_radius);

        int att0 = has_att ? s_vab[vi[0]] : -1;
        int att1 = has_att ? s_vab[vi[1]] : -1;
        int att2 = has_att ? s_vab[vi[2]] : -1;
        real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
        real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};

        for (int c = 0; c < N_c; ++c) {
            int owner = cap_owner[c];
            if (owner < 0 || owner >= N_b || owner == att0 || owner == att1 || owner == att2) continue;
            real_t rc = cap_r[c];
            if (rc <= R(0.0)) continue;
            real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            if (bq_0_env != nullptr && s_bq_cur != nullptr) {
                real_t q0_b[4] = {bq_0_env[owner * 4 + 0], bq_0_env[owner * 4 + 1], bq_0_env[owner * 4 + 2], bq_0_env[owner * 4 + 3]};
                real_t qc_b[4] = {s_bq_cur[owner * 4 + 0], s_bq_cur[owner * 4 + 1], s_bq_cur[owner * 4 + 2], s_bq_cur[owner * 4 + 3]};
                real_t q0c[4];
                unit4(q0_b, q0_b);
                unit4(qc_b, qc_b);
                qconj(q0_b, q0c);
                qmul(qc_b, q0c, q_rel);
                unit4(q_rel, q_rel);
            }
            const real_t* bx0_o = bx_0_env + owner * 3;
            const real_t* bxc_o = s_bx_cur + owner * 3;
            const real_t* ca_raw = cap_a_env + c * 3;
            const real_t* cb_raw = cap_b_env + c * 3;
            real_t va[3] = {ca_raw[0] - bx0_o[0], ca_raw[1] - bx0_o[1], ca_raw[2] - bx0_o[2]};
            real_t vb[3] = {cb_raw[0] - bx0_o[0], cb_raw[1] - bx0_o[1], cb_raw[2] - bx0_o[2]};
            real_t ra[3], rb[3];
            qrot(q_rel, va, ra);
            qrot(q_rel, vb, rb);
            real_t ca[3] = {bxc_o[0] + ra[0], bxc_o[1] + ra[1], bxc_o[2] + ra[2]};
            real_t cb[3] = {bxc_o[0] + rb[0], bxc_o[1] + rb[1], bxc_o[2] + rb[2]};
            real_t tlo, thi;
            real_t best_pen = R(0.0);
            real_t best_b[3] = {R(0.0), R(0.0), R(0.0)};
            real_t best_pc[3] = {R(0.0), R(0.0), R(0.0)};
            if (clip_seg_tri_prism(ca, cb, vx_pos[0], vx_pos[1], vx_pos[2], n_tri, &tlo, &thi)) {
                real_t ts[3] = {tlo, R(0.5) * (tlo + thi), thi};
                for (int m = 0; m < 3; ++m) {
                    real_t pt[3] = {
                        ca[0] + ts[m] * (cb[0] - ca[0]),
                        ca[1] + ts[m] * (cb[1] - ca[1]),
                        ca[2] + ts[m] * (cb[2] - ca[2]),
                    };
                    real_t q_tmp[3], b_tmp[3];
                    closest_point_point_triangle(pt, vx_pos[0], vx_pos[1], vx_pos[2], q_tmp, b_tmp);
                    if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                        real_t dvec[3] = {pt[0] - q_tmp[0], pt[1] - q_tmp[1], pt[2] - q_tmp[2]};
                        real_t s = dot3(dvec, n_tri);
                        real_t pen = (rc + vertex_radius) - s;
                        if (pen > best_pen && s > -r_max(rc, max_pen)) {
                            best_pen = pen;
                            best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                            best_pc[0] = q_tmp[0] + vertex_radius * n_tri[0];
                            best_pc[1] = q_tmp[1] + vertex_radius * n_tri[1];
                            best_pc[2] = q_tmp[2] + vertex_radius * n_tri[2];
                        }
                    }
                }
            }
            for (int endp = 0; endp < 2; ++endp) {
                const real_t* pt = (endp == 0) ? ca : cb;
                real_t q_tmp[3], b_tmp[3];
                closest_point_point_triangle(pt, vx_pos[0], vx_pos[1], vx_pos[2], q_tmp, b_tmp);
                if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                    real_t dvec[3] = {pt[0] - q_tmp[0], pt[1] - q_tmp[1], pt[2] - q_tmp[2]};
                    real_t s = dot3(dvec, n_tri);
                    real_t pen = (rc + vertex_radius) - s;
                    if (pen > best_pen && s > -r_max(rc, max_pen)) {
                        best_pen = pen;
                        best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                        best_pc[0] = q_tmp[0] + vertex_radius * n_tri[0];
                        best_pc[1] = q_tmp[1] + vertex_radius * n_tri[1];
                        best_pc[2] = q_tmp[2] + vertex_radius * n_tri[2];
                    }
                }
            }
            if (best_pen > R(0.0)) {
                real_t n_soft[3] = {-n_tri[0], -n_tri[1], -n_tri[2]};
                fused_apply_surface_bary_impulse(
                    owner, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, best_pen,
                    n_soft, best_pc, w_k, m_k, best_b, o_k,
                    bx_0_env, s_bx_cur, s_bv_cur, body_m_env[owner], bq_0_env, s_bq_cur, binvI_0_env, s_xp, s_x,
                    s_w_out, s_sub_w, stau_acc, simp_acc, preserve_ang
                );
            }
        }

        for (int k = 0; k < N_box; ++k) {
            int owner = box_owner[k];
            if (owner < 0 || owner >= N_b || owner == att0 || owner == att1 || owner == att2) continue;
            real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            if (bq_0_env != nullptr && s_bq_cur != nullptr) {
                real_t q0_b[4] = {bq_0_env[owner * 4 + 0], bq_0_env[owner * 4 + 1], bq_0_env[owner * 4 + 2], bq_0_env[owner * 4 + 3]};
                real_t qc_b[4] = {s_bq_cur[owner * 4 + 0], s_bq_cur[owner * 4 + 1], s_bq_cur[owner * 4 + 2], s_bq_cur[owner * 4 + 3]};
                real_t q0c[4];
                unit4(q0_b, q0_b);
                unit4(qc_b, qc_b);
                qconj(q0_b, q0c);
                qmul(qc_b, q0c, q_rel);
                unit4(q_rel, q_rel);
            }
            const real_t* bx0_o = bx_0_env + owner * 3;
            const real_t* bxc_o = s_bx_cur + owner * 3;
            const real_t* bp_raw = box_p_env + k * 3;
            real_t dv_b[3] = {bp_raw[0] - bx0_o[0], bp_raw[1] - bx0_o[1], bp_raw[2] - bx0_o[2]};
            real_t dr_b[3];
            qrot(q_rel, dv_b, dr_b);
            real_t bp[3] = {bxc_o[0] + dr_b[0], bxc_o[1] + dr_b[1], bxc_o[2] + dr_b[2]};
            const real_t* bq = box_q_env + k * 4;
            const real_t* bh = box_h + k * 3;
            real_t bq_cur_box[4], qn[4], R_m[9];
            qmul(q_rel, bq, bq_cur_box);
            unit4(bq_cur_box, qn);
            qto_mat(qn, R_m);

            real_t ltri[3][3];
            for (int a = 0; a < 3; ++a) {
                real_t d[3] = {vx_pos[a][0] - bp[0], vx_pos[a][1] - bp[1], vx_pos[a][2] - bp[2]};
                ltri[a][0] = R_m[0] * d[0] + R_m[3] * d[1] + R_m[6] * d[2];
                ltri[a][1] = R_m[1] * d[0] + R_m[4] * d[1] + R_m[7] * d[2];
                ltri[a][2] = R_m[2] * d[0] + R_m[5] * d[1] + R_m[8] * d[2];
            }
            real_t n_loc[3] = {
                R_m[0] * n_tri[0] + R_m[3] * n_tri[1] + R_m[6] * n_tri[2],
                R_m[1] * n_tri[0] + R_m[4] * n_tri[1] + R_m[7] * n_tri[2],
                R_m[2] * n_tri[0] + R_m[5] * n_tri[1] + R_m[8] * n_tri[2],
            };
            real_t tri_mid_l[3] = {
                (ltri[0][0] + ltri[1][0] + ltri[2][0]) / R(3.0),
                (ltri[0][1] + ltri[1][1] + ltri[2][1]) / R(3.0),
                (ltri[0][2] + ltri[1][2] + ltri[2][2]) / R(3.0),
            };
            real_t s_center = -(tri_mid_l[0] * n_loc[0] + tri_mid_l[1] * n_loc[1] + tri_mid_l[2] * n_loc[2]);
            real_t min_half = r_min(bh[0], r_min(bh[1], bh[2]));
            if (s_center < -r_max(R(0.005), R(0.5) * min_half)) continue;

            real_t best_pen = R(0.0);
            real_t best_b[3] = {R(0.0), R(0.0), R(0.0)};
            real_t best_ql[3] = {R(0.0), R(0.0), R(0.0)};
            for (int ci = 0; ci < 8; ++ci) {
                real_t ck[3] = {
                    (ci & 1) ? bh[0] : -bh[0],
                    (ci & 2) ? bh[1] : -bh[1],
                    (ci & 4) ? bh[2] : -bh[2],
                };
                real_t q_tmp[3], b_tmp[3];
                closest_point_point_triangle(ck, ltri[0], ltri[1], ltri[2], q_tmp, b_tmp);
                if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                    real_t dv[3] = {ck[0] - q_tmp[0], ck[1] - q_tmp[1], ck[2] - q_tmp[2]};
                    real_t s = dot3(dv, n_loc);
                    real_t pen = vertex_radius - s;
                    if (pen > best_pen && s > -max_pen) {
                        best_pen = pen;
                        best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                        best_ql[0] = q_tmp[0]; best_ql[1] = q_tmp[1]; best_ql[2] = q_tmp[2];
                    }
                }
            }
            for (int ax = 0; ax < 3; ++ax) {
                int a1 = (ax + 1) % 3;
                int a2 = (ax + 2) % 3;
                for (int m = 0; m < 4; ++m) {
                    real_t ea[3], eb[3];
                    ea[ax] = -bh[ax]; eb[ax] = bh[ax];
                    ea[a1] = eb[a1] = (m & 1) ? bh[a1] : -bh[a1];
                    ea[a2] = eb[a2] = (m & 2) ? bh[a2] : -bh[a2];
                    real_t tlo, thi;
                    if (!clip_seg_tri_prism(ea, eb, ltri[0], ltri[1], ltri[2], n_loc, &tlo, &thi)) continue;
                    real_t t_mid = R(0.5) * (tlo + thi);
                    real_t pt[3] = {
                        ea[0] + t_mid * (eb[0] - ea[0]),
                        ea[1] + t_mid * (eb[1] - ea[1]),
                        ea[2] + t_mid * (eb[2] - ea[2]),
                    };
                    real_t q_tmp[3], b_tmp[3];
                    closest_point_point_triangle(pt, ltri[0], ltri[1], ltri[2], q_tmp, b_tmp);
                    if (b_tmp[0] > R(1e-3) && b_tmp[1] > R(1e-3) && b_tmp[2] > R(1e-3)) {
                        real_t dv[3] = {pt[0] - q_tmp[0], pt[1] - q_tmp[1], pt[2] - q_tmp[2]};
                        real_t s = dot3(dv, n_loc);
                        real_t pen = vertex_radius - s;
                        if (pen > best_pen && s > -max_pen) {
                            best_pen = pen;
                            best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                            best_ql[0] = q_tmp[0]; best_ql[1] = q_tmp[1]; best_ql[2] = q_tmp[2];
                        }
                    }
                }
            }
            if (best_pen > R(0.0)) {
                real_t n_w[3] = {
                    R_m[0] * n_loc[0] + R_m[1] * n_loc[1] + R_m[2] * n_loc[2],
                    R_m[3] * n_loc[0] + R_m[4] * n_loc[1] + R_m[5] * n_loc[2],
                    R_m[6] * n_loc[0] + R_m[7] * n_loc[1] + R_m[8] * n_loc[2],
                };
                real_t n_soft[3] = {-n_w[0], -n_w[1], -n_w[2]};
                real_t pc_w[3] = {
                    bp[0] + R_m[0] * best_ql[0] + R_m[1] * best_ql[1] + R_m[2] * best_ql[2],
                    bp[1] + R_m[3] * best_ql[0] + R_m[4] * best_ql[1] + R_m[5] * best_ql[2],
                    bp[2] + R_m[6] * best_ql[0] + R_m[7] * best_ql[1] + R_m[8] * best_ql[2],
                };
                fused_apply_surface_bary_impulse(
                    owner, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, best_pen,
                    n_soft, pc_w, w_k, m_k, best_b, o_k,
                    bx_0_env, s_bx_cur, s_bv_cur, body_m_env[owner], bq_0_env, s_bq_cur, binvI_0_env, s_xp, s_x,
                    s_w_out, s_sub_w, stau_acc, simp_acc, preserve_ang
                );
            }
        }

        if (preserve_ang && (
                stau_acc[0] != R(0.0) || stau_acc[1] != R(0.0) || stau_acc[2] != R(0.0)
                || simp_acc[0] != R(0.0) || simp_acc[1] != R(0.0) || simp_acc[2] != R(0.0))) {
            atomic_add_real(s_stau + 0, stau_acc[0]); atomic_add_real(s_stau + 1, stau_acc[1]); atomic_add_real(s_stau + 2, stau_acc[2]);
            atomic_add_real(s_stau + 3, simp_acc[0]); atomic_add_real(s_stau + 4, simp_acc[1]); atomic_add_real(s_stau + 5, simp_acc[2]);
        }
    }
}

__device__ __noinline__ void fused_env_surface_ee_contact(
    int E_s, int N_b, int N_c, int N_box, int tid,
    real_t dt_sub, real_t dt_wrench,
    real_t vertex_radius, real_t body_mu, real_t k_user,
    int has_pins, int has_att, int preserve_ang,
    const int* __restrict__ surf_edges,
    const real_t* __restrict__ s_mv,
    const uint8_t* __restrict__ s_pin_mask,
    const int* __restrict__ s_vab,
    const real_t* __restrict__ bx_0_env,
    const real_t* __restrict__ s_bx_cur,
    const real_t* __restrict__ s_bv_cur,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ bq_0_env,
    const real_t* __restrict__ s_bq_cur,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ cap_a_env,
    const real_t* __restrict__ cap_b_env,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p_env,
    const real_t* __restrict__ box_q_env,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ s_xp,
    real_t* s_x,
    real_t* s_w_out,
    real_t* s_sub_w,
    real_t* s_stau
) {
    int bd = blockDim.x;
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub / r_max(dt_wrench, R(1e-12));

    for (int ei = tid; ei < E_s; ei += bd) {
        int ia = surf_edges[ei * 2 + 0];
        int ib = surf_edges[ei * 2 + 1];
        real_t ma = r_max(s_mv[ia], EPS_SAFE);
        real_t mb_v = r_max(s_mv[ib], EPS_SAFE);
        real_t wa = (has_pins && s_pin_mask[ia] != 0) ? R(0.0) : (R(1.0) / ma);
        real_t wb = (has_pins && s_pin_mask[ib] != 0) ? R(0.0) : (R(1.0) / mb_v);
        if (wa + wb <= EPS_PIVOT) continue;

        int oa = ia * 3;
        int ob = ib * 3;
        real_t xa[3] = {s_x[oa + 0], s_x[oa + 1], s_x[oa + 2]};
        real_t xb[3] = {s_x[ob + 0], s_x[ob + 1], s_x[ob + 2]};
        int atta = has_att ? s_vab[ia] : -1;
        int attb = has_att ? s_vab[ib] : -1;
        real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
        real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};
        real_t w_k[3] = {wa, wb, R(0.0)};
        real_t m_k[3] = {ma, mb_v, R(1.0)};
        int o_k[3] = {oa, ob, oa};

        for (int c = 0; c < N_c; ++c) {
            int owner = cap_owner[c];
            if (owner < 0 || owner >= N_b || owner == atta || owner == attb) continue;
            real_t rc = cap_r[c];
            if (rc <= R(0.0)) continue;
            real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            if (bq_0_env != nullptr && s_bq_cur != nullptr) {
                real_t q0_b[4] = {bq_0_env[owner * 4 + 0], bq_0_env[owner * 4 + 1], bq_0_env[owner * 4 + 2], bq_0_env[owner * 4 + 3]};
                real_t qc_b[4] = {s_bq_cur[owner * 4 + 0], s_bq_cur[owner * 4 + 1], s_bq_cur[owner * 4 + 2], s_bq_cur[owner * 4 + 3]};
                real_t q0c[4];
                unit4(q0_b, q0_b);
                unit4(qc_b, qc_b);
                qconj(q0_b, q0c);
                qmul(qc_b, q0c, q_rel);
                unit4(q_rel, q_rel);
            }
            const real_t* bx0_o = bx_0_env + owner * 3;
            const real_t* bxc_o = s_bx_cur + owner * 3;
            const real_t* ca_raw = cap_a_env + c * 3;
            const real_t* cb_raw = cap_b_env + c * 3;
            real_t va[3] = {ca_raw[0] - bx0_o[0], ca_raw[1] - bx0_o[1], ca_raw[2] - bx0_o[2]};
            real_t vb[3] = {cb_raw[0] - bx0_o[0], cb_raw[1] - bx0_o[1], cb_raw[2] - bx0_o[2]};
            real_t ra[3], rb[3];
            qrot(q_rel, va, ra);
            qrot(q_rel, vb, rb);
            real_t ca[3] = {bxc_o[0] + ra[0], bxc_o[1] + ra[1], bxc_o[2] + ra[2]};
            real_t cb[3] = {bxc_o[0] + rb[0], bxc_o[1] + rb[1], bxc_o[2] + rb[2]};
            real_t ts, tc, cs_p[3], cc_p[3];
            real_t d2 = closest_points_segment_segment(xa, xb, ca, cb, &ts, &tc, cs_p, cc_p);
            if (ts <= R(1e-3) || ts >= R(1.0 - 1e-3)) continue;
            real_t r_sum = rc + vertex_radius;
            if (!r_isfinite(d2) || d2 >= r_sum * r_sum) continue;
            real_t d = r_sqrt(r_max(d2, R(0.0)));
            if (d <= EPS_SAFE) continue;
            real_t inv_d = R(1.0) / d;
            real_t n_soft[3] = {(cs_p[0] - cc_p[0]) * inv_d, (cs_p[1] - cc_p[1]) * inv_d, (cs_p[2] - cc_p[2]) * inv_d};
            real_t pc_w[3] = {cc_p[0] + rc * n_soft[0], cc_p[1] + rc * n_soft[1], cc_p[2] + rc * n_soft[2]};
            real_t b_k[3] = {R(1.0) - ts, ts, R(0.0)};
            fused_apply_surface_bary_impulse(
                owner, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, r_sum - d,
                n_soft, pc_w, w_k, m_k, b_k, o_k,
                bx_0_env, s_bx_cur, s_bv_cur, body_m_env[owner], bq_0_env, s_bq_cur, binvI_0_env, s_xp, s_x,
                s_w_out, s_sub_w, stau_acc, simp_acc, preserve_ang
            );
        }

        for (int k = 0; k < N_box; ++k) {
            int owner = box_owner[k];
            if (owner < 0 || owner >= N_b || owner == atta || owner == attb) continue;
            real_t q_rel[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            if (bq_0_env != nullptr && s_bq_cur != nullptr) {
                real_t q0_b[4] = {bq_0_env[owner * 4 + 0], bq_0_env[owner * 4 + 1], bq_0_env[owner * 4 + 2], bq_0_env[owner * 4 + 3]};
                real_t qc_b[4] = {s_bq_cur[owner * 4 + 0], s_bq_cur[owner * 4 + 1], s_bq_cur[owner * 4 + 2], s_bq_cur[owner * 4 + 3]};
                real_t q0c[4];
                unit4(q0_b, q0_b);
                unit4(qc_b, qc_b);
                qconj(q0_b, q0c);
                qmul(qc_b, q0c, q_rel);
                unit4(q_rel, q_rel);
            }
            const real_t* bx0_o = bx_0_env + owner * 3;
            const real_t* bxc_o = s_bx_cur + owner * 3;
            const real_t* bp_raw = box_p_env + k * 3;
            real_t dv_b[3] = {bp_raw[0] - bx0_o[0], bp_raw[1] - bx0_o[1], bp_raw[2] - bx0_o[2]};
            real_t dr_b[3];
            qrot(q_rel, dv_b, dr_b);
            real_t bp[3] = {bxc_o[0] + dr_b[0], bxc_o[1] + dr_b[1], bxc_o[2] + dr_b[2]};
            const real_t* bq = box_q_env + k * 4;
            const real_t* bh = box_h + k * 3;
            real_t bq_cur_box[4], qn[4], R_m[9];
            qmul(q_rel, bq, bq_cur_box);
            unit4(bq_cur_box, qn);
            qto_mat(qn, R_m);

            real_t da[3] = {xa[0] - bp[0], xa[1] - bp[1], xa[2] - bp[2]};
            real_t db[3] = {xb[0] - bp[0], xb[1] - bp[1], xb[2] - bp[2]};
            real_t la[3] = {
                R_m[0] * da[0] + R_m[3] * da[1] + R_m[6] * da[2],
                R_m[1] * da[0] + R_m[4] * da[1] + R_m[7] * da[2],
                R_m[2] * da[0] + R_m[5] * da[1] + R_m[8] * da[2],
            };
            real_t lb[3] = {
                R_m[0] * db[0] + R_m[3] * db[1] + R_m[6] * db[2],
                R_m[1] * db[0] + R_m[4] * db[1] + R_m[7] * db[2],
                R_m[2] * db[0] + R_m[5] * db[1] + R_m[8] * db[2],
            };
            real_t ld[3] = {lb[0] - la[0], lb[1] - la[1], lb[2] - la[2]};
            real_t tlo = R(0.0), thi = R(1.0);
            bool slab_ok = true;
            for (int c = 0; c < 3; ++c) {
                real_t bound = bh[c] + vertex_radius;
                if (r_abs(ld[c]) <= EPS_PIVOT) {
                    if (la[c] < -bound || la[c] > bound) { slab_ok = false; break; }
                } else {
                    real_t inv = R(1.0) / ld[c];
                    real_t t1 = (-bound - la[c]) * inv;
                    real_t t2 = (bound - la[c]) * inv;
                    if (t1 > t2) { real_t tmp = t1; t1 = t2; t2 = tmp; }
                    if (t1 > tlo) tlo = t1;
                    if (t2 < thi) thi = t2;
                    if (tlo > thi) { slab_ok = false; break; }
                }
            }
            if (!slab_ok) continue;

            real_t best_pen = R(0.0);
            real_t best_ts = R(0.5);
            real_t best_nl[3] = {R(0.0), R(0.0), R(1.0)};
            real_t best_ql[3] = {R(0.0), R(0.0), R(0.0)};
            for (int s_i = 0; s_i < 3; ++s_i) {
                real_t al = (s_i == 0) ? R(0.2) : ((s_i == 1) ? R(0.5) : R(0.8));
                real_t ts = tlo + al * (thi - tlo);
                if (ts <= R(1e-3) || ts >= R(1.0 - 1e-3)) continue;
                real_t pl[3] = {la[0] + ts * ld[0], la[1] + ts * ld[1], la[2] + ts * ld[2]};
                real_t nl[3], ql[3], pen;
                if (obb_local_point_pen(pl, bh, vertex_radius, nl, ql, &pen) && pen > best_pen) {
                    best_pen = pen; best_ts = ts;
                    best_nl[0] = nl[0]; best_nl[1] = nl[1]; best_nl[2] = nl[2];
                    best_ql[0] = ql[0]; best_ql[1] = ql[1]; best_ql[2] = ql[2];
                }
            }
            for (int ax = 0; ax < 3; ++ax) {
                int a1 = (ax + 1) % 3;
                int a2 = (ax + 2) % 3;
                for (int m = 0; m < 4; ++m) {
                    real_t ea[3], eb[3];
                    ea[ax] = -bh[ax]; eb[ax] = bh[ax];
                    ea[a1] = eb[a1] = (m & 1) ? bh[a1] : -bh[a1];
                    ea[a2] = eb[a2] = (m & 2) ? bh[a2] : -bh[a2];
                    real_t ts, to, c1[3], c2[3];
                    closest_points_segment_segment(la, lb, ea, eb, &ts, &to, c1, c2);
                    if (ts <= R(1e-3) || ts >= R(1.0 - 1e-3)) continue;
                    real_t nl[3], ql[3], pen;
                    if (obb_local_point_pen(c1, bh, vertex_radius, nl, ql, &pen) && pen > best_pen) {
                        best_pen = pen; best_ts = ts;
                        best_nl[0] = nl[0]; best_nl[1] = nl[1]; best_nl[2] = nl[2];
                        best_ql[0] = ql[0]; best_ql[1] = ql[1]; best_ql[2] = ql[2];
                    }
                }
            }
            if (best_pen > R(0.0)) {
                real_t n_soft[3] = {
                    R_m[0] * best_nl[0] + R_m[1] * best_nl[1] + R_m[2] * best_nl[2],
                    R_m[3] * best_nl[0] + R_m[4] * best_nl[1] + R_m[5] * best_nl[2],
                    R_m[6] * best_nl[0] + R_m[7] * best_nl[1] + R_m[8] * best_nl[2],
                };
                real_t pc_w[3] = {
                    bp[0] + R_m[0] * best_ql[0] + R_m[1] * best_ql[1] + R_m[2] * best_ql[2],
                    bp[1] + R_m[3] * best_ql[0] + R_m[4] * best_ql[1] + R_m[5] * best_ql[2],
                    bp[2] + R_m[6] * best_ql[0] + R_m[7] * best_ql[1] + R_m[8] * best_ql[2],
                };
                real_t b_k[3] = {R(1.0) - best_ts, best_ts, R(0.0)};
                fused_apply_surface_bary_impulse(
                    owner, dt_sub, inv_dt_sub, inv_dt_scale, body_mu, k_user, best_pen,
                    n_soft, pc_w, w_k, m_k, b_k, o_k,
                    bx_0_env, s_bx_cur, s_bv_cur, body_m_env[owner], bq_0_env, s_bq_cur, binvI_0_env, s_xp, s_x,
                    s_w_out, s_sub_w, stau_acc, simp_acc, preserve_ang
                );
            }
        }

        if (preserve_ang && (
                stau_acc[0] != R(0.0) || stau_acc[1] != R(0.0) || stau_acc[2] != R(0.0)
                || simp_acc[0] != R(0.0) || simp_acc[1] != R(0.0) || simp_acc[2] != R(0.0))) {
            atomic_add_real(s_stau + 0, stau_acc[0]); atomic_add_real(s_stau + 1, stau_acc[1]); atomic_add_real(s_stau + 2, stau_acc[2]);
            atomic_add_real(s_stau + 3, simp_acc[0]); atomic_add_real(s_stau + 4, simp_acc[1]); atomic_add_real(s_stau + 5, simp_acc[2]);
        }
    }
}

__device__ __forceinline__ void cont_rotate_w6_block(
    const real_t R_m[9], const real_t* __restrict__ W0_6x6,
    int row_blk, int col_blk, real_t T_out[9]
) {
    real_t tmp[9];
    int rb = row_blk * 3, cb = col_blk * 3;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = R_m[r * 3 + 0] * W0_6x6[(rb + 0) * 6 + (cb + c)]
                           + R_m[r * 3 + 1] * W0_6x6[(rb + 1) * 6 + (cb + c)]
                           + R_m[r * 3 + 2] * W0_6x6[(rb + 2) * 6 + (cb + c)];
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            T_out[r * 3 + c] = tmp[r * 3 + 0] * R_m[c * 3 + 0]
                             + tmp[r * 3 + 1] * R_m[c * 3 + 1]
                             + tmp[r * 3 + 2] * R_m[c * 3 + 2];
        }
    }
}

__device__ __noinline__ void fused_env_attachments(
    int N_b, int N_att_bodies, int tid,
    real_t dt_sub, real_t dt_wrench,
    int has_pins, int has_att_w_out, int preserve_ang,
    const real_t* __restrict__ s_mv,
    const uint8_t* __restrict__ s_pin_mask,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ bx_0_env,
    const real_t* __restrict__ bq_0_env,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ body_inv_w6_env,
    real_t* s_bx_cur,
    real_t* s_bq_cur,
    real_t* s_bv_cur,
    real_t* lam_att_env,
    real_t* s_x,
    real_t* s_w_out,
    real_t* s_aw_out,
    real_t* s_stau
) {
    int bd = blockDim.x;
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub * inv_dt_w;
    bool has_w6 = (body_inv_w6_env != nullptr);

    for (int slot = tid; slot < N_att_bodies; slot += bd) {
        int b = att_body_ids[slot];
        if (b < 0 || b >= N_b) continue;

        real_t bx0[3] = {bx_0_env[b * 3 + 0], bx_0_env[b * 3 + 1], bx_0_env[b * 3 + 2]};
        real_t bq0[4] = {bq_0_env[b * 4 + 0], bq_0_env[b * 4 + 1], bq_0_env[b * 4 + 2], bq_0_env[b * 4 + 3]};
        unit4(bq0, bq0);
        real_t q0_conj[4];
        qconj(bq0, q0_conj);

        const real_t* W0 = has_w6 ? (body_inv_w6_env + b * 36) : nullptr;
        real_t w_trace = has_w6 ? (W0[0] + W0[7] + W0[14] + W0[21] + W0[28] + W0[35]) : R(0.0);

        real_t bx[3] = {s_bx_cur[b * 3 + 0], s_bx_cur[b * 3 + 1], s_bx_cur[b * 3 + 2]};
        real_t bq[4] = {s_bq_cur[b * 4 + 0], s_bq_cur[b * 4 + 1], s_bq_cur[b * 4 + 2], s_bq_cur[b * 4 + 3]};
        unit4(bq, bq);
        real_t bv[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) bv[k] = s_bv_cur[b * 6 + k];

        real_t mb = body_m_env[b];
        bool is_free = has_w6 ? (r_isfinite(w_trace) && w_trace > EPS_PIVOT) : (mb > EPS_SAFE && mb < R(1e12));
        real_t inv_m_b = (!has_w6 && is_free) ? (R(1.0) / mb) : R(0.0);

        int start = att_body_offsets[slot];
        int end = att_body_offsets[slot + 1];
        real_t w_acc[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
        real_t stau_acc[3] = {R(0.0), R(0.0), R(0.0)};
        real_t simp_acc[3] = {R(0.0), R(0.0), R(0.0)};

        for (int k = start; k < end; ++k) {
            int vi = att_vert_ids[k];
            int v_off = vi * 3;
            bool pinned = (has_pins && s_pin_mask[vi] != 0);
            real_t w_v = pinned ? R(0.0) : (R(1.0) / r_max(s_mv[vi], EPS_SAFE));
            real_t alpha_tilde = att_compliance[k] * inv_dt_sub * inv_dt_sub;
            real_t diag_base = w_v + (has_w6 ? R(0.0) : inv_m_b) + alpha_tilde;
            if (!has_w6 && diag_base <= EPS_PIVOT) continue;
            if (has_w6 && (w_v + alpha_tilde) <= EPS_PIVOT && !is_free) continue;

            real_t r_loc[3] = {
                att_local_offsets[k * 3 + 0],
                att_local_offsets[k * 3 + 1],
                att_local_offsets[k * 3 + 2],
            };
            real_t q_rel[4], R_rel[9];
            qmul(bq, q0_conj, q_rel);
            unit4(q_rel, q_rel);
            qto_mat(q_rel, R_rel);

            real_t I_wb_inv[9], Wvv_cur[9], Wvw_cur[9], Www_cur[9];
            if (has_w6) {
                if (is_free) {
                    cont_rotate_w6_block(R_rel, W0, 0, 0, Wvv_cur);
                    cont_rotate_w6_block(R_rel, W0, 0, 1, Wvw_cur);
                    cont_rotate_w6_block(R_rel, W0, 1, 1, Www_cur);
                } else {
                    #pragma unroll
                    for (int m = 0; m < 9; ++m) { Wvv_cur[m] = R(0.0); Wvw_cur[m] = R(0.0); Www_cur[m] = R(0.0); }
                }
            } else if (is_free) {
                cont_rotate_tensor(R_rel, binvI_0_env + b * 9, I_wb_inv);
            } else {
                #pragma unroll
                for (int m = 0; m < 9; ++m) I_wb_inv[m] = R(0.0);
            }

            real_t r_w[3];
            qrot(bq, r_loc, r_w);
            real_t p_tgt[3] = {bx[0] + r_w[0], bx[1] + r_w[1], bx[2] + r_w[2]};
            real_t C[3] = {s_x[v_off + 0] - p_tgt[0], s_x[v_off + 1] - p_tgt[1], s_x[v_off + 2] - p_tgt[2]};
            real_t Rx[9] = {
                 R(0.0), -r_w[2],  r_w[1],
                 r_w[2],  R(0.0), -r_w[0],
                -r_w[1],  r_w[0],  R(0.0),
            };
            int lam_off = k * 3;
            real_t rhs[3] = {
                -(C[0] + alpha_tilde * lam_att_env[lam_off + 0]),
                -(C[1] + alpha_tilde * lam_att_env[lam_off + 1]),
                -(C[2] + alpha_tilde * lam_att_env[lam_off + 2]),
            };
            real_t d_lam[3];

            if (has_w6) {
                real_t M[9], W_tot[9], W_inv[9];
                cont_mat3_mul(Wvw_cur, Rx, M);
                #pragma unroll
                for (int r = 0; r < 3; ++r)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c)
                        W_tot[r * 3 + c] = Wvv_cur[r * 3 + c] + M[r * 3 + c] + M[c * 3 + r];
                cont_mat3_mul(Www_cur, Rx, M);
                #pragma unroll
                for (int r = 0; r < 3; ++r)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c)
                        W_tot[r * 3 + c] -= Rx[r * 3 + 0] * M[0 * 3 + c]
                                          + Rx[r * 3 + 1] * M[1 * 3 + c]
                                          + Rx[r * 3 + 2] * M[2 * 3 + c];
                real_t diag_v = w_v + alpha_tilde;
                W_tot[0] += diag_v; W_tot[4] += diag_v; W_tot[8] += diag_v;
                W_tot[1] = W_tot[3] = R(0.5) * (W_tot[1] + W_tot[3]);
                W_tot[2] = W_tot[6] = R(0.5) * (W_tot[2] + W_tot[6]);
                W_tot[5] = W_tot[7] = R(0.5) * (W_tot[5] + W_tot[7]);

                real_t w_scale = (W_tot[0] + W_tot[4] + W_tot[8]) / R(3.0);
                if (w_scale <= EPS_PIVOT) continue;
                real_t inv_scale = R(1.0) / w_scale;
                #pragma unroll
                for (int m = 0; m < 9; ++m) M[m] = W_tot[m] * inv_scale;
                if (!cont_inv3x3(M, W_inv)) {
                    M[0] += R(1e-8); M[4] += R(1e-8); M[8] += R(1e-8);
                    if (!cont_inv3x3(M, W_inv)) {
                        d_lam[0] = (W_tot[0] > EPS_PIVOT) ? (rhs[0] / W_tot[0]) : R(0.0);
                        d_lam[1] = (W_tot[4] > EPS_PIVOT) ? (rhs[1] / W_tot[4]) : R(0.0);
                        d_lam[2] = (W_tot[8] > EPS_PIVOT) ? (rhs[2] / W_tot[8]) : R(0.0);
                    } else {
                        #pragma unroll
                        for (int r = 0; r < 3; ++r)
                            d_lam[r] = inv_scale * (W_inv[r*3+0]*rhs[0] + W_inv[r*3+1]*rhs[1] + W_inv[r*3+2]*rhs[2]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r)
                        d_lam[r] = inv_scale * (W_inv[r*3+0]*rhs[0] + W_inv[r*3+1]*rhs[1] + W_inv[r*3+2]*rhs[2]);
                }
            } else {
                real_t tmp[9], rot_t[9], W_norm[9], W_norm_inv[9];
                cont_mat3_mul(I_wb_inv, Rx, tmp);
                cont_mat3_mul(Rx, tmp, rot_t);
                real_t inv_diag = R(1.0) / diag_base;
                #pragma unroll
                for (int m = 0; m < 9; ++m) W_norm[m] = -rot_t[m] * inv_diag;
                W_norm[0] += R(1.0); W_norm[4] += R(1.0); W_norm[8] += R(1.0);
                W_norm[1] = W_norm[3] = R(0.5) * (W_norm[1] + W_norm[3]);
                W_norm[2] = W_norm[6] = R(0.5) * (W_norm[2] + W_norm[6]);
                W_norm[5] = W_norm[7] = R(0.5) * (W_norm[5] + W_norm[7]);
                if (cont_inv3x3(W_norm, W_norm_inv)) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r)
                        d_lam[r] = inv_diag * (W_norm_inv[r*3+0]*rhs[0] + W_norm_inv[r*3+1]*rhs[1] + W_norm_inv[r*3+2]*rhs[2]);
                } else {
                    d_lam[0] = inv_diag * rhs[0];
                    d_lam[1] = inv_diag * rhs[1];
                    d_lam[2] = inv_diag * rhs[2];
                }
            }

            lam_att_env[lam_off + 0] += d_lam[0];
            lam_att_env[lam_off + 1] += d_lam[1];
            lam_att_env[lam_off + 2] += d_lam[2];

            if (w_v > R(0.0)) {
                atomic_add_real(s_x + v_off + 0, w_v * d_lam[0]);
                atomic_add_real(s_x + v_off + 1, w_v * d_lam[1]);
                atomic_add_real(s_x + v_off + 2, w_v * d_lam[2]);
            }

            if (is_free) {
                real_t neg_d[3] = {-d_lam[0], -d_lam[1], -d_lam[2]};
                real_t tau_imp[3], dx_b[3], dth[3];
                cross3(r_w, neg_d, tau_imp);
                if (has_w6) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        dx_b[r] = (Wvv_cur[r*3+0]*neg_d[0] + Wvv_cur[r*3+1]*neg_d[1] + Wvv_cur[r*3+2]*neg_d[2])
                                + (Wvw_cur[r*3+0]*tau_imp[0] + Wvw_cur[r*3+1]*tau_imp[1] + Wvw_cur[r*3+2]*tau_imp[2]);
                        dth[r]  = (Wvw_cur[0*3+r]*neg_d[0] + Wvw_cur[1*3+r]*neg_d[1] + Wvw_cur[2*3+r]*neg_d[2])
                                + (Www_cur[r*3+0]*tau_imp[0] + Www_cur[r*3+1]*tau_imp[1] + Www_cur[r*3+2]*tau_imp[2]);
                    }
                } else {
                    dx_b[0] = inv_m_b * neg_d[0];
                    dx_b[1] = inv_m_b * neg_d[1];
                    dx_b[2] = inv_m_b * neg_d[2];
                    dth[0] = I_wb_inv[0]*tau_imp[0] + I_wb_inv[1]*tau_imp[1] + I_wb_inv[2]*tau_imp[2];
                    dth[1] = I_wb_inv[3]*tau_imp[0] + I_wb_inv[4]*tau_imp[1] + I_wb_inv[5]*tau_imp[2];
                    dth[2] = I_wb_inv[6]*tau_imp[0] + I_wb_inv[7]*tau_imp[1] + I_wb_inv[8]*tau_imp[2];
                }
                bx[0] += dx_b[0]; bx[1] += dx_b[1]; bx[2] += dx_b[2];
                bv[0] += dx_b[0] * inv_dt_sub; bv[1] += dx_b[1] * inv_dt_sub; bv[2] += dx_b[2] * inv_dt_sub;
                real_t bq_next[4];
                qexp_step(bq, dth, R(1.0), bq_next);
                bq[0] = bq_next[0]; bq[1] = bq_next[1]; bq[2] = bq_next[2]; bq[3] = bq_next[3];
                bv[3] += dth[0] * inv_dt_sub; bv[4] += dth[1] * inv_dt_sub; bv[5] += dth[2] * inv_dt_sub;
            }

            real_t F_b[3] = {-d_lam[0] * inv_dt_scale, -d_lam[1] * inv_dt_scale, -d_lam[2] * inv_dt_scale};
            real_t r_tau[3] = {p_tgt[0] - bx0[0], p_tgt[1] - bx0[1], p_tgt[2] - bx0[2]};
            real_t tau_b[3];
            cross3(r_tau, F_b, tau_b);
            w_acc[0] += F_b[0]; w_acc[1] += F_b[1]; w_acc[2] += F_b[2];
            w_acc[3] += tau_b[0]; w_acc[4] += tau_b[1]; w_acc[5] += tau_b[2];

            if (preserve_ang) {
                real_t J_v[3] = {d_lam[0] * inv_dt_sub, d_lam[1] * inv_dt_sub, d_lam[2] * inv_dt_sub};
                real_t stau[3];
                cross3(p_tgt, J_v, stau);
                stau_acc[0] += stau[0]; stau_acc[1] += stau[1]; stau_acc[2] += stau[2];
                simp_acc[0] += J_v[0]; simp_acc[1] += J_v[1]; simp_acc[2] += J_v[2];
            }
        }

        s_bx_cur[b * 3 + 0] = bx[0]; s_bx_cur[b * 3 + 1] = bx[1]; s_bx_cur[b * 3 + 2] = bx[2];
        s_bq_cur[b * 4 + 0] = bq[0]; s_bq_cur[b * 4 + 1] = bq[1]; s_bq_cur[b * 4 + 2] = bq[2]; s_bq_cur[b * 4 + 3] = bq[3];
        if (is_free) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_bv_cur[b * 6 + k] = bv[k];
        }
        real_t* wdst = s_w_out + b * 6;
        #pragma unroll
        for (int k = 0; k < 6; ++k) atomic_add_real(wdst + k, w_acc[k]);
        if (has_att_w_out) {
            real_t* awdst = s_aw_out + b * 6;
            #pragma unroll
            for (int k = 0; k < 6; ++k) atomic_add_real(awdst + k, w_acc[k]);
        }
        if (preserve_ang) {
            atomic_add_real(s_stau + 0, stau_acc[0]); atomic_add_real(s_stau + 1, stau_acc[1]); atomic_add_real(s_stau + 2, stau_acc[2]);
            atomic_add_real(s_stau + 3, simp_acc[0]); atomic_add_real(s_stau + 4, simp_acc[1]); atomic_add_real(s_stau + 5, simp_acc[2]);
        }
    }
}

__device__ __noinline__ void fused_env_apply_substep_wrench(
    int N_b, int tid, real_t dt_tot,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ bq_0_env,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ body_inv_w6_env,
    const real_t* __restrict__ s_bq_cur,
    const real_t* __restrict__ s_sub_w,
    real_t* s_bv_cur
) {
    int bd = blockDim.x;
    for (int b = tid; b < N_b; b += bd) {
        const real_t* w = s_sub_w + b * 6;
        real_t jx = dt_tot * w[0], jy = dt_tot * w[1], jz = dt_tot * w[2];
        real_t tx = dt_tot * w[3], ty = dt_tot * w[4], tz = dt_tot * w[5];
        real_t q0[4] = {bq_0_env[b * 4 + 0], bq_0_env[b * 4 + 1], bq_0_env[b * 4 + 2], bq_0_env[b * 4 + 3]};
        real_t qc[4] = {s_bq_cur[b * 4 + 0], s_bq_cur[b * 4 + 1], s_bq_cur[b * 4 + 2], s_bq_cur[b * 4 + 3]};
        real_t q0c[4], qrel[4], R_rel[9];
        unit4(q0, q0); unit4(qc, qc);
        qconj(q0, q0c); qmul(qc, q0c, qrel); unit4(qrel, qrel);
        qto_mat(qrel, R_rel);

        real_t* bv = s_bv_cur + b * 6;
        if (body_inv_w6_env != nullptr) {
            const real_t* W0 = body_inv_w6_env + b * 36;
            real_t Wvv0[9], Wvw0[9], Www0[9];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    Wvv0[r * 3 + c] = W0[r * 6 + c];
                    Wvw0[r * 3 + c] = W0[r * 6 + (3 + c)];
                    Www0[r * 3 + c] = W0[(3 + r) * 6 + (3 + c)];
                }
            }
            real_t tr = Wvv0[0] + Wvv0[4] + Wvv0[8] + Www0[0] + Www0[4] + Www0[8];
            if (!r_isfinite(tr) || tr <= EPS_PIVOT) continue;
            real_t Wvv[9], Wvw[9], Www[9];
            cont_rotate_tensor(R_rel, Wvv0, Wvv);
            cont_rotate_tensor(R_rel, Wvw0, Wvw);
            cont_rotate_tensor(R_rel, Www0, Www);
            bv[0] += Wvv[0]*jx + Wvv[1]*jy + Wvv[2]*jz + Wvw[0]*tx + Wvw[1]*ty + Wvw[2]*tz;
            bv[1] += Wvv[3]*jx + Wvv[4]*jy + Wvv[5]*jz + Wvw[3]*tx + Wvw[4]*ty + Wvw[5]*tz;
            bv[2] += Wvv[6]*jx + Wvv[7]*jy + Wvv[8]*jz + Wvw[6]*tx + Wvw[7]*ty + Wvw[8]*tz;
            bv[3] += Wvw[0]*jx + Wvw[3]*jy + Wvw[6]*jz + Www[0]*tx + Www[1]*ty + Www[2]*tz;
            bv[4] += Wvw[1]*jx + Wvw[4]*jy + Wvw[7]*jz + Www[3]*tx + Www[4]*ty + Www[5]*tz;
            bv[5] += Wvw[2]*jx + Wvw[5]*jy + Wvw[8]*jz + Www[6]*tx + Www[7]*ty + Www[8]*tz;
            continue;
        }
        real_t mb = body_m_env[b];
        if (mb <= EPS_SAFE || mb >= R(1e12)) continue;
        real_t inv_m = R(1.0) / mb;
        bv[0] += jx * inv_m; bv[1] += jy * inv_m; bv[2] += jz * inv_m;
        real_t Iw[9];
        cont_rotate_tensor(R_rel, binvI_0_env + b * 9, Iw);
        bv[3] += Iw[0] * tx + Iw[1] * ty + Iw[2] * tz;
        bv[4] += Iw[3] * tx + Iw[4] * ty + Iw[5] * tz;
        bv[5] += Iw[6] * tx + Iw[7] * ty + Iw[8] * tz;
    }
}

extern "C" __global__ void soft_tet_xpbd_fused_mega_kernel(
    int B, int V, int T, int n_colors,
    int n_sub, int xpbd_iters,
    int N_b, int N_c, int N_box, int F_s, int E_s,
    int N_att_bodies, int N_att,
    int has_pins, int has_ext_f, int has_att, int use_anp,
    int preserve_ang, int enable_surface_contact, int lam_in_smem,
    int has_att_w_out,
    real_t dt_sub, real_t dt_tot,
    real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    real_t mu, real_t lam_phys,
    real_t xpbd_omega, real_t xpbd_gamma,
    real_t sdf_mu, real_t vertex_radius,
    real_t body_mu, real_t k_user,
    const int* __restrict__ tet_color_offsets,
    const int* __restrict__ tet_color_ids,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ v0_nodal,
    const real_t* __restrict__ v_tet_valence,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ sdf_buf,
    const int* __restrict__ surf_faces,
    const int* __restrict__ surf_edges,
    const int* __restrict__ vert_att_body,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ bv_0,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ body_inv_w6x6,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ lam_D_glb,
    real_t* __restrict__ lam_H_glb,
    real_t* __restrict__ lam_att_glb,
    real_t* __restrict__ wrench_out,
    real_t* __restrict__ att_wrench_out
) {
    int e = blockIdx.x;
    if (e >= B) return;
    int tid = threadIdx.x;
    int bd = blockDim.x;

    extern __shared__ unsigned char smem_raw[];
    size_t off_b = 0;

    real_t* s_x = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    real_t* s_xp = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    real_t* s_mv = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V * sizeof(real_t));
    real_t* s_red = nullptr;
    if (preserve_ang) {
        s_red = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(10 * bd) * sizeof(real_t));
    }
    real_t* s_anp_vol = nullptr;
    real_t* s_anp_denom = nullptr;
    real_t* s_anp_pinc = nullptr;
    real_t* s_lam_anp = nullptr;
    real_t* s_anp_dx = nullptr;
    if (use_anp) {
        s_anp_vol = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V * sizeof(real_t));
        s_anp_denom = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V * sizeof(real_t));
        s_anp_pinc = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V * sizeof(real_t));
        s_lam_anp = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V * sizeof(real_t));
        s_anp_dx = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(3 * V) * sizeof(real_t));
    }
    real_t* lam_d_env = lam_D_glb + (size_t)(e * T) * 9;
    real_t* lam_h_env = lam_H_glb + (size_t)(e * T);
    real_t* lam_att_env = has_att ? (lam_att_glb + (size_t)(e * N_att) * 3) : nullptr;
    if (lam_in_smem) {
        lam_d_env = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(9 * T) * sizeof(real_t));
        lam_h_env = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)T * sizeof(real_t));
        if (has_att) {
            lam_att_env = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(3 * N_att) * sizeof(real_t));
        }
    }
    real_t* s_bx_cur = nullptr;
    real_t* s_bq_cur = nullptr;
    real_t* s_bv_cur = nullptr;
    real_t* s_sub_w = nullptr;
    real_t* s_w_out = nullptr;
    real_t* s_aw_out = nullptr;
    if (N_b > 0) {
        s_bx_cur = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(3 * N_b) * sizeof(real_t));
        s_bq_cur = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(4 * N_b) * sizeof(real_t));
        s_bv_cur = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(6 * N_b) * sizeof(real_t));
        s_sub_w = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(6 * N_b) * sizeof(real_t));
        s_w_out = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(6 * N_b) * sizeof(real_t));
        if (has_att_w_out) {
            s_aw_out = (real_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)(6 * N_b) * sizeof(real_t));
        }
    }
    int* s_vab = nullptr;
    if (has_att) {
        s_vab = (int*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V * sizeof(int));
    }
    uint8_t* s_pin_mask = nullptr;
    if (has_pins) {
        s_pin_mask = (uint8_t*)(smem_raw + off_b); off_b = smem_align8(off_b + (size_t)V);
    }

    __shared__ real_t s_L_start[6];
    __shared__ real_t s_stau[6];
    __shared__ int s_sdf_hit;

    int base_v = e * V;
    real_t* x_env = x + base_v * 3;
    real_t* v_env = v + base_v * 3;
    const real_t* pin_pos_env = has_pins ? (pin_pos + base_v * 3) : nullptr;
    const real_t* ext_f_env = has_ext_f ? (ext_f + base_v * 3) : nullptr;
    const real_t* bx_0_env = (N_b > 0) ? (bx_0 + e * N_b * 3) : nullptr;
    const real_t* bq_0_env = (N_b > 0) ? (bq_0 + e * N_b * 4) : nullptr;
    const real_t* bv_0_env = (N_b > 0) ? (bv_0 + e * N_b * 6) : nullptr;
    const real_t* body_r_env = (N_b > 0) ? (body_r + e * N_b) : nullptr;
    const real_t* body_m_env = (N_b > 0) ? (body_m + e * N_b) : nullptr;
    const real_t* binvI_0_env = (N_b > 0) ? (binvI_0 + e * N_b * 9) : nullptr;
    const real_t* body_inv_w6_env = (N_b > 0 && body_inv_w6x6 != nullptr) ? (body_inv_w6x6 + e * N_b * 36) : nullptr;
    const real_t* cap_a_env = (N_c > 0) ? (cap_a + e * N_c * 3) : nullptr;
    const real_t* cap_b_env = (N_c > 0) ? (cap_b + e * N_c * 3) : nullptr;
    const real_t* box_p_env = (N_box > 0) ? (box_p + e * N_box * 3) : nullptr;
    const real_t* box_q_env = (N_box > 0) ? (box_q + e * N_box * 4) : nullptr;

    // Prologue: load env data into shared memory
    for (int i = tid; i < 3 * V; i += bd) s_x[i] = x_env[i];
    for (int i = tid; i < V; i += bd) {
        s_mv[i] = m_v[i];
        if (has_pins) s_pin_mask[i] = pin_mask[base_v + i];
        if (has_att) s_vab[i] = vert_att_body[i];
    }
    if (N_b > 0) {
        for (int i = tid; i < 3 * N_b; i += bd) s_bx_cur[i] = bx_0_env[i];
        for (int i = tid; i < 4 * N_b; i += bd) s_bq_cur[i] = bq_0_env[i];
        for (int i = tid; i < 6 * N_b; i += bd) {
            s_bv_cur[i] = bv_0_env[i];
            s_w_out[i] = R(0.0);
            if (has_att_w_out) s_aw_out[i] = R(0.0);
        }
    }
    __syncthreads();

    int use_elem_vol = use_anp ? 0 : 1;
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t max_sp2 = max_speed * max_speed;

    for (int sub = 0; sub < n_sub; ++sub) {
        if (preserve_ang) {
            fused_env_ang_mom_start(
                e, V, tid, dt_sub, gx, gy, gz, has_ext_f,
                s_mv, ext_f_env, s_x, v_env, s_red, s_L_start, s_stau, &s_sdf_hit
            );
        } else if (tid == 0) {
            s_sdf_hit = 0;
            #pragma unroll
            for (int k = 0; k < 6; ++k) s_stau[k] = R(0.0);
        }

        if (N_b > 0) {
            for (int i = tid; i < 6 * N_b; i += bd) s_sub_w[i] = R(0.0);
            for (int b = tid; b < N_b; b += bd) {
                s_bx_cur[b * 3 + 0] += dt_sub * s_bv_cur[b * 6 + 0];
                s_bx_cur[b * 3 + 1] += dt_sub * s_bv_cur[b * 6 + 1];
                s_bx_cur[b * 3 + 2] += dt_sub * s_bv_cur[b * 6 + 2];
                real_t q[4] = {s_bq_cur[b * 4 + 0], s_bq_cur[b * 4 + 1], s_bq_cur[b * 4 + 2], s_bq_cur[b * 4 + 3]};
                real_t qn[4];
                qexp_step(q, s_bv_cur + b * 6 + 3, dt_sub, qn);
                s_bq_cur[b * 4 + 0] = qn[0]; s_bq_cur[b * 4 + 1] = qn[1];
                s_bq_cur[b * 4 + 2] = qn[2]; s_bq_cur[b * 4 + 3] = qn[3];
            }
        }

        for (int i = tid; i < 9 * T; i += bd) lam_d_env[i] = R(0.0);
        for (int i = tid; i < T; i += bd) lam_h_env[i] = R(0.0);
        if (use_anp) {
            for (int i = tid; i < V; i += bd) s_lam_anp[i] = R(0.0);
        }
        if (has_att) {
            for (int i = tid; i < 3 * N_att; i += bd) lam_att_env[i] = R(0.0);
        }

        for (int vi = tid; vi < V; vi += bd) {
            int vo = vi * 3;
            if (has_pins && s_pin_mask[vi] != 0) {
                real_t px = pin_pos_env[vo + 0], py = pin_pos_env[vo + 1], pz = pin_pos_env[vo + 2];
                s_xp[vo + 0] = px; s_xp[vo + 1] = py; s_xp[vo + 2] = pz;
                s_x[vo + 0] = px; s_x[vo + 1] = py; s_x[vo + 2] = pz;
                v_env[vo + 0] = R(0.0); v_env[vo + 1] = R(0.0); v_env[vo + 2] = R(0.0);
                continue;
            }
            real_t x0 = s_x[vo + 0], y0 = s_x[vo + 1], z0 = s_x[vo + 2];
            s_xp[vo + 0] = x0; s_xp[vo + 1] = y0; s_xp[vo + 2] = z0;
            real_t m = r_max(s_mv[vi], EPS_SAFE);
            real_t inv_m = R(1.0) / m;
            real_t fx = m * gx + (has_ext_f ? ext_f_env[vo + 0] : R(0.0));
            real_t fy = m * gy + (has_ext_f ? ext_f_env[vo + 1] : R(0.0));
            real_t fz = m * gz + (has_ext_f ? ext_f_env[vo + 2] : R(0.0));
            real_t vx = (v_env[vo + 0] + dt_sub * fx * inv_m) * damp;
            real_t vy = (v_env[vo + 1] + dt_sub * fy * inv_m) * damp;
            real_t vz = (v_env[vo + 2] + dt_sub * fz * inv_m) * damp;
            if (max_speed > R(0.0)) {
                real_t sp2 = vx * vx + vy * vy + vz * vz;
                if (sp2 > max_sp2) {
                    real_t sc = max_speed / r_sqrt(sp2);
                    vx *= sc; vy *= sc; vz *= sc;
                }
            }
            s_x[vo + 0] = x0 + dt_sub * vx;
            s_x[vo + 1] = y0 + dt_sub * vy;
            s_x[vo + 2] = z0 + dt_sub * vz;
        }
        __syncthreads();

        for (int it = 0; it < xpbd_iters; ++it) {
            for (int c = 0; c < n_colors; ++c) {
                int c0 = tet_color_offsets[c];
                int c1 = tet_color_offsets[c + 1];
                for (int idx = c0 + tid; idx < c1; idx += bd) {
                    int t = tet_color_ids[idx];
                    soft_tet_xpbd_solve_one_tet(
                        t, mu, lam_phys, xpbd_omega, xpbd_gamma, dt_sub,
                        has_pins, use_elem_vol,
                        tets, Bm, V0, s_mv, s_pin_mask,
                        s_xp, s_x, lam_d_env + t * 9, lam_h_env + t
                    );
                }
                __syncthreads();
            }

            if (use_anp && lam_phys > R(0.0) && T > 0) {
                real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
                real_t inv6 = R(1.0) / R(6.0);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int vi = tid; vi < V; vi += bd) {
                        s_anp_vol[vi] = R(0.0);
                        s_anp_denom[vi] = R(0.0);
                    }
                    __syncthreads();
                    for (int t = tid; t < T; t += bd) {
                        int i0 = tets[t * 4 + 0], i1 = tets[t * 4 + 1], i2 = tets[t * 4 + 2], i3 = tets[t * 4 + 3];
                        int o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3, o3 = i3 * 3;
                        real_t e1[3] = {s_x[o1+0]-s_x[o0+0], s_x[o1+1]-s_x[o0+1], s_x[o1+2]-s_x[o0+2]};
                        real_t e2[3] = {s_x[o2+0]-s_x[o0+0], s_x[o2+1]-s_x[o0+1], s_x[o2+2]-s_x[o0+2]};
                        real_t e3[3] = {s_x[o3+0]-s_x[o0+0], s_x[o3+1]-s_x[o0+1], s_x[o3+2]-s_x[o0+2]};
                        real_t c1[3], c2[3], c3[3];
                        cross3(e2, e3, c1); cross3(e3, e1, c2); cross3(e1, e2, c3);
                        real_t qv = R(0.25) * dot3(e1, c1) * inv6;
                        real_t g1[3] = {c1[0]*inv6, c1[1]*inv6, c1[2]*inv6};
                        real_t g2[3] = {c2[0]*inv6, c2[1]*inv6, c2[2]*inv6};
                        real_t g3[3] = {c3[0]*inv6, c3[1]*inv6, c3[2]*inv6};
                        real_t g0[3] = {-(g1[0]+g2[0]+g3[0]), -(g1[1]+g2[1]+g3[1]), -(g1[2]+g2[2]+g3[2])};
                        real_t w0 = (has_pins && s_pin_mask[i0] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i0], EPS_SAFE));
                        real_t w1 = (has_pins && s_pin_mask[i1] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i1], EPS_SAFE));
                        real_t w2 = (has_pins && s_pin_mask[i2] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i2], EPS_SAFE));
                        real_t w3 = (has_pins && s_pin_mask[i3] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i3], EPS_SAFE));
                        real_t s_tet = R(0.25) * (
                            v_tet_valence[i0]*w0*dot3(g0,g0) + v_tet_valence[i1]*w1*dot3(g1,g1)
                          + v_tet_valence[i2]*w2*dot3(g2,g2) + v_tet_valence[i3]*w3*dot3(g3,g3)
                        );
                        atomic_add_real(s_anp_vol + i0, qv); atomic_add_real(s_anp_vol + i1, qv);
                        atomic_add_real(s_anp_vol + i2, qv); atomic_add_real(s_anp_vol + i3, qv);
                        atomic_add_real(s_anp_denom + i0, s_tet); atomic_add_real(s_anp_denom + i1, s_tet);
                        atomic_add_real(s_anp_denom + i2, s_tet); atomic_add_real(s_anp_denom + i3, s_tet);
                    }
                    __syncthreads();
                    for (int vi = tid; vi < V; vi += bd) {
                        real_t v0 = r_max(v0_nodal[vi], R(1e-18));
                        real_t C_i = (s_anp_vol[vi] / v0) - R(1.0);
                        real_t alpha_t = R(1.0) / r_max(lam_phys * v0 * dt2, R(1e-24));
                        real_t ad = s_anp_denom[vi];
                        real_t denom = (ad / (v0 * v0)) + alpha_t;
                        real_t l_prev = s_lam_anp[vi];
                        real_t d_lam = R(0.0);
                        if (r_isfinite(denom) && denom > R(1e-30) && ad > R(1e-30)) {
                            d_lam = R(1.4) * (-(C_i + alpha_t * l_prev)) / denom;
                            if (!r_isfinite(d_lam)) d_lam = R(0.0);
                        }
                        s_lam_anp[vi] = l_prev + d_lam;
                        s_anp_pinc[vi] = d_lam / v0;
                    }
                    __syncthreads();
                    for (int i = tid; i < 3 * V; i += bd) s_anp_dx[i] = R(0.0);
                    __syncthreads();
                    for (int t = tid; t < T; t += bd) {
                        int i0 = tets[t * 4 + 0], i1 = tets[t * 4 + 1], i2 = tets[t * 4 + 2], i3 = tets[t * 4 + 3];
                        real_t p_avg = R(0.25) * (s_anp_pinc[i0] + s_anp_pinc[i1] + s_anp_pinc[i2] + s_anp_pinc[i3]);
                        if (!r_isfinite(p_avg) || r_abs(p_avg) <= R(1e-30)) continue;
                        int o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3, o3 = i3 * 3;
                        real_t e1[3] = {s_x[o1+0]-s_x[o0+0], s_x[o1+1]-s_x[o0+1], s_x[o1+2]-s_x[o0+2]};
                        real_t e2[3] = {s_x[o2+0]-s_x[o0+0], s_x[o2+1]-s_x[o0+1], s_x[o2+2]-s_x[o0+2]};
                        real_t e3[3] = {s_x[o3+0]-s_x[o0+0], s_x[o3+1]-s_x[o0+1], s_x[o3+2]-s_x[o0+2]};
                        real_t c1[3], c2[3], c3[3];
                        cross3(e2, e3, c1); cross3(e3, e1, c2); cross3(e1, e2, c3);
                        real_t g1[3] = {c1[0]*inv6, c1[1]*inv6, c1[2]*inv6};
                        real_t g2[3] = {c2[0]*inv6, c2[1]*inv6, c2[2]*inv6};
                        real_t g3[3] = {c3[0]*inv6, c3[1]*inv6, c3[2]*inv6};
                        real_t g0[3] = {-(g1[0]+g2[0]+g3[0]), -(g1[1]+g2[1]+g3[1]), -(g1[2]+g2[2]+g3[2])};
                        real_t w0 = (has_pins && s_pin_mask[i0] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i0], EPS_SAFE));
                        real_t w1 = (has_pins && s_pin_mask[i1] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i1], EPS_SAFE));
                        real_t w2 = (has_pins && s_pin_mask[i2] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i2], EPS_SAFE));
                        real_t w3 = (has_pins && s_pin_mask[i3] != 0) ? R(0.0) : (R(1.0) / r_max(s_mv[i3], EPS_SAFE));
                        #pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            if (w0 > R(0.0)) atomic_add_real(s_anp_dx + o0 + r, w0 * p_avg * g0[r]);
                            if (w1 > R(0.0)) atomic_add_real(s_anp_dx + o1 + r, w1 * p_avg * g1[r]);
                            if (w2 > R(0.0)) atomic_add_real(s_anp_dx + o2 + r, w2 * p_avg * g2[r]);
                            if (w3 > R(0.0)) atomic_add_real(s_anp_dx + o3 + r, w3 * p_avg * g3[r]);
                        }
                    }
                    __syncthreads();
                    for (int i = tid; i < 3 * V; i += bd) s_x[i] += s_anp_dx[i];
                    __syncthreads();
                }
            }

            fused_env_sdf_and_vertex_contact(
                e, V, N_b, N_c, N_box, tid,
                dt_sub, dt_tot, sdf_mu, vertex_radius, body_mu, k_user,
                has_pins, has_att, preserve_ang,
                s_mv, s_pin_mask, pin_pos_env, s_vab, sdf_buf,
                bx_0_env, s_bx_cur, s_bv_cur, body_r_env, body_m_env,
                cap_a_env, cap_b_env, cap_r, cap_owner,
                box_p_env, box_q_env, box_h, box_owner,
                s_xp, s_x, s_w_out, s_sub_w, s_stau, &s_sdf_hit
            );
            __syncthreads();

            if (enable_surface_contact && N_b > 0 && (N_c > 0 || N_box > 0)) {
                if (F_s > 0) {
                    fused_env_surface_vf_contact(
                        F_s, N_b, N_c, N_box, tid,
                        dt_sub, dt_tot, vertex_radius, body_mu, k_user,
                        has_pins, has_att, preserve_ang,
                        surf_faces, s_mv, s_pin_mask, s_vab,
                        bx_0_env, s_bx_cur, s_bv_cur, body_m_env,
                        bq_0_env, s_bq_cur, binvI_0_env,
                        cap_a_env, cap_b_env, cap_r, cap_owner,
                        box_p_env, box_q_env, box_h, box_owner,
                        s_xp, s_x, s_w_out, s_sub_w, s_stau
                    );
                    __syncthreads();
                }
                if (E_s > 0) {
                    fused_env_surface_ee_contact(
                        E_s, N_b, N_c, N_box, tid,
                        dt_sub, dt_tot, vertex_radius, body_mu, k_user,
                        has_pins, has_att, preserve_ang,
                        surf_edges, s_mv, s_pin_mask, s_vab,
                        bx_0_env, s_bx_cur, s_bv_cur, body_m_env,
                        bq_0_env, s_bq_cur, binvI_0_env,
                        cap_a_env, cap_b_env, cap_r, cap_owner,
                        box_p_env, box_q_env, box_h, box_owner,
                        s_xp, s_x, s_w_out, s_sub_w, s_stau
                    );
                    __syncthreads();
                }
            }

            if (has_att && N_b > 0 && N_att_bodies > 0) {
                fused_env_attachments(
                    N_b, N_att_bodies, tid, dt_sub, dt_tot,
                    has_pins, has_att_w_out, preserve_ang,
                    s_mv, s_pin_mask,
                    att_body_ids, att_body_offsets, att_vert_ids,
                    att_local_offsets, att_compliance, body_m_env,
                    bx_0_env, bq_0_env, binvI_0_env, body_inv_w6_env,
                    s_bx_cur, s_bq_cur, s_bv_cur, lam_att_env,
                    s_x, s_w_out, s_aw_out, s_stau
                );
                __syncthreads();
            }
        }

        for (int vi = tid; vi < V; vi += bd) {
            int vo = vi * 3;
            if (has_pins && s_pin_mask[vi] != 0) {
                s_x[vo + 0] = pin_pos_env[vo + 0];
                s_x[vo + 1] = pin_pos_env[vo + 1];
                s_x[vo + 2] = pin_pos_env[vo + 2];
                v_env[vo + 0] = R(0.0); v_env[vo + 1] = R(0.0); v_env[vo + 2] = R(0.0);
                continue;
            }
            real_t vx = (s_x[vo + 0] - s_xp[vo + 0]) * inv_dt;
            real_t vy = (s_x[vo + 1] - s_xp[vo + 1]) * inv_dt;
            real_t vz = (s_x[vo + 2] - s_xp[vo + 2]) * inv_dt;
            if (max_speed > R(0.0)) {
                real_t sp2 = vx * vx + vy * vy + vz * vz;
                if (sp2 > max_sp2) {
                    real_t sc = max_speed / r_sqrt(sp2);
                    vx *= sc; vy *= sc; vz *= sc;
                }
            }
            v_env[vo + 0] = vx; v_env[vo + 1] = vy; v_env[vo + 2] = vz;
        }
        __syncthreads();

        if (preserve_ang && s_sdf_hit == 0) {
            fused_env_ang_fix(V, tid, s_mv, s_L_start, s_stau, s_x, v_env, s_red);
            __syncthreads();
        }
        if (N_b > 0) {
            fused_env_apply_substep_wrench(
                N_b, tid, dt_tot, body_m_env, bq_0_env, binvI_0_env, body_inv_w6_env,
                s_bq_cur, s_sub_w, s_bv_cur
            );
            __syncthreads();
        }
    }

    // Epilogue: write final positions and reaction wrenches back to DRAM
    for (int i = tid; i < 3 * V; i += bd) x_env[i] = s_x[i];
    if (N_b > 0) {
        real_t* w_dst = wrench_out + e * N_b * 6;
        real_t* aw_dst = has_att_w_out ? (att_wrench_out + e * N_b * 6) : nullptr;
        for (int i = tid; i < 6 * N_b; i += bd) {
            w_dst[i] = s_w_out[i];
            if (has_att_w_out) aw_dst[i] = s_aw_out[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 1-Thread-Per-Env Warp-Coherent SoA Fused XPBD Kernel (Zero Barriers/Atomics)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void env_soa_solve_one_tet(
    int e, int B, int t, int first_iter,
    real_t mu, real_t lam_phys,
    real_t xpbd_omega, real_t xpbd_gamma, real_t dt_sub,
    int has_pins,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask_env,
    const real_t* __restrict__ xp_soa,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ lam_d_soa,
    real_t* __restrict__ lam_h_soa
) {
    int i0 = tets[t * 4 + 0];
    int i1 = tets[t * 4 + 1];
    int i2 = tets[t * 4 + 2];
    int i3 = tets[t * 4 + 3];

    real_t w0 = (has_pins && pin_mask_env[i0] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i0], EPS_SAFE));
    real_t w1 = (has_pins && pin_mask_env[i1] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i1], EPS_SAFE));
    real_t w2 = (has_pins && pin_mask_env[i2] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i2], EPS_SAFE));
    real_t w3 = (has_pins && pin_mask_env[i3] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i3], EPS_SAFE));
    if (w0 + w1 + w2 + w3 <= EPS_PIVOT) {
        if (first_iter) {
            int ld_base = t * 9 * B + e;
            #pragma unroll
            for (int k = 0; k < 9; ++k) lam_d_soa[ld_base + k * B] = R(0.0);
            lam_h_soa[t * B + e] = R(0.0);
        }
        return;
    }

    int o0 = i0 * 3 * B + e;
    int o1 = i1 * 3 * B + e;
    int o2 = i2 * 3 * B + e;
    int o3 = i3 * 3 * B + e;

    real_t x0[3] = {x_soa[o0], x_soa[o0 + B], x_soa[o0 + 2 * B]};
    real_t x1[3] = {x_soa[o1], x_soa[o1 + B], x_soa[o1 + 2 * B]};
    real_t x2[3] = {x_soa[o2], x_soa[o2 + B], x_soa[o2 + 2 * B]};
    real_t x3[3] = {x_soa[o3], x_soa[o3 + B], x_soa[o3 + 2 * B]};

    real_t xp0[3], xp1[3], xp2[3], xp3[3];
    if (xpbd_gamma > R(0.0)) {
        xp0[0] = xp_soa[o0]; xp0[1] = xp_soa[o0 + B]; xp0[2] = xp_soa[o0 + 2 * B];
        xp1[0] = xp_soa[o1]; xp1[1] = xp_soa[o1 + B]; xp1[2] = xp_soa[o1 + 2 * B];
        xp2[0] = xp_soa[o2]; xp2[1] = xp_soa[o2 + B]; xp2[2] = xp_soa[o2 + 2 * B];
        xp3[0] = xp_soa[o3]; xp3[1] = xp_soa[o3 + B]; xp3[2] = xp_soa[o3 + 2 * B];
    }

    const real_t* Bmt_g = Bm + t * 9;
    real_t Bmt[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) Bmt[k] = Bmt_g[k];

    real_t G1[3] = {Bmt[0], Bmt[1], Bmt[2]};
    real_t G2[3] = {Bmt[3], Bmt[4], Bmt[5]};
    real_t G3[3] = {Bmt[6], Bmt[7], Bmt[8]};
    real_t G0[3] = {-(G1[0] + G2[0] + G3[0]), -(G1[1] + G2[1] + G3[1]), -(G1[2] + G2[2] + G3[2])};

    real_t vol = V0[t];
    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t g_fac = R(1.0) + xpbd_gamma;

    int ld_base = t * 9 * B + e;
    if (mu > R(0.0)) {
        real_t Ds[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            Ds[r * 3 + 0] = x1[r] - x0[r];
            Ds[r * 3 + 1] = x2[r] - x0[r];
            Ds[r * 3 + 2] = x3[r] - x0[r];
        }
        real_t F[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                             + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                             + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            }
        }
        real_t R_rot[9];
        cont_polar_so3_fast_r(F, R_rot);

        real_t MC[9];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                MC[a * 3 + b] = w0 * G0[a] * G0[b] + w1 * G1[a] * G1[b] + w2 * G2[a] * G2[b] + w3 * G3[a] * G3[b];
            }
        }
        real_t alpha_C = R(1.0) / r_max(R(2.0) * mu * vol * dt2, R(1e-24));
        real_t A[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) A[k] = g_fac * MC[k];
        A[0] += alpha_C;
        A[4] += alpha_C;
        A[8] += alpha_C;

        real_t a_scale = (A[0] + A[4] + A[8]) * (R(1.0) / R(3.0));
        real_t A_norm[9], A_norm_inv[9];
        bool inv_ok = false;
        real_t inv_scale = R(0.0);
        if (r_isfinite(a_scale) && a_scale > EPS_PIVOT) {
            inv_scale = R(1.0) / a_scale;
            #pragma unroll
            for (int k = 0; k < 9; ++k) A_norm[k] = A[k] * inv_scale;
            inv_ok = cont_inv3x3(A_norm, A_norm_inv);
        }

        if (inv_ok) {
            real_t dF_sym[9];
            if (xpbd_gamma > R(0.0)) {
                real_t Ds_p[9];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    Ds_p[r * 3 + 0] = xp1[r] - xp0[r];
                    Ds_p[r * 3 + 1] = xp2[r] - xp0[r];
                    Ds_p[r * 3 + 2] = xp3[r] - xp0[r];
                }
                real_t dF[9];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        real_t fp = Ds_p[r * 3 + 0] * Bmt[0 * 3 + c]
                                  + Ds_p[r * 3 + 1] * Bmt[1 * 3 + c]
                                  + Ds_p[r * 3 + 2] * Bmt[2 * 3 + c];
                        dF[r * 3 + c] = F[r * 3 + c] - fp;
                    }
                }
                real_t E_inc[9];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        E_inc[i * 3 + j] = R_rot[0 * 3 + i] * dF[0 * 3 + j]
                                         + R_rot[1 * 3 + i] * dF[1 * 3 + j]
                                         + R_rot[2 * 3 + i] * dF[2 * 3 + j];
                    }
                }
                real_t S_inc[9];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        S_inc[i * 3 + j] = R(0.5) * (E_inc[i * 3 + j] + E_inc[j * 3 + i]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        dF_sym[r * 3 + c] = R_rot[r * 3 + 0] * S_inc[0 * 3 + c]
                                          + R_rot[r * 3 + 1] * S_inc[1 * 3 + c]
                                          + R_rot[r * 3 + 2] * S_inc[2 * 3 + c];
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 9; ++k) dF_sym[k] = R(0.0);
            }

            real_t om_sc = xpbd_omega * inv_scale;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                int r_off = ld_base + (r * 3) * B;
                real_t lF0 = first_iter ? R(0.0) : lam_d_soa[r_off];
                real_t lF1 = first_iter ? R(0.0) : lam_d_soa[r_off + B];
                real_t lF2 = first_iter ? R(0.0) : lam_d_soa[r_off + 2 * B];
                real_t b[3] = {
                    -((F[r * 3 + 0] - R_rot[r * 3 + 0]) + alpha_C * lF0 + xpbd_gamma * dF_sym[r * 3 + 0]),
                    -((F[r * 3 + 1] - R_rot[r * 3 + 1]) + alpha_C * lF1 + xpbd_gamma * dF_sym[r * 3 + 1]),
                    -((F[r * 3 + 2] - R_rot[r * 3 + 2]) + alpha_C * lF2 + xpbd_gamma * dF_sym[r * 3 + 2]),
                };
                real_t dl[3] = {
                    om_sc * (A_norm_inv[0] * b[0] + A_norm_inv[1] * b[1] + A_norm_inv[2] * b[2]),
                    om_sc * (A_norm_inv[3] * b[0] + A_norm_inv[4] * b[1] + A_norm_inv[5] * b[2]),
                    om_sc * (A_norm_inv[6] * b[0] + A_norm_inv[7] * b[1] + A_norm_inv[8] * b[2]),
                };
                if (r_isfinite(dl[0]) && r_isfinite(dl[1]) && r_isfinite(dl[2])) {
                    lam_d_soa[r_off]         = lF0 + dl[0];
                    lam_d_soa[r_off + B]     = lF1 + dl[1];
                    lam_d_soa[r_off + 2 * B] = lF2 + dl[2];
                    if (w0 > R(0.0)) x0[r] += w0 * dot3(dl, G0);
                    if (w1 > R(0.0)) x1[r] += w1 * dot3(dl, G1);
                    if (w2 > R(0.0)) x2[r] += w2 * dot3(dl, G2);
                    if (w3 > R(0.0)) x3[r] += w3 * dot3(dl, G3);
                } else if (first_iter) {
                    lam_d_soa[r_off]         = R(0.0);
                    lam_d_soa[r_off + B]     = R(0.0);
                    lam_d_soa[r_off + 2 * B] = R(0.0);
                }
            }
        } else if (first_iter) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) lam_d_soa[ld_base + k * B] = R(0.0);
        }
    } else if (first_iter) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) lam_d_soa[ld_base + k * B] = R(0.0);
    }

    int lh_idx = t * B + e;
    if (lam_phys > R(0.0)) {
        real_t Ds[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            Ds[r * 3 + 0] = x1[r] - x0[r];
            Ds[r * 3 + 1] = x2[r] - x0[r];
            Ds[r * 3 + 2] = x3[r] - x0[r];
        }
        real_t F[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                             + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                             + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            }
        }
        real_t f0[3] = {F[0], F[3], F[6]};
        real_t f1[3] = {F[1], F[4], F[7]};
        real_t f2[3] = {F[2], F[5], F[8]};
        real_t c0[3], c1[3], c2[3];
        cross3(f1, f2, c0);
        cross3(f2, f0, c1);
        cross3(f0, f1, c2);
        real_t J = dot3(f0, c0);

        real_t gH1[3], gH2[3], gH3[3], gH0[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            gH1[r] = c0[r] * G1[0] + c1[r] * G1[1] + c2[r] * G1[2];
            gH2[r] = c0[r] * G2[0] + c1[r] * G2[1] + c2[r] * G2[2];
            gH3[r] = c0[r] * G3[0] + c1[r] * G3[1] + c2[r] * G3[2];
            gH0[r] = -(gH1[r] + gH2[r] + gH3[r]);
        }

        real_t mH = w0 * dot3(gH0, gH0) + w1 * dot3(gH1, gH1) + w2 * dot3(gH2, gH2) + w3 * dot3(gH3, gH3);
        real_t alpha_H = R(1.0) / r_max(lam_phys * vol * dt2, R(1e-24));
        real_t dgH = R(0.0);
        if (xpbd_gamma > R(0.0)) {
            real_t dx0[3] = {x0[0] - xp0[0], x0[1] - xp0[1], x0[2] - xp0[2]};
            real_t dx1[3] = {x1[0] - xp1[0], x1[1] - xp1[1], x1[2] - xp1[2]};
            real_t dx2[3] = {x2[0] - xp2[0], x2[1] - xp2[1], x2[2] - xp2[2]};
            real_t dx3[3] = {x3[0] - xp3[0], x3[1] - xp3[1], x3[2] - xp3[2]};
            dgH = dot3(gH0, dx0) + dot3(gH1, dx1) + dot3(gH2, dx2) + dot3(gH3, dx3);
        }

        real_t lH = first_iter ? R(0.0) : lam_h_soa[lh_idx];
        real_t denom = g_fac * mH + alpha_H;
        bool h_ok = false;
        if (r_isfinite(denom) && denom > EPS_PIVOT) {
            real_t d_lH = xpbd_omega * (-((J - R(1.0)) + alpha_H * lH + xpbd_gamma * dgH)) / denom;
            if (r_isfinite(d_lH)) {
                lam_h_soa[lh_idx] = lH + d_lH;
                h_ok = true;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    if (w0 > R(0.0)) x0[r] += w0 * d_lH * gH0[r];
                    if (w1 > R(0.0)) x1[r] += w1 * d_lH * gH1[r];
                    if (w2 > R(0.0)) x2[r] += w2 * d_lH * gH2[r];
                    if (w3 > R(0.0)) x3[r] += w3 * d_lH * gH3[r];
                }
            }
        }
        if (!h_ok && first_iter) {
            lam_h_soa[lh_idx] = R(0.0);
        }
    } else if (first_iter) {
        lam_h_soa[lh_idx] = R(0.0);
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (w0 > R(0.0)) x_soa[o0 + r * B] = x0[r];
        if (w1 > R(0.0)) x_soa[o1 + r * B] = x1[r];
        if (w2 > R(0.0)) x_soa[o2 + r * B] = x2[r];
        if (w3 > R(0.0)) x_soa[o3 + r * B] = x3[r];
    }
}

__device__ __noinline__ void env_soa_sdf_and_sphere_contact(
    int e, int B, int V, int N_b,
    real_t dt_sub, real_t dt_tot,
    real_t sdf_mu, real_t vertex_radius,
    real_t body_mu, real_t k_user,
    int has_pins, int has_att,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask_env,
    const real_t* __restrict__ pin_pos_env,
    const int* __restrict__ vert_att_body,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ bx_0_env,
    const real_t* __restrict__ bx_cur_soa,
    const real_t* __restrict__ bv_cur_soa,
    const real_t* __restrict__ body_r_env,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ xp_soa,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ w_out_soa,
    real_t* __restrict__ sub_w_soa
) {
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub / r_max(dt_tot, R(1e-12));
    for (int vi = 0; vi < V; ++vi) {
        int o_soa = vi * 3 * B + e;
        if (has_pins && pin_mask_env[vi] != 0) {
            int po = vi * 3;
            x_soa[o_soa]         = pin_pos_env[po + 0];
            x_soa[o_soa + B]     = pin_pos_env[po + 1];
            x_soa[o_soa + 2 * B] = pin_pos_env[po + 2];
            continue;
        }
        real_t px[3] = {x_soa[o_soa], x_soa[o_soa + B], x_soa[o_soa + 2 * B]};
        real_t xp[3] = {xp_soa[o_soa], xp_soa[o_soa + B], xp_soa[o_soa + 2 * B]};
        real_t m_i = r_max(m_v[vi], EPS_SAFE);

        if (N_b > 0) {
            int att_b = has_att ? vert_att_body[vi] : -1;
            for (int b = 0; b < N_b; ++b) {
                if (b == att_b) continue;
                real_t rb = body_r_env[b];
                if (rb <= R(0.0)) continue;
                int bx_off = b * 3 * B + e;
                int bv_off = b * 6 * B + e;
                real_t bx[3] = {bx_cur_soa[bx_off], bx_cur_soa[bx_off + B], bx_cur_soa[bx_off + 2 * B]};
                real_t bv_lin[3] = {bv_cur_soa[bv_off], bv_cur_soa[bv_off + B], bv_cur_soa[bv_off + 2 * B]};
                real_t bv_ang[3] = {bv_cur_soa[bv_off + 3 * B], bv_cur_soa[bv_off + 4 * B], bv_cur_soa[bv_off + 5 * B]};
                const real_t* bx0 = bx_0_env + b * 3;
                real_t mb = body_m_env[b];
                real_t dx_h[3], pc[3];
                if (eval_xpbd_rigid_contact_disp(
                        px, xp, m_i, vertex_radius,
                        bx, bv_lin, bv_ang, bx, rb, mb,
                        dt_sub, body_mu, k_user, dx_h, pc)) {
                    px[0] += dx_h[0]; px[1] += dx_h[1]; px[2] += dx_h[2];
                    real_t F_b[3] = {
                        -dx_h[0] * m_i * inv_dt_scale,
                        -dx_h[1] * m_i * inv_dt_scale,
                        -dx_h[2] * m_i * inv_dt_scale,
                    };
                    real_t r0[3] = {pc[0] - bx0[0], pc[1] - bx0[1], pc[2] - bx0[2]};
                    real_t rc_lev[3] = {pc[0] - bx[0], pc[1] - bx[1], pc[2] - bx[2]};
                    real_t tau0[3], tauc[3];
                    cross3(r0, F_b, tau0);
                    cross3(rc_lev, F_b, tauc);
                    w_out_soa[bv_off + 0 * B] += F_b[0];
                    w_out_soa[bv_off + 1 * B] += F_b[1];
                    w_out_soa[bv_off + 2 * B] += F_b[2];
                    w_out_soa[bv_off + 3 * B] += tau0[0];
                    w_out_soa[bv_off + 4 * B] += tau0[1];
                    w_out_soa[bv_off + 5 * B] += tau0[2];
                    sub_w_soa[bv_off + 0 * B] += F_b[0];
                    sub_w_soa[bv_off + 1 * B] += F_b[1];
                    sub_w_soa[bv_off + 2 * B] += F_b[2];
                    sub_w_soa[bv_off + 3 * B] += tauc[0];
                    sub_w_soa[bv_off + 4 * B] += tauc[1];
                    sub_w_soa[bv_off + 5 * B] += tauc[2];
                }
            }
        }

        SdfHit hit = sdf_world_query(px[0], px[1], px[2], sdf_buf);
        real_t pen = vertex_radius - hit.phi;
        if (pen > R(0.0)) {
            real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
            px[0] += pen * nx;
            px[1] += pen * ny;
            px[2] += pen * nz;
            real_t dx[3] = {px[0] - xp[0], px[1] - xp[1], px[2] - xp[2]};
            real_t dn = dx[0] * nx + dx[1] * ny + dx[2] * nz;
            real_t dtx = dx[0] - dn * nx;
            real_t dty = dx[1] - dn * ny;
            real_t dtz = dx[2] - dn * nz;
            real_t dt_mag = r_sqrt(dtx * dtx + dty * dty + dtz * dtz);
            if (sdf_mu > R(0.0) && dt_mag > EPS_SAFE) {
                real_t fric = r_min(sdf_mu * pen, dt_mag);
                real_t sc = -fric / dt_mag;
                px[0] += sc * dtx;
                px[1] += sc * dty;
                px[2] += sc * dtz;
            }
        }
        x_soa[o_soa]         = px[0];
        x_soa[o_soa + B]     = px[1];
        x_soa[o_soa + 2 * B] = px[2];
    }
}

__device__ __noinline__ void env_soa_attachments(
    int e, int B, int N_b, int N_att_bodies, int first_iter,
    real_t dt_sub, real_t dt_tot,
    int has_pins, int has_att_w_out,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask_env,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ bx_0_env,
    const real_t* __restrict__ bq_0_env,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ body_inv_w6_env,
    real_t* __restrict__ bx_cur_soa,
    real_t* __restrict__ bq_cur_soa,
    real_t* __restrict__ bv_cur_soa,
    real_t* __restrict__ lam_att_soa,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ w_out_soa,
    real_t* __restrict__ aw_out_soa
) {
    real_t inv_dt_sub = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_dt_w = R(1.0) / r_max(dt_tot, R(1e-12));
    real_t inv_dt_scale = inv_dt_sub * inv_dt_w;
    bool has_w6 = (body_inv_w6_env != nullptr);

    for (int slot = 0; slot < N_att_bodies; ++slot) {
        int b = att_body_ids[slot];
        int start = att_body_offsets[slot];
        int end = att_body_offsets[slot + 1];
        if (b < 0 || b >= N_b) {
            if (first_iter) {
                for (int k = start; k < end; ++k) {
                    int lo = k * 3 * B + e;
                    lam_att_soa[lo]         = R(0.0);
                    lam_att_soa[lo + B]     = R(0.0);
                    lam_att_soa[lo + 2 * B] = R(0.0);
                }
            }
            continue;
        }

        real_t bx0[3] = {bx_0_env[b * 3 + 0], bx_0_env[b * 3 + 1], bx_0_env[b * 3 + 2]};
        real_t bq0[4] = {bq_0_env[b * 4 + 0], bq_0_env[b * 4 + 1], bq_0_env[b * 4 + 2], bq_0_env[b * 4 + 3]};
        unit4(bq0, bq0);
        real_t q0_conj[4];
        qconj(bq0, q0_conj);

        const real_t* W0 = has_w6 ? (body_inv_w6_env + b * 36) : nullptr;
        real_t w_trace = has_w6 ? (W0[0] + W0[7] + W0[14] + W0[21] + W0[28] + W0[35]) : R(0.0);

        int bx_off = b * 3 * B + e;
        int bq_off = b * 4 * B + e;
        int bv_off = b * 6 * B + e;
        real_t bx[3] = {bx_cur_soa[bx_off], bx_cur_soa[bx_off + B], bx_cur_soa[bx_off + 2 * B]};
        real_t bq[4] = {bq_cur_soa[bq_off], bq_cur_soa[bq_off + B], bq_cur_soa[bq_off + 2 * B], bq_cur_soa[bq_off + 3 * B]};
        unit4(bq, bq);
        real_t bv[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) bv[k] = bv_cur_soa[bv_off + k * B];

        real_t mb = body_m_env[b];
        bool is_free = has_w6 ? (r_isfinite(w_trace) && w_trace > EPS_PIVOT) : (mb > EPS_SAFE && mb < R(1e12));
        real_t inv_m_b = (!has_w6 && is_free) ? (R(1.0) / mb) : R(0.0);

        real_t w_acc[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};

        for (int k = start; k < end; ++k) {
            int lam_off = k * 3 * B + e;
            int vi = att_vert_ids[k];
            int vo = vi * 3 * B + e;
            bool pinned = (has_pins && pin_mask_env[vi] != 0);
            real_t w_v = pinned ? R(0.0) : (R(1.0) / r_max(m_v[vi], EPS_SAFE));
            real_t alpha_tilde = att_compliance[k] * inv_dt_sub * inv_dt_sub;
            real_t diag_base = w_v + (has_w6 ? R(0.0) : inv_m_b) + alpha_tilde;
            if ((!has_w6 && diag_base <= EPS_PIVOT) || (has_w6 && (w_v + alpha_tilde) <= EPS_PIVOT && !is_free)) {
                if (first_iter) {
                    lam_att_soa[lam_off]         = R(0.0);
                    lam_att_soa[lam_off + B]     = R(0.0);
                    lam_att_soa[lam_off + 2 * B] = R(0.0);
                }
                continue;
            }

            real_t r_loc[3] = {
                att_local_offsets[k * 3 + 0],
                att_local_offsets[k * 3 + 1],
                att_local_offsets[k * 3 + 2],
            };
            real_t q_rel[4], R_rel[9];
            qmul(bq, q0_conj, q_rel);
            unit4(q_rel, q_rel);
            qto_mat(q_rel, R_rel);

            real_t I_wb_inv[9], Wvv_cur[9], Wvw_cur[9], Www_cur[9];
            if (has_w6) {
                if (is_free) {
                    cont_rotate_w6_block(R_rel, W0, 0, 0, Wvv_cur);
                    cont_rotate_w6_block(R_rel, W0, 0, 1, Wvw_cur);
                    cont_rotate_w6_block(R_rel, W0, 1, 1, Www_cur);
                } else {
                    #pragma unroll
                    for (int m = 0; m < 9; ++m) { Wvv_cur[m] = R(0.0); Wvw_cur[m] = R(0.0); Www_cur[m] = R(0.0); }
                }
            } else if (is_free) {
                cont_rotate_tensor(R_rel, binvI_0_env + b * 9, I_wb_inv);
            } else {
                #pragma unroll
                for (int m = 0; m < 9; ++m) I_wb_inv[m] = R(0.0);
            }

            real_t r_w[3];
            qrot(bq, r_loc, r_w);
            real_t p_tgt[3] = {bx[0] + r_w[0], bx[1] + r_w[1], bx[2] + r_w[2]};
            real_t xv0 = x_soa[vo], xv1 = x_soa[vo + B], xv2 = x_soa[vo + 2 * B];
            real_t C[3] = {xv0 - p_tgt[0], xv1 - p_tgt[1], xv2 - p_tgt[2]};
            real_t Rx[9] = {
                 R(0.0), -r_w[2],  r_w[1],
                 r_w[2],  R(0.0), -r_w[0],
                -r_w[1],  r_w[0],  R(0.0),
            };
            real_t la0 = first_iter ? R(0.0) : lam_att_soa[lam_off];
            real_t la1 = first_iter ? R(0.0) : lam_att_soa[lam_off + B];
            real_t la2 = first_iter ? R(0.0) : lam_att_soa[lam_off + 2 * B];
            real_t rhs[3] = {
                -(C[0] + alpha_tilde * la0),
                -(C[1] + alpha_tilde * la1),
                -(C[2] + alpha_tilde * la2),
            };
            real_t d_lam[3];

            if (has_w6) {
                real_t M[9], W_tot[9], W_inv[9];
                cont_mat3_mul(Wvw_cur, Rx, M);
                #pragma unroll
                for (int r = 0; r < 3; ++r)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c)
                        W_tot[r * 3 + c] = Wvv_cur[r * 3 + c] + M[r * 3 + c] + M[c * 3 + r];
                cont_mat3_mul(Www_cur, Rx, M);
                #pragma unroll
                for (int r = 0; r < 3; ++r)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c)
                        W_tot[r * 3 + c] -= Rx[r * 3 + 0] * M[0 * 3 + c]
                                          + Rx[r * 3 + 1] * M[1 * 3 + c]
                                          + Rx[r * 3 + 2] * M[2 * 3 + c];
                real_t diag_v = w_v + alpha_tilde;
                W_tot[0] += diag_v; W_tot[4] += diag_v; W_tot[8] += diag_v;
                W_tot[1] = W_tot[3] = R(0.5) * (W_tot[1] + W_tot[3]);
                W_tot[2] = W_tot[6] = R(0.5) * (W_tot[2] + W_tot[6]);
                W_tot[5] = W_tot[7] = R(0.5) * (W_tot[5] + W_tot[7]);

                real_t w_scale = (W_tot[0] + W_tot[4] + W_tot[8]) / R(3.0);
                if (w_scale <= EPS_PIVOT) {
                    if (first_iter) {
                        lam_att_soa[lam_off]         = R(0.0);
                        lam_att_soa[lam_off + B]     = R(0.0);
                        lam_att_soa[lam_off + 2 * B] = R(0.0);
                    }
                    continue;
                }
                real_t inv_scale = R(1.0) / w_scale;
                #pragma unroll
                for (int m = 0; m < 9; ++m) M[m] = W_tot[m] * inv_scale;
                if (!cont_inv3x3(M, W_inv)) {
                    M[0] += R(1e-8); M[4] += R(1e-8); M[8] += R(1e-8);
                    if (!cont_inv3x3(M, W_inv)) {
                        d_lam[0] = (W_tot[0] > EPS_PIVOT) ? (rhs[0] / W_tot[0]) : R(0.0);
                        d_lam[1] = (W_tot[4] > EPS_PIVOT) ? (rhs[1] / W_tot[4]) : R(0.0);
                        d_lam[2] = (W_tot[8] > EPS_PIVOT) ? (rhs[2] / W_tot[8]) : R(0.0);
                    } else {
                        #pragma unroll
                        for (int r = 0; r < 3; ++r)
                            d_lam[r] = inv_scale * (W_inv[r*3+0]*rhs[0] + W_inv[r*3+1]*rhs[1] + W_inv[r*3+2]*rhs[2]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r)
                        d_lam[r] = inv_scale * (W_inv[r*3+0]*rhs[0] + W_inv[r*3+1]*rhs[1] + W_inv[r*3+2]*rhs[2]);
                }
            } else {
                real_t tmp[9], rot_t[9], W_norm[9], W_norm_inv[9];
                cont_mat3_mul(I_wb_inv, Rx, tmp);
                cont_mat3_mul(Rx, tmp, rot_t);
                real_t inv_diag = R(1.0) / diag_base;
                #pragma unroll
                for (int m = 0; m < 9; ++m) W_norm[m] = -rot_t[m] * inv_diag;
                W_norm[0] += R(1.0); W_norm[4] += R(1.0); W_norm[8] += R(1.0);
                W_norm[1] = W_norm[3] = R(0.5) * (W_norm[1] + W_norm[3]);
                W_norm[2] = W_norm[6] = R(0.5) * (W_norm[2] + W_norm[6]);
                W_norm[5] = W_norm[7] = R(0.5) * (W_norm[5] + W_norm[7]);
                if (cont_inv3x3(W_norm, W_norm_inv)) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r)
                        d_lam[r] = inv_diag * (W_norm_inv[r*3+0]*rhs[0] + W_norm_inv[r*3+1]*rhs[1] + W_norm_inv[r*3+2]*rhs[2]);
                } else {
                    d_lam[0] = inv_diag * rhs[0];
                    d_lam[1] = inv_diag * rhs[1];
                    d_lam[2] = inv_diag * rhs[2];
                }
            }

            lam_att_soa[lam_off]         = la0 + d_lam[0];
            lam_att_soa[lam_off + B]     = la1 + d_lam[1];
            lam_att_soa[lam_off + 2 * B] = la2 + d_lam[2];

            if (w_v > R(0.0)) {
                x_soa[vo]         = xv0 + w_v * d_lam[0];
                x_soa[vo + B]     = xv1 + w_v * d_lam[1];
                x_soa[vo + 2 * B] = xv2 + w_v * d_lam[2];
            }

            if (is_free) {
                real_t neg_d[3] = {-d_lam[0], -d_lam[1], -d_lam[2]};
                real_t tau_imp[3], dx_b[3], dth[3];
                cross3(r_w, neg_d, tau_imp);
                if (has_w6) {
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        dx_b[r] = (Wvv_cur[r*3+0]*neg_d[0] + Wvv_cur[r*3+1]*neg_d[1] + Wvv_cur[r*3+2]*neg_d[2])
                                + (Wvw_cur[r*3+0]*tau_imp[0] + Wvw_cur[r*3+1]*tau_imp[1] + Wvw_cur[r*3+2]*tau_imp[2]);
                        dth[r]  = (Wvw_cur[0*3+r]*neg_d[0] + Wvw_cur[1*3+r]*neg_d[1] + Wvw_cur[2*3+r]*neg_d[2])
                                + (Www_cur[r*3+0]*tau_imp[0] + Www_cur[r*3+1]*tau_imp[1] + Www_cur[r*3+2]*tau_imp[2]);
                    }
                } else {
                    dx_b[0] = inv_m_b * neg_d[0];
                    dx_b[1] = inv_m_b * neg_d[1];
                    dx_b[2] = inv_m_b * neg_d[2];
                    dth[0] = I_wb_inv[0]*tau_imp[0] + I_wb_inv[1]*tau_imp[1] + I_wb_inv[2]*tau_imp[2];
                    dth[1] = I_wb_inv[3]*tau_imp[0] + I_wb_inv[4]*tau_imp[1] + I_wb_inv[5]*tau_imp[2];
                    dth[2] = I_wb_inv[6]*tau_imp[0] + I_wb_inv[7]*tau_imp[1] + I_wb_inv[8]*tau_imp[2];
                }
                bx[0] += dx_b[0]; bx[1] += dx_b[1]; bx[2] += dx_b[2];
                bv[0] += dx_b[0] * inv_dt_sub; bv[1] += dx_b[1] * inv_dt_sub; bv[2] += dx_b[2] * inv_dt_sub;
                real_t bq_next[4];
                qexp_step(bq, dth, R(1.0), bq_next);
                bq[0] = bq_next[0]; bq[1] = bq_next[1]; bq[2] = bq_next[2]; bq[3] = bq_next[3];
                bv[3] += dth[0] * inv_dt_sub; bv[4] += dth[1] * inv_dt_sub; bv[5] += dth[2] * inv_dt_sub;
            }

            real_t F_b[3] = {-d_lam[0] * inv_dt_scale, -d_lam[1] * inv_dt_scale, -d_lam[2] * inv_dt_scale};
            real_t r_tau[3] = {p_tgt[0] - bx0[0], p_tgt[1] - bx0[1], p_tgt[2] - bx0[2]};
            real_t tau_b[3];
            cross3(r_tau, F_b, tau_b);
            w_acc[0] += F_b[0]; w_acc[1] += F_b[1]; w_acc[2] += F_b[2];
            w_acc[3] += tau_b[0]; w_acc[4] += tau_b[1]; w_acc[5] += tau_b[2];
        }

        bx_cur_soa[bx_off]         = bx[0];
        bx_cur_soa[bx_off + B]     = bx[1];
        bx_cur_soa[bx_off + 2 * B] = bx[2];
        bq_cur_soa[bq_off]         = bq[0];
        bq_cur_soa[bq_off + B]     = bq[1];
        bq_cur_soa[bq_off + 2 * B] = bq[2];
        bq_cur_soa[bq_off + 3 * B] = bq[3];
        if (is_free) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) bv_cur_soa[bv_off + k * B] = bv[k];
        }
        #pragma unroll
        for (int k = 0; k < 6; ++k) w_out_soa[bv_off + k * B] += w_acc[k];
        if (has_att_w_out) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) aw_out_soa[bv_off + k * B] += w_acc[k];
        }
    }
}

__device__ __noinline__ void env_soa_apply_substep_wrench(
    int e, int B, int N_b, real_t dt_tot,
    const real_t* __restrict__ body_m_env,
    const real_t* __restrict__ bq_0_env,
    const real_t* __restrict__ binvI_0_env,
    const real_t* __restrict__ body_inv_w6_env,
    const real_t* __restrict__ bq_cur_soa,
    const real_t* __restrict__ sub_w_soa,
    real_t* __restrict__ bv_cur_soa
) {
    for (int b = 0; b < N_b; ++b) {
        int bq_off = b * 4 * B + e;
        int bv_off = b * 6 * B + e;
        real_t jx = dt_tot * sub_w_soa[bv_off + 0 * B];
        real_t jy = dt_tot * sub_w_soa[bv_off + 1 * B];
        real_t jz = dt_tot * sub_w_soa[bv_off + 2 * B];
        real_t tx = dt_tot * sub_w_soa[bv_off + 3 * B];
        real_t ty = dt_tot * sub_w_soa[bv_off + 4 * B];
        real_t tz = dt_tot * sub_w_soa[bv_off + 5 * B];
        real_t q0[4] = {bq_0_env[b * 4 + 0], bq_0_env[b * 4 + 1], bq_0_env[b * 4 + 2], bq_0_env[b * 4 + 3]};
        real_t qc[4] = {bq_cur_soa[bq_off], bq_cur_soa[bq_off + B], bq_cur_soa[bq_off + 2 * B], bq_cur_soa[bq_off + 3 * B]};
        real_t q0c[4], qrel[4], R_rel[9];
        unit4(q0, q0); unit4(qc, qc);
        qconj(q0, q0c); qmul(qc, q0c, qrel); unit4(qrel, qrel);
        qto_mat(qrel, R_rel);

        if (body_inv_w6_env != nullptr) {
            const real_t* W0 = body_inv_w6_env + b * 36;
            real_t Wvv0[9], Wvw0[9], Www0[9];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    Wvv0[r * 3 + c] = W0[r * 6 + c];
                    Wvw0[r * 3 + c] = W0[r * 6 + (3 + c)];
                    Www0[r * 3 + c] = W0[(3 + r) * 6 + (3 + c)];
                }
            }
            real_t tr = Wvv0[0] + Wvv0[4] + Wvv0[8] + Www0[0] + Www0[4] + Www0[8];
            if (!r_isfinite(tr) || tr <= EPS_PIVOT) continue;
            real_t Wvv[9], Wvw[9], Www[9];
            cont_rotate_tensor(R_rel, Wvv0, Wvv);
            cont_rotate_tensor(R_rel, Wvw0, Wvw);
            cont_rotate_tensor(R_rel, Www0, Www);
            bv_cur_soa[bv_off + 0 * B] += Wvv[0]*jx + Wvv[1]*jy + Wvv[2]*jz + Wvw[0]*tx + Wvw[1]*ty + Wvw[2]*tz;
            bv_cur_soa[bv_off + 1 * B] += Wvv[3]*jx + Wvv[4]*jy + Wvv[5]*jz + Wvw[3]*tx + Wvw[4]*ty + Wvw[5]*tz;
            bv_cur_soa[bv_off + 2 * B] += Wvv[6]*jx + Wvv[7]*jy + Wvv[8]*jz + Wvw[6]*tx + Wvw[7]*ty + Wvw[8]*tz;
            bv_cur_soa[bv_off + 3 * B] += Wvw[0]*jx + Wvw[3]*jy + Wvw[6]*jz + Www[0]*tx + Www[1]*ty + Www[2]*tz;
            bv_cur_soa[bv_off + 4 * B] += Wvw[1]*jx + Wvw[4]*jy + Wvw[7]*jz + Www[3]*tx + Www[4]*ty + Www[5]*tz;
            bv_cur_soa[bv_off + 5 * B] += Wvw[2]*jx + Wvw[5]*jy + Wvw[8]*jz + Www[6]*tx + Www[7]*ty + Www[8]*tz;
            continue;
        }
        real_t mb = body_m_env[b];
        if (mb <= EPS_SAFE || mb >= R(1e12)) continue;
        real_t inv_m = R(1.0) / mb;
        bv_cur_soa[bv_off + 0 * B] += jx * inv_m;
        bv_cur_soa[bv_off + 1 * B] += jy * inv_m;
        bv_cur_soa[bv_off + 2 * B] += jz * inv_m;
        real_t Iw[9];
        cont_rotate_tensor(R_rel, binvI_0_env + b * 9, Iw);
        bv_cur_soa[bv_off + 3 * B] += Iw[0] * tx + Iw[1] * ty + Iw[2] * tz;
        bv_cur_soa[bv_off + 4 * B] += Iw[3] * tx + Iw[4] * ty + Iw[5] * tz;
        bv_cur_soa[bv_off + 5 * B] += Iw[6] * tx + Iw[7] * ty + Iw[8] * tz;
    }
}

extern "C" __global__ void soft_tet_xpbd_env_core_kernel(
    int B, int V, int T,
    int n_sub, int xpbd_iters,
    int N_b, int N_att_bodies,
    int has_pins, int has_ext_f, int has_att, int has_att_w_out,
    real_t dt_sub, real_t dt_tot,
    real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    real_t mu, real_t lam_phys,
    real_t xpbd_omega, real_t xpbd_gamma,
    real_t sdf_mu, real_t vertex_radius,
    real_t body_mu, real_t k_user,
    const int* __restrict__ tet_color_ids,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ sdf_buf,
    const int* __restrict__ vert_att_body,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ bv_0,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ body_inv_w6x6,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ xp_soa,
    real_t* __restrict__ lam_d_soa,
    real_t* __restrict__ lam_h_soa,
    real_t* __restrict__ lam_att_soa,
    real_t* __restrict__ bx_cur_soa,
    real_t* __restrict__ bq_cur_soa,
    real_t* __restrict__ bv_cur_soa,
    real_t* __restrict__ sub_w_soa,
    real_t* __restrict__ w_out_soa,
    real_t* __restrict__ aw_out_soa,
    real_t* __restrict__ wrench_out,
    real_t* __restrict__ att_wrench_out
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    int base_v = e * V;
    real_t* x_env = x + base_v * 3;
    real_t* v_env = v + base_v * 3;
    const uint8_t* pin_mask_env = has_pins ? (pin_mask + base_v) : nullptr;
    const real_t* pin_pos_env = has_pins ? (pin_pos + base_v * 3) : nullptr;
    const real_t* ext_f_env = has_ext_f ? (ext_f + base_v * 3) : nullptr;
    const real_t* bx_0_env = (N_b > 0) ? (bx_0 + e * N_b * 3) : nullptr;
    const real_t* bq_0_env = (N_b > 0) ? (bq_0 + e * N_b * 4) : nullptr;
    const real_t* bv_0_env = (N_b > 0) ? (bv_0 + e * N_b * 6) : nullptr;
    const real_t* body_r_env = (N_b > 0) ? (body_r + e * N_b) : nullptr;
    const real_t* body_m_env = (N_b > 0) ? (body_m + e * N_b) : nullptr;
    const real_t* binvI_0_env = (N_b > 0) ? (binvI_0 + e * N_b * 9) : nullptr;
    const real_t* body_inv_w6_env = (N_b > 0 && body_inv_w6x6 != nullptr) ? (body_inv_w6x6 + e * N_b * 36) : nullptr;

    // Prologue: AoS -> coalesced SoA
    for (int vi = 0; vi < V; ++vi) {
        int o_aos = vi * 3;
        int o_soa = o_aos * B + e;
        x_soa[o_soa]         = x_env[o_aos + 0];
        x_soa[o_soa + B]     = x_env[o_aos + 1];
        x_soa[o_soa + 2 * B] = x_env[o_aos + 2];
    }
    if (N_b > 0) {
        for (int b = 0; b < N_b; ++b) {
            int bx_off = b * 3 * B + e;
            int bq_off = b * 4 * B + e;
            int bv_off = b * 6 * B + e;
            bx_cur_soa[bx_off]         = bx_0_env[b * 3 + 0];
            bx_cur_soa[bx_off + B]     = bx_0_env[b * 3 + 1];
            bx_cur_soa[bx_off + 2 * B] = bx_0_env[b * 3 + 2];
            #pragma unroll
            for (int c = 0; c < 4; ++c) bq_cur_soa[bq_off + c * B] = bq_0_env[b * 4 + c];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                bv_cur_soa[bv_off + c * B] = bv_0_env[b * 6 + c];
                w_out_soa[bv_off + c * B] = R(0.0);
                if (has_att_w_out) aw_out_soa[bv_off + c * B] = R(0.0);
            }
        }
    }

    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t max_sp2 = max_speed * max_speed;

    for (int sub = 0; sub < n_sub; ++sub) {
        if (N_b > 0) {
            for (int b = 0; b < N_b; ++b) {
                int bx_off = b * 3 * B + e;
                int bq_off = b * 4 * B + e;
                int bv_off = b * 6 * B + e;
                #pragma unroll
                for (int c = 0; c < 6; ++c) sub_w_soa[bv_off + c * B] = R(0.0);
                real_t bv_l[3] = {bv_cur_soa[bv_off], bv_cur_soa[bv_off + B], bv_cur_soa[bv_off + 2 * B]};
                real_t bv_w[3] = {bv_cur_soa[bv_off + 3 * B], bv_cur_soa[bv_off + 4 * B], bv_cur_soa[bv_off + 5 * B]};
                bx_cur_soa[bx_off]         += dt_sub * bv_l[0];
                bx_cur_soa[bx_off + B]     += dt_sub * bv_l[1];
                bx_cur_soa[bx_off + 2 * B] += dt_sub * bv_l[2];
                real_t q[4] = {bq_cur_soa[bq_off], bq_cur_soa[bq_off + B], bq_cur_soa[bq_off + 2 * B], bq_cur_soa[bq_off + 3 * B]};
                real_t qn[4];
                qexp_step(q, bv_w, dt_sub, qn);
                #pragma unroll
                for (int c = 0; c < 4; ++c) bq_cur_soa[bq_off + c * B] = qn[c];
            }
        }

        // Predict
        for (int vi = 0; vi < V; ++vi) {
            int o_aos = vi * 3;
            int o_soa = o_aos * B + e;
            if (has_pins && pin_mask_env[vi] != 0) {
                real_t px = pin_pos_env[o_aos + 0], py = pin_pos_env[o_aos + 1], pz = pin_pos_env[o_aos + 2];
                xp_soa[o_soa] = px; xp_soa[o_soa + B] = py; xp_soa[o_soa + 2 * B] = pz;
                x_soa[o_soa]  = px; x_soa[o_soa + B]  = py; x_soa[o_soa + 2 * B]  = pz;
                v_env[o_aos + 0] = R(0.0); v_env[o_aos + 1] = R(0.0); v_env[o_aos + 2] = R(0.0);
                continue;
            }
            real_t x0 = x_soa[o_soa], y0 = x_soa[o_soa + B], z0 = x_soa[o_soa + 2 * B];
            xp_soa[o_soa] = x0; xp_soa[o_soa + B] = y0; xp_soa[o_soa + 2 * B] = z0;
            real_t m = r_max(m_v[vi], EPS_SAFE);
            real_t inv_m = R(1.0) / m;
            real_t fx = m * gx + (has_ext_f ? ext_f_env[o_aos + 0] : R(0.0));
            real_t fy = m * gy + (has_ext_f ? ext_f_env[o_aos + 1] : R(0.0));
            real_t fz = m * gz + (has_ext_f ? ext_f_env[o_aos + 2] : R(0.0));
            real_t vx = (v_env[o_aos + 0] + dt_sub * fx * inv_m) * damp;
            real_t vy = (v_env[o_aos + 1] + dt_sub * fy * inv_m) * damp;
            real_t vz = (v_env[o_aos + 2] + dt_sub * fz * inv_m) * damp;
            if (max_speed > R(0.0)) {
                real_t sp2 = vx * vx + vy * vy + vz * vz;
                if (sp2 > max_sp2) {
                    real_t sc = max_speed / r_sqrt(sp2);
                    vx *= sc; vy *= sc; vz *= sc;
                }
            }
            x_soa[o_soa]         = x0 + dt_sub * vx;
            x_soa[o_soa + B]     = y0 + dt_sub * vy;
            x_soa[o_soa + 2 * B] = z0 + dt_sub * vz;
        }

        // XPBD iterations (zero barriers, zero atomics, 100% warp lane utilization)
        for (int it = 0; it < xpbd_iters; ++it) {
            int first_iter = (it == 0) ? 1 : 0;
            for (int ci = 0; ci < T; ++ci) {
                int t = tet_color_ids[ci];
                env_soa_solve_one_tet(
                    e, B, t, first_iter,
                    mu, lam_phys, xpbd_omega, xpbd_gamma, dt_sub, has_pins,
                    tets, Bm, V0, m_v, pin_mask_env,
                    xp_soa, x_soa, lam_d_soa, lam_h_soa
                );
            }
            env_soa_sdf_and_sphere_contact(
                e, B, V, N_b, dt_sub, dt_tot,
                sdf_mu, vertex_radius, body_mu, k_user, has_pins, has_att,
                m_v, pin_mask_env, pin_pos_env, vert_att_body, sdf_buf,
                bx_0_env, bx_cur_soa, bv_cur_soa, body_r_env, body_m_env,
                xp_soa, x_soa, w_out_soa, sub_w_soa
            );
            if (has_att && N_b > 0 && N_att_bodies > 0) {
                env_soa_attachments(
                    e, B, N_b, N_att_bodies, first_iter, dt_sub, dt_tot,
                    has_pins, has_att_w_out,
                    m_v, pin_mask_env,
                    att_body_ids, att_body_offsets, att_vert_ids,
                    att_local_offsets, att_compliance, body_m_env,
                    bx_0_env, bq_0_env, binvI_0_env, body_inv_w6_env,
                    bx_cur_soa, bq_cur_soa, bv_cur_soa, lam_att_soa,
                    x_soa, w_out_soa, aw_out_soa
                );
            }
        }

        // Finalize velocity
        for (int vi = 0; vi < V; ++vi) {
            int o_aos = vi * 3;
            int o_soa = o_aos * B + e;
            if (has_pins && pin_mask_env[vi] != 0) {
                real_t px = pin_pos_env[o_aos + 0], py = pin_pos_env[o_aos + 1], pz = pin_pos_env[o_aos + 2];
                x_soa[o_soa] = px; x_soa[o_soa + B] = py; x_soa[o_soa + 2 * B] = pz;
                v_env[o_aos + 0] = R(0.0); v_env[o_aos + 1] = R(0.0); v_env[o_aos + 2] = R(0.0);
                continue;
            }
            real_t vx = (x_soa[o_soa] - xp_soa[o_soa]) * inv_dt;
            real_t vy = (x_soa[o_soa + B] - xp_soa[o_soa + B]) * inv_dt;
            real_t vz = (x_soa[o_soa + 2 * B] - xp_soa[o_soa + 2 * B]) * inv_dt;
            if (max_speed > R(0.0)) {
                real_t sp2 = vx * vx + vy * vy + vz * vz;
                if (sp2 > max_sp2) {
                    real_t sc = max_speed / r_sqrt(sp2);
                    vx *= sc; vy *= sc; vz *= sc;
                }
            }
            v_env[o_aos + 0] = vx; v_env[o_aos + 1] = vy; v_env[o_aos + 2] = vz;
        }

        if (N_b > 0) {
            env_soa_apply_substep_wrench(
                e, B, N_b, dt_tot, body_m_env, bq_0_env, binvI_0_env, body_inv_w6_env,
                bq_cur_soa, sub_w_soa, bv_cur_soa
            );
        }
    }

    // Epilogue: SoA -> AoS
    for (int vi = 0; vi < V; ++vi) {
        int o_aos = vi * 3;
        int o_soa = o_aos * B + e;
        x_env[o_aos + 0] = x_soa[o_soa];
        x_env[o_aos + 1] = x_soa[o_soa + B];
        x_env[o_aos + 2] = x_soa[o_soa + 2 * B];
    }
    if (N_b > 0) {
        real_t* w_dst = wrench_out + e * N_b * 6;
        real_t* aw_dst = has_att_w_out ? (att_wrench_out + e * N_b * 6) : nullptr;
        for (int b = 0; b < N_b; ++b) {
            int bv_off = b * 6 * B + e;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                w_dst[b * 6 + c] = w_out_soa[bv_off + c * B];
                if (has_att_w_out) aw_dst[b * 6 + c] = aw_out_soa[bv_off + c * B];
            }
        }
    }
}
"""
    return preamble + _CONTINUUM_SHARED_CUDA + body, sdf_vals


# ---------------------------------------------------------------------------
# CUDA Kernels: 2D Thin-Shell / Cloth
# ---------------------------------------------------------------------------
def _generate_cloth_cuda_source(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    preamble, sdf_vals = _build_continuum_preamble(world, use_fp64)
    body = r"""
extern "C" __global__ void cloth_clear_forces_kernel(
    int total_v,
    real_t* __restrict__ f_buf
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v) return;
    int off = idx * 3;
    f_buf[off + 0] = R(0.0);
    f_buf[off + 1] = R(0.0);
    f_buf[off + 2] = R(0.0);
}

extern "C" __global__ void cloth_edge_forces_kernel(
    int B, int V, int E,
    real_t k_stretch, real_t c_stretch,
    real_t k_shear, real_t c_shear,
    real_t dt_sub,
    const int* __restrict__ edges,         // [E, 2]
    const real_t* __restrict__ edge_rest,  // [E]
    const int* __restrict__ edge_is_shear, // [E]
    const real_t* __restrict__ m_v,        // [V]
    const real_t* __restrict__ x,          // [B, V, 3]
    const real_t* __restrict__ v,          // [B, V, 3]
    real_t* __restrict__ f                 // [B, V, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * E) return;
    int e = tid / E;
    int ei = tid - e * E;

    int i0 = edges[ei * 2 + 0];
    int i1 = edges[ei * 2 + 1];
    int base = e * V;
    int off0 = (base + i0) * 3;
    int off1 = (base + i1) * 3;

    real_t d[3] = {x[off1 + 0] - x[off0 + 0], x[off1 + 1] - x[off0 + 1], x[off1 + 2] - x[off0 + 2]};
    real_t dist = norm3(d);
    if (dist <= EPS_SAFE) return;
    real_t inv_d = R(1.0) / dist;
    real_t dir[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};

    real_t L0 = edge_rest[ei];
    real_t dv[3] = {v[off1 + 0] - v[off0 + 0], v[off1 + 1] - v[off0 + 1], v[off1 + 2] - v[off0 + 2]};
    real_t v_rel = dot3(dv, dir);

    bool is_sh = (edge_is_shear[ei] != 0);
    real_t k_raw = is_sh ? k_shear : k_stretch;
    real_t c_raw = is_sh ? c_shear : c_stretch;

    // Explicit CFL guard per edge accounting for typical vertex valence (deg ~ 8-10)
    real_t m_min = r_min(m_v[i0], m_v[i1]);
    real_t k_cap = R(0.08) * m_min / r_max(dt_sub * dt_sub, R(1e-12));
    real_t c_cap = R(0.04) * m_min / r_max(dt_sub, R(1e-9));
    real_t k_eff = r_min(k_raw, k_cap);
    real_t c_eff = r_min(c_raw, c_cap);

    real_t f_mag = k_eff * (dist - L0) + c_eff * v_rel;
    real_t f0[3] = {f_mag * dir[0], f_mag * dir[1], f_mag * dir[2]};

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(f + off0 + r,  f0[r]);
        atomic_add_real(f + off1 + r, -f0[r]);
    }
}

extern "C" __global__ void cloth_dihedral_bend_kernel(
    int B, int V, int H,
    real_t k_bend, real_t c_bend, real_t dt_sub,
    const int* __restrict__ hinges,         // [H, 4]: (i0, i1, i2, i3)
    const real_t* __restrict__ rest_theta,  // [H]
    const real_t* __restrict__ hinge_scale, // [H]
    const real_t* __restrict__ m_v,         // [V]
    const real_t* __restrict__ x,           // [B, V, 3]
    const real_t* __restrict__ v,           // [B, V, 3]
    real_t* __restrict__ f                  // [B, V, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * H) return;
    if (k_bend <= R(0.0) && c_bend <= R(0.0)) return;

    int e = tid / H;
    int hi = tid - e * H;
    int i0 = hinges[hi * 4 + 0];
    int i1 = hinges[hi * 4 + 1];
    int i2 = hinges[hi * 4 + 2];
    int i3 = hinges[hi * 4 + 3];
    int base = e * V;

    const real_t* x0 = x + (base + i0) * 3;
    const real_t* x1 = x + (base + i1) * 3;
    const real_t* x2 = x + (base + i2) * 3;
    const real_t* x3 = x + (base + i3) * 3;

    real_t edge[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
    real_t L = norm3(edge);
    if (L <= R(1e-7)) return;
    real_t inv_L = R(1.0) / L;
    real_t e_hat[3] = {edge[0] * inv_L, edge[1] * inv_L, edge[2] * inv_L};

    real_t e02[3] = {x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2]};
    real_t e03[3] = {x3[0] - x0[0], x3[1] - x0[1], x3[2] - x0[2]};
    real_t n1[3], n2[3];
    cross3(edge, e02, n1);
    cross3(e03, edge, n2);
    real_t a1 = norm3(n1);
    real_t a2 = norm3(n2);
    if (a1 <= R(1e-9) || a2 <= R(1e-9)) return;

    real_t inv_a1 = R(1.0) / a1;
    real_t inv_a2 = R(1.0) / a2;
    real_t n1h[3] = {n1[0] * inv_a1, n1[1] * inv_a1, n1[2] * inv_a1};
    real_t n2h[3] = {n2[0] * inv_a2, n2[1] * inv_a2, n2[2] * inv_a2};

    real_t n1xn2[3];
    cross3(n1h, n2h, n1xn2);
    real_t sin_t = dot3(n1xn2, e_hat);
    real_t cos_t = r_clamp(dot3(n1h, n2h), R(-1.0), R(1.0));
    real_t theta = r_atan2(sin_t, cos_t);

    // Exact analytical dihedral gradients (Bridson/Grinspun — zero net force & zero net torque)
    real_t u01 = dot3(e02, e_hat) * inv_L;
    real_t u10 = R(1.0) - u01;
    real_t w01 = dot3(e03, e_hat) * inv_L;
    real_t w10 = R(1.0) - w01;

    real_t c1 = L * inv_a1;
    real_t c2 = L * inv_a2;
    real_t g0[3], g1[3], g2[3], g3[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        g2[r] = -c1 * n1h[r];
        g3[r] = -c2 * n2h[r];
        g0[r] =  u10 * c1 * n1h[r] + w10 * c2 * n2h[r];
        g1[r] =  u01 * c1 * n1h[r] + w01 * c2 * n2h[r];
    }

    const real_t* v0 = v + (base + i0) * 3;
    const real_t* v1 = v + (base + i1) * 3;
    const real_t* v2 = v + (base + i2) * 3;
    const real_t* v3 = v + (base + i3) * 3;
    real_t theta_dot = dot3(g0, v0) + dot3(g1, v1) + dot3(g2, v2) + dot3(g3, v3);

    real_t sc = hinge_scale[hi];
    real_t g_n2 = dot3(g0, g0) + dot3(g1, g1) + dot3(g2, g2) + dot3(g3, g3);
    real_t m_min = r_min(r_min(m_v[i0], m_v[i1]), r_min(m_v[i2], m_v[i3]));
    real_t k_cap = R(0.03) * m_min / r_max(dt_sub * dt_sub * r_max(g_n2, R(1e-12)), R(1e-12));
    real_t c_cap = R(0.02) * m_min / r_max(dt_sub * r_max(g_n2, R(1e-12)), R(1e-12));
    real_t ke = r_min(k_bend * sc, k_cap);
    real_t ce = r_min(c_bend * sc, c_cap);

    real_t coeff = -(ke * (theta - rest_theta[hi]) + ce * theta_dot);
    int off0 = (base + i0) * 3;
    int off1 = (base + i1) * 3;
    int off2 = (base + i2) * 3;
    int off3 = (base + i3) * 3;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(f + off0 + r, coeff * g0[r]);
        atomic_add_real(f + off1 + r, coeff * g1[r]);
        atomic_add_real(f + off2 + r, coeff * g2[r]);
        atomic_add_real(f + off3 + r, coeff * g3[r]);
    }
}

extern "C" __global__ void cloth_aero_drag_kernel(
    int B, int V, int F,
    real_t aero_rho, real_t aero_cd, real_t aero_cs,
    real_t wx, real_t wy, real_t wz,
    const int* __restrict__ tris,   // [F, 3]
    const real_t* __restrict__ x,   // [B, V, 3]
    const real_t* __restrict__ v,   // [B, V, 3]
    real_t* __restrict__ f          // [B, V, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * F) return;
    if (aero_rho <= R(0.0) || (aero_cd <= R(0.0) && aero_cs <= R(0.0))) return;

    int e = tid / F;
    int fi = tid - e * F;
    int i0 = tris[fi * 3 + 0];
    int i1 = tris[fi * 3 + 1];
    int i2 = tris[fi * 3 + 2];
    int base = e * V;

    const real_t* x0 = x + (base + i0) * 3;
    const real_t* x1 = x + (base + i1) * 3;
    const real_t* x2 = x + (base + i2) * 3;
    real_t e1[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
    real_t e2[3] = {x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2]};
    real_t cr[3];
    cross3(e1, e2, cr);
    real_t a2 = norm3(cr);
    if (a2 <= R(1e-10)) return;
    real_t area = R(0.5) * a2;
    real_t inv_a2 = R(1.0) / a2;
    real_t nh[3] = {cr[0] * inv_a2, cr[1] * inv_a2, cr[2] * inv_a2};

    const real_t* v0 = v + (base + i0) * 3;
    const real_t* v1 = v + (base + i1) * 3;
    const real_t* v2 = v + (base + i2) * 3;
    real_t vr[3] = {
        (v0[0] + v1[0] + v2[0]) * (R(1.0) / R(3.0)) - wx,
        (v0[1] + v1[1] + v2[1]) * (R(1.0) / R(3.0)) - wy,
        (v0[2] + v1[2] + v2[2]) * (R(1.0) / R(3.0)) - wz,
    };
    real_t vn = dot3(vr, nh);
    real_t vt[3] = {vr[0] - vn * nh[0], vr[1] - vn * nh[1], vr[2] - vn * nh[2]};

    real_t q_area = R(0.5) * aero_rho * area;
    real_t fn = -q_area * aero_cd * r_abs(vn) * vn;
    real_t fs = -q_area * aero_cs;
    real_t ftot[3] = {
        (fn * nh[0] + fs * vt[0]) * (R(1.0) / R(3.0)),
        (fn * nh[1] + fs * vt[1]) * (R(1.0) / R(3.0)),
        (fn * nh[2] + fs * vt[2]) * (R(1.0) / R(3.0)),
    };

    int off0 = (base + i0) * 3;
    int off1 = (base + i1) * 3;
    int off2 = (base + i2) * 3;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(f + off0 + r, ftot[r]);
        atomic_add_real(f + off1 + r, ftot[r]);
        atomic_add_real(f + off2 + r, ftot[r]);
    }
}

extern "C" __global__ void cloth_integrate_sdf_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t thickness,
    real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ f,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;

    if (has_pins && pin_mask[idx] != 0) {
        x[off + 0] = pin_pos[off + 0];
        x[off + 1] = pin_pos[off + 1];
        x[off + 2] = pin_pos[off + 2];
        v[off + 0] = R(0.0);
        v[off + 1] = R(0.0);
        v[off + 2] = R(0.0);
        return;
    }

    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t fx = f[off + 0] + m * gx + (has_ext_f ? ext_f[off + 0] : R(0.0));
    real_t fy = f[off + 1] + m * gy + (has_ext_f ? ext_f[off + 1] : R(0.0));
    real_t fz = f[off + 2] + m * gz + (has_ext_f ? ext_f[off + 2] : R(0.0));

    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * damp;

    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    real_t px = x[off + 0] + dt_sub * vx;
    real_t py = x[off + 1] + dt_sub * vy;
    real_t pz = x[off + 2] + dt_sub * vz;

    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    real_t pen = thickness - hit.phi;
    if (pen > R(0.0)) {
        real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
        real_t vn = vx * nx + vy * ny + vz * nz;
        real_t k_cap = R(0.4) * m / r_max(dt_sub * dt_sub, R(1e-12));
        real_t k_eff = r_min(sdf_k, k_cap);
        real_t c_eff = r_min(sdf_c, R(0.8) * m / r_max(dt_sub, R(1e-9)));
        real_t fn = r_max(R(0.0), k_eff * pen - c_eff * vn);
        real_t jn = fn * dt_sub;
        if (vn < R(0.0)) jn = r_max(jn, -m * vn);

        real_t vtx = vx - vn * nx;
        real_t vty = vy - vn * ny;
        real_t vtz = vz - vn * nz;
        real_t vt_mag = r_sqrt(vtx * vtx + vty * vty + vtz * vtz);
        if (vt_mag > EPS_SAFE && sdf_mu > R(0.0) && jn > R(0.0)) {
            real_t dv_fric = r_min(sdf_mu * jn * inv_m, vt_mag);
            real_t s = (vt_mag - dv_fric) / vt_mag;
            vtx *= s; vty *= s; vtz *= s;
        }
        real_t vn_new = r_max(vn + jn * inv_m, R(0.0));
        vx = vtx + vn_new * nx;
        vy = vty + vn_new * ny;
        vz = vtz + vn_new * nz;
        px += pen * nx;
        py += pen * ny;
        pz += pen * nz;
    }

    x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

extern "C" __global__ void cloth_integrate_vel_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ f,
    real_t* __restrict__ v
) {
    integrate_vel_vertex_device(
        B, V, dt_sub, gx, gy, gz, rayleigh_alpha, max_speed,
        has_pins, has_ext_f, m_v, pin_mask, ext_f, f, v
    );
}

extern "C" __global__ void cloth_advance_x_sdf_kernel(
    int B, int V,
    real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t thickness,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    advance_x_sdf_vertex_device(
        B, V, dt_sub, sdf_k, sdf_c, sdf_mu, thickness,
        has_pins, m_v, pin_mask, pin_pos, sdf_buf, x, v
    );
}

extern "C" __global__ void cloth_couple_bodies_kernel(
    int B, int V, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t thickness, real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    int has_pins, int has_att,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ vert_att_body,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench
) {
    couple_bodies_vertex_device(
        B, V, N_b, N_c, N_box, dt_imp, dt_wrench,
        thickness, mu, restitution, k_user, c_user,
        has_pins, has_att, m_v, pin_mask, vert_att_body,
        body_x, body_v, body_r, body_m,
        cap_a, cap_b, cap_r, cap_owner,
        box_p, box_q, box_h, box_owner,
        x, v, body_wrench
    );
}

extern "C" __global__ void cloth_xpbd_predict_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f, int has_aero,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ f_aero,
    real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        real_t px = pin_pos[off + 0], py = pin_pos[off + 1], pz = pin_pos[off + 2];
        x_prev[off + 0] = px; x_prev[off + 1] = py; x_prev[off + 2] = pz;
        x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
        v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
        return;
    }

    int e = idx / V;
    int vi = idx - e * V;
    real_t x0 = x[off + 0], y0 = x[off + 1], z0 = x[off + 2];
    x_prev[off + 0] = x0; x_prev[off + 1] = y0; x_prev[off + 2] = z0;

    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t fx = m * gx + (has_ext_f ? ext_f[off + 0] : R(0.0)) + (has_aero ? f_aero[off + 0] : R(0.0));
    real_t fy = m * gy + (has_ext_f ? ext_f[off + 1] : R(0.0)) + (has_aero ? f_aero[off + 1] : R(0.0));
    real_t fz = m * gz + (has_ext_f ? ext_f[off + 2] : R(0.0)) + (has_aero ? f_aero[off + 2] : R(0.0));
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);

    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * damp;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    x[off + 0] = x0 + dt_sub * vx;
    x[off + 1] = y0 + dt_sub * vy;
    x[off + 2] = z0 + dt_sub * vz;
}

extern "C" __global__ void cloth_xpbd_edge_color_kernel(
    int B, int V, int E, int color_start, int color_count,
    real_t k_stretch, real_t c_stretch,
    real_t k_shear, real_t c_shear,
    real_t xpbd_omega, real_t dt_sub,
    int has_pins,
    const int* __restrict__ color_ids,
    const int* __restrict__ edges,
    const real_t* __restrict__ edge_rest,
    const int* __restrict__ edge_is_shear,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ lam_e
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * color_count) return;
    int e = tid / color_count;
    int li = tid - e * color_count;
    int ei = color_ids[color_start + li];

    bool is_sh = (edge_is_shear[ei] != 0);
    real_t k_raw = is_sh ? k_shear : k_stretch;
    real_t c_raw = is_sh ? c_shear : c_stretch;
    if (k_raw <= R(0.0)) return;

    int i0 = edges[ei * 2 + 0];
    int i1 = edges[ei * 2 + 1];
    int base = e * V;
    real_t w0 = (has_pins && pin_mask[base + i0] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i0], EPS_SAFE));
    real_t w1 = (has_pins && pin_mask[base + i1] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i1], EPS_SAFE));
    real_t w_sum = w0 + w1;
    if (w_sum <= EPS_PIVOT) return;

    int o0 = (base + i0) * 3;
    int o1 = (base + i1) * 3;
    real_t d[3] = {x[o1 + 0] - x[o0 + 0], x[o1 + 1] - x[o0 + 1], x[o1 + 2] - x[o0 + 2]};
    real_t dist = norm3(d);
    if (dist <= EPS_SAFE) return;
    real_t inv_d = R(1.0) / dist;
    real_t n[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};
    real_t C = dist - edge_rest[ei];

    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t alpha_tilde = R(1.0) / r_max(k_raw * dt2, R(1e-24));
    real_t gamma = (c_raw > R(0.0)) ? r_min(c_raw / r_max(k_raw * dt_sub, R(1e-18)), R(0.25)) : R(0.0);

    real_t d_n = R(0.0);
    if (gamma > R(0.0)) {
        real_t dx_rel[3] = {
            (x[o1 + 0] - x_prev[o1 + 0]) - (x[o0 + 0] - x_prev[o0 + 0]),
            (x[o1 + 1] - x_prev[o1 + 1]) - (x[o0 + 1] - x_prev[o0 + 1]),
            (x[o1 + 2] - x_prev[o1 + 2]) - (x[o0 + 2] - x_prev[o0 + 2]),
        };
        d_n = dot3(dx_rel, n);
    }

    int le_idx = e * E + ei;
    real_t lam = lam_e[le_idx];
    real_t denom = (R(1.0) + gamma) * w_sum + alpha_tilde;
    if (!r_isfinite(denom) || denom <= EPS_PIVOT) return;
    real_t d_lam = xpbd_omega * (-(C + alpha_tilde * lam + gamma * d_n)) / denom;
    if (!r_isfinite(d_lam)) return;
    lam_e[le_idx] = lam + d_lam;

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (w0 > R(0.0)) x[o0 + r] -= w0 * d_lam * n[r];
        if (w1 > R(0.0)) x[o1 + r] += w1 * d_lam * n[r];
    }
}

extern "C" __global__ void cloth_xpbd_hinge_color_kernel(
    int B, int V, int H, int color_start, int color_count,
    real_t k_bend, real_t c_bend,
    real_t xpbd_omega, real_t dt_sub,
    int has_pins,
    const int* __restrict__ color_ids,
    const int* __restrict__ hinges,
    const real_t* __restrict__ rest_theta,
    const real_t* __restrict__ hinge_scale,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ lam_h
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * color_count || k_bend <= R(0.0)) return;
    int e = tid / color_count;
    int li = tid - e * color_count;
    int hi = color_ids[color_start + li];

    real_t sc = hinge_scale[hi];
    if (sc <= EPS_PIVOT) return;

    int i0 = hinges[hi * 4 + 0];
    int i1 = hinges[hi * 4 + 1];
    int i2 = hinges[hi * 4 + 2];
    int i3 = hinges[hi * 4 + 3];
    int base = e * V;

    real_t w0 = (has_pins && pin_mask[base + i0] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i0], EPS_SAFE));
    real_t w1 = (has_pins && pin_mask[base + i1] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i1], EPS_SAFE));
    real_t w2 = (has_pins && pin_mask[base + i2] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i2], EPS_SAFE));
    real_t w3 = (has_pins && pin_mask[base + i3] != 0) ? R(0.0) : (R(1.0) / r_max(m_v[i3], EPS_SAFE));
    if (w0 + w1 + w2 + w3 <= EPS_PIVOT) return;

    int o0 = (base + i0) * 3;
    int o1 = (base + i1) * 3;
    int o2 = (base + i2) * 3;
    int o3 = (base + i3) * 3;
    real_t x0[3] = {x[o0 + 0], x[o0 + 1], x[o0 + 2]};
    real_t x1[3] = {x[o1 + 0], x[o1 + 1], x[o1 + 2]};
    real_t x2[3] = {x[o2 + 0], x[o2 + 1], x[o2 + 2]};
    real_t x3[3] = {x[o3 + 0], x[o3 + 1], x[o3 + 2]};

    real_t edge[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
    real_t L = norm3(edge);
    if (L <= R(1e-7)) return;
    real_t inv_L = R(1.0) / L;
    real_t e_hat[3] = {edge[0] * inv_L, edge[1] * inv_L, edge[2] * inv_L};

    real_t e02[3] = {x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2]};
    real_t e03[3] = {x3[0] - x0[0], x3[1] - x0[1], x3[2] - x0[2]};
    real_t n1[3], n2[3];
    cross3(edge, e02, n1);
    cross3(e03, edge, n2);
    real_t a1 = norm3(n1);
    real_t a2 = norm3(n2);
    if (a1 <= R(1e-9) || a2 <= R(1e-9)) return;

    real_t inv_a1 = R(1.0) / a1;
    real_t inv_a2 = R(1.0) / a2;
    real_t n1h[3] = {n1[0] * inv_a1, n1[1] * inv_a1, n1[2] * inv_a1};
    real_t n2h[3] = {n2[0] * inv_a2, n2[1] * inv_a2, n2[2] * inv_a2};

    real_t n1xn2[3];
    cross3(n1h, n2h, n1xn2);
    real_t sin_t = dot3(n1xn2, e_hat);
    real_t cos_t = r_clamp(dot3(n1h, n2h), R(-1.0), R(1.0));
    real_t theta = r_atan2(sin_t, cos_t);
    real_t C = theta - rest_theta[hi];
    const real_t pi_val = R(3.14159265358979323846);
    if (C > pi_val) C -= R(2.0) * pi_val;
    if (C < -pi_val) C += R(2.0) * pi_val;

    real_t u01 = dot3(e02, e_hat) * inv_L;
    real_t u10 = R(1.0) - u01;
    real_t w01 = dot3(e03, e_hat) * inv_L;
    real_t w10 = R(1.0) - w01;
    real_t c1 = L * inv_a1;
    real_t c2 = L * inv_a2;
    real_t g0[3], g1[3], g2[3], g3[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        g2[r] = -c1 * n1h[r];
        g3[r] = -c2 * n2h[r];
        g0[r] =  u10 * c1 * n1h[r] + w10 * c2 * n2h[r];
        g1[r] =  u01 * c1 * n1h[r] + w01 * c2 * n2h[r];
    }

    real_t w_sum = w0 * dot3(g0, g0) + w1 * dot3(g1, g1) + w2 * dot3(g2, g2) + w3 * dot3(g3, g3);
    if (!r_isfinite(w_sum) || w_sum <= EPS_PIVOT) return;

    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t alpha_tilde = R(1.0) / r_max(k_bend * sc * dt2, R(1e-24));
    real_t gamma = (c_bend > R(0.0)) ? r_min(c_bend / r_max(k_bend * dt_sub, R(1e-18)), R(0.25)) : R(0.0);

    real_t dg = R(0.0);
    if (gamma > R(0.0)) {
        real_t dx0[3] = {x0[0] - x_prev[o0 + 0], x0[1] - x_prev[o0 + 1], x0[2] - x_prev[o0 + 2]};
        real_t dx1[3] = {x1[0] - x_prev[o1 + 0], x1[1] - x_prev[o1 + 1], x1[2] - x_prev[o1 + 2]};
        real_t dx2[3] = {x2[0] - x_prev[o2 + 0], x2[1] - x_prev[o2 + 1], x2[2] - x_prev[o2 + 2]};
        real_t dx3[3] = {x3[0] - x_prev[o3 + 0], x3[1] - x_prev[o3 + 1], x3[2] - x_prev[o3 + 2]};
        dg = dot3(g0, dx0) + dot3(g1, dx1) + dot3(g2, dx2) + dot3(g3, dx3);
    }

    int lh_idx = e * H + hi;
    real_t lam = lam_h[lh_idx];
    real_t denom = (R(1.0) + gamma) * w_sum + alpha_tilde;
    if (!r_isfinite(denom) || denom <= EPS_PIVOT) return;
    real_t d_lam = xpbd_omega * (-(C + alpha_tilde * lam + gamma * dg)) / denom;
    if (!r_isfinite(d_lam)) return;
    lam_h[lh_idx] = lam + d_lam;

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (w0 > R(0.0)) x[o0 + r] = x0[r] + w0 * d_lam * g0[r];
        if (w1 > R(0.0)) x[o1 + r] = x1[r] + w1 * d_lam * g1[r];
        if (w2 > R(0.0)) x[o2 + r] = x2[r] + w2 * d_lam * g2[r];
        if (w3 > R(0.0)) x[o3 + r] = x3[r] + w3 * d_lam * g3[r];
    }
}

extern "C" __global__ void cloth_xpbd_finalize_kernel(
    int B, int V,
    real_t dt_sub, real_t max_speed,
    int has_pins,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask[idx] != 0) {
        x[off + 0] = pin_pos[off + 0];
        x[off + 1] = pin_pos[off + 1];
        x[off + 2] = pin_pos[off + 2];
        v[off + 0] = R(0.0);
        v[off + 1] = R(0.0);
        v[off + 2] = R(0.0);
        return;
    }
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t vx = (x[off + 0] - x_prev[off + 0]) * inv_dt;
    real_t vy = (x[off + 1] - x_prev[off + 1]) * inv_dt;
    real_t vz = (x[off + 2] - x_prev[off + 2]) * inv_dt;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

extern "C" __global__ void cloth_attachment_kernel(
    int B, int V, int N_b, int N_att_bodies, int N_att,
    int mode, int n_sweeps,
    real_t dt_sub, real_t dt_wrench,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const int* __restrict__ att_body_ids,
    const int* __restrict__ att_body_offsets,
    const int* __restrict__ att_vert_ids,
    const real_t* __restrict__ att_local_offsets,
    const real_t* __restrict__ att_compliance,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ bx_0,
    const real_t* __restrict__ bq_0,
    const real_t* __restrict__ binvI_0,
    const real_t* __restrict__ body_inv_w6x6,
    real_t* __restrict__ bx_cur,
    real_t* __restrict__ bq_cur,
    real_t* __restrict__ bv_cur,
    real_t* __restrict__ lam_att,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ wrench_out,
    real_t* __restrict__ att_wrench_out,
    real_t* __restrict__ soft_tau_ext
) {
    solve_body_attachments_device(
        B, V, N_b, N_att_bodies, N_att, mode, n_sweeps,
        dt_sub, dt_wrench, has_pins, m_v, pin_mask,
        att_body_ids, att_body_offsets, att_vert_ids,
        att_local_offsets, att_compliance, body_m,
        bx_0, bq_0, binvI_0, body_inv_w6x6, bx_cur, bq_cur, bv_cur, lam_att,
        x, v, wrench_out, att_wrench_out, soft_tau_ext
    );
}
"""
    return preamble + _CONTINUUM_SHARED_CUDA + body, sdf_vals


def _prepare_body_inputs(
    B: int,
    device: torch.device,
    dtype: torch.dtype,
    body_x: torch.Tensor,
    body_v: torch.Tensor,
    body_radii: torch.Tensor,
    body_mass: torch.Tensor,
    capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    int, int,
    torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None,
]:
    """Normalize rigid-body pose/velocity/radius/mass/capsule tensors into contiguous GPU layouts."""
    if isinstance(body_x, torch.Tensor) and body_x.device == device and body_x.dtype == dtype and body_x.ndim == 3 and body_x.shape[0] == B and body_x.shape[2] == 3 and body_x.is_contiguous():
        bx = body_x
        N_b = int(bx.shape[1])
    else:
        bx = torch.as_tensor(body_x, device=device, dtype=dtype)
        if bx.ndim == 2:
            bx = bx[None].expand(B, -1, -1)
        if bx.shape[-1] == 7:
            bx = bx[..., :3]
        if bx.shape[0] != B or bx.shape[-1] != 3:
            raise ValueError(f'body_x must have shape (B={B}, N_b, 3|7), got {tuple(bx.shape)}')
        N_b = int(bx.shape[1])
        bx = bx.contiguous()

    if isinstance(body_v, torch.Tensor) and body_v.device == device and body_v.dtype == dtype and body_v.ndim == 3 and body_v.shape == (B, N_b, 6) and body_v.is_contiguous():
        bv = body_v
    else:
        bv = torch.as_tensor(body_v, device=device, dtype=dtype)
        if bv.ndim == 2:
            bv = bv[None].expand(B, -1, -1)
        if bv.shape[-1] == 3:
            bv6 = torch.zeros((B, N_b, 6), device=device, dtype=dtype)
            bv6[..., :3] = bv
            bv = bv6
        elif bv.shape[-1] != 6 or bv.shape[0] != B or bv.shape[1] != N_b:
            raise ValueError(f'body_v must have shape (B={B}, N_b={N_b}, 3|6), got {tuple(bv.shape)}')
        bv = bv.contiguous()

    if isinstance(body_radii, torch.Tensor) and body_radii.device == device and body_radii.dtype == dtype and body_radii.shape == (B, N_b) and body_radii.is_contiguous():
        br = body_radii
    else:
        br = torch.as_tensor(body_radii, device=device, dtype=dtype)
        if br.ndim == 1:
            br = br[None].expand(B, -1)
        if br.shape != (B, N_b):
            raise ValueError(f'body_radii must have shape (N_b={N_b},) or (B, N_b), got {tuple(br.shape)}')
        br = br.contiguous()

    if isinstance(body_mass, torch.Tensor) and body_mass.device == device and body_mass.dtype == dtype and body_mass.shape == (B, N_b) and body_mass.is_contiguous():
        bm = body_mass
    else:
        bm = torch.as_tensor(body_mass, device=device, dtype=dtype)
        if bm.ndim == 1:
            bm = bm[None].expand(B, -1)
        if bm.shape != (B, N_b):
            raise ValueError(f'body_mass must have shape (N_b={N_b},) or (B, N_b), got {tuple(bm.shape)}')
        bm = bm.contiguous()

    if capsules is None:
        return bx, bv, br, bm, N_b, 0, None, None, None, None

    cap_a, cap_b, cap_r, cap_owner = capsules
    ca = torch.as_tensor(cap_a, device=device, dtype=dtype)
    cb = torch.as_tensor(cap_b, device=device, dtype=dtype)
    if ca.ndim == 2:
        ca = ca[None].expand(B, -1, -1)
    if cb.ndim == 2:
        cb = cb[None].expand(B, -1, -1)
    N_c = int(ca.shape[1])
    ca = ca.contiguous()
    cb = cb.contiguous()
    cr = torch.as_tensor(cap_r, device=device, dtype=dtype).reshape(N_c).contiguous()
    co = torch.as_tensor(cap_owner, device=device, dtype=torch.int32).reshape(N_c).contiguous()
    return bx, bv, br, bm, N_b, N_c, ca, cb, cr, co


def _prepare_box_inputs(
    B: int,
    device: torch.device,
    dtype: torch.dtype,
    boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Normalize oriented-box (OBB) colliders ``(box_p, box_q_xyzw, box_half, box_owner)`` (zero sync)."""
    if boxes is None:
        return 0, None, None, None, None
    bp_in, bq_in, bh_in, bo_in = boxes
    bp = torch.as_tensor(bp_in, device=device, dtype=dtype)
    bq = torch.as_tensor(bq_in, device=device, dtype=dtype)
    if bp.ndim == 2:
        bp = bp[None].expand(B, -1, -1)
    if bq.ndim == 2:
        bq = bq[None].expand(B, -1, -1)
    N_box = int(bp.shape[1])
    if bp.shape != (B, N_box, 3) or bq.shape != (B, N_box, 4):
        raise ValueError(f'boxes pos/quat must be (B={B}, N_box, 3)/(B, N_box, 4), got {tuple(bp.shape)}/{tuple(bq.shape)}')
    bh = torch.as_tensor(bh_in, device=device, dtype=dtype).reshape(N_box, 3).contiguous()
    bo = torch.as_tensor(bo_in, device=device, dtype=torch.int32).reshape(N_box).contiguous()
    return N_box, bp.contiguous(), bq.contiguous(), bh, bo


# ---------------------------------------------------------------------------
# Shared Helpers: Graph Coloring, Neighbor Exclusion, Attachments, Self-Collision
# ---------------------------------------------------------------------------
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _color_elements_greedy(
    elements: torch.Tensor,
    num_verts: int,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Greedy vertex-conflict-free graph coloring for arbitrary element tuples.

    Two elements share a color only if they share no vertices, enabling
    race-free parallel Gauss-Seidel XPBD launches per color group.
    """
    elems_cpu = elements.detach().to(device='cpu', dtype=torch.int64)
    m = int(elems_cpu.shape[0])
    if m == 0:
        return (
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            [],
        )

    vert_masks = [0] * int(num_verts)
    buckets: list[list[int]] = []
    for eid, row in enumerate(elems_cpu.tolist()):
        forbidden = 0
        for v in row:
            forbidden |= vert_masks[v]
        lsb = (forbidden + 1) & ~forbidden
        c = lsb.bit_length() - 1
        bit = 1 << c
        for v in row:
            vert_masks[v] |= bit
        while len(buckets) <= c:
            buckets.append([])
        buckets[c].append(eid)

    offsets = [0]
    ordered_ids: list[int] = []
    ranges: list[tuple[int, int]] = []
    for grp in buckets:
        if not grp:
            continue
        start = len(ordered_ids)
        ordered_ids.extend(grp)
        offsets.append(len(ordered_ids))
        ranges.append((start, len(grp)))
    return (
        torch.tensor(offsets, dtype=torch.int32),
        torch.tensor(ordered_ids, dtype=torch.int32),
        ranges,
    )


def _build_exclusion_csr(
    num_verts: int,
    elem_tensors: Sequence[torch.Tensor],
    *,
    extra_edges: torch.Tensor | None = None,
    extra_edge_rest: torch.Tensor | None = None,
    min_dist: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sorted CSR neighbor exclusion list ``(excl_offsets [V+1], excl_ids [NNZ])`` on CPU."""
    V = int(num_verts)
    adj: list[set[int]] = [set() for _ in range(V)]
    for elem in elem_tensors:
        e_cpu = elem.detach().to(device='cpu', dtype=torch.int64)
        if e_cpu.numel() == 0:
            continue
        k = int(e_cpu.shape[1])
        for row in e_cpu.tolist():
            for a in range(k):
                va = row[a]
                for b in range(a + 1, k):
                    vb = row[b]
                    if va != vb:
                        adj[va].add(vb)
                        adj[vb].add(va)

    if extra_edges is not None and extra_edge_rest is not None and min_dist > 0.0:
        ee = extra_edges.detach().to(device='cpu', dtype=torch.int64).tolist()
        er = extra_edge_rest.detach().to(device='cpu', dtype=torch.float64).tolist()
        for (u, v), d in zip(ee, er):
            if d < min_dist and u != v:
                adj[u].add(v)
                adj[v].add(u)

    offsets = [0]
    ids: list[int] = []
    for i in range(V):
        nbrs = sorted(adj[i])
        ids.extend(nbrs)
        offsets.append(len(ids))
    if not ids:
        ids = [0]
    return torch.tensor(offsets, dtype=torch.int32), torch.tensor(ids, dtype=torch.int32)


def _color_vertices_and_v2t_csr(
    tets: torch.Tensor,
    num_verts: int,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Welsh-Powell greedy vertex coloring and CSR vertex->tet adjacency for VBD."""
    V = int(num_verts)
    t_cpu = tets.detach().to(device='cpu', dtype=torch.int64).tolist()
    nbrs: list[set[int]] = [set() for _ in range(V)]
    inc: list[list[tuple[int, int]]] = [[] for _ in range(V)]
    for tid, (i0, i1, i2, i3) in enumerate(t_cpu):
        vs = (i0, i1, i2, i3)
        for loc, va in enumerate(vs):
            inc[va].append((tid, loc))
            for vb in vs:
                if vb != va:
                    nbrs[va].add(vb)

    # Descending degree order (Welsh-Powell) minimizes color count
    order = sorted(range(V), key=lambda u: len(nbrs[u]), reverse=True)
    colors = [-1] * V
    buckets: list[list[int]] = []
    for u in order:
        used = 0
        for nb in nbrs[u]:
            c = colors[nb]
            if c >= 0:
                used |= (1 << c)
        lsb = (used + 1) & ~used
        cu = lsb.bit_length() - 1
        colors[u] = cu
        while len(buckets) <= cu:
            buckets.append([])
        buckets[cu].append(u)

    c_offsets = [0]
    c_ids: list[int] = []
    c_ranges: list[tuple[int, int]] = []
    for grp in buckets:
        if not grp:
            continue
        grp.sort()
        st = len(c_ids)
        c_ids.extend(grp)
        c_offsets.append(len(c_ids))
        c_ranges.append((st, len(grp)))

    v2t_ptr = [0]
    v2t_tet: list[int] = []
    v2t_loc: list[int] = []
    for v in range(V):
        for tid, loc in inc[v]:
            v2t_tet.append(tid)
            v2t_loc.append(loc)
        v2t_ptr.append(len(v2t_tet))
    if not v2t_tet:
        v2t_tet = [0]
        v2t_loc = [0]

    return (
        torch.tensor(c_offsets, dtype=torch.int32),
        torch.tensor(c_ids, dtype=torch.int32),
        c_ranges,
        torch.tensor(v2t_ptr, dtype=torch.int32),
        torch.tensor(v2t_tet, dtype=torch.int32),
        torch.tensor(v2t_loc, dtype=torch.int32),
    )


def _prepare_rigid_step_inputs(
    B: int,
    device: torch.device,
    dtype: torch.dtype,
    body_x: torch.Tensor | None,
    body_q: torch.Tensor | None,
    body_v: torch.Tensor | None,
    body_radii: torch.Tensor | None,
    body_mass: torch.Tensor | None,
    body_inv_inertia: torch.Tensor | None,
    capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    *,
    has_attachments: bool,
    has_att_wrench_out: bool,
    body_inv_spatial_inertia: torch.Tensor | None = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None,
    tuple[int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Normalize optional rigid-body pose, orientation, inverse inertia, 6x6 compliance, capsules, and OBB inputs."""
    if body_x is None or body_mass is None:
        return None, (0, None, None, None, None), None, None, None

    bx_in = torch.as_tensor(body_x, device=device, dtype=dtype)
    if bx_in.ndim == 2:
        bx_in = bx_in[None].expand(B, -1, -1)
    bq_in = body_q
    if bx_in.shape[-1] == 7:
        if bq_in is None:
            bq_in = bx_in[..., 3:7]
        bx_in = bx_in[..., :3]
    N_b = int(bx_in.shape[1])

    need_body = (
        (body_v is not None and body_radii is not None)
        or has_attachments
        or has_att_wrench_out
        or (capsules is not None)
        or (boxes is not None)
        or (body_q is not None)
        or (body_inv_inertia is not None)
        or (body_inv_spatial_inertia is not None)
    )
    if not need_body:
        return None, (0, None, None, None, None), None, None, None

    bv_use = body_v if body_v is not None else torch.zeros((B, N_b, 6), device=device, dtype=dtype)
    br_use = body_radii if body_radii is not None else torch.zeros((B, N_b), device=device, dtype=dtype)
    body_pack = _prepare_body_inputs(B, device, dtype, bx_in, bv_use, br_use, body_mass, capsules)
    box_pack = _prepare_box_inputs(B, device, dtype, boxes)

    br_t = body_pack[2]
    bm_t = body_pack[3]
    if bq_in is not None:
        if isinstance(bq_in, torch.Tensor) and bq_in.device == device and bq_in.dtype == dtype and bq_in.shape == (B, N_b, 4) and bq_in.is_contiguous():
            bq = bq_in
        else:
            bq = torch.as_tensor(bq_in, device=device, dtype=dtype)
            if bq.ndim == 2:
                bq = bq[None].expand(B, -1, -1)
            if bq.shape != (B, N_b, 4):
                raise ValueError(f'body_q must have shape (N_b={N_b}, 4) or (B={B}, N_b, 4), got {tuple(bq.shape)}')
            bq = bq.contiguous()
    else:
        bq = torch.zeros((B, N_b, 4), device=device, dtype=dtype)
        bq[..., 3] = 1.0

    if body_inv_inertia is not None:
        if isinstance(body_inv_inertia, torch.Tensor) and body_inv_inertia.device == device and body_inv_inertia.dtype == dtype and body_inv_inertia.shape == (B, N_b, 3, 3) and body_inv_inertia.is_contiguous():
            b_inv_I = body_inv_inertia
        else:
            b_inv_I = torch.as_tensor(body_inv_inertia, device=device, dtype=dtype)
            if b_inv_I.ndim == 3:
                b_inv_I = b_inv_I[None].expand(B, -1, -1, -1)
            if b_inv_I.shape != (B, N_b, 3, 3):
                raise ValueError(
                    f'body_inv_inertia must have shape (N_b={N_b}, 3, 3) or (B={B}, N_b, 3, 3), got {tuple(b_inv_I.shape)}'
                )
            b_inv_I = b_inv_I.contiguous()
    else:
        # Isotropic sphere inertia I = (2/5) * m * r^2 => I^{-1} = 2.5 / (m * r^2) * I_3, 0 when fixed
        free = (bm_t > 1e-12) & (bm_t < 1e12) & (br_t > 1e-12)
        inv_s = torch.where(free, 1.0 / (0.4 * bm_t * br_t * br_t).clamp_min(1e-30), torch.zeros_like(bm_t))
        eye3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
        b_inv_I = (inv_s[..., None, None] * eye3).contiguous()

    b_inv_w6: torch.Tensor | None = None
    if body_inv_spatial_inertia is not None:
        if isinstance(body_inv_spatial_inertia, torch.Tensor) and body_inv_spatial_inertia.device == device and body_inv_spatial_inertia.dtype == dtype and body_inv_spatial_inertia.shape == (B, N_b, 6, 6) and body_inv_spatial_inertia.is_contiguous():
            b_inv_w6 = body_inv_spatial_inertia
        else:
            w6 = torch.as_tensor(body_inv_spatial_inertia, device=device, dtype=dtype)
            if w6.ndim == 3:
                w6 = w6[None].expand(B, -1, -1, -1)
            if w6.shape != (B, N_b, 6, 6):
                raise ValueError(
                    f'body_inv_spatial_inertia must have shape (N_b={N_b}, 6, 6) or (B={B}, N_b, 6, 6), got {tuple(w6.shape)}'
                )
            b_inv_w6 = w6.contiguous()

    return body_pack, box_pack, bq, b_inv_I, b_inv_w6


class _AttachmentManager:
    """Shared CSR rigid-soft attachment & virtual rigid-body state manager."""

    def __init__(self, batch: int, num_verts: int, device: torch.device, dtype: torch.dtype):
        self.batch = int(batch)
        self.V = int(num_verts)
        self.device = device
        self.dtype = dtype

        self._verts_cpu: list[int] = []
        self._bodies_cpu: list[int] = []
        self._offsets_cpu: list[tuple[float, float, float]] = []
        self._comp_cpu: list[float] = []

        self.N_att: int = 0
        self.N_att_bodies: int = 0
        self.att_body_ids: torch.Tensor | None = None
        self.att_body_offsets: torch.Tensor | None = None
        self.att_vert_ids: torch.Tensor | None = None
        self.att_local_offsets: torch.Tensor | None = None
        self.att_compliance: torch.Tensor | None = None
        self.vert_attached_body: torch.Tensor | None = None
        self.lam_att: torch.Tensor | None = None

        self._cached_nb: int = -1
        self._bx_cur: torch.Tensor | None = None
        self._bq_cur: torch.Tensor | None = None
        self._bv_cur: torch.Tensor | None = None
        self._sub_w: torch.Tensor | None = None
        self._w_out_soa: torch.Tensor | None = None
        self._aw_out_soa: torch.Tensor | None = None

    @property
    def has_attachments(self) -> bool:
        return self.N_att > 0

    def clear(self) -> None:
        self._verts_cpu.clear()
        self._bodies_cpu.clear()
        self._offsets_cpu.clear()
        self._comp_cpu.clear()
        self.N_att = 0
        self.N_att_bodies = 0
        self.att_body_ids = None
        self.att_body_offsets = None
        self.att_vert_ids = None
        self.att_local_offsets = None
        self.att_compliance = None
        self.vert_attached_body = None
        self.lam_att = None

    def zero_lambdas(self, env_mask: torch.Tensor | None = None) -> None:
        if self.lam_att is None:
            return
        if env_mask is None:
            self.lam_att.zero_()
        else:
            m = env_mask.reshape(self.batch, 1, 1)
            self.lam_att.copy_(torch.where(m, torch.zeros_like(self.lam_att), self.lam_att))

    def attach(
        self,
        vertex_ids: Sequence[int] | torch.Tensor,
        body_ids: Sequence[int] | torch.Tensor,
        local_offsets: Sequence[Sequence[float]] | torch.Tensor,
        compliance: float | torch.Tensor = 0.0,
    ) -> None:
        v_t = torch.as_tensor(vertex_ids, device='cpu', dtype=torch.int64).reshape(-1)
        n_new = int(v_t.numel())
        if n_new == 0:
            return
        if (v_t < 0).any() or (v_t >= self.V).any():
            raise ValueError(f'vertex_ids must lie in [0, {self.V}), got min={int(v_t.min())}, max={int(v_t.max())}')

        b_t = torch.as_tensor(body_ids, device='cpu', dtype=torch.int64)
        if b_t.ndim == 0:
            b_t = b_t.expand(n_new)
        else:
            b_t = b_t.reshape(n_new)
        if (b_t < 0).any():
            raise ValueError(f'body_ids must be >= 0, got min={int(b_t.min())}')

        lo_t = torch.as_tensor(local_offsets, device='cpu', dtype=torch.float64)
        if lo_t.ndim == 1 and n_new == 1:
            lo_t = lo_t.reshape(1, 3)
        elif lo_t.shape != (n_new, 3):
            raise ValueError(f'local_offsets must have shape ({n_new}, 3), got {tuple(lo_t.shape)}')

        comp_t = torch.as_tensor(compliance, device='cpu', dtype=torch.float64)
        if comp_t.ndim == 0:
            comp_t = comp_t.expand(n_new)
        else:
            comp_t = comp_t.reshape(n_new)
        if (comp_t < 0.0).any():
            raise ValueError('compliance must be >= 0')

        self._verts_cpu.extend(v_t.tolist())
        self._bodies_cpu.extend(b_t.tolist())
        self._offsets_cpu.extend(tuple(float(c) for c in row) for row in lo_t.tolist())
        self._comp_cpu.extend(float(c) for c in comp_t.tolist())
        self._rebuild_gpu()

    def _rebuild_gpu(self) -> None:
        self.N_att = len(self._verts_cpu)
        if self.N_att == 0:
            self.clear()
            return

        by_body: dict[int, list[int]] = {}
        for idx, b in enumerate(self._bodies_cpu):
            by_body.setdefault(int(b), []).append(idx)

        body_ids_sorted = sorted(by_body.keys())
        self.N_att_bodies = len(body_ids_sorted)

        offsets = [0]
        ordered_v: list[int] = []
        ordered_lo: list[tuple[float, float, float]] = []
        ordered_comp: list[float] = []
        vert_body = [-1] * self.V

        for b in body_ids_sorted:
            for idx in by_body[b]:
                vi = self._verts_cpu[idx]
                ordered_v.append(vi)
                ordered_lo.append(self._offsets_cpu[idx])
                ordered_comp.append(self._comp_cpu[idx])
                vert_body[vi] = b
            offsets.append(len(ordered_v))

        self.att_body_ids = torch.tensor(body_ids_sorted, device=self.device, dtype=torch.int32)
        self.att_body_offsets = torch.tensor(offsets, device=self.device, dtype=torch.int32)
        self.att_vert_ids = torch.tensor(ordered_v, device=self.device, dtype=torch.int32)
        self.att_local_offsets = torch.tensor(ordered_lo, device=self.device, dtype=self.dtype)
        self.att_compliance = torch.tensor(ordered_comp, device=self.device, dtype=self.dtype)
        self.vert_attached_body = torch.tensor(vert_body, device=self.device, dtype=torch.int32)
        self.lam_att = torch.zeros((self.batch, self.N_att, 3), device=self.device, dtype=self.dtype)

    def ensure_virtual_bodies_alloc(
        self,
        N_b: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cached_nb != N_b or self._bx_cur is None or self._w_out_soa is None:
            self._cached_nb = N_b
            self._bx_cur = torch.empty((self.batch, N_b, 3), device=self.device, dtype=self.dtype)
            self._bq_cur = torch.empty((self.batch, N_b, 4), device=self.device, dtype=self.dtype)
            self._bv_cur = torch.empty((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
            self._sub_w = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
            self._w_out_soa = torch.empty((6 * N_b, self.batch), device=self.device, dtype=self.dtype)
            self._aw_out_soa = torch.empty((6 * N_b, self.batch), device=self.device, dtype=self.dtype)
        assert (
            self._bx_cur is not None
            and self._bq_cur is not None
            and self._bv_cur is not None
            and self._sub_w is not None
            and self._w_out_soa is not None
            and self._aw_out_soa is not None
        )
        return self._bx_cur, self._bq_cur, self._bv_cur, self._sub_w, self._w_out_soa, self._aw_out_soa

    def ensure_virtual_bodies(
        self,
        bx_0: torch.Tensor,
        bq_0: torch.Tensor,
        bv_0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N_b = int(bx_0.shape[1])
        bx_cur, bq_cur, bv_cur, sub_w, _, _ = self.ensure_virtual_bodies_alloc(N_b)
        bx_cur.copy_(bx_0)
        bq_cur.copy_(bq_0)
        bv_cur.copy_(bv_0)
        sub_w.zero_()
        return bx_cur, bq_cur, bv_cur, sub_w


class _SelfCollisionManager:
    """Shared GPU spatial-hash vertex-vertex self-collision manager."""

    def __init__(
        self,
        batch: int,
        num_verts: int,
        radius: float,
        excl_offsets_cpu: torch.Tensor,
        excl_ids_cpu: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.batch = int(batch)
        self.V = int(num_verts)
        self.radius = float(radius)
        self.d_min = 2.0 * self.radius
        self.M_buckets = max(64, _next_pow2(max(2 * self.V, 64)))
        cell_size = max(2.05 * self.radius, 1e-4)
        self.inv_cell_size = 1.0 / cell_size

        self.excl_offsets = excl_offsets_cpu.to(device=device).contiguous()
        self.excl_ids = excl_ids_cpu.to(device=device).contiguous()
        self.cell_head = torch.empty((self.batch, self.M_buckets), device=device, dtype=torch.int32)
        self.cell_next = torch.empty((self.batch, self.V), device=device, dtype=torch.int32)
        self.cell_coord = torch.empty((self.batch, self.V, 3), device=device, dtype=torch.int32)
        self.dx_buf = torch.empty((self.batch, self.V, 3), device=device, dtype=dtype)
        self.dv_buf = torch.empty((self.batch, self.V, 3), device=device, dtype=dtype)

    def launch_xpbd(
        self,
        mod: NvrtcModule,
        cs: type[ctypes.c_double] | type[ctypes.c_float],
        block_threads: int,
        mu_self: float,
        has_pins: int,
        m_v: torch.Tensor,
        pin_mask: torch.Tensor | None,
        x_prev: torch.Tensor,
        x: torch.Tensor,
    ) -> None:
        if self.V <= 1 or self.radius <= 0.0:
            return
        total_v = self.batch * self.V
        total_v3 = total_v * 3
        total_buckets = self.batch * self.M_buckets
        b_blocks = (total_buckets + block_threads - 1) // block_threads
        v_blocks = (total_v + block_threads - 1) // block_threads
        v3_blocks = (total_v3 + block_threads - 1) // block_threads

        mod.launch(
            'continuum_self_col_clear_hash_kernel',
            (b_blocks, 1, 1), (block_threads, 1, 1),
            [ctypes.c_int(total_buckets), _ptr(self.cell_head)],
        )
        mod.launch(
            'continuum_self_col_insert_hash_kernel',
            (v_blocks, 1, 1), (block_threads, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.M_buckets),
                cs(self.inv_cell_size), _ptr(x),
                _ptr(self.cell_head), _ptr(self.cell_next), _ptr(self.cell_coord),
            ],
        )
        mod.launch(
            'continuum_self_col_xpbd_dx_kernel',
            (v_blocks, 1, 1), (block_threads, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.M_buckets),
                cs(self.d_min), cs(0.5), cs(mu_self),
                ctypes.c_int(has_pins),
                _ptr(m_v), _ptr(pin_mask),
                _ptr(self.excl_offsets), _ptr(self.excl_ids),
                _ptr(self.cell_head), _ptr(self.cell_next), _ptr(self.cell_coord),
                _ptr(x_prev), _ptr(x), _ptr(self.dx_buf),
            ],
        )
        mod.launch(
            'continuum_apply_dx_kernel',
            (v3_blocks, 1, 1), (block_threads, 1, 1),
            [ctypes.c_int(total_v3), _ptr(self.dx_buf), _ptr(x)],
        )

    def launch_explicit(
        self,
        mod: NvrtcModule,
        cs: type[ctypes.c_double] | type[ctypes.c_float],
        block_threads: int,
        dt_sub: float,
        mu_self: float,
        has_pins: int,
        m_v: torch.Tensor,
        pin_mask: torch.Tensor | None,
        x: torch.Tensor,
        v: torch.Tensor,
        passes: int = 3,
    ) -> None:
        if self.V <= 1 or self.radius <= 0.0:
            return
        total_v = self.batch * self.V
        total_v3 = total_v * 3
        total_buckets = self.batch * self.M_buckets
        b_blocks = (total_buckets + block_threads - 1) // block_threads
        v_blocks = (total_v + block_threads - 1) // block_threads
        v3_blocks = (total_v3 + block_threads - 1) // block_threads

        for _ in range(passes):
            mod.launch(
                'continuum_self_col_clear_hash_kernel',
                (b_blocks, 1, 1), (block_threads, 1, 1),
                [ctypes.c_int(total_buckets), _ptr(self.cell_head)],
            )
            mod.launch(
                'continuum_self_col_insert_hash_kernel',
                (v_blocks, 1, 1), (block_threads, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.M_buckets),
                    cs(self.inv_cell_size), _ptr(x),
                    _ptr(self.cell_head), _ptr(self.cell_next), _ptr(self.cell_coord),
                ],
            )
            mod.launch(
                'continuum_self_col_explicit_kernel',
                (v_blocks, 1, 1), (block_threads, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.M_buckets),
                    cs(self.d_min), cs(dt_sub), cs(mu_self),
                    ctypes.c_int(has_pins),
                    _ptr(m_v), _ptr(pin_mask),
                    _ptr(self.excl_offsets), _ptr(self.excl_ids),
                    _ptr(self.cell_head), _ptr(self.cell_next), _ptr(self.cell_coord),
                    _ptr(x), _ptr(v), _ptr(self.dx_buf), _ptr(self.dv_buf),
                ],
            )
            mod.launch(
                'continuum_apply_dx_dv_kernel',
                (v3_blocks, 1, 1), (block_threads, 1, 1),
                [ctypes.c_int(total_v3), _ptr(self.dx_buf), _ptr(self.dv_buf), _ptr(x), _ptr(v)],
            )


# ---------------------------------------------------------------------------
# SoftTetGpuSolver: 3D Stable Neo-Hookean Tetrahedral FEM
# ---------------------------------------------------------------------------
class SoftTetGpuSolver:
    """Batched NVRTC GPU 3D Stable Neo-Hookean tetrahedral FEM solver.

    Supports both symplectic explicit integration (``integrator='explicit'``) and
    unconditionally stable graph-colored GPU XPBD (``integrator='xpbd'``), monolithic
    mass-weighted rigid-soft bonded attachments, and GPU spatial-hash self-collision.
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        verts: torch.Tensor,
        tets: torch.Tensor,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.002,
        substeps: int = 10,
        youngs_modulus: float = 5e4,
        poisson_ratio: float = 0.35,
        density: float = 1100.0,
        rayleigh_alpha: float = 1.0,
        kelvin_beta: float = 0.002,
        sdf_k: float = 8000.0,
        sdf_c: float = 20.0,
        sdf_mu: float = 0.6,
        vertex_radius: float = 0.002,
        max_speed: float = 40.0,
        gravity: tuple[float, float, float] | None = None,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        integrator: str = 'explicit',
        xpbd_iters: int = 8,
        xpbd_omega: float = 0.5,
        vbd_iters: int = 10,
        vbd_chebyshev_rho: float = 0.0,
        enable_self_collision: bool = False,
        volumetric_mode: str = 'auto',
        use_fused_megakernel: bool = True,
        use_cuda_graph: bool = False,
        fast_math: bool = False,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for SoftTetGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if not (-0.99 < float(poisson_ratio) < 0.499):
            raise ValueError(f'poisson_ratio must lie in (-0.99, 0.499), got {poisson_ratio}')
        if integrator not in ('explicit', 'xpbd', 'vbd'):
            raise ValueError(f"integrator must be 'explicit', 'xpbd', or 'vbd', got {integrator!r}")
        if int(xpbd_iters) < 1:
            raise ValueError(f'xpbd_iters must be >= 1, got {xpbd_iters}')
        if int(vbd_iters) < 1:
            raise ValueError(f'vbd_iters must be >= 1, got {vbd_iters}')
        if not (0.0 <= float(vbd_chebyshev_rho) < 1.0):
            raise ValueError(f'vbd_chebyshev_rho must lie in [0, 1), got {vbd_chebyshev_rho}')
        if not (0.0 < float(xpbd_omega) <= 2.0):
            raise ValueError(f'xpbd_omega must lie in (0, 2], got {xpbd_omega}')
        if volumetric_mode not in ('auto', 'anp', 'element'):
            raise ValueError(f"volumetric_mode must be 'auto', 'anp', or 'element', got {volumetric_mode!r}")

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        if self.batch <= 0:
            raise ValueError(f'batch must be >= 1, got {self.batch}')
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.gravity = tuple(float(g) for g in (gravity if gravity is not None else self.world.gravity_m_s2))

        self.integrator = str(integrator)
        self.xpbd_iters = int(xpbd_iters)
        self.xpbd_omega = float(xpbd_omega)
        self.vbd_iters = int(vbd_iters)
        self.vbd_chebyshev_rho = float(vbd_chebyshev_rho)
        self.enable_self_collision = bool(enable_self_collision)
        self.volumetric_mode = str(volumetric_mode)
        self.use_fused_megakernel = bool(use_fused_megakernel)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.fast_math = bool(fast_math)
        self._cuda_graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._cg_ext_f: torch.Tensor | None = None

        self.youngs_modulus = float(youngs_modulus)
        self.poisson_ratio = float(poisson_ratio)
        self.density = float(density)
        self.mu = self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))
        self.lam_phys = (
            self.youngs_modulus * self.poisson_ratio
            / ((1.0 + self.poisson_ratio) * (1.0 - 2.0 * self.poisson_ratio))
        )
        # Smith et al. (2018) shifted Lamé parameter for exact small-strain elasticity
        self.lam_snh = self.lam_phys + self.mu
        self.alpha_snh = 1.0 + self.mu / self.lam_snh
        self.lam = self.lam_phys

        self.rayleigh_alpha = float(rayleigh_alpha)
        self.kelvin_beta = float(kelvin_beta)
        self.sdf_k = float(sdf_k)
        self.sdf_c = float(sdf_c)
        self.sdf_mu = float(sdf_mu)
        self.vertex_radius = float(vertex_radius)
        self.max_speed = float(max_speed)

        # Precompute rest geometry in FP64 on CPU for exact Bm & lumped masses
        v64 = torch.as_tensor(verts, device='cpu', dtype=torch.float64).contiguous()
        t_i32 = torch.as_tensor(tets, device='cpu', dtype=torch.int32).contiguous()
        if v64.ndim != 2 or v64.shape[1] != 3:
            raise ValueError(f'verts must have shape (V, 3), got {tuple(v64.shape)}')
        if t_i32.ndim != 2 or t_i32.shape[1] != 4:
            raise ValueError(f'tets must have shape (T, 4), got {tuple(t_i32.shape)}')
        t_i32 = _orient_tets_positive(v64, t_i32)

        self.V = int(v64.shape[0])
        self.T = int(t_i32.shape[0])

        t_long = t_i32.long()
        v0 = v64[t_long[:, 0]]
        v1 = v64[t_long[:, 1]]
        v2 = v64[t_long[:, 2]]
        v3 = v64[t_long[:, 3]]
        Dm = torch.stack((v1 - v0, v2 - v0, v3 - v0), dim=-1)  # (T, 3, 3)
        vol = torch.linalg.det(Dm) / 6.0
        if (vol <= 1e-15).any():
            raise ValueError('Degenerate tetrahedron with non-positive rest volume detected')
        Bm = torch.linalg.inv(Dm).reshape(self.T, 9)

        # Lumped vertex mass + ANP nodal rest volume & tet valence
        m_v = torch.zeros((self.V,), dtype=torch.float64)
        v0_nodal = torch.zeros((self.V,), dtype=torch.float64)
        v_val = torch.zeros((self.V,), dtype=torch.float64)
        tet_m = 0.25 * self.density * vol
        quart_v = 0.25 * vol
        ones_t = torch.ones_like(vol)
        for k in range(4):
            m_v.index_add_(0, t_long[:, k], tet_m)
            v0_nodal.index_add_(0, t_long[:, k], quart_v)
            v_val.index_add_(0, t_long[:, k], ones_t)
        m_v = m_v.clamp_min(1e-9)
        self._use_anp = (self.integrator == 'xpbd') and (
            self.volumetric_mode == 'anp' or (self.volumetric_mode == 'auto' and self.poisson_ratio >= 0.42)
        )
        self._v0_nodal = v0_nodal.clamp_min(1e-12).to(device=self.device, dtype=self.dtype).contiguous()
        self._v_tet_valence = v_val.clamp_min(1.0).to(device=self.device, dtype=self.dtype).contiguous()

        # Precompute greedy tet coloring on CPU for race-free parallel Gauss-Seidel XPBD
        tet_off_cpu, tet_ids_cpu, tet_ranges = _color_elements_greedy(t_i32, self.V)
        self.tet_color_offsets = tet_off_cpu.to(device=self.device).contiguous()
        self.tet_color_ids = tet_ids_cpu.to(device=self.device).contiguous()
        self._tet_color_ranges = tet_ranges
        self._n_colors = len(tet_ranges)
        self._max_color_cnt = max((cnt for _, cnt in tet_ranges), default=0)

        self.rest_verts = v64.to(device=self.device, dtype=self.dtype).contiguous()
        self.tets = t_i32.to(device=self.device).contiguous()
        surf_faces_cpu = extract_tet_surface_faces(t_i32)
        self._surface_faces = surf_faces_cpu.to(device=self.device).contiguous()
        self._surface_edges = extract_surface_edges(surf_faces_cpu).to(device=self.device).contiguous()
        self._Bm = Bm.to(device=self.device, dtype=self.dtype).contiguous()
        self.rest_volumes = vol.to(device=self.device, dtype=self.dtype).contiguous()
        self.vertex_mass = m_v.to(device=self.device, dtype=self.dtype).contiguous()

        # Persistent batched state
        self.x = self.rest_verts[None].expand(self.batch, self.V, 3).clone().contiguous()
        self.v = torch.zeros((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
        self._f = torch.zeros((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
        self._pin_mask: torch.Tensor | None = None
        self._pin_pos: torch.Tensor | None = None

        self._x_prev: torch.Tensor | None = None
        self._x_tilde: torch.Tensor | None = None
        self._x_cheb_prev: torch.Tensor | None = None
        self._x_soa: torch.Tensor | None = None
        self._lam_d: torch.Tensor | None = None
        self._lam_h: torch.Tensor | None = None
        self._lam_anp: torch.Tensor | None = None
        self._anp_vol: torch.Tensor | None = None
        self._anp_denom: torch.Tensor | None = None
        self._anp_pinc: torch.Tensor | None = None
        self._L_start: torch.Tensor | None = None
        self._soft_tau_ext: torch.Tensor | None = None
        self._sdf_hit_flag: torch.Tensor | None = None
        self._v_color_offsets: torch.Tensor | None = None
        self._v_color_ids: torch.Tensor | None = None
        self._v_color_ranges: list[tuple[int, int]] = []
        self._v_n_colors: int = 0
        self._v_max_color_cnt: int = 0
        self._v2t_ptr: torch.Tensor | None = None
        self._v2t_tet: torch.Tensor | None = None
        self._v2t_loc: torch.Tensor | None = None
        if self.integrator == 'xpbd':
            self._x_prev = torch.empty((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
            self._x_soa = torch.empty((3 * self.V, self.batch), device=self.device, dtype=self.dtype)
            self._lam_d = torch.zeros((self.batch, self.T, 9), device=self.device, dtype=self.dtype)
            self._lam_h = torch.zeros((self.batch, self.T), device=self.device, dtype=self.dtype)
            self._lam_anp = torch.zeros((self.batch, self.V), device=self.device, dtype=self.dtype)
            self._anp_vol = torch.zeros((self.batch, self.V), device=self.device, dtype=self.dtype)
            self._anp_denom = torch.zeros((self.batch, self.V), device=self.device, dtype=self.dtype)
            self._anp_pinc = torch.zeros((self.batch, self.V), device=self.device, dtype=self.dtype)
            self._L_start = torch.zeros((self.batch, 6), device=self.device, dtype=self.dtype)
            self._soft_tau_ext = torch.zeros((self.batch, 6), device=self.device, dtype=self.dtype)
            self._sdf_hit_flag = torch.zeros((self.batch,), device=self.device, dtype=torch.int32)
        elif self.integrator == 'vbd':
            vc_off, vc_ids, vc_ranges, v2t_ptr, v2t_tet, v2t_loc = _color_vertices_and_v2t_csr(t_i32, self.V)
            self._v_color_offsets = vc_off.to(device=self.device).contiguous()
            self._v_color_ids = vc_ids.to(device=self.device).contiguous()
            self._v_color_ranges = vc_ranges
            self._v_n_colors = len(vc_ranges)
            self._v_max_color_cnt = max((cnt for _, cnt in vc_ranges), default=0)
            self._v2t_ptr = v2t_ptr.to(device=self.device).contiguous()
            self._v2t_tet = v2t_tet.to(device=self.device).contiguous()
            self._v2t_loc = v2t_loc.to(device=self.device).contiguous()
            self._x_prev = torch.empty((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
            self._x_tilde = torch.empty((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
            if self.vbd_chebyshev_rho > 0.0:
                self._x_cheb_prev = torch.empty((self.batch, self.V, 3), device=self.device, dtype=self.dtype)

        self._att = _AttachmentManager(self.batch, self.V, self.device, self.dtype)
        self._self_col: _SelfCollisionManager | None = None
        if self.enable_self_collision:
            excl_off, excl_ids = _build_exclusion_csr(self.V, [t_i32])
            self._self_col = _SelfCollisionManager(
                self.batch, self.V, self.vertex_radius, excl_off, excl_ids, self.device, self.dtype
            )

        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_soft_tet_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        self._mod = _compile_continuum_module(
            src,
            'fg_soft_tet_v11_vbdmega',
            use_fp64=use_fp64,
            fast_math=self.fast_math,
            kernel_names=(
                'soft_tet_clear_forces_kernel',
                'soft_tet_neohookean_forces_kernel',
                'soft_tet_integrate_sdf_kernel',
                'soft_tet_integrate_vel_kernel',
                'soft_tet_advance_x_sdf_kernel',
                'soft_tet_couple_bodies_kernel',
                'soft_tet_xpbd_predict_kernel',
                'soft_tet_xpbd_color_kernel',
                'soft_tet_xpbd_fused_mega_kernel',
                'soft_tet_xpbd_env_core_kernel',
                'soft_tet_anp_gather_kernel',
                'soft_tet_anp_solve_kernel',
                'soft_tet_anp_scatter_kernel',
                'soft_tet_xpbd_finalize_kernel',
                'soft_tet_kelvin_damping_kernel',
                'soft_tet_vbd_predict_kernel',
                'soft_tet_vbd_color_kernel',
                'soft_tet_vbd_cheb_kernel',
                'soft_tet_vbd_fused_mega_kernel',
                'soft_tet_attachment_kernel',
                'continuum_xpbd_sdf_contact_kernel',
                'continuum_xpbd_surface_vf_kernel',
                'continuum_xpbd_surface_ee_kernel',
                'continuum_compute_ang_mom_kernel',
                'continuum_xpbd_angular_fix_kernel',
                'continuum_advance_virtual_bodies_kernel',
                'continuum_apply_substep_wrench_kernel',
                'continuum_self_col_clear_hash_kernel',
                'continuum_self_col_insert_hash_kernel',
                'continuum_self_col_xpbd_dx_kernel',
                'continuum_apply_dx_kernel',
                'continuum_self_col_explicit_kernel',
                'continuum_apply_dx_dv_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float

    @property
    def surface_verts(self) -> torch.Tensor:
        """Live zero-copy deformed vertex coordinates ``[B, V, 3]`` for real-time PBR rendering."""
        return self.x

    @property
    def surface_faces(self) -> torch.Tensor:
        """Outward-CCW boundary surface triangle indices ``[F_surf, 3]`` (int32) on GPU."""
        return self._surface_faces

    @property
    def particle_pos(self) -> torch.Tensor:
        """Alias for live vertex positions ``[B, V, 3]``."""
        return self.x

    @property
    def has_rigid_attachments(self) -> bool:
        """Return True when one or more vertices are bonded to rigid bodies."""
        return self._att.has_attachments

    def attach_to_rigid_bodies(
        self,
        vertex_ids: Sequence[int] | torch.Tensor,
        body_ids: Sequence[int] | torch.Tensor,
        local_offsets: Sequence[Sequence[float]] | torch.Tensor,
        compliance: float | torch.Tensor = 0.0,
    ) -> None:
        """Attach mesh vertices to rigid bodies at body-local anchor offsets."""
        self._att.attach(vertex_ids, body_ids, local_offsets, compliance)

    def clear_rigid_attachments(self) -> None:
        """Remove all rigid-soft vertex attachments."""
        self._att.clear()

    def alloc_step_snapshot(self) -> dict[str, torch.Tensor]:
        """Pre-allocate persistent GPU buffers for zero-alloc step state snapshot/restore."""
        return {
            'x': torch.empty_like(self.x),
            'v': torch.empty_like(self.v),
        }

    def save_step_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        """Save live solver tensors into pre-allocated ``snap`` buffers in-place."""
        snap['x'].copy_(self.x)
        snap['v'].copy_(self.v)

    def restore_step_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        """Restore live solver tensors from pre-allocated ``snap`` buffers in-place."""
        self.x.copy_(snap['x'])
        self.v.copy_(snap['v'])

    def reset(self) -> None:
        self.x.copy_(self.rest_verts[None].expand(self.batch, self.V, 3))
        self.v.zero_()
        self._f.zero_()
        if self._lam_d is not None:
            self._lam_d.zero_()
        if self._lam_h is not None:
            self._lam_h.zero_()
        if self._lam_anp is not None:
            self._lam_anp.zero_()
        self._att.zero_lambdas()
        if self._pin_mask is not None and self._pin_pos is not None:
            m = self._pin_mask.bool()[..., None]
            self.x.copy_(torch.where(m, self._pin_pos, self.x))

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-host-sync selective reset of environments where ``env_mask`` is True."""
        if env_mask is None:
            self.reset()
            return
        mb = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        m = mb.reshape(self.batch, 1, 1)
        rest_b = self.rest_verts[None].expand(self.batch, self.V, 3)
        self.x.copy_(torch.where(m, rest_b, self.x))
        self.v.copy_(torch.where(m, torch.zeros_like(self.v), self.v))
        if self._lam_d is not None:
            self._lam_d.copy_(torch.where(mb[:, None, None], torch.zeros_like(self._lam_d), self._lam_d))
        if self._lam_h is not None:
            self._lam_h.copy_(torch.where(mb[:, None], torch.zeros_like(self._lam_h), self._lam_h))
        if self._lam_anp is not None:
            self._lam_anp.copy_(torch.where(mb[:, None], torch.zeros_like(self._lam_anp), self._lam_anp))
        self._att.zero_lambdas(mb)
        if self._pin_mask is not None and self._pin_pos is not None:
            pm = self._pin_mask.bool()[..., None] & m
            self.x.copy_(torch.where(pm, self._pin_pos, self.x))

    def close(self) -> None:
        """Release cached CUDA Graphs."""
        self._cuda_graphs.clear()

    def set_pins(
        self,
        pin_mask: torch.Tensor | None,
        pin_pos: torch.Tensor | None = None,
    ) -> None:
        """Pin selected vertices (`[V]` or `[B, V]` bool/uint8) to `pin_pos` (or current/rest `x`)."""
        self._cuda_graphs.clear()
        if pin_mask is None:
            self._pin_mask = None
            self._pin_pos = None
            return
        pm = torch.as_tensor(pin_mask, device=self.device, dtype=torch.uint8)
        if pm.ndim == 1:
            pm = pm[None].expand(self.batch, -1)
        if pm.shape != (self.batch, self.V):
            raise ValueError(f'pin_mask must have shape (V={self.V},) or (B, V), got {tuple(pm.shape)}')
        self._pin_mask = pm.contiguous()

        if pin_pos is None:
            self._pin_pos = self.x.clone().contiguous()
        else:
            pp = torch.as_tensor(pin_pos, device=self.device, dtype=self.dtype)
            if pp.ndim == 2:
                pp = pp[None].expand(self.batch, -1, -1)
            if pp.shape != (self.batch, self.V, 3):
                raise ValueError(f'pin_pos must have shape (V, 3) or (B, V, 3), got {tuple(pp.shape)}')
            self._pin_pos = pp.contiguous()
        m = self._pin_mask.bool()[..., None]
        self.x.copy_(torch.where(m, self._pin_pos, self.x))
        self.v.copy_(torch.where(m, torch.zeros_like(self.v), self.v))

    def _launch_couple(
        self,
        bx: torch.Tensor,
        bv: torch.Tensor,
        br: torch.Tensor,
        bm: torch.Tensor,
        N_b: int,
        N_c: int,
        ca: torch.Tensor | None,
        cb: torch.Tensor | None,
        cr: torch.Tensor | None,
        co: torch.Tensor | None,
        N_box: int,
        bp: torch.Tensor | None,
        bq: torch.Tensor | None,
        bh: torch.Tensor | None,
        bo: torch.Tensor | None,
        dt_imp: float,
        dt_wrench: float,
        mu: float,
        restitution: float,
        k_user: float,
        c_user: float,
        wrench_out: torch.Tensor,
    ) -> None:
        total_v = self.batch * self.V
        if total_v == 0 or (N_b == 0 and N_c == 0 and N_box == 0):
            return
        cs = self._c_scalar
        blocks = (total_v + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        has_pins = 1 if self._pin_mask is not None else 0
        has_att = 1 if self._att.has_attachments else 0
        args = [
            ctypes.c_int(self.batch), ctypes.c_int(self.V),
            ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
            cs(dt_imp), cs(dt_wrench),
            cs(self.vertex_radius), cs(mu), cs(restitution),
            cs(k_user), cs(c_user),
            ctypes.c_int(has_pins), ctypes.c_int(has_att),
            _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._att.vert_attached_body),
            _ptr(bx), _ptr(bv), _ptr(br), _ptr(bm),
            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
            _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo),
            _ptr(self.x), _ptr(self.v), _ptr(wrench_out),
        ]
        self._mod.launch('soft_tet_couple_bodies_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def couple_rigid_bodies(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        body_radii: torch.Tensor,
        body_mass: torch.Tensor,
        *,
        dt: float | None = None,
        mu: float = 0.5,
        restitution: float = 0.0,
        k_contact: float | None = None,
        c_contact: float | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply exact Newton's 3rd law impulse coupling against rigid spheres/capsules/OBBs.

        Updates vertex velocities in-place by ``+J / m_v`` and returns exact equal-and-opposite
        reaction wrenches ``[B, N_b, 6]`` ``(Fx, Fy, Fz, Tx, Ty, Tz)`` such that
        ``sum(m_v * dv_v) + sum(dt * F_body) == 0``. Zero host sync & CUDAGraph-safe.
        """
        dt_use = float(self.dt if dt is None else dt)
        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
            self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
        )
        N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
        if wrench_out is not None:
            wrench_out.zero_()
            wrench = wrench_out
        else:
            wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
        k_u = float(k_contact) if k_contact is not None else -1.0
        c_u = float(c_contact) if c_contact is not None else -1.0
        self._launch_couple(
            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq, bh, bo,
            dt_use, dt_use, float(mu), float(restitution), k_u, c_u, wrench,
        )
        return wrench

    def _launch_attachment(
        self,
        bx_0: torch.Tensor,
        bq_0: torch.Tensor,
        binvI_0: torch.Tensor,
        binvW6_0: torch.Tensor | None,
        bm: torch.Tensor,
        bx_cur: torch.Tensor,
        bq_cur: torch.Tensor,
        bv_cur: torch.Tensor,
        N_b: int,
        mode: int,
        n_sweeps: int,
        dt_sub: float,
        dt_tot: float,
        has_pins: int,
        wrench_out: torch.Tensor,
        att_wrench_out: torch.Tensor | None,
        soft_tau_ext: torch.Tensor | None,
    ) -> None:
        if not self._att.has_attachments or N_b == 0:
            return
        total_slots = self.batch * self._att.N_att_bodies
        blocks = (total_slots + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        cs = self._c_scalar
        self._mod.launch(
            'soft_tet_attachment_kernel',
            (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                ctypes.c_int(N_b), ctypes.c_int(self._att.N_att_bodies), ctypes.c_int(self._att.N_att),
                ctypes.c_int(mode), ctypes.c_int(n_sweeps),
                cs(dt_sub), cs(dt_tot), ctypes.c_int(has_pins),
                _ptr(self.vertex_mass), _ptr(self._pin_mask),
                _ptr(self._att.att_body_ids), _ptr(self._att.att_body_offsets),
                _ptr(self._att.att_vert_ids), _ptr(self._att.att_local_offsets),
                _ptr(self._att.att_compliance), _ptr(bm),
                _ptr(bx_0), _ptr(bq_0), _ptr(binvI_0), _ptr(binvW6_0),
                _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur),
                _ptr(self._att.lam_att), _ptr(self.x), _ptr(self.v),
                _ptr(wrench_out), _ptr(att_wrench_out), _ptr(soft_tau_ext),
            ],
        )

    def step(
        self,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        ext_forces: torch.Tensor | None = None,
        body_x: torch.Tensor | None = None,
        body_q: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_radii: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        body_inv_inertia: torch.Tensor | None = None,
        body_inv_spatial_inertia: torch.Tensor | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        body_mu: float = 0.5,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        wrench_out: torch.Tensor | None = None,
        attachment_wrench_out: torch.Tensor | None = None,
        enable_surface_contact: bool = True,
    ) -> torch.Tensor | None:
        """Advance 3D Stable Neo-Hookean FEM state by ``dt`` using explicit, XPBD, or VBD substeps."""
        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return None
        n_sub = max(1, int(self.substeps if substeps is None else substeps))

        ext_f_t: torch.Tensor | None = None
        if ext_forces is not None:
            ef = torch.as_tensor(ext_forces, device=self.device, dtype=self.dtype)
            if ef.ndim == 2:
                ef = ef[None].expand(self.batch, -1, -1)
            if ef.shape != (self.batch, self.V, 3):
                raise ValueError(f'ext_forces must have shape (B, V, 3), got {tuple(ef.shape)}')
            ext_f_t = ef.contiguous()

        body_pack, box_pack, bq_0, binvI_0, binvW6_0 = _prepare_rigid_step_inputs(
            self.batch, self.device, self.dtype,
            body_x, body_q, body_v, body_radii, body_mass, body_inv_inertia,
            capsules, boxes,
            has_attachments=self._att.has_attachments,
            has_att_wrench_out=(attachment_wrench_out is not None),
            body_inv_spatial_inertia=body_inv_spatial_inertia,
        )

        if (
            self.use_cuda_graph
            and self.device.type == 'cuda'
            and body_pack is None
            and attachment_wrench_out is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            has_pins = 1 if self._pin_mask is not None else 0
            has_ext = 1 if ext_f_t is not None else 0
            cg_ext_t: torch.Tensor | None = None
            if has_ext:
                if self._cg_ext_f is None:
                    self._cg_ext_f = torch.empty_like(self.x)
                self._cg_ext_f.copy_(ext_f_t)
                cg_ext_t = self._cg_ext_f

            cg_key = (
                dt_tot, n_sub, self.integrator, self.use_fused_megakernel,
                self._use_anp, has_pins, has_ext,
                self.xpbd_iters, self.xpbd_omega, self.vbd_iters, self.vbd_chebyshev_rho,
                self.mu, self.lam_phys, self.rayleigh_alpha, self.kelvin_beta,
                self.sdf_k, self.sdf_c, self.sdf_mu, self.vertex_radius, self.max_speed,
            )
            graph = self._cuda_graphs.get(cg_key)
            if graph is None:
                mutable_tensors = [
                    t for t in (
                        self.x, self.v, self._f,
                        self._x_prev, self._x_tilde, self._x_cheb_prev, self._x_soa,
                        self._lam_d, self._lam_h, self._lam_anp,
                        self._anp_vol, self._anp_denom, self._anp_pinc,
                        self._L_start, self._soft_tau_ext, self._sdf_hit_flag,
                        self._att.lam_att,
                    )
                    if t is not None
                ]
                saved = [t.clone() for t in mutable_tensors]
                try:
                    warmup_stream = torch.cuda.Stream(device=self.device)
                    warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
                    with torch.cuda.stream(warmup_stream):
                        for _ in range(2):
                            self._step_eager(
                                dt_tot, n_sub, cg_ext_t, None, box_pack, None, None, None,
                                body_mu, body_restitution, body_k, body_c,
                                None, None, enable_surface_contact,
                            )
                    torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)
                    for t, s in zip(mutable_tensors, saved):
                        t.copy_(s)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self._step_eager(
                            dt_tot, n_sub, cg_ext_t, None, box_pack, None, None, None,
                            body_mu, body_restitution, body_k, body_c,
                            None, None, enable_surface_contact,
                        )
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
            return None

        return self._step_eager(
            dt_tot, n_sub, ext_f_t, body_pack, box_pack, bq_0, binvI_0, binvW6_0,
            body_mu, body_restitution, body_k, body_c,
            wrench_out, attachment_wrench_out, enable_surface_contact,
        )

    def _step_eager(
        self,
        dt_tot: float,
        n_sub: int,
        ext_f_t: torch.Tensor | None,
        body_pack,
        box_pack,
        bq_0: torch.Tensor | None,
        binvI_0: torch.Tensor | None,
        binvW6_0: torch.Tensor | None,
        body_mu: float,
        body_restitution: float,
        body_k: float | None,
        body_c: float | None,
        wrench_out: torch.Tensor | None,
        attachment_wrench_out: torch.Tensor | None,
        enable_surface_contact: bool,
    ) -> torch.Tensor | None:
        dt_sub = dt_tot / float(n_sub)
        cs = self._c_scalar

        total_v = self.batch * self.V
        total_t = self.batch * self.T
        v_blocks = (total_v + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        t_blocks = (total_t + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        has_pins = 1 if self._pin_mask is not None else 0
        has_ext = 1 if ext_f_t is not None else 0
        has_att = 1 if self._att.has_attachments else 0
        k_u = float(body_k) if body_k is not None else -1.0
        c_u = float(body_c) if body_c is not None else -1.0

        # Fused XPBD fast paths:
        # 1) 1-thread-per-env SoA kernel (zero barriers/atomics, 100% warp lane utilization)
        # 2) Block-per-env shared-memory mega-kernel (small B, ANP, preserve_ang, or surface contact)
        if self.integrator == 'xpbd' and self.use_fused_megakernel and self._self_col is None and total_v > 0:
            n_b_chk = int(body_pack[4]) if body_pack is not None else 0
            n_c_chk = int(body_pack[5]) if body_pack is not None else 0
            n_box_chk = int(box_pack[0])
            preserve_ang_f = 1 if (has_pins == 0 and self.rayleigh_alpha == 0.0) else 0
            use_anp_f = 1 if self._use_anp else 0
            has_att_w_out = 1 if (attachment_wrench_out is not None and n_b_chk > 0) else 0
            avg_color_cnt = self.T / max(self._n_colors, 1)
            can_use_env_soa = (
                self.batch >= 32
                and (not self._use_anp)
                and (preserve_ang_f == 0)
                and n_c_chk == 0
                and n_box_chk == 0
                and n_b_chk <= 32
                and (avg_color_cnt < 16.0 or self.batch >= int(8 * avg_color_cnt))
                and (self.V <= 256 or self.batch >= 512)
            )
            if can_use_env_soa:
                wrench: torch.Tensor | None = None
                att_wrench: torch.Tensor | None = None
                bx_cur = bq_cur = bv_cur = sub_w = w_out_soa = aw_out_soa = None
                if body_pack is not None:
                    bx_0, bv_0, br, bm, N_b, _, _, _, _, _ = body_pack
                    if wrench_out is not None:
                        wrench = wrench_out
                    else:
                        wrench = torch.empty((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
                    if attachment_wrench_out is not None:
                        att_wrench = attachment_wrench_out
                    if N_b > 0:
                        bx_cur, bq_cur, bv_cur, sub_w, w_out_soa, aw_out_soa = (
                            self._att.ensure_virtual_bodies_alloc(N_b)
                        )
                else:
                    bx_0 = bv_0 = br = bm = None
                    N_b = 0
                    if attachment_wrench_out is not None:
                        attachment_wrench_out.zero_()

                xpbd_gamma = min(0.5, self.kelvin_beta / max(dt_sub, 1e-9)) if self.kelvin_beta > 0.0 else 0.0
                grid_x = (self.batch + 31) // 32
                self._mod.launch(
                    'soft_tet_xpbd_env_core_kernel',
                    (grid_x, 1, 1),
                    (32, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.T),
                        ctypes.c_int(n_sub), ctypes.c_int(self.xpbd_iters),
                        ctypes.c_int(N_b), ctypes.c_int(self._att.N_att_bodies),
                        ctypes.c_int(has_pins), ctypes.c_int(has_ext), ctypes.c_int(has_att),
                        ctypes.c_int(has_att_w_out),
                        cs(dt_sub), cs(dt_tot),
                        cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        cs(self.rayleigh_alpha), cs(self.max_speed),
                        cs(self.mu), cs(self.lam_phys),
                        cs(self.xpbd_omega), cs(xpbd_gamma),
                        cs(self.sdf_mu), cs(self.vertex_radius),
                        cs(body_mu), cs(k_u),
                        _ptr(self.tet_color_ids), _ptr(self.tets), _ptr(self._Bm),
                        _ptr(self.rest_volumes), _ptr(self.vertex_mass),
                        _ptr(self._pin_mask), _ptr(self._pin_pos), _ptr(ext_f_t), _ptr(self._sdf_buf),
                        _ptr(self._att.vert_attached_body), _ptr(self._att.att_body_ids),
                        _ptr(self._att.att_body_offsets), _ptr(self._att.att_vert_ids),
                        _ptr(self._att.att_local_offsets), _ptr(self._att.att_compliance),
                        _ptr(bx_0), _ptr(bq_0), _ptr(bv_0), _ptr(br), _ptr(bm),
                        _ptr(binvI_0), _ptr(binvW6_0),
                        _ptr(self.x), _ptr(self.v),
                        _ptr(self._x_soa), _ptr(self._x_prev),
                        _ptr(self._lam_d), _ptr(self._lam_h), _ptr(self._att.lam_att),
                        _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur), _ptr(sub_w),
                        _ptr(w_out_soa), _ptr(aw_out_soa),
                        _ptr(wrench), _ptr(att_wrench),
                    ],
                    shared_mem_bytes=0,
                )
                return wrench

            if n_b_chk <= 32:
                bd = 64 if (self.V <= 64 and self._max_color_cnt <= 64) else (128 if self.V <= 256 else 256)
                r_sz = 8 if self.dtype == torch.float64 else 4
                al8 = lambda n: (n + 7) & ~7

                smem_base = 0
                smem_base = al8(smem_base + 3 * self.V * r_sz)
                smem_base = al8(smem_base + 3 * self.V * r_sz)
                smem_base = al8(smem_base + self.V * r_sz)
                if preserve_ang_f:
                    smem_base = al8(smem_base + 10 * bd * r_sz)
                if use_anp_f:
                    for _ in range(4):
                        smem_base = al8(smem_base + self.V * r_sz)
                    smem_base = al8(smem_base + 3 * self.V * r_sz)

                smem_lam = 0
                smem_lam = al8(smem_lam + 9 * self.T * r_sz)
                smem_lam = al8(smem_lam + self.T * r_sz)
                if has_att:
                    smem_lam = al8(smem_lam + 3 * self._att.N_att * r_sz)

                smem_tail = 0
                if n_b_chk > 0:
                    for mult in (3, 4, 6, 6, 6):
                        smem_tail = al8(smem_tail + mult * n_b_chk * r_sz)
                    if has_att_w_out:
                        smem_tail = al8(smem_tail + 6 * n_b_chk * r_sz)
                if has_att:
                    smem_tail = al8(smem_tail + self.V * 4)
                if has_pins:
                    smem_tail = al8(smem_tail + self.V)

                if smem_base + smem_tail <= 46080:
                    lam_in_smem = 1 if (smem_base + smem_lam + smem_tail <= 46080) else 0
                    smem_bytes = smem_base + (smem_lam if lam_in_smem else 0) + smem_tail
                    wrench: torch.Tensor | None = None
                    att_wrench: torch.Tensor | None = None
                    if body_pack is not None:
                        bx_0, bv_0, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                        N_box, bp, bq_box, bh, bo = box_pack
                        if wrench_out is not None:
                            wrench = wrench_out
                        else:
                            wrench = torch.empty((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
                        if attachment_wrench_out is not None:
                            att_wrench = attachment_wrench_out
                    else:
                        bx_0 = bv_0 = br = bm = ca = cb = cr = co = bp = bq_box = bh = bo = None
                        N_b = N_c = N_box = 0
                        if attachment_wrench_out is not None:
                            attachment_wrench_out.zero_()

                    xpbd_gamma = min(0.5, self.kelvin_beta / max(dt_sub, 1e-9)) if self.kelvin_beta > 0.0 else 0.0
                    en_surf = 1 if (enable_surface_contact and N_b > 0 and (N_c > 0 or N_box > 0)) else 0
                    n_sf = int(self._surface_faces.shape[0]) if en_surf else 0
                    n_se = int(self._surface_edges.shape[0]) if en_surf else 0
                    self._mod.launch(
                        'soft_tet_xpbd_fused_mega_kernel',
                        (self.batch, 1, 1),
                        (bd, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.T),
                            ctypes.c_int(self._n_colors),
                            ctypes.c_int(n_sub), ctypes.c_int(self.xpbd_iters),
                            ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
                            ctypes.c_int(n_sf), ctypes.c_int(n_se),
                            ctypes.c_int(self._att.N_att_bodies), ctypes.c_int(self._att.N_att),
                            ctypes.c_int(has_pins), ctypes.c_int(has_ext), ctypes.c_int(has_att),
                            ctypes.c_int(use_anp_f), ctypes.c_int(preserve_ang_f),
                            ctypes.c_int(en_surf), ctypes.c_int(lam_in_smem),
                            ctypes.c_int(has_att_w_out),
                            cs(dt_sub), cs(dt_tot),
                            cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                            cs(self.rayleigh_alpha), cs(self.max_speed),
                            cs(self.mu), cs(self.lam_phys),
                            cs(self.xpbd_omega), cs(xpbd_gamma),
                            cs(self.sdf_mu), cs(self.vertex_radius),
                            cs(body_mu), cs(k_u),
                            _ptr(self.tet_color_offsets), _ptr(self.tet_color_ids),
                            _ptr(self.tets), _ptr(self._Bm), _ptr(self.rest_volumes),
                            _ptr(self.vertex_mass), _ptr(self._v0_nodal), _ptr(self._v_tet_valence),
                            _ptr(self._pin_mask), _ptr(self._pin_pos), _ptr(ext_f_t), _ptr(self._sdf_buf),
                            _ptr(self._surface_faces), _ptr(self._surface_edges),
                            _ptr(self._att.vert_attached_body), _ptr(self._att.att_body_ids),
                            _ptr(self._att.att_body_offsets), _ptr(self._att.att_vert_ids),
                            _ptr(self._att.att_local_offsets), _ptr(self._att.att_compliance),
                            _ptr(bx_0), _ptr(bq_0), _ptr(bv_0), _ptr(br), _ptr(bm),
                            _ptr(binvI_0), _ptr(binvW6_0),
                            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                            _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                            _ptr(self.x), _ptr(self.v),
                            _ptr(self._lam_d), _ptr(self._lam_h), _ptr(self._att.lam_att),
                            _ptr(wrench), _ptr(att_wrench),
                        ],
                        shared_mem_bytes=smem_bytes,
                    )
                    return wrench

        wrench: torch.Tensor | None = None
        att_wrench: torch.Tensor | None = None
        bx_cur = bq_cur = bv_cur = sub_w = None
        if body_pack is not None:
            N_b = body_pack[4]
            if wrench_out is not None:
                wrench_out.zero_()
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
            if attachment_wrench_out is not None:
                attachment_wrench_out.zero_()
                att_wrench = attachment_wrench_out
            if self._att.has_attachments or self.integrator == 'xpbd':
                bx_cur, bq_cur, bv_cur, sub_w = self._att.ensure_virtual_bodies(body_pack[0], bq_0, body_pack[1])
        elif attachment_wrench_out is not None:
            attachment_wrench_out.zero_()

        if self.integrator == 'vbd':
            assert self._x_prev is not None and self._x_tilde is not None
            assert self._v_color_offsets is not None and self._v_color_ids is not None
            assert self._v2t_ptr is not None and self._v2t_tet is not None and self._v2t_loc is not None
            use_cheb = 1 if (self._x_cheb_prev is not None and self.vbd_chebyshev_rho > 0.0) else 0
            if (
                self.use_fused_megakernel
                and self.V <= 128
                and body_pack is None
                and self._self_col is None
                and total_v > 0
            ):
                bd = min(256, max(64, ((max(self.V, self._v_max_color_cnt) + 31) // 32) * 32))
                r_sz = 8 if self.dtype == torch.float64 else 4
                al8 = lambda n: (n + 7) & ~7
                smem_bytes = 0
                smem_bytes = al8(smem_bytes + 3 * self.V * r_sz)  # s_x
                smem_bytes = al8(smem_bytes + 3 * self.V * r_sz)  # s_xp
                smem_bytes = al8(smem_bytes + 3 * self.V * r_sz)  # s_xtilde
                smem_bytes = al8(smem_bytes + 3 * self.V * r_sz)  # s_v
                smem_bytes = al8(smem_bytes + self.V * r_sz)      # s_mv
                if use_cheb:
                    smem_bytes = al8(smem_bytes + 3 * self.V * r_sz)  # s_xk
                    smem_bytes = al8(smem_bytes + 3 * self.V * r_sz)  # s_xkm1
                if has_pins:
                    smem_bytes = al8(smem_bytes + self.V)         # s_pin_mask
                if smem_bytes <= 46080:
                    self._mod.launch(
                        'soft_tet_vbd_fused_mega_kernel',
                        (self.batch, 1, 1), (bd, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V),
                            ctypes.c_int(self._v_n_colors),
                            ctypes.c_int(n_sub), ctypes.c_int(self.vbd_iters),
                            ctypes.c_int(has_pins), ctypes.c_int(has_ext), ctypes.c_int(use_cheb),
                            cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                            cs(self.rayleigh_alpha), cs(self.max_speed),
                            cs(self.mu), cs(self.lam_snh), cs(self.alpha_snh), cs(self.kelvin_beta),
                            cs(self.sdf_k), cs(self.sdf_c), cs(self.sdf_mu), cs(self.vertex_radius),
                            ctypes.c_double(self.vbd_chebyshev_rho),
                            _ptr(self._v_color_offsets), _ptr(self._v_color_ids),
                            _ptr(self._v2t_ptr), _ptr(self._v2t_tet), _ptr(self._v2t_loc),
                            _ptr(self.tets), _ptr(self._Bm), _ptr(self.rest_volumes),
                            _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._pin_pos),
                            _ptr(ext_f_t), _ptr(self._sdf_buf),
                            _ptr(self._x_prev), _ptr(self._x_tilde), _ptr(self._x_cheb_prev),
                            _ptr(self.x), _ptr(self.v),
                        ],
                        shared_mem_bytes=smem_bytes,
                    )
                    return wrench

            rho2 = self.vbd_chebyshev_rho * self.vbd_chebyshev_rho
            for _ in range(n_sub):
                if total_v > 0:
                    self._mod.launch(
                        'soft_tet_vbd_predict_kernel',
                        (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V),
                            cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                            cs(self.rayleigh_alpha), cs(self.max_speed),
                            ctypes.c_int(has_pins), ctypes.c_int(has_ext),
                            _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._pin_pos),
                            _ptr(ext_f_t), _ptr(self._x_prev), _ptr(self._x_tilde),
                            _ptr(self._x_cheb_prev), _ptr(self.x), _ptr(self.v),
                        ],
                    )
                    omega_cheb = 1.0
                    for it in range(self.vbd_iters):
                        if use_cheb:
                            if it == 0:
                                omega_cheb = 1.0
                            elif it == 1:
                                omega_cheb = 2.0 / (2.0 - rho2)
                            else:
                                omega_cheb = 4.0 / (4.0 - rho2 * omega_cheb)
                            if it > 0:
                                self._f.copy_(self.x)
                        for c_start, c_cnt in self._v_color_ranges:
                            c_blocks = (self.batch * c_cnt + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                            self._mod.launch(
                                'soft_tet_vbd_color_kernel',
                                (c_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                                [
                                    ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                    ctypes.c_int(c_start), ctypes.c_int(c_cnt),
                                    cs(self.mu), cs(self.lam_snh), cs(self.alpha_snh),
                                    cs(self.kelvin_beta), cs(dt_sub),
                                    cs(self.sdf_k), cs(self.sdf_c), cs(self.sdf_mu), cs(self.vertex_radius),
                                    ctypes.c_int(has_pins),
                                    _ptr(self._v_color_ids), _ptr(self._v2t_ptr),
                                    _ptr(self._v2t_tet), _ptr(self._v2t_loc),
                                    _ptr(self.tets), _ptr(self._Bm), _ptr(self.rest_volumes),
                                    _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._sdf_buf),
                                    _ptr(self._x_prev), _ptr(self._x_tilde), _ptr(self.x),
                                ],
                            )
                        if use_cheb and it > 0:
                            self._mod.launch(
                                'soft_tet_vbd_cheb_kernel',
                                (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                                [
                                    ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                    cs(omega_cheb), cs(self.vertex_radius), cs(self.sdf_k),
                                    ctypes.c_int(has_pins), _ptr(self._pin_mask),
                                    _ptr(self._sdf_buf), _ptr(self._f),
                                    _ptr(self._x_cheb_prev), _ptr(self.x),
                                ],
                            )
                    self._mod.launch(
                        'soft_tet_xpbd_finalize_kernel',
                        (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V),
                            cs(dt_sub), cs(self.max_speed), ctypes.c_int(has_pins),
                            _ptr(self._pin_mask), _ptr(self._pin_pos),
                            _ptr(self._x_prev), _ptr(self.x), _ptr(self.v),
                        ],
                    )
                if self._self_col is not None:
                    self._self_col.launch_explicit(
                        self._mod, cs, self.BLOCK_THREADS, dt_sub, self.sdf_mu,
                        has_pins, self.vertex_mass, self._pin_mask, self.x, self.v,
                    )
                if body_pack is not None and wrench is not None:
                    bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                    N_box, bp, bq_box, bh, bo = box_pack
                    self._launch_couple(
                        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq_box, bh, bo,
                        dt_sub, dt_tot, float(body_mu), float(body_restitution), k_u, c_u, wrench,
                    )
            return wrench

        if self.integrator == 'explicit':
            for _ in range(n_sub):
                if total_v > 0:
                    self._mod.launch(
                        'soft_tet_clear_forces_kernel',
                        (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [ctypes.c_int(total_v), _ptr(self._f)],
                    )
                if total_t > 0:
                    self._mod.launch(
                        'soft_tet_neohookean_forces_kernel',
                        (t_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.T),
                            cs(self.mu), cs(self.lam_phys), cs(self.lam_snh), cs(self.alpha_snh),
                            cs(self.kelvin_beta), cs(dt_sub),
                            _ptr(self.tets), _ptr(self._Bm), _ptr(self.rest_volumes),
                            _ptr(self.vertex_mass), _ptr(self.x), _ptr(self.v), _ptr(self._f),
                        ],
                    )
                if body_pack is not None and wrench is not None and self._att.has_attachments and bx_cur is not None:
                    assert bq_0 is not None and binvI_0 is not None and bq_cur is not None and bv_cur is not None
                    bx_0, _, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                    N_box, bp, bq_box, bh, bo = box_pack
                    if total_v > 0:
                        self._mod.launch(
                            'soft_tet_integrate_vel_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                                cs(self.rayleigh_alpha), cs(self.max_speed),
                                ctypes.c_int(has_pins), ctypes.c_int(has_ext),
                                _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(ext_f_t),
                                _ptr(self._f), _ptr(self.v),
                            ],
                        )
                    self._att.zero_lambdas()
                    self._launch_attachment(
                        bx_0, bq_0, binvI_0, binvW6_0, bm, bx_cur, bq_cur, bv_cur, N_b,
                        1, 4, dt_sub, dt_tot, has_pins, wrench, att_wrench, None,
                    )
                    if total_v > 0:
                        self._mod.launch(
                            'soft_tet_advance_x_sdf_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                cs(dt_sub), cs(self.sdf_k), cs(self.sdf_c), cs(self.sdf_mu), cs(self.vertex_radius),
                                ctypes.c_int(has_pins),
                                _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._pin_pos),
                                _ptr(self._sdf_buf), _ptr(self.x), _ptr(self.v),
                            ],
                        )
                    total_b = self.batch * N_b
                    if total_b > 0:
                        b_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                        self._mod.launch(
                            'continuum_advance_virtual_bodies_kernel',
                            (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [ctypes.c_int(total_b), cs(dt_sub), _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur)],
                        )
                    if self._self_col is not None:
                        self._self_col.launch_explicit(
                            self._mod, cs, self.BLOCK_THREADS, dt_sub, self.sdf_mu,
                            has_pins, self.vertex_mass, self._pin_mask, self.x, self.v,
                        )
                    self._launch_couple(
                        bx_cur, bv_cur, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq_box, bh, bo,
                        dt_sub, dt_tot, float(body_mu), float(body_restitution), k_u, c_u, wrench,
                    )
                else:
                    if total_v > 0:
                        self._mod.launch(
                            'soft_tet_integrate_sdf_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                                cs(self.rayleigh_alpha),
                                cs(self.sdf_k), cs(self.sdf_c), cs(self.sdf_mu), cs(self.vertex_radius),
                                cs(self.max_speed),
                                ctypes.c_int(has_pins), ctypes.c_int(has_ext),
                                _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._pin_pos),
                                _ptr(ext_f_t), _ptr(self._sdf_buf), _ptr(self._f),
                                _ptr(self.x), _ptr(self.v),
                            ],
                        )
                    if self._self_col is not None:
                        self._self_col.launch_explicit(
                            self._mod, cs, self.BLOCK_THREADS, dt_sub, self.sdf_mu,
                            has_pins, self.vertex_mass, self._pin_mask, self.x, self.v,
                        )
                    if body_pack is not None and wrench is not None:
                        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                        N_box, bp, bq_box, bh, bo = box_pack
                        self._launch_couple(
                            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq_box, bh, bo,
                            dt_sub, dt_tot, float(body_mu), float(body_restitution), k_u, c_u, wrench,
                        )
            return wrench

        # Unconditionally stable graph-colored GPU XPBD mode
        assert self._x_prev is not None and self._lam_d is not None and self._lam_h is not None
        assert self._L_start is not None and self._soft_tau_ext is not None and self._sdf_hit_flag is not None

        c_B = ctypes.c_int(self.batch)
        c_V = ctypes.c_int(self.V)
        c_T = ctypes.c_int(self.T)
        c_has_pins = ctypes.c_int(has_pins)
        c_has_ext = ctypes.c_int(has_ext)
        c_has_att = ctypes.c_int(has_att)
        c_dt_sub = cs(dt_sub)
        c_dt_tot = cs(dt_tot)
        c_mu = cs(self.mu)
        c_lam_phys = cs(self.lam_phys)
        c_omega = cs(self.xpbd_omega)
        xpbd_gamma = min(0.5, self.kelvin_beta / max(dt_sub, 1e-9)) if self.kelvin_beta > 0.0 else 0.0
        c_gamma = cs(xpbd_gamma)
        preserve_ang = (has_pins == 0) and (self.rayleigh_alpha == 0.0) and (total_v > 0)

        p_mv = _ptr(self.vertex_mass)
        p_pm = _ptr(self._pin_mask)
        p_pp = _ptr(self._pin_pos)
        p_ext = _ptr(ext_f_t)
        p_sdf = _ptr(self._sdf_buf)
        p_xp = _ptr(self._x_prev)
        p_x = _ptr(self.x)
        p_v = _ptr(self.v)
        p_tets = _ptr(self.tets)
        p_bm = _ptr(self._Bm)
        p_v0 = _ptr(self.rest_volumes)
        p_cids = _ptr(self.tet_color_ids)
        p_ld = _ptr(self._lam_d)
        p_lh = _ptr(self._lam_h)
        p_vab = _ptr(self._att.vert_attached_body)
        p_Lstart = _ptr(self._L_start)
        p_stau = _ptr(self._soft_tau_ext)
        p_sdf_hit = _ptr(self._sdf_hit_flag)

        if body_pack is not None:
            bx_0, _, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
            N_box, bp, bq_box, bh, bo = box_pack
        else:
            bx_0 = br = bm = ca = cb = cr = co = bp = bq_box = bh = bo = None
            N_b = N_c = N_box = 0

        for _ in range(n_sub):
            if preserve_ang:
                self._mod.launch(
                    'continuum_compute_ang_mom_kernel',
                    (self.batch, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, c_dt_sub, cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        c_has_ext, ctypes.c_int(0), p_mv, p_ext, _ptr(None), p_x, p_v,
                        p_Lstart, p_stau, p_sdf_hit,
                    ],
                )
            else:
                self._sdf_hit_flag.zero_()
                self._soft_tau_ext.zero_()

            if body_pack is not None and bx_cur is not None and bq_cur is not None and bv_cur is not None and sub_w is not None:
                sub_w.zero_()
                total_b = self.batch * N_b
                if total_b > 0:
                    b_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                    self._mod.launch(
                        'continuum_advance_virtual_bodies_kernel',
                        (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [ctypes.c_int(total_b), c_dt_sub, _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur)],
                    )

            self._lam_d.zero_()
            self._lam_h.zero_()
            if self._lam_anp is not None:
                self._lam_anp.zero_()
            self._att.zero_lambdas()

            if total_v > 0:
                self._mod.launch(
                    'soft_tet_xpbd_predict_kernel',
                    (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, c_dt_sub, cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        cs(self.rayleigh_alpha), cs(self.max_speed), c_has_pins, c_has_ext,
                        p_mv, p_pm, p_pp, p_ext, p_xp, p_x, p_v,
                    ],
                )

            c_use_elem_vol = ctypes.c_int(0 if self._use_anp else 1)
            for _ in range(self.xpbd_iters):
                for c_start, c_cnt in self._tet_color_ranges:
                    c_blocks = (self.batch * c_cnt + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                    self._mod.launch(
                        'soft_tet_xpbd_color_kernel',
                        (c_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            c_B, c_V, c_T, ctypes.c_int(c_start), ctypes.c_int(c_cnt),
                            c_mu, c_lam_phys, c_omega, c_gamma, c_dt_sub, c_has_pins, c_use_elem_vol,
                            p_cids, p_tets, p_bm, p_v0, p_mv, p_pm, p_xp, p_x, p_ld, p_lh,
                        ],
                    )

                if self._use_anp and self.lam_phys > 0.0 and total_t > 0 and total_v > 0:
                    assert self._anp_vol is not None and self._anp_denom is not None
                    assert self._lam_anp is not None and self._anp_pinc is not None
                    for _ in range(2):
                        self._anp_vol.zero_()
                        self._anp_denom.zero_()
                        self._mod.launch(
                            'soft_tet_anp_gather_kernel',
                            (t_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                c_B, c_V, c_T, c_has_pins, p_tets, p_mv, _ptr(self._v_tet_valence),
                                p_pm, p_x, _ptr(self._anp_vol), _ptr(self._anp_denom),
                            ],
                        )
                        self._mod.launch(
                            'soft_tet_anp_solve_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                c_B, c_V, c_lam_phys, c_dt_sub, cs(1.4),
                                _ptr(self._v0_nodal), _ptr(self._anp_vol), _ptr(self._anp_denom),
                                _ptr(self._lam_anp), _ptr(self._anp_pinc),
                            ],
                        )
                        self._mod.launch(
                            'soft_tet_clear_forces_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [ctypes.c_int(total_v), _ptr(self._f)],
                        )
                        self._mod.launch(
                            'soft_tet_anp_scatter_kernel',
                            (t_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                c_B, c_V, c_T, c_has_pins, p_tets, p_mv, p_pm,
                                _ptr(self._anp_pinc), p_x, _ptr(self._f),
                            ],
                        )
                        total_v3 = total_v * 3
                        v3_blocks = (total_v3 + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                        self._mod.launch(
                            'continuum_apply_dx_kernel',
                            (v3_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [ctypes.c_int(total_v3), _ptr(self._f), p_x],
                        )

                if self._self_col is not None:
                    self._self_col.launch_xpbd(
                        self._mod, cs, self.BLOCK_THREADS, self.sdf_mu,
                        has_pins, self.vertex_mass, self._pin_mask, self._x_prev, self.x,
                    )

                if total_v > 0:
                    self._mod.launch(
                        'continuum_xpbd_sdf_contact_kernel',
                        (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            c_B, c_V, ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
                            c_dt_sub, c_dt_tot, cs(self.sdf_mu), cs(self.vertex_radius),
                            cs(body_mu), cs(k_u), c_has_pins, c_has_att,
                            p_mv, p_pm, p_pp, p_vab, p_sdf,
                            _ptr(bx_0), _ptr(bx_cur), _ptr(bv_cur), _ptr(br), _ptr(bm),
                            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                            _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                            p_xp, p_x, _ptr(wrench), _ptr(sub_w), p_stau, p_sdf_hit,
                        ],
                    )
                    if enable_surface_contact and N_b > 0 and (N_c > 0 or N_box > 0):
                        n_sf = int(self._surface_faces.shape[0])
                        if n_sf > 0:
                            sf_blocks = (self.batch * n_sf + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                            self._mod.launch(
                                'continuum_xpbd_surface_vf_kernel',
                                (sf_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                                [
                                    c_B, c_V, ctypes.c_int(n_sf), ctypes.c_int(N_b),
                                    ctypes.c_int(N_c), ctypes.c_int(N_box),
                                    c_dt_sub, c_dt_tot, cs(self.vertex_radius), cs(body_mu), cs(k_u),
                                    c_has_pins, c_has_att, ctypes.c_int(0),
                                    _ptr(self._surface_faces), p_mv, p_pm, p_vab,
                                    _ptr(bx_0), _ptr(bx_cur), _ptr(bv_cur), _ptr(bm),
                                    _ptr(bq_0), _ptr(bq_cur), _ptr(binvI_0),
                                    _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                                    _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                                    p_xp, p_x, _ptr(wrench), _ptr(sub_w), p_stau,
                                ],
                            )
                        n_se = int(self._surface_edges.shape[0])
                        if n_se > 0:
                            se_blocks = (self.batch * n_se + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                            self._mod.launch(
                                'continuum_xpbd_surface_ee_kernel',
                                (se_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                                [
                                    c_B, c_V, ctypes.c_int(n_se), ctypes.c_int(N_b),
                                    ctypes.c_int(N_c), ctypes.c_int(N_box),
                                    c_dt_sub, c_dt_tot, cs(self.vertex_radius), cs(body_mu), cs(k_u),
                                    c_has_pins, c_has_att,
                                    _ptr(self._surface_edges), p_mv, p_pm, p_vab,
                                    _ptr(bx_0), _ptr(bx_cur), _ptr(bv_cur), _ptr(bm),
                                    _ptr(bq_0), _ptr(bq_cur), _ptr(binvI_0),
                                    _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                                    _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                                    p_xp, p_x, _ptr(wrench), _ptr(sub_w), p_stau,
                                ],
                            )

                if body_pack is not None and wrench is not None and self._att.has_attachments and bx_cur is not None:
                    assert bx_0 is not None and bq_0 is not None and binvI_0 is not None and bm is not None
                    assert bq_cur is not None and bv_cur is not None
                    self._launch_attachment(
                        bx_0, bq_0, binvI_0, binvW6_0, bm, bx_cur, bq_cur, bv_cur, N_b,
                        0, 1, dt_sub, dt_tot, has_pins, wrench, att_wrench,
                        self._soft_tau_ext if preserve_ang else None,
                    )

            if total_v > 0:
                self._mod.launch(
                    'soft_tet_xpbd_finalize_kernel',
                    (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, c_dt_sub, cs(self.max_speed), c_has_pins,
                        p_pm, p_pp, p_xp, p_x, p_v,
                    ],
                )
            if preserve_ang:
                self._mod.launch(
                    'continuum_xpbd_angular_fix_kernel',
                    (self.batch, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [c_B, c_V, p_mv, p_Lstart, p_stau, p_sdf_hit, p_x, p_v],
                )
            if body_pack is not None and N_b > 0 and sub_w is not None and bv_cur is not None:
                total_b = self.batch * N_b
                b_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                self._mod.launch(
                    'continuum_apply_substep_wrench_kernel',
                    (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, ctypes.c_int(N_b), c_dt_tot, _ptr(bm),
                        _ptr(bq_0), _ptr(binvI_0), _ptr(binvW6_0), _ptr(bq_cur), _ptr(sub_w), _ptr(bv_cur),
                    ],
                )

        return wrench

    def compute_tet_volumes(self) -> torch.Tensor:
        """Compute current signed tetrahedron volumes ``[B, T]``."""
        t = self.tets.long()
        x0 = self.x[:, t[:, 0]]
        x1 = self.x[:, t[:, 1]]
        x2 = self.x[:, t[:, 2]]
        x3 = self.x[:, t[:, 3]]
        return torch.sum(torch.linalg.cross(x1 - x0, x2 - x0, dim=-1) * (x3 - x0), dim=-1) / 6.0

    def compute_det_f(self) -> torch.Tensor:
        """Compute exact per-tetrahedron volume ratio ``det(F) = V_cur / V_0`` ``[B, T]``."""
        return self.compute_tet_volumes() / self.rest_volumes[None, :].clamp_min(1e-18)

    def min_det_f(self) -> torch.Tensor:
        """Minimum deformation gradient determinant ``min_t det(F_t)`` ``[B]`` (> 0 means zero inversion)."""
        return self.compute_det_f().amin(dim=-1)

    def linear_momentum(self) -> torch.Tensor:
        """Total linear momentum ``[B, 3]`` across all vertices."""
        return (self.vertex_mass[None, :, None] * self.v).sum(dim=1)

    def angular_momentum(self) -> torch.Tensor:
        """Total angular momentum about origin ``[B, 3]`` across all vertices."""
        p = self.vertex_mass[None, :, None] * self.v
        return torch.linalg.cross(self.x, p, dim=-1).sum(dim=1)

    def compute_vbd_energy(
        self,
        dt_sub: float,
        x_tilde: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute total conservative VBD incremental potential ``[B]`` at current ``self.x``."""
        dt2 = max(float(dt_sub), 1e-12) ** 2
        yt = self._x_tilde if x_tilde is None else x_tilde
        if yt is None:
            e_in = torch.zeros((self.batch,), device=self.device, dtype=torch.float64)
        else:
            diff = (self.x - yt).to(torch.float64)
            e_in = 0.5 / dt2 * (self.vertex_mass[None, :, None].to(torch.float64) * (diff * diff)).sum(dim=(1, 2))
        t = self.tets.long()
        x64 = self.x.to(torch.float64)
        x0, x1, x2, x3 = x64[:, t[:, 0]], x64[:, t[:, 1]], x64[:, t[:, 2]], x64[:, t[:, 3]]
        Ds = torch.stack((x1 - x0, x2 - x0, x3 - x0), dim=-1)  # (B, T, 3, 3)
        Bm = self._Bm.to(torch.float64).reshape(1, self.T, 3, 3)
        F = Ds @ Bm
        J = torch.linalg.det(F)
        f2 = (F * F).sum(dim=(-2, -1))
        e_elas = (
            self.rest_volumes[None, :].to(torch.float64)
            * (0.5 * self.mu * (f2 - 3.0) + 0.5 * self.lam_snh * ((J - self.alpha_snh) ** 2))
        ).sum(dim=1)
        q_sdf = self.world.query(x64)
        pen = (self.vertex_radius - q_sdf.phi).clamp_min(0.0)
        e_sdf = 0.5 * self.sdf_k * (pen * pen).sum(dim=1)
        return e_in + e_elas + e_sdf

    def check_finite(self) -> bool:
        return bool(torch.isfinite(self.x).all().item() and torch.isfinite(self.v).all().item())


# ---------------------------------------------------------------------------
# ClothShellGpuSolver: 2D Thin-Shell / Cloth on NVRTC GPU
# ---------------------------------------------------------------------------
class ClothShellGpuSolver:
    """Batched NVRTC GPU 2D thin-shell / cloth solver.

    Supports both symplectic explicit integration (``integrator='explicit'``) and
    unconditionally stable graph-colored GPU XPBD (``integrator='xpbd'``), monolithic
    mass-weighted rigid-soft bonded attachments, and GPU spatial-hash self-collision.
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        verts: torch.Tensor,
        tris: torch.Tensor,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.004,
        substeps: int = 16,
        area_density: float = 0.25,
        k_stretch: float = 350.0,
        c_stretch: float = 1.2,
        k_shear: float = 100.0,
        c_shear: float = 0.5,
        k_bend: float = 5e-4,
        c_bend: float = 5e-5,
        aero_rho: float = 1.225,
        aero_cd: float = 0.8,
        aero_cs: float = 0.05,
        wind: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rayleigh_alpha: float = 0.6,
        sdf_k: float = 4000.0,
        sdf_c: float = 15.0,
        sdf_mu: float = 0.55,
        thickness: float = 0.003,
        max_speed: float = 30.0,
        gravity: tuple[float, float, float] | None = None,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        integrator: str = 'explicit',
        xpbd_iters: int = 8,
        xpbd_omega: float = 0.5,
        enable_self_collision: bool = False,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for ClothShellGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if integrator not in ('explicit', 'xpbd'):
            raise ValueError(f"integrator must be 'explicit' or 'xpbd', got {integrator!r}")
        if int(xpbd_iters) < 1:
            raise ValueError(f'xpbd_iters must be >= 1, got {xpbd_iters}')
        if not (0.0 < float(xpbd_omega) <= 2.0):
            raise ValueError(f'xpbd_omega must lie in (0, 2], got {xpbd_omega}')

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        if self.batch <= 0:
            raise ValueError(f'batch must be >= 1, got {self.batch}')
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.gravity = tuple(float(g) for g in (gravity if gravity is not None else self.world.gravity_m_s2))

        self.integrator = str(integrator)
        self.xpbd_iters = int(xpbd_iters)
        self.xpbd_omega = float(xpbd_omega)
        self.enable_self_collision = bool(enable_self_collision)

        self.area_density = float(area_density)
        self.k_stretch = float(k_stretch)
        self.c_stretch = float(c_stretch)
        self.k_shear = float(k_shear)
        self.c_shear = float(c_shear)
        self.k_bend = float(k_bend)
        self.c_bend = float(c_bend)
        self.aero_rho = float(aero_rho)
        self.aero_cd = float(aero_cd)
        self.aero_cs = float(aero_cs)
        self.wind = tuple(float(w) for w in wind)
        self.rayleigh_alpha = float(rayleigh_alpha)
        self.sdf_k = float(sdf_k)
        self.sdf_c = float(sdf_c)
        self.sdf_mu = float(sdf_mu)
        self.thickness = float(thickness)
        self.max_speed = float(max_speed)

        v64 = torch.as_tensor(verts, device='cpu', dtype=torch.float64).contiguous()
        f_i32 = torch.as_tensor(tris, device='cpu', dtype=torch.int32).contiguous()
        if v64.ndim != 2 or v64.shape[1] != 3:
            raise ValueError(f'verts must have shape (V, 3), got {tuple(v64.shape)}')
        if f_i32.ndim != 2 or f_i32.shape[1] != 3:
            raise ValueError(f'tris must have shape (F, 3), got {tuple(f_i32.shape)}')

        self.V = int(v64.shape[0])
        self.F = int(f_i32.shape[0])

        edges, edge_rest, edge_is_shear, hinges, hinge_theta, hinge_scale = extract_cloth_topology(v64, f_i32)
        self.E = int(edges.shape[0])
        self.H = int(hinges.shape[0])

        # Area-weighted lumped vertex mass (each triangle gives 1/3 of its mass to its 3 vertices)
        f_long = f_i32.long()
        e1 = v64[f_long[:, 1]] - v64[f_long[:, 0]]
        e2 = v64[f_long[:, 2]] - v64[f_long[:, 0]]
        tri_area = 0.5 * torch.linalg.vector_norm(torch.linalg.cross(e1, e2, dim=-1), dim=-1)
        m_v = torch.zeros((self.V,), dtype=torch.float64)
        tri_m = (self.area_density * tri_area) / 3.0
        for k in range(3):
            m_v.index_add_(0, f_long[:, k], tri_m)
        m_v = m_v.clamp_min(1e-7)

        # Precompute greedy edge + hinge colorings on CPU for race-free Gauss-Seidel XPBD
        edge_off_cpu, edge_ids_cpu, edge_ranges = _color_elements_greedy(edges, self.V)
        hinge_off_cpu, hinge_ids_cpu, hinge_ranges = _color_elements_greedy(hinges, self.V)
        self.edge_color_offsets = edge_off_cpu.to(device=self.device).contiguous()
        self.edge_color_ids = edge_ids_cpu.to(device=self.device).contiguous()
        self._edge_color_ranges = edge_ranges
        self.hinge_color_offsets = hinge_off_cpu.to(device=self.device).contiguous()
        self.hinge_color_ids = hinge_ids_cpu.to(device=self.device).contiguous()
        self._hinge_color_ranges = hinge_ranges

        self.rest_verts = v64.to(device=self.device, dtype=self.dtype).contiguous()
        self.tris = f_i32.to(device=self.device).contiguous()
        self._surface_edges = extract_surface_edges(f_i32).to(device=self.device).contiguous()
        self.edges = edges.to(device=self.device).contiguous()
        self._edge_rest = edge_rest.to(device=self.device, dtype=self.dtype).contiguous()
        self._edge_is_shear = edge_is_shear.to(device=self.device).contiguous()
        self.hinges = hinges.to(device=self.device).contiguous()
        self._hinge_rest_theta = hinge_theta.to(device=self.device, dtype=self.dtype).contiguous()
        self._hinge_scale = hinge_scale.to(device=self.device, dtype=self.dtype).contiguous()
        self.vertex_mass = m_v.to(device=self.device, dtype=self.dtype).contiguous()

        self.x = self.rest_verts[None].expand(self.batch, self.V, 3).clone().contiguous()
        self.v = torch.zeros((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
        self._f = torch.zeros((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
        self._pin_mask: torch.Tensor | None = None
        self._pin_pos: torch.Tensor | None = None

        self._x_prev: torch.Tensor | None = None
        self._lam_e: torch.Tensor | None = None
        self._lam_h: torch.Tensor | None = None
        self._L_start: torch.Tensor | None = None
        self._soft_tau_ext: torch.Tensor | None = None
        self._sdf_hit_flag: torch.Tensor | None = None
        if self.integrator == 'xpbd':
            self._x_prev = torch.empty((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
            self._lam_e = torch.zeros((self.batch, self.E), device=self.device, dtype=self.dtype)
            self._lam_h = torch.zeros((self.batch, self.H), device=self.device, dtype=self.dtype)
            self._L_start = torch.zeros((self.batch, 6), device=self.device, dtype=self.dtype)
            self._soft_tau_ext = torch.zeros((self.batch, 6), device=self.device, dtype=self.dtype)
            self._sdf_hit_flag = torch.zeros((self.batch,), device=self.device, dtype=torch.int32)

        self._att = _AttachmentManager(self.batch, self.V, self.device, self.dtype)
        self._self_col: _SelfCollisionManager | None = None
        if self.enable_self_collision:
            excl_off, excl_ids = _build_exclusion_csr(
                self.V, [f_i32],
                extra_edges=edges, extra_edge_rest=edge_rest, min_dist=2.05 * self.thickness,
            )
            self._self_col = _SelfCollisionManager(
                self.batch, self.V, self.thickness, excl_off, excl_ids, self.device, self.dtype
            )

        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_cloth_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        self._mod = _compile_continuum_module(
            src,
            'fg_cloth_v6_rotdel',
            use_fp64=use_fp64,
            kernel_names=(
                'cloth_clear_forces_kernel',
                'cloth_edge_forces_kernel',
                'cloth_dihedral_bend_kernel',
                'cloth_aero_drag_kernel',
                'cloth_integrate_sdf_kernel',
                'cloth_integrate_vel_kernel',
                'cloth_advance_x_sdf_kernel',
                'cloth_couple_bodies_kernel',
                'cloth_xpbd_predict_kernel',
                'cloth_xpbd_edge_color_kernel',
                'cloth_xpbd_hinge_color_kernel',
                'cloth_xpbd_finalize_kernel',
                'cloth_attachment_kernel',
                'continuum_xpbd_sdf_contact_kernel',
                'continuum_xpbd_surface_vf_kernel',
                'continuum_xpbd_surface_ee_kernel',
                'continuum_compute_ang_mom_kernel',
                'continuum_xpbd_angular_fix_kernel',
                'continuum_advance_virtual_bodies_kernel',
                'continuum_apply_substep_wrench_kernel',
                'continuum_self_col_clear_hash_kernel',
                'continuum_self_col_insert_hash_kernel',
                'continuum_self_col_xpbd_dx_kernel',
                'continuum_apply_dx_kernel',
                'continuum_self_col_explicit_kernel',
                'continuum_apply_dx_dv_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float

    @property
    def surface_verts(self) -> torch.Tensor:
        """Live zero-copy deformed cloth vertex coordinates ``[B, V, 3]`` for PBR rendering."""
        return self.x

    @property
    def surface_faces(self) -> torch.Tensor:
        """Cloth triangle indices ``[F, 3]`` (int32) on GPU."""
        return self.tris

    @property
    def particle_pos(self) -> torch.Tensor:
        """Alias for live cloth vertex positions ``[B, V, 3]``."""
        return self.x

    @property
    def has_rigid_attachments(self) -> bool:
        """Return True when one or more vertices are bonded to rigid bodies."""
        return self._att.has_attachments

    def attach_to_rigid_bodies(
        self,
        vertex_ids: Sequence[int] | torch.Tensor,
        body_ids: Sequence[int] | torch.Tensor,
        local_offsets: Sequence[Sequence[float]] | torch.Tensor,
        compliance: float | torch.Tensor = 0.0,
    ) -> None:
        """Attach mesh vertices to rigid bodies at body-local anchor offsets."""
        self._att.attach(vertex_ids, body_ids, local_offsets, compliance)

    def clear_rigid_attachments(self) -> None:
        """Remove all rigid-soft vertex attachments."""
        self._att.clear()

    def alloc_step_snapshot(self) -> dict[str, torch.Tensor]:
        """Pre-allocate persistent GPU buffers for zero-alloc step state snapshot/restore."""
        snap: dict[str, torch.Tensor] = {
            'x': torch.empty_like(self.x),
            'v': torch.empty_like(self.v),
        }
        if self._lam_e is not None:
            snap['lam_e'] = torch.empty_like(self._lam_e)
        if self._lam_h is not None:
            snap['lam_h'] = torch.empty_like(self._lam_h)
        if self._att.lam_att is not None:
            snap['lam_att'] = torch.empty_like(self._att.lam_att)
        return snap

    def save_step_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        """Save live solver tensors into pre-allocated ``snap`` buffers in-place."""
        snap['x'].copy_(self.x)
        snap['v'].copy_(self.v)
        if self._lam_e is not None and 'lam_e' in snap:
            snap['lam_e'].copy_(self._lam_e)
        if self._lam_h is not None and 'lam_h' in snap:
            snap['lam_h'].copy_(self._lam_h)
        if self._att.lam_att is not None and 'lam_att' in snap:
            snap['lam_att'].copy_(self._att.lam_att)

    def restore_step_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        """Restore live solver tensors from pre-allocated ``snap`` buffers in-place."""
        self.x.copy_(snap['x'])
        self.v.copy_(snap['v'])
        if self._lam_e is not None and 'lam_e' in snap:
            self._lam_e.copy_(snap['lam_e'])
        if self._lam_h is not None and 'lam_h' in snap:
            self._lam_h.copy_(snap['lam_h'])
        if self._att.lam_att is not None and 'lam_att' in snap:
            self._att.lam_att.copy_(snap['lam_att'])

    def reset(self) -> None:
        self.x.copy_(self.rest_verts[None].expand(self.batch, self.V, 3))
        self.v.zero_()
        self._f.zero_()
        if self._lam_e is not None:
            self._lam_e.zero_()
        if self._lam_h is not None:
            self._lam_h.zero_()
        self._att.zero_lambdas()
        if self._pin_mask is not None and self._pin_pos is not None:
            m = self._pin_mask.bool()[..., None]
            self.x.copy_(torch.where(m, self._pin_pos, self.x))

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-host-sync selective reset of environments where ``env_mask`` is True."""
        if env_mask is None:
            self.reset()
            return
        mb = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        m = mb.reshape(self.batch, 1, 1)
        rest_b = self.rest_verts[None].expand(self.batch, self.V, 3)
        self.x.copy_(torch.where(m, rest_b, self.x))
        self.v.copy_(torch.where(m, torch.zeros_like(self.v), self.v))
        if self._lam_e is not None:
            self._lam_e.copy_(torch.where(mb[:, None], torch.zeros_like(self._lam_e), self._lam_e))
        if self._lam_h is not None:
            self._lam_h.copy_(torch.where(mb[:, None], torch.zeros_like(self._lam_h), self._lam_h))
        self._att.zero_lambdas(mb)
        if self._pin_mask is not None and self._pin_pos is not None:
            pm = self._pin_mask.bool()[..., None] & m
            self.x.copy_(torch.where(pm, self._pin_pos, self.x))

    def set_pins(
        self,
        pin_mask: torch.Tensor | None,
        pin_pos: torch.Tensor | None = None,
    ) -> None:
        if pin_mask is None:
            self._pin_mask = None
            self._pin_pos = None
            return
        pm = torch.as_tensor(pin_mask, device=self.device, dtype=torch.uint8)
        if pm.ndim == 1:
            pm = pm[None].expand(self.batch, -1)
        if pm.shape != (self.batch, self.V):
            raise ValueError(f'pin_mask must have shape (V={self.V},) or (B, V), got {tuple(pm.shape)}')
        self._pin_mask = pm.contiguous()

        if pin_pos is None:
            self._pin_pos = self.x.clone().contiguous()
        else:
            pp = torch.as_tensor(pin_pos, device=self.device, dtype=self.dtype)
            if pp.ndim == 2:
                pp = pp[None].expand(self.batch, -1, -1)
            if pp.shape != (self.batch, self.V, 3):
                raise ValueError(f'pin_pos must have shape (V, 3) or (B, V, 3), got {tuple(pp.shape)}')
            self._pin_pos = pp.contiguous()
        m = self._pin_mask.bool()[..., None]
        self.x.copy_(torch.where(m, self._pin_pos, self.x))
        self.v.copy_(torch.where(m, torch.zeros_like(self.v), self.v))

    def _launch_couple(
        self,
        bx: torch.Tensor,
        bv: torch.Tensor,
        br: torch.Tensor,
        bm: torch.Tensor,
        N_b: int,
        N_c: int,
        ca: torch.Tensor | None,
        cb: torch.Tensor | None,
        cr: torch.Tensor | None,
        co: torch.Tensor | None,
        N_box: int,
        bp: torch.Tensor | None,
        bq: torch.Tensor | None,
        bh: torch.Tensor | None,
        bo: torch.Tensor | None,
        dt_imp: float,
        dt_wrench: float,
        mu: float,
        restitution: float,
        k_user: float,
        c_user: float,
        wrench_out: torch.Tensor,
    ) -> None:
        total_v = self.batch * self.V
        if total_v == 0 or (N_b == 0 and N_c == 0 and N_box == 0):
            return
        cs = self._c_scalar
        blocks = (total_v + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        has_pins = 1 if self._pin_mask is not None else 0
        has_att = 1 if self._att.has_attachments else 0
        args = [
            ctypes.c_int(self.batch), ctypes.c_int(self.V),
            ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
            cs(dt_imp), cs(dt_wrench),
            cs(self.thickness), cs(mu), cs(restitution),
            cs(k_user), cs(c_user),
            ctypes.c_int(has_pins), ctypes.c_int(has_att),
            _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._att.vert_attached_body),
            _ptr(bx), _ptr(bv), _ptr(br), _ptr(bm),
            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
            _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo),
            _ptr(self.x), _ptr(self.v), _ptr(wrench_out),
        ]
        self._mod.launch('cloth_couple_bodies_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def couple_rigid_bodies(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        body_radii: torch.Tensor,
        body_mass: torch.Tensor,
        *,
        dt: float | None = None,
        mu: float = 0.5,
        restitution: float = 0.0,
        k_contact: float | None = None,
        c_contact: float | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dt_use = float(self.dt if dt is None else dt)
        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
            self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
        )
        N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
        if wrench_out is not None:
            wrench_out.zero_()
            wrench = wrench_out
        else:
            wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
        k_u = float(k_contact) if k_contact is not None else -1.0
        c_u = float(c_contact) if c_contact is not None else -1.0
        self._launch_couple(
            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq, bh, bo,
            dt_use, dt_use, float(mu), float(restitution), k_u, c_u, wrench,
        )
        return wrench

    def _launch_attachment(
        self,
        bx_0: torch.Tensor,
        bq_0: torch.Tensor,
        binvI_0: torch.Tensor,
        binvW6_0: torch.Tensor | None,
        bm: torch.Tensor,
        bx_cur: torch.Tensor,
        bq_cur: torch.Tensor,
        bv_cur: torch.Tensor,
        N_b: int,
        mode: int,
        n_sweeps: int,
        dt_sub: float,
        dt_tot: float,
        has_pins: int,
        wrench_out: torch.Tensor,
        att_wrench_out: torch.Tensor | None,
        soft_tau_ext: torch.Tensor | None,
    ) -> None:
        if not self._att.has_attachments or N_b == 0:
            return
        total_slots = self.batch * self._att.N_att_bodies
        blocks = (total_slots + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        cs = self._c_scalar
        self._mod.launch(
            'cloth_attachment_kernel',
            (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                ctypes.c_int(N_b), ctypes.c_int(self._att.N_att_bodies), ctypes.c_int(self._att.N_att),
                ctypes.c_int(mode), ctypes.c_int(n_sweeps),
                cs(dt_sub), cs(dt_tot), ctypes.c_int(has_pins),
                _ptr(self.vertex_mass), _ptr(self._pin_mask),
                _ptr(self._att.att_body_ids), _ptr(self._att.att_body_offsets),
                _ptr(self._att.att_vert_ids), _ptr(self._att.att_local_offsets),
                _ptr(self._att.att_compliance), _ptr(bm),
                _ptr(bx_0), _ptr(bq_0), _ptr(binvI_0), _ptr(binvW6_0),
                _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur),
                _ptr(self._att.lam_att), _ptr(self.x), _ptr(self.v),
                _ptr(wrench_out), _ptr(att_wrench_out), _ptr(soft_tau_ext),
            ],
        )

    def step(
        self,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        ext_forces: torch.Tensor | None = None,
        body_x: torch.Tensor | None = None,
        body_q: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_radii: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        body_inv_inertia: torch.Tensor | None = None,
        body_inv_spatial_inertia: torch.Tensor | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        body_mu: float = 0.5,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        wrench_out: torch.Tensor | None = None,
        attachment_wrench_out: torch.Tensor | None = None,
        enable_surface_contact: bool = True,
    ) -> torch.Tensor | None:
        """Advance 2D thin-shell / cloth state by ``dt`` using explicit or XPBD substeps."""
        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return None
        n_sub = max(1, int(self.substeps if substeps is None else substeps))
        dt_sub = dt_tot / float(n_sub)
        cs = self._c_scalar

        ext_f_t: torch.Tensor | None = None
        if ext_forces is not None:
            ef = torch.as_tensor(ext_forces, device=self.device, dtype=self.dtype)
            if ef.ndim == 2:
                ef = ef[None].expand(self.batch, -1, -1)
            if ef.shape != (self.batch, self.V, 3):
                raise ValueError(f'ext_forces must have shape (B, V, 3), got {tuple(ef.shape)}')
            ext_f_t = ef.contiguous()

        body_pack, box_pack, bq_0, binvI_0, binvW6_0 = _prepare_rigid_step_inputs(
            self.batch, self.device, self.dtype,
            body_x, body_q, body_v, body_radii, body_mass, body_inv_inertia,
            capsules, boxes,
            has_attachments=self._att.has_attachments,
            has_att_wrench_out=(attachment_wrench_out is not None),
            body_inv_spatial_inertia=body_inv_spatial_inertia,
        )

        wrench: torch.Tensor | None = None
        att_wrench: torch.Tensor | None = None
        bx_cur = bq_cur = bv_cur = sub_w = None
        if body_pack is not None:
            N_b = body_pack[4]
            if wrench_out is not None:
                wrench_out.zero_()
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
            if attachment_wrench_out is not None:
                attachment_wrench_out.zero_()
                att_wrench = attachment_wrench_out
            if self._att.has_attachments or self.integrator == 'xpbd':
                bx_cur, bq_cur, bv_cur, sub_w = self._att.ensure_virtual_bodies(body_pack[0], bq_0, body_pack[1])
        elif attachment_wrench_out is not None:
            attachment_wrench_out.zero_()

        total_v = self.batch * self.V
        total_e = self.batch * self.E
        total_h = self.batch * self.H
        total_f = self.batch * self.F
        v_blocks = (total_v + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        e_blocks = (total_e + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        h_blocks = (total_h + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        f_blocks = (total_f + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        has_pins = 1 if self._pin_mask is not None else 0
        has_ext = 1 if ext_f_t is not None else 0
        has_att = 1 if self._att.has_attachments else 0
        k_u = float(body_k) if body_k is not None else -1.0
        c_u = float(body_c) if body_c is not None else -1.0

        if self.integrator == 'explicit':
            for _ in range(n_sub):
                if total_v > 0:
                    self._mod.launch(
                        'cloth_clear_forces_kernel',
                        (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [ctypes.c_int(total_v), _ptr(self._f)],
                    )
                if total_e > 0:
                    self._mod.launch(
                        'cloth_edge_forces_kernel',
                        (e_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.E),
                            cs(self.k_stretch), cs(self.c_stretch),
                            cs(self.k_shear), cs(self.c_shear),
                            cs(dt_sub),
                            _ptr(self.edges), _ptr(self._edge_rest), _ptr(self._edge_is_shear),
                            _ptr(self.vertex_mass), _ptr(self.x), _ptr(self.v), _ptr(self._f),
                        ],
                    )
                if total_h > 0:
                    self._mod.launch(
                        'cloth_dihedral_bend_kernel',
                        (h_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.H),
                            cs(self.k_bend), cs(self.c_bend), cs(dt_sub),
                            _ptr(self.hinges), _ptr(self._hinge_rest_theta), _ptr(self._hinge_scale),
                            _ptr(self.vertex_mass), _ptr(self.x), _ptr(self.v), _ptr(self._f),
                        ],
                    )
                if total_f > 0:
                    self._mod.launch(
                        'cloth_aero_drag_kernel',
                        (f_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.V), ctypes.c_int(self.F),
                            cs(self.aero_rho), cs(self.aero_cd), cs(self.aero_cs),
                            cs(self.wind[0]), cs(self.wind[1]), cs(self.wind[2]),
                            _ptr(self.tris), _ptr(self.x), _ptr(self.v), _ptr(self._f),
                        ],
                    )
                if body_pack is not None and wrench is not None and self._att.has_attachments and bx_cur is not None:
                    assert bq_0 is not None and binvI_0 is not None and bq_cur is not None and bv_cur is not None
                    bx_0, _, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                    N_box, bp, bq_box, bh, bo = box_pack
                    if total_v > 0:
                        self._mod.launch(
                            'cloth_integrate_vel_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                                cs(self.rayleigh_alpha), cs(self.max_speed),
                                ctypes.c_int(has_pins), ctypes.c_int(has_ext),
                                _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(ext_f_t),
                                _ptr(self._f), _ptr(self.v),
                            ],
                        )
                    self._att.zero_lambdas()
                    self._launch_attachment(
                        bx_0, bq_0, binvI_0, binvW6_0, bm, bx_cur, bq_cur, bv_cur, N_b,
                        1, 4, dt_sub, dt_tot, has_pins, wrench, att_wrench, None,
                    )
                    if total_v > 0:
                        self._mod.launch(
                            'cloth_advance_x_sdf_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                cs(dt_sub), cs(self.sdf_k), cs(self.sdf_c), cs(self.sdf_mu), cs(self.thickness),
                                ctypes.c_int(has_pins),
                                _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._pin_pos),
                                _ptr(self._sdf_buf), _ptr(self.x), _ptr(self.v),
                            ],
                        )
                    total_b = self.batch * N_b
                    if total_b > 0:
                        b_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                        self._mod.launch(
                            'continuum_advance_virtual_bodies_kernel',
                            (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [ctypes.c_int(total_b), cs(dt_sub), _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur)],
                        )
                    if self._self_col is not None:
                        self._self_col.launch_explicit(
                            self._mod, cs, self.BLOCK_THREADS, dt_sub, self.sdf_mu,
                            has_pins, self.vertex_mass, self._pin_mask, self.x, self.v,
                        )
                    self._launch_couple(
                        bx_cur, bv_cur, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq_box, bh, bo,
                        dt_sub, dt_tot, float(body_mu), float(body_restitution), k_u, c_u, wrench,
                    )
                else:
                    if total_v > 0:
                        self._mod.launch(
                            'cloth_integrate_sdf_kernel',
                            (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self.V),
                                cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                                cs(self.rayleigh_alpha),
                                cs(self.sdf_k), cs(self.sdf_c), cs(self.sdf_mu), cs(self.thickness),
                                cs(self.max_speed),
                                ctypes.c_int(has_pins), ctypes.c_int(has_ext),
                                _ptr(self.vertex_mass), _ptr(self._pin_mask), _ptr(self._pin_pos),
                                _ptr(ext_f_t), _ptr(self._sdf_buf), _ptr(self._f),
                                _ptr(self.x), _ptr(self.v),
                            ],
                        )
                    if self._self_col is not None:
                        self._self_col.launch_explicit(
                            self._mod, cs, self.BLOCK_THREADS, dt_sub, self.sdf_mu,
                            has_pins, self.vertex_mass, self._pin_mask, self.x, self.v,
                        )
                    if body_pack is not None and wrench is not None:
                        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                        N_box, bp, bq_box, bh, bo = box_pack
                        self._launch_couple(
                            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq_box, bh, bo,
                            dt_sub, dt_tot, float(body_mu), float(body_restitution), k_u, c_u, wrench,
                        )
            return wrench

        # Unconditionally stable graph-colored GPU XPBD mode
        assert self._x_prev is not None and self._lam_e is not None and self._lam_h is not None
        assert self._L_start is not None and self._soft_tau_ext is not None and self._sdf_hit_flag is not None

        c_B = ctypes.c_int(self.batch)
        c_V = ctypes.c_int(self.V)
        c_E = ctypes.c_int(self.E)
        c_H = ctypes.c_int(self.H)
        c_has_pins = ctypes.c_int(has_pins)
        c_has_ext = ctypes.c_int(has_ext)
        c_has_att = ctypes.c_int(has_att)
        has_aero = (self.aero_rho > 0.0) and (self.aero_cd > 0.0 or self.aero_cs > 0.0) and (total_f > 0)
        c_has_aero = ctypes.c_int(1 if has_aero else 0)
        c_dt_sub = cs(dt_sub)
        c_dt_tot = cs(dt_tot)
        c_omega = cs(self.xpbd_omega)
        preserve_ang = (has_pins == 0) and (self.rayleigh_alpha == 0.0) and (total_v > 0)

        p_mv = _ptr(self.vertex_mass)
        p_pm = _ptr(self._pin_mask)
        p_pp = _ptr(self._pin_pos)
        p_ext = _ptr(ext_f_t)
        p_faero = _ptr(self._f)
        p_sdf = _ptr(self._sdf_buf)
        p_xp = _ptr(self._x_prev)
        p_x = _ptr(self.x)
        p_v = _ptr(self.v)
        p_edges = _ptr(self.edges)
        p_erest = _ptr(self._edge_rest)
        p_eshear = _ptr(self._edge_is_shear)
        p_ecids = _ptr(self.edge_color_ids)
        p_hinges = _ptr(self.hinges)
        p_htheta = _ptr(self._hinge_rest_theta)
        p_hscale = _ptr(self._hinge_scale)
        p_hcids = _ptr(self.hinge_color_ids)
        p_le = _ptr(self._lam_e)
        p_lh = _ptr(self._lam_h)
        p_vab = _ptr(self._att.vert_attached_body)
        p_Lstart = _ptr(self._L_start)
        p_stau = _ptr(self._soft_tau_ext)
        p_sdf_hit = _ptr(self._sdf_hit_flag)

        if body_pack is not None:
            bx_0, _, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
            N_box, bp, bq_box, bh, bo = box_pack
        else:
            bx_0 = br = bm = ca = cb = cr = co = bp = bq_box = bh = bo = None
            N_b = N_c = N_box = 0

        for _ in range(n_sub):
            if has_aero and total_v > 0:
                self._mod.launch(
                    'cloth_clear_forces_kernel',
                    (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [ctypes.c_int(total_v), p_faero],
                )
                self._mod.launch(
                    'cloth_aero_drag_kernel',
                    (f_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, ctypes.c_int(self.F),
                        cs(self.aero_rho), cs(self.aero_cd), cs(self.aero_cs),
                        cs(self.wind[0]), cs(self.wind[1]), cs(self.wind[2]),
                        _ptr(self.tris), p_x, p_v, p_faero,
                    ],
                )

            if preserve_ang:
                self._mod.launch(
                    'continuum_compute_ang_mom_kernel',
                    (self.batch, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, c_dt_sub, cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        c_has_ext, c_has_aero, p_mv, p_ext, p_faero, p_x, p_v,
                        p_Lstart, p_stau, p_sdf_hit,
                    ],
                )
            else:
                self._sdf_hit_flag.zero_()
                self._soft_tau_ext.zero_()

            if body_pack is not None and bx_cur is not None and bq_cur is not None and bv_cur is not None and sub_w is not None:
                sub_w.zero_()
                total_b = self.batch * N_b
                if total_b > 0:
                    b_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                    self._mod.launch(
                        'continuum_advance_virtual_bodies_kernel',
                        (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [ctypes.c_int(total_b), c_dt_sub, _ptr(bx_cur), _ptr(bq_cur), _ptr(bv_cur)],
                    )

            self._lam_e.zero_()
            self._lam_h.zero_()
            self._att.zero_lambdas()

            if total_v > 0:
                self._mod.launch(
                    'cloth_xpbd_predict_kernel',
                    (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, c_dt_sub, cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        cs(self.rayleigh_alpha), cs(self.max_speed), c_has_pins, c_has_ext, c_has_aero,
                        p_mv, p_pm, p_pp, p_ext, p_faero, p_xp, p_x, p_v,
                    ],
                )

            for _ in range(self.xpbd_iters):
                for c_start, c_cnt in self._edge_color_ranges:
                    c_blocks = (self.batch * c_cnt + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                    self._mod.launch(
                        'cloth_xpbd_edge_color_kernel',
                        (c_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            c_B, c_V, c_E, ctypes.c_int(c_start), ctypes.c_int(c_cnt),
                            cs(self.k_stretch), cs(self.c_stretch),
                            cs(self.k_shear), cs(self.c_shear),
                            c_omega, c_dt_sub, c_has_pins,
                            p_ecids, p_edges, p_erest, p_eshear, p_mv, p_pm, p_xp, p_x, p_le,
                        ],
                    )

                if self.k_bend > 0.0:
                    for c_start, c_cnt in self._hinge_color_ranges:
                        c_blocks = (self.batch * c_cnt + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                        self._mod.launch(
                            'cloth_xpbd_hinge_color_kernel',
                            (c_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                c_B, c_V, c_H, ctypes.c_int(c_start), ctypes.c_int(c_cnt),
                                cs(self.k_bend), cs(self.c_bend),
                                c_omega, c_dt_sub, c_has_pins,
                                p_hcids, p_hinges, p_htheta, p_hscale, p_mv, p_pm, p_xp, p_x, p_lh,
                            ],
                        )

                if self._self_col is not None:
                    self._self_col.launch_xpbd(
                        self._mod, cs, self.BLOCK_THREADS, self.sdf_mu,
                        has_pins, self.vertex_mass, self._pin_mask, self._x_prev, self.x,
                    )

                if total_v > 0:
                    self._mod.launch(
                        'continuum_xpbd_sdf_contact_kernel',
                        (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            c_B, c_V, ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
                            c_dt_sub, c_dt_tot, cs(self.sdf_mu), cs(self.thickness),
                            cs(body_mu), cs(k_u), c_has_pins, c_has_att,
                            p_mv, p_pm, p_pp, p_vab, p_sdf,
                            _ptr(bx_0), _ptr(bx_cur), _ptr(bv_cur), _ptr(br), _ptr(bm),
                            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                            _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                            p_xp, p_x, _ptr(wrench), _ptr(sub_w), p_stau, p_sdf_hit,
                        ],
                    )
                    if enable_surface_contact and N_b > 0 and (N_c > 0 or N_box > 0):
                        n_sf = int(self.tris.shape[0])
                        if n_sf > 0:
                            sf_blocks = (self.batch * n_sf + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                            self._mod.launch(
                                'continuum_xpbd_surface_vf_kernel',
                                (sf_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                                [
                                    c_B, c_V, ctypes.c_int(n_sf), ctypes.c_int(N_b),
                                    ctypes.c_int(N_c), ctypes.c_int(N_box),
                                    c_dt_sub, c_dt_tot, cs(self.thickness), cs(body_mu), cs(k_u),
                                    c_has_pins, c_has_att, ctypes.c_int(1),
                                    _ptr(self.tris), p_mv, p_pm, p_vab,
                                    _ptr(bx_0), _ptr(bx_cur), _ptr(bv_cur), _ptr(bm),
                                    _ptr(bq_0), _ptr(bq_cur), _ptr(binvI_0),
                                    _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                                    _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                                    p_xp, p_x, _ptr(wrench), _ptr(sub_w), p_stau,
                                ],
                            )
                        n_se = int(self._surface_edges.shape[0])
                        if n_se > 0:
                            se_blocks = (self.batch * n_se + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                            self._mod.launch(
                                'continuum_xpbd_surface_ee_kernel',
                                (se_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                                [
                                    c_B, c_V, ctypes.c_int(n_se), ctypes.c_int(N_b),
                                    ctypes.c_int(N_c), ctypes.c_int(N_box),
                                    c_dt_sub, c_dt_tot, cs(self.thickness), cs(body_mu), cs(k_u),
                                    c_has_pins, c_has_att,
                                    _ptr(self._surface_edges), p_mv, p_pm, p_vab,
                                    _ptr(bx_0), _ptr(bx_cur), _ptr(bv_cur), _ptr(bm),
                                    _ptr(bq_0), _ptr(bq_cur), _ptr(binvI_0),
                                    _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                                    _ptr(bp), _ptr(bq_box), _ptr(bh), _ptr(bo),
                                    p_xp, p_x, _ptr(wrench), _ptr(sub_w), p_stau,
                                ],
                            )

                if body_pack is not None and wrench is not None and self._att.has_attachments and bx_cur is not None:
                    assert bx_0 is not None and bq_0 is not None and binvI_0 is not None and bm is not None
                    assert bq_cur is not None and bv_cur is not None
                    self._launch_attachment(
                        bx_0, bq_0, binvI_0, binvW6_0, bm, bx_cur, bq_cur, bv_cur, N_b,
                        0, 1, dt_sub, dt_tot, has_pins, wrench, att_wrench,
                        self._soft_tau_ext if preserve_ang else None,
                    )

            if total_v > 0:
                self._mod.launch(
                    'cloth_xpbd_finalize_kernel',
                    (v_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, c_V, c_dt_sub, cs(self.max_speed), c_has_pins,
                        p_pm, p_pp, p_xp, p_x, p_v,
                    ],
                )
            if preserve_ang:
                self._mod.launch(
                    'continuum_xpbd_angular_fix_kernel',
                    (self.batch, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [c_B, c_V, p_mv, p_Lstart, p_stau, p_sdf_hit, p_x, p_v],
                )
            if body_pack is not None and N_b > 0 and sub_w is not None and bv_cur is not None:
                total_b = self.batch * N_b
                b_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                self._mod.launch(
                    'continuum_apply_substep_wrench_kernel',
                    (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        c_B, ctypes.c_int(N_b), c_dt_tot, _ptr(bm),
                        _ptr(bq_0), _ptr(binvI_0), _ptr(binvW6_0), _ptr(bq_cur), _ptr(sub_w), _ptr(bv_cur),
                    ],
                )

        return wrench

    def linear_momentum(self) -> torch.Tensor:
        return (self.vertex_mass[None, :, None] * self.v).sum(dim=1)

    def angular_momentum(self) -> torch.Tensor:
        """Total angular momentum about origin ``[B, 3]`` across all vertices."""
        p = self.vertex_mass[None, :, None] * self.v
        return torch.linalg.cross(self.x, p, dim=-1).sum(dim=1)

    def check_finite(self) -> bool:
        return bool(torch.isfinite(self.x).all().item() and torch.isfinite(self.v).all().item())


# ---------------------------------------------------------------------------
# MultiSoftContactGpuSolver: Batched Soft-to-Soft Spatial-Hash VF Contact
# ---------------------------------------------------------------------------
_MULTISOFT_CUDA_BODY = r"""
extern "C" __global__ void multisoft_clear_hash_kernel(
    int total_buckets,
    int* __restrict__ cell_head
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_buckets) return;
    cell_head[idx] = -1;
}

extern "C" __global__ void multisoft_insert_tri_hash_kernel(
    int B, int V, int F, int M_buckets,
    real_t inv_cell,
    const int* __restrict__ faces,
    const real_t* __restrict__ x,
    int* __restrict__ cell_head,
    int* __restrict__ tri_next,
    int* __restrict__ tri_cell
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * F) return;
    int e = tid / F;
    int fi = tid - e * F;
    int base = e * V;
    int i0 = faces[fi * 3 + 0];
    int i1 = faces[fi * 3 + 1];
    int i2 = faces[fi * 3 + 2];
    int o0 = (base + i0) * 3;
    int o1 = (base + i1) * 3;
    int o2 = (base + i2) * 3;
    real_t cx = (x[o0 + 0] + x[o1 + 0] + x[o2 + 0]) / R(3.0);
    real_t cy = (x[o0 + 1] + x[o1 + 1] + x[o2 + 1]) / R(3.0);
    real_t cz = (x[o0 + 2] + x[o1 + 2] + x[o2 + 2]) / R(3.0);
    int ix = (int)floor((double)(cx * inv_cell));
    int iy = (int)floor((double)(cy * inv_cell));
    int iz = (int)floor((double)(cz * inv_cell));
    uint32_t b = cont_spatial_hash(ix, iy, iz, (uint32_t)(M_buckets - 1));
    tri_cell[tid * 3 + 0] = ix;
    tri_cell[tid * 3 + 1] = iy;
    tri_cell[tid * 3 + 2] = iz;
    tri_next[tid] = atomicExch(cell_head + e * M_buckets + (int)b, fi);
}

extern "C" __global__ void multisoft_vf_pass_kernel(
    int B, int Va, int Vb, int Fb, int M_buckets,
    real_t inv_cell_b, real_t radius, real_t mu, real_t relax, real_t max_pen_b,
    int has_pinA, int has_pinB, int b_is_shell,
    const real_t* __restrict__ mA,
    const uint8_t* __restrict__ pinA,
    const real_t* __restrict__ xA_ref,
    const real_t* __restrict__ xA,
    const real_t* __restrict__ mB,
    const uint8_t* __restrict__ pinB,
    const int* __restrict__ facesB,
    const real_t* __restrict__ xB_ref,
    const real_t* __restrict__ xB,
    const int* __restrict__ cell_headB,
    const int* __restrict__ tri_nextB,
    const int* __restrict__ tri_cellB,
    real_t* __restrict__ dxA,
    real_t* __restrict__ dxB,
    int* __restrict__ cntA,
    int* __restrict__ cntB
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * Va) return;
    int e = tid / Va;
    int va = tid - e * Va;
    if (has_pinA && pinA[e * Va + va] != 0) return;

    int oa = tid * 3;
    real_t xa[3] = {xA[oa + 0], xA[oa + 1], xA[oa + 2]};
    real_t w_a = R(1.0) / r_max(mA[va], EPS_SAFE);

    int ix = (int)floor((double)(xa[0] * inv_cell_b));
    int iy = (int)floor((double)(xa[1] * inv_cell_b));
    int iz = (int)floor((double)(xa[2] * inv_cell_b));
    uint32_t mask = (uint32_t)(M_buckets - 1);
    int hbase = e * M_buckets;
    int fbase = e * Fb;
    int bbase = e * Vb;

    real_t best_d2 = R(1e30);
    int best_fi = -1;
    real_t best_sn = R(0.0);
    real_t best_b[3] = {R(0.0), R(0.0), R(0.0)};
    real_t best_ntri[3] = {R(0.0), R(0.0), R(1.0)};
    real_t best_diff[3] = {R(0.0), R(0.0), R(0.0)};

    for (int ox = -1; ox <= 1; ++ox) {
        int cx = ix + ox;
        for (int oy = -1; oy <= 1; ++oy) {
            int cy = iy + oy;
            for (int oz = -1; oz <= 1; ++oz) {
                int cz = iz + oz;
                uint32_t b = cont_spatial_hash(cx, cy, cz, mask);
                for (int fi = cell_headB[hbase + (int)b]; fi != -1; fi = tri_nextB[fbase + fi]) {
                    int tc_off = (fbase + fi) * 3;
                    if (tri_cellB[tc_off + 0] != cx || tri_cellB[tc_off + 1] != cy || tri_cellB[tc_off + 2] != cz) {
                        continue;
                    }
                    int i0 = facesB[fi * 3 + 0];
                    int i1 = facesB[fi * 3 + 1];
                    int i2 = facesB[fi * 3 + 2];
                    int ob0 = (bbase + i0) * 3;
                    int ob1 = (bbase + i1) * 3;
                    int ob2 = (bbase + i2) * 3;
                    real_t p0[3] = {xB[ob0 + 0], xB[ob0 + 1], xB[ob0 + 2]};
                    real_t p1[3] = {xB[ob1 + 0], xB[ob1 + 1], xB[ob1 + 2]};
                    real_t p2[3] = {xB[ob2 + 0], xB[ob2 + 1], xB[ob2 + 2]};

                    real_t e01[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                    real_t e02[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
                    real_t n_raw[3];
                    cross3(e01, e02, n_raw);
                    real_t n_mag = norm3(n_raw);
                    if (n_mag <= EPS_PIVOT) continue;
                    real_t inv_n = R(1.0) / n_mag;
                    real_t n_tri[3] = {n_raw[0] * inv_n, n_raw[1] * inv_n, n_raw[2] * inv_n};

                    real_t q_tmp[3], b_tmp[3];
                    closest_point_point_triangle(xa, p0, p1, p2, q_tmp, b_tmp);
                    real_t diff[3] = {xa[0] - q_tmp[0], xa[1] - q_tmp[1], xa[2] - q_tmp[2]};
                    real_t d2 = dot3(diff, diff);
                    if (!r_isfinite(d2) || d2 >= best_d2) continue;

                    best_d2 = d2;
                    best_fi = fi;
                    best_sn = dot3(diff, n_tri);
                    best_b[0] = b_tmp[0]; best_b[1] = b_tmp[1]; best_b[2] = b_tmp[2];
                    best_ntri[0] = n_tri[0]; best_ntri[1] = n_tri[1]; best_ntri[2] = n_tri[2];
                    best_diff[0] = diff[0]; best_diff[1] = diff[1]; best_diff[2] = diff[2];
                }
            }
        }
    }

    if (best_fi < 0) return;
    real_t best_d = r_sqrt(r_max(best_d2, R(0.0)));
    real_t pen = R(0.0);
    real_t best_n[3] = {best_ntri[0], best_ntri[1], best_ntri[2]};
    if (b_is_shell) {
        if (best_d >= radius) return;
        pen = radius - best_d;
        if (best_d > EPS_SAFE) {
            real_t inv_d = R(1.0) / best_d;
            best_n[0] = best_diff[0] * inv_d;
            best_n[1] = best_diff[1] * inv_d;
            best_n[2] = best_diff[2] * inv_d;
        }
    } else {
        if (best_sn >= R(0.0)) {
            if (best_d >= radius) return;
            pen = radius - best_d;
            if (best_d > EPS_SAFE) {
                real_t inv_d = R(1.0) / best_d;
                best_n[0] = best_diff[0] * inv_d;
                best_n[1] = best_diff[1] * inv_d;
                best_n[2] = best_diff[2] * inv_d;
            }
        } else {
            if (best_d >= max_pen_b) return;
            pen = r_min(radius + best_d, max_pen_b);
        }
    }
    if (pen <= R(0.0)) return;

    int ik[3] = {facesB[best_fi * 3 + 0], facesB[best_fi * 3 + 1], facesB[best_fi * 3 + 2]};
    real_t w_k[3];
    int ob_k[3];
    real_t w_b_tot = R(0.0);
    for (int a = 0; a < 3; ++a) {
        w_k[a] = (has_pinB && pinB[bbase + ik[a]] != 0) ? R(0.0) : (R(1.0) / r_max(mB[ik[a]], EPS_SAFE));
        ob_k[a] = (bbase + ik[a]) * 3;
        w_b_tot += w_k[a] * best_b[a] * best_b[a];
    }
    real_t denom = w_a + w_b_tot;
    if (denom <= EPS_PIVOT) return;

    real_t d_lam = relax * pen / denom;
    real_t imp[3] = {d_lam * best_n[0], d_lam * best_n[1], d_lam * best_n[2]};

    if (mu > R(0.0)) {
        real_t dx_a[3] = {xa[0] - xA_ref[oa + 0], xa[1] - xA_ref[oa + 1], xa[2] - xA_ref[oa + 2]};
        real_t dx_b[3] = {R(0.0), R(0.0), R(0.0)};
        for (int a = 0; a < 3; ++a) {
            int ok = ob_k[a];
            dx_b[0] += best_b[a] * (xB[ok + 0] - xB_ref[ok + 0]);
            dx_b[1] += best_b[a] * (xB[ok + 1] - xB_ref[ok + 1]);
            dx_b[2] += best_b[a] * (xB[ok + 2] - xB_ref[ok + 2]);
        }
        real_t dx_rel[3] = {dx_a[0] - dx_b[0], dx_a[1] - dx_b[1], dx_a[2] - dx_b[2]};
        real_t dx_n = dot3(dx_rel, best_n);
        real_t dx_t[3] = {dx_rel[0] - dx_n * best_n[0], dx_rel[1] - dx_n * best_n[1], dx_rel[2] - dx_n * best_n[2]};
        real_t dt_mag = norm3(dx_t);
        if (dt_mag > EPS_SAFE) {
            real_t fric_lam = r_min(mu * d_lam, R(0.5) * dt_mag / denom);
            real_t sc = -fric_lam / dt_mag;
            imp[0] += sc * dx_t[0];
            imp[1] += sc * dx_t[1];
            imp[2] += sc * dx_t[2];
        }
    }

    atomic_add_real(dxA + oa + 0, w_a * imp[0]);
    atomic_add_real(dxA + oa + 1, w_a * imp[1]);
    atomic_add_real(dxA + oa + 2, w_a * imp[2]);
    atomicAdd(cntA + tid, 1);
    for (int a = 0; a < 3; ++a) {
        if (w_k[a] <= R(0.0) || best_b[a] <= R(0.0)) continue;
        real_t sw = -w_k[a] * best_b[a];
        int ok = ob_k[a];
        atomic_add_real(dxB + ok + 0, sw * imp[0]);
        atomic_add_real(dxB + ok + 1, sw * imp[1]);
        atomic_add_real(dxB + ok + 2, sw * imp[2]);
        atomicAdd(cntB + bbase + ik[a], 1);
    }
}

extern "C" __global__ void multisoft_apply_avg_dx_kernel(
    int total_v,
    const int* __restrict__ cnt,
    const real_t* __restrict__ dx_in,
    real_t* __restrict__ x
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v) return;
    int c = cnt[idx];
    if (c <= 0) return;
    real_t inv_c = R(1.0) / (real_t)c;
    int off = idx * 3;
    x[off + 0] += dx_in[off + 0] * inv_c;
    x[off + 1] += dx_in[off + 1] * inv_c;
    x[off + 2] += dx_in[off + 2] * inv_c;
}

extern "C" __global__ void multisoft_vel_update_kernel(
    int total_v, real_t vel_scale, real_t max_dv, int has_pin,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x_start,
    const real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v) return;
    if (has_pin && pin_mask[idx] != 0) return;
    int off = idx * 3;
    real_t dv0 = (x[off + 0] - x_start[off + 0]) * vel_scale;
    real_t dv1 = (x[off + 1] - x_start[off + 1]) * vel_scale;
    real_t dv2 = (x[off + 2] - x_start[off + 2]) * vel_scale;
    real_t dv2_n = dv0 * dv0 + dv1 * dv1 + dv2 * dv2;
    if (max_dv > R(0.0) && dv2_n > max_dv * max_dv) {
        real_t s = max_dv / r_sqrt(dv2_n);
        dv0 *= s; dv1 *= s; dv2 *= s;
    }
    v[off + 0] += dv0;
    v[off + 1] += dv1;
    v[off + 2] += dv2;
}
"""


class MultiSoftContactGpuSolver:
    """Batched spatial-hash GPU XPBD Vertex-Face contact solver between multiple deformable bodies."""

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        solvers: Sequence[SoftTetGpuSolver | ClothShellGpuSolver],
        *,
        contact_radius: float = 0.004,
        mu: float = 0.7,
        iters: int = 4,
        relax: float = 0.65,
    ) -> None:
        self._solvers = list(solvers)
        if len(self._solvers) < 2:
            raise ValueError(f'MultiSoftContactGpuSolver requires >= 2 solvers, got {len(self._solvers)}')

        s0 = self._solvers[0]
        self.batch = int(s0.batch)
        self.device = s0.device
        self.dtype = s0.dtype
        for s in self._solvers[1:]:
            if int(s.batch) != self.batch or s.device != self.device or s.dtype != self.dtype:
                raise ValueError('All solvers in MultiSoftContactGpuSolver must share batch, device, and dtype')

        self.contact_radius = float(contact_radius)
        self.mu = float(mu)
        self.iters = max(1, int(iters))
        self.relax = float(relax)
        use_fp64 = self.dtype == torch.float64
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float

        pre, _ = _build_continuum_preamble(ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0)), use_fp64)
        self._mod = _compile_continuum_module(
            pre + _CONTINUUM_SHARED_CUDA + _MULTISOFT_CUDA_BODY,
            'fg_multi_soft_v2',
            use_fp64=use_fp64,
            kernel_names=(
                'multisoft_clear_hash_kernel',
                'multisoft_insert_tri_hash_kernel',
                'multisoft_vf_pass_kernel',
                'multisoft_apply_avg_dx_kernel',
                'multisoft_vel_update_kernel',
            ),
        )

        self._meta: list[dict[str, object]] = []
        for s in self._solvers:
            faces = s.surface_faces
            F = int(faces.shape[0])
            is_shell = 1 if isinstance(s, ClothShellGpuSolver) else 0
            if F > 0:
                v0 = s.rest_verts[faces[:, 0].long()]
                v1 = s.rest_verts[faces[:, 1].long()]
                v2 = s.rest_verts[faces[:, 2].long()]
                l01 = torch.linalg.vector_norm(v1 - v0, dim=-1)
                l02 = torch.linalg.vector_norm(v2 - v0, dim=-1)
                l12 = torch.linalg.vector_norm(v2 - v1, dim=-1)
                e_max = float(torch.maximum(l01, torch.maximum(l02, l12)).max().item())
                e_min = float(torch.minimum(l01, torch.minimum(l02, l12)).min().item())
            else:
                e_max = self.contact_radius
                e_min = self.contact_radius
            cell_size = max(2.8 * self.contact_radius, 1.25 * e_max, 1e-4)
            m_buckets = max(64, _next_pow2(max(2 * max(F, 1), 64)))
            max_pen = min(0.008, max(0.0015, 0.30 * e_min))
            self._meta.append({
                'solver': s,
                'V': int(s.V),
                'F': F,
                'faces': faces,
                'is_shell': is_shell,
                'inv_cell': 1.0 / cell_size,
                'M_buckets': m_buckets,
                'max_pen': max_pen,
                'x_start': torch.empty_like(s.x),
                'x_ref': torch.empty_like(s.x),
                'dx': torch.empty_like(s.x),
                'cnt': torch.empty((self.batch, int(s.V)), device=self.device, dtype=torch.int32),
                'cell_head': torch.empty((self.batch, m_buckets), device=self.device, dtype=torch.int32),
                'tri_next': torch.empty((self.batch, max(F, 1)), device=self.device, dtype=torch.int32),
                'tri_cell': torch.empty((self.batch, max(F, 1), 3), device=self.device, dtype=torch.int32),
            })

    def solve(self, dt: float) -> None:
        """Resolve pairwise VF interpenetration + Coulomb friction across registered deformable bodies."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            return
        cs = self._c_scalar
        n = len(self._meta)
        for m in self._meta:
            sol = m['solver']
            m['x_start'].copy_(sol.x)  # type: ignore[union-attr]
            torch.add(sol.x, sol.v, alpha=-dt_f, out=m['x_ref'])  # type: ignore[arg-type]

        def _launch_pair(ma: dict[str, object], mb: dict[str, object]) -> None:
            Fb = int(mb['F'])  # type: ignore[arg-type]
            Va = int(ma['V'])  # type: ignore[arg-type]
            Vb = int(mb['V'])  # type: ignore[arg-type]
            if Fb <= 0 or Va <= 0:
                return
            sa: SoftTetGpuSolver | ClothShellGpuSolver = ma['solver']  # type: ignore[assignment]
            sb: SoftTetGpuSolver | ClothShellGpuSolver = mb['solver']  # type: ignore[assignment]
            M_b = int(mb['M_buckets'])  # type: ignore[arg-type]
            inv_cb = float(mb['inv_cell'])  # type: ignore[arg-type]

            tot_b = self.batch * M_b
            b_blocks = (tot_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'multisoft_clear_hash_kernel',
                (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [ctypes.c_int(tot_b), _ptr(mb['cell_head'])],  # type: ignore[arg-type]
            )
            tot_f = self.batch * Fb
            f_blocks = (tot_f + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'multisoft_insert_tri_hash_kernel',
                (f_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(Vb), ctypes.c_int(Fb), ctypes.c_int(M_b),
                    cs(inv_cb), _ptr(mb['faces']), _ptr(sb.x),  # type: ignore[arg-type]
                    _ptr(mb['cell_head']), _ptr(mb['tri_next']), _ptr(mb['tri_cell']),  # type: ignore[arg-type]
                ],
            )
            ma['dx'].zero_()  # type: ignore[union-attr]
            mb['dx'].zero_()  # type: ignore[union-attr]
            ma['cnt'].zero_()  # type: ignore[union-attr]
            mb['cnt'].zero_()  # type: ignore[union-attr]
            tot_va = self.batch * Va
            va_blocks = (tot_va + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'multisoft_vf_pass_kernel',
                (va_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(Va), ctypes.c_int(Vb),
                    ctypes.c_int(Fb), ctypes.c_int(M_b),
                    cs(inv_cb), cs(self.contact_radius), cs(self.mu), cs(self.relax),
                    cs(float(mb['max_pen'])),  # type: ignore[arg-type]
                    ctypes.c_int(1 if sa._pin_mask is not None else 0),
                    ctypes.c_int(1 if sb._pin_mask is not None else 0),
                    ctypes.c_int(int(mb['is_shell'])),  # type: ignore[arg-type]
                    _ptr(sa.vertex_mass), _ptr(sa._pin_mask), _ptr(ma['x_ref']), _ptr(sa.x),  # type: ignore[arg-type]
                    _ptr(sb.vertex_mass), _ptr(sb._pin_mask), _ptr(mb['faces']), _ptr(mb['x_ref']), _ptr(sb.x),  # type: ignore[arg-type]
                    _ptr(mb['cell_head']), _ptr(mb['tri_next']), _ptr(mb['tri_cell']),  # type: ignore[arg-type]
                    _ptr(ma['dx']), _ptr(mb['dx']), _ptr(ma['cnt']), _ptr(mb['cnt']),  # type: ignore[arg-type]
                ],
            )
            self._mod.launch(
                'multisoft_apply_avg_dx_kernel',
                (va_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [ctypes.c_int(tot_va), _ptr(ma['cnt']), _ptr(ma['dx']), _ptr(sa.x)],  # type: ignore[arg-type]
            )
            tot_vb = self.batch * Vb
            vb_blocks = (tot_vb + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(
                'multisoft_apply_avg_dx_kernel',
                (vb_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [ctypes.c_int(tot_vb), _ptr(mb['cnt']), _ptr(mb['dx']), _ptr(sb.x)],  # type: ignore[arg-type]
            )

        for _ in range(self.iters):
            for i in range(n):
                for j in range(i + 1, n):
                    _launch_pair(self._meta[i], self._meta[j])
                    _launch_pair(self._meta[j], self._meta[i])

        vel_scale = 0.8 / max(dt_f, 1e-12)
        for m in self._meta:
            sol = m['solver']
            tot_v = self.batch * int(m['V'])  # type: ignore[arg-type]
            if tot_v > 0:
                vb = (tot_v + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
                self._mod.launch(
                    'multisoft_vel_update_kernel',
                    (vb, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(tot_v), cs(vel_scale), cs(3.0),
                        ctypes.c_int(1 if sol._pin_mask is not None else 0),  # type: ignore[union-attr]
                        _ptr(sol._pin_mask), _ptr(m['x_start']), _ptr(sol.x), _ptr(sol.v),  # type: ignore[union-attr]
                    ],
                )
