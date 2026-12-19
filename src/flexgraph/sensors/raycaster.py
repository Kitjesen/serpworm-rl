"""Isaac-Lab-Grade NVRTC GPU RayCaster & Sensor Suite (`flexgraph.sensors`).

Zero-``nvcc`` native CUDA C++ NVRTC kernels compiled directly for the active GPU
(e.g. Blackwell ``sm_120``) via ``serpworm.physics.rom_nvrtc.NvrtcModule``:
  - ``GpuRayCaster``: fused SDF + SAH Triangle-BVH raytracer (explicit rays or posed local
    patterns, supporting SDF-only, Mesh-BVH-only, and Hybrid SDF + Mesh in 1 kernel!).
    Top-level ``ComposableSDFWorld`` / ``UnionSDF`` trees are decomposed into exact O(1)
    analytical ray intersectors for ``SphereSDF``, ``BoxObstacleSDF``, ``CylinderSDF``,
    ``CapsuleSDF``, flat/vertical ``HeightFieldSDF`` plus strictly Lipschitz-safe sphere
    tracing (Keinert empty-sphere invariant + 28-step bisection, zero thin-wall tunneling)
    for oblique wavy ``HeightFieldSDF``, ``SplineTubeSDF``, ``VoxelGridSDF``, and CSG ops
    (``SmoothUnionSDF``, ``DifferenceSDF``, ``IntersectionSDF``).
  - ``GpuHeightScanner``: Isaac-Lab ``GridPatternCfg`` yaw-aligned downward terrain height scanner
  - ``GpuLidar3D``: configurable multi-channel 360-deg spherical LiDAR with on-GPU Gaussian noise
  - ``GpuDepthCamera``: pinhole perspective planar depth camera + normals + unprojected point cloud
  - ``GpuTactileSkin``: distributed GPU tactile taxel array querying ``ComposableSDFWorld``
    penetration, Hunt-Crossley/Kelvin normal force, and Coulomb shear vectors in 1 kernel launch.

All hot-path ``cast()`` / ``sense()`` methods perform zero host-device synchronizations, use
monotonic instance UIDs + source-hash module caching (never raw ``data_ptr()``), and are fully
``torch.cuda.CUDAGraph``-capturable.
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
from typing import NamedTuple, Sequence

import torch

from flexgraph.gpu_nvrtc import _SdfCodegen
from flexgraph.math3d import quat_rotate, unit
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
    default_material_library,
)
from flexgraph.sensors.bvh import BVH_DEVICE_CUH, GpuTriangleBVH
from flexgraph.shared_kernels import load_common_cuh
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'is_gpu_sensors_available',
    'RayCastResult',
    'HeightScanResult',
    'Lidar3DResult',
    'DepthCameraResult',
    'TactileSkinResult',
    'GpuRayCaster',
    'GpuHeightScanner',
    'GpuLidar3D',
    'GpuDepthCamera',
    'GpuTactileSkin',
]

_SENSOR_MODULE_CACHE: dict[str, NvrtcModule] = {}
_NEXT_SENSOR_UID = itertools.count(1)


def is_gpu_sensors_available() -> bool:
    """Return True when CUDA + bundled NVRTC runtime are available."""
    return bool(is_nvrtc_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _load_sdf_common_cuh() -> str:
    """Load the exact math + SDF evaluator slice from canonical ``flexgraph_common.cuh``."""
    full = load_common_cuh()
    m_end_math = '__device__ __forceinline__ void align_quat_to_tangent'
    m_start_sdf = '// SDF Primitive Evaluators'
    i_math = full.find(m_end_math)
    i_sdf = full.find(m_start_sdf)
    if i_math > 0 and i_sdf > i_math:
        return full[:i_math] + '\n' + full[i_sdf:]
    return full


def _flatten_union(prims: Sequence[SDFPrimitive]) -> list[SDFPrimitive]:
    """Flatten top-level and nested ``UnionSDF`` nodes (exact union ray hit = min over children)."""
    out: list[SDFPrimitive] = []
    for p in prims:
        if isinstance(p, UnionSDF):
            out.extend(_flatten_union(p.primitives))
        else:
            out.append(p)
    return out


def _analyze_sdf_prim(prim: SDFPrimitive) -> tuple[bool, float, float]:
    """Return ``(is_exact, step_scale, max_step_m)`` Lipschitz bounds for a single SDF subtree."""
    is_exact = True
    step_scale = 1.0
    max_step_m = 1e9

    def _visit(p: SDFPrimitive) -> None:
        nonlocal is_exact, step_scale, max_step_m
        if isinstance(p, HeightFieldSDF):
            if p.wave_amp_m != 0.0:
                k_max = max(abs(p.wave_kx), abs(p.wave_ky))
                if k_max > 0.0:
                    is_exact = False
                    slope_bound = abs(p.wave_amp_m) * k_max
                    lip = math.hypot(1.0, slope_bound)
                    step_scale = min(step_scale, min(0.65, 0.85 / lip))
                    max_step_m = min(max_step_m, 0.2 * math.pi / k_max)
        elif isinstance(p, SplineTubeSDF):
            is_exact = False
            lip = 1.0
            if p.funnel_len_m > 1e-6 and p.funnel_flare_m > 0.0:
                flare_slope = 2.0 * p.funnel_flare_m / p.funnel_len_m
                lip = math.hypot(1.0, flare_slope)
            step_scale = min(step_scale, min(0.7, 0.9 / lip))
        elif isinstance(p, GridHeightFieldSDF):
            is_exact = False
            nx, ny = int(p.heights.shape[0]), int(p.heights.shape[1])
            dx = max(p.x_range[1] - p.x_range[0], 1e-12) / float(nx - 1)
            dy = max(p.y_range[1] - p.y_range[0], 1e-12) / float(ny - 1)
            sx = float((p.heights[1:, :] - p.heights[:-1, :]).abs().max().item()) / dx
            sy = float((p.heights[:, 1:] - p.heights[:, :-1]).abs().max().item()) / dy
            lip = math.hypot(1.0, max(sx, sy))
            step_scale = min(step_scale, min(0.65, 0.85 / lip))
            max_step_m = min(max_step_m, 0.5 * min(dx, dy))
        elif isinstance(p, VoxelGridSDF):
            is_exact = False
            step_scale = min(step_scale, 0.7)
        elif isinstance(p, UnionSDF):
            for child in p.primitives:
                _visit(child)
        elif isinstance(p, SmoothUnionSDF):
            _visit(p.prim_a)
            _visit(p.prim_b)
        elif isinstance(p, DifferenceSDF):
            _visit(p.base)
            _visit(p.cut)
        elif isinstance(p, IntersectionSDF):
            _visit(p.prim_a)
            _visit(p.prim_b)

    _visit(prim)
    return is_exact, float(step_scale), float(max_step_m)


def _emit_sdf_ray_world(world: ComposableSDFWorld) -> tuple[str, list[float]]:
    """Compile a ``ComposableSDFWorld`` into exact per-primitive + Lipschitz-safe CUDA raytracer."""
    cg = _SdfCodegen()
    world_query_fn, _ = cg.emit(world)

    flat = _flatten_union(world.primitives)
    sub_structs: list[str] = []
    trace_lines: list[str] = [
        '    SdfRayHit best;',
        '    best.t = t_max;',
        '    best.normal[0] = R(0.0); best.normal[1] = R(0.0); best.normal[2] = R(0.0);',
        '    best.mat_id = -1;',
        '    best.hit = 0;',
        '    if (t_min > t_max) return best;',
    ]

    def _merge_hit(var: str) -> None:
        trace_lines.append(
            f'    if ({var}.hit != 0 && (best.hit == 0 || {var}.t < best.t)) {{ best = {var}; }}'
        )

    for k, prim in enumerate(flat):
        v = f'rh_{k}'
        if isinstance(prim, SphereSDF):
            c = prim.center.detach().cpu().tolist()
            off = cg._alloc([c[0], c[1], c[2], prim.radius_m])
            intr = 'true' if prim.interior else 'false'
            trace_lines.append(
                f'    SdfRayHit {v} = ray_intersect_sphere(ox, oy, oz, dx, dy, dz, t_min, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], {int(prim.mat_id)}, {intr});'
            )
            _merge_hit(v)
        elif isinstance(prim, BoxObstacleSDF):
            c = prim.center.detach().cpu().tolist()
            b = prim.half_extents.detach().cpu().tolist()
            off = cg._alloc([c[0], c[1], c[2], b[0], b[1], b[2]])
            trace_lines.append(
                f'    SdfRayHit {v} = ray_intersect_box(ox, oy, oz, dx, dy, dz, t_min, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)});'
            )
            _merge_hit(v)
        elif isinstance(prim, HeightFieldSDF):
            off = cg._alloc([
                prim.slope_x, prim.slope_y, prim.wave_amp_m,
                prim.wave_kx, prim.wave_ky, prim.z_offset_m,
            ])
            _, sc, ms = _analyze_sdf_prim(prim)
            trace_lines.append(
                f'    SdfRayHit {v} = ray_intersect_heightfield(ox, oy, oz, dx, dy, dz, t_min, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'{int(prim.mat_id)}, max_steps, hit_eps, R({sc:.17g}), R({ms:.17g}));'
            )
            _merge_hit(v)
        elif isinstance(prim, CylinderSDF):
            c = prim.center.detach().cpu().tolist()
            ax = prim.axis.detach().cpu().tolist()
            off = cg._alloc([c[0], c[1], c[2], ax[0], ax[1], ax[2], prim.radius_m, prim.half_height_m])
            trace_lines.append(
                f'    SdfRayHit {v} = ray_intersect_cylinder(ox, oy, oz, dx, dy, dz, t_min, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], {int(prim.mat_id)});'
            )
            _merge_hit(v)
        elif isinstance(prim, CapsuleSDF):
            a = prim.a.detach().cpu().tolist()
            ab = prim.ab.detach().cpu().tolist()
            td = prim.tan_dir.detach().cpu().tolist()
            off = cg._alloc([
                a[0], a[1], a[2], ab[0], ab[1], ab[2],
                prim.ab_len2, prim.seg_len, td[0], td[1], td[2], prim.radius_m,
            ])
            trace_lines.append(
                f'    SdfRayHit {v} = ray_intersect_capsule(ox, oy, oz, dx, dy, dz, t_min, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], sb[{off+8}], sb[{off+9}], sb[{off+10}], sb[{off+11}], {int(prim.mat_id)});'
            )
            _merge_hit(v)
        else:
            # Non-analytical subtree (SplineTube, VoxelGrid, SmoothUnion, Difference, Intersection)
            if len(flat) == 1:
                sub_body = '        return sdf_world_query(px, py, pz, sb);'
            else:
                sub_lines: list[str] = []
                res_var = cg._emit_prim(prim, sub_lines)
                sub_lines.append(f'        return {res_var};')
                sub_body = '\n'.join('    ' + ln for ln in sub_lines)
            sub_structs.append(
                f'struct SdfSubEval_{k} {{\n'
                f'    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, '
                f'const real_t* __restrict__ sb) const {{\n'
                f'{sub_body}\n'
                f'    }}\n}};'
            )
            is_exact, sc, ms = _analyze_sdf_prim(prim)
            ov = 1 if is_exact else 0
            trace_lines.append(
                f'    SdfRayHit {v} = sdf_trace_callable(SdfSubEval_{k}(), ox, oy, oz, dx, dy, dz, '
                f't_min, best.t, max_steps, hit_eps, R({sc:.17g}), R({ms:.17g}), {ov}, sb);'
            )
            _merge_hit(v)

    trace_lines.extend([
        '    if (best.hit != 0) {',
        '        if (best.t <= t_min + R(1e-12)) {',
        '            SdfHit h0 = sdf_world_query(ox + t_min * dx, oy + t_min * dy, oz + t_min * dz, sb);',
        '            best.normal[0] = h0.normal[0]; best.normal[1] = h0.normal[1]; best.normal[2] = h0.normal[2];',
        '            best.mat_id = h0.mat_id;',
        '        }',
        '        if (use_central_diff != 0) {',
        '            sdf_central_diff_normal(ox + best.t * dx, oy + best.t * dy, oz + best.t * dz, sb, best.normal);',
        '        }',
        '    }',
        '    return best;',
    ])

    trace_fn = (
        '\n'.join(sub_structs)
        + '\n__device__ __noinline__ SdfRayHit sdf_trace_world(\n'
        + '    real_t ox, real_t oy, real_t oz,\n'
        + '    real_t dx, real_t dy, real_t dz,\n'
        + '    real_t t_min, real_t t_max,\n'
        + '    int max_steps, real_t hit_eps, int use_central_diff,\n'
        + '    const real_t* __restrict__ sb\n'
        + ') {\n'
        + '\n'.join(trace_lines)
        + '\n}\n'
    )
    return world_query_fn + '\n' + trace_fn, (cg.buf if cg.buf else [0.0])


def _get_or_compile_module(source: str, prefix: str, *, use_fp64: bool, fast_math: bool) -> NvrtcModule:
    opts: tuple[str, ...] = () if (use_fp64 or not fast_math) else ('--use_fast_math',)
    h = hashlib.sha256(source.encode('utf-8'))
    h.update(f'|{prefix}|{" ".join(opts)}'.encode('utf-8'))
    digest = h.hexdigest()[:14]
    key = f'{prefix}_{"fp64" if use_fp64 else "fp32"}_{digest}'
    mod = _SENSOR_MODULE_CACHE.get(key)
    if mod is None:
        mod = NvrtcModule(source, key, extra_opts=opts, use_cache=True)
        _SENSOR_MODULE_CACHE[key] = mod
    return mod


# ---------------------------------------------------------------------------
# Structured Sensor Outputs
# ---------------------------------------------------------------------------
class RayCastResult(NamedTuple):
    distances: torch.Tensor   # [...] hit distance (max_dist on miss)
    hit_points: torch.Tensor  # [..., 3] world-space hit points
    normals: torch.Tensor     # [..., 3] unit surface normal ((0,0,0) on miss)
    hit_mask: torch.Tensor    # [...] bool mask
    mat_ids: torch.Tensor     # [...] int32 material ID (-1 on miss)
    tri_ids: torch.Tensor     # [...] int32 triangle ID (-1 for SDF or miss)


class HeightScanResult(NamedTuple):
    heights: torch.Tensor           # [B, H, W] world Z terrain height
    relative_heights: torch.Tensor  # [B, H, W] terrain height relative to robot Z (heights - pose_z)
    clearance: torch.Tensor         # [B, H, W] robot clearance above terrain (pose_z - heights)
    normals: torch.Tensor           # [B, H, W, 3] unit surface normals
    hit_mask: torch.Tensor          # [B, H, W] bool mask
    hit_points: torch.Tensor        # [B, H, W, 3] world XYZ hit points
    distances: torch.Tensor         # [B, H, W] ray travel distance
    mat_ids: torch.Tensor           # [B, H, W] int32 material IDs


class Lidar3DResult(NamedTuple):
    ranges: torch.Tensor    # [B, C, A] range (m)
    points: torch.Tensor    # [B, C, A, 3] world 3D hit points
    hit_mask: torch.Tensor  # [B, C, A] bool mask
    normals: torch.Tensor   # [B, C, A, 3] unit surface normals
    mat_ids: torch.Tensor   # [B, C, A] int32 material IDs
    tri_ids: torch.Tensor   # [B, C, A] int32 triangle IDs


class DepthCameraResult(NamedTuple):
    depth: torch.Tensor      # [B, H, W] planar depth along camera optical axis (m)
    normals: torch.Tensor    # [B, H, W, 3] world unit surface normals
    points: torch.Tensor     # [B, H, W, 3] unprojected 3D world point cloud (masked to far plane on miss)
    hit_mask: torch.Tensor   # [B, H, W] bool mask
    distances: torch.Tensor  # [B, H, W] Euclidean slant range (m)
    mat_ids: torch.Tensor    # [B, H, W] int32 material IDs


class TactileSkinResult(NamedTuple):
    phi: torch.Tensor           # [B, M] raw signed distance at taxel center (m)
    penetration: torch.Tensor   # [B, M] positive penetration depth max(r - phi, 0) (m)
    normal_force: torch.Tensor  # [B, M] scalar normal contact force magnitude (N)
    normals: torch.Tensor       # [B, M, 3] outward unit surface normal
    force_normal: torch.Tensor  # [B, M, 3] normal contact force vector (N)
    force_shear: torch.Tensor   # [B, M, 3] tangential friction/shear force vector (N)
    force_total: torch.Tensor   # [B, M, 3] total contact force vector (N)
    contact_mask: torch.Tensor  # [B, M] bool contact active mask
    mat_ids: torch.Tensor       # [B, M] int32 material IDs


# ---------------------------------------------------------------------------
# CUDA Device Helpers: Analytical SDF Intersectors + Lipschitz-Safe Sphere Tracer
# ---------------------------------------------------------------------------
_SDF_RAY_HELPERS_CUH = r"""
struct SdfRayHit {
    real_t t;
    real_t normal[3];
    int mat_id;
    int hit;
};

__device__ __forceinline__ SdfRayHit sdf_ray_miss(real_t t_max) {
    SdfRayHit out;
    out.t = t_max;
    out.normal[0] = R(0.0); out.normal[1] = R(0.0); out.normal[2] = R(0.0);
    out.mat_id = -1;
    out.hit = 0;
    return out;
}

template <typename EvalFn>
__device__ __noinline__ SdfRayHit sdf_trace_callable(
    EvalFn eval_fn,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dy, real_t dz,
    real_t t_min, real_t t_max,
    int max_steps,
    real_t hit_eps,
    real_t step_scale,
    real_t max_step_m,
    int use_overrelax,
    const real_t* __restrict__ sb
) {
    SdfRayHit out = sdf_ray_miss(t_max);
    if (t_min > t_max) return out;

    real_t t = t_min;
    SdfHit h = eval_fn(ox + t * dx, oy + t * dy, oz + t * dz, sb);
    if (h.phi <= hit_eps) {
        if (h.phi > R(0.0)) {
            real_t denom = -(dx * h.normal[0] + dy * h.normal[1] + dz * h.normal[2]);
            if (denom > R(0.05)) {
                real_t t_ref = r_min(t + h.phi / denom, t_max);
                SdfHit hr = eval_fn(ox + t_ref * dx, oy + t_ref * dy, oz + t_ref * dz, sb);
                if (r_abs(hr.phi) <= r_abs(h.phi)) {
                    t = t_ref;
                    h = hr;
                }
            }
        }
        out.t = t;
        out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
        out.mat_id = h.mat_id;
        out.hit = 1;
        return out;
    }

    // Strictly Lipschitz-safe sphere tracing (Keinert over-relaxation invariant only on exact SDFs)
    real_t omega = (use_overrelax != 0) ? R(1.5) : R(1.0);
    real_t prev_t = t;
    real_t prev_phi = h.phi;
    const real_t bisect_tol = (sizeof(real_t) == 8) ? R(1e-9) : R(1e-6);

    for (int it = 0; it < max_steps; ++it) {
        real_t base_step = step_scale * h.phi;
        real_t cand_step = (omega > R(1.0)) ? (omega * base_step) : base_step;
        bool overrelaxed = (omega > R(1.0));
        if (cand_step > max_step_m) {
            cand_step = max_step_m;
            overrelaxed = false;
        }
        if (cand_step < hit_eps * R(0.25)) {
            cand_step = hit_eps * R(0.25);
            overrelaxed = false;
        }

        prev_t = t;
        prev_phi = h.phi;
        real_t t_next = t + cand_step;
        bool clamped_end = false;
        if (t_next > t_max) {
            if (t >= t_max) break;
            t_next = t_max;
            cand_step = t_next - t;
            clamped_end = true;
            overrelaxed = false;
        }

        SdfHit h_next = eval_fn(ox + t_next * dx, oy + t_next * dy, oz + t_next * dz, sb);

        // Keinert empty-sphere overlap invariant: prev_phi + h_next.phi >= cand_step guarantees zero tunneling
        if (overrelaxed && (h_next.phi < R(0.0) || (prev_phi + h_next.phi) < cand_step)) {
            omega = R(1.0);
            real_t safe_step = r_min(base_step, max_step_m);
            t_next = prev_t + safe_step;
            if (t_next > t_max) {
                t_next = t_max;
                clamped_end = true;
            }
            h_next = eval_fn(ox + t_next * dx, oy + t_next * dy, oz + t_next * dz, sb);
        }

        t = t_next;
        h = h_next;

        if (h.phi <= R(0.0)) {
            if (h.phi < -bisect_tol && (t - prev_t) > bisect_tol) {
                real_t lo = prev_t;
                real_t hi = t;
                for (int bi = 0; bi < 28; ++bi) {
                    if ((hi - lo) <= bisect_tol) break;
                    real_t mid = R(0.5) * (lo + hi);
                    SdfHit hm = eval_fn(ox + mid * dx, oy + mid * dy, oz + mid * dz, sb);
                    if (hm.phi <= R(0.0)) {
                        hi = mid;
                        if (r_abs(hm.phi) <= bisect_tol) { lo = mid; break; }
                    } else {
                        lo = mid;
                        if (r_abs(hm.phi) <= bisect_tol) { hi = mid; break; }
                    }
                }
                t = R(0.5) * (lo + hi);
                h = eval_fn(ox + t * dx, oy + t * dy, oz + t * dz, sb);
            }
            out.t = t;
            out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
            out.mat_id = h.mat_id;
            out.hit = 1;
            return out;
        }

        if (h.phi <= hit_eps) {
            real_t denom = -(dx * h.normal[0] + dy * h.normal[1] + dz * h.normal[2]);
            if (denom > R(0.05)) {
                real_t t_ref = t + h.phi / denom;
                if (t_ref <= t_max) {
                    SdfHit hr = eval_fn(ox + t_ref * dx, oy + t_ref * dy, oz + t_ref * dz, sb);
                    if (r_abs(hr.phi) <= r_abs(h.phi)) {
                        t = t_ref;
                        h = hr;
                    }
                }
            }
            out.t = t;
            out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
            out.mat_id = h.mat_id;
            out.hit = 1;
            return out;
        }

        if (clamped_end) break;
    }
    return out;
}

__device__ __forceinline__ SdfRayHit ray_intersect_sphere(
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dy, real_t dz,
    real_t t_min, real_t t_max,
    real_t cx, real_t cy, real_t cz, real_t rad, int mat_id, bool interior
) {
    SdfRayHit out = sdf_ray_miss(t_max);
    if (t_min > t_max) return out;
    const real_t span = t_max - t_min;
    const real_t o0x = ox + t_min * dx, o0y = oy + t_min * dy, o0z = oz + t_min * dz;
    const real_t ocx = o0x - cx, ocy = o0y - cy, ocz = o0z - cz;
    const real_t c_val = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
    if ((!interior && c_val <= R(0.0)) || (interior && c_val >= R(0.0))) {
        SdfHit h0 = sdf_sphere(o0x, o0y, o0z, cx, cy, cz, rad, mat_id, interior);
        out.t = t_min;
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
        return out;
    }
    const real_t b = ocx * dx + ocy * dy + ocz * dz;
    const real_t disc = b * b - c_val;
    if (disc < R(0.0)) return out;
    const real_t sq = r_sqrt(disc);
    const real_t s = interior ? (-b + sq) : (-b - sq);
    if (s >= R(0.0) && s <= span) {
        const real_t t_hit = t_min + s;
        SdfHit hh = sdf_sphere(ox + t_hit * dx, oy + t_hit * dy, oz + t_hit * dz, cx, cy, cz, rad, mat_id, interior);
        out.t = t_hit;
        out.normal[0] = hh.normal[0]; out.normal[1] = hh.normal[1]; out.normal[2] = hh.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
    }
    return out;
}

__device__ __forceinline__ SdfRayHit ray_intersect_box(
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dy, real_t dz,
    real_t t_min, real_t t_max,
    real_t cx, real_t cy, real_t cz,
    real_t bx, real_t by, real_t bz, int mat_id
) {
    SdfRayHit out = sdf_ray_miss(t_max);
    if (t_min > t_max) return out;
    const real_t span = t_max - t_min;
    const real_t o0x = ox + t_min * dx, o0y = oy + t_min * dy, o0z = oz + t_min * dz;
    if (r_abs(o0x - cx) <= bx && r_abs(o0y - cy) <= by && r_abs(o0z - cz) <= bz) {
        SdfHit h0 = sdf_box(o0x, o0y, o0z, cx, cy, cz, bx, by, bz, mat_id);
        out.t = t_min;
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
        return out;
    }

    const real_t o0[3] = {o0x, o0y, o0z};
    const real_t d[3] = {dx, dy, dz};
    const real_t bmin[3] = {cx - bx, cy - by, cz - bz};
    const real_t bmax[3] = {cx + bx, cy + by, cz + bz};

    real_t s_lo = R(-1e30);
    real_t s_hi = span;
    int hit_axis = 0;
    real_t hit_sgn = R(1.0);

    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        if (r_abs(d[a]) <= R(1e-15)) {
            if (o0[a] < bmin[a] || o0[a] > bmax[a]) return out;
        } else {
            real_t inv = R(1.0) / d[a];
            real_t t0 = (bmin[a] - o0[a]) * inv;
            real_t t1 = (bmax[a] - o0[a]) * inv;
            real_t t_near = (d[a] > R(0.0)) ? t0 : t1;
            real_t t_far = (d[a] > R(0.0)) ? t1 : t0;
            if (t_near > s_lo) {
                s_lo = t_near;
                hit_axis = a;
                hit_sgn = (d[a] > R(0.0)) ? R(-1.0) : R(1.0);
            }
            s_hi = r_min(s_hi, t_far);
            if (s_lo > s_hi) return out;
        }
    }
    if (s_lo >= R(0.0) && s_lo <= s_hi) {
        out.t = t_min + s_lo;
        out.normal[0] = (hit_axis == 0) ? hit_sgn : R(0.0);
        out.normal[1] = (hit_axis == 1) ? hit_sgn : R(0.0);
        out.normal[2] = (hit_axis == 2) ? hit_sgn : R(0.0);
        out.mat_id = mat_id;
        out.hit = 1;
    }
    return out;
}

struct EvalHeightField {
    real_t sx, sy, amp, kx, ky, z_off;
    int mat_id;
    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, const real_t*) const {
        return sdf_heightfield(px, py, pz, sx, sy, amp, kx, ky, z_off, mat_id);
    }
};

__device__ __forceinline__ SdfRayHit ray_intersect_heightfield(
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dy, real_t dz,
    real_t t_min, real_t t_max,
    real_t sx, real_t sy, real_t amp, real_t kx, real_t ky, real_t z_off,
    int mat_id, int max_steps, real_t hit_eps, real_t step_scale, real_t max_step_m
) {
    SdfRayHit out = sdf_ray_miss(t_max);
    if (t_min > t_max) return out;
    const real_t span = t_max - t_min;
    const real_t o0x = ox + t_min * dx, o0y = oy + t_min * dy, o0z = oz + t_min * dz;

    if (amp == R(0.0)) {
        // Exact closed-form sloped plane intersection
        SdfHit h0 = sdf_heightfield(o0x, o0y, o0z, sx, sy, R(0.0), R(0.0), R(0.0), z_off, mat_id);
        if (h0.phi <= R(0.0)) {
            out.t = t_min;
            out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
            out.mat_id = mat_id;
            out.hit = 1;
            return out;
        }
        const real_t denom = dx * h0.normal[0] + dy * h0.normal[1] + dz * h0.normal[2];
        if (denom < R(-1e-12)) {
            const real_t s = -h0.phi / denom;
            if (s >= R(0.0) && s <= span) {
                out.t = t_min + s;
                out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
                out.mat_id = mat_id;
                out.hit = 1;
            }
        }
        return out;
    }

    if (r_abs(dx) <= R(1e-9) && r_abs(dy) <= R(1e-9)) {
        // Exact closed-form vertical ray intersection (all GpuHeightScanner rays!)
        SdfHit h0 = sdf_heightfield(o0x, o0y, o0z, sx, sy, amp, kx, ky, z_off, mat_id);
        if (h0.phi <= R(0.0)) {
            out.t = t_min;
            out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
            out.mat_id = mat_id;
            out.hit = 1;
            return out;
        }
        if (dz < R(-1e-12)) {
            const real_t s = h0.phi / (-dz * h0.normal[2]);
            if (s >= R(0.0) && s <= span) {
                out.t = t_min + s;
                out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
                out.mat_id = mat_id;
                out.hit = 1;
            }
        }
        return out;
    }

    // Oblique ray on wavy HeightField: isolated Lipschitz-safe conservative sphere tracing + bisection
    EvalHeightField ev{sx, sy, amp, kx, ky, z_off, mat_id};
    return sdf_trace_callable(ev, ox, oy, oz, dx, dy, dz, t_min, t_max, max_steps, hit_eps, step_scale, max_step_m, 0, nullptr);
}

__device__ __forceinline__ SdfRayHit ray_intersect_cylinder(
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dy, real_t dz,
    real_t t_min, real_t t_max,
    real_t cx, real_t cy, real_t cz,
    real_t axx, real_t axy, real_t axz,
    real_t rad, real_t half_h, int mat_id
) {
    SdfRayHit out = sdf_ray_miss(t_max);
    if (t_min > t_max) return out;
    const real_t span = t_max - t_min;
    const real_t o0x = ox + t_min * dx, o0y = oy + t_min * dy, o0z = oz + t_min * dz;
    SdfHit h0 = sdf_cylinder(o0x, o0y, o0z, cx, cy, cz, axx, axy, axz, rad, half_h, mat_id);
    if (h0.phi <= R(0.0)) {
        out.t = t_min;
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
        return out;
    }

    const real_t rx = o0x - cx, ry = o0y - cy, rz = o0z - cz;
    const real_t oz_l = rx * axx + ry * axy + rz * axz;
    const real_t dz_l = dx * axx + dy * axy + dz * axz;
    const real_t orx = rx - oz_l * axx, ory = ry - oz_l * axy, orz = rz - oz_l * axz;
    const real_t drx = dx - dz_l * axx, dry = dy - dz_l * axy, drz = dz - dz_l * axz;

    real_t best_s = span;
    bool found = false;

    // Lateral wall
    const real_t A = drx * drx + dry * dry + drz * drz;
    const real_t B = orx * drx + ory * dry + orz * drz;
    const real_t C = orx * orx + ory * ory + orz * orz - rad * rad;
    if (A > R(1e-18)) {
        const real_t disc = B * B - A * C;
        if (disc >= R(0.0)) {
            const real_t sq = r_sqrt(disc);
            const real_t s1 = (-B - sq) / A;
            if (s1 >= R(0.0) && s1 <= best_s) {
                if (r_abs(oz_l + s1 * dz_l) <= half_h + R(1e-6)) {
                    best_s = s1; found = true;
                }
            }
            const real_t s2 = (-B + sq) / A;
            if (s2 >= R(0.0) && s2 <= best_s) {
                if (r_abs(oz_l + s2 * dz_l) <= half_h + R(1e-6)) {
                    best_s = s2; found = true;
                }
            }
        }
    }

    // End caps
    if (r_abs(dz_l) > R(1e-15)) {
        const real_t r2_lim = (rad + R(1e-6)) * (rad + R(1e-6));
        const real_t caps[2] = {-half_h, half_h};
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const real_t sc = (caps[ci] - oz_l) / dz_l;
            if (sc >= R(0.0) && sc <= best_s) {
                const real_t px = orx + sc * drx, py = ory + sc * dry, pz = orz + sc * drz;
                if (px * px + py * py + pz * pz <= r2_lim) {
                    best_s = sc; found = true;
                }
            }
        }
    }

    if (found) {
        const real_t t_hit = t_min + best_s;
        SdfHit hh = sdf_cylinder(ox + t_hit * dx, oy + t_hit * dy, oz + t_hit * dz, cx, cy, cz, axx, axy, axz, rad, half_h, mat_id);
        out.t = t_hit;
        out.normal[0] = hh.normal[0]; out.normal[1] = hh.normal[1]; out.normal[2] = hh.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
    }
    return out;
}

__device__ __forceinline__ SdfRayHit ray_intersect_capsule(
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dy, real_t dz,
    real_t t_min, real_t t_max,
    real_t ax, real_t ay, real_t az,
    real_t abx, real_t aby, real_t abz,
    real_t ab_len2, real_t seg_len,
    real_t tx, real_t ty, real_t tz,
    real_t rad, int mat_id
) {
    SdfRayHit out = sdf_ray_miss(t_max);
    if (t_min > t_max) return out;
    const real_t span = t_max - t_min;
    const real_t o0x = ox + t_min * dx, o0y = oy + t_min * dy, o0z = oz + t_min * dz;
    SdfHit h0 = sdf_capsule(o0x, o0y, o0z, ax, ay, az, abx, aby, abz, ab_len2, seg_len, tx, ty, tz, rad, mat_id);
    if (h0.phi <= R(0.0)) {
        out.t = t_min;
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
        return out;
    }

    real_t best_s = span;
    bool found = false;

    // Cylindrical body over [0, seg_len]
    const real_t rx = o0x - ax, ry = o0y - ay, rz = o0z - az;
    const real_t oz_l = rx * tx + ry * ty + rz * tz;
    const real_t dz_l = dx * tx + dy * ty + dz * tz;
    const real_t orx = rx - oz_l * tx, ory = ry - oz_l * ty, orz = rz - oz_l * tz;
    const real_t drx = dx - dz_l * tx, dry = dy - dz_l * ty, drz = dz - dz_l * tz;
    const real_t A = drx * drx + dry * dry + drz * drz;
    const real_t B = orx * drx + ory * dry + orz * drz;
    const real_t C = orx * orx + ory * ory + orz * orz - rad * rad;
    if (A > R(1e-18)) {
        const real_t disc = B * B - A * C;
        if (disc >= R(0.0)) {
            const real_t sq = r_sqrt(disc);
            const real_t s1 = (-B - sq) / A;
            if (s1 >= R(0.0) && s1 <= best_s) {
                const real_t zl = oz_l + s1 * dz_l;
                if (zl >= R(-1e-6) && zl <= seg_len + R(1e-6)) { best_s = s1; found = true; }
            }
            const real_t s2 = (-B + sq) / A;
            if (s2 >= R(0.0) && s2 <= best_s) {
                const real_t zl = oz_l + s2 * dz_l;
                if (zl >= R(-1e-6) && zl <= seg_len + R(1e-6)) { best_s = s2; found = true; }
            }
        }
    }

    // Two endpoint spheres at a and b = a + ab
    const real_t ends[2][3] = {{ax, ay, az}, {ax + abx, ay + aby, az + abz}};
    #pragma unroll
    for (int ei = 0; ei < 2; ++ei) {
        const real_t ex = o0x - ends[ei][0], ey = o0y - ends[ei][1], ez = o0z - ends[ei][2];
        const real_t bs = ex * dx + ey * dy + ez * dz;
        const real_t cs = ex * ex + ey * ey + ez * ez - rad * rad;
        const real_t ds = bs * bs - cs;
        if (ds >= R(0.0)) {
            const real_t sq = r_sqrt(ds);
            const real_t s1 = -bs - sq;
            const real_t s_cand = (s1 >= R(0.0)) ? s1 : (-bs + sq);
            if (s_cand >= R(0.0) && s_cand <= best_s) {
                best_s = s_cand; found = true;
            }
        }
    }

    if (found) {
        const real_t t_hit = t_min + best_s;
        SdfHit hh = sdf_capsule(
            ox + t_hit * dx, oy + t_hit * dy, oz + t_hit * dz,
            ax, ay, az, abx, aby, abz, ab_len2, seg_len, tx, ty, tz, rad, mat_id
        );
        out.t = t_hit;
        out.normal[0] = hh.normal[0]; out.normal[1] = hh.normal[1]; out.normal[2] = hh.normal[2];
        out.mat_id = mat_id;
        out.hit = 1;
    }
    return out;
}
"""


# ---------------------------------------------------------------------------
# CUDA Source Generators: Fused Hybrid SDF + BVH RayCaster & TactileSkin
# ---------------------------------------------------------------------------
def _generate_raycaster_cuda_source(*, use_fp64: bool, has_sdf: bool, has_bvh: bool, sdf_code: str) -> str:
    common = _load_sdf_common_cuh()
    bvh_part = BVH_DEVICE_CUH if has_bvh else ''
    sdf_helpers = _SDF_RAY_HELPERS_CUH if has_sdf else ''
    sdf_cd_norm = (
        """
__device__ __forceinline__ void sdf_central_diff_normal(
    real_t px, real_t py, real_t pz,
    const real_t* __restrict__ sb,
    real_t out_n[3]
) {
    const real_t h = R(1e-4);
    const real_t f0 = sdf_world_query(px + h, py - h, pz - h, sb).phi;
    const real_t f1 = sdf_world_query(px - h, py - h, pz + h, sb).phi;
    const real_t f2 = sdf_world_query(px - h, py + h, pz - h, sb).phi;
    const real_t f3 = sdf_world_query(px + h, py + h, pz + h, sb).phi;
    real_t g[3] = {
        f0 - f1 - f2 + f3,
        -f0 - f1 + f2 + f3,
        -f0 + f1 - f2 + f3,
    };
    unit3(g, out_n);
}
"""
        if has_sdf
        else ''
    )
    # Note: sdf_world_query is emitted before sdf_trace_world inside sdf_code, so we declare
    # sdf_central_diff_normal forward or place sdf_world_query ahead of it.
    if has_sdf:
        marker = '\n__device__ __noinline__ SdfRayHit sdf_trace_world('
        idx_m = sdf_code.find(marker)
        if idx_m >= 0:
            sdf_section = sdf_helpers + '\n' + sdf_code[:idx_m] + '\n' + sdf_cd_norm + '\n' + sdf_code[idx_m:]
        else:
            sdf_section = sdf_helpers + '\n' + sdf_code + '\n' + sdf_cd_norm
    else:
        sdf_section = ''

    return f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}
#define FG_HAS_SDF {1 if has_sdf else 0}
#define FG_HAS_BVH {1 if has_bvh else 0}

{common}

{bvh_part}

{sdf_section}

__device__ __forceinline__ uint32_t fg_hash_u32(uint32_t x) {{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}}

__device__ __forceinline__ float fg_randn(uint32_t seed, uint32_t idx) {{
    uint32_t h1 = fg_hash_u32(idx ^ (seed * 0x9e3779b9u + 0x243f6a88u));
    uint32_t h2 = fg_hash_u32(h1 ^ 0x85ebca6bu);
    float u1 = ((float)(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(h2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * cosf(6.2831853071795864769f * u2);
}}

__device__ __forceinline__ void trace_and_write_ray(
    int idx,
    real_t ox, real_t oy, real_t oz,
    real_t dx_in, real_t dy_in, real_t dz_in,
    real_t t_min, real_t max_dist,
    int sdf_max_steps, real_t sdf_hit_eps, int sdf_central_diff,
    int bvh_two_sided, int bvh_flip_backface,
    real_t noise_std, uint32_t rng_seed,
    const real_t* __restrict__ sdf_buf,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    real_t* __restrict__ out_dist,
    real_t* __restrict__ out_pts,
    real_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_hit,
    int32_t* __restrict__ out_mat,
    int32_t* __restrict__ out_tri
) {{
    const bool origin_ok = r_isfinite(ox) && r_isfinite(oy) && r_isfinite(oz);
    const bool range_ok = r_isfinite(t_min) && r_isfinite(max_dist) && (t_min <= max_dist);
    const real_t dlen = r_sqrt(dx_in * dx_in + dy_in * dy_in + dz_in * dz_in);
    const bool dir_ok = r_isfinite(dx_in) && r_isfinite(dy_in) && r_isfinite(dz_in)
                        && (dlen > R(1e-12)) && r_isfinite(dlen);
    if (!origin_ok || !range_ok || !dir_ok) {{
        const real_t safe_dist = r_isfinite(max_dist) ? max_dist : R(0.0);
        out_dist[idx] = safe_dist;
        out_pts[idx * 3 + 0] = origin_ok ? ox : R(0.0);
        out_pts[idx * 3 + 1] = origin_ok ? oy : R(0.0);
        out_pts[idx * 3 + 2] = origin_ok ? oz : R(0.0);
        out_norm[idx * 3 + 0] = R(0.0);
        out_norm[idx * 3 + 1] = R(0.0);
        out_norm[idx * 3 + 2] = R(0.0);
        out_hit[idx] = 0;
        out_mat[idx] = -1;
        out_tri[idx] = -1;
        return;
    }}

    const real_t inv_d = R(1.0) / dlen;
    const real_t dx = dx_in * inv_d;
    const real_t dy = dy_in * inv_d;
    const real_t dz = dz_in * inv_d;

    real_t best_t = max_dist;
    real_t best_n[3] = {{R(0.0), R(0.0), R(0.0)}};
    int best_mat = -1;
    int best_tri = -1;
    int has_hit = 0;

#if FG_HAS_BVH
    {{
        BvhHit bh = bvh_trace_ray(
            (float)ox, (float)oy, (float)oz,
            (float)dx, (float)dy, (float)dz,
            (float)t_min, (float)best_t,
            bvh_nodes, bvh_tris,
            bvh_two_sided, bvh_flip_backface
        );
        if (bh.hit != 0) {{
            best_t = (real_t)bh.t;
            best_n[0] = (real_t)bh.normal[0];
            best_n[1] = (real_t)bh.normal[1];
            best_n[2] = (real_t)bh.normal[2];
            best_mat = bh.mat_id;
            best_tri = bh.tri_id;
            has_hit = 1;
        }}
    }}
#endif

#if FG_HAS_SDF
    {{
        SdfRayHit sh = sdf_trace_world(
            ox, oy, oz, dx, dy, dz,
            t_min, best_t,
            sdf_max_steps, sdf_hit_eps, sdf_central_diff,
            sdf_buf
        );
        if (sh.hit != 0 && (has_hit == 0 || sh.t < best_t)) {{
            best_t = sh.t;
            best_n[0] = sh.normal[0];
            best_n[1] = sh.normal[1];
            best_n[2] = sh.normal[2];
            best_mat = sh.mat_id;
            best_tri = -1;
            has_hit = 1;
        }}
    }}
#endif

    if (has_hit != 0 && noise_std > R(0.0)) {{
        real_t z = (real_t)fg_randn(rng_seed, (uint32_t)idx);
        best_t = r_clamp(best_t + noise_std * z, t_min, max_dist);
    }}

    out_dist[idx] = best_t;
    out_pts[idx * 3 + 0] = ox + best_t * dx;
    out_pts[idx * 3 + 1] = oy + best_t * dy;
    out_pts[idx * 3 + 2] = oz + best_t * dz;
    out_norm[idx * 3 + 0] = best_n[0];
    out_norm[idx * 3 + 1] = best_n[1];
    out_norm[idx * 3 + 2] = best_n[2];
    out_hit[idx] = (uint8_t)has_hit;
    out_mat[idx] = best_mat;
    out_tri[idx] = best_tri;
}}

extern "C" __global__ void raycast_explicit_kernel(
    int n_rays,
    const real_t* __restrict__ origins,
    const real_t* __restrict__ dirs,
    real_t t_min, real_t max_dist,
    int sdf_max_steps, real_t sdf_hit_eps, int sdf_central_diff,
    int bvh_two_sided, int bvh_flip_backface,
    real_t noise_std, uint32_t rng_seed,
    const real_t* __restrict__ sdf_buf,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    real_t* __restrict__ out_dist,
    real_t* __restrict__ out_pts,
    real_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_hit,
    int32_t* __restrict__ out_mat,
    int32_t* __restrict__ out_tri
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rays) return;
    const real_t ox = origins[idx * 3 + 0];
    const real_t oy = origins[idx * 3 + 1];
    const real_t oz = origins[idx * 3 + 2];
    const real_t dx = dirs[idx * 3 + 0];
    const real_t dy = dirs[idx * 3 + 1];
    const real_t dz = dirs[idx * 3 + 2];
    trace_and_write_ray(
        idx, ox, oy, oz, dx, dy, dz,
        t_min, max_dist,
        sdf_max_steps, sdf_hit_eps, sdf_central_diff,
        bvh_two_sided, bvh_flip_backface,
        noise_std, rng_seed,
        sdf_buf, bvh_nodes, bvh_tris,
        out_dist, out_pts, out_norm, out_hit, out_mat, out_tri
    );
}}

extern "C" __global__ void raycast_posed_kernel(
    int B, int R_cnt,
    const real_t* __restrict__ poses,
    const real_t* __restrict__ local_origins,
    const real_t* __restrict__ local_dirs,
    int yaw_only,
    real_t t_min, real_t max_dist,
    int sdf_max_steps, real_t sdf_hit_eps, int sdf_central_diff,
    int bvh_two_sided, int bvh_flip_backface,
    real_t noise_std, uint32_t rng_seed,
    const real_t* __restrict__ sdf_buf,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    real_t* __restrict__ out_dist,
    real_t* __restrict__ out_pts,
    real_t* __restrict__ out_norm,
    uint8_t* __restrict__ out_hit,
    int32_t* __restrict__ out_mat,
    int32_t* __restrict__ out_tri
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * R_cnt;
    if (idx >= total) return;

    int b = idx / R_cnt;
    int r = idx - b * R_cnt;

    const real_t* p = poses + b * 7;
    const real_t px = p[0], py = p[1], pz = p[2];
    real_t q_raw[4] = {{p[3], p[4], p[5], p[6]}};
    real_t qn = r_sqrt(q_raw[0]*q_raw[0] + q_raw[1]*q_raw[1] + q_raw[2]*q_raw[2] + q_raw[3]*q_raw[3]);
    real_t qb[4];
    if (r_isfinite(qn) && qn > R(1e-8)) {{
        real_t inv_q = R(1.0) / qn;
        qb[0] = q_raw[0]*inv_q; qb[1] = q_raw[1]*inv_q; qb[2] = q_raw[2]*inv_q; qb[3] = q_raw[3]*inv_q;
    }} else {{
        qb[0] = R(0.0); qb[1] = R(0.0); qb[2] = R(0.0); qb[3] = R(1.0);
    }}

    const real_t lo[3] = {{local_origins[r * 3 + 0], local_origins[r * 3 + 1], local_origins[r * 3 + 2]}};
    const real_t ld[3] = {{local_dirs[r * 3 + 0], local_dirs[r * 3 + 1], local_dirs[r * 3 + 2]}};

    real_t ox, oy, oz, dx, dy, dz;
    if (yaw_only != 0) {{
        // Exact yaw-only rotation around world +Z (Isaac Lab attach_yaw_only=True)
        real_t fx = R(1.0) - R(2.0) * (qb[1] * qb[1] + qb[2] * qb[2]);
        real_t fy = R(2.0) * (qb[0] * qb[1] + qb[3] * qb[2]);
        real_t yaw = (fx * fx + fy * fy > R(1e-10))
                         ? r_atan2(fy, fx)
                         : (R(2.0) * r_atan2(qb[2], qb[3]));
        real_t cy = r_cos(yaw), sy = r_sin(yaw);
        ox = px + cy * lo[0] - sy * lo[1];
        oy = py + sy * lo[0] + cy * lo[1];
        oz = pz + lo[2];
        dx = cy * ld[0] - sy * ld[1];
        dy = sy * ld[0] + cy * ld[1];
        dz = ld[2];
    }} else {{
        real_t ro[3], rd[3];
        qrot(qb, lo, ro);
        qrot(qb, ld, rd);
        ox = px + ro[0]; oy = py + ro[1]; oz = pz + ro[2];
        dx = rd[0]; dy = rd[1]; dz = rd[2];
    }}

    trace_and_write_ray(
        idx, ox, oy, oz, dx, dy, dz,
        t_min, max_dist,
        sdf_max_steps, sdf_hit_eps, sdf_central_diff,
        bvh_two_sided, bvh_flip_backface,
        noise_std, rng_seed,
        sdf_buf, bvh_nodes, bvh_tris,
        out_dist, out_pts, out_norm, out_hit, out_mat, out_tri
    );
}}
"""


def _generate_tactile_cuda_source(*, use_fp64: bool, sdf_code: str) -> str:
    common = _load_sdf_common_cuh()
    return f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}

{common}

{sdf_code}

__device__ __forceinline__ void eval_tactile_taxel(
    int idx,
    real_t px, real_t py, real_t pz,
    real_t vx, real_t vy, real_t vz,
    real_t taxel_radius_m,
    real_t base_mu,
    real_t v_reg,
    int use_kelvin,
    int n_mats,
    const real_t* __restrict__ mat_table,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ out_phi,
    real_t* __restrict__ out_pen,
    real_t* __restrict__ out_fn_mag,
    real_t* __restrict__ out_norm,
    real_t* __restrict__ out_f_norm,
    real_t* __restrict__ out_f_shear,
    real_t* __restrict__ out_f_total,
    uint8_t* __restrict__ out_mask,
    int32_t* __restrict__ out_mat
) {{
    if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz)) {{
        out_phi[idx] = R(1e3);
        out_pen[idx] = R(0.0);
        out_fn_mag[idx] = R(0.0);
        out_norm[idx * 3 + 0] = R(0.0);
        out_norm[idx * 3 + 1] = R(0.0);
        out_norm[idx * 3 + 2] = R(0.0);
        out_f_norm[idx * 3 + 0] = R(0.0);
        out_f_norm[idx * 3 + 1] = R(0.0);
        out_f_norm[idx * 3 + 2] = R(0.0);
        out_f_shear[idx * 3 + 0] = R(0.0);
        out_f_shear[idx * 3 + 1] = R(0.0);
        out_f_shear[idx * 3 + 2] = R(0.0);
        out_f_total[idx * 3 + 0] = R(0.0);
        out_f_total[idx * 3 + 1] = R(0.0);
        out_f_total[idx * 3 + 2] = R(0.0);
        out_mask[idx] = 0;
        out_mat[idx] = -1;
        return;
    }}
    SdfHit h = sdf_world_query(px, py, pz, sdf_buf);
    real_t pen = r_max(taxel_radius_m - h.phi, R(0.0));

    real_t fn = R(0.0);
    real_t f_sh[3] = {{R(0.0), R(0.0), R(0.0)}};
    uint8_t active = 0;

    int mid = h.mat_id;
    if (mid < 0) mid = 0;
    if (mid >= n_mats) mid = n_mats - 1;
    const real_t* mp = mat_table + mid * 6;
    const real_t hc_k = mp[0];
    const real_t hc_alpha = mp[1];
    const real_t soil_exp = mp[2];
    const real_t mu_scale = mp[3];
    const real_t lin_kn = mp[4];
    const real_t lin_cn = mp[5];

    if (pen > R(0.0)) {{
        const real_t vel[3] = {{vx, vy, vz}};
        const real_t vn = dot3(vel, h.normal);
        if (use_kelvin != 0) {{
            fn = r_max(lin_kn * pen - lin_cn * vn, R(0.0));
        }} else {{
            const real_t f_el = hc_k * r_pow(pen, soil_exp);
            const real_t damp = r_max(R(1.0) - hc_alpha * vn, R(0.0));
            fn = f_el * damp;
        }}
        if (fn > R(0.0)) {{
            active = 1;
            const real_t v_tan[3] = {{
                vx - vn * h.normal[0],
                vy - vn * h.normal[1],
                vz - vn * h.normal[2],
            }};
            const real_t vt_n = norm3(v_tan);
            if (vt_n > EPS_NORM) {{
                const real_t mu_eff = r_max(base_mu * mu_scale, R(0.0));
                const real_t sh_mag = mu_eff * fn * r_tanh(vt_n / r_max(v_reg, R(1e-6)));
                const real_t scale = -sh_mag / vt_n;
                f_sh[0] = v_tan[0] * scale;
                f_sh[1] = v_tan[1] * scale;
                f_sh[2] = v_tan[2] * scale;
            }}
        }}
    }}

    const real_t fnx = fn * h.normal[0];
    const real_t fny = fn * h.normal[1];
    const real_t fnz = fn * h.normal[2];

    out_phi[idx] = h.phi;
    out_pen[idx] = pen;
    out_fn_mag[idx] = fn;
    out_norm[idx * 3 + 0] = h.normal[0];
    out_norm[idx * 3 + 1] = h.normal[1];
    out_norm[idx * 3 + 2] = h.normal[2];
    out_f_norm[idx * 3 + 0] = fnx;
    out_f_norm[idx * 3 + 1] = fny;
    out_f_norm[idx * 3 + 2] = fnz;
    out_f_shear[idx * 3 + 0] = f_sh[0];
    out_f_shear[idx * 3 + 1] = f_sh[1];
    out_f_shear[idx * 3 + 2] = f_sh[2];
    out_f_total[idx * 3 + 0] = fnx + f_sh[0];
    out_f_total[idx * 3 + 1] = fny + f_sh[1];
    out_f_total[idx * 3 + 2] = fnz + f_sh[2];
    out_mask[idx] = active;
    out_mat[idx] = h.mat_id;
}}

extern "C" __global__ void tactile_world_kernel(
    int total,
    const real_t* __restrict__ taxel_pos,
    const real_t* __restrict__ taxel_vel,
    real_t taxel_radius_m,
    real_t base_mu,
    real_t v_reg,
    int use_kelvin,
    int n_mats,
    const real_t* __restrict__ mat_table,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ out_phi,
    real_t* __restrict__ out_pen,
    real_t* __restrict__ out_fn_mag,
    real_t* __restrict__ out_norm,
    real_t* __restrict__ out_f_norm,
    real_t* __restrict__ out_f_shear,
    real_t* __restrict__ out_f_total,
    uint8_t* __restrict__ out_mask,
    int32_t* __restrict__ out_mat
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const real_t px = taxel_pos[idx * 3 + 0];
    const real_t py = taxel_pos[idx * 3 + 1];
    const real_t pz = taxel_pos[idx * 3 + 2];
    real_t vx = R(0.0), vy = R(0.0), vz = R(0.0);
    if (taxel_vel != nullptr) {{
        vx = taxel_vel[idx * 3 + 0];
        vy = taxel_vel[idx * 3 + 1];
        vz = taxel_vel[idx * 3 + 2];
    }}
    eval_tactile_taxel(
        idx, px, py, pz, vx, vy, vz,
        taxel_radius_m, base_mu, v_reg, use_kelvin, n_mats, mat_table, sdf_buf,
        out_phi, out_pen, out_fn_mag, out_norm, out_f_norm, out_f_shear, out_f_total,
        out_mask, out_mat
    );
}}

extern "C" __global__ void tactile_body_kernel(
    int B, int P, int M,
    const real_t* __restrict__ body_poses,
    const real_t* __restrict__ body_vels,
    const real_t* __restrict__ local_pos,
    const int32_t* __restrict__ body_ids,
    real_t taxel_radius_m,
    real_t base_mu,
    real_t v_reg,
    int use_kelvin,
    int n_mats,
    const real_t* __restrict__ mat_table,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ out_phi,
    real_t* __restrict__ out_pen,
    real_t* __restrict__ out_fn_mag,
    real_t* __restrict__ out_norm,
    real_t* __restrict__ out_f_norm,
    real_t* __restrict__ out_f_shear,
    real_t* __restrict__ out_f_total,
    uint8_t* __restrict__ out_mask,
    int32_t* __restrict__ out_mat
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M;
    if (idx >= total) return;

    int b = idx / M;
    int m = idx - b * M;
    int bid = body_ids[m];
    if (bid < 0) bid = 0;
    if (bid >= P) bid = P - 1;

    const real_t* bp = body_poses + (b * P + bid) * 7;
    real_t q_raw[4] = {{bp[3], bp[4], bp[5], bp[6]}};
    real_t qn = r_sqrt(q_raw[0]*q_raw[0] + q_raw[1]*q_raw[1] + q_raw[2]*q_raw[2] + q_raw[3]*q_raw[3]);
    real_t qb[4];
    if (r_isfinite(qn) && qn > R(1e-8)) {{
        real_t inv_q = R(1.0) / qn;
        qb[0] = q_raw[0]*inv_q; qb[1] = q_raw[1]*inv_q; qb[2] = q_raw[2]*inv_q; qb[3] = q_raw[3]*inv_q;
    }} else {{
        qb[0] = R(0.0); qb[1] = R(0.0); qb[2] = R(0.0); qb[3] = R(1.0);
    }}

    const real_t lp[3] = {{local_pos[m * 3 + 0], local_pos[m * 3 + 1], local_pos[m * 3 + 2]}};
    real_t arm[3];
    qrot(qb, lp, arm);
    const real_t px = bp[0] + arm[0];
    const real_t py = bp[1] + arm[1];
    const real_t pz = bp[2] + arm[2];

    real_t vx = R(0.0), vy = R(0.0), vz = R(0.0);
    if (body_vels != nullptr) {{
        const real_t* bv = body_vels + (b * P + bid) * 6;
        const real_t wb[3] = {{bv[3], bv[4], bv[5]}};
        real_t wxr[3];
        cross3(wb, arm, wxr);
        vx = bv[0] + wxr[0];
        vy = bv[1] + wxr[1];
        vz = bv[2] + wxr[2];
    }}

    eval_tactile_taxel(
        idx, px, py, pz, vx, vy, vz,
        taxel_radius_m, base_mu, v_reg, use_kelvin, n_mats, mat_table, sdf_buf,
        out_phi, out_pen, out_fn_mag, out_norm, out_f_norm, out_f_shear, out_f_total,
        out_mask, out_mat
    );
}}
"""


# ---------------------------------------------------------------------------
# Core Fused NVRTC GPU RayCaster (SDF, Triangle-BVH, or Hybrid)
# ---------------------------------------------------------------------------
class GpuRayCaster:
    """Native NVRTC GPU RayCaster over ``ComposableSDFWorld``, ``GpuTriangleBVH``, or both.

    1 thread = 1 ray, zero ``nvcc``, zero host-device syncs in ``cast()`` / ``cast_posed()``,
    and 100% compatible with ``torch.cuda.CUDAGraph``.
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        world: ComposableSDFWorld | None = None,
        mesh: GpuTriangleBVH | None = None,
        *,
        t_min: float = 0.0,
        max_dist: float = 20.0,
        sdf_max_steps: int = 384,
        sdf_hit_eps: float | None = None,
        sdf_normal_mode: str = 'analytical',
        bvh_two_sided: bool = True,
        bvh_flip_backface: bool = True,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = 'cuda',
        fast_math: bool = False,
    ) -> None:
        if world is None and mesh is None:
            raise ValueError('GpuRayCaster requires at least one of `world` (ComposableSDFWorld) or `mesh` (GpuTriangleBVH)')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if sdf_normal_mode not in ('analytical', 'central_diff'):
            raise ValueError(f'sdf_normal_mode must be "analytical" or "central_diff", got {sdf_normal_mode!r}')

        self.uid: int = next(_NEXT_SENSOR_UID)
        self.device: torch.device = torch.device(device)
        self.dtype: torch.dtype = dtype
        self.use_fp64: bool = (dtype == torch.float64)
        self._c_real = ctypes.c_double if self.use_fp64 else ctypes.c_float

        self.world = world
        self.mesh = mesh.to(self.device) if mesh is not None else None
        self.t_min: float = float(t_min)
        self.max_dist: float = float(max_dist)
        self.sdf_max_steps: int = int(sdf_max_steps)
        self.sdf_hit_eps: float = float(
            sdf_hit_eps if sdf_hit_eps is not None else (1e-8 if self.use_fp64 else 2e-6)
        )
        self.sdf_central_diff: int = 1 if sdf_normal_mode == 'central_diff' else 0
        self.bvh_two_sided: int = 1 if bvh_two_sided else 0
        self.bvh_flip_backface: int = 1 if bvh_flip_backface else 0

        self.has_sdf: bool = (world is not None) and (len(world.primitives) > 0)
        self.has_bvh: bool = self.mesh is not None

        if self.has_sdf and world is not None:
            sdf_code, sdf_vals = _emit_sdf_ray_world(world)
            self._sdf_buf: torch.Tensor | None = torch.tensor(
                sdf_vals, device=self.device, dtype=self.dtype
            ).contiguous()
        else:
            sdf_code = ''
            self._sdf_buf = None

        src = _generate_raycaster_cuda_source(
            use_fp64=self.use_fp64,
            has_sdf=self.has_sdf,
            has_bvh=self.has_bvh,
            sdf_code=sdf_code,
        )
        self._mod: NvrtcModule = _get_or_compile_module(
            src,
            f'fg_raycast2_{"s" if self.has_sdf else ""}{"b" if self.has_bvh else ""}',
            use_fp64=self.use_fp64,
            fast_math=fast_math,
        )
        # Eagerly resolve both kernel handles so CUDA graph capture never touches driver lookup
        self._mod.func('raycast_explicit_kernel')
        self._mod.func('raycast_posed_kernel')

    def _alloc_outputs(self, shape: tuple[int, ...]) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        dev, dt = self.device, self.dtype
        dist = torch.empty(shape, device=dev, dtype=dt)
        pts = torch.empty((*shape, 3), device=dev, dtype=dt)
        norm = torch.empty((*shape, 3), device=dev, dtype=dt)
        hit_u8 = torch.empty(shape, device=dev, dtype=torch.uint8)
        mat = torch.empty(shape, device=dev, dtype=torch.int32)
        tri = torch.empty(shape, device=dev, dtype=torch.int32)
        return dist, pts, norm, hit_u8, mat, tri

    def cast(
        self,
        origins: torch.Tensor,
        dirs: torch.Tensor,
        *,
        t_min: float | None = None,
        max_dist: float | None = None,
        noise_std: float = 0.0,
        rng_seed: int = 0,
    ) -> RayCastResult:
        """Cast explicit rays ``origins [..., 3]``, ``dirs [..., 3]`` in 1 fused NVRTC launch."""
        if origins.shape != dirs.shape or origins.ndim < 1 or origins.shape[-1] != 3:
            raise ValueError(f'origins {tuple(origins.shape)} and dirs {tuple(dirs.shape)} must match with last dim 3')
        lead_shape = tuple(origins.shape[:-1])
        o_c = origins.to(device=self.device, dtype=self.dtype).contiguous()
        d_c = dirs.to(device=self.device, dtype=self.dtype).contiguous()

        dist, pts, norm, hit_u8, mat, tri = self._alloc_outputs(lead_shape)
        n_rays = int(dist.numel())
        if n_rays == 0:
            return RayCastResult(dist, pts, norm, hit_u8.view(torch.bool), mat, tri)

        t0 = self.t_min if t_min is None else float(t_min)
        tmax = self.max_dist if max_dist is None else float(max_dist)
        blocks = (n_rays + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        c_real = self._c_real
        bvh_nodes = self.mesh.nodes_gpu if self.mesh is not None else None
        bvh_tris = self.mesh.tris_gpu if self.mesh is not None else None

        args = [
            ctypes.c_int(n_rays),
            _ptr(o_c),
            _ptr(d_c),
            c_real(t0),
            c_real(tmax),
            ctypes.c_int(self.sdf_max_steps),
            c_real(self.sdf_hit_eps),
            ctypes.c_int(self.sdf_central_diff),
            ctypes.c_int(self.bvh_two_sided),
            ctypes.c_int(self.bvh_flip_backface),
            c_real(float(noise_std)),
            ctypes.c_uint32(int(rng_seed) & 0xFFFFFFFF),
            _ptr(self._sdf_buf),
            _ptr(bvh_nodes),
            _ptr(bvh_tris),
            _ptr(dist),
            _ptr(pts),
            _ptr(norm),
            _ptr(hit_u8),
            _ptr(mat),
            _ptr(tri),
        ]
        self._mod.launch('raycast_explicit_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return RayCastResult(dist, pts, norm, hit_u8.view(torch.bool), mat, tri)

    def cast_posed(
        self,
        poses: torch.Tensor,
        local_origins: torch.Tensor,
        local_dirs: torch.Tensor,
        *,
        yaw_only: bool = False,
        t_min: float | None = None,
        max_dist: float | None = None,
        noise_std: float = 0.0,
        rng_seed: int = 0,
    ) -> RayCastResult:
        """Cast a shared local ray pattern ``[R, 3]`` from batched poses ``[B, 7]`` in 1 fused launch.

        Zero intermediate ``[B, R, 3]`` ray buffers are materialized in VRAM.
        """
        if poses.ndim != 2 or poses.shape[1] != 7:
            raise ValueError(f'poses must have shape (B, 7) [px,py,pz,qx,qy,qz,qw], got {tuple(poses.shape)}')
        if local_origins.ndim != 2 or local_origins.shape[1] != 3 or local_dirs.shape != local_origins.shape:
            raise ValueError(
                f'local_origins {tuple(local_origins.shape)} and local_dirs {tuple(local_dirs.shape)} '
                'must have identical shape (R, 3)'
            )
        B = int(poses.shape[0])
        R_cnt = int(local_origins.shape[0])
        p_c = poses.to(device=self.device, dtype=self.dtype).contiguous()
        lo_c = local_origins.to(device=self.device, dtype=self.dtype).contiguous()
        ld_c = local_dirs.to(device=self.device, dtype=self.dtype).contiguous()

        dist, pts, norm, hit_u8, mat, tri = self._alloc_outputs((B, R_cnt))
        total = B * R_cnt
        if total == 0:
            return RayCastResult(dist, pts, norm, hit_u8.view(torch.bool), mat, tri)

        t0 = self.t_min if t_min is None else float(t_min)
        tmax = self.max_dist if max_dist is None else float(max_dist)
        blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        c_real = self._c_real
        bvh_nodes = self.mesh.nodes_gpu if self.mesh is not None else None
        bvh_tris = self.mesh.tris_gpu if self.mesh is not None else None

        args = [
            ctypes.c_int(B),
            ctypes.c_int(R_cnt),
            _ptr(p_c),
            _ptr(lo_c),
            _ptr(ld_c),
            ctypes.c_int(1 if yaw_only else 0),
            c_real(t0),
            c_real(tmax),
            ctypes.c_int(self.sdf_max_steps),
            c_real(self.sdf_hit_eps),
            ctypes.c_int(self.sdf_central_diff),
            ctypes.c_int(self.bvh_two_sided),
            ctypes.c_int(self.bvh_flip_backface),
            c_real(float(noise_std)),
            ctypes.c_uint32(int(rng_seed) & 0xFFFFFFFF),
            _ptr(self._sdf_buf),
            _ptr(bvh_nodes),
            _ptr(bvh_tris),
            _ptr(dist),
            _ptr(pts),
            _ptr(norm),
            _ptr(hit_u8),
            _ptr(mat),
            _ptr(tri),
        ]
        self._mod.launch('raycast_posed_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return RayCastResult(dist, pts, norm, hit_u8.view(torch.bool), mat, tri)


def _apply_mount_offset(
    local_origins: torch.Tensor,
    local_dirs: torch.Tensor,
    offset_pos: tuple[float, float, float],
    offset_quat: tuple[float, float, float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bake static sensor mounting transform ``(offset_pos, offset_quat)`` into local ray buffers."""
    dev, dt = local_origins.device, local_origins.dtype
    off_p = torch.tensor(offset_pos, device=dev, dtype=dt)
    off_q = unit(torch.tensor(offset_quat, device=dev, dtype=dt)).expand(local_origins.shape[0], 4)
    o_out = off_p[None, :] + quat_rotate(off_q, local_origins)
    d_out = unit(quat_rotate(off_q, local_dirs))
    return o_out.contiguous(), d_out.contiguous()


# ---------------------------------------------------------------------------
# High-Level Isaac-Lab-Compatible GPU Sensors
# ---------------------------------------------------------------------------
class GpuHeightScanner:
    """Yaw-aligned 2D downward terrain height scanner matching Isaac Lab ``GridPatternCfg``.

    Casts vertical world ``-Z`` rays from a horizontal ``(H, W)`` grid rotated purely by the
    robot's yaw heading (ignoring roll/pitch), returning world hit heights, relative height map,
    robot clearance, and surface normals in a single fused NVRTC kernel launch.
    """

    def __init__(
        self,
        world: ComposableSDFWorld | None = None,
        mesh: GpuTriangleBVH | None = None,
        *,
        resolution: float = 0.05,
        size: tuple[float, float] = (1.0, 0.6),
        grid_shape: tuple[int, int] | None = None,
        ray_start_z: float = 1.5,
        max_dist: float = 5.0,
        offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = 'cuda',
        **raycaster_kwargs,
    ) -> None:
        self.raycaster = GpuRayCaster(
            world=world,
            mesh=mesh,
            t_min=0.0,
            max_dist=max_dist,
            dtype=dtype,
            device=device,
            **raycaster_kwargs,
        )
        self.device = self.raycaster.device
        self.dtype = self.raycaster.dtype
        self.ray_start_z = float(ray_start_z)
        self.max_dist = float(max_dist)

        lx, ly = float(size[0]), float(size[1])
        if grid_shape is not None:
            H, W = int(grid_shape[0]), int(grid_shape[1])
        else:
            if resolution <= 0.0:
                raise ValueError('resolution must be positive')
            H = max(1, int(round(lx / float(resolution))) + 1)
            W = max(1, int(round(ly / float(resolution))) + 1)

        xs = torch.linspace(-0.5 * lx, 0.5 * lx, H, device=self.device, dtype=self.dtype) if H > 1 else torch.zeros(1, device=self.device, dtype=self.dtype)
        ys = torch.linspace(-0.5 * ly, 0.5 * ly, W, device=self.device, dtype=self.dtype) if W > 1 else torch.zeros(1, device=self.device, dtype=self.dtype)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')

        self.grid_shape: tuple[int, int] = (H, W)
        self.grid_x: torch.Tensor = xs
        self.grid_y: torch.Tensor = ys
        self.local_xy: torch.Tensor = torch.stack((gx, gy), dim=-1)  # [H, W, 2]

        ox = gx.reshape(-1) + float(offset_pos[0])
        oy = gy.reshape(-1) + float(offset_pos[1])
        oz = torch.full_like(ox, self.ray_start_z + float(offset_pos[2]))
        self._local_origins = torch.stack((ox, oy, oz), dim=-1).contiguous()
        self._local_dirs = torch.zeros_like(self._local_origins)
        self._local_dirs[:, 2] = -1.0
        self._local_dirs = self._local_dirs.contiguous()

    def sense(self, poses: torch.Tensor) -> HeightScanResult:
        """Scan terrain under ``poses [B, 7]`` -> ``HeightScanResult`` with ``[B, H, W]`` maps."""
        B = int(poses.shape[0])
        H, W = self.grid_shape
        p_c = poses.to(device=self.device, dtype=self.dtype).contiguous()
        res = self.raycaster.cast_posed(
            p_c, self._local_origins, self._local_dirs, yaw_only=True, max_dist=self.max_dist
        )
        hit_pts = res.hit_points.reshape(B, H, W, 3)
        heights = hit_pts[..., 2]
        pose_z = p_c[:, 2].reshape(B, 1, 1)
        rel_h = heights - pose_z
        clearance = pose_z - heights
        return HeightScanResult(
            heights=heights,
            relative_heights=rel_h,
            clearance=clearance,
            normals=res.normals.reshape(B, H, W, 3),
            hit_mask=res.hit_mask.reshape(B, H, W),
            hit_points=hit_pts,
            distances=res.distances.reshape(B, H, W),
            mat_ids=res.mat_ids.reshape(B, H, W),
        )


class GpuLidar3D:
    """Configurable multi-channel 360-deg spherical 3D LiDAR on NVRTC GPU."""

    def __init__(
        self,
        world: ComposableSDFWorld | None = None,
        mesh: GpuTriangleBVH | None = None,
        *,
        channels: int = 16,
        azimuth_bins: int = 64,
        vertical_fov_deg: tuple[float, float] = (-15.0, 15.0),
        horizontal_fov_deg: tuple[float, float] = (-180.0, 180.0),
        min_range: float = 0.01,
        max_range: float = 20.0,
        offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        offset_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        noise_std: float = 0.0,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = 'cuda',
        **raycaster_kwargs,
    ) -> None:
        C = int(channels)
        A = int(azimuth_bins)
        if C < 1 or A < 1:
            raise ValueError('channels and azimuth_bins must be >= 1')

        self.raycaster = GpuRayCaster(
            world=world,
            mesh=mesh,
            t_min=min_range,
            max_dist=max_range,
            dtype=dtype,
            device=device,
            **raycaster_kwargs,
        )
        self.device = self.raycaster.device
        self.dtype = self.raycaster.dtype
        self.channels = C
        self.azimuth_bins = A
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self.noise_std = float(noise_std)
        self._base_seed = int(seed)
        self._rng_step = 0

        v_lo, v_hi = math.radians(vertical_fov_deg[0]), math.radians(vertical_fov_deg[1])
        h_lo, h_hi = math.radians(horizontal_fov_deg[0]), math.radians(horizontal_fov_deg[1])
        if C == 1:
            el = torch.tensor([0.5 * (v_lo + v_hi)], device=self.device, dtype=self.dtype)
        else:
            el = torch.linspace(v_lo, v_hi, C, device=self.device, dtype=self.dtype)

        full_360 = abs((horizontal_fov_deg[1] - horizontal_fov_deg[0]) - 360.0) < 1e-4
        if A == 1:
            az = torch.tensor([0.5 * (h_lo + h_hi)], device=self.device, dtype=self.dtype)
        elif full_360:
            az = torch.linspace(h_lo, h_hi, A + 1, device=self.device, dtype=self.dtype)[:-1]
        else:
            az = torch.linspace(h_lo, h_hi, A, device=self.device, dtype=self.dtype)

        self.elevations_rad: torch.Tensor = el
        self.azimuths_rad: torch.Tensor = az

        el_g, az_g = torch.meshgrid(el, az, indexing='ij')
        cos_el = torch.cos(el_g)
        dx = cos_el * torch.cos(az_g)
        dy = cos_el * torch.sin(az_g)
        dz = torch.sin(el_g)
        raw_dirs = torch.stack((dx, dy, dz), dim=-1).reshape(-1, 3)
        raw_orig = torch.zeros_like(raw_dirs)
        self._local_origins, self._local_dirs = _apply_mount_offset(
            raw_orig, raw_dirs, offset_pos, offset_quat
        )

    def sense(
        self,
        poses: torch.Tensor,
        *,
        noise_std: float | None = None,
        step_seed: int | None = None,
    ) -> Lidar3DResult:
        """Scan 3D spherical LiDAR from ``poses [B, 7]`` -> ``Lidar3DResult`` ``[B, C, A]``."""
        B = int(poses.shape[0])
        C, A = self.channels, self.azimuth_bins
        std = self.noise_std if noise_std is None else float(noise_std)
        if step_seed is None:
            seed = self._base_seed + self._rng_step
            if std > 0.0:
                self._rng_step += 1
        else:
            seed = int(step_seed)

        res = self.raycaster.cast_posed(
            poses,
            self._local_origins,
            self._local_dirs,
            yaw_only=False,
            t_min=self.min_range,
            max_dist=self.max_range,
            noise_std=std,
            rng_seed=seed,
        )
        return Lidar3DResult(
            ranges=res.distances.reshape(B, C, A),
            points=res.hit_points.reshape(B, C, A, 3),
            hit_mask=res.hit_mask.reshape(B, C, A),
            normals=res.normals.reshape(B, C, A, 3),
            mat_ids=res.mat_ids.reshape(B, C, A),
            tri_ids=res.tri_ids.reshape(B, C, A),
        )


class GpuDepthCamera:
    """Pinhole perspective GPU depth camera returning planar Z-depth, normals, and 3D point cloud.

    Supports camera axis conventions:
      - ``'robotics'`` (default, ROS / FlexGraph frame): ``+X`` forward optical axis, ``+Y`` left, ``+Z`` up
      - ``'opencv'``: ``+Z`` forward optical axis, ``+X`` right, ``+Y`` down
      - ``'opengl'``: ``-Z`` forward optical axis, ``+X`` right, ``+Y`` up
    """

    def __init__(
        self,
        world: ComposableSDFWorld | None = None,
        mesh: GpuTriangleBVH | None = None,
        *,
        width: int = 64,
        height: int = 48,
        fov_y_deg: float = 60.0,
        fx: float | None = None,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
        min_depth: float = 0.01,
        max_depth: float = 10.0,
        convention: str = 'robotics',
        offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        offset_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = 'cuda',
        **raycaster_kwargs,
    ) -> None:
        W = int(width)
        H = int(height)
        if W < 1 or H < 1:
            raise ValueError('width and height must be >= 1')
        if convention not in ('robotics', 'opencv', 'opengl'):
            raise ValueError(f'Unsupported camera convention: {convention!r}')

        fy_val = float(fy) if fy is not None else (0.5 * H / math.tan(0.5 * math.radians(fov_y_deg)))
        fx_val = float(fx) if fx is not None else fy_val
        cx_val = float(cx) if cx is not None else (0.5 * W)
        cy_val = float(cy) if cy is not None else (0.5 * H)

        self.width = W
        self.height = H
        self.fx = fx_val
        self.fy = fy_val
        self.cx = cx_val
        self.cy = cy_val
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.convention = convention

        dev = torch.device(device)
        us = torch.arange(W, device=dev, dtype=dtype) + 0.5
        vs = torch.arange(H, device=dev, dtype=dtype) + 0.5
        vv, uu = torch.meshgrid(vs, us, indexing='ij')  # [H, W]
        xn = (uu - cx_val) / fx_val
        yn = (vv - cy_val) / fy_val
        ones = torch.ones_like(xn)

        if convention == 'robotics':
            v_ray = torch.stack((ones, -xn, -yn), dim=-1)
        elif convention == 'opencv':
            v_ray = torch.stack((xn, yn, ones), dim=-1)
        else:
            v_ray = torch.stack((xn, -yn, -ones), dim=-1)

        ray_len = torch.linalg.vector_norm(v_ray, dim=-1)  # [H, W] >= 1.0
        cos_theta = 1.0 / ray_len
        min_cos = float(cos_theta.min().item())
        slant_max = self.max_depth / max(min_cos, 1e-4)

        self.raycaster = GpuRayCaster(
            world=world,
            mesh=mesh,
            t_min=self.min_depth,
            max_dist=slant_max,
            dtype=dtype,
            device=dev,
            **raycaster_kwargs,
        )
        self.device = self.raycaster.device
        self.dtype = self.raycaster.dtype
        self._cos_theta: torch.Tensor = cos_theta.contiguous()  # [H, W]
        self._far_slant: torch.Tensor = (self.max_depth / self._cos_theta).contiguous()  # [H, W]
        self._slant_max: float = slant_max

        raw_dirs = (v_ray / ray_len[..., None]).reshape(-1, 3)
        raw_orig = torch.zeros_like(raw_dirs)
        self._local_origins, self._local_dirs = _apply_mount_offset(
            raw_orig, raw_dirs, offset_pos, offset_quat
        )

    def sense(self, poses: torch.Tensor) -> DepthCameraResult:
        """Render pinhole planar depth, surface normals, and world point cloud for ``poses [B, 7]``."""
        B = int(poses.shape[0])
        H, W = self.height, self.width
        p_c = poses.to(device=self.device, dtype=self.dtype).contiguous()
        res = self.raycaster.cast_posed(
            p_c,
            self._local_origins,
            self._local_dirs,
            yaw_only=False,
            t_min=self.min_depth,
            max_dist=self._slant_max,
        )
        dist = res.distances.reshape(B, H, W)
        raw_depth = dist * self._cos_theta[None, :, :]
        valid = res.hit_mask.reshape(B, H, W) & (raw_depth >= self.min_depth) & (raw_depth <= self.max_depth)
        depth = torch.where(valid, raw_depth, self.max_depth)
        dist_clipped = torch.where(valid, dist, self._far_slant[None, :, :])
        raw_pts = res.hit_points.reshape(B, H, W, 3)
        far_pts = self.unproject(p_c, depth)
        points = torch.where(valid[..., None], raw_pts, far_pts)
        normals = torch.where(
            valid[..., None],
            res.normals.reshape(B, H, W, 3),
            torch.zeros((B, H, W, 3), device=self.device, dtype=self.dtype),
        )
        mat_ids = torch.where(
            valid,
            res.mat_ids.reshape(B, H, W),
            torch.full((B, H, W), -1, device=self.device, dtype=torch.int32),
        )
        return DepthCameraResult(
            depth=depth,
            normals=normals,
            points=points,
            hit_mask=valid,
            distances=dist_clipped,
            mat_ids=mat_ids,
        )

    def unproject(self, poses: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """Unproject planar depth image ``[B, H, W]`` to world 3D points ``[B, H, W, 3]``."""
        B, H, W = depth.shape
        p_c = poses.to(device=self.device, dtype=self.dtype)
        pos = p_c[:, :3].reshape(B, 1, 1, 3)
        q = unit(p_c[:, 3:7]).reshape(B, 1, 1, 4).expand(B, H, W, 4)
        lo = self._local_origins.reshape(1, H, W, 3).expand(B, H, W, 3)
        ld = self._local_dirs.reshape(1, H, W, 3).expand(B, H, W, 3)
        slant = depth / self._cos_theta[None, :, :]
        p_local = lo + slant[..., None] * ld
        return pos + quat_rotate(q, p_local)


# ---------------------------------------------------------------------------
# Distributed GPU Tactile Skin over ComposableSDFWorld
# ---------------------------------------------------------------------------
class GpuTactileSkin:
    """NVRTC GPU distributed tactile sensor array over ``M`` taxel patches.

    Evaluates ``ComposableSDFWorld`` signed distance, penetration depth, Hunt-Crossley or
    Kelvin normal contact force, and regularized Coulomb tangential shear force across
    ``[B, M, 3]`` taxels in 1 fused NVRTC kernel launch (zero host sync, ``CUDAGraph``-safe).
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        world: ComposableSDFWorld,
        *,
        local_taxel_pos: torch.Tensor | None = None,
        taxel_body_ids: torch.Tensor | None = None,
        taxel_radius_m: float = 0.0,
        base_mu: float = 0.6,
        v_reg: float = 0.02,
        contact_model: str = 'hunt_crossley',
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = 'cuda',
        fast_math: bool = False,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if contact_model not in ('hunt_crossley', 'kelvin'):
            raise ValueError(f'contact_model must be "hunt_crossley" or "kelvin", got {contact_model!r}')

        self.uid: int = next(_NEXT_SENSOR_UID)
        self.world = world
        self.device = torch.device(device)
        self.dtype = dtype
        self.use_fp64 = (dtype == torch.float64)
        self._c_real = ctypes.c_double if self.use_fp64 else ctypes.c_float

        self.taxel_radius_m = float(taxel_radius_m)
        self.base_mu = float(base_mu)
        self.v_reg = float(v_reg)
        self.use_kelvin = 1 if contact_model == 'kelvin' else 0

        mats = world.materials if world.materials else default_material_library()
        mat_rows = [
            [
                float(m.hc_k),
                float(m.hc_alpha),
                float(m.soil_exp),
                float(m.mu_scale),
                float(m.linear_kn),
                float(m.linear_cn),
            ]
            for m in mats
        ]
        self._n_mats = len(mat_rows)
        self._mat_table = torch.tensor(mat_rows, device=self.device, dtype=self.dtype).contiguous()

        cg = _SdfCodegen()
        sdf_code, sdf_vals = cg.emit(world)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype).contiguous()

        if local_taxel_pos is not None:
            lp = torch.as_tensor(local_taxel_pos, device=self.device, dtype=self.dtype).contiguous()
            if lp.ndim != 2 or lp.shape[1] != 3:
                raise ValueError(f'local_taxel_pos must have shape (M, 3), got {tuple(lp.shape)}')
            self._local_pos: torch.Tensor | None = lp
            M = int(lp.shape[0])
            if taxel_body_ids is None:
                self._body_ids: torch.Tensor | None = torch.zeros((M,), device=self.device, dtype=torch.int32)
            else:
                bi = torch.as_tensor(taxel_body_ids, device=self.device, dtype=torch.int32).reshape(-1).contiguous()
                if bi.shape != (M,):
                    raise ValueError(f'taxel_body_ids length {bi.numel()} != M ({M})')
                if M > 0 and int(bi.min().item()) < 0:
                    raise ValueError('taxel_body_ids must be non-negative')
                self._body_ids = bi
        else:
            self._local_pos = None
            self._body_ids = None

        src = _generate_tactile_cuda_source(use_fp64=self.use_fp64, sdf_code=sdf_code)
        self._mod = _get_or_compile_module(src, 'fg_tactile', use_fp64=self.use_fp64, fast_math=fast_math)
        self._mod.func('tactile_world_kernel')
        self._mod.func('tactile_body_kernel')

    def _alloc_outputs(self, B: int, M: int) -> tuple[torch.Tensor, ...]:
        dev, dt = self.device, self.dtype
        return (
            torch.empty((B, M), device=dev, dtype=dt),
            torch.empty((B, M), device=dev, dtype=dt),
            torch.empty((B, M), device=dev, dtype=dt),
            torch.empty((B, M, 3), device=dev, dtype=dt),
            torch.empty((B, M, 3), device=dev, dtype=dt),
            torch.empty((B, M, 3), device=dev, dtype=dt),
            torch.empty((B, M, 3), device=dev, dtype=dt),
            torch.empty((B, M), device=dev, dtype=torch.uint8),
            torch.empty((B, M), device=dev, dtype=torch.int32),
        )

    def sense(
        self,
        taxel_pos: torch.Tensor,
        taxel_vel: torch.Tensor | None = None,
    ) -> TactileSkinResult:
        """Query distributed tactile response at world taxel positions ``[B, M, 3]`` in 1 kernel launch."""
        if taxel_pos.ndim != 3 or taxel_pos.shape[2] != 3:
            raise ValueError(f'taxel_pos must have shape (B, M, 3), got {tuple(taxel_pos.shape)}')
        B, M, _ = taxel_pos.shape
        pos_c = taxel_pos.to(device=self.device, dtype=self.dtype).contiguous()
        vel_c: torch.Tensor | None = None
        if taxel_vel is not None:
            if taxel_vel.shape != taxel_pos.shape:
                raise ValueError(f'taxel_vel shape {tuple(taxel_vel.shape)} != taxel_pos {tuple(taxel_pos.shape)}')
            vel_c = taxel_vel.to(device=self.device, dtype=self.dtype).contiguous()

        outs = self._alloc_outputs(B, M)
        total = B * M
        if total > 0:
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            c_real = self._c_real
            args = [
                ctypes.c_int(total),
                _ptr(pos_c),
                _ptr(vel_c),
                c_real(self.taxel_radius_m),
                c_real(self.base_mu),
                c_real(self.v_reg),
                ctypes.c_int(self.use_kelvin),
                ctypes.c_int(self._n_mats),
                _ptr(self._mat_table),
                _ptr(self._sdf_buf),
                *[_ptr(t) for t in outs],
            ]
            self._mod.launch('tactile_world_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

        return TactileSkinResult(
            phi=outs[0],
            penetration=outs[1],
            normal_force=outs[2],
            normals=outs[3],
            force_normal=outs[4],
            force_shear=outs[5],
            force_total=outs[6],
            contact_mask=outs[7].view(torch.bool),
            mat_ids=outs[8],
        )

    def sense_from_bodies(
        self,
        body_poses: torch.Tensor,
        body_vels: torch.Tensor | None = None,
    ) -> TactileSkinResult:
        """Query body-mounted tactile skin from ``body_poses [B, P, 7]`` (or ``[B, 7]``) in 1 kernel launch."""
        if self._local_pos is None or self._body_ids is None:
            raise ValueError('sense_from_bodies requires `local_taxel_pos` to be provided at initialization')

        if body_poses.ndim == 2 and body_poses.shape[1] == 7:
            bp = body_poses[:, None, :]
            bv = body_vels[:, None, :] if (body_vels is not None and body_vels.ndim == 2) else body_vels
        elif body_poses.ndim == 3 and body_poses.shape[2] == 7:
            bp = body_poses
            bv = body_vels
        else:
            raise ValueError(f'body_poses must have shape (B, P, 7) or (B, 7), got {tuple(body_poses.shape)}')

        B, P, _ = bp.shape
        M = int(self._local_pos.shape[0])
        if M > 0 and P < 1:
            raise ValueError('body_poses must contain at least 1 body (P >= 1)')
        bp_c = bp.to(device=self.device, dtype=self.dtype).contiguous()
        bv_c: torch.Tensor | None = None
        if bv is not None:
            if bv.shape != (B, P, 6):
                raise ValueError(f'body_vels must have shape {(B, P, 6)}, got {tuple(bv.shape)}')
            bv_c = bv.to(device=self.device, dtype=self.dtype).contiguous()

        outs = self._alloc_outputs(B, M)
        total = B * M
        if total > 0:
            blocks = (total + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            c_real = self._c_real
            args = [
                ctypes.c_int(B),
                ctypes.c_int(P),
                ctypes.c_int(M),
                _ptr(bp_c),
                _ptr(bv_c),
                _ptr(self._local_pos),
                _ptr(self._body_ids),
                c_real(self.taxel_radius_m),
                c_real(self.base_mu),
                c_real(self.v_reg),
                ctypes.c_int(self.use_kelvin),
                ctypes.c_int(self._n_mats),
                _ptr(self._mat_table),
                _ptr(self._sdf_buf),
                *[_ptr(t) for t in outs],
            ]
            self._mod.launch('tactile_body_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

        return TactileSkinResult(
            phi=outs[0],
            penetration=outs[1],
            normal_force=outs[2],
            normals=outs[3],
            force_normal=outs[4],
            force_shear=outs[5],
            force_total=outs[6],
            contact_mask=outs[7].view(torch.bool),
            mat_ids=outs[8],
        )
