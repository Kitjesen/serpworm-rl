"""Zero-``nvcc`` NVRTC GPU Continuous Collision Detection (CCD & TOI) Solver.

Compiles native CUDA C++ kernels via ``serpworm.physics.rom_nvrtc.NvrtcModule``
(Blackwell ``sm_120``-safe, ``float32`` / ``float64``, zero host-device sync in
all hot-path queries, and 100% ``torch.cuda.CUDAGraph``-capturable):

  1. ``swept_sphere_vs_sdf``: Exact per-primitive dispatch + Lipschitz-bounded
     conservative advancement with bisection polish over ``ComposableSDFWorld``
     (zero thin-wall tunneling even on 2 mm plates).
  2. ``swept_sphere_pair``: Closed-form analytical quadratic TOI for two linearly
     moving spheres (machine-precision ``< 1e-12`` FP64 / ``< 1e-6`` FP32).
  3. ``swept_sphere_vs_box``: Swept sphere vs linearly translating & rotating OBB
     using bounding-sphere interval culling, Mirtich/Redon angular-displacement
     Lipschitz conservative advancement, Keinert empty-interval over-relaxation,
     and bisection polish.
  4. ``swept_sphere_vs_mesh``: Iterative stack-based ``GpuTriangleBVH`` traversal
     with inflated AABB culling and exact convex triangle-distance Newton
     conservative advancement + bisection polish.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

import torch

from flexgraph.collision.shapes import TriangleMeshShape
from flexgraph.gpu_nvrtc import _SdfCodegen, _load_common_cuh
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
from flexgraph.sensors.bvh import GpuTriangleBVH
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'CcdResult',
    'GpuCcdSolver',
    'is_gpu_ccd_available',
]

_CCD_MOD_CACHE: dict[tuple[str, int, bool, bool], NvrtcModule] = {}


def is_gpu_ccd_available() -> bool:
    """Return True when CUDA and the bundled NVRTC runtime are available."""
    return bool(is_nvrtc_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _get_ccd_module(
    source: str,
    prefix: str,
    *,
    use_fp64: bool,
    fast_math: bool,
    kernel_names: Sequence[str],
) -> NvrtcModule:
    """Compile and cache an NVRTC module keyed by CUDA source SHA-256 and options."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is not available')
    opts: tuple[str, ...] = () if (use_fp64 or not fast_math) else ('--use_fast_math',)
    dev_idx = int(torch.cuda.current_device())
    digest = hashlib.sha256(source.encode('utf-8')).hexdigest()[:14]
    key = (f'{prefix}_{digest}', dev_idx, bool(use_fp64), bool(fast_math))
    mod = _CCD_MOD_CACHE.get(key)
    if mod is None:
        mod = NvrtcModule(source, f'{prefix}_{"fp64" if use_fp64 else "fp32"}_{digest}', extra_opts=opts, use_cache=True)
        for kn in kernel_names:
            mod.func(kn)
        _CCD_MOD_CACHE[key] = mod
    return mod


@dataclass
class CcdResult:
    """Batched GPU Continuous Collision Detection result."""

    hit: torch.Tensor     # bool [...]
    toi: torch.Tensor     # float [...] in [0, 1] (1.0 on miss)
    point: torch.Tensor   # float [..., 3] world contact point
    normal: torch.Tensor  # float [..., 3] unit surface normal ((0,0,0) on miss)


# ---------------------------------------------------------------------------
# SDF Tree Analysis & Specialized CUDA Device Codegen
# ---------------------------------------------------------------------------
def _flatten_union(prims: Sequence[SDFPrimitive]) -> list[SDFPrimitive]:
    out: list[SDFPrimitive] = []
    for p in prims:
        if isinstance(p, UnionSDF):
            out.extend(_flatten_union(p.primitives))
        else:
            out.append(p)
    return out


def _analyze_sdf_ccd_prim(prim: SDFPrimitive) -> tuple[bool, float, float, float]:
    """Return ``(is_exact, step_scale, max_step_m, lip_bound)`` for Lipschitz-safe CCD."""
    is_exact = True
    step_scale = 0.98
    max_step_m = 1e9
    lip_bound = 1.0

    def _visit(p: SDFPrimitive) -> None:
        nonlocal is_exact, step_scale, max_step_m, lip_bound
        if isinstance(p, HeightFieldSDF):
            if p.wave_amp_m != 0.0:
                k_max = max(abs(p.wave_kx), abs(p.wave_ky))
                if k_max > 0.0:
                    is_exact = False
                    sx_max = abs(p.slope_x) + abs(p.wave_amp_m) * abs(p.wave_kx)
                    sy_max = abs(p.slope_y) + abs(p.wave_amp_m) * abs(p.wave_ky)
                    lip = math.hypot(1.0, math.hypot(sx_max, sy_max))
                    lip_bound = max(lip_bound, lip)
                    step_scale = min(step_scale, min(0.60, 0.80 / lip))
                    max_step_m = min(max_step_m, 0.20 * math.pi / k_max)
        elif isinstance(p, SplineTubeSDF):
            is_exact = False
            lip = 1.0
            if p.funnel_len_m > 1e-6 and p.funnel_flare_m > 0.0:
                flare_slope = 2.0 * p.funnel_flare_m / p.funnel_len_m
                lip = math.hypot(1.0, flare_slope)
            lip_bound = max(lip_bound, lip)
            step_scale = min(step_scale, min(0.70, 0.85 / lip))
        elif isinstance(p, GridHeightFieldSDF):
            is_exact = False
            nx, ny = int(p.heights.shape[0]), int(p.heights.shape[1])
            dx = max(p.x_range[1] - p.x_range[0], 1e-12) / float(nx - 1)
            dy = max(p.y_range[1] - p.y_range[0], 1e-12) / float(ny - 1)
            sx = float((p.heights[1:, :] - p.heights[:-1, :]).abs().max().item()) / dx
            sy = float((p.heights[:, 1:] - p.heights[:, :-1]).abs().max().item()) / dy
            slope_mult = 2.25 if p.interpolation == 'bicubic' else 1.0
            lip = math.hypot(1.0, slope_mult * math.hypot(sx, sy))
            lip_bound = max(lip_bound, lip)
            step_scale = min(step_scale, min(0.55, 0.75 / lip))
            max_step_m = min(max_step_m, 0.35 * min(dx, dy))
        elif isinstance(p, VoxelGridSDF):
            is_exact = False
            lip_bound = max(lip_bound, 1.5)
            step_scale = min(step_scale, 0.65)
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
    return is_exact, float(step_scale), float(max_step_m), float(lip_bound)


# ---------------------------------------------------------------------------
# CUDA Device Helpers: Core CCD Primitives (Sphere-Pair, OBB, Triangle-BVH)
# ---------------------------------------------------------------------------
_CCD_CORE_DEVICE_CUH = r"""
#if FG_USE_FP64
#define CCD_HIT_EPS    R(1e-11)
#define CCD_BISECT_TOL R(1e-13)
#define CCD_BISECT_IT  46
#else
#define CCD_HIT_EPS    R(5e-7)
#define CCD_BISECT_TOL R(1e-7)
#define CCD_BISECT_IT  28
#endif

__device__ __forceinline__ void ccd_safe_unit4_xyzw(const real_t q_in[4], int is_wxyz, real_t q_out[4]) {
    real_t q[4];
    if (is_wxyz != 0) {
        q[0] = q_in[1]; q[1] = q_in[2]; q[2] = q_in[3]; q[3] = q_in[0];
    } else {
        q[0] = q_in[0]; q[1] = q_in[1]; q[2] = q_in[2]; q[3] = q_in[3];
    }
    real_t n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!r_isfinite(n2) || n2 <= EPS_PIVOT) {
        q_out[0] = R(0.0); q_out[1] = R(0.0); q_out[2] = R(0.0); q_out[3] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    q_out[0] = q[0] * inv; q_out[1] = q[1] * inv; q_out[2] = q[2] * inv; q_out[3] = q[3] * inv;
}

__device__ __forceinline__ void ccd_safe_dir3(const real_t v[3], const real_t fb[3], real_t out[3]) {
    real_t n2 = dot3(v, v);
    if (r_isfinite(n2) && n2 > EPS_PIVOT) {
        real_t inv = R(1.0) / r_sqrt(n2);
        out[0] = v[0] * inv; out[1] = v[1] * inv; out[2] = v[2] * inv;
        return;
    }
    real_t fn2 = dot3(fb, fb);
    if (r_isfinite(fn2) && fn2 > EPS_PIVOT) {
        real_t inv = R(1.0) / r_sqrt(fn2);
        out[0] = fb[0] * inv; out[1] = fb[1] * inv; out[2] = fb[2] * inv;
        return;
    }
    out[0] = R(0.0); out[1] = R(0.0); out[2] = R(1.0);
}

__device__ __forceinline__ bool ccd_slab_aabb(
    const real_t x0[3], const real_t d[3],
    const real_t bmin[3], const real_t bmax[3], real_t pad,
    real_t t_min, real_t t_max,
    real_t& t_enter, real_t& t_exit
) {
    real_t lo = t_min;
    real_t hi = t_max;
    if (lo > hi) return false;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        real_t amin = bmin[a] - pad;
        real_t amax = bmax[a] + pad;
        if (r_abs(d[a]) <= EPS_PIVOT) {
            if (x0[a] < amin || x0[a] > amax) return false;
        } else {
            real_t inv = R(1.0) / d[a];
            real_t t0 = (amin - x0[a]) * inv;
            real_t t1 = (amax - x0[a]) * inv;
            real_t t_near = (t0 < t1) ? t0 : t1;
            real_t t_far  = (t0 > t1) ? t0 : t1;
            if (t_near > lo) lo = t_near;
            if (t_far  < hi) hi = t_far;
            if (lo > hi) return false;
        }
    }
    t_enter = lo;
    t_exit = hi;
    return true;
}

__device__ __forceinline__ bool ccd_sphere_pair_core(
    const real_t a0[3], const real_t va[3], real_t ra,
    const real_t b0[3], const real_t vb[3], real_t rb,
    real_t t_max,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t p[3] = {a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]};
    real_t v[3] = {va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]};
    real_t r_sum = r_max(ra + rb, R(0.0));
    real_t p2 = dot3(p, p);
    real_t r2 = r_sum * r_sum;
    real_t C = p2 - r2;

    // Initial overlap at t = 0
    if (C <= R(0.0)) {
        real_t nv[3] = {-v[0], -v[1], -v[2]};
        ccd_safe_dir3(p, nv, out_n);
        real_t pa_s[3] = {a0[0] - ra * out_n[0], a0[1] - ra * out_n[1], a0[2] - ra * out_n[2]};
        real_t pb_s[3] = {b0[0] + rb * out_n[0], b0[1] + rb * out_n[1], b0[2] + rb * out_n[2]};
        out_t = R(0.0);
        out_pt[0] = R(0.5) * (pa_s[0] + pb_s[0]);
        out_pt[1] = R(0.5) * (pa_s[1] + pb_s[1]);
        out_pt[2] = R(0.5) * (pa_s[2] + pb_s[2]);
        return true;
    }

    real_t A = dot3(v, v);
    real_t B = dot3(p, v);
    if (A <= EPS_PIVOT || B >= R(0.0)) {
        return false;
    }

    // Closest-approach residual avoids catastrophic cancellation for large |p|
    real_t t_ca = -B / A;
    real_t p_ca[3] = {p[0] + t_ca * v[0], p[1] + t_ca * v[1], p[2] + t_ca * v[2]};
    real_t disc = A * (r2 - dot3(p_ca, p_ca));
    if (disc < R(0.0)) {
        // Guard exact tangent up to rounding
        real_t d_raw = B * B - A * C;
        if (d_raw < R(0.0)) return false;
        disc = d_raw;
    }

    real_t q_cit = -B + r_sqrt(r_max(disc, R(0.0)));
    real_t t_hit = (q_cit > EPS_PIVOT) ? (C / q_cit) : t_ca;
    if (t_hit < R(0.0)) t_hit = R(0.0);
    if (t_hit > t_max) return false;

    // 1 safeguarded Newton polish step to achieve < 1e-15 residual
    real_t r_vec[3] = {p[0] + t_hit * v[0], p[1] + t_hit * v[1], p[2] + t_hit * v[2]};
    real_t f_val = dot3(r_vec, r_vec) - r2;
    real_t df_val = R(2.0) * dot3(r_vec, v);
    if (df_val < -EPS_PIVOT) {
        real_t t_new = r_clamp(t_hit - f_val / df_val, R(0.0), t_max);
        real_t r_new[3] = {p[0] + t_new * v[0], p[1] + t_new * v[1], p[2] + t_new * v[2]};
        if (r_abs(dot3(r_new, r_new) - r2) <= r_abs(f_val)) {
            t_hit = t_new;
        }
    }

    real_t ah[3] = {a0[0] + t_hit * va[0], a0[1] + t_hit * va[1], a0[2] + t_hit * va[2]};
    real_t bh[3] = {b0[0] + t_hit * vb[0], b0[1] + t_hit * vb[1], b0[2] + t_hit * vb[2]};
    real_t rel[3] = {ah[0] - bh[0], ah[1] - bh[1], ah[2] - bh[2]};
    real_t nv[3] = {-v[0], -v[1], -v[2]};
    ccd_safe_dir3(rel, nv, out_n);
    out_t = t_hit;
    out_pt[0] = bh[0] + rb * out_n[0];
    out_pt[1] = bh[1] + rb * out_n[1];
    out_pt[2] = bh[2] + rb * out_n[2];
    return true;
}

// Compute OBB local-frame SDF hit at interpolated time t
__device__ __forceinline__ SdfHit eval_moving_box_at_t(
    const real_t s0[3], const real_t vs[3],
    const real_t bx0[3], const real_t vb[3],
    const real_t q0[4], const real_t omega[3],
    const real_t h_ext[3], real_t t,
    real_t s_world_out[3], real_t n_world_out[3]
) {
    real_t sw[3] = {s0[0] + t * vs[0], s0[1] + t * vs[1], s0[2] + t * vs[2]};
    real_t bw[3] = {bx0[0] + t * vb[0], bx0[1] + t * vb[1], bx0[2] + t * vb[2]};
    real_t qt[4], Rm[9];
    qexp_step(q0, omega, t, qt);
    qto_mat(qt, Rm);

    real_t dp[3] = {sw[0] - bw[0], sw[1] - bw[1], sw[2] - bw[2]};
    real_t p_loc[3] = {
        Rm[0] * dp[0] + Rm[3] * dp[1] + Rm[6] * dp[2],
        Rm[1] * dp[0] + Rm[4] * dp[1] + Rm[7] * dp[2],
        Rm[2] * dp[0] + Rm[5] * dp[1] + Rm[8] * dp[2]
    };
    SdfHit h = sdf_box(p_loc[0], p_loc[1], p_loc[2], R(0.0), R(0.0), R(0.0), h_ext[0], h_ext[1], h_ext[2], 0);
    s_world_out[0] = sw[0]; s_world_out[1] = sw[1]; s_world_out[2] = sw[2];
    n_world_out[0] = Rm[0] * h.normal[0] + Rm[1] * h.normal[1] + Rm[2] * h.normal[2];
    n_world_out[1] = Rm[3] * h.normal[0] + Rm[4] * h.normal[1] + Rm[5] * h.normal[2];
    n_world_out[2] = Rm[6] * h.normal[0] + Rm[7] * h.normal[1] + Rm[8] * h.normal[2];
    return h;
}

__device__ __noinline__ bool ccd_sphere_box_core(
    const real_t s0[3], const real_t s1[3], real_t r_sph,
    const real_t bx0[3], const real_t bq0_raw[4],
    const real_t bx1[3], const real_t bq1_raw[4],
    const real_t h_ext[3], int q_wxyz, int max_steps,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t vs[3] = {s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]};
    real_t vb[3] = {bx1[0] - bx0[0], bx1[1] - bx0[1], bx1[2] - bx0[2]};

    real_t q0[4], q1[4];
    ccd_safe_unit4_xyzw(bq0_raw, q_wxyz, q0);
    ccd_safe_unit4_xyzw(bq1_raw, q_wxyz, q1);
    if (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < R(0.0)) {
        q1[0] = -q1[0]; q1[1] = -q1[1]; q1[2] = -q1[2]; q1[3] = -q1[3];
    }
    real_t q0_inv[4], dq[4], omega[3];
    qconj(q0, q0_inv);
    qmul(q1, q0_inv, dq);
    quat_log_exact(dq, omega);

    // 1. Check initial penetration at t = 0
    real_t sw[3], nw[3];
    SdfHit h = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, R(0.0), sw, nw);
    real_t f = h.phi - r_sph;
    if (f <= R(0.0)) {
        out_t = R(0.0);
        out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
        out_pt[0] = sw[0] - h.phi * nw[0];
        out_pt[1] = sw[1] - h.phi * nw[1];
        out_pt[2] = sw[2] - h.phi * nw[2];
        return true;
    }

    // 2. Bounding-sphere quadratic interval culling on [0, 1]
    real_t r_corner = r_sqrt(h_ext[0] * h_ext[0] + h_ext[1] * h_ext[1] + h_ext[2] * h_ext[2]);
    real_t r_bound = r_corner + r_max(r_sph, R(0.0)) + R(1e-5);
    real_t p_rel[3] = {s0[0] - bx0[0], s0[1] - bx0[1], s0[2] - bx0[2]};
    real_t v_rel[3] = {vs[0] - vb[0], vs[1] - vb[1], vs[2] - vb[2]};
    real_t A_q = dot3(v_rel, v_rel);
    real_t B_q = dot3(p_rel, v_rel);
    real_t C_q = dot3(p_rel, p_rel) - r_bound * r_bound;

    real_t t_lo = R(0.0);
    real_t t_hi = R(1.0);
    if (C_q > R(0.0)) {
        if (A_q <= EPS_PIVOT || B_q >= R(0.0)) return false;
        real_t t_ca = -B_q / A_q;
        real_t p_ca[3] = {p_rel[0] + t_ca * v_rel[0], p_rel[1] + t_ca * v_rel[1], p_rel[2] + t_ca * v_rel[2]};
        real_t disc = A_q * (r_bound * r_bound - dot3(p_ca, p_ca));
        if (disc < R(0.0)) return false;
        real_t sq = r_sqrt(disc);
        real_t q_c = -B_q + sq;
        real_t t_ent = (q_c > EPS_PIVOT) ? (C_q / q_c) : t_ca;
        real_t t_ext = (-B_q + sq) / A_q;
        if (t_ent > R(1.0) || t_ext < R(0.0)) return false;
        t_lo = r_max(R(0.0), t_ent);
        t_hi = r_min(R(1.0), t_ext);
    } else if (A_q > EPS_PIVOT) {
        real_t disc = B_q * B_q - A_q * C_q;
        if (disc >= R(0.0)) {
            t_hi = r_min(R(1.0), (-B_q + r_sqrt(disc)) / A_q);
        }
    }

    real_t t = t_lo;
    if (t > R(0.0)) {
        h = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, t, sw, nw);
        f = h.phi - r_sph;
        if (f <= R(0.0)) {
            out_t = t;
            out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
            out_pt[0] = sw[0] - h.phi * nw[0];
            out_pt[1] = sw[1] - h.phi * nw[1];
            out_pt[2] = sw[2] - h.phi * nw[2];
            return true;
        }
    }

    // 3. Mirtich/Redon Lipschitz bound + Keinert empty-interval over-relaxation + bisection
    real_t d_lin = r_sqrt(A_q);
    real_t d_ang = norm3(omega);
    real_t lip = d_lin + d_ang * r_corner;
    if (lip <= EPS_PIVOT) return false;

    bool is_static_rot = (d_ang <= R(1e-12));
    real_t omega_rel = is_static_rot ? R(1.0) : R(1.6);
    int steps = (max_steps > 0) ? max_steps : 256;

    for (int it = 0; it < steps; ++it) {
        if (f <= CCD_HIT_EPS) {
            // Probe slightly forward to bracket root if approaching
            real_t dn = dot3(v_rel, nw);
            real_t rate = (is_static_rot && dn < -EPS_PIVOT) ? (-dn) : lip;
            real_t dt_probe = r_max(R(1.05) * r_max(f, R(0.0)) / r_max(rate, EPS_PIVOT), CCD_HIT_EPS / r_max(lip, R(1.0)));
            real_t t_probe = r_min(t + dt_probe, t_hi);
            if (t_probe > t) {
                real_t sw_p[3], nw_p[3];
                SdfHit hp = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, t_probe, sw_p, nw_p);
                if (hp.phi - r_sph <= R(0.0)) {
                    real_t lo = t, hi = t_probe;
                    SdfHit h_hi = hp;
                    real_t sw_hi[3] = {sw_p[0], sw_p[1], sw_p[2]};
                    real_t nw_hi[3] = {nw_p[0], nw_p[1], nw_p[2]};
                    for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                        if ((hi - lo) <= CCD_BISECT_TOL) break;
                        real_t mid = R(0.5) * (lo + hi);
                        real_t sw_m[3], nw_m[3];
                        SdfHit hm = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, mid, sw_m, nw_m);
                        if (hm.phi - r_sph <= R(0.0)) {
                            hi = mid; h_hi = hm;
                            sw_hi[0] = sw_m[0]; sw_hi[1] = sw_m[1]; sw_hi[2] = sw_m[2];
                            nw_hi[0] = nw_m[0]; nw_hi[1] = nw_m[1]; nw_hi[2] = nw_m[2];
                        } else {
                            lo = mid;
                        }
                    }
                    out_t = hi;
                    out_n[0] = nw_hi[0]; out_n[1] = nw_hi[1]; out_n[2] = nw_hi[2];
                    out_pt[0] = sw_hi[0] - h_hi.phi * nw_hi[0];
                    out_pt[1] = sw_hi[1] - h_hi.phi * nw_hi[1];
                    out_pt[2] = sw_hi[2] - h_hi.phi * nw_hi[2];
                    return true;
                }
            }
            if (t == t_lo && dot3(v_rel, nw) > R(0.0)) {
                if (t_probe >= t_hi) break;
                t = t_probe;
                h = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, t, sw, nw);
                f = h.phi - r_sph;
                continue;
            }
            if (is_static_rot && dot3(v_rel, nw) > R(1e-6) * r_max(d_lin, R(1.0))) {
                return false;
            }
            out_t = t;
            out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
            out_pt[0] = sw[0] - h.phi * nw[0];
            out_pt[1] = sw[1] - h.phi * nw[1];
            out_pt[2] = sw[2] - h.phi * nw[2];
            return true;
        }

        real_t rate = lip;
        if (is_static_rot) {
            real_t dn = dot3(v_rel, nw);
            if (dn >= R(0.0)) return false;  // Convex early exit
            rate = -dn;
        }
        real_t safe_dt = R(0.98) * f / rate;
        real_t cand_dt = (omega_rel > R(1.0)) ? (omega_rel * safe_dt) : safe_dt;
        bool overrelaxed = (omega_rel > R(1.0));
        real_t t_next = t + cand_dt;
        bool clamped = false;
        if (t_next >= t_hi) {
            t_next = t_hi;
            cand_dt = t_next - t;
            clamped = true;
            overrelaxed = false;
        }
        if (cand_dt <= R(0.0)) break;

        real_t sw_n[3], nw_n[3];
        SdfHit h_n = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, t_next, sw_n, nw_n);
        real_t f_n = h_n.phi - r_sph;

        if (overrelaxed && (f_n <= R(0.0) || (f + f_n) < R(1.001) * lip * cand_dt)) {
            omega_rel = R(1.0);
            t_next = t + safe_dt;
            clamped = false;
            if (t_next >= t_hi) {
                t_next = t_hi;
                clamped = true;
            }
            h_n = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, t_next, sw_n, nw_n);
            f_n = h_n.phi - r_sph;
        }

        if (f_n <= R(0.0)) {
            real_t lo = t, hi = t_next;
            SdfHit h_hi = h_n;
            real_t sw_hi[3] = {sw_n[0], sw_n[1], sw_n[2]};
            real_t nw_hi[3] = {nw_n[0], nw_n[1], nw_n[2]};
            for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                if ((hi - lo) <= CCD_BISECT_TOL) break;
                real_t mid = R(0.5) * (lo + hi);
                real_t sw_m[3], nw_m[3];
                SdfHit hm = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_ext, mid, sw_m, nw_m);
                if (hm.phi - r_sph <= R(0.0)) {
                    hi = mid; h_hi = hm;
                    sw_hi[0] = sw_m[0]; sw_hi[1] = sw_m[1]; sw_hi[2] = sw_m[2];
                    nw_hi[0] = nw_m[0]; nw_hi[1] = nw_m[1]; nw_hi[2] = nw_m[2];
                } else {
                    lo = mid;
                }
            }
            out_t = hi;
            out_n[0] = nw_hi[0]; out_n[1] = nw_hi[1]; out_n[2] = nw_hi[2];
            out_pt[0] = sw_hi[0] - h_hi.phi * nw_hi[0];
            out_pt[1] = sw_hi[1] - h_hi.phi * nw_hi[1];
            out_pt[2] = sw_hi[2] - h_hi.phi * nw_hi[2];
            return true;
        }

        t = t_next;
        h = h_n;
        f = f_n;
        sw[0] = sw_n[0]; sw[1] = sw_n[1]; sw[2] = sw_n[2];
        nw[0] = nw_n[0]; nw[1] = nw_n[1]; nw[2] = nw_n[2];
        if (clamped) break;
    }
    return false;
}

__device__ __forceinline__ void ccd_closest_pt_tri(
    const real_t p[3],
    const real_t a[3], const real_t b[3], const real_t c[3],
    real_t q_out[3]
) {
    real_t ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    real_t ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    real_t ap[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    real_t d1 = dot3(ab, ap);
    real_t d2 = dot3(ac, ap);
    if (d1 <= R(0.0) && d2 <= R(0.0)) {
        q_out[0] = a[0]; q_out[1] = a[1]; q_out[2] = a[2];
        return;
    }
    real_t bp[3] = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
    real_t d3 = dot3(ab, bp);
    real_t d4 = dot3(ac, bp);
    if (d3 >= R(0.0) && d4 <= d3) {
        q_out[0] = b[0]; q_out[1] = b[1]; q_out[2] = b[2];
        return;
    }
    real_t vc = d1 * d4 - d3 * d2;
    if (vc <= R(0.0) && d1 >= R(0.0) && d3 <= R(0.0)) {
        real_t den = d1 - d3;
        real_t v = (den > EPS_PIVOT) ? (d1 / den) : R(0.0);
        q_out[0] = a[0] + v * ab[0];
        q_out[1] = a[1] + v * ab[1];
        q_out[2] = a[2] + v * ab[2];
        return;
    }
    real_t cp[3] = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
    real_t d5 = dot3(ab, cp);
    real_t d6 = dot3(ac, cp);
    if (d6 >= R(0.0) && d5 <= d6) {
        q_out[0] = c[0]; q_out[1] = c[1]; q_out[2] = c[2];
        return;
    }
    real_t vb = d5 * d2 - d1 * d6;
    if (vb <= R(0.0) && d2 >= R(0.0) && d6 <= R(0.0)) {
        real_t den = d2 - d6;
        real_t w = (den > EPS_PIVOT) ? (d2 / den) : R(0.0);
        q_out[0] = a[0] + w * ac[0];
        q_out[1] = a[1] + w * ac[1];
        q_out[2] = a[2] + w * ac[2];
        return;
    }
    real_t va = d3 * d6 - d5 * d4;
    if (va <= R(0.0) && (d4 - d3) >= R(0.0) && (d5 - d6) >= R(0.0)) {
        real_t den = (d4 - d3) + (d5 - d6);
        real_t w = (den > EPS_PIVOT) ? ((d4 - d3) / den) : R(0.0);
        q_out[0] = b[0] + w * (c[0] - b[0]);
        q_out[1] = b[1] + w * (c[1] - b[1]);
        q_out[2] = b[2] + w * (c[2] - b[2]);
        return;
    }
    real_t sum = va + vb + vc;
    real_t inv = (sum > EPS_PIVOT) ? (R(1.0) / sum) : R(0.0);
    real_t v = vb * inv;
    real_t w = vc * inv;
    q_out[0] = a[0] + v * ab[0] + w * ac[0];
    q_out[1] = a[1] + v * ab[1] + w * ac[1];
    q_out[2] = a[2] + v * ab[2] + w * ac[2];
}

__device__ __forceinline__ void ccd_tri_dist_at_t(
    const real_t x0[3], const real_t d[3], real_t t,
    const real_t a[3], const real_t b[3], const real_t c[3],
    real_t q_out[3], real_t diff_out[3], real_t& dist_out
) {
    real_t p[3] = {x0[0] + t * d[0], x0[1] + t * d[1], x0[2] + t * d[2]};
    ccd_closest_pt_tri(p, a, b, c, q_out);
    diff_out[0] = p[0] - q_out[0];
    diff_out[1] = p[1] - q_out[1];
    diff_out[2] = p[2] - q_out[2];
    dist_out = norm3(diff_out);
}

__device__ __noinline__ bool ccd_sphere_tri_core(
    const real_t x0[3], const real_t d[3], real_t d_len, real_t r_sph,
    const real_t a[3], const real_t b[3], const real_t c[3],
    real_t best_t, int has_hit, real_t& best_d0,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t r_pos = r_max(r_sph, R(0.0));
    // Face unit normal (fallback when center lands directly on triangle)
    real_t e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    real_t e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    real_t fn_raw[3];
    cross3(e1, e2, fn_raw);
    real_t fn[3];
    real_t d_neg[3] = {-d[0], -d[1], -d[2]};
    ccd_safe_dir3(fn_raw, d_neg, fn);
    if (d_len > EPS_SAFE && dot3(fn, d) > R(0.0)) {
        fn[0] = -fn[0]; fn[1] = -fn[1]; fn[2] = -fn[2];
    }

    // 1. Check t = 0 overlap
    real_t q0[3], diff0[3], dist0;
    ccd_tri_dist_at_t(x0, d, R(0.0), a, b, c, q0, diff0, dist0);
    if (dist0 <= r_pos) {
        if (has_hit == 0 || best_t > R(0.0) || dist0 < best_d0) {
            best_d0 = dist0;
            out_t = R(0.0);
            out_pt[0] = q0[0]; out_pt[1] = q0[1]; out_pt[2] = q0[2];
            ccd_safe_dir3(diff0, fn, out_n);
            return true;
        }
        return false;
    }

    if (d_len <= EPS_PIVOT || (has_hit != 0 && best_t <= R(0.0))) {
        return false;
    }

    // 2. Triangle AABB slab test on [0, best_t]
    real_t tmin_b[3] = {
        r_min(a[0], r_min(b[0], c[0])),
        r_min(a[1], r_min(b[1], c[1])),
        r_min(a[2], r_min(b[2], c[2]))
    };
    real_t tmax_b[3] = {
        r_max(a[0], r_max(b[0], c[0])),
        r_max(a[1], r_max(b[1], c[1])),
        r_max(a[2], r_max(b[2], c[2]))
    };
    real_t t_lo, t_hi;
    if (!ccd_slab_aabb(x0, d, tmin_b, tmax_b, r_pos + R(1e-5), R(0.0), best_t, t_lo, t_hi)) {
        return false;
    }

    real_t t = t_lo;
    real_t q[3], diff[3], dist;
    if (t > R(0.0)) {
        ccd_tri_dist_at_t(x0, d, t, a, b, c, q, diff, dist);
        if (dist <= r_pos) {
            out_t = t;
            out_pt[0] = q[0]; out_pt[1] = q[1]; out_pt[2] = q[2];
            ccd_safe_dir3(diff, fn, out_n);
            return true;
        }
    } else {
        q[0] = q0[0]; q[1] = q0[1]; q[2] = q0[2];
        diff[0] = diff0[0]; diff[1] = diff0[1]; diff[2] = diff0[2];
        dist = dist0;
    }

    // 3. Convex Newton conservative advancement (dist(x(t), tri) is globally convex!)
    real_t f = dist - r_pos;
    for (int it = 0; it < 128; ++it) {
        real_t n_cur[3];
        ccd_safe_dir3(diff, fn, n_cur);
        real_t dn = dot3(d, n_cur);
        if (dn >= R(0.0)) {
            return false;  // Convex early exit: moving away from triangle
        }
        real_t neg_dn = -dn;

        if (f <= CCD_HIT_EPS) {
            real_t dt_probe = r_max(R(1.05) * r_max(f, R(0.0)) / r_max(neg_dn, R(1e-3) * d_len),
                                    CCD_HIT_EPS / r_max(d_len, R(1.0)));
            real_t t_probe = r_min(t + dt_probe, t_hi);
            if (t_probe > t) {
                real_t qp[3], dp[3], dist_p;
                ccd_tri_dist_at_t(x0, d, t_probe, a, b, c, qp, dp, dist_p);
                if (dist_p - r_pos <= R(0.0)) {
                    real_t lo = t, hi = t_probe;
                    real_t q_hi[3] = {qp[0], qp[1], qp[2]};
                    real_t d_hi[3] = {dp[0], dp[1], dp[2]};
                    real_t dist_hi = dist_p;
                    for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                        if ((hi - lo) <= CCD_BISECT_TOL) break;
                        real_t mid = R(0.5) * (lo + hi);
                        real_t qm[3], dm[3], dist_m;
                        ccd_tri_dist_at_t(x0, d, mid, a, b, c, qm, dm, dist_m);
                        if (dist_m - r_pos <= R(0.0)) {
                            hi = mid;
                            q_hi[0] = qm[0]; q_hi[1] = qm[1]; q_hi[2] = qm[2];
                            d_hi[0] = dm[0]; d_hi[1] = dm[1]; d_hi[2] = dm[2];
                            dist_hi = dist_m;
                        } else {
                            lo = mid;
                        }
                    }
                    out_t = hi;
                    out_pt[0] = q_hi[0]; out_pt[1] = q_hi[1]; out_pt[2] = q_hi[2];
                    ccd_safe_dir3(d_hi, fn, out_n);
                    return true;
                }
            }
            out_t = t;
            out_pt[0] = q[0]; out_pt[1] = q[1]; out_pt[2] = q[2];
            out_n[0] = n_cur[0]; out_n[1] = n_cur[1]; out_n[2] = n_cur[2];
            return true;
        }

        real_t dt_step = R(0.999) * f / neg_dn;
        real_t t_next = t + dt_step;
        bool clamped = false;
        if (t_next >= t_hi) {
            t_next = t_hi;
            clamped = true;
        }
        real_t qn[3], diff_n[3], dist_n;
        ccd_tri_dist_at_t(x0, d, t_next, a, b, c, qn, diff_n, dist_n);
        real_t fn_val = dist_n - r_pos;
        if (fn_val <= R(0.0)) {
            real_t lo = t, hi = t_next;
            real_t q_hi[3] = {qn[0], qn[1], qn[2]};
            real_t d_hi[3] = {diff_n[0], diff_n[1], diff_n[2]};
            for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                if ((hi - lo) <= CCD_BISECT_TOL) break;
                real_t mid = R(0.5) * (lo + hi);
                real_t qm[3], dm[3], dist_m;
                ccd_tri_dist_at_t(x0, d, mid, a, b, c, qm, dm, dist_m);
                if (dist_m - r_pos <= R(0.0)) {
                    hi = mid;
                    q_hi[0] = qm[0]; q_hi[1] = qm[1]; q_hi[2] = qm[2];
                    d_hi[0] = dm[0]; d_hi[1] = dm[1]; d_hi[2] = dm[2];
                } else {
                    lo = mid;
                }
            }
            out_t = hi;
            out_pt[0] = q_hi[0]; out_pt[1] = q_hi[1]; out_pt[2] = q_hi[2];
            ccd_safe_dir3(d_hi, fn, out_n);
            return true;
        }
        if (clamped) break;
        t = t_next;
        q[0] = qn[0]; q[1] = qn[1]; q[2] = qn[2];
        diff[0] = diff_n[0]; diff[1] = diff_n[1]; diff[2] = diff_n[2];
        dist = dist_n;
        f = fn_val;
    }
    return false;
}

__device__ __noinline__ bool ccd_sphere_bvh_core(
    const real_t x0[3], const real_t x1[3], real_t r_sph,
    const int4* __restrict__ nodes,
    const int4* __restrict__ tris,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    out_t = R(1.0);
    out_pt[0] = R(0.0); out_pt[1] = R(0.0); out_pt[2] = R(0.0);
    out_n[0]  = R(0.0); out_n[1]  = R(0.0); out_n[2]  = R(0.0);
    if (nodes == nullptr || tris == nullptr) return false;
    if (!r_isfinite(x0[0]) || !r_isfinite(x0[1]) || !r_isfinite(x0[2]) ||
        !r_isfinite(x1[0]) || !r_isfinite(x1[1]) || !r_isfinite(x1[2])) {
        return false;
    }

    real_t d[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
    real_t d_len = norm3(d);
    real_t pad = r_max(r_sph, R(0.0)) + R(1e-5);

    real_t best_t = R(1.0);
    real_t best_d0 = R(1e30);
    int has_hit = 0;

    // Test root node AABB
    {
        const int4 r0 = nodes[0];
        const int4 r1 = nodes[1];
        real_t rbmin[3] = {(real_t)__int_as_float(r0.x), (real_t)__int_as_float(r0.y), (real_t)__int_as_float(r0.z)};
        real_t rbmax[3] = {(real_t)__int_as_float(r1.x), (real_t)__int_as_float(r1.y), (real_t)__int_as_float(r1.z)};
        real_t te, tx;
        if (!ccd_slab_aabb(x0, d, rbmin, rbmax, pad, R(0.0), best_t, te, tx)) {
            return false;
        }
    }

    int stack_node[64];
    real_t stack_t[64];
    int sp = 0;
    int curr = 0;

    while (true) {
        const int4 n0 = nodes[curr * 2 + 0];
        const int4 n1 = nodes[curr * 2 + 1];
        const int left_or_start = n0.w;
        const int right_or_neg_cnt = n1.w;

        if (right_or_neg_cnt < 0) {
            const int tri_start = left_or_start;
            const int tri_end = tri_start - right_or_neg_cnt;
            for (int ti = tri_start; ti < tri_end; ++ti) {
                const int4 t0 = tris[ti * 3 + 0];
                const int4 t1 = tris[ti * 3 + 1];
                const int4 t2 = tris[ti * 3 + 2];
                const real_t a[3] = {(real_t)__int_as_float(t0.x), (real_t)__int_as_float(t0.y), (real_t)__int_as_float(t0.z)};
                const real_t b[3] = {a[0] + (real_t)__int_as_float(t1.x), a[1] + (real_t)__int_as_float(t1.y), a[2] + (real_t)__int_as_float(t1.z)};
                const real_t c[3] = {a[0] + (real_t)__int_as_float(t2.x), a[1] + (real_t)__int_as_float(t2.y), a[2] + (real_t)__int_as_float(t2.z)};
                real_t cand_t, cand_pt[3], cand_n[3];
                if (ccd_sphere_tri_core(x0, d, d_len, r_sph, a, b, c, best_t, has_hit, best_d0, cand_t, cand_pt, cand_n)) {
                    if (has_hit == 0 || cand_t <= best_t) {
                        best_t = cand_t;
                        has_hit = 1;
                        out_t = cand_t;
                        out_pt[0] = cand_pt[0]; out_pt[1] = cand_pt[1]; out_pt[2] = cand_pt[2];
                        out_n[0]  = cand_n[0];  out_n[1]  = cand_n[1];  out_n[2]  = cand_n[2];
                    }
                }
            }
        } else {
            const int lc = left_or_start;
            const int rc = right_or_neg_cnt;
            const int4 l0 = nodes[lc * 2 + 0];
            const int4 l1 = nodes[lc * 2 + 1];
            const int4 r0 = nodes[rc * 2 + 0];
            const int4 r1 = nodes[rc * 2 + 1];
            real_t lbmin[3] = {(real_t)__int_as_float(l0.x), (real_t)__int_as_float(l0.y), (real_t)__int_as_float(l0.z)};
            real_t lbmax[3] = {(real_t)__int_as_float(l1.x), (real_t)__int_as_float(l1.y), (real_t)__int_as_float(l1.z)};
            real_t rbmin[3] = {(real_t)__int_as_float(r0.x), (real_t)__int_as_float(r0.y), (real_t)__int_as_float(r0.z)};
            real_t rbmax[3] = {(real_t)__int_as_float(r1.x), (real_t)__int_as_float(r1.y), (real_t)__int_as_float(r1.z)};
            real_t tl_e = R(0.0), tl_x = R(0.0), tr_e = R(0.0), tr_x = R(0.0);
            const bool hl = ccd_slab_aabb(x0, d, lbmin, lbmax, pad, R(0.0), best_t, tl_e, tl_x);
            const bool hr = ccd_slab_aabb(x0, d, rbmin, rbmax, pad, R(0.0), best_t, tr_e, tr_x);
            if (hl && hr) {
                if (tl_e <= tr_e) {
                    if (sp < 64) { stack_node[sp] = rc; stack_t[sp] = tr_e; ++sp; }
                    curr = lc;
                } else {
                    if (sp < 64) { stack_node[sp] = lc; stack_t[sp] = tl_e; ++sp; }
                    curr = rc;
                }
                continue;
            } else if (hl) {
                curr = lc;
                continue;
            } else if (hr) {
                curr = rc;
                continue;
            }
        }

        bool popped = false;
        while (sp > 0) {
            --sp;
            if (stack_t[sp] <= best_t) {
                curr = stack_node[sp];
                popped = true;
                break;
            }
        }
        if (!popped) break;
    }
    return (has_hit != 0);
}
"""


_CCD_CORE_KERNELS = r"""
extern "C" __global__ void ccd_sphere_pair_kernel(
    int n,
    const real_t* __restrict__ a0_buf,
    const real_t* __restrict__ a1_buf,
    const real_t* __restrict__ ra_buf, real_t ra_scalar,
    const real_t* __restrict__ b0_buf,
    const real_t* __restrict__ b1_buf,
    const real_t* __restrict__ rb_buf, real_t rb_scalar,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t a0[3] = {a0_buf[idx * 3 + 0], a0_buf[idx * 3 + 1], a0_buf[idx * 3 + 2]};
    real_t a1[3] = {a1_buf[idx * 3 + 0], a1_buf[idx * 3 + 1], a1_buf[idx * 3 + 2]};
    real_t b0[3] = {b0_buf[idx * 3 + 0], b0_buf[idx * 3 + 1], b0_buf[idx * 3 + 2]};
    real_t b1[3] = {b1_buf[idx * 3 + 0], b1_buf[idx * 3 + 1], b1_buf[idx * 3 + 2]};
    real_t ra = (ra_buf != nullptr) ? ra_buf[idx] : ra_scalar;
    real_t rb = (rb_buf != nullptr) ? rb_buf[idx] : rb_scalar;
    real_t va[3] = {a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]};
    real_t vb[3] = {b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]};
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_sphere_pair_core(a0, va, ra, b0, vb, rb, R(1.0), t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_sphere_box_kernel(
    int n, int max_steps, int q_wxyz,
    const real_t* __restrict__ s0_buf,
    const real_t* __restrict__ s1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const real_t* __restrict__ bx0_buf,
    const real_t* __restrict__ bq0_buf,
    const real_t* __restrict__ bx1_buf,
    const real_t* __restrict__ bq1_buf,
    const real_t* __restrict__ h_buf, real_t hx_s, real_t hy_s, real_t hz_s,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t s0[3] = {s0_buf[idx * 3 + 0], s0_buf[idx * 3 + 1], s0_buf[idx * 3 + 2]};
    real_t s1[3] = {s1_buf[idx * 3 + 0], s1_buf[idx * 3 + 1], s1_buf[idx * 3 + 2]};
    real_t r_sph = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t bx0[3] = {bx0_buf[idx * 3 + 0], bx0_buf[idx * 3 + 1], bx0_buf[idx * 3 + 2]};
    real_t bq0[4] = {bq0_buf[idx * 4 + 0], bq0_buf[idx * 4 + 1], bq0_buf[idx * 4 + 2], bq0_buf[idx * 4 + 3]};
    real_t bx1[3] = {bx1_buf[idx * 3 + 0], bx1_buf[idx * 3 + 1], bx1_buf[idx * 3 + 2]};
    real_t bq1[4] = {bq1_buf[idx * 4 + 0], bq1_buf[idx * 4 + 1], bq1_buf[idx * 4 + 2], bq1_buf[idx * 4 + 3]};
    real_t h_ext[3] = {
        (h_buf != nullptr) ? h_buf[idx * 3 + 0] : hx_s,
        (h_buf != nullptr) ? h_buf[idx * 3 + 1] : hy_s,
        (h_buf != nullptr) ? h_buf[idx * 3 + 2] : hz_s
    };
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_sphere_box_core(s0, s1, r_sph, bx0, bq0, bx1, bq1, h_ext, q_wxyz, max_steps, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_sphere_mesh_kernel(
    int n,
    const real_t* __restrict__ x0_buf,
    const real_t* __restrict__ x1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t x0[3] = {x0_buf[idx * 3 + 0], x0_buf[idx * 3 + 1], x0_buf[idx * 3 + 2]};
    real_t x1[3] = {x1_buf[idx * 3 + 0], x1_buf[idx * 3 + 1], x1_buf[idx * 3 + 2]};
    real_t r_sph = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t t_hit = R(1.0), pt[3], nrm[3];
    bool hit = ccd_sphere_bvh_core(x0, x1, r_sph, bvh_nodes, bvh_tris, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}
"""


_SDF_CCD_HELPERS_CUH = r"""
struct CcdSdfHit {
    real_t t;
    real_t point[3];
    real_t normal[3];
    int hit;
};

__device__ __forceinline__ CcdSdfHit ccd_sdf_miss() {
    CcdSdfHit out;
    out.t = R(1.0);
    out.point[0] = R(0.0); out.point[1] = R(0.0); out.point[2] = R(0.0);
    out.normal[0] = R(0.0); out.normal[1] = R(0.0); out.normal[2] = R(0.0);
    out.hit = 0;
    return out;
}

template <typename EvalFn>
__device__ __noinline__ CcdSdfHit ccd_trace_sdf_callable(
    EvalFn eval_fn,
    const real_t x0[3], const real_t d[3], real_t d_len, real_t r_sph,
    real_t t_lo, real_t t_hi,
    int max_steps,
    real_t step_scale,
    real_t max_step_m,
    int is_convex_exact,
    int is_exact_sdf,
    const real_t* __restrict__ sb
) {
    CcdSdfHit out = ccd_sdf_miss();
    if (t_lo > t_hi) return out;

    real_t t = t_lo;
    SdfHit h = eval_fn(x0[0] + t * d[0], x0[1] + t * d[1], x0[2] + t * d[2], sb);
    real_t f = h.phi - r_sph;
    if (f <= R(0.0)) {
        out.t = t;
        out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
        out.point[0] = (x0[0] + t * d[0]) - h.phi * h.normal[0];
        out.point[1] = (x0[1] + t * d[1]) - h.phi * h.normal[1];
        out.point[2] = (x0[2] + t * d[2]) - h.phi * h.normal[2];
        out.hit = 1;
        return out;
    }

    if (d_len <= EPS_PIVOT || t_lo >= t_hi) {
        return out;
    }

    real_t omega = (is_exact_sdf != 0 && is_convex_exact == 0) ? R(1.5) : R(1.0);
    int steps = (max_steps > 0) ? max_steps : 256;

    for (int it = 0; it < steps; ++it) {
        real_t dn = dot3(d, h.normal);
        if (is_convex_exact != 0 && dn >= R(0.0)) {
            return out;  // Globally convex exact SDF moving away -> guaranteed miss
        }

        if (f <= CCD_HIT_EPS) {
            real_t denom = (is_convex_exact != 0 && dn < -EPS_PIVOT) ? (-dn) : d_len;
            real_t dt_probe = r_max(R(1.05) * r_max(f, R(0.0)) / r_max(denom, EPS_PIVOT),
                                    CCD_HIT_EPS / r_max(d_len, R(1.0)));
            real_t t_probe = r_min(t + dt_probe, t_hi);
            if (t_probe > t) {
                SdfHit hp = eval_fn(x0[0] + t_probe * d[0], x0[1] + t_probe * d[1], x0[2] + t_probe * d[2], sb);
                if (hp.phi - r_sph <= R(0.0)) {
                    real_t lo = t, hi = t_probe;
                    SdfHit h_hi = hp;
                    for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                        if ((hi - lo) <= CCD_BISECT_TOL) break;
                        real_t mid = R(0.5) * (lo + hi);
                        SdfHit hm = eval_fn(x0[0] + mid * d[0], x0[1] + mid * d[1], x0[2] + mid * d[2], sb);
                        if (hm.phi - r_sph <= R(0.0)) {
                            hi = mid; h_hi = hm;
                        } else {
                            lo = mid;
                        }
                    }
                    out.t = hi;
                    out.normal[0] = h_hi.normal[0]; out.normal[1] = h_hi.normal[1]; out.normal[2] = h_hi.normal[2];
                    out.point[0] = (x0[0] + hi * d[0]) - h_hi.phi * h_hi.normal[0];
                    out.point[1] = (x0[1] + hi * d[1]) - h_hi.phi * h_hi.normal[1];
                    out.point[2] = (x0[2] + hi * d[2]) - h_hi.phi * h_hi.normal[2];
                    out.hit = 1;
                    return out;
                }
            }
            if (t > R(0.0) || dn <= R(0.0)) {
                out.t = t;
                out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
                out.point[0] = (x0[0] + t * d[0]) - h.phi * h.normal[0];
                out.point[1] = (x0[1] + t * d[1]) - h.phi * h.normal[1];
                out.point[2] = (x0[2] + t * d[2]) - h.phi * h.normal[2];
                out.hit = 1;
                return out;
            }
            // If f <= CCD_HIT_EPS right at t == 0 and moving away (dn > 0), step past probe
            t = t_probe;
            h = eval_fn(x0[0] + t * d[0], x0[1] + t * d[1], x0[2] + t * d[2], sb);
            f = h.phi - r_sph;
            if (t >= t_hi) break;
            continue;
        }

        real_t safe_ds;
        if (is_convex_exact != 0) {
            safe_ds = R(0.995) * f * d_len / r_max(-dn, EPS_PIVOT);
        } else {
            safe_ds = step_scale * f;
        }
        real_t cand_ds = (omega > R(1.0)) ? (omega * safe_ds) : safe_ds;
        bool overrelaxed = (omega > R(1.0));
        if (cand_ds > max_step_m) {
            cand_ds = max_step_m;
            overrelaxed = false;
        }

        real_t dt_step = cand_ds / d_len;
        real_t t_next = t + dt_step;
        bool clamped = false;
        if (t_next >= t_hi) {
            t_next = t_hi;
            dt_step = t_next - t;
            cand_ds = dt_step * d_len;
            clamped = true;
            overrelaxed = false;
        }
        if (dt_step <= R(0.0)) break;

        SdfHit h_next = eval_fn(x0[0] + t_next * d[0], x0[1] + t_next * d[1], x0[2] + t_next * d[2], sb);
        real_t f_next = h_next.phi - r_sph;

        if (overrelaxed && (f_next <= R(0.0) || (f + f_next) < R(1.001) * cand_ds)) {
            omega = R(1.0);
            real_t safe_dt = r_min(safe_ds, max_step_m) / d_len;
            t_next = t + safe_dt;
            clamped = false;
            if (t_next >= t_hi) {
                t_next = t_hi;
                clamped = true;
            }
            h_next = eval_fn(x0[0] + t_next * d[0], x0[1] + t_next * d[1], x0[2] + t_next * d[2], sb);
            f_next = h_next.phi - r_sph;
        }

        if (f_next <= R(0.0)) {
            real_t lo = t, hi = t_next;
            SdfHit h_hi = h_next;
            for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                if ((hi - lo) <= CCD_BISECT_TOL) break;
                real_t mid = R(0.5) * (lo + hi);
                SdfHit hm = eval_fn(x0[0] + mid * d[0], x0[1] + mid * d[1], x0[2] + mid * d[2], sb);
                if (hm.phi - r_sph <= R(0.0)) {
                    hi = mid; h_hi = hm;
                } else {
                    lo = mid;
                }
            }
            out.t = hi;
            out.normal[0] = h_hi.normal[0]; out.normal[1] = h_hi.normal[1]; out.normal[2] = h_hi.normal[2];
            out.point[0] = (x0[0] + hi * d[0]) - h_hi.phi * h_hi.normal[0];
            out.point[1] = (x0[1] + hi * d[1]) - h_hi.phi * h_hi.normal[1];
            out.point[2] = (x0[2] + hi * d[2]) - h_hi.phi * h_hi.normal[2];
            out.hit = 1;
            return out;
        }

        t = t_next;
        h = h_next;
        f = f_next;
        if (clamped) break;
    }
    return out;
}

__device__ __forceinline__ CcdSdfHit ccd_sdf_sphere_prim(
    const real_t x0[3], const real_t d[3], real_t r_sph, real_t t_max,
    real_t cx, real_t cy, real_t cz, real_t rad, int mat_id, bool interior
) {
    CcdSdfHit out = ccd_sdf_miss();
    SdfHit h0 = sdf_sphere(x0[0], x0[1], x0[2], cx, cy, cz, rad, mat_id, interior);
    if (h0.phi - r_sph <= R(0.0)) {
        out.t = R(0.0);
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.point[0] = x0[0] - h0.phi * h0.normal[0];
        out.point[1] = x0[1] - h0.phi * h0.normal[1];
        out.point[2] = x0[2] - h0.phi * h0.normal[2];
        out.hit = 1;
        return out;
    }
    if (!interior) {
        real_t b0[3] = {cx, cy, cz};
        real_t vb[3] = {R(0.0), R(0.0), R(0.0)};
        real_t t_hit, pt[3], nrm[3];
        if (ccd_sphere_pair_core(x0, d, r_sph, b0, vb, rad, t_max, t_hit, pt, nrm)) {
            SdfHit hh = sdf_sphere(x0[0] + t_hit * d[0], x0[1] + t_hit * d[1], x0[2] + t_hit * d[2], cx, cy, cz, rad, mat_id, false);
            out.t = t_hit;
            out.normal[0] = hh.normal[0]; out.normal[1] = hh.normal[1]; out.normal[2] = hh.normal[2];
            out.point[0] = (x0[0] + t_hit * d[0]) - hh.phi * hh.normal[0];
            out.point[1] = (x0[1] + t_hit * d[1]) - hh.phi * hh.normal[1];
            out.point[2] = (x0[2] + t_hit * d[2]) - hh.phi * hh.normal[2];
            out.hit = 1;
        }
        return out;
    }
    // Interior cavity: |x(t) - c| >= rad - r_sph
    real_t r_eff = rad - r_sph;
    if (r_eff <= R(0.0)) {
        out.t = R(0.0);
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.point[0] = x0[0] - h0.phi * h0.normal[0];
        out.point[1] = x0[1] - h0.phi * h0.normal[1];
        out.point[2] = x0[2] - h0.phi * h0.normal[2];
        out.hit = 1;
        return out;
    }
    real_t p[3] = {x0[0] - cx, x0[1] - cy, x0[2] - cz};
    real_t A = dot3(d, d);
    if (A <= EPS_PIVOT) return out;
    real_t B = dot3(p, d);
    real_t C = dot3(p, p) - r_eff * r_eff;
    real_t disc = B * B - A * C;
    if (disc < R(0.0)) return out;
    real_t sq = r_sqrt(disc);
    real_t t_hit = (B >= R(0.0)) ? ((-C) / (B + sq)) : ((-B + sq) / A);
    if (t_hit >= R(0.0) && t_hit <= t_max) {
        SdfHit hh = sdf_sphere(x0[0] + t_hit * d[0], x0[1] + t_hit * d[1], x0[2] + t_hit * d[2], cx, cy, cz, rad, mat_id, true);
        out.t = t_hit;
        out.normal[0] = hh.normal[0]; out.normal[1] = hh.normal[1]; out.normal[2] = hh.normal[2];
        out.point[0] = (x0[0] + t_hit * d[0]) - hh.phi * hh.normal[0];
        out.point[1] = (x0[1] + t_hit * d[1]) - hh.phi * hh.normal[1];
        out.point[2] = (x0[2] + t_hit * d[2]) - hh.phi * hh.normal[2];
        out.hit = 1;
    }
    return out;
}

__device__ __forceinline__ CcdSdfHit ccd_sdf_flat_hfield_prim(
    const real_t x0[3], const real_t d[3], real_t r_sph, real_t t_max,
    real_t sx, real_t sy, real_t z_off, int mat_id
) {
    CcdSdfHit out = ccd_sdf_miss();
    SdfHit h0 = sdf_heightfield(x0[0], x0[1], x0[2], sx, sy, R(0.0), R(0.0), R(0.0), z_off, mat_id);
    real_t f0 = h0.phi - r_sph;
    if (f0 <= R(0.0)) {
        out.t = R(0.0);
        out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
        out.point[0] = x0[0] - h0.phi * h0.normal[0];
        out.point[1] = x0[1] - h0.phi * h0.normal[1];
        out.point[2] = x0[2] - h0.phi * h0.normal[2];
        out.hit = 1;
        return out;
    }
    real_t vn = dot3(d, h0.normal);
    if (vn < -EPS_PIVOT) {
        real_t t_hit = f0 / (-vn);
        if (t_hit >= R(0.0) && t_hit <= t_max) {
            out.t = t_hit;
            out.normal[0] = h0.normal[0]; out.normal[1] = h0.normal[1]; out.normal[2] = h0.normal[2];
            out.point[0] = (x0[0] + t_hit * d[0]) - r_sph * h0.normal[0];
            out.point[1] = (x0[1] + t_hit * d[1]) - r_sph * h0.normal[1];
            out.point[2] = (x0[2] + t_hit * d[2]) - r_sph * h0.normal[2];
            out.hit = 1;
        }
    }
    return out;
}

struct CcdEvalBox {
    real_t cx, cy, cz, bx, by, bz;
    int mat_id;
    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, const real_t*) const {
        return sdf_box(px, py, pz, cx, cy, cz, bx, by, bz, mat_id);
    }
};

struct CcdEvalCapsule {
    real_t ax, ay, az, abx, aby, abz, ab_len2, seg_len, tx, ty, tz, rad;
    int mat_id;
    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, const real_t*) const {
        return sdf_capsule(px, py, pz, ax, ay, az, abx, aby, abz, ab_len2, seg_len, tx, ty, tz, rad, mat_id);
    }
};

struct CcdEvalCylinder {
    real_t cx, cy, cz, axx, axy, axz, rad, half_h;
    int mat_id;
    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, const real_t*) const {
        return sdf_cylinder(px, py, pz, cx, cy, cz, axx, axy, axz, rad, half_h, mat_id);
    }
};

struct CcdEvalHeightField {
    real_t sx, sy, amp, kx, ky, z_off;
    int mat_id;
    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, const real_t*) const {
        return sdf_heightfield(px, py, pz, sx, sy, amp, kx, ky, z_off, mat_id);
    }
};
"""


def _emit_sdf_ccd_world(world: ComposableSDFWorld) -> tuple[str, list[float]]:
    """Compile a ``ComposableSDFWorld`` into exact per-primitive + Lipschitz-safe CUDA CCD solver."""
    cg = _SdfCodegen()
    world_query_fn, _ = cg.emit(world)

    flat = _flatten_union(world.primitives)
    sub_structs: list[str] = []
    trace_lines: list[str] = [
        '    CcdSdfHit best = ccd_sdf_miss();',
        '    if (!r_isfinite(x0[0]) || !r_isfinite(x0[1]) || !r_isfinite(x0[2]) ||',
        '        !r_isfinite(x1[0]) || !r_isfinite(x1[1]) || !r_isfinite(x1[2])) return best;',
        '    SdfHit h0 = sdf_world_query(x0[0], x0[1], x0[2], sb);',
        '    if (h0.phi - r_sph <= R(0.0)) {',
        '        best.t = R(0.0);',
        '        best.normal[0] = h0.normal[0]; best.normal[1] = h0.normal[1]; best.normal[2] = h0.normal[2];',
        '        best.point[0] = x0[0] - h0.phi * h0.normal[0];',
        '        best.point[1] = x0[1] - h0.phi * h0.normal[1];',
        '        best.point[2] = x0[2] - h0.phi * h0.normal[2];',
        '        best.hit = 1;',
        '        return best;',
        '    }',
        '    real_t d[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};',
        '    real_t d_len = norm3(d);',
        '    if (d_len <= EPS_PIVOT) return best;',
    ]

    def _merge_hit(var: str) -> None:
        trace_lines.append(
            f'    if ({var}.hit != 0 && (best.hit == 0 || {var}.t < best.t)) {{ best = {var}; }}'
        )

    for k, prim in enumerate(flat):
        v = f'ch_{k}'
        if isinstance(prim, SphereSDF):
            c = prim.center.detach().cpu().tolist()
            off = cg._alloc([c[0], c[1], c[2], prim.radius_m])
            intr = 'true' if prim.interior else 'false'
            trace_lines.append(
                f'    CcdSdfHit {v} = ccd_sdf_sphere_prim(x0, d, r_sph, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], {int(prim.mat_id)}, {intr});'
            )
            _merge_hit(v)
        elif isinstance(prim, HeightFieldSDF) and prim.wave_amp_m == 0.0:
            off = cg._alloc([prim.slope_x, prim.slope_y, prim.z_offset_m])
            trace_lines.append(
                f'    CcdSdfHit {v} = ccd_sdf_flat_hfield_prim(x0, d, r_sph, best.t, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], {int(prim.mat_id)});'
            )
            _merge_hit(v)
        elif isinstance(prim, BoxObstacleSDF):
            c = prim.center.detach().cpu().tolist()
            b = prim.half_extents.detach().cpu().tolist()
            off = cg._alloc([c[0], c[1], c[2], b[0], b[1], b[2]])
            trace_lines.extend([
                f'    real_t bmin_{k}[3] = {{sb[{off}] - sb[{off+3}], sb[{off+1}] - sb[{off+4}], sb[{off+2}] - sb[{off+5}]}};',
                f'    real_t bmax_{k}[3] = {{sb[{off}] + sb[{off+3}], sb[{off+1}] + sb[{off+4}], sb[{off+2}] + sb[{off+5}]}};',
                f'    real_t tlo_{k}, thi_{k};',
                f'    if (ccd_slab_aabb(x0, d, bmin_{k}, bmax_{k}, r_max(r_sph, R(0.0)) + R(1e-5), R(0.0), best.t, tlo_{k}, thi_{k})) {{',
                f'        CcdEvalBox ev_{k}{{sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)}}};',
                f'        CcdSdfHit {v} = ccd_trace_sdf_callable(ev_{k}, x0, d, d_len, r_sph, tlo_{k}, thi_{k}, max_steps, R(0.995), R(1e9), 1, 1, sb);',
                f'        if ({v}.hit != 0 && (best.hit == 0 || {v}.t < best.t)) {{ best = {v}; }}',
                '    }',
            ])
        elif isinstance(prim, CapsuleSDF):
            a = prim.a.detach().cpu().tolist()
            ab = prim.ab.detach().cpu().tolist()
            td = prim.tan_dir.detach().cpu().tolist()
            off = cg._alloc([
                a[0], a[1], a[2], ab[0], ab[1], ab[2],
                prim.ab_len2, prim.seg_len, td[0], td[1], td[2], prim.radius_m,
            ])
            bmin_v = [min(a[i], a[i] + ab[i]) - prim.radius_m for i in range(3)]
            bmax_v = [max(a[i], a[i] + ab[i]) + prim.radius_m for i in range(3)]
            boff = cg._alloc([*bmin_v, *bmax_v])
            trace_lines.extend([
                f'    real_t bmin_{k}[3] = {{sb[{boff}], sb[{boff+1}], sb[{boff+2}]}};',
                f'    real_t bmax_{k}[3] = {{sb[{boff+3}], sb[{boff+4}], sb[{boff+5}]}};',
                f'    real_t tlo_{k}, thi_{k};',
                f'    if (ccd_slab_aabb(x0, d, bmin_{k}, bmax_{k}, r_max(r_sph, R(0.0)) + R(1e-5), R(0.0), best.t, tlo_{k}, thi_{k})) {{',
                f'        CcdEvalCapsule ev_{k}{{sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], sb[{off+8}], sb[{off+9}], sb[{off+10}], sb[{off+11}], {int(prim.mat_id)}}};',
                f'        CcdSdfHit {v} = ccd_trace_sdf_callable(ev_{k}, x0, d, d_len, r_sph, tlo_{k}, thi_{k}, max_steps, R(0.995), R(1e9), 1, 1, sb);',
                f'        if ({v}.hit != 0 && (best.hit == 0 || {v}.t < best.t)) {{ best = {v}; }}',
                '    }',
            ])
        elif isinstance(prim, CylinderSDF):
            c = prim.center.detach().cpu().tolist()
            ax = prim.axis.detach().cpu().tolist()
            off = cg._alloc([c[0], c[1], c[2], ax[0], ax[1], ax[2], prim.radius_m, prim.half_height_m])
            r_bound = math.hypot(prim.radius_m, prim.half_height_m)
            boff = cg._alloc([c[0] - r_bound, c[1] - r_bound, c[2] - r_bound, c[0] + r_bound, c[1] + r_bound, c[2] + r_bound])
            trace_lines.extend([
                f'    real_t bmin_{k}[3] = {{sb[{boff}], sb[{boff+1}], sb[{boff+2}]}};',
                f'    real_t bmax_{k}[3] = {{sb[{boff+3}], sb[{boff+4}], sb[{boff+5}]}};',
                f'    real_t tlo_{k}, thi_{k};',
                f'    if (ccd_slab_aabb(x0, d, bmin_{k}, bmax_{k}, r_max(r_sph, R(0.0)) + R(1e-5), R(0.0), best.t, tlo_{k}, thi_{k})) {{',
                f'        CcdEvalCylinder ev_{k}{{sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], {int(prim.mat_id)}}};',
                f'        CcdSdfHit {v} = ccd_trace_sdf_callable(ev_{k}, x0, d, d_len, r_sph, tlo_{k}, thi_{k}, max_steps, R(0.995), R(1e9), 1, 1, sb);',
                f'        if ({v}.hit != 0 && (best.hit == 0 || {v}.t < best.t)) {{ best = {v}; }}',
                '    }',
            ])
        elif isinstance(prim, HeightFieldSDF):
            off = cg._alloc([
                prim.slope_x, prim.slope_y, prim.wave_amp_m,
                prim.wave_kx, prim.wave_ky, prim.z_offset_m,
            ])
            _, sc, ms, lip_b = _analyze_sdf_ccd_prim(prim)
            trace_lines.extend([
                f'    CcdEvalHeightField ev_{k}{{sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)}}};',
                f'    CcdSdfHit {v} = ccd_trace_sdf_callable(ev_{k}, x0, d, d_len, r_sph, R(0.0), best.t, max_steps, R({sc:.17g}), R({ms:.17g}), 0, 0, sb);',
            ])
            _merge_hit(v)
        elif isinstance(prim, GridHeightFieldSDF):
            if len(flat) == 1:
                sub_body = '        return sdf_world_query(px, py, pz, sb);'
            else:
                sub_lines: list[str] = []
                res_var = cg._emit_prim(prim, sub_lines)
                sub_lines.append(f'        return {res_var};')
                sub_body = '\n'.join('    ' + ln for ln in sub_lines)
            sub_structs.append(
                f'struct CcdSdfSubEval_{k} {{\n'
                f'    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, '
                f'const real_t* __restrict__ sb) const {{\n'
                f'{sub_body}\n'
                f'    }}\n}};'
            )
            _, sc, ms, lip_b = _analyze_sdf_ccd_prim(prim)
            h_min = float(prim.heights.min().item())
            h_max = float(prim.heights.max().item())
            bic_pad = 0.25 * max(h_max - h_min, 0.0) if prim.interpolation == 'bicubic' else 0.0
            z_env_top = prim.z_offset + h_max + bic_pad + 1e-4
            zoff_lip = cg._alloc([z_env_top, lip_b])
            trace_lines.extend([
                f'    real_t z_hi_{k} = sb[{zoff_lip}] + r_max(r_sph, R(0.0)) * sb[{zoff_lip + 1}];',
                f'    real_t t_lo_{k} = R(0.0), t_hi_{k} = best.t;',
                f'    bool skip_{k} = false;',
                f'    if (x0[2] > z_hi_{k}) {{',
                f'        if (d[2] >= R(0.0)) {{ skip_{k} = true; }}',
                f'        else {{',
                f'            real_t t_ent_{k} = (z_hi_{k} - x0[2]) / d[2];',
                f'            if (t_ent_{k} > t_hi_{k}) skip_{k} = true;',
                f'            else t_lo_{k} = r_max(R(0.0), t_ent_{k});',
                f'        }}',
                f'    }}',
                f'    if (!skip_{k}) {{',
                f'        CcdSdfHit {v} = ccd_trace_sdf_callable(CcdSdfSubEval_{k}(), x0, d, d_len, r_sph, t_lo_{k}, t_hi_{k}, max_steps, R({sc:.17g}), R({ms:.17g}), 0, 0, sb);',
                f'        if ({v}.hit != 0 && (best.hit == 0 || {v}.t < best.t)) {{ best = {v}; }}',
                f'    }}',
            ])
        else:
            if len(flat) == 1:
                sub_body = '        return sdf_world_query(px, py, pz, sb);'
            else:
                sub_lines = []
                res_var = cg._emit_prim(prim, sub_lines)
                sub_lines.append(f'        return {res_var};')
                sub_body = '\n'.join('    ' + ln for ln in sub_lines)
            sub_structs.append(
                f'struct CcdSdfSubEval_{k} {{\n'
                f'    __device__ __forceinline__ SdfHit operator()(real_t px, real_t py, real_t pz, '
                f'const real_t* __restrict__ sb) const {{\n'
                f'{sub_body}\n'
                f'    }}\n}};'
            )
            is_ex, sc, ms, _ = _analyze_sdf_ccd_prim(prim)
            trace_lines.append(
                f'    CcdSdfHit {v} = ccd_trace_sdf_callable(CcdSdfSubEval_{k}(), x0, d, d_len, r_sph, '
                f'R(0.0), best.t, max_steps, R({sc:.17g}), R({ms:.17g}), 0, {1 if is_ex else 0}, sb);'
            )
            _merge_hit(v)

    trace_lines.append('    return best;')
    trace_fn = (
        '\n'.join(sub_structs)
        + '\n__device__ __noinline__ CcdSdfHit ccd_sdf_world_trace(\n'
        + '    const real_t x0[3], const real_t x1[3], real_t r_sph, int max_steps,\n'
        + '    const real_t* __restrict__ sb\n'
        + ') {\n'
        + '\n'.join(trace_lines)
        + '\n}\n'
    )
    return world_query_fn + '\n' + trace_fn, (cg.buf if cg.buf else [0.0])


def _generate_core_source(*, use_fp64: bool) -> str:
    return (
        f'#define FG_USE_FP64 {1 if use_fp64 else 0}\n'
        + _load_common_cuh()
        + '\n'
        + _CCD_CORE_DEVICE_CUH
        + '\n'
        + _CCD_CORE_KERNELS
    )


def _generate_sdf_ccd_source(*, use_fp64: bool, sdf_ccd_code: str) -> str:
    return (
        f'#define FG_USE_FP64 {1 if use_fp64 else 0}\n'
        + _load_common_cuh()
        + '\n'
        + _CCD_CORE_DEVICE_CUH
        + '\n'
        + _SDF_CCD_HELPERS_CUH
        + '\n'
        + sdf_ccd_code
        + """
extern "C" __global__ void ccd_sphere_sdf_kernel(
    int n, int max_steps,
    const real_t* __restrict__ x0_buf,
    const real_t* __restrict__ x1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const real_t* __restrict__ sdf_buf,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t x0[3] = {x0_buf[idx * 3 + 0], x0_buf[idx * 3 + 1], x0_buf[idx * 3 + 2]};
    real_t x1[3] = {x1_buf[idx * 3 + 0], x1_buf[idx * 3 + 1], x1_buf[idx * 3 + 2]};
    real_t r_sph = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    CcdSdfHit res = ccd_sdf_world_trace(x0, x1, r_sph, max_steps, sdf_buf);
    out_hit[idx] = (res.hit != 0) ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = res.t;
    out_pt[idx * 3 + 0] = res.point[0]; out_pt[idx * 3 + 1] = res.point[1]; out_pt[idx * 3 + 2] = res.point[2];
    out_n[idx * 3 + 0]  = res.normal[0]; out_n[idx * 3 + 1]  = res.normal[1]; out_n[idx * 3 + 2]  = res.normal[2];
}
"""
    )


# ---------------------------------------------------------------------------
# Public Batched GPU CCD Solver
# ---------------------------------------------------------------------------
class GpuCcdSolver:
    """Native NVRTC GPU Continuous Collision Detection (CCD & TOI) Solver.

    Supports ``float32`` and ``float64``, executes 1 GPU thread per query with
    zero host-device synchronizations inside query methods, and is compatible
    with ``torch.cuda.CUDAGraph``.
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        world: ComposableSDFWorld | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = 'cuda',
        fast_math: bool = False,
        max_steps: int = 256,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if int(max_steps) < 1:
            raise ValueError('max_steps must be >= 1')

        self.device: torch.device = torch.device(device)
        self.dtype: torch.dtype = dtype
        self.use_fp64: bool = (dtype == torch.float64)
        self.fast_math: bool = bool(fast_math)
        self.max_steps: int = int(max_steps)
        self._c_real = ctypes.c_double if self.use_fp64 else ctypes.c_float

        core_src = _generate_core_source(use_fp64=self.use_fp64)
        self._core_mod: NvrtcModule = _get_ccd_module(
            core_src,
            'fg_ccd_core',
            use_fp64=self.use_fp64,
            fast_math=self.fast_math,
            kernel_names=('ccd_sphere_pair_kernel', 'ccd_sphere_box_kernel', 'ccd_sphere_mesh_kernel'),
        )

        self.world: ComposableSDFWorld | None = world
        self._sdf_mod: NvrtcModule | None = None
        self._sdf_buf: torch.Tensor | None = None
        if world is not None:
            self._sdf_mod, self._sdf_buf = self._compile_sdf_world(world)

    def _compile_sdf_world(self, world: ComposableSDFWorld) -> tuple[NvrtcModule, torch.Tensor]:
        sdf_code, sdf_vals = _emit_sdf_ccd_world(world)
        sdf_src = _generate_sdf_ccd_source(use_fp64=self.use_fp64, sdf_ccd_code=sdf_code)
        mod = _get_ccd_module(
            sdf_src,
            'fg_ccd_sdf',
            use_fp64=self.use_fp64,
            fast_math=self.fast_math,
            kernel_names=('ccd_sphere_sdf_kernel',),
        )
        buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype).contiguous()
        return mod, buf

    def _alloc_outputs(self, lead_shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev, dt = self.device, self.dtype
        hit_u8 = torch.empty(lead_shape, device=dev, dtype=torch.uint8)
        toi = torch.empty(lead_shape, device=dev, dtype=dt)
        point = torch.empty((*lead_shape, 3), device=dev, dtype=dt)
        normal = torch.empty((*lead_shape, 3), device=dev, dtype=dt)
        return hit_u8, toi, point, normal

    def _prep_vec(self, x: torch.Tensor | Sequence[float], last_dim: int, lead_shape: tuple[int, ...]) -> torch.Tensor:
        t = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        if t.ndim < 1 or t.shape[-1] != last_dim:
            raise ValueError(f'Expected tensor with last dim {last_dim}, got shape {tuple(t.shape)}')
        return t.expand((*lead_shape, last_dim)).reshape(-1, last_dim).contiguous()

    def _prep_scalar_or_buf(
        self, val: float | int | torch.Tensor | Sequence[float], lead_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor | None, float]:
        if isinstance(val, (int, float)):
            return None, float(val)
        t = torch.as_tensor(val, device=self.device, dtype=self.dtype)
        return t.expand(lead_shape).reshape(-1).contiguous(), 0.0

    # -----------------------------------------------------------------------
    # 1. Swept Sphere vs ComposableSDFWorld
    # -----------------------------------------------------------------------
    def swept_sphere_vs_sdf(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        radius: float | torch.Tensor,
        world: ComposableSDFWorld | None = None,
    ) -> CcdResult:
        """Continuous collision check for spheres moving ``x0 -> x1`` against a ``ComposableSDFWorld``."""
        target_world = self.world if world is None else world
        if target_world is None:
            raise ValueError('A ComposableSDFWorld must be supplied to GpuCcdSolver or swept_sphere_vs_sdf')

        if target_world is self.world and self._sdf_mod is not None and self._sdf_buf is not None:
            mod, sdf_buf = self._sdf_mod, self._sdf_buf
        else:
            mod, sdf_buf = self._compile_sdf_world(target_world)

        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        if x0_t.ndim < 1 or x0_t.shape[-1] != 3 or x1_t.ndim < 1 or x1_t.shape[-1] != 3:
            raise ValueError(f'x0 {tuple(x0_t.shape)} and x1 {tuple(x1_t.shape)} must have last dim 3')

        lead_shape = torch.broadcast_shapes(x0_t.shape[:-1], x1_t.shape[:-1])
        r_in: float | torch.Tensor
        if isinstance(radius, (int, float)):
            r_in = radius
        else:
            r_in = torch.as_tensor(radius, device=self.device, dtype=self.dtype)
            lead_shape = torch.broadcast_shapes(lead_shape, r_in.shape)

        hit_u8, toi, point, normal = self._alloc_outputs(lead_shape)
        n = int(toi.numel())
        if n == 0:
            return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

        x0_flat = self._prep_vec(x0_t, 3, lead_shape)
        x1_flat = self._prep_vec(x1_t, 3, lead_shape)
        r_buf, r_scalar = self._prep_scalar_or_buf(r_in, lead_shape)

        blocks = (n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(n),
            ctypes.c_int(self.max_steps),
            _ptr(x0_flat),
            _ptr(x1_flat),
            _ptr(r_buf),
            self._c_real(r_scalar),
            _ptr(sdf_buf),
            _ptr(hit_u8),
            _ptr(toi),
            _ptr(point),
            _ptr(normal),
        ]
        mod.launch('ccd_sphere_sdf_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

    # -----------------------------------------------------------------------
    # 2. Swept Sphere vs Moving Sphere (Analytical Quadratic)
    # -----------------------------------------------------------------------
    def swept_sphere_pair(
        self,
        a0: torch.Tensor,
        a1: torch.Tensor,
        ra: float | torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        rb: float | torch.Tensor,
    ) -> CcdResult:
        """Exact analytical quadratic TOI for moving sphere ``a0->a1`` vs moving sphere ``b0->b1``."""
        a0_t = torch.as_tensor(a0, device=self.device, dtype=self.dtype)
        a1_t = torch.as_tensor(a1, device=self.device, dtype=self.dtype)
        b0_t = torch.as_tensor(b0, device=self.device, dtype=self.dtype)
        b1_t = torch.as_tensor(b1, device=self.device, dtype=self.dtype)
        for name, t in (('a0', a0_t), ('a1', a1_t), ('b0', b0_t), ('b1', b1_t)):
            if t.ndim < 1 or t.shape[-1] != 3:
                raise ValueError(f'{name} must have last dim 3, got {tuple(t.shape)}')

        lead_shape = torch.broadcast_shapes(a0_t.shape[:-1], a1_t.shape[:-1], b0_t.shape[:-1], b1_t.shape[:-1])
        ra_in: float | int | torch.Tensor = ra if isinstance(ra, (int, float)) else torch.as_tensor(ra, device=self.device, dtype=self.dtype)
        rb_in: float | int | torch.Tensor = rb if isinstance(rb, (int, float)) else torch.as_tensor(rb, device=self.device, dtype=self.dtype)
        if isinstance(ra_in, torch.Tensor):
            lead_shape = torch.broadcast_shapes(lead_shape, ra_in.shape)
        if isinstance(rb_in, torch.Tensor):
            lead_shape = torch.broadcast_shapes(lead_shape, rb_in.shape)

        hit_u8, toi, point, normal = self._alloc_outputs(lead_shape)
        n = int(toi.numel())
        if n == 0:
            return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

        a0_f = self._prep_vec(a0_t, 3, lead_shape)
        a1_f = self._prep_vec(a1_t, 3, lead_shape)
        b0_f = self._prep_vec(b0_t, 3, lead_shape)
        b1_f = self._prep_vec(b1_t, 3, lead_shape)
        ra_buf, ra_s = self._prep_scalar_or_buf(ra_in, lead_shape)
        rb_buf, rb_s = self._prep_scalar_or_buf(rb_in, lead_shape)

        blocks = (n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(n),
            _ptr(a0_f),
            _ptr(a1_f),
            _ptr(ra_buf),
            self._c_real(ra_s),
            _ptr(b0_f),
            _ptr(b1_f),
            _ptr(rb_buf),
            self._c_real(rb_s),
            _ptr(hit_u8),
            _ptr(toi),
            _ptr(point),
            _ptr(normal),
        ]
        self._core_mod.launch('ccd_sphere_pair_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

    # -----------------------------------------------------------------------
    # 3. Swept Sphere vs Translating & Rotating OBB Box
    # -----------------------------------------------------------------------
    def swept_sphere_vs_box(
        self,
        s0: torch.Tensor,
        s1: torch.Tensor,
        r: float | torch.Tensor,
        box_x0: torch.Tensor,
        box_q0: torch.Tensor,
        box_x1: torch.Tensor,
        box_q1: torch.Tensor,
        half_extents: torch.Tensor | Sequence[float],
        *,
        quat_order: str = 'xyzw',
    ) -> CcdResult:
        """Continuous collision check for sphere ``s0->s1`` vs moving & rotating OBB box.

        ``quat_order`` defaults to ``'xyzw'`` (matching ``flexgraph_common.cuh`` and
        ``flexgraph.math3d``); pass ``'wxyz'`` if using ``GpuRigidStackSolver`` quaternions.
        """
        if quat_order not in ('xyzw', 'wxyz'):
            raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")

        s0_t = torch.as_tensor(s0, device=self.device, dtype=self.dtype)
        s1_t = torch.as_tensor(s1, device=self.device, dtype=self.dtype)
        bx0_t = torch.as_tensor(box_x0, device=self.device, dtype=self.dtype)
        bq0_t = torch.as_tensor(box_q0, device=self.device, dtype=self.dtype)
        bx1_t = torch.as_tensor(box_x1, device=self.device, dtype=self.dtype)
        bq1_t = torch.as_tensor(box_q1, device=self.device, dtype=self.dtype)
        for name, t, dim in (
            ('s0', s0_t, 3), ('s1', s1_t, 3),
            ('box_x0', bx0_t, 3), ('box_x1', bx1_t, 3),
            ('box_q0', bq0_t, 4), ('box_q1', bq1_t, 4),
        ):
            if t.ndim < 1 or t.shape[-1] != dim:
                raise ValueError(f'{name} must have last dim {dim}, got {tuple(t.shape)}')

        lead_shape = torch.broadcast_shapes(
            s0_t.shape[:-1], s1_t.shape[:-1],
            bx0_t.shape[:-1], bq0_t.shape[:-1],
            bx1_t.shape[:-1], bq1_t.shape[:-1],
        )
        r_in: float | int | torch.Tensor = r if isinstance(r, (int, float)) else torch.as_tensor(r, device=self.device, dtype=self.dtype)
        if isinstance(r_in, torch.Tensor):
            lead_shape = torch.broadcast_shapes(lead_shape, r_in.shape)

        h_buf: torch.Tensor | None = None
        hx_s = hy_s = hz_s = 0.0
        if isinstance(half_extents, torch.Tensor):
            ht = half_extents.to(device=self.device, dtype=self.dtype)
            if ht.ndim < 1 or ht.shape[-1] != 3:
                raise ValueError(f'half_extents must have last dim 3, got {tuple(ht.shape)}')
            lead_shape = torch.broadcast_shapes(lead_shape, ht.shape[:-1])
            h_buf = ht.expand((*lead_shape, 3)).reshape(-1, 3).contiguous()
        else:
            if len(half_extents) != 3:
                raise ValueError(f'half_extents must have length 3, got {len(half_extents)}')
            hx_s, hy_s, hz_s = float(half_extents[0]), float(half_extents[1]), float(half_extents[2])

        hit_u8, toi, point, normal = self._alloc_outputs(lead_shape)
        n = int(toi.numel())
        if n == 0:
            return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

        s0_f = self._prep_vec(s0_t, 3, lead_shape)
        s1_f = self._prep_vec(s1_t, 3, lead_shape)
        bx0_f = self._prep_vec(bx0_t, 3, lead_shape)
        bq0_f = self._prep_vec(bq0_t, 4, lead_shape)
        bx1_f = self._prep_vec(bx1_t, 3, lead_shape)
        bq1_f = self._prep_vec(bq1_t, 4, lead_shape)
        r_buf, r_scalar = self._prep_scalar_or_buf(r_in, lead_shape)

        blocks = (n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        c_real = self._c_real
        args = [
            ctypes.c_int(n),
            ctypes.c_int(max(self.max_steps, 512)),
            ctypes.c_int(1 if quat_order == 'wxyz' else 0),
            _ptr(s0_f),
            _ptr(s1_f),
            _ptr(r_buf),
            c_real(r_scalar),
            _ptr(bx0_f),
            _ptr(bq0_f),
            _ptr(bx1_f),
            _ptr(bq1_f),
            _ptr(h_buf),
            c_real(hx_s),
            c_real(hy_s),
            c_real(hz_s),
            _ptr(hit_u8),
            _ptr(toi),
            _ptr(point),
            _ptr(normal),
        ]
        self._core_mod.launch('ccd_sphere_box_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

    # -----------------------------------------------------------------------
    # 4. Swept Sphere vs Triangle Mesh (GpuTriangleBVH)
    # -----------------------------------------------------------------------
    def swept_sphere_vs_mesh(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        radius: float | torch.Tensor,
        bvh: GpuTriangleBVH | TriangleMeshShape,
    ) -> CcdResult:
        """Continuous collision check for spheres moving ``x0 -> x1`` against a ``GpuTriangleBVH``."""
        bvh_obj = bvh.bvh if isinstance(bvh, TriangleMeshShape) else bvh
        if not hasattr(bvh_obj, 'nodes_gpu') or not hasattr(bvh_obj, 'tris_gpu'):
            raise TypeError('bvh must be a GpuTriangleBVH or TriangleMeshShape')
        bvh_obj = bvh_obj.to(self.device)

        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        if x0_t.ndim < 1 or x0_t.shape[-1] != 3 or x1_t.ndim < 1 or x1_t.shape[-1] != 3:
            raise ValueError(f'x0 {tuple(x0_t.shape)} and x1 {tuple(x1_t.shape)} must have last dim 3')

        lead_shape = torch.broadcast_shapes(x0_t.shape[:-1], x1_t.shape[:-1])
        r_in: float | int | torch.Tensor = radius if isinstance(radius, (int, float)) else torch.as_tensor(radius, device=self.device, dtype=self.dtype)
        if isinstance(r_in, torch.Tensor):
            lead_shape = torch.broadcast_shapes(lead_shape, r_in.shape)

        hit_u8, toi, point, normal = self._alloc_outputs(lead_shape)
        n = int(toi.numel())
        if n == 0:
            return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)

        x0_f = self._prep_vec(x0_t, 3, lead_shape)
        x1_f = self._prep_vec(x1_t, 3, lead_shape)
        r_buf, r_scalar = self._prep_scalar_or_buf(r_in, lead_shape)

        blocks = (n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(n),
            _ptr(x0_f),
            _ptr(x1_f),
            _ptr(r_buf),
            self._c_real(r_scalar),
            _ptr(bvh_obj.nodes_gpu),
            _ptr(bvh_obj.tris_gpu),
            _ptr(hit_u8),
            _ptr(toi),
            _ptr(point),
            _ptr(normal),
        ]
        self._core_mod.launch('ccd_sphere_mesh_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return CcdResult(hit=hit_u8.view(torch.bool), toi=toi, point=point, normal=normal)
