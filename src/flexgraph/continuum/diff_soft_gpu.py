"""End-to-End Differentiable 3D Stable Neo-Hookean Tetrahedral FEM & Co-Design on NVRTC GPU.

Zero-``nvcc`` CUDA C++ Forward-Tape + Exact Analytical Reverse-Mode Adjoint solver
compiled natively for ``sm_120`` (Blackwell) and older GPUs via
``serpworm.physics.rom_nvrtc.NvrtcModule`` on PyTorch's active CUDA stream.

Features:
  * ``DiffSoftTetGpuSolver``: Batched ``B``-env differentiable 3D Stable Neo-Hookean
    tetrahedral FEM (Smith et al. 2018) with per-tetrahedron stiffness multipliers
    ``e_scale [B, T]``, frame-invariant Kelvin-Voigt damping, Rayleigh damping,
    smooth $C^1$ ``ComposableSDFWorld`` contact + $C^\\infty$ tanh Coulomb friction,
    and compliant Rigid-Soft Bonded Attachments ``(k_attach, c_attach)`` with
    exact Newton's 3rd law reaction wrenches, exposed via ``torch.autograd.Function``
    (``rollout_diff`` and ``step_diff``) with exact gradients w.r.t. ``x0``, ``v0``,
    ``e_scale``, ``ext_f``, ``body_x``, ``body_q``, and ``body_v`` in both FP64 and FP32.
  * ``SoftRigidCoDesignOptimizer``: Joint material stiffness field ``e_scale``
    (bounded via sigmoid reparameterization ``[e_min, e_max]``) + rigid end-effector
    trajectory ``(body_x_traj, body_q_traj)`` optimizer driven by PyTorch Adam.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Sequence

import torch

from flexgraph.continuum.soft_fem_gpu import _orient_tets_positive, extract_tet_surface_faces
from flexgraph.diff_gpu import _DiffSdfCodegen
from flexgraph.gpu_nvrtc import _load_common_cuh, is_gpu_nvrtc_available
from flexgraph.math3d import quat_conj, quat_mul, stable_logq
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import NvrtcModule

__all__ = [
    'DiffSoftTetGpuSolver',
    'SoftRigidCoDesignOptimizer',
    'SoftRigidCoDesignResult',
    'is_diff_soft_available',
]

_DIFF_SOFT_MOD_CACHE: dict[str, NvrtcModule] = {}


def is_diff_soft_available() -> bool:
    """Return True when a CUDA GPU and bundled NVRTC driver runtime are available."""
    return bool(is_gpu_nvrtc_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _compile_diff_soft_module(
    source: str,
    prefix: str,
    *,
    use_fp64: bool,
    kernel_names: Sequence[str],
) -> NvrtcModule:
    """Compile and cache an NVRTC module keyed strictly by CUDA source SHA-256."""
    digest = hashlib.sha256(source.encode('utf-8')).hexdigest()[:14]
    key = f'{prefix}_{"fp64" if use_fp64 else "fp32"}_{digest}'
    mod = _DIFF_SOFT_MOD_CACHE.get(key)
    if mod is None:
        # Strict IEEE arithmetic (no --use_fast_math) for exact FP64/FP32 gradient parity
        mod = NvrtcModule(source, key, extra_opts=(), use_cache=True)
        for kn in kernel_names:
            mod.func(kn)
        _DIFF_SOFT_MOD_CACHE[key] = mod
    return mod


# ---------------------------------------------------------------------------
# CUDA Source Generation: Forward-Tape + Analytical Reverse-Mode Adjoint
# ---------------------------------------------------------------------------
_DIFF_SOFT_BWD_PRIMS_CUH = r"""
__device__ __forceinline__ void atomic_add_real(real_t* addr, real_t val) {
#if FG_USE_FP64
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void cross3_bwd(
    const real_t a[3], const real_t b[3], const real_t bar_c[3],
    real_t bar_a[3], real_t bar_b[3]
) {
    bar_a[0] += b[1] * bar_c[2] - b[2] * bar_c[1];
    bar_a[1] += b[2] * bar_c[0] - b[0] * bar_c[2];
    bar_a[2] += b[0] * bar_c[1] - b[1] * bar_c[0];
    bar_b[0] += bar_c[1] * a[2] - bar_c[2] * a[1];
    bar_b[1] += bar_c[2] * a[0] - bar_c[0] * a[2];
    bar_b[2] += bar_c[0] * a[1] - bar_c[1] * a[0];
}

__device__ __forceinline__ void unit3_bwd(
    const real_t a[3], const real_t u[3], const real_t bar_u[3], real_t bar_a[3]
) {
    real_t n = norm3(a);
    if (n <= EPS_NORM) return;
    real_t inv = R(1.0) / n;
    real_t d = dot3(bar_u, u);
    bar_a[0] += inv * (bar_u[0] - d * u[0]);
    bar_a[1] += inv * (bar_u[1] - d * u[1]);
    bar_a[2] += inv * (bar_u[2] - d * u[2]);
}

__device__ __forceinline__ void unit4_bwd(
    const real_t a[4], const real_t u[4], const real_t bar_u[4], real_t bar_a[4]
) {
    real_t n = r_sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]);
    if (n <= EPS_NORM) return;
    real_t inv = R(1.0) / n;
    real_t d = bar_u[0]*u[0] + bar_u[1]*u[1] + bar_u[2]*u[2] + bar_u[3]*u[3];
    bar_a[0] += inv * (bar_u[0] - d * u[0]);
    bar_a[1] += inv * (bar_u[1] - d * u[1]);
    bar_a[2] += inv * (bar_u[2] - d * u[2]);
    bar_a[3] += inv * (bar_u[3] - d * u[3]);
}

__device__ __forceinline__ void qrot_bwd(
    const real_t q[4], const real_t v[3], const real_t bar_out[3],
    real_t bar_q[4], real_t bar_v[3]
) {
    real_t qv[3] = {q[0], q[1], q[2]};
    real_t t[3] = {
        R(2.0) * (qv[1] * v[2] - qv[2] * v[1]),
        R(2.0) * (qv[2] * v[0] - qv[0] * v[2]),
        R(2.0) * (qv[0] * v[1] - qv[1] * v[0])
    };
    bar_v[0] += bar_out[0]; bar_v[1] += bar_out[1]; bar_v[2] += bar_out[2];
    bar_q[3] += dot3(bar_out, t);
    real_t bar_t[3] = {q[3] * bar_out[0], q[3] * bar_out[1], q[3] * bar_out[2]};
    real_t bar_qv[3] = {R(0.0), R(0.0), R(0.0)};
    cross3_bwd(qv, t, bar_out, bar_qv, bar_t);
    real_t bar_t2[3] = {R(2.0) * bar_t[0], R(2.0) * bar_t[1], R(2.0) * bar_t[2]};
    cross3_bwd(qv, v, bar_t2, bar_qv, bar_v);
    bar_q[0] += bar_qv[0]; bar_q[1] += bar_qv[1]; bar_q[2] += bar_qv[2];
}

__device__ __forceinline__ void sdf_heightfield_bwd(
    real_t wx, real_t wy, real_t wz,
    real_t sx, real_t sy, real_t amp, real_t kx, real_t ky, real_t z_off,
    real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]
) {
    real_t z_g, dz_dx, dz_dy, d2x = R(0.0), d2xy = R(0.0), d2y = R(0.0);
    if (amp != R(0.0)) {
        real_t s_x = r_sin(kx * wx), c_x = r_cos(kx * wx);
        real_t s_y = r_sin(ky * wy), c_y = r_cos(ky * wy);
        z_g = z_off + sx * wx + sy * wy + amp * s_x * c_y;
        dz_dx = sx + amp * kx * c_x * c_y;
        dz_dy = sy - amp * ky * s_x * s_y;
        d2x  = -amp * kx * kx * s_x * c_y;
        d2xy = -amp * kx * ky * c_x * s_y;
        d2y  = -amp * ky * ky * s_x * c_y;
    } else {
        z_g = z_off + sx * wx + sy * wy;
        dz_dx = sx; dz_dy = sy;
    }
    real_t raw[3] = {-dz_dx, -dz_dy, R(1.0)};
    real_t n[3]; unit3(raw, n);

    real_t bar_n_tot[3] = {bar_n[0], bar_n[1], bar_n[2] + bar_phi * (wz - z_g)};
    real_t bar_zg = -bar_phi * n[2];
    bar_p[2] += bar_phi * n[2];

    real_t bar_raw[3] = {R(0.0), R(0.0), R(0.0)};
    unit3_bwd(raw, n, bar_n_tot, bar_raw);
    real_t bar_dz_dx = -bar_raw[0], bar_dz_dy = -bar_raw[1];
    bar_p[0] += bar_zg * dz_dx + bar_dz_dx * d2x  + bar_dz_dy * d2xy;
    bar_p[1] += bar_zg * dz_dy + bar_dz_dx * d2xy + bar_dz_dy * d2y;
}

__device__ __forceinline__ void sdf_sphere_bwd(
    real_t px, real_t py, real_t pz,
    real_t cx, real_t cy, real_t cz, real_t rad, bool interior,
    real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]
) {
    real_t rel[3] = {px - cx, py - cy, pz - cz};
    real_t r = norm3(rel);
    if (r <= EPS_SAFE) return;
    real_t inv = R(1.0) / r;
    real_t dir[3] = {rel[0] * inv, rel[1] * inv, rel[2] * inv};
    real_t sgn = interior ? R(-1.0) : R(1.0);
    real_t bar_dir[3] = {sgn * bar_n[0], sgn * bar_n[1], sgn * bar_n[2]};
    real_t bar_r = sgn * bar_phi;
    unit3_bwd(rel, dir, bar_dir, bar_p);
    bar_p[0] += bar_r * dir[0];
    bar_p[1] += bar_r * dir[1];
    bar_p[2] += bar_r * dir[2];
}

__device__ __forceinline__ void sdf_box_bwd(
    real_t px, real_t py, real_t pz,
    real_t cx, real_t cy, real_t cz, real_t bx, real_t by, real_t bz,
    real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]
) {
    real_t rx = px - cx, ry = py - cy, rz = pz - cz;
    real_t qx = r_abs(rx) - bx, qy = r_abs(ry) - by, qz = r_abs(rz) - bz;
    real_t ox = r_max(qx, R(0.0)), oy = r_max(qy, R(0.0)), oz = r_max(qz, R(0.0));
    real_t out_d = r_sqrt(ox * ox + oy * oy + oz * oz);
    real_t sx = (rx >= R(0.0)) ? R(1.0) : R(-1.0);
    real_t sy = (ry >= R(0.0)) ? R(1.0) : R(-1.0);
    real_t sz = (rz >= R(0.0)) ? R(1.0) : R(-1.0);
    if (out_d > EPS_SAFE) {
        real_t o[3] = {ox, oy, oz};
        real_t s[3] = {sx, sy, sz};
        real_t u[3] = {ox / out_d, oy / out_d, oz / out_d};
        real_t bn_u[3] = {bar_n[0] * sx, bar_n[1] * sy, bar_n[2] * sz};
        real_t bar_o[3] = {bar_phi * u[0], bar_phi * u[1], bar_phi * u[2]};
        unit3_bwd(o, u, bn_u, bar_o);
        if (qx > R(0.0)) bar_p[0] += s[0] * bar_o[0];
        if (qy > R(0.0)) bar_p[1] += s[1] * bar_o[1];
        if (qz > R(0.0)) bar_p[2] += s[2] * bar_o[2];
    } else {
        if (qx >= qy && qx >= qz) bar_p[0] += bar_phi * sx;
        else if (qy >= qz) bar_p[1] += bar_phi * sy;
        else bar_p[2] += bar_phi * sz;
    }
}

__device__ __forceinline__ void sdf_capsule_bwd(
    real_t px, real_t py, real_t pz,
    real_t ax, real_t ay, real_t az, real_t abx, real_t aby, real_t abz,
    real_t ab_len2, real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]
) {
    real_t apx = px - ax, apy = py - ay, apz = pz - az;
    real_t uraw = (apx * abx + apy * aby + apz * abz) / ab_len2;
    real_t u = r_clamp(uraw, R(0.0), R(1.0));
    real_t rel[3] = {px - (ax + u * abx), py - (ay + u * aby), pz - (az + u * abz)};
    real_t d = norm3(rel);
    if (d <= EPS_SAFE) return;
    real_t n[3] = {rel[0] / d, rel[1] / d, rel[2] / d};
    real_t bar_rel[3] = {bar_phi * n[0], bar_phi * n[1], bar_phi * n[2]};
    unit3_bwd(rel, n, bar_n, bar_rel);
    bar_p[0] += bar_rel[0]; bar_p[1] += bar_rel[1]; bar_p[2] += bar_rel[2];
    if (uraw > R(0.0) && uraw < R(1.0)) {
        real_t bar_u = -(bar_rel[0] * abx + bar_rel[1] * aby + bar_rel[2] * abz);
        bar_p[0] += (bar_u / ab_len2) * abx;
        bar_p[1] += (bar_u / ab_len2) * aby;
        bar_p[2] += (bar_u / ab_len2) * abz;
    }
}

__device__ __forceinline__ void sdf_cylinder_bwd(
    real_t px, real_t py, real_t pz,
    real_t cx, real_t cy, real_t cz, real_t axx, real_t axy, real_t axz,
    real_t rad, real_t half_h,
    real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]
) {
    real_t ax[3] = {axx, axy, axz};
    real_t rel[3] = {px - cx, py - cy, pz - cz};
    real_t z_loc = dot3(rel, ax);
    real_t radial[3] = {rel[0] - z_loc * ax[0], rel[1] - z_loc * ax[1], rel[2] - z_loc * ax[2]};
    real_t r_dist = norm3(radial);
    real_t rad_dir[3];
    if (r_dist > EPS_SAFE) {
        real_t inv = R(1.0) / r_dist;
        rad_dir[0] = radial[0] * inv; rad_dir[1] = radial[1] * inv; rad_dir[2] = radial[2] * inv;
    } else {
        real_t alt[3] = {R(1.0) - ax[0] * ax[0], -ax[0] * ax[1], -ax[0] * ax[2]};
        unit3(alt, rad_dir);
    }
    real_t dx = r_dist - rad, dy = r_abs(z_loc) - half_h;
    real_t out_r = r_max(dx, R(0.0)), out_z = r_max(dy, R(0.0));
    real_t out_d = r_hypot(out_r, out_z);
    real_t z_sgn = (z_loc >= R(0.0)) ? R(1.0) : R(-1.0);

    real_t bar_rd = R(0.0), bar_zl = R(0.0);
    real_t bar_rdir[3] = {R(0.0), R(0.0), R(0.0)};
    if (out_d > EPS_SAFE) {
        real_t raw[3] = {
            out_r * rad_dir[0] + out_z * z_sgn * ax[0],
            out_r * rad_dir[1] + out_z * z_sgn * ax[1],
            out_r * rad_dir[2] + out_z * z_sgn * ax[2]
        };
        real_t n[3]; unit3(raw, n);
        real_t bar_raw[3] = {R(0.0), R(0.0), R(0.0)};
        unit3_bwd(raw, n, bar_n, bar_raw);
        real_t bar_or = bar_phi * (out_r / out_d) + dot3(bar_raw, rad_dir);
        real_t bar_oz = bar_phi * (out_z / out_d) + z_sgn * dot3(bar_raw, ax);
        if (dx > R(0.0)) bar_rd += bar_or;
        if (dy > R(0.0)) bar_zl += z_sgn * bar_oz;
        #pragma unroll
        for (int c = 0; c < 3; ++c) bar_rdir[c] += out_r * bar_raw[c];
    } else if (dy > dx) {
        bar_zl += z_sgn * bar_phi;
    } else {
        bar_rd += bar_phi;
        #pragma unroll
        for (int c = 0; c < 3; ++c) bar_rdir[c] += bar_n[c];
    }
    real_t bar_radial[3] = {R(0.0), R(0.0), R(0.0)};
    if (r_dist > EPS_SAFE) {
        unit3_bwd(radial, rad_dir, bar_rdir, bar_radial);
        #pragma unroll
        for (int c = 0; c < 3; ++c) bar_radial[c] += bar_rd * rad_dir[c];
    }
    bar_zl -= dot3(bar_radial, ax);
    #pragma unroll
    for (int c = 0; c < 3; ++c) bar_p[c] += bar_radial[c] + bar_zl * ax[c];
}

__device__ __noinline__ void sdf_spline_tube_bwd(
    real_t px, real_t py, real_t pz,
    const real_t* seg_data, int K,
    real_t total_len, real_t funnel_len, real_t funnel_flare,
    bool active_window_only,
    real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]
) {
    int best_idx = 0;
    real_t best_d2 = R(1e30), best_u = R(0.0), best_uraw = R(0.0);
    real_t best_diff[3] = {R(0.0), R(0.0), R(0.0)};
    for (int k = 0; k < K; ++k) {
        const real_t* s = seg_data + k * 14;
        real_t apx = px - s[0], apy = py - s[1], apz = pz - s[2];
        real_t uraw = (apx * s[3] + apy * s[4] + apz * s[5]) / s[6];
        real_t u = r_clamp(uraw, R(0.0), R(1.0));
        real_t dx = apx - u * s[3], dy = apy - u * s[4], dz = apz - u * s[5];
        real_t d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2; best_idx = k; best_u = u; best_uraw = uraw;
            best_diff[0] = dx; best_diff[1] = dy; best_diff[2] = dz;
        }
    }
    if (active_window_only && ((best_idx == 0 && best_uraw < R(0.0)) || (best_idx == K - 1 && best_uraw > R(1.0)))) {
        return;
    }
    const real_t* sb = seg_data + best_idx * 14;
    real_t ab[3] = {sb[3], sb[4], sb[5]};
    real_t len2 = sb[6];
    real_t tan_b[3] = {sb[7], sb[8], sb[9]};
    real_t arc_s = sb[10] + best_u * (sb[11] - sb[10]);

    real_t proj = dot3(best_diff, tan_b);
    real_t rad_v[3] = {
        best_diff[0] - proj * tan_b[0],
        best_diff[1] - proj * tan_b[1],
        best_diff[2] - proj * tan_b[2]
    };
    real_t r_dist = norm3(rad_v);
    real_t bar_rad_v[3] = {R(0.0), R(0.0), R(0.0)};
    if (r_dist >= R(1e-11)) {
        real_t inv = R(1.0) / r_max(r_dist, EPS_SAFE);
        real_t r_dir[3] = {rad_v[0] * inv, rad_v[1] * inv, rad_v[2] * inv};
        real_t neg_bn[3] = {-bar_n[0], -bar_n[1], -bar_n[2]};
        unit3_bwd(rad_v, r_dir, neg_bn, bar_rad_v);
        #pragma unroll
        for (int c = 0; c < 3; ++c) bar_rad_v[c] += (-bar_phi) * r_dir[c];
    }

    real_t bar_proj = -dot3(bar_rad_v, tan_b);
    real_t bar_bd[3] = {
        bar_rad_v[0] + bar_proj * tan_b[0],
        bar_rad_v[1] + bar_proj * tan_b[1],
        bar_rad_v[2] + bar_proj * tan_b[2]
    };
    bar_p[0] += bar_bd[0]; bar_p[1] += bar_bd[1]; bar_p[2] += bar_bd[2];

    if (best_uraw > R(0.0) && best_uraw < R(1.0)) {
        real_t dr_du = sb[13] - sb[12];
        if (funnel_len > R(1e-6) && funnel_flare > R(0.0)) {
            real_t da_du = sb[11] - sb[10];
            real_t u_in = arc_s / funnel_len;
            real_t u_out = (total_len - arc_s) / funnel_len;
            if (u_in > R(0.0) && u_in < R(1.0)) {
                dr_du += funnel_flare * R(2.0) * (R(1.0) - u_in) * (-da_du / funnel_len);
            }
            if (u_out > R(0.0) && u_out < R(1.0)) {
                dr_du += funnel_flare * R(2.0) * (R(1.0) - u_out) * (da_du / funnel_len);
            }
        }
        real_t bar_u = bar_phi * dr_du - dot3(bar_bd, ab);
        bar_p[0] += (bar_u / len2) * ab[0];
        bar_p[1] += (bar_u / len2) * ab[1];
        bar_p[2] += (bar_u / len2) * ab[2];
    }
}
"""

_DIFF_SOFT_KERNELS_CU = r"""
// Shared smooth SDF contact evaluator (C1 Huber-hinge normal + C-inf tanh friction)
__device__ __forceinline__ void eval_smooth_sdf_contact(
    const real_t px[3], const real_t pv[3], real_t m,
    real_t dt_sub, real_t sdf_k, real_t sdf_c, real_t sdf_mu,
    real_t sdf_smooth_eps, real_t sdf_v_eps, real_t vertex_radius,
    const real_t* __restrict__ sdf_buf,
    real_t f_sdf[3]
) {
    f_sdf[0] = R(0.0); f_sdf[1] = R(0.0); f_sdf[2] = R(0.0);
    SdfHit hit = sdf_world_query(px[0], px[1], px[2], sdf_buf);
    real_t pen = vertex_radius - hit.phi;
    if (pen <= R(0.0)) return;

    real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
    real_t vn = dot3(pv, n);
    real_t k_cap = R(0.35) * m / r_max(dt_sub * dt_sub, R(1e-12));
    real_t c_cap = R(0.6) * m / r_max(dt_sub, R(1e-9));
    real_t k_eff = r_min(sdf_k, k_cap);
    real_t c_eff = r_min(sdf_c, c_cap);

    real_t w_pen, gate;
    if (sdf_smooth_eps > R(0.0) && pen < sdf_smooth_eps) {
        real_t u = pen / sdf_smooth_eps;
        w_pen = R(0.5) * pen * u;
        gate = u * u * (R(3.0) - R(2.0) * u);
    } else {
        w_pen = (sdf_smooth_eps > R(0.0)) ? (pen - R(0.5) * sdf_smooth_eps) : pen;
        gate = R(1.0);
    }
    real_t fn_raw = k_eff * w_pen - c_eff * gate * vn;
    if (fn_raw <= R(0.0)) return;
    real_t fn = fn_raw;

    real_t vt[3] = {pv[0] - vn * n[0], pv[1] - vn * n[1], pv[2] - vn * n[2]};
    real_t q = dot3(vt, vt);
    real_t ve = sdf_v_eps;
    real_t r2 = q / (ve * ve);
    real_t g_fric;
    if (r2 < R(1e-6)) {
        g_fric = (R(1.0) / ve) * (R(1.0) - r2 * (R(1.0) / R(3.0)) + r2 * r2 * (R(2.0) / R(15.0)));
    } else {
        real_t s_vt = r_sqrt(q);
        g_fric = r_tanh(s_vt / ve) / s_vt;
    }
    real_t mu_fn_g = sdf_mu * fn * g_fric;
    f_sdf[0] = fn * n[0] - mu_fn_g * vt[0];
    f_sdf[1] = fn * n[1] - mu_fn_g * vt[1];
    f_sdf[2] = fn * n[2] - mu_fn_g * vt[2];
}

__device__ __forceinline__ void eval_smooth_sdf_contact_bwd(
    const real_t px[3], const real_t pv[3], real_t m,
    real_t dt_sub, real_t sdf_k, real_t sdf_c, real_t sdf_mu,
    real_t sdf_smooth_eps, real_t sdf_v_eps, real_t vertex_radius,
    const real_t* __restrict__ sdf_buf,
    const real_t bar_fsdf[3],
    real_t bar_px[3], real_t bar_pv[3]
) {
    SdfHit hit = sdf_world_query(px[0], px[1], px[2], sdf_buf);
    real_t pen = vertex_radius - hit.phi;
    if (pen <= R(0.0)) return;

    real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
    real_t vn = dot3(pv, n);
    real_t k_cap = R(0.35) * m / r_max(dt_sub * dt_sub, R(1e-12));
    real_t c_cap = R(0.6) * m / r_max(dt_sub, R(1e-9));
    real_t k_eff = r_min(sdf_k, k_cap);
    real_t c_eff = r_min(sdf_c, c_cap);

    real_t w_pen, dw_dpen, gate, dgate_dpen;
    if (sdf_smooth_eps > R(0.0) && pen < sdf_smooth_eps) {
        real_t u = pen / sdf_smooth_eps;
        w_pen = R(0.5) * pen * u;
        dw_dpen = u;
        gate = u * u * (R(3.0) - R(2.0) * u);
        dgate_dpen = (R(6.0) * u * (R(1.0) - u)) / sdf_smooth_eps;
    } else {
        w_pen = (sdf_smooth_eps > R(0.0)) ? (pen - R(0.5) * sdf_smooth_eps) : pen;
        dw_dpen = R(1.0);
        gate = R(1.0);
        dgate_dpen = R(0.0);
    }
    real_t fn_raw = k_eff * w_pen - c_eff * gate * vn;
    if (fn_raw <= R(0.0)) return;
    real_t fn = fn_raw;

    real_t vt[3] = {pv[0] - vn * n[0], pv[1] - vn * n[1], pv[2] - vn * n[2]};
    real_t q = dot3(vt, vt);
    real_t ve = sdf_v_eps;
    real_t ve2 = ve * ve;
    real_t r2 = q / ve2;
    real_t g_fric, dg_dq;
    if (r2 < R(1e-6)) {
        g_fric = (R(1.0) / ve) * (R(1.0) - r2 * (R(1.0) / R(3.0)) + r2 * r2 * (R(2.0) / R(15.0)));
        dg_dq = (R(1.0) / (ve * ve2)) * (R(-1.0) / R(3.0) + r2 * (R(4.0) / R(15.0)));
    } else {
        real_t s_vt = r_sqrt(q);
        real_t th = r_tanh(s_vt / ve);
        g_fric = th / s_vt;
        real_t sech2 = R(1.0) - th * th;
        dg_dq = (sech2 / ve - g_fric) / (R(2.0) * q);
    }

    real_t bar_dot_vt = dot3(bar_fsdf, vt);
    real_t bar_fn = dot3(bar_fsdf, n) - sdf_mu * g_fric * bar_dot_vt;
    real_t bar_g = -sdf_mu * fn * bar_dot_vt;
    real_t mu_fn_g = sdf_mu * fn * g_fric;
    real_t bar_vt[3] = {
        -mu_fn_g * bar_fsdf[0] + (R(2.0) * bar_g * dg_dq) * vt[0],
        -mu_fn_g * bar_fsdf[1] + (R(2.0) * bar_g * dg_dq) * vt[1],
        -mu_fn_g * bar_fsdf[2] + (R(2.0) * bar_g * dg_dq) * vt[2]
    };
    real_t bar_n[3] = {
        fn * bar_fsdf[0] - vn * bar_vt[0],
        fn * bar_fsdf[1] - vn * bar_vt[1],
        fn * bar_fsdf[2] - vn * bar_vt[2]
    };
    bar_pv[0] += bar_vt[0];
    bar_pv[1] += bar_vt[1];
    bar_pv[2] += bar_vt[2];
    real_t bar_vn = -dot3(bar_vt, n) - bar_fn * c_eff * gate;
    real_t bar_pen = bar_fn * (k_eff * dw_dpen - c_eff * dgate_dpen * vn);
    bar_pv[0] += bar_vn * n[0];
    bar_pv[1] += bar_vn * n[1];
    bar_pv[2] += bar_vn * n[2];
    bar_n[0] += bar_vn * pv[0];
    bar_n[1] += bar_vn * pv[1];
    bar_n[2] += bar_vn * pv[2];
    real_t bar_phi = -bar_pen;
    sdf_world_query_bwd(px[0], px[1], px[2], sdf_buf, bar_phi, bar_n, bar_px);
}

// ---------------------------------------------------------------------------
// Forward Kernels
// ---------------------------------------------------------------------------
extern "C" __global__ void diff_soft_fwd_init_force_kernel(
    int B, int V,
    real_t gx, real_t gy, real_t gz,
    int has_ext_f,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ ext_f_step,
    real_t* __restrict__ f_tot
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;
    real_t m = r_max(m_v[vi], EPS_SAFE);
    f_tot[off + 0] = m * gx + (has_ext_f ? ext_f_step[off + 0] : R(0.0));
    f_tot[off + 1] = m * gy + (has_ext_f ? ext_f_step[off + 1] : R(0.0));
    f_tot[off + 2] = m * gz + (has_ext_f ? ext_f_step[off + 2] : R(0.0));
}

extern "C" __global__ void diff_soft_fwd_tet_kernel(
    int B, int V, int T,
    real_t mu, real_t lam_phys, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    int has_e_scale,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ e_scale,
    const real_t* __restrict__ x_s,
    const real_t* __restrict__ v_s,
    real_t* __restrict__ f_tot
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

    const real_t* x0 = x_s + (base + i0) * 3;
    const real_t* x1 = x_s + (base + i1) * 3;
    const real_t* x2 = x_s + (base + i2) * 3;
    const real_t* x3 = x_s + (base + i3) * 3;
    const real_t* v0 = v_s + (base + i0) * 3;
    const real_t* v1 = v_s + (base + i1) * 3;
    const real_t* v2 = v_s + (base + i2) * 3;
    const real_t* v3 = v_s + (base + i3) * 3;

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

    real_t f0[3] = {F[0], F[3], F[6]};
    real_t f1[3] = {F[1], F[4], F[7]};
    real_t f2[3] = {F[2], F[5], F[8]};
    real_t c0[3], c1[3], c2[3];
    cross3(f1, f2, c0);
    cross3(f2, f0, c1);
    cross3(f0, f1, c2);
    real_t J = dot3(f0, c0);

    real_t es_raw = has_e_scale ? e_scale[tid] : R(1.0);
    real_t e_eff = (es_raw > R(1e-6)) ? es_raw : R(1e-6);
    real_t mu_e = e_eff * mu;
    real_t lam_phys_e = e_eff * lam_phys;
    real_t lam_snh_e = e_eff * lam_snh;

    real_t jc = lam_snh_e * (J - alpha_snh);
    real_t P[9];
    P[0] = mu_e * F[0] + jc * c0[0]; P[1] = mu_e * F[1] + jc * c1[0]; P[2] = mu_e * F[2] + jc * c2[0];
    P[3] = mu_e * F[3] + jc * c0[1]; P[4] = mu_e * F[4] + jc * c1[1]; P[5] = mu_e * F[5] + jc * c2[1];
    P[6] = mu_e * F[6] + jc * c0[2]; P[7] = mu_e * F[7] + jc * c1[2]; P[8] = mu_e * F[8] + jc * c2[2];

    real_t vol = V0[t];
    if (kelvin_beta > R(0.0)) {
        real_t bm_n2 = R(0.0);
        #pragma unroll
        for (int k = 0; k < 9; ++k) bm_n2 += Bmt[k] * Bmt[k];
        real_t m_min = r_min(r_min(m_v[i0], m_v[i1]), r_min(m_v[i2], m_v[i3]));
        real_t k_est = vol * (lam_snh_e + R(2.0) * mu_e) * r_max(bm_n2, R(1e-12));
        real_t beta_cap = R(0.06) * m_min / r_max(dt_sub * k_est, R(1e-12));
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
        real_t mu_d = beta_eff * mu_e;
        real_t lam_d = beta_eff * lam_phys_e;
        real_t Sd[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) Sd[k] = R(2.0) * mu_d * Edot[k];
        Sd[0] += lam_d * tr_ed;
        Sd[4] += lam_d * tr_ed;
        Sd[8] += lam_d * tr_ed;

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
        atomic_add_real(f_tot + idx0 + r, f0_v[r]);
        atomic_add_real(f_tot + idx1 + r, f1_v[r]);
        atomic_add_real(f_tot + idx2 + r, f2_v[r]);
        atomic_add_real(f_tot + idx3 + r, f3_v[r]);
    }
}

extern "C" __global__ void diff_soft_fwd_attach_kernel(
    int B, int V, int N_b, int N_att,
    real_t inv_n_sub, real_t dt_sub,
    const real_t* __restrict__ m_v,
    const int* __restrict__ att_v,
    const int* __restrict__ att_b,
    const real_t* __restrict__ att_off,
    const real_t* __restrict__ att_k,
    const real_t* __restrict__ att_c,
    const real_t* __restrict__ body_x_tc,
    const real_t* __restrict__ body_q_tc,
    const real_t* __restrict__ body_v_tc,
    const real_t* __restrict__ x_s,
    const real_t* __restrict__ v_s,
    real_t* __restrict__ f_tot,
    real_t* __restrict__ wrench_tc
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N_att) return;
    int e = tid / N_att;
    int a = tid - e * N_att;

    int vi = att_v[a];
    int bi = att_b[a];
    if (bi < 0 || bi >= N_b || vi < 0 || vi >= V) return;

    const real_t* r_loc = att_off + a * 3;
    real_t m_vi = r_max(m_v[vi], EPS_SAFE);
    real_t ka_cap = R(0.35) * m_vi / r_max(dt_sub * dt_sub, R(1e-12));
    real_t ca_cap = R(0.45) * m_vi / r_max(dt_sub, R(1e-9));
    real_t ka = r_min(att_k[a], ka_cap);
    real_t ca = r_min(att_c[a], ca_cap);

    int b_idx = e * N_b + bi;
    const real_t* bx = body_x_tc + b_idx * 3;
    const real_t* bq_raw = body_q_tc + b_idx * 4;
    const real_t* bv = body_v_tc + b_idx * 6;

    real_t bq[4], r_w[3], wxr[3];
    unit4(bq_raw, bq);
    qrot(bq, r_loc, r_w);
    cross3(bv + 3, r_w, wxr);

    int v_off = (e * V + vi) * 3;
    real_t dx[3] = {
        bx[0] + r_w[0] - x_s[v_off + 0],
        bx[1] + r_w[1] - x_s[v_off + 1],
        bx[2] + r_w[2] - x_s[v_off + 2]
    };
    real_t dv[3] = {
        bv[0] + wxr[0] - v_s[v_off + 0],
        bv[1] + wxr[1] - v_s[v_off + 1],
        bv[2] + wxr[2] - v_s[v_off + 2]
    };
    real_t f_att[3] = {
        ka * dx[0] + ca * dv[0],
        ka * dx[1] + ca * dv[1],
        ka * dx[2] + ca * dv[2]
    };
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(f_tot + v_off + r, f_att[r]);
    }

    real_t f_rb[3] = {-f_att[0], -f_att[1], -f_att[2]};
    real_t tau_rb[3];
    cross3(r_w, f_rb, tau_rb);
    real_t* wdst = wrench_tc + b_idx * 6;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(wdst + r,     inv_n_sub * f_rb[r]);
        atomic_add_real(wdst + 3 + r, inv_n_sub * tau_rb[r]);
    }
}

extern "C" __global__ void diff_soft_fwd_integrate_sdf_kernel(
    int B, int V,
    real_t dt_sub, real_t rayleigh_alpha,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu,
    real_t sdf_smooth_eps, real_t sdf_v_eps, real_t vertex_radius,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_s,
    const real_t* __restrict__ v_s,
    const real_t* __restrict__ f_tot,
    real_t* __restrict__ x_next,
    real_t* __restrict__ v_next
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;

    if (has_pins && pin_mask[idx] != 0) {
        x_next[off + 0] = pin_pos[off + 0];
        x_next[off + 1] = pin_pos[off + 1];
        x_next[off + 2] = pin_pos[off + 2];
        v_next[off + 0] = R(0.0);
        v_next[off + 1] = R(0.0);
        v_next[off + 2] = R(0.0);
        return;
    }

    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);

    real_t px[3] = {x_s[off + 0], x_s[off + 1], x_s[off + 2]};
    real_t pv[3] = {v_s[off + 0], v_s[off + 1], v_s[off + 2]};
    real_t f_sdf[3];
    eval_smooth_sdf_contact(
        px, pv, m, dt_sub, sdf_k, sdf_c, sdf_mu,
        sdf_smooth_eps, sdf_v_eps, vertex_radius, sdf_buf, f_sdf
    );

    real_t vx_n = (pv[0] + dt_sub * inv_m * (f_tot[off + 0] + f_sdf[0])) * damp;
    real_t vy_n = (pv[1] + dt_sub * inv_m * (f_tot[off + 1] + f_sdf[1])) * damp;
    real_t vz_n = (pv[2] + dt_sub * inv_m * (f_tot[off + 2] + f_sdf[2])) * damp;

    v_next[off + 0] = vx_n;
    v_next[off + 1] = vy_n;
    v_next[off + 2] = vz_n;
    x_next[off + 0] = px[0] + dt_sub * vx_n;
    x_next[off + 1] = px[1] + dt_sub * vy_n;
    x_next[off + 2] = px[2] + dt_sub * vz_n;
}

// ---------------------------------------------------------------------------
// Reverse-Mode Adjoint Kernels
// ---------------------------------------------------------------------------
extern "C" __global__ void diff_soft_bwd_integrate_sdf_kernel(
    int B, int V,
    real_t dt_sub, real_t rayleigh_alpha,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu,
    real_t sdf_smooth_eps, real_t sdf_v_eps, real_t vertex_radius,
    int has_pins,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_s,
    const real_t* __restrict__ v_s,
    const real_t* __restrict__ bar_x_cur,
    const real_t* __restrict__ bar_v_cur,
    real_t* __restrict__ bar_x_prev,
    real_t* __restrict__ bar_v_prev,
    real_t* __restrict__ bar_f_tot
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int e = idx / V;
    int vi = idx - e * V;
    int off = idx * 3;

    if (has_pins && pin_mask[idx] != 0) {
        bar_x_prev[off + 0] = R(0.0); bar_x_prev[off + 1] = R(0.0); bar_x_prev[off + 2] = R(0.0);
        bar_v_prev[off + 0] = R(0.0); bar_v_prev[off + 1] = R(0.0); bar_v_prev[off + 2] = R(0.0);
        bar_f_tot[off + 0] = R(0.0);  bar_f_tot[off + 1] = R(0.0);  bar_f_tot[off + 2] = R(0.0);
        return;
    }

    real_t m = r_max(m_v[vi], EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t damp = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);

    real_t bx_cur[3] = {bar_x_cur[off + 0], bar_x_cur[off + 1], bar_x_cur[off + 2]};
    real_t bv_next[3] = {
        bar_v_cur[off + 0] + dt_sub * bx_cur[0],
        bar_v_cur[off + 1] + dt_sub * bx_cur[1],
        bar_v_cur[off + 2] + dt_sub * bx_cur[2]
    };
    real_t bar_px[3] = {bx_cur[0], bx_cur[1], bx_cur[2]};
    real_t bar_pv[3] = {damp * bv_next[0], damp * bv_next[1], damp * bv_next[2]};
    real_t ft_scale = damp * dt_sub * inv_m;
    real_t bar_ft[3] = {ft_scale * bv_next[0], ft_scale * bv_next[1], ft_scale * bv_next[2]};

    bar_f_tot[off + 0] = bar_ft[0];
    bar_f_tot[off + 1] = bar_ft[1];
    bar_f_tot[off + 2] = bar_ft[2];

    real_t px[3] = {x_s[off + 0], x_s[off + 1], x_s[off + 2]};
    real_t pv[3] = {v_s[off + 0], v_s[off + 1], v_s[off + 2]};
    eval_smooth_sdf_contact_bwd(
        px, pv, m, dt_sub, sdf_k, sdf_c, sdf_mu,
        sdf_smooth_eps, sdf_v_eps, vertex_radius, sdf_buf,
        bar_ft, bar_px, bar_pv
    );

    bar_x_prev[off + 0] = bar_px[0];
    bar_x_prev[off + 1] = bar_px[1];
    bar_x_prev[off + 2] = bar_px[2];
    bar_v_prev[off + 0] = bar_pv[0];
    bar_v_prev[off + 1] = bar_pv[1];
    bar_v_prev[off + 2] = bar_pv[2];
}

extern "C" __global__ void diff_soft_bwd_attach_kernel(
    int B, int V, int N_b, int N_att,
    real_t inv_n_sub, real_t dt_sub,
    int has_grad_w, int need_bx, int need_bq, int need_bv,
    const real_t* __restrict__ m_v,
    const int* __restrict__ att_v,
    const int* __restrict__ att_b,
    const real_t* __restrict__ att_off,
    const real_t* __restrict__ att_k,
    const real_t* __restrict__ att_c,
    const real_t* __restrict__ body_x_tc,
    const real_t* __restrict__ body_q_tc,
    const real_t* __restrict__ body_v_tc,
    const real_t* __restrict__ x_s,
    const real_t* __restrict__ v_s,
    const real_t* __restrict__ bar_f_tot,
    const real_t* __restrict__ grad_wrench_tc,
    real_t* __restrict__ bar_x_prev,
    real_t* __restrict__ bar_v_prev,
    real_t* __restrict__ grad_body_x_tc,
    real_t* __restrict__ grad_body_q_tc,
    real_t* __restrict__ grad_body_v_tc
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N_att) return;
    int e = tid / N_att;
    int a = tid - e * N_att;

    int vi = att_v[a];
    int bi = att_b[a];
    if (bi < 0 || bi >= N_b || vi < 0 || vi >= V) return;

    const real_t* r_loc = att_off + a * 3;
    real_t m_vi = r_max(m_v[vi], EPS_SAFE);
    real_t ka_cap = R(0.35) * m_vi / r_max(dt_sub * dt_sub, R(1e-12));
    real_t ca_cap = R(0.45) * m_vi / r_max(dt_sub, R(1e-9));
    real_t ka = r_min(att_k[a], ka_cap);
    real_t ca = r_min(att_c[a], ca_cap);
    int b_idx = e * N_b + bi;
    int v_off = (e * V + vi) * 3;

    const real_t* bx = body_x_tc + b_idx * 3;
    const real_t* bq_raw = body_q_tc + b_idx * 4;
    const real_t* bv = body_v_tc + b_idx * 6;

    real_t bq[4], r_w[3], wxr[3];
    unit4(bq_raw, bq);
    qrot(bq, r_loc, r_w);
    cross3(bv + 3, r_w, wxr);

    real_t dx[3] = {
        bx[0] + r_w[0] - x_s[v_off + 0],
        bx[1] + r_w[1] - x_s[v_off + 1],
        bx[2] + r_w[2] - x_s[v_off + 2]
    };
    real_t dv[3] = {
        bv[0] + wxr[0] - v_s[v_off + 0],
        bv[1] + wxr[1] - v_s[v_off + 1],
        bv[2] + wxr[2] - v_s[v_off + 2]
    };
    real_t f_rb[3] = {
        -(ka * dx[0] + ca * dv[0]),
        -(ka * dx[1] + ca * dv[1]),
        -(ka * dx[2] + ca * dv[2])
    };

    real_t bar_w_f[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bar_w_t[3] = {R(0.0), R(0.0), R(0.0)};
    if (has_grad_w) {
        const real_t* gw = grad_wrench_tc + b_idx * 6;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            bar_w_f[r] = inv_n_sub * gw[r];
            bar_w_t[r] = inv_n_sub * gw[3 + r];
        }
    }

    real_t bar_r_w[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bar_f_rb[3] = {bar_w_f[0], bar_w_f[1], bar_w_f[2]};
    cross3_bwd(r_w, f_rb, bar_w_t, bar_r_w, bar_f_rb);

    real_t bar_f_att[3] = {
        bar_f_tot[v_off + 0] - bar_f_rb[0],
        bar_f_tot[v_off + 1] - bar_f_rb[1],
        bar_f_tot[v_off + 2] - bar_f_rb[2]
    };
    real_t bar_dx[3] = {ka * bar_f_att[0], ka * bar_f_att[1], ka * bar_f_att[2]};
    real_t bar_dv[3] = {ca * bar_f_att[0], ca * bar_f_att[1], ca * bar_f_att[2]};

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(bar_x_prev + v_off + r, -bar_dx[r]);
        atomic_add_real(bar_v_prev + v_off + r, -bar_dv[r]);
        bar_r_w[r] += bar_dx[r];
    }

    real_t bar_bv_ang[3] = {R(0.0), R(0.0), R(0.0)};
    cross3_bwd(bv + 3, r_w, bar_dv, bar_bv_ang, bar_r_w);

    if (need_bx) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            atomic_add_real(grad_body_x_tc + b_idx * 3 + r, bar_dx[r]);
        }
    }
    if (need_bv) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            atomic_add_real(grad_body_v_tc + b_idx * 6 + r,     bar_dv[r]);
            atomic_add_real(grad_body_v_tc + b_idx * 6 + 3 + r, bar_bv_ang[r]);
        }
    }
    if (need_bq) {
        real_t bar_bq[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
        real_t dummy3[3] = {R(0.0), R(0.0), R(0.0)};
        qrot_bwd(bq, r_loc, bar_r_w, bar_bq, dummy3);
        real_t bar_bq_raw[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
        unit4_bwd(bq_raw, bq, bar_bq, bar_bq_raw);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            atomic_add_real(grad_body_q_tc + b_idx * 4 + r, bar_bq_raw[r]);
        }
    }
}

extern "C" __global__ void diff_soft_bwd_tet_kernel(
    int B, int V, int T,
    real_t mu, real_t lam_phys, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    int has_e_scale, int need_e_grad,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const real_t* __restrict__ e_scale,
    const real_t* __restrict__ x_s,
    const real_t* __restrict__ v_s,
    const real_t* __restrict__ bar_f_tot,
    real_t* __restrict__ bar_x_prev,
    real_t* __restrict__ bar_v_prev,
    real_t* __restrict__ grad_e_scale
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

    int idx0 = (base + i0) * 3;
    int idx1 = (base + i1) * 3;
    int idx2 = (base + i2) * 3;
    int idx3 = (base + i3) * 3;

    const real_t* x0 = x_s + idx0;
    const real_t* x1 = x_s + idx1;
    const real_t* x2 = x_s + idx2;
    const real_t* x3 = x_s + idx3;
    const real_t* v0 = v_s + idx0;
    const real_t* v1 = v_s + idx1;
    const real_t* v2 = v_s + idx2;
    const real_t* v3 = v_s + idx3;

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

    real_t f0[3] = {F[0], F[3], F[6]};
    real_t f1[3] = {F[1], F[4], F[7]};
    real_t f2[3] = {F[2], F[5], F[8]};
    real_t c0[3], c1[3], c2[3];
    cross3(f1, f2, c0);
    cross3(f2, f0, c1);
    cross3(f0, f1, c2);
    real_t J = dot3(f0, c0);

    real_t es_raw = has_e_scale ? e_scale[tid] : R(1.0);
    real_t e_eff = (es_raw > R(1e-6)) ? es_raw : R(1e-6);
    real_t mu_e = e_eff * mu;
    real_t lam_phys_e = e_eff * lam_phys;
    real_t lam_snh_e = e_eff * lam_snh;

    // Pull back nodal force cotangents: bar_P = -vol * [df1, df2, df3] * Bm
    real_t vol = V0[t];
    real_t df1[3], df2[3], df3[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        real_t bf0 = bar_f_tot[idx0 + r];
        df1[r] = bar_f_tot[idx1 + r] - bf0;
        df2[r] = bar_f_tot[idx2 + r] - bf0;
        df3[r] = bar_f_tot[idx3 + r] - bf0;
    }
    real_t bar_P[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_P[r * 3 + c] = -vol * (df1[r] * Bmt[0 * 3 + c] + df2[r] * Bmt[1 * 3 + c] + df3[r] * Bmt[2 * 3 + c]);
        }
    }

    real_t bar_F[9] = {
        mu_e * bar_P[0], mu_e * bar_P[1], mu_e * bar_P[2],
        mu_e * bar_P[3], mu_e * bar_P[4], mu_e * bar_P[5],
        mu_e * bar_P[6], mu_e * bar_P[7], mu_e * bar_P[8]
    };
    real_t bar_Fdot[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};

    real_t bp0[3] = {bar_P[0], bar_P[3], bar_P[6]};
    real_t bp1[3] = {bar_P[1], bar_P[4], bar_P[7]};
    real_t bp2[3] = {bar_P[2], bar_P[5], bar_P[8]};
    real_t bar_jc = dot3(bp0, c0) + dot3(bp1, c1) + dot3(bp2, c2);
    real_t bar_J = lam_snh_e * bar_jc;

    real_t bar_e_eff = R(0.0);
    if (need_e_grad) {
        real_t p_dot_f = R(0.0);
        #pragma unroll
        for (int k = 0; k < 9; ++k) p_dot_f += bar_P[k] * F[k];
        bar_e_eff += mu * p_dot_f + lam_snh * (J - alpha_snh) * bar_jc;
    }

    real_t jc = lam_snh_e * (J - alpha_snh);
    real_t bc0[3] = {jc * bp0[0] + bar_J * f0[0], jc * bp0[1] + bar_J * f0[1], jc * bp0[2] + bar_J * f0[2]};
    real_t bc1[3] = {jc * bp1[0],                 jc * bp1[1],                 jc * bp1[2]};
    real_t bc2[3] = {jc * bp2[0],                 jc * bp2[1],                 jc * bp2[2]};
    real_t bf0_v[3] = {bar_J * c0[0], bar_J * c0[1], bar_J * c0[2]};
    real_t bf1_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bf2_v[3] = {R(0.0), R(0.0), R(0.0)};
    cross3_bwd(f1, f2, bc0, bf1_v, bf2_v);
    cross3_bwd(f2, f0, bc1, bf2_v, bf0_v);
    cross3_bwd(f0, f1, bc2, bf0_v, bf1_v);
    bar_F[0] += bf0_v[0]; bar_F[3] += bf0_v[1]; bar_F[6] += bf0_v[2];
    bar_F[1] += bf1_v[0]; bar_F[4] += bf1_v[1]; bar_F[7] += bf1_v[2];
    bar_F[2] += bf2_v[0]; bar_F[5] += bf2_v[1]; bar_F[8] += bf2_v[2];

    if (kelvin_beta > R(0.0)) {
        real_t bm_n2 = R(0.0);
        #pragma unroll
        for (int k = 0; k < 9; ++k) bm_n2 += Bmt[k] * Bmt[k];
        real_t m_min = r_min(r_min(m_v[i0], m_v[i1]), r_min(m_v[i2], m_v[i3]));
        real_t k_est = vol * (lam_snh_e + R(2.0) * mu_e) * r_max(bm_n2, R(1e-12));
        real_t beta_cap = R(0.06) * m_min / r_max(dt_sub * k_est, R(1e-12));
        bool is_capped = (kelvin_beta > beta_cap);
        real_t beta_eff = is_capped ? beta_cap : kelvin_beta;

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
        real_t mu_d = beta_eff * mu_e;
        real_t lam_d = beta_eff * lam_phys_e;
        real_t Sd[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) Sd[k] = R(2.0) * mu_d * Edot[k];
        Sd[0] += lam_d * tr_ed;
        Sd[4] += lam_d * tr_ed;
        Sd[8] += lam_d * tr_ed;

        // bar_F += bar_P * Sd^T (Sd is symmetric)
        // bar_Sd = F^T * bar_P
        real_t bar_Sd[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_F[r * 3 + c] += bar_P[r * 3 + 0] * Sd[0 * 3 + c]
                                  + bar_P[r * 3 + 1] * Sd[1 * 3 + c]
                                  + bar_P[r * 3 + 2] * Sd[2 * 3 + c];
                bar_Sd[r * 3 + c] = F[0 * 3 + r] * bar_P[0 * 3 + c]
                                  + F[1 * 3 + r] * bar_P[1 * 3 + c]
                                  + F[2 * 3 + r] * bar_P[2 * 3 + c];
            }
        }

        real_t bar_Sd_sym[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_Sd_sym[r * 3 + c] = R(0.5) * (bar_Sd[r * 3 + c] + bar_Sd[c * 3 + r]);
            }
        }
        real_t tr_bsd = bar_Sd_sym[0] + bar_Sd_sym[4] + bar_Sd_sym[8];
        real_t bar_Edot[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) bar_Edot[k] = R(2.0) * mu_d * bar_Sd_sym[k];
        bar_Edot[0] += lam_d * tr_bsd;
        bar_Edot[4] += lam_d * tr_bsd;
        bar_Edot[8] += lam_d * tr_bsd;

        if (need_e_grad && !is_capped) {
            real_t bsd_dot_ed = R(0.0);
            #pragma unroll
            for (int k = 0; k < 9; ++k) bsd_dot_ed += bar_Sd_sym[k] * Edot[k];
            bar_e_eff += kelvin_beta * (mu * R(2.0) * bsd_dot_ed + lam_phys * tr_bsd * tr_ed);
        }

        // Pull back Edot = 0.5*(F^T Fdot + Fdot^T F):
        // bar_F += Fdot * bar_Edot, bar_Fdot += F * bar_Edot
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_F[r * 3 + c] += Fdot[r * 3 + 0] * bar_Edot[0 * 3 + c]
                                  + Fdot[r * 3 + 1] * bar_Edot[1 * 3 + c]
                                  + Fdot[r * 3 + 2] * bar_Edot[2 * 3 + c];
                bar_Fdot[r * 3 + c] += F[r * 3 + 0] * bar_Edot[0 * 3 + c]
                                     + F[r * 3 + 1] * bar_Edot[1 * 3 + c]
                                     + F[r * 3 + 2] * bar_Edot[2 * 3 + c];
            }
        }
    }

    // bar_Ds = bar_F * Bm^T, bar_dDs = bar_Fdot * Bm^T
    real_t bx1[3], bx2[3], bx3[3], bx0[3];
    real_t bv1[3], bv2[3], bv3[3], bv0[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        bx1[r] = bar_F[r * 3 + 0] * Bmt[0 * 3 + 0] + bar_F[r * 3 + 1] * Bmt[0 * 3 + 1] + bar_F[r * 3 + 2] * Bmt[0 * 3 + 2];
        bx2[r] = bar_F[r * 3 + 0] * Bmt[1 * 3 + 0] + bar_F[r * 3 + 1] * Bmt[1 * 3 + 1] + bar_F[r * 3 + 2] * Bmt[1 * 3 + 2];
        bx3[r] = bar_F[r * 3 + 0] * Bmt[2 * 3 + 0] + bar_F[r * 3 + 1] * Bmt[2 * 3 + 1] + bar_F[r * 3 + 2] * Bmt[2 * 3 + 2];
        bx0[r] = -(bx1[r] + bx2[r] + bx3[r]);

        bv1[r] = bar_Fdot[r * 3 + 0] * Bmt[0 * 3 + 0] + bar_Fdot[r * 3 + 1] * Bmt[0 * 3 + 1] + bar_Fdot[r * 3 + 2] * Bmt[0 * 3 + 2];
        bv2[r] = bar_Fdot[r * 3 + 0] * Bmt[1 * 3 + 0] + bar_Fdot[r * 3 + 1] * Bmt[1 * 3 + 1] + bar_Fdot[r * 3 + 2] * Bmt[1 * 3 + 2];
        bv3[r] = bar_Fdot[r * 3 + 0] * Bmt[2 * 3 + 0] + bar_Fdot[r * 3 + 1] * Bmt[2 * 3 + 1] + bar_Fdot[r * 3 + 2] * Bmt[2 * 3 + 2];
        bv0[r] = -(bv1[r] + bv2[r] + bv3[r]);
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        atomic_add_real(bar_x_prev + idx0 + r, bx0[r]);
        atomic_add_real(bar_x_prev + idx1 + r, bx1[r]);
        atomic_add_real(bar_x_prev + idx2 + r, bx2[r]);
        atomic_add_real(bar_x_prev + idx3 + r, bx3[r]);
        atomic_add_real(bar_v_prev + idx0 + r, bv0[r]);
        atomic_add_real(bar_v_prev + idx1 + r, bv1[r]);
        atomic_add_real(bar_v_prev + idx2 + r, bv2[r]);
        atomic_add_real(bar_v_prev + idx3 + r, bv3[r]);
    }

    if (need_e_grad && has_e_scale && (es_raw > R(1e-6))) {
        atomic_add_real(grad_e_scale + tid, bar_e_eff);
    }
}

extern "C" __global__ void diff_soft_bwd_ext_f_kernel(
    int B, int V,
    const real_t* __restrict__ bar_f_tot,
    real_t* __restrict__ grad_ext_f_step
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    grad_ext_f_step[off + 0] += bar_f_tot[off + 0];
    grad_ext_f_step[off + 1] += bar_f_tot[off + 1];
    grad_ext_f_step[off + 2] += bar_f_tot[off + 2];
}
"""


def _generate_diff_soft_cuda_source(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    """Build complete NVRTC CUDA source for forward + analytical adjoint 3D SoftTet FEM."""
    sdf_cg = _DiffSdfCodegen()
    sdf_code, sdf_vals = sdf_cg.emit(world)
    if 'auto at = [&]' in sdf_code:
        # Strict sm_120 zero-lambda compliance even when VoxelGridSDF is used
        sdf_code = (
            sdf_code
            .replace(
                'auto at = [&](int ix, int iy, int iz) -> real_t { return g[(ix * ny + iy) * nz + iz]; };',
                '#define _FG_VOX_AT(ix, iy, iz) g[((ix) * ny + (iy)) * nz + (iz)]',
            )
            .replace(' at(', ' _FG_VOX_AT(')
            .replace('real_t c0 = c00', '#undef _FG_VOX_AT\n    real_t c0 = c00')
        )

    header = f'#define FG_USE_FP64 {1 if use_fp64 else 0}\n' + _load_common_cuh() + '\n'
    return header + _DIFF_SOFT_BWD_PRIMS_CUH + '\n' + sdf_code + '\n' + _DIFF_SOFT_KERNELS_CU, sdf_vals


# ---------------------------------------------------------------------------
# Autograd Function: Forward Tape + Analytical Reverse-Mode Adjoint
# ---------------------------------------------------------------------------
class _DiffSoftTetRolloutFn(torch.autograd.Function):
    """Differentiable multi-step 3D Stable Neo-Hookean FEM + SDF + rigid attachment rollout."""

    @staticmethod
    def forward(
        ctx: Any,
        solver: DiffSoftTetGpuSolver,
        steps: int,
        n_sub: int,
        ext_per_step: bool,
        x0: torch.Tensor,
        v0: torch.Tensor,
        e_scale: torch.Tensor | None,
        ext_f: torch.Tensor | None,
        body_x: torch.Tensor | None,
        body_q: torch.Tensor | None,
        body_v: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = solver.batch
        V = solver.V
        T = solver.T
        dev = solver.device
        dt_t = solver.dtype
        cs = solver._c_scalar

        T_ctrl = int(steps)
        sub = int(n_sub)
        N_sub = T_ctrl * sub
        dt_sub = solver.dt / float(sub)
        inv_n_sub = 1.0 / float(sub)

        x0_c = x0.contiguous()
        v0_c = v0.contiguous()
        has_e_scale = 1 if e_scale is not None else 0
        e_c = e_scale.contiguous() if e_scale is not None else None
        has_ext_f = 1 if ext_f is not None else 0
        if ext_f is not None:
            ext_c = ext_f.transpose(0, 1).contiguous() if ext_per_step else ext_f.contiguous()
        else:
            ext_c = None

        has_bodies = body_x is not None and body_q is not None and body_v is not None
        N_b = int(body_x.shape[2]) if has_bodies else 0
        N_att = solver.n_attachments if has_bodies else 0
        if has_bodies:
            assert body_x is not None and body_q is not None and body_v is not None
            bx_t = body_x.transpose(0, 1).contiguous()  # [T_ctrl, B, N_b, 3]
            bq_t = body_q.transpose(0, 1).contiguous()  # [T_ctrl, B, N_b, 4]
            bv_t = body_v.transpose(0, 1).contiguous()  # [T_ctrl, B, N_b, 6]
            wrench_t = torch.zeros((T_ctrl, B, N_b, 6), device=dev, dtype=dt_t)
        else:
            bx_t = bq_t = bv_t = None
            wrench_t = torch.empty((T_ctrl, B, 0, 6), device=dev, dtype=dt_t)

        # Save full substep state tape [N_sub + 1, B, V, 3] on GPU for exact analytical adjoint
        x_tape = torch.empty((N_sub + 1, B, V, 3), device=dev, dtype=dt_t)
        v_tape = torch.empty((N_sub + 1, B, V, 3), device=dev, dtype=dt_t)
        x_tape[0].copy_(x0_c)
        v_tape[0].copy_(v0_c)

        f_tot = torch.empty((B, V, 3), device=dev, dtype=dt_t)
        x_traj_t = torch.empty((T_ctrl, B, V, 3), device=dev, dtype=dt_t)
        v_traj_t = torch.empty((T_ctrl, B, V, 3), device=dev, dtype=dt_t)

        total_v = B * V
        total_t = B * T
        total_a = B * N_att
        v_blocks = (total_v + solver.BLOCK_THREADS - 1) // solver.BLOCK_THREADS
        t_blocks = (total_t + solver.BLOCK_THREADS - 1) // solver.BLOCK_THREADS
        a_blocks = (total_a + solver.BLOCK_THREADS - 1) // solver.BLOCK_THREADS
        has_pins = 1 if solver._pin_mask is not None else 0

        gx, gy, gz = solver.gravity
        mod = solver._mod
        for s in range(N_sub):
            tc = s // sub
            x_s = x_tape[s]
            v_s = v_tape[s]
            x_np1 = x_tape[s + 1]
            v_np1 = v_tape[s + 1]
            ext_step = ext_c[tc] if (has_ext_f and ext_per_step and ext_c is not None) else ext_c

            if total_v > 0:
                mod.launch(
                    'diff_soft_fwd_init_force_kernel',
                    (v_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V),
                        cs(gx), cs(gy), cs(gz), ctypes.c_int(has_ext_f),
                        _ptr(solver.vertex_mass), _ptr(ext_step), _ptr(f_tot),
                    ],
                )
            if total_t > 0:
                mod.launch(
                    'diff_soft_fwd_tet_kernel',
                    (t_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V), ctypes.c_int(T),
                        cs(solver.mu), cs(solver.lam_phys), cs(solver.lam_snh), cs(solver.alpha_snh),
                        cs(solver.kelvin_beta), cs(dt_sub), ctypes.c_int(has_e_scale),
                        _ptr(solver.tets), _ptr(solver._Bm), _ptr(solver.rest_volumes),
                        _ptr(solver.vertex_mass), _ptr(e_c), _ptr(x_s), _ptr(v_s), _ptr(f_tot),
                    ],
                )
            if total_a > 0 and bx_t is not None and bq_t is not None and bv_t is not None:
                mod.launch(
                    'diff_soft_fwd_attach_kernel',
                    (a_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V), ctypes.c_int(N_b), ctypes.c_int(N_att),
                        cs(inv_n_sub), cs(dt_sub),
                        _ptr(solver.vertex_mass),
                        _ptr(solver._att_v), _ptr(solver._att_b), _ptr(solver._att_off),
                        _ptr(solver._att_k), _ptr(solver._att_c),
                        _ptr(bx_t[tc]), _ptr(bq_t[tc]), _ptr(bv_t[tc]),
                        _ptr(x_s), _ptr(v_s), _ptr(f_tot), _ptr(wrench_t[tc]),
                    ],
                )
            if total_v > 0:
                mod.launch(
                    'diff_soft_fwd_integrate_sdf_kernel',
                    (v_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V),
                        cs(dt_sub), cs(solver.rayleigh_alpha),
                        cs(solver.sdf_k), cs(solver.sdf_c), cs(solver.sdf_mu),
                        cs(solver.sdf_smooth_eps), cs(solver.sdf_v_eps), cs(solver.vertex_radius),
                        ctypes.c_int(has_pins),
                        _ptr(solver.vertex_mass), _ptr(solver._pin_mask), _ptr(solver._pin_pos),
                        _ptr(solver._sdf_buf), _ptr(x_s), _ptr(v_s), _ptr(f_tot),
                        _ptr(x_np1), _ptr(v_np1),
                    ],
                )
            if (s + 1) % sub == 0:
                x_traj_t[tc].copy_(x_np1)
                v_traj_t[tc].copy_(v_np1)

        ctx.solver = solver
        ctx.steps = T_ctrl
        ctx.n_sub = sub
        ctx.ext_per_step = ext_per_step
        ctx.has_e_scale = bool(has_e_scale)
        ctx.has_ext_f = bool(has_ext_f)
        ctx.has_bodies = bool(has_bodies)
        ctx.N_b = N_b
        ctx.N_att = N_att

        dummy = torch.empty((0,), device=dev, dtype=dt_t)
        ctx.save_for_backward(
            x_tape,
            v_tape,
            e_c if e_c is not None else dummy,
            bx_t if bx_t is not None else dummy,
            bq_t if bq_t is not None else dummy,
            bv_t if bv_t is not None else dummy,
        )

        return (
            x_traj_t.transpose(0, 1).contiguous(),
            v_traj_t.transpose(0, 1).contiguous(),
            wrench_t.transpose(0, 1).contiguous(),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_x_traj: torch.Tensor | None,
        grad_v_traj: torch.Tensor | None,
        grad_wrench_traj: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        solver: DiffSoftTetGpuSolver = ctx.solver
        T_ctrl: int = ctx.steps
        sub: int = ctx.n_sub
        ext_per_step: bool = ctx.ext_per_step
        has_e_scale: bool = ctx.has_e_scale
        has_ext_f: bool = ctx.has_ext_f
        has_bodies: bool = ctx.has_bodies
        N_b: int = ctx.N_b
        N_att: int = ctx.N_att

        x_tape, v_tape, e_saved, bx_t, bq_t, bv_t = ctx.saved_tensors
        B, V, T = solver.batch, solver.V, solver.T
        dev, dt_t = solver.device, solver.dtype
        cs = solver._c_scalar
        N_sub = T_ctrl * sub
        dt_sub = solver.dt / float(sub)
        inv_n_sub = 1.0 / float(sub)

        need_x0 = bool(ctx.needs_input_grad[4])
        need_v0 = bool(ctx.needs_input_grad[5])
        need_e = bool(ctx.needs_input_grad[6]) and has_e_scale
        need_ext = bool(ctx.needs_input_grad[7]) and has_ext_f
        need_bx = bool(ctx.needs_input_grad[8]) and has_bodies
        need_bq = bool(ctx.needs_input_grad[9]) and has_bodies
        need_bv = bool(ctx.needs_input_grad[10]) and has_bodies

        gx_traj_t = grad_x_traj.transpose(0, 1).contiguous() if grad_x_traj is not None else None
        gv_traj_t = grad_v_traj.transpose(0, 1).contiguous() if grad_v_traj is not None else None
        gw_traj_t = (
            grad_wrench_traj.transpose(0, 1).contiguous()
            if (grad_wrench_traj is not None and has_bodies and N_b > 0)
            else None
        )

        bar_x_cur = torch.zeros((B, V, 3), device=dev, dtype=dt_t)
        bar_v_cur = torch.zeros((B, V, 3), device=dev, dtype=dt_t)
        bar_x_prev = torch.empty((B, V, 3), device=dev, dtype=dt_t)
        bar_v_prev = torch.empty((B, V, 3), device=dev, dtype=dt_t)
        bar_f_tot = torch.empty((B, V, 3), device=dev, dtype=dt_t)

        grad_e = torch.zeros((B, T), device=dev, dtype=dt_t) if need_e else None
        if need_ext:
            grad_ext_t = (
                torch.zeros((T_ctrl, B, V, 3), device=dev, dtype=dt_t)
                if ext_per_step
                else torch.zeros((B, V, 3), device=dev, dtype=dt_t)
            )
        else:
            grad_ext_t = None

        grad_bx_t = torch.zeros((T_ctrl, B, N_b, 3), device=dev, dtype=dt_t) if need_bx else None
        grad_bq_t = torch.zeros((T_ctrl, B, N_b, 4), device=dev, dtype=dt_t) if need_bq else None
        grad_bv_t = torch.zeros((T_ctrl, B, N_b, 6), device=dev, dtype=dt_t) if need_bv else None

        total_v = B * V
        total_t = B * T
        total_a = B * N_att
        v_blocks = (total_v + solver.BLOCK_THREADS - 1) // solver.BLOCK_THREADS
        t_blocks = (total_t + solver.BLOCK_THREADS - 1) // solver.BLOCK_THREADS
        a_blocks = (total_a + solver.BLOCK_THREADS - 1) // solver.BLOCK_THREADS
        has_pins = 1 if solver._pin_mask is not None else 0
        e_ptr = _ptr(e_saved) if has_e_scale else ctypes.c_void_p(0)
        mod = solver._mod

        for s in range(N_sub - 1, -1, -1):
            tc = s // sub
            if (s + 1) % sub == 0:
                if gx_traj_t is not None:
                    bar_x_cur.add_(gx_traj_t[tc])
                if gv_traj_t is not None:
                    bar_v_cur.add_(gv_traj_t[tc])

            x_s = x_tape[s]
            v_s = v_tape[s]

            if total_v > 0:
                mod.launch(
                    'diff_soft_bwd_integrate_sdf_kernel',
                    (v_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V),
                        cs(dt_sub), cs(solver.rayleigh_alpha),
                        cs(solver.sdf_k), cs(solver.sdf_c), cs(solver.sdf_mu),
                        cs(solver.sdf_smooth_eps), cs(solver.sdf_v_eps), cs(solver.vertex_radius),
                        ctypes.c_int(has_pins),
                        _ptr(solver.vertex_mass), _ptr(solver._pin_mask), _ptr(solver._sdf_buf),
                        _ptr(x_s), _ptr(v_s),
                        _ptr(bar_x_cur), _ptr(bar_v_cur),
                        _ptr(bar_x_prev), _ptr(bar_v_prev), _ptr(bar_f_tot),
                    ],
                )
            if total_a > 0 and has_bodies:
                gw_step = gw_traj_t[tc] if gw_traj_t is not None else None
                gbx_step = grad_bx_t[tc] if grad_bx_t is not None else None
                gbq_step = grad_bq_t[tc] if grad_bq_t is not None else None
                gbv_step = grad_bv_t[tc] if grad_bv_t is not None else None
                mod.launch(
                    'diff_soft_bwd_attach_kernel',
                    (a_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V), ctypes.c_int(N_b), ctypes.c_int(N_att),
                        cs(inv_n_sub), cs(dt_sub),
                        ctypes.c_int(1 if gw_step is not None else 0),
                        ctypes.c_int(1 if need_bx else 0),
                        ctypes.c_int(1 if need_bq else 0),
                        ctypes.c_int(1 if need_bv else 0),
                        _ptr(solver.vertex_mass),
                        _ptr(solver._att_v), _ptr(solver._att_b), _ptr(solver._att_off),
                        _ptr(solver._att_k), _ptr(solver._att_c),
                        _ptr(bx_t[tc]), _ptr(bq_t[tc]), _ptr(bv_t[tc]),
                        _ptr(x_s), _ptr(v_s),
                        _ptr(bar_f_tot), _ptr(gw_step),
                        _ptr(bar_x_prev), _ptr(bar_v_prev),
                        _ptr(gbx_step), _ptr(gbq_step), _ptr(gbv_step),
                    ],
                )
            if total_t > 0:
                mod.launch(
                    'diff_soft_bwd_tet_kernel',
                    (t_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(B), ctypes.c_int(V), ctypes.c_int(T),
                        cs(solver.mu), cs(solver.lam_phys), cs(solver.lam_snh), cs(solver.alpha_snh),
                        cs(solver.kelvin_beta), cs(dt_sub),
                        ctypes.c_int(1 if has_e_scale else 0),
                        ctypes.c_int(1 if need_e else 0),
                        _ptr(solver.tets), _ptr(solver._Bm), _ptr(solver.rest_volumes),
                        _ptr(solver.vertex_mass), e_ptr,
                        _ptr(x_s), _ptr(v_s), _ptr(bar_f_tot),
                        _ptr(bar_x_prev), _ptr(bar_v_prev), _ptr(grad_e),
                    ],
                )
            if need_ext and total_v > 0 and grad_ext_t is not None:
                gext_step = grad_ext_t[tc] if ext_per_step else grad_ext_t
                mod.launch(
                    'diff_soft_bwd_ext_f_kernel',
                    (v_blocks, 1, 1), (solver.BLOCK_THREADS, 1, 1),
                    [ctypes.c_int(B), ctypes.c_int(V), _ptr(bar_f_tot), _ptr(gext_step)],
                )

            bar_x_cur, bar_x_prev = bar_x_prev, bar_x_cur
            bar_v_cur, bar_v_prev = bar_v_prev, bar_v_cur

        out_ext = None
        if grad_ext_t is not None:
            out_ext = grad_ext_t.transpose(0, 1).contiguous() if ext_per_step else grad_ext_t

        return (
            None,  # solver
            None,  # steps
            None,  # n_sub
            None,  # ext_per_step
            bar_x_cur if need_x0 else None,
            bar_v_cur if need_v0 else None,
            grad_e,
            out_ext,
            grad_bx_t.transpose(0, 1).contiguous() if grad_bx_t is not None else None,
            grad_bq_t.transpose(0, 1).contiguous() if grad_bq_t is not None else None,
            grad_bv_t.transpose(0, 1).contiguous() if grad_bv_t is not None else None,
        )


# ---------------------------------------------------------------------------
# DiffSoftTetGpuSolver
# ---------------------------------------------------------------------------
class DiffSoftTetGpuSolver:
    """Differentiable NVRTC GPU 3D Stable Neo-Hookean tetrahedral FEM solver.

    Combines a full forward substep tape with exact analytical reverse-mode
    adjoint kernels for:
      * Heterogeneous per-tetrahedron stiffness multipliers ``e_scale [B, T]``
      * Stable Neo-Hookean PK1 stress + cofactor volume term
      * Frame-invariant Kelvin-Voigt strain-rate damping & Rayleigh damping
      * Smooth $C^1$ Huber-hinge SDF normal contact & $C^\\infty$ tanh friction
      * Compliant Rigid-Soft Bonded Attachments ``(k_attach, c_attach)`` with
        exact Newton's 3rd law wrenches onto rigid bodies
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
        substeps: int = 8,
        youngs_modulus: float = 5e4,
        poisson_ratio: float = 0.35,
        density: float = 1100.0,
        rayleigh_alpha: float = 1.0,
        kelvin_beta: float = 0.002,
        sdf_k: float = 8000.0,
        sdf_c: float = 20.0,
        sdf_mu: float = 0.6,
        sdf_smooth_eps: float = 5e-4,
        sdf_v_eps: float = 0.02,
        vertex_radius: float = 0.002,
        k_attach: float = 2e4,
        c_attach: float = 20.0,
        attach_vertex_ids: torch.Tensor | Sequence[int] | None = None,
        attach_body_ids: torch.Tensor | Sequence[int] | None = None,
        attach_local_offsets: torch.Tensor | Sequence[Sequence[float]] | None = None,
        gravity: tuple[float, float, float] | None = None,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if not is_diff_soft_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for DiffSoftTetGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if not (-0.99 < float(poisson_ratio) < 0.499):
            raise ValueError(f'poisson_ratio must lie in (-0.99, 0.499), got {poisson_ratio}')

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
        self.device = dev
        self.dtype = dtype
        self.batch = int(batch)
        if self.batch <= 0:
            raise ValueError(f'batch must be >= 1, got {self.batch}')
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.gravity = tuple(float(g) for g in (gravity if gravity is not None else self.world.gravity_m_s2))

        self.youngs_modulus = float(youngs_modulus)
        self.poisson_ratio = float(poisson_ratio)
        self.density = float(density)
        self.mu = self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))
        self.lam_phys = (
            self.youngs_modulus * self.poisson_ratio
            / ((1.0 + self.poisson_ratio) * (1.0 - 2.0 * self.poisson_ratio))
        )
        self.lam_snh = self.lam_phys + self.mu
        self.alpha_snh = 1.0 + self.mu / self.lam_snh

        self.rayleigh_alpha = float(rayleigh_alpha)
        self.kelvin_beta = float(kelvin_beta)
        self.sdf_k = float(sdf_k)
        self.sdf_c = float(sdf_c)
        self.sdf_mu = float(sdf_mu)
        self.sdf_smooth_eps = max(0.0, float(sdf_smooth_eps))
        self.sdf_v_eps = max(1e-5, float(sdf_v_eps))
        self.vertex_radius = float(vertex_radius)
        self.k_attach = float(k_attach)
        self.c_attach = float(c_attach)

        # Precompute exact FP64 rest geometry, Bm, volumes & lumped masses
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
        Dm = torch.stack((v1 - v0, v2 - v0, v3 - v0), dim=-1)
        vol = torch.linalg.det(Dm) / 6.0
        if (vol <= 1e-15).any():
            raise ValueError('Degenerate tetrahedron with non-positive rest volume detected')
        Bm = torch.linalg.inv(Dm).reshape(self.T, 9)

        m_v = torch.zeros((self.V,), dtype=torch.float64)
        tet_m = 0.25 * self.density * vol
        for k in range(4):
            m_v.index_add_(0, t_long[:, k], tet_m)
        m_v = m_v.clamp_min(1e-9)

        self.rest_verts = v64.to(device=self.device, dtype=self.dtype).contiguous()
        self.tets = t_i32.to(device=self.device).contiguous()
        self._surface_faces = extract_tet_surface_faces(t_i32).to(device=self.device).contiguous()
        self._Bm = Bm.to(device=self.device, dtype=self.dtype).contiguous()
        self.rest_volumes = vol.to(device=self.device, dtype=self.dtype).contiguous()
        self.vertex_mass = m_v.to(device=self.device, dtype=self.dtype).contiguous()

        self._pin_mask: torch.Tensor | None = None
        self._pin_pos: torch.Tensor | None = None

        self.n_attachments: int = 0
        self._att_v: torch.Tensor | None = None
        self._att_b: torch.Tensor | None = None
        self._att_off: torch.Tensor | None = None
        self._att_k: torch.Tensor | None = None
        self._att_c: torch.Tensor | None = None
        if attach_vertex_ids is not None and attach_body_ids is not None and attach_local_offsets is not None:
            self.attach_to_rigid_bodies(attach_vertex_ids, attach_body_ids, attach_local_offsets)

        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_diff_soft_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        with torch.cuda.device(self.device):
            self._mod = _compile_diff_soft_module(
                src,
                'fg_diff_soft_tet_v2',
                use_fp64=use_fp64,
                kernel_names=(
                    'diff_soft_fwd_init_force_kernel',
                    'diff_soft_fwd_tet_kernel',
                    'diff_soft_fwd_attach_kernel',
                    'diff_soft_fwd_integrate_sdf_kernel',
                    'diff_soft_bwd_integrate_sdf_kernel',
                    'diff_soft_bwd_attach_kernel',
                    'diff_soft_bwd_tet_kernel',
                    'diff_soft_bwd_ext_f_kernel',
                ),
            )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float

    @property
    def has_rigid_attachments(self) -> bool:
        """Return True when compliant rigid-soft bonded attachments are registered."""
        return self.n_attachments > 0

    @property
    def surface_faces(self) -> torch.Tensor:
        """Outward-CCW boundary surface triangle indices ``[F_surf, 3]`` (int32)."""
        return self._surface_faces

    def initial_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return default rest state ``(x0 [B, V, 3], v0 [B, V, 3])``."""
        x0 = self.rest_verts[None].expand(self.batch, self.V, 3).clone().contiguous()
        v0 = torch.zeros((self.batch, self.V, 3), device=self.device, dtype=self.dtype)
        if self._pin_mask is not None and self._pin_pos is not None:
            m = self._pin_mask.bool()[..., None]
            x0 = torch.where(m, self._pin_pos, x0)
        return x0, v0

    def set_pins(
        self,
        pin_mask: torch.Tensor | None,
        pin_pos: torch.Tensor | None = None,
    ) -> None:
        """Pin selected vertices (``[V]`` or ``[B, V]``) to fixed positions."""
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
            self._pin_pos = self.rest_verts[None].expand(self.batch, self.V, 3).clone().contiguous()
        else:
            pp = torch.as_tensor(pin_pos, device=self.device, dtype=self.dtype)
            if pp.ndim == 2:
                pp = pp[None].expand(self.batch, -1, -1)
            if pp.shape != (self.batch, self.V, 3):
                raise ValueError(f'pin_pos must have shape (V, 3) or (B, V, 3), got {tuple(pp.shape)}')
            self._pin_pos = pp.contiguous()

    def attach_to_rigid_bodies(
        self,
        vertex_ids: torch.Tensor | Sequence[int],
        body_ids: torch.Tensor | Sequence[int],
        local_offsets: torch.Tensor | Sequence[Sequence[float]],
        *,
        k_attach: torch.Tensor | float | None = None,
        c_attach: torch.Tensor | float | None = None,
    ) -> None:
        """Register compliant spring-damper rigid-soft bonded attachments."""
        v_t = torch.as_tensor(vertex_ids, device=self.device, dtype=torch.int32).reshape(-1).contiguous()
        b_t = torch.as_tensor(body_ids, device=self.device, dtype=torch.int32).reshape(-1).contiguous()
        off_t = torch.as_tensor(local_offsets, device=self.device, dtype=self.dtype).reshape(-1, 3).contiguous()
        n = int(v_t.numel())
        if int(b_t.numel()) != n or int(off_t.shape[0]) != n:
            raise ValueError(
                f'Attachment shapes mismatch: vertex_ids={n}, body_ids={b_t.numel()}, local_offsets={off_t.shape}'
            )
        if n == 0:
            self.clear_rigid_attachments()
            return
        if int(v_t.min().item()) < 0 or int(v_t.max().item()) >= self.V:
            raise ValueError(f'vertex_ids out of range [0, {self.V})')
        if int(b_t.min().item()) < 0:
            raise ValueError('body_ids must be non-negative')

        k_val = self.k_attach if k_attach is None else k_attach
        c_val = self.c_attach if c_attach is None else c_attach
        k_t = (
            torch.full((n,), float(k_val), device=self.device, dtype=self.dtype)
            if isinstance(k_val, (int, float))
            else torch.as_tensor(k_val, device=self.device, dtype=self.dtype).reshape(n).contiguous()
        )
        c_t = (
            torch.full((n,), float(c_val), device=self.device, dtype=self.dtype)
            if isinstance(c_val, (int, float))
            else torch.as_tensor(c_val, device=self.device, dtype=self.dtype).reshape(n).contiguous()
        )
        self.n_attachments = n
        self._att_v = v_t
        self._att_b = b_t
        self._att_off = off_t
        self._att_k = k_t
        self._att_c = c_t

    def clear_rigid_attachments(self) -> None:
        """Remove all registered rigid-soft bonded attachments."""
        self.n_attachments = 0
        self._att_v = None
        self._att_b = None
        self._att_off = None
        self._att_k = None
        self._att_c = None

    def _normalize_xv(
        self,
        x0: torch.Tensor | None,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, V = self.batch, self.V
        if x0 is None:
            x_out = self.rest_verts[None].expand(B, V, 3).clone()
        else:
            x_out = x0.to(device=self.device, dtype=self.dtype)
            if x_out.ndim == 2:
                x_out = x_out[None].expand(B, V, 3)
            if tuple(x_out.shape) != (B, V, 3):
                raise ValueError(f'x0 must have shape (B={B}, V={V}, 3), got {tuple(x_out.shape)}')
        if v0 is None:
            v_out = torch.zeros((B, V, 3), device=self.device, dtype=self.dtype)
        else:
            v_out = v0.to(device=self.device, dtype=self.dtype)
            if v_out.ndim == 2:
                v_out = v_out[None].expand(B, V, 3)
            if tuple(v_out.shape) != (B, V, 3):
                raise ValueError(f'v0 must have shape (B={B}, V={V}, 3), got {tuple(v_out.shape)}')
        return x_out, v_out

    def _normalize_e_scale(self, e_scale: torch.Tensor | float | None) -> torch.Tensor | None:
        if e_scale is None:
            return None
        B, T = self.batch, self.T
        if isinstance(e_scale, (int, float)):
            return torch.full((B, T), float(e_scale), device=self.device, dtype=self.dtype)
        es = e_scale.to(device=self.device, dtype=self.dtype)
        if es.ndim == 0:
            return es.reshape(1, 1).expand(B, T)
        if es.ndim == 1:
            if es.shape[0] == T:
                return es[None, :].expand(B, T)
            if es.shape[0] == B:
                return es[:, None].expand(B, T)
            raise ValueError(f'1D e_scale must have length T={T} or B={B}, got {es.shape[0]}')
        if tuple(es.shape) != (B, T):
            raise ValueError(f'e_scale must have shape (B={B}, T={T}), got {tuple(es.shape)}')
        return es

    def _normalize_ext_f(
        self,
        ext_f: torch.Tensor | None,
        steps: int,
    ) -> tuple[torch.Tensor | None, bool]:
        if ext_f is None:
            return None, False
        B, V = self.batch, self.V
        ef = ext_f.to(device=self.device, dtype=self.dtype)
        if ef.ndim == 2:
            if tuple(ef.shape) != (V, 3):
                raise ValueError(f'2D ext_f must have shape (V={V}, 3), got {tuple(ef.shape)}')
            return ef[None].expand(B, V, 3), False
        if ef.ndim == 3:
            if tuple(ef.shape) != (B, V, 3):
                raise ValueError(f'3D ext_f must have shape (B={B}, V={V}, 3), got {tuple(ef.shape)}')
            return ef, False
        if ef.ndim == 4:
            if tuple(ef.shape) != (B, steps, V, 3):
                raise ValueError(f'4D ext_f must have shape (B={B}, steps={steps}, V={V}, 3), got {tuple(ef.shape)}')
            return ef, True
        raise ValueError(f'ext_f must have 2, 3, or 4 dims, got {ef.ndim}')

    def _normalize_bodies(
        self,
        body_x: torch.Tensor | None,
        body_q: torch.Tensor | None,
        body_v: torch.Tensor | None,
        steps: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if body_x is None:
            return None, None, None
        B = self.batch
        bx = body_x.to(device=self.device, dtype=self.dtype)
        bx_time_varying = False
        if bx.ndim == 2:
            N_b = int(bx.shape[0])
            bx_4d = bx[None, None].expand(B, steps, N_b, 3)
        elif bx.ndim == 3:
            if int(bx.shape[0]) != B or int(bx.shape[2]) != 3:
                raise ValueError(f'3D body_x must have shape (B={B}, N_b, 3), got {tuple(bx.shape)}')
            N_b = int(bx.shape[1])
            bx_4d = bx[:, None].expand(B, steps, N_b, 3)
        elif bx.ndim == 4:
            if int(bx.shape[0]) != B or int(bx.shape[1]) != steps or int(bx.shape[3]) != 3:
                raise ValueError(
                    f'4D body_x must have shape (B={B}, steps={steps}, N_b, 3), got {tuple(bx.shape)}'
                )
            N_b = int(bx.shape[2])
            bx_4d = bx
            bx_time_varying = True
        else:
            raise ValueError(f'body_x must have 2, 3, or 4 dims, got {bx.ndim}')

        if body_q is None:
            id_q = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device, dtype=self.dtype)
            bq_4d = id_q.reshape(1, 1, 1, 4).expand(B, steps, N_b, 4)
            bq_time_varying = False
        else:
            bq = body_q.to(device=self.device, dtype=self.dtype)
            bq_time_varying = False
            if bq.ndim == 2:
                if tuple(bq.shape) != (N_b, 4):
                    raise ValueError(f'2D body_q must have shape (N_b={N_b}, 4), got {tuple(bq.shape)}')
                bq_4d = bq[None, None].expand(B, steps, N_b, 4)
            elif bq.ndim == 3:
                if tuple(bq.shape) != (B, N_b, 4):
                    raise ValueError(f'3D body_q must have shape (B={B}, N_b={N_b}, 4), got {tuple(bq.shape)}')
                bq_4d = bq[:, None].expand(B, steps, N_b, 4)
            elif bq.ndim == 4:
                if tuple(bq.shape) != (B, steps, N_b, 4):
                    raise ValueError(
                        f'4D body_q must have shape (B={B}, steps={steps}, N_b={N_b}, 4), got {tuple(bq.shape)}'
                    )
                bq_4d = bq
                bq_time_varying = True
            else:
                raise ValueError(f'body_q must have 2, 3, or 4 dims, got {bq.ndim}')

        if body_v is not None:
            bv = body_v.to(device=self.device, dtype=self.dtype)
            if bv.ndim == 2:
                bv_4d = bv[None, None].expand(B, steps, N_b, 6)
            elif bv.ndim == 3:
                if tuple(bv.shape) != (B, N_b, 6):
                    raise ValueError(f'3D body_v must have shape (B={B}, N_b={N_b}, 6), got {tuple(bv.shape)}')
                bv_4d = bv[:, None].expand(B, steps, N_b, 6)
            elif bv.ndim == 4:
                if tuple(bv.shape) != (B, steps, N_b, 6):
                    raise ValueError(
                        f'4D body_v must have shape (B={B}, steps={steps}, N_b={N_b}, 6), got {tuple(bv.shape)}'
                    )
                bv_4d = bv
            else:
                raise ValueError(f'body_v must have 2, 3, or 4 dims, got {bv.ndim}')
        elif (bx_time_varying or bq_time_varying) and steps > 1:
            # Causal differentiable finite-difference twist from body trajectory
            inv_dt = 1.0 / self.dt
            z_lin = torch.zeros((B, 1, N_b, 3), device=self.device, dtype=self.dtype)
            v_lin = torch.cat((z_lin, (bx_4d[:, 1:] - bx_4d[:, :-1]) * inv_dt), dim=1)
            if bq_time_varying:
                qn = bq_4d / torch.linalg.vector_norm(bq_4d, dim=-1, keepdim=True).clamp_min(1e-12)
                dq = quat_mul(qn[:, 1:], quat_conj(qn[:, :-1]))
                w_ang = torch.cat((z_lin, stable_logq(dq) * inv_dt), dim=1)
            else:
                w_ang = torch.zeros_like(v_lin)
            bv_4d = torch.cat((v_lin, w_ang), dim=-1)
        else:
            bv_4d = torch.zeros((B, steps, N_b, 6), device=self.device, dtype=self.dtype)

        return bx_4d, bq_4d, bv_4d

    def rollout_diff(
        self,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        e_scale: torch.Tensor | float | None = None,
        ext_f: torch.Tensor | None = None,
        body_x: torch.Tensor | None = None,
        body_q: torch.Tensor | None = None,
        steps: int = 1,
        body_v: torch.Tensor | None = None,
        *,
        substeps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``steps`` differentiable FEM steps and return ``(x_traj, v_traj, body_wrench_traj)``."""
        n_steps = int(steps)
        if n_steps < 1:
            raise ValueError(f'steps must be >= 1, got {n_steps}')
        n_sub = max(1, int(self.substeps if substeps is None else substeps))

        x0_n, v0_n = self._normalize_xv(x0, v0)
        es_n = self._normalize_e_scale(e_scale)
        ef_n, ext_per_step = self._normalize_ext_f(ext_f, n_steps)
        bx_n, bq_n, bv_n = self._normalize_bodies(body_x, body_q, body_v, n_steps)

        return _DiffSoftTetRolloutFn.apply(
            self, n_steps, n_sub, ext_per_step,
            x0_n, v0_n, es_n, ef_n, bx_n, bq_n, bv_n,
        )

    def step_diff(
        self,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        e_scale: torch.Tensor | float | None = None,
        ext_f: torch.Tensor | None = None,
        body_x: torch.Tensor | None = None,
        body_q: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        *,
        substeps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single differentiable FEM step returning ``(x_next, v_next, body_wrench)``."""
        x_tr, v_tr, w_tr = self.rollout_diff(
            x0=x0, v0=v0, e_scale=e_scale, ext_f=ext_f,
            body_x=body_x, body_q=body_q, steps=1, body_v=body_v, substeps=substeps,
        )
        return x_tr[:, 0], v_tr[:, 0], w_tr[:, 0]

    def compute_det_f(self, x: torch.Tensor | None = None) -> torch.Tensor:
        """Compute exact per-tetrahedron volume ratio ``det(F)`` ``[B, T]``."""
        x_in = self.rest_verts[None].expand(self.batch, self.V, 3) if x is None else x
        t = self.tets.long()
        x0 = x_in[:, t[:, 0]]
        x1 = x_in[:, t[:, 1]]
        x2 = x_in[:, t[:, 2]]
        x3 = x_in[:, t[:, 3]]
        vol = torch.sum(torch.linalg.cross(x1 - x0, x2 - x0, dim=-1) * (x3 - x0), dim=-1) / 6.0
        return vol / self.rest_volumes[None, :].clamp_min(1e-18)

    def min_det_f(self, x: torch.Tensor | None = None) -> torch.Tensor:
        """Return minimum deformation gradient determinant ``[B]``."""
        return self.compute_det_f(x).amin(dim=-1)


# ---------------------------------------------------------------------------
# SoftRigidCoDesignOptimizer
# ---------------------------------------------------------------------------
@dataclass
class SoftRigidCoDesignResult:
    """Result summary from ``SoftRigidCoDesignOptimizer.run()``."""

    loss_init: float
    loss_final: float
    loss_history: list[float]
    e_scale: torch.Tensor
    body_x_traj: torch.Tensor
    body_q_traj: torch.Tensor
    x_traj: torch.Tensor
    v_traj: torch.Tensor
    body_wrench_traj: torch.Tensor


class SoftRigidCoDesignOptimizer:
    """Jointly optimize per-tet material stiffness ``e_scale`` & rigid trajectory via Adam.

    Reparameterizes per-tet stiffness multipliers via sigmoid bounds
    ``e_scale = e_min + (e_max - e_min) * sigmoid(logits)`` and optimizes
    ``(e_logits, body_x_traj, body_q_raw_traj)`` end-to-end through
    ``DiffSoftTetGpuSolver.rollout_diff``.
    """

    def __init__(
        self,
        solver: DiffSoftTetGpuSolver,
        *,
        steps: int = 10,
        n_bodies: int | None = None,
        e_bounds: tuple[float, float] = (0.2, 5.0),
        init_e_scale: torch.Tensor | float = 1.0,
        init_body_x: torch.Tensor | None = None,
        init_body_q: torch.Tensor | None = None,
        shared_design: bool = True,
        lr_e: float = 0.15,
        lr_x: float = 0.005,
        lr_q: float = 0.02,
        freeze_e_scale: bool = False,
        freeze_traj: bool = False,
        target_verts: torch.Tensor | None = None,
        target_vertex_ids: torch.Tensor | Sequence[int] | None = None,
        wrench_reg: float = 1e-5,
        smooth_reg: float = 1e-2,
        e_reg: float = 1e-4,
        loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        grad_clip: float | None = 10.0,
    ) -> None:
        self.solver = solver
        self.steps = int(steps)
        if self.steps < 1:
            raise ValueError(f'steps must be >= 1, got {self.steps}')
        e_min, e_max = float(e_bounds[0]), float(e_bounds[1])
        if not (0.0 < e_min < e_max):
            raise ValueError(f'Invalid e_bounds={e_bounds}; require 0 < e_min < e_max')
        self.e_bounds: tuple[float, float] = (e_min, e_max)
        self.shared_design = bool(shared_design)
        self.grad_clip = grad_clip
        self.wrench_reg = float(wrench_reg)
        self.smooth_reg = float(smooth_reg)
        self.e_reg = float(e_reg)
        self.loss_fn = loss_fn

        B, T = solver.batch, solver.T
        dev, dt_t = solver.device, solver.dtype

        if n_bodies is not None:
            N_b = int(n_bodies)
        elif init_body_x is not None:
            N_b = int(init_body_x.shape[-2])
        elif solver._att_b is not None and solver._att_b.numel() > 0:
            N_b = int(solver._att_b.max().item()) + 1
        else:
            N_b = 1
        self.n_bodies = N_b

        # Sigmoid inverse initialization for bounded e_scale in (e_min, e_max)
        e_shape = (T,) if self.shared_design else (B, T)
        if isinstance(init_e_scale, (int, float)):
            e0 = torch.full(e_shape, float(init_e_scale), device=dev, dtype=dt_t)
        else:
            e0 = torch.as_tensor(init_e_scale, device=dev, dtype=dt_t)
            if e0.ndim == 0:
                e0 = e0.expand(e_shape).clone()
            elif tuple(e0.shape) != e_shape:
                e0 = e0.expand(e_shape).clone()
        eps_b = 1e-4 * (e_max - e_min)
        u0 = ((e0.clamp(e_min + eps_b, e_max - eps_b) - e_min) / (e_max - e_min)).clamp(1e-5, 1.0 - 1e-5)
        self.e_logits = torch.nn.Parameter(torch.log(u0 / (1.0 - u0)), requires_grad=not freeze_e_scale)

        if init_body_x is None:
            bx0 = torch.zeros((B, self.steps, N_b, 3), device=dev, dtype=dt_t)
        else:
            bx_in = torch.as_tensor(init_body_x, device=dev, dtype=dt_t)
            if bx_in.ndim == 2:
                bx0 = bx_in[None, None].expand(B, self.steps, N_b, 3).clone()
            elif bx_in.ndim == 3:
                if int(bx_in.shape[0]) == self.steps:
                    bx0 = bx_in[None].expand(B, self.steps, N_b, 3).clone()
                else:
                    bx0 = bx_in[:, None].expand(B, self.steps, N_b, 3).clone()
            else:
                bx0 = bx_in.clone()
        self.body_x_param = torch.nn.Parameter(bx0, requires_grad=not freeze_traj)

        if init_body_q is None:
            bq0 = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev, dtype=dt_t).reshape(1, 1, 1, 4).expand(
                B, self.steps, N_b, 4
            ).clone()
        else:
            bq_in = torch.as_tensor(init_body_q, device=dev, dtype=dt_t)
            if bq_in.ndim == 2:
                bq0 = bq_in[None, None].expand(B, self.steps, N_b, 4).clone()
            elif bq_in.ndim == 3:
                if int(bq_in.shape[0]) == self.steps:
                    bq0 = bq_in[None].expand(B, self.steps, N_b, 4).clone()
                else:
                    bq0 = bq_in[:, None].expand(B, self.steps, N_b, 4).clone()
            else:
                bq0 = bq_in.clone()
            bq0 = bq0 / torch.linalg.vector_norm(bq0, dim=-1, keepdim=True).clamp_min(1e-12)
        self.body_q_raw_param = torch.nn.Parameter(bq0, requires_grad=not freeze_traj)

        self._target_verts = (
            torch.as_tensor(target_verts, device=dev, dtype=dt_t) if target_verts is not None else None
        )
        self._target_vids = (
            torch.as_tensor(target_vertex_ids, device=dev, dtype=torch.long).reshape(-1)
            if target_vertex_ids is not None
            else None
        )

        param_groups: list[dict[str, Any]] = []
        if not freeze_e_scale:
            param_groups.append({'params': [self.e_logits], 'lr': float(lr_e)})
        if not freeze_traj:
            param_groups.append({'params': [self.body_x_param], 'lr': float(lr_x)})
            param_groups.append({'params': [self.body_q_raw_param], 'lr': float(lr_q)})
        if not param_groups:
            raise ValueError('Cannot freeze both e_scale and rigid trajectory')
        self.optimizer = torch.optim.Adam(param_groups)

    def current_e_scale(self) -> torch.Tensor:
        """Return bounded stiffness multipliers ``e_scale`` in ``(e_min, e_max)``."""
        e_min, e_max = self.e_bounds
        return e_min + (e_max - e_min) * torch.sigmoid(self.e_logits)

    def current_body_traj(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized rigid body trajectory ``(body_x [B, S, N_b, 3], body_q [B, S, N_b, 4])``."""
        qn = self.body_q_raw_param / torch.linalg.vector_norm(
            self.body_q_raw_param, dim=-1, keepdim=True
        ).clamp_min(1e-12)
        return self.body_x_param, qn

    def _compute_loss(
        self,
        x_traj: torch.Tensor,
        v_traj: torch.Tensor,
        wrench_traj: torch.Tensor,
        e_scale: torch.Tensor,
        body_x: torch.Tensor,
    ) -> torch.Tensor:
        if self.loss_fn is not None:
            return self.loss_fn(x_traj, v_traj, wrench_traj, e_scale)

        if self._target_verts is not None:
            if self._target_vids is not None:
                x_end = x_traj[:, -1, self._target_vids, :]
                tgt = self._target_verts
                if tgt.ndim == 2 and tgt.shape[0] == self.solver.V:
                    tgt = tgt[self._target_vids]
            else:
                x_end = x_traj[:, -1]
                tgt = self._target_verts
            pos_loss = torch.mean((x_end - tgt) ** 2)
        else:
            pos_loss = torch.mean(x_traj[:, -1, :, 2] ** 2)

        loss = pos_loss
        if self.wrench_reg > 0.0 and wrench_traj.numel() > 0:
            loss = loss + self.wrench_reg * torch.mean(wrench_traj ** 2)
        if self.smooth_reg > 0.0 and self.steps > 1:
            dx = body_x[:, 1:] - body_x[:, :-1]
            loss = loss + self.smooth_reg * torch.mean(dx ** 2)
        if self.e_reg > 0.0:
            loss = loss + self.e_reg * torch.mean((e_scale - 1.0) ** 2)
        return loss

    def step(
        self,
        *,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        ext_f: torch.Tensor | None = None,
        substeps: int | None = None,
    ) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one joint Adam co-design step and return ``(loss_val, x_traj, v_traj, wrench_traj)``."""
        self.optimizer.zero_grad()
        e_scale = self.current_e_scale()
        bx, bq = self.current_body_traj()
        x_tr, v_tr, w_tr = self.solver.rollout_diff(
            x0=x0, v0=v0, e_scale=e_scale, ext_f=ext_f,
            body_x=bx, body_q=bq, steps=self.steps, substeps=substeps,
        )
        loss = self._compute_loss(x_tr, v_tr, w_tr, e_scale, bx)
        loss.backward()
        if self.grad_clip is not None:
            params = [p for p in (self.e_logits, self.body_x_param, self.body_q_raw_param) if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(params, float(self.grad_clip))
        self.optimizer.step()
        with torch.no_grad():
            n = torch.linalg.vector_norm(self.body_q_raw_param, dim=-1, keepdim=True).clamp_min(1e-12)
            self.body_q_raw_param.div_(n)
        return float(loss.detach().item()), x_tr.detach(), v_tr.detach(), w_tr.detach()

    def run(
        self,
        n_iters: int = 25,
        *,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        ext_f: torch.Tensor | None = None,
        substeps: int | None = None,
    ) -> SoftRigidCoDesignResult:
        """Run ``n_iters`` joint Adam co-design steps and return ``SoftRigidCoDesignResult``."""
        if n_iters < 1:
            raise ValueError(f'n_iters must be >= 1, got {n_iters}')
        history: list[float] = []
        for _ in range(int(n_iters)):
            loss_val, _, _, _ = self.step(x0=x0, v0=v0, ext_f=ext_f, substeps=substeps)
            history.append(loss_val)

        with torch.no_grad():
            e_final = self.current_e_scale().detach().clone()
            bx_final, bq_final = self.current_body_traj()
            bx_final = bx_final.detach().clone()
            bq_final = bq_final.detach().clone()
            x_tr, v_tr, w_tr = self.solver.rollout_diff(
                x0=x0, v0=v0, e_scale=e_final, ext_f=ext_f,
                body_x=bx_final, body_q=bq_final, steps=self.steps, substeps=substeps,
            )
            loss_final = float(self._compute_loss(x_tr, v_tr, w_tr, e_final, bx_final).item())

        return SoftRigidCoDesignResult(
            loss_init=history[0],
            loss_final=loss_final,
            loss_history=history,
            e_scale=e_final,
            body_x_traj=bx_final,
            body_q_traj=bq_final,
            x_traj=x_tr.detach(),
            v_traj=v_tr.detach(),
            body_wrench_traj=w_tr.detach(),
        )

    optimize = run
