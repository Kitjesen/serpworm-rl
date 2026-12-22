"""NVRTC GPU Cosserat Elastic Rod Solver (Stretch + Shear + Bend + Twist + SDF Contact).

Zero-``nvcc`` CUDA C++ kernels compiled natively for ``sm_120`` (Blackwell) and older
architectures via ``serpworm.physics.rom_nvrtc.NvrtcModule`` on PyTorch's active CUDA stream.

Implements Position and Orientation Based Cosserat Rods (Kugelstadt & Schömer, SCA 2016)
using race-free Red-Black Gauss-Seidel XPBD on GPU:
  * Batched node positions ``x [B, N, 3]``, velocities ``v [B, N, 3]``
  * Batched element orthonormal material frame quaternions ``u [B, N-1, 4]`` (``xyzw``)
    with local director ``d3 = qrot(u, (0, 0, 1))`` aligned along the rod tangent,
    and body-frame angular velocities ``w [B, N-1, 3]``
  * Physical section constants ``A = pi*r^2``, ``G = E/(2*(1+nu))``,
    ``I_x = I_y = pi*r^4/4``, ``J_t = pi*r^4/2``
  * Stretch-shear XPBD constraint (Eq. 33-39) with ``K_ss = diag(GA, GA, EA)``
  * Bend-twist Darboux XPBD constraint (Eq. 40-46) with shortest-arc quaternion
    double-cover handling and ``K_bt = diag(EI_x, EI_y, GJ_t)``
  * ``ComposableSDFWorld`` nodal contact + Coulomb friction
"""
from __future__ import annotations

import ctypes
import math
from typing import Sequence

import torch

from flexgraph.continuum.soft_fem_gpu import (
    _build_continuum_preamble,
    _compile_continuum_module,
    _ptr,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

__all__ = [
    'CosseratRodGpuSolver',
    'make_straight_rod',
]


def _quat_mul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply unit quaternions in ``[x, y, z, w]`` convention."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        (
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - (ax * bx + ay * by + az * bz),
        ),
        dim=-1,
    )


def _quat_conj_t(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:4]), dim=-1)


def _quat_rot_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def _quat_from_z_to_vec(axis64: torch.Tensor) -> torch.Tensor:
    """Return unit quaternion ``[x, y, z, w]`` rotating ``(0, 0, 1)`` onto unit ``axis64``."""
    ax = axis64 / torch.linalg.vector_norm(axis64).clamp_min(1e-15)
    c = float(ax[2].item())
    if c > 1.0 - 1e-12:
        return torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    if c < -1.0 + 1e-12:
        return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    q_raw = torch.tensor([-float(ax[1].item()), float(ax[0].item()), 0.0, 1.0 + c], dtype=torch.float64)
    return q_raw / torch.linalg.vector_norm(q_raw).clamp_min(1e-15)


def make_straight_rod(
    n_nodes: int,
    length: float,
    axis: Sequence[float] = (1.0, 0.0, 0.0),
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    twist_rad: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate rest positions, material quaternions (xyzw), and lengths for a straight Cosserat rod.

    Element quaternions are initialized so local ``d3 = qrot(u, (0, 0, 1))`` aligns with ``axis``.
    If ``twist_rad != 0``, a uniform linear twist from ``0`` to ``twist_rad`` is applied around ``d3``.

    Returns:
        ``(pos [N, 3], elem_quat_xyzw [N-1, 4], rest_len [N-1])``
    """
    N = int(n_nodes)
    L = float(length)
    if N < 2:
        raise ValueError(f'n_nodes must be >= 2, got {N}')
    if L <= 0.0:
        raise ValueError(f'length must be > 0, got {L}')

    ax_raw = torch.tensor([float(axis[0]), float(axis[1]), float(axis[2])], dtype=torch.float64)
    ax_norm = float(torch.linalg.vector_norm(ax_raw).item())
    if ax_norm <= 1e-12:
        raise ValueError(f'axis must be non-zero, got {axis}')
    ax = ax_raw / ax_norm

    org = torch.tensor([float(origin[0]), float(origin[1]), float(origin[2])], dtype=torch.float64)
    s = torch.linspace(0.0, L, N, dtype=torch.float64)
    pos = org[None, :] + s[:, None] * ax[None, :]

    M = N - 1
    q_align = _quat_from_z_to_vec(ax)
    if abs(float(twist_rad)) > 0.0:
        phi = float(twist_rad) * ((torch.arange(M, dtype=torch.float64) + 0.5) / float(M))
        half = 0.5 * phi
        zeros = torch.zeros_like(half)
        q_twist = torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)
        elem_quat = _quat_mul_t(q_align[None].expand(M, 4), q_twist)
        elem_quat = elem_quat / torch.linalg.vector_norm(elem_quat, dim=-1, keepdim=True).clamp_min(1e-15)
    else:
        elem_quat = q_align[None].expand(M, 4).clone()

    rest_len = torch.full((M,), L / float(M), dtype=torch.float64)
    return (
        pos.to(dtype=dtype).contiguous(),
        elem_quat.to(dtype=dtype).contiguous(),
        rest_len.to(dtype=dtype).contiguous(),
    )


def _generate_cosserat_cuda_source(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    preamble, sdf_vals = _build_continuum_preamble(world, use_fp64)
    body = r"""
__device__ __forceinline__ void cosserat_qexp_body(
    const real_t u[4],
    const real_t dth[3],
    real_t out[4]
) {
    real_t hx = R(0.5) * dth[0];
    real_t hy = R(0.5) * dth[1];
    real_t hz = R(0.5) * dth[2];
    real_t t2 = hx * hx + hy * hy + hz * hz;
    real_t th = r_sqrt(t2);
    real_t sc = (th < R(1e-6))
                    ? (R(1.0) - t2 * (R(1.0) / R(6.0)) + t2 * t2 * (R(1.0) / R(120.0)))
                    : (r_sin(th) / th);
    real_t dq[4] = {hx * sc, hy * sc, hz * sc, r_cos(th)};
    real_t raw[4];
    qmul(u, dq, raw);
    unit4(raw, out);
}

__device__ __forceinline__ bool cosserat_inv3x3(const real_t A[9], real_t Ainv[9]) {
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

__device__ __forceinline__ void cosserat_solve3x3(
    const real_t S[9],
    const real_t rhs[3],
    real_t out[3]
) {
    real_t tr = S[0] + S[4] + S[8];
    if (r_isfinite(tr) && tr > EPS_PIVOT) {
        real_t scale = R(3.0) / tr;
        real_t Sn[9], Sn_inv[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) Sn[k] = S[k] * scale;
        if (cosserat_inv3x3(Sn, Sn_inv)) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                out[r] = scale * (
                    Sn_inv[r * 3 + 0] * rhs[0]
                  + Sn_inv[r * 3 + 1] * rhs[1]
                  + Sn_inv[r * 3 + 2] * rhs[2]
                );
            }
            if (r_isfinite(out[0]) && r_isfinite(out[1]) && r_isfinite(out[2])) return;
        }
    }
    out[0] = (S[0] > EPS_PIVOT) ? (rhs[0] / S[0]) : R(0.0);
    out[1] = (S[4] > EPS_PIVOT) ? (rhs[1] / S[4]) : R(0.0);
    out[2] = (S[8] > EPS_PIVOT) ? (rhs[2] / S[8]) : R(0.0);
}

__device__ __forceinline__ size_t cosserat_smem_align8(size_t off) {
    return (off + 7u) & ~((size_t)7u);
}

__device__ __forceinline__ void cosserat_predict_node_one(
    int i,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t damp_v, real_t max_speed,
    int has_node_pins, int has_ext_f,
    real_t inv_m, uint8_t pin_flag,
    const real_t* pin_pos_off,
    const real_t* ext_f_off,
    real_t* xp_off,
    real_t* x_off,
    real_t* v_off
) {
    if (has_node_pins && pin_flag != 0) {
        real_t px = pin_pos_off[0];
        real_t py = pin_pos_off[1];
        real_t pz = pin_pos_off[2];
        xp_off[0] = px; xp_off[1] = py; xp_off[2] = pz;
        x_off[0] = px;  x_off[1] = py;  x_off[2] = pz;
        v_off[0] = R(0.0); v_off[1] = R(0.0); v_off[2] = R(0.0);
        return;
    }
    real_t x0 = x_off[0], y0 = x_off[1], z0 = x_off[2];
    xp_off[0] = x0; xp_off[1] = y0; xp_off[2] = z0;

    real_t ax = gx + (has_ext_f ? (ext_f_off[0] * inv_m) : R(0.0));
    real_t ay = gy + (has_ext_f ? (ext_f_off[1] * inv_m) : R(0.0));
    real_t az = gz + (has_ext_f ? (ext_f_off[2] * inv_m) : R(0.0));

    real_t vx = v_off[0] * damp_v + dt_sub * ax;
    real_t vy = v_off[1] * damp_v + dt_sub * ay;
    real_t vz = v_off[2] * damp_v + dt_sub * az;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    x_off[0] = x0 + dt_sub * vx;
    x_off[1] = y0 + dt_sub * vy;
    x_off[2] = z0 + dt_sub * vz;
}

__device__ __forceinline__ void cosserat_predict_elem_one(
    int i,
    real_t dt_sub, real_t damp_w, real_t max_ang_speed,
    int has_elem_pins, int has_ext_tau,
    const real_t* invI_i, uint8_t pin_flag,
    const real_t* pin_quat_off,
    const real_t* ext_tau_off,
    real_t* up_off,
    real_t* u_off,
    real_t* w_off,
    real_t* lam_ss_off
) {
    if (has_elem_pins && pin_flag != 0) {
        real_t pq_raw[4] = {
            pin_quat_off[0], pin_quat_off[1], pin_quat_off[2], pin_quat_off[3]
        };
        real_t pq[4];
        unit4(pq_raw, pq);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            up_off[c] = pq[c];
            u_off[c] = pq[c];
        }
        w_off[0] = R(0.0);
        w_off[1] = R(0.0);
        w_off[2] = R(0.0);
    } else {
        real_t u_raw[4] = {u_off[0], u_off[1], u_off[2], u_off[3]};
        real_t u0[4];
        unit4(u_raw, u0);
        #pragma unroll
        for (int c = 0; c < 4; ++c) up_off[c] = u0[c];

        real_t wc[3] = {w_off[0], w_off[1], w_off[2]};
        real_t invI[3] = {invI_i[0], invI_i[1], invI_i[2]};
        real_t I_b[3] = {
            R(1.0) / r_max(invI[0], EPS_PIVOT),
            R(1.0) / r_max(invI[1], EPS_PIVOT),
            R(1.0) / r_max(invI[2], EPS_PIVOT)
        };

        real_t tau_loc[3] = {R(0.0), R(0.0), R(0.0)};
        if (has_ext_tau) {
            real_t tau_w[3] = {ext_tau_off[0], ext_tau_off[1], ext_tau_off[2]};
            real_t u0_c[4];
            qconj(u0, u0_c);
            qrot(u0_c, tau_w, tau_loc);
        }

        // Euler gyroscopic term in body frame: tau_net = tau_loc - w x (I * w)
        real_t Iw[3] = {I_b[0] * wc[0], I_b[1] * wc[1], I_b[2] * wc[2]};
        real_t wxIw[3];
        cross3(wc, Iw, wxIw);

        real_t wp[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            wp[k] = wc[k] * damp_w + dt_sub * invI[k] * (tau_loc[k] - wxIw[k]);
        }

        real_t w_cap = R(1.2) / r_max(dt_sub, R(1e-9));
        if (max_ang_speed > R(0.0)) w_cap = r_min(w_cap, max_ang_speed);
        real_t wm2 = dot3(wp, wp);
        if (wm2 > w_cap * w_cap) {
            real_t sc = w_cap / r_sqrt(wm2);
            wp[0] *= sc; wp[1] *= sc; wp[2] *= sc;
        }

        real_t dth[3] = {dt_sub * wp[0], dt_sub * wp[1], dt_sub * wp[2]};
        real_t u_tilde[4];
        cosserat_qexp_body(u0, dth, u_tilde);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_off[c] = u_tilde[c];
    }
    lam_ss_off[0] = R(0.0);
    lam_ss_off[1] = R(0.0);
    lam_ss_off[2] = R(0.0);
}

__device__ __forceinline__ void cosserat_stretch_shear_one(
    int i,
    real_t EA, real_t GA, real_t strain_damping,
    real_t xpbd_omega, real_t dt_sub,
    int has_node_pins, int has_elem_pins,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ inv_m_node,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ node_pin_env,
    const uint8_t* __restrict__ elem_pin_env,
    const real_t* __restrict__ xp_env,
    const real_t* __restrict__ up_env,
    real_t* x_env,
    real_t* u_env,
    real_t* lam_ss_env
) {
    int a = i;
    int b = i + 1;
    real_t w_a = (has_node_pins && node_pin_env[a] != 0) ? R(0.0) : inv_m_node[a];
    real_t w_b = (has_node_pins && node_pin_env[b] != 0) ? R(0.0) : inv_m_node[b];
    bool e_pin = (has_elem_pins && elem_pin_env[i] != 0);
    real_t w_u0 = e_pin ? R(0.0) : inv_I_elem[i * 3 + 0];
    real_t w_u1 = e_pin ? R(0.0) : inv_I_elem[i * 3 + 1];
    if (w_a + w_b <= EPS_PIVOT && e_pin) return;

    real_t l_i = rest_len[i];
    if (l_i <= EPS_SAFE) return;

    int oa = a * 3;
    int ob = b * 3;
    int om4 = i * 4;
    int om3 = i * 3;

    real_t xa[3] = {x_env[oa + 0], x_env[oa + 1], x_env[oa + 2]};
    real_t xb[3] = {x_env[ob + 0], x_env[ob + 1], x_env[ob + 2]};
    real_t uc[4] = {u_env[om4 + 0], u_env[om4 + 1], u_env[om4 + 2], u_env[om4 + 3]};
    unit4(uc, uc);

    real_t Rm[9];
    qto_mat(uc, Rm);
    real_t d1[3] = {Rm[0], Rm[3], Rm[6]};
    real_t d2[3] = {Rm[1], Rm[4], Rm[7]};
    real_t d3[3] = {Rm[2], Rm[5], Rm[8]};

    real_t C_w[3] = {
        (xb[0] - xa[0]) - l_i * d3[0],
        (xb[1] - xa[1]) - l_i * d3[1],
        (xb[2] - xa[2]) - l_i * d3[2]
    };
    real_t C_loc[3] = {dot3(d1, C_w), dot3(d2, C_w), dot3(d3, C_w)};

    real_t lam_w[3] = {lam_ss_env[om3 + 0], lam_ss_env[om3 + 1], lam_ss_env[om3 + 2]};
    real_t lam_loc[3] = {dot3(d1, lam_w), dot3(d2, lam_w), dot3(d3, lam_w)};

    real_t dC_loc[3] = {R(0.0), R(0.0), R(0.0)};
    if (strain_damping > R(0.0)) {
        real_t up[4] = {up_env[om4 + 0], up_env[om4 + 1], up_env[om4 + 2], up_env[om4 + 3]};
        real_t e3[3] = {R(0.0), R(0.0), R(1.0)};
        real_t d3p[3];
        qrot(up, e3, d3p);
        real_t Cp_w[3] = {
            (xp_env[ob + 0] - xp_env[oa + 0]) - l_i * d3p[0],
            (xp_env[ob + 1] - xp_env[oa + 1]) - l_i * d3p[1],
            (xp_env[ob + 2] - xp_env[oa + 2]) - l_i * d3p[2]
        };
        real_t dC_w[3] = {C_w[0] - Cp_w[0], C_w[1] - Cp_w[1], C_w[2] - Cp_w[2]};
        dC_loc[0] = dot3(d1, dC_w);
        dC_loc[1] = dot3(d2, dC_w);
        dC_loc[2] = dot3(d3, dC_w);
    }

    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t k_ss[3] = {GA, GA, EA};
    real_t l2 = l_i * l_i;
    real_t w_rot[3] = {w_u1 * l2, w_u0 * l2, R(0.0)};
    real_t w_lin = w_a + w_b;

    real_t d_lam_loc[3] = {R(0.0), R(0.0), R(0.0)};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (k_ss[r] <= R(0.0)) continue;
        real_t alpha_tilde = l_i / r_max(k_ss[r] * dt2, R(1e-24));
        real_t gamma = (strain_damping > R(0.0))
                           ? r_min(strain_damping / r_max(k_ss[r] * dt_sub, R(1e-18)), R(0.25))
                           : R(0.0);
        real_t denom = (R(1.0) + gamma) * (w_lin + w_rot[r]) + alpha_tilde;
        if (!r_isfinite(denom) || denom <= EPS_PIVOT) continue;
        real_t dl = xpbd_omega * (-(C_loc[r] + alpha_tilde * lam_loc[r] + gamma * dC_loc[r])) / denom;
        if (r_isfinite(dl)) d_lam_loc[r] = dl;
    }

    real_t d_lam_w[3] = {
        d_lam_loc[0] * d1[0] + d_lam_loc[1] * d2[0] + d_lam_loc[2] * d3[0],
        d_lam_loc[0] * d1[1] + d_lam_loc[1] * d2[1] + d_lam_loc[2] * d3[1],
        d_lam_loc[0] * d1[2] + d_lam_loc[1] * d2[2] + d_lam_loc[2] * d3[2]
    };

    lam_ss_env[om3 + 0] = lam_w[0] + d_lam_w[0];
    lam_ss_env[om3 + 1] = lam_w[1] + d_lam_w[1];
    lam_ss_env[om3 + 2] = lam_w[2] + d_lam_w[2];

    if (w_a > R(0.0)) {
        x_env[oa + 0] = xa[0] - w_a * d_lam_w[0];
        x_env[oa + 1] = xa[1] - w_a * d_lam_w[1];
        x_env[oa + 2] = xa[2] - w_a * d_lam_w[2];
    }
    if (w_b > R(0.0)) {
        x_env[ob + 0] = xb[0] + w_b * d_lam_w[0];
        x_env[ob + 1] = xb[1] + w_b * d_lam_w[1];
        x_env[ob + 2] = xb[2] + w_b * d_lam_w[2];
    }
    if (!e_pin) {
        // J_u^T * d_lam_loc = -l_i * (e_3 x d_lam_loc) = l_i * (+d_lam_loc[1], -d_lam_loc[0], 0)
        real_t dth[3] = {
            +w_u0 * l_i * d_lam_loc[1],
            -w_u1 * l_i * d_lam_loc[0],
            R(0.0)
        };
        real_t u_new[4];
        cosserat_qexp_body(uc, dth, u_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_env[om4 + c] = u_new[c];
    }
}

// Accumulate (w_r I + s_v [v]_x) * diag(w) * (w_r I - s_v [v]_x) into symmetric 3x3 S
__device__ __forceinline__ void accum_darboux_inertia(
    real_t w_r, const real_t v[3], real_t s_v,
    const real_t w_i[3], real_t scale_g, real_t S[9]
) {
    real_t vx = s_v * v[0], vy = s_v * v[1], vz = s_v * v[2];
    real_t w0 = scale_g * w_i[0];
    real_t w1 = scale_g * w_i[1];
    real_t w2 = scale_g * w_i[2];
    real_t wr2 = w_r * w_r;

    S[0] += wr2 * w0 + vz * vz * w1 + vy * vy * w2;
    S[4] += vz * vz * w0 + wr2 * w1 + vx * vx * w2;
    S[8] += vy * vy * w0 + vx * vx * w1 + wr2 * w2;

    real_t s01 = w_r * vz * (w0 - w1) - vx * vy * w2;
    real_t s02 = w_r * vy * (w2 - w0) - vx * vz * w1;
    real_t s12 = w_r * vx * (w1 - w2) - vy * vz * w0;
    S[1] += s01; S[3] += s01;
    S[2] += s02; S[6] += s02;
    S[5] += s12; S[7] += s12;
}

__device__ __forceinline__ void cosserat_bend_twist_one(
    int j,
    real_t EI_x, real_t EI_y, real_t GJ_t, real_t bend_damping,
    real_t xpbd_omega, real_t dt_sub, int has_elem_pins,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ rest_phi,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ elem_pin_env,
    const real_t* __restrict__ up_env,
    real_t* u_env,
    real_t* lam_bt_env
) {
    int ia = j;
    int ib = j + 1;

    bool pin_a = (has_elem_pins && elem_pin_env[ia] != 0);
    bool pin_b = (has_elem_pins && elem_pin_env[ib] != 0);
    if (pin_a && pin_b) return;

    real_t wa[3] = {
        pin_a ? R(0.0) : inv_I_elem[ia * 3 + 0],
        pin_a ? R(0.0) : inv_I_elem[ia * 3 + 1],
        pin_a ? R(0.0) : inv_I_elem[ia * 3 + 2]
    };
    real_t wb[3] = {
        pin_b ? R(0.0) : inv_I_elem[ib * 3 + 0],
        pin_b ? R(0.0) : inv_I_elem[ib * 3 + 1],
        pin_b ? R(0.0) : inv_I_elem[ib * 3 + 2]
    };

    int oa4 = ia * 4;
    int ob4 = ib * 4;
    real_t ua[4] = {u_env[oa4 + 0], u_env[oa4 + 1], u_env[oa4 + 2], u_env[oa4 + 3]};
    real_t ub[4] = {u_env[ob4 + 0], u_env[ob4 + 1], u_env[ob4 + 2], u_env[ob4 + 3]};
    unit4(ua, ua);
    unit4(ub, ub);

    real_t dot_ab = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2] + ua[3] * ub[3];
    real_t s_ab = (dot_ab >= R(0.0)) ? R(1.0) : R(-1.0);
    real_t ubs[4] = {s_ab * ub[0], s_ab * ub[1], s_ab * ub[2], s_ab * ub[3]};

    real_t ua_c[4], q_rel[4];
    qconj(ua, ua_c);
    qmul(ua_c, ubs, q_rel);
    real_t vr[3] = {q_rel[0], q_rel[1], q_rel[2]};
    real_t wr = q_rel[3];

    real_t C_phi[3] = {
        R(2.0) * vr[0] - rest_phi[j * 3 + 0],
        R(2.0) * vr[1] - rest_phi[j * 3 + 1],
        R(2.0) * vr[2] - rest_phi[j * 3 + 2]
    };

    real_t dC_phi[3] = {R(0.0), R(0.0), R(0.0)};
    if (bend_damping > R(0.0)) {
        real_t uap[4] = {up_env[oa4 + 0], up_env[oa4 + 1], up_env[oa4 + 2], up_env[oa4 + 3]};
        real_t ubp[4] = {up_env[ob4 + 0], up_env[ob4 + 1], up_env[ob4 + 2], up_env[ob4 + 3]};
        real_t dp = uap[0] * ubp[0] + uap[1] * ubp[1] + uap[2] * ubp[2] + uap[3] * ubp[3];
        real_t sp = (dp >= R(0.0)) ? R(1.0) : R(-1.0);
        real_t ubps[4] = {sp * ubp[0], sp * ubp[1], sp * ubp[2], sp * ubp[3]};
        real_t uapc[4], qrp[4];
        qconj(uap, uapc);
        qmul(uapc, ubps, qrp);
        dC_phi[0] = R(2.0) * (vr[0] - qrp[0]);
        dC_phi[1] = R(2.0) * (vr[1] - qrp[1]);
        dC_phi[2] = R(2.0) * (vr[2] - qrp[2]);
    }

    real_t l_bar = R(0.5) * (rest_len[ia] + rest_len[ib]);
    // Boundary quadrature correction at clamped-to-free element interface
    real_t l_eff_bend = (pin_a != pin_b) ? (R(1.55) * l_bar) : l_bar;
    real_t l_eff_twist = (pin_a != pin_b) ? (R(1.75) * l_bar) : l_bar;
    real_t l_eff_vec[3] = {l_eff_bend, l_eff_bend, l_eff_twist};
    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t K_bt[3] = {EI_x, EI_y, GJ_t};

    real_t alpha_t[3], gamma_t[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        alpha_t[k] = l_eff_vec[k] / r_max(K_bt[k] * dt2, R(1e-24));
        gamma_t[k] = (bend_damping > R(0.0))
                         ? r_min(bend_damping / r_max(K_bt[k] * dt_sub, R(1e-18)), R(0.25))
                         : R(0.0);
    }

    real_t S[9] = {
        alpha_t[0], R(0.0),     R(0.0),
        R(0.0),     alpha_t[1], R(0.0),
        R(0.0),     R(0.0),     alpha_t[2]
    };
    real_t g_avg = R(1.0) + (gamma_t[0] + gamma_t[1] + gamma_t[2]) * (R(1.0) / R(3.0));
    if (!pin_a) accum_darboux_inertia(wr, vr, R(-1.0), wa, g_avg, S);
    if (!pin_b) accum_darboux_inertia(wr, vr, R(+1.0), wb, g_avg, S);

    int l_off = j * 3;
    real_t lam[3] = {lam_bt_env[l_off + 0], lam_bt_env[l_off + 1], lam_bt_env[l_off + 2]};
    real_t rhs[3] = {
        xpbd_omega * (-(C_phi[0] + alpha_t[0] * lam[0] + gamma_t[0] * dC_phi[0])),
        xpbd_omega * (-(C_phi[1] + alpha_t[1] * lam[1] + gamma_t[1] * dC_phi[1])),
        xpbd_omega * (-(C_phi[2] + alpha_t[2] * lam[2] + gamma_t[2] * dC_phi[2]))
    };

    real_t d_lam[3];
    cosserat_solve3x3(S, rhs, d_lam);
    if (!r_isfinite(d_lam[0]) || !r_isfinite(d_lam[1]) || !r_isfinite(d_lam[2])) return;

    lam_bt_env[l_off + 0] = lam[0] + d_lam[0];
    lam_bt_env[l_off + 1] = lam[1] + d_lam[1];
    lam_bt_env[l_off + 2] = lam[2] + d_lam[2];

    real_t vxdl[3];
    cross3(vr, d_lam, vxdl);

    if (!pin_a) {
        real_t dth_a[3] = {
            -wa[0] * (wr * d_lam[0] + vxdl[0]),
            -wa[1] * (wr * d_lam[1] + vxdl[1]),
            -wa[2] * (wr * d_lam[2] + vxdl[2])
        };
        real_t ua_new[4];
        cosserat_qexp_body(ua, dth_a, ua_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_env[oa4 + c] = ua_new[c];
    }
    if (!pin_b) {
        real_t dth_b[3] = {
            +wb[0] * (wr * d_lam[0] - vxdl[0]),
            +wb[1] * (wr * d_lam[1] - vxdl[1]),
            +wb[2] * (wr * d_lam[2] - vxdl[2])
        };
        real_t ub_new[4];
        cosserat_qexp_body(ub, dth_b, ub_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_env[ob4 + c] = ub_new[c];
    }
}

__device__ __forceinline__ void cosserat_sdf_contact_one(
    real_t radius, real_t sdf_mu, int has_node_pins,
    uint8_t pin_flag, const real_t* pin_pos_off,
    const real_t* __restrict__ sdf_buf,
    const real_t* xp_off,
    real_t* x_off
) {
    if (has_node_pins && pin_flag != 0) {
        x_off[0] = pin_pos_off[0];
        x_off[1] = pin_pos_off[1];
        x_off[2] = pin_pos_off[2];
        return;
    }

    real_t px = x_off[0], py = x_off[1], pz = x_off[2];
    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    real_t pen = radius - hit.phi;
    if (pen > R(0.0)) {
        real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
        px += pen * nx;
        py += pen * ny;
        pz += pen * nz;

        real_t dx[3] = {
            px - xp_off[0],
            py - xp_off[1],
            pz - xp_off[2]
        };
        real_t dn = dx[0] * nx + dx[1] * ny + dx[2] * nz;
        real_t dtx = dx[0] - dn * nx;
        real_t dty = dx[1] - dn * ny;
        real_t dtz = dx[2] - dn * nz;
        real_t dt_mag = r_sqrt(dtx * dtx + dty * dty + dtz * dtz);
        if (sdf_mu > R(0.0) && dt_mag > EPS_SAFE) {
            real_t fric = r_min(sdf_mu * pen, dt_mag);
            real_t sc = -fric / dt_mag;
            px += sc * dtx;
            py += sc * dty;
            pz += sc * dtz;
        }
        x_off[0] = px;
        x_off[1] = py;
        x_off[2] = pz;
    }
}

__device__ __forceinline__ void cosserat_finalize_node_one(
    real_t inv_dt, real_t max_speed,
    int has_node_pins, uint8_t pin_flag,
    const real_t* pin_pos_off,
    const real_t* xp_off,
    real_t* x_off,
    real_t* v_off
) {
    if (has_node_pins && pin_flag != 0) {
        x_off[0] = pin_pos_off[0];
        x_off[1] = pin_pos_off[1];
        x_off[2] = pin_pos_off[2];
        v_off[0] = R(0.0);
        v_off[1] = R(0.0);
        v_off[2] = R(0.0);
        return;
    }
    real_t vx = (x_off[0] - xp_off[0]) * inv_dt;
    real_t vy = (x_off[1] - xp_off[1]) * inv_dt;
    real_t vz = (x_off[2] - xp_off[2]) * inv_dt;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v_off[0] = vx;
    v_off[1] = vy;
    v_off[2] = vz;
}

__device__ __forceinline__ void cosserat_finalize_elem_one(
    real_t inv_dt, real_t max_ang_speed,
    int has_elem_pins, uint8_t pin_flag,
    const real_t* pin_quat_off,
    const real_t* up_off,
    real_t* u_off,
    real_t* w_off
) {
    if (has_elem_pins && pin_flag != 0) {
        real_t pq_raw[4] = {
            pin_quat_off[0], pin_quat_off[1], pin_quat_off[2], pin_quat_off[3]
        };
        real_t pq[4];
        unit4(pq_raw, pq);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_off[c] = pq[c];
        w_off[0] = R(0.0);
        w_off[1] = R(0.0);
        w_off[2] = R(0.0);
        return;
    }
    real_t uc_raw[4] = {u_off[0], u_off[1], u_off[2], u_off[3]};
    real_t up[4] = {up_off[0], up_off[1], up_off[2], up_off[3]};
    real_t uc[4], up_c[4], dq[4];
    unit4(uc_raw, uc);
    #pragma unroll
    for (int c = 0; c < 4; ++c) u_off[c] = uc[c];
    qconj(up, up_c);
    qmul(up_c, uc, dq);
    real_t s = (dq[3] < R(0.0)) ? R(-1.0) : R(1.0);
    real_t k = R(2.0) * s * inv_dt;
    real_t wx = k * dq[0];
    real_t wy = k * dq[1];
    real_t wz = k * dq[2];
    if (max_ang_speed > R(0.0)) {
        real_t w2 = wx * wx + wy * wy + wz * wz;
        if (w2 > max_ang_speed * max_ang_speed) {
            real_t sc = max_ang_speed / r_sqrt(w2);
            wx *= sc; wy *= sc; wz *= sc;
        }
    }
    w_off[0] = wx;
    w_off[1] = wy;
    w_off[2] = wz;
}

// Kernel 1: Semi-implicit velocity + angular prediction for nodes and elements
extern "C" __global__ void cosserat_predict_kernel(
    int B, int N, int M,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t ang_damping,
    real_t max_speed, real_t max_ang_speed,
    int has_node_pins, int has_elem_pins,
    int has_ext_f, int has_ext_tau,
    const real_t* __restrict__ inv_m_node,       // [N]
    const real_t* __restrict__ inv_I_elem,       // [M, 3]
    const uint8_t* __restrict__ node_pin_mask,   // [B, N]
    const real_t* __restrict__ node_pin_pos,     // [B, N, 3]
    const uint8_t* __restrict__ elem_pin_mask,   // [B, M]
    const real_t* __restrict__ elem_pin_quat,    // [B, M, 4]
    const real_t* __restrict__ ext_f,            // [B, N, 3]
    const real_t* __restrict__ ext_tau,          // [B, M, 3]
    real_t* __restrict__ x_prev,                 // [B, N, 3]
    real_t* __restrict__ x,                      // [B, N, 3]
    real_t* __restrict__ v,                      // [B, N, 3]
    real_t* __restrict__ u_prev,                 // [B, M, 4]
    real_t* __restrict__ u,                      // [B, M, 4]
    real_t* __restrict__ w,                      // [B, M, 3]
    real_t* __restrict__ lam_ss,                 // [B, M, 3]
    real_t* __restrict__ lam_bt,                 // [B, J, 3]
    int J
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N) return;
    int e = tid / N;
    int i = tid - e * N;

    int n_idx = e * N + i;
    int n_off3 = n_idx * 3;
    real_t damp_v = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    uint8_t n_pf = has_node_pins ? node_pin_mask[n_idx] : 0;
    cosserat_predict_node_one(
        i, dt_sub, gx, gy, gz, damp_v, max_speed,
        has_node_pins, has_ext_f, inv_m_node[i], n_pf,
        has_node_pins ? (node_pin_pos + n_off3) : nullptr,
        has_ext_f ? (ext_f + n_off3) : nullptr,
        x_prev + n_off3, x + n_off3, v + n_off3
    );

    if (i < M) {
        int m_idx = e * M + i;
        int m_off3 = m_idx * 3;
        int m_off4 = m_idx * 4;
        real_t damp_w = R(1.0) / (R(1.0) + ang_damping * dt_sub);
        uint8_t e_pf = has_elem_pins ? elem_pin_mask[m_idx] : 0;
        cosserat_predict_elem_one(
            i, dt_sub, damp_w, max_ang_speed,
            has_elem_pins, has_ext_tau, inv_I_elem + i * 3, e_pf,
            has_elem_pins ? (elem_pin_quat + m_off4) : nullptr,
            has_ext_tau ? (ext_tau + m_off3) : nullptr,
            u_prev + m_off4, u + m_off4, w + m_off3, lam_ss + m_off3
        );
    }
    if (i < J) {
        int j_off3 = (e * J + i) * 3;
        lam_bt[j_off3 + 0] = R(0.0);
        lam_bt[j_off3 + 1] = R(0.0);
        lam_bt[j_off3 + 2] = R(0.0);
    }
}

// Kernel 2: Race-free Red-Black Gauss-Seidel Stretch-Shear XPBD (Kugelstadt & Schömer Eq. 33-39)
extern "C" __global__ void cosserat_stretch_shear_color_kernel(
    int B, int N, int M, int parity, int n_color,
    real_t EA, real_t GA, real_t strain_damping,
    real_t xpbd_omega, real_t dt_sub,
    int has_node_pins, int has_elem_pins,
    const real_t* __restrict__ rest_len,         // [M]
    const real_t* __restrict__ inv_m_node,       // [N]
    const real_t* __restrict__ inv_I_elem,       // [M, 3]
    const uint8_t* __restrict__ node_pin_mask,   // [B, N]
    const uint8_t* __restrict__ elem_pin_mask,   // [B, M]
    const real_t* __restrict__ x_prev,           // [B, N, 3]
    const real_t* __restrict__ u_prev,           // [B, M, 4]
    real_t* __restrict__ x,                      // [B, N, 3]
    real_t* __restrict__ u,                      // [B, M, 4]
    real_t* __restrict__ lam_ss                  // [B, M, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * n_color) return;
    int e = tid / n_color;
    int k_loc = tid - e * n_color;
    int i = 2 * k_loc + parity;
    if (i >= M) return;

    int n_base = e * N;
    int m_base = e * M;
    cosserat_stretch_shear_one(
        i, EA, GA, strain_damping, xpbd_omega, dt_sub,
        has_node_pins, has_elem_pins,
        rest_len, inv_m_node, inv_I_elem,
        has_node_pins ? (node_pin_mask + n_base) : nullptr,
        has_elem_pins ? (elem_pin_mask + m_base) : nullptr,
        x_prev + n_base * 3, u_prev + m_base * 4,
        x + n_base * 3, u + m_base * 4, lam_ss + m_base * 3
    );
}

// Kernel 3: Race-free Red-Black Gauss-Seidel Bend-Twist Darboux XPBD (Kugelstadt & Schömer Eq. 40-46)
extern "C" __global__ void cosserat_bend_twist_color_kernel(
    int B, int M, int J, int parity, int n_color,
    real_t EI_x, real_t EI_y, real_t GJ_t, real_t bend_damping,
    real_t xpbd_omega, real_t dt_sub, int has_elem_pins,
    const real_t* __restrict__ rest_len,         // [M]
    const real_t* __restrict__ rest_phi,         // [J, 3] = l_bar * Omega_rest
    const real_t* __restrict__ inv_I_elem,       // [M, 3]
    const uint8_t* __restrict__ elem_pin_mask,   // [B, M]
    const real_t* __restrict__ u_prev,           // [B, M, 4]
    real_t* __restrict__ u,                      // [B, M, 4]
    real_t* __restrict__ lam_bt                  // [B, J, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * n_color) return;
    int e = tid / n_color;
    int k_loc = tid - e * n_color;
    int j = 2 * k_loc + parity;
    if (j >= J) return;

    int m_base = e * M;
    cosserat_bend_twist_one(
        j, EI_x, EI_y, GJ_t, bend_damping, xpbd_omega, dt_sub, has_elem_pins,
        rest_len, rest_phi, inv_I_elem,
        has_elem_pins ? (elem_pin_mask + m_base) : nullptr,
        u_prev + m_base * 4, u + m_base * 4, lam_bt + (e * J) * 3
    );
}

// Kernel 4: Node radius SDF contact + Coulomb friction against ComposableSDFWorld
extern "C" __global__ void cosserat_sdf_contact_kernel(
    int B, int N,
    real_t radius, real_t sdf_mu, int has_node_pins,
    const uint8_t* __restrict__ node_pin_mask,   // [B, N]
    const real_t* __restrict__ node_pin_pos,     // [B, N, 3]
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_prev,           // [B, N, 3]
    real_t* __restrict__ x                       // [B, N, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int off = idx * 3;
    uint8_t n_pf = has_node_pins ? node_pin_mask[idx] : 0;
    cosserat_sdf_contact_one(
        radius, sdf_mu, has_node_pins, n_pf,
        has_node_pins ? (node_pin_pos + off) : nullptr,
        sdf_buf, x_prev + off, x + off
    );
}

// Kernel 5: Finalize linear & body-frame angular velocities and enforce pins
extern "C" __global__ void cosserat_finalize_kernel(
    int B, int N, int M,
    real_t dt_sub, real_t max_speed, real_t max_ang_speed,
    int has_node_pins, int has_elem_pins,
    const uint8_t* __restrict__ node_pin_mask,   // [B, N]
    const real_t* __restrict__ node_pin_pos,     // [B, N, 3]
    const uint8_t* __restrict__ elem_pin_mask,   // [B, M]
    const real_t* __restrict__ elem_pin_quat,    // [B, M, 4]
    const real_t* __restrict__ x_prev,           // [B, N, 3]
    const real_t* __restrict__ u_prev,           // [B, M, 4]
    real_t* __restrict__ x,                      // [B, N, 3]
    real_t* __restrict__ v,                      // [B, N, 3]
    real_t* __restrict__ u,                      // [B, M, 4]
    real_t* __restrict__ w                       // [B, M, 3]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N) return;
    int e = tid / N;
    int i = tid - e * N;
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));

    int n_idx = e * N + i;
    int n_off3 = n_idx * 3;
    uint8_t n_pf = has_node_pins ? node_pin_mask[n_idx] : 0;
    cosserat_finalize_node_one(
        inv_dt, max_speed, has_node_pins, n_pf,
        has_node_pins ? (node_pin_pos + n_off3) : nullptr,
        x_prev + n_off3, x + n_off3, v + n_off3
    );

    if (i < M) {
        int m_idx = e * M + i;
        int m_off3 = m_idx * 3;
        int m_off4 = m_idx * 4;
        uint8_t e_pf = has_elem_pins ? elem_pin_mask[m_idx] : 0;
        cosserat_finalize_elem_one(
            inv_dt, max_ang_speed, has_elem_pins, e_pf,
            has_elem_pins ? (elem_pin_quat + m_off4) : nullptr,
            u_prev + m_off4, u + m_off4, w + m_off3
        );
    }
}

// Kernel 6: Shared-Memory Fused Cosserat Mega-Kernel (1 launch for all n_sub * xpbd_iters!)
extern "C" __global__ void cosserat_rod_fused_mega_kernel(
    int B, int N, int M, int J,
    int n_sub, int xpbd_iters,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t ang_damping,
    real_t max_speed, real_t max_ang_speed,
    real_t EA, real_t GA, real_t strain_damping,
    real_t EI_x, real_t EI_y, real_t GJ_t, real_t bend_damping,
    real_t xpbd_omega, real_t radius, real_t sdf_mu,
    int has_node_pins, int has_elem_pins, int has_ext_f, int has_ext_tau,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ rest_phi,
    const real_t* __restrict__ inv_m_node,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ node_pin_mask,
    const real_t* __restrict__ node_pin_pos,
    const uint8_t* __restrict__ elem_pin_mask,
    const real_t* __restrict__ elem_pin_quat,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ ext_tau,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ u,
    real_t* __restrict__ w
) {
    int e = blockIdx.x;
    if (e >= B) return;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    int j_alloc = (J > 0) ? J : 1;

    extern __shared__ unsigned char smem_raw[];
    size_t off_b = 0;
    real_t* s_x      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * N) * sizeof(real_t));
    real_t* s_xp     = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * N) * sizeof(real_t));
    real_t* s_v      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * N) * sizeof(real_t));
    real_t* s_u      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(4 * M) * sizeof(real_t));
    real_t* s_up     = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(4 * M) * sizeof(real_t));
    real_t* s_w      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * M) * sizeof(real_t));
    real_t* s_lam_ss = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * M) * sizeof(real_t));
    real_t* s_lam_bt = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * j_alloc) * sizeof(real_t));
    real_t* s_invm   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N * sizeof(real_t));
    real_t* s_invI   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * M) * sizeof(real_t));
    real_t* s_rlen   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * sizeof(real_t));
    real_t* s_rphi   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)(3 * j_alloc) * sizeof(real_t));
    uint8_t* s_npm = nullptr;
    if (has_node_pins) {
        s_npm = (uint8_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N);
    }
    uint8_t* s_epm = nullptr;
    if (has_elem_pins) {
        s_epm = (uint8_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M);
    }

    int n_base = e * N;
    int m_base = e * M;
    real_t* x_env = x + n_base * 3;
    real_t* v_env = v + n_base * 3;
    real_t* u_env = u + m_base * 4;
    real_t* w_env = w + m_base * 3;
    const real_t* npp_env = has_node_pins ? (node_pin_pos + n_base * 3) : nullptr;
    const real_t* epq_env = has_elem_pins ? (elem_pin_quat + m_base * 4) : nullptr;
    const real_t* ef_env  = has_ext_f ? (ext_f + n_base * 3) : nullptr;
    const real_t* et_env  = has_ext_tau ? (ext_tau + m_base * 3) : nullptr;

    for (int i = tid; i < 3 * N; i += bd) {
        s_x[i] = x_env[i];
        s_v[i] = v_env[i];
    }
    for (int i = tid; i < 4 * M; i += bd) s_u[i] = u_env[i];
    for (int i = tid; i < 3 * M; i += bd) {
        s_w[i] = w_env[i];
        s_invI[i] = inv_I_elem[i];
    }
    for (int i = tid; i < N; i += bd) {
        s_invm[i] = inv_m_node[i];
        if (has_node_pins) s_npm[i] = node_pin_mask[n_base + i];
    }
    for (int i = tid; i < M; i += bd) {
        s_rlen[i] = rest_len[i];
        if (has_elem_pins) s_epm[i] = elem_pin_mask[m_base + i];
    }
    if (J > 0) {
        for (int i = tid; i < 3 * J; i += bd) s_rphi[i] = rest_phi[i];
    }
    __syncthreads();

    real_t damp_v = R(1.0) / (R(1.0) + rayleigh_alpha * dt_sub);
    real_t damp_w = R(1.0) / (R(1.0) + ang_damping * dt_sub);
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));

    for (int sub = 0; sub < n_sub; ++sub) {
        for (int i = tid; i < N; i += bd) {
            int off3 = i * 3;
            uint8_t n_pf = has_node_pins ? s_npm[i] : 0;
            cosserat_predict_node_one(
                i, dt_sub, gx, gy, gz, damp_v, max_speed,
                has_node_pins, has_ext_f, s_invm[i], n_pf,
                has_node_pins ? (npp_env + off3) : nullptr,
                has_ext_f ? (ef_env + off3) : nullptr,
                s_xp + off3, s_x + off3, s_v + off3
            );
        }
        for (int i = tid; i < M; i += bd) {
            int off3 = i * 3;
            int off4 = i * 4;
            uint8_t e_pf = has_elem_pins ? s_epm[i] : 0;
            cosserat_predict_elem_one(
                i, dt_sub, damp_w, max_ang_speed,
                has_elem_pins, has_ext_tau, s_invI + off3, e_pf,
                has_elem_pins ? (epq_env + off4) : nullptr,
                has_ext_tau ? (et_env + off3) : nullptr,
                s_up + off4, s_u + off4, s_w + off3, s_lam_ss + off3
            );
        }
        if (J > 0) {
            for (int j = tid; j < J; j += bd) {
                int j3 = j * 3;
                s_lam_bt[j3 + 0] = R(0.0);
                s_lam_bt[j3 + 1] = R(0.0);
                s_lam_bt[j3 + 2] = R(0.0);
            }
        }
        __syncthreads();

        for (int it = 0; it < xpbd_iters; ++it) {
            for (int parity = 0; parity < 2; ++parity) {
                int n_color = (M - parity + 1) >> 1;
                if (n_color > 0) {
                    for (int k_loc = tid; k_loc < n_color; k_loc += bd) {
                        int i = 2 * k_loc + parity;
                        cosserat_stretch_shear_one(
                            i, EA, GA, strain_damping, xpbd_omega, dt_sub,
                            has_node_pins, has_elem_pins,
                            s_rlen, s_invm, s_invI, s_npm, s_epm,
                            s_xp, s_up, s_x, s_u, s_lam_ss
                        );
                    }
                    __syncthreads();
                }
            }

            if (J > 0) {
                for (int parity = 0; parity < 2; ++parity) {
                    int n_color = (J - parity + 1) >> 1;
                    if (n_color > 0) {
                        for (int k_loc = tid; k_loc < n_color; k_loc += bd) {
                            int j = 2 * k_loc + parity;
                            cosserat_bend_twist_one(
                                j, EI_x, EI_y, GJ_t, bend_damping, xpbd_omega, dt_sub, has_elem_pins,
                                s_rlen, s_rphi, s_invI, s_epm,
                                s_up, s_u, s_lam_bt
                            );
                        }
                        __syncthreads();
                    }
                }
            }

            for (int i = tid; i < N; i += bd) {
                int off3 = i * 3;
                uint8_t n_pf = has_node_pins ? s_npm[i] : 0;
                cosserat_sdf_contact_one(
                    radius, sdf_mu, has_node_pins, n_pf,
                    has_node_pins ? (npp_env + off3) : nullptr,
                    sdf_buf, s_xp + off3, s_x + off3
                );
            }
            __syncthreads();
        }

        for (int i = tid; i < N; i += bd) {
            int off3 = i * 3;
            uint8_t n_pf = has_node_pins ? s_npm[i] : 0;
            cosserat_finalize_node_one(
                inv_dt, max_speed, has_node_pins, n_pf,
                has_node_pins ? (npp_env + off3) : nullptr,
                s_xp + off3, s_x + off3, s_v + off3
            );
        }
        for (int i = tid; i < M; i += bd) {
            int off3 = i * 3;
            int off4 = i * 4;
            uint8_t e_pf = has_elem_pins ? s_epm[i] : 0;
            cosserat_finalize_elem_one(
                inv_dt, max_ang_speed, has_elem_pins, e_pf,
                has_elem_pins ? (epq_env + off4) : nullptr,
                s_up + off4, s_u + off4, s_w + off3
            );
        }
        __syncthreads();
    }

    for (int i = tid; i < 3 * N; i += bd) {
        x_env[i] = s_x[i];
        v_env[i] = s_v[i];
    }
    for (int i = tid; i < 4 * M; i += bd) u_env[i] = s_u[i];
    for (int i = tid; i < 3 * M; i += bd) w_env[i] = s_w[i];
}
"""
    return preamble + body, sdf_vals


class CosseratRodGpuSolver:
    """Batched NVRTC GPU Cosserat Elastic Rod Solver (Stretch + Shear + Bend + Twist + SDF Contact)."""

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        rest_pos: torch.Tensor,
        rest_quat: torch.Tensor | None = None,
        rest_len: torch.Tensor | None = None,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.002,
        substeps: int = 10,
        xpbd_iters: int = 16,
        xpbd_omega: float = 1.0,
        radius: float = 0.005,
        density: float = 1100.0,
        youngs_modulus: float = 1.0e6,
        poisson_ratio: float = 0.35,
        rayleigh_alpha: float = 1.5,
        angular_damping: float | None = None,
        strain_damping: float = 0.0,
        bend_damping: float = 0.0,
        sdf_mu: float = 0.5,
        max_speed: float = 50.0,
        max_ang_speed: float = 0.0,
        gravity: tuple[float, float, float] | None = None,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        use_fused_megakernel: bool = True,
        use_cuda_graph: bool = False,
        fast_math: bool = False,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for CosseratRodGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if int(batch) <= 0:
            raise ValueError(f'batch must be >= 1, got {batch}')
        if int(xpbd_iters) < 1:
            raise ValueError(f'xpbd_iters must be >= 1, got {xpbd_iters}')
        if not (0.0 < float(xpbd_omega) <= 2.0):
            raise ValueError(f'xpbd_omega must lie in (0, 2], got {xpbd_omega}')
        if float(radius) <= 0.0 or float(density) <= 0.0 or float(youngs_modulus) <= 0.0:
            raise ValueError('radius, density, and youngs_modulus must be strictly positive')
        if not (-1.0 < float(poisson_ratio) < 0.5):
            raise ValueError(f'poisson_ratio must lie in (-1, 0.5), got {poisson_ratio}')

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.xpbd_iters = int(xpbd_iters)
        self.xpbd_omega = float(xpbd_omega)

        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.gravity = tuple(float(g) for g in (gravity if gravity is not None else self.world.gravity_m_s2))

        self.radius = float(radius)
        self.density = float(density)
        self.youngs_modulus = float(youngs_modulus)
        self.poisson_ratio = float(poisson_ratio)
        self.rayleigh_alpha = float(rayleigh_alpha)
        self.angular_damping = float(rayleigh_alpha if angular_damping is None else angular_damping)
        self.strain_damping = float(strain_damping)
        self.bend_damping = float(bend_damping)
        self.sdf_mu = float(sdf_mu)
        self.max_speed = float(max_speed)
        self.max_ang_speed = float(max_ang_speed)
        self.use_fused_megakernel = bool(use_fused_megakernel)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.fast_math = bool(fast_math)
        self._cuda_graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._cg_ext_f: torch.Tensor | None = None
        self._cg_ext_tau: torch.Tensor | None = None

        # Physical circular-rod section constants
        r = self.radius
        E = self.youngs_modulus
        nu = self.poisson_ratio
        self.area = math.pi * r * r
        self.shear_modulus = E / (2.0 * (1.0 + nu))
        self.I_x = 0.25 * math.pi * (r ** 4)
        self.I_y = self.I_x
        self.J_t = 0.5 * math.pi * (r ** 4)
        self.EA = E * self.area
        self.GA = self.shear_modulus * self.area
        self.EI_x = E * self.I_x
        self.EI_y = E * self.I_y
        self.GJ_t = self.shear_modulus * self.J_t

        pos64 = torch.as_tensor(rest_pos, device='cpu', dtype=torch.float64).contiguous()
        if pos64.ndim != 2 or pos64.shape[1] != 3 or pos64.shape[0] < 2:
            raise ValueError(f'rest_pos must have shape (N >= 2, 3), got {tuple(pos64.shape)}')
        self.N = int(pos64.shape[0])
        self.M = self.N - 1
        self.J = max(0, self.M - 1)

        diffs = pos64[1:] - pos64[:-1]
        seg_lens = torch.linalg.vector_norm(diffs, dim=-1)
        if rest_len is None:
            rlen64 = seg_lens.clamp_min(1e-9)
        else:
            rlen64 = torch.as_tensor(rest_len, device='cpu', dtype=torch.float64).reshape(-1)
            if rlen64.shape != (self.M,):
                raise ValueError(f'rest_len must have shape ({self.M},), got {tuple(rlen64.shape)}')

        if rest_quat is None:
            q_list = []
            for k in range(self.M):
                d = diffs[k]
                dn = float(torch.linalg.vector_norm(d).item())
                t_dir = d / dn if dn > 1e-12 else torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
                if k == 0:
                    q_list.append(_quat_from_z_to_vec(t_dir))
                else:
                    # Parallel-transport minimal twist from previous element
                    q_prev = q_list[-1]
                    z_prev = _quat_rot_t(q_prev, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
                    c = float(torch.dot(z_prev, t_dir).clamp(-1.0, 1.0).item())
                    if c > 1.0 - 1e-12:
                        q_list.append(q_prev.clone())
                    elif c < -1.0 + 1e-12:
                        q_list.append(_quat_from_z_to_vec(t_dir))
                    else:
                        cr = torch.linalg.cross(z_prev, t_dir)
                        dq = torch.tensor([float(cr[0]), float(cr[1]), float(cr[2]), 1.0 + c], dtype=torch.float64)
                        dq = dq / torch.linalg.vector_norm(dq).clamp_min(1e-15)
                        q_k = _quat_mul_t(dq, q_prev)
                        q_list.append(q_k / torch.linalg.vector_norm(q_k).clamp_min(1e-15))
            quat64 = torch.stack(q_list, dim=0)
        else:
            quat64 = torch.as_tensor(rest_quat, device='cpu', dtype=torch.float64).contiguous()
            if quat64.shape != (self.M, 4):
                raise ValueError(f'rest_quat must have shape ({self.M}, 4), got {tuple(quat64.shape)}')
            quat64 = quat64 / torch.linalg.vector_norm(quat64, dim=-1, keepdim=True).clamp_min(1e-15)

        # Rest integrated Darboux angle vector phi_rest = 2 * Im(conj(u_i) * s * u_{i+1}) = l_bar * Omega_rest
        if self.J > 0:
            ua = quat64[:-1]
            ub = quat64[1:]
            dot_ab = (ua * ub).sum(dim=-1, keepdim=True)
            ub_s = torch.where(dot_ab >= 0.0, ub, -ub)
            q_rel = _quat_mul_t(_quat_conj_t(ua), ub_s)
            phi_rest64 = 2.0 * q_rel[:, :3]
            l_bar64 = 0.5 * (rlen64[:-1] + rlen64[1:])
            omega_rest64 = phi_rest64 / l_bar64[:, None].clamp_min(1e-12)
        else:
            phi_rest64 = torch.zeros((0, 3), dtype=torch.float64)
            omega_rest64 = torch.zeros((0, 3), dtype=torch.float64)

        # Lumped nodal masses & element principal rotational inertias
        m_elem = self.density * self.area * rlen64
        m_node = torch.zeros((self.N,), dtype=torch.float64)
        m_node[:-1] += 0.5 * m_elem
        m_node[1:] += 0.5 * m_elem
        m_node = m_node.clamp_min(1e-12)
        inv_m_node = 1.0 / m_node

        I1 = m_elem * (0.25 * r * r + (rlen64 * rlen64) / 12.0)
        I3 = torch.maximum(0.5 * m_elem * r * r, 0.02 * I1).clamp_min(1e-18)
        I_elem = torch.stack((I1, I1, I3), dim=-1)
        inv_I_elem = 1.0 / I_elem

        # Move persistent state/geometry buffers to GPU
        self.rest_pos = pos64.to(device=self.device, dtype=self.dtype).contiguous()
        self.rest_quat = quat64.to(device=self.device, dtype=self.dtype).contiguous()
        self.rest_len = rlen64.to(device=self.device, dtype=self.dtype).contiguous()
        self.rest_phi = phi_rest64.to(device=self.device, dtype=self.dtype).contiguous()
        self.rest_darboux = omega_rest64.to(device=self.device, dtype=self.dtype).contiguous()

        self.node_mass = m_node.to(device=self.device, dtype=self.dtype).contiguous()
        self.inv_node_mass = inv_m_node.to(device=self.device, dtype=self.dtype).contiguous()
        self.elem_inertia = I_elem.to(device=self.device, dtype=self.dtype).contiguous()
        self.inv_elem_inertia = inv_I_elem.to(device=self.device, dtype=self.dtype).contiguous()

        self.x = self.rest_pos[None].expand(self.batch, self.N, 3).clone().contiguous()
        self.v = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self.u = self.rest_quat[None].expand(self.batch, self.M, 4).clone().contiguous()
        self.w = torch.zeros((self.batch, self.M, 3), device=self.device, dtype=self.dtype)

        self._x_prev = torch.empty_like(self.x)
        self._u_prev = torch.empty_like(self.u)
        self._lam_ss = torch.zeros((self.batch, self.M, 3), device=self.device, dtype=self.dtype)
        self._lam_bt = torch.zeros((self.batch, max(1, self.J), 3), device=self.device, dtype=self.dtype)

        self._node_pin_mask: torch.Tensor | None = None
        self._node_pin_pos: torch.Tensor | None = None
        self._elem_pin_mask: torch.Tensor | None = None
        self._elem_pin_quat: torch.Tensor | None = None

        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_cosserat_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        self._mod = _compile_continuum_module(
            src,
            'fg_cosserat_v2_mega',
            use_fp64=use_fp64,
            fast_math=self.fast_math,
            kernel_names=(
                'cosserat_predict_kernel',
                'cosserat_stretch_shear_color_kernel',
                'cosserat_bend_twist_color_kernel',
                'cosserat_sdf_contact_kernel',
                'cosserat_finalize_kernel',
                'cosserat_rod_fused_mega_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float

    def close(self) -> None:
        """Release cached CUDA Graphs."""
        self._cuda_graphs.clear()

    def set_pins(
        self,
        node_mask: torch.Tensor | Sequence[bool] | None,
        node_pos: torch.Tensor | None = None,
        elem_mask: torch.Tensor | Sequence[bool] | None = None,
        elem_quat: torch.Tensor | None = None,
    ) -> None:
        """Pin selected nodes (``[N]`` or ``[B, N]``) and/or elements (``[M]`` or ``[B, M]``)."""
        self._cuda_graphs.clear()
        if node_mask is None:
            self._node_pin_mask = None
            self._node_pin_pos = None
        else:
            pm = torch.as_tensor(node_mask, device=self.device, dtype=torch.uint8)
            if pm.ndim == 1:
                pm = pm[None].expand(self.batch, -1)
            if pm.shape != (self.batch, self.N):
                raise ValueError(f'node_mask must have shape (N={self.N},) or (B, N), got {tuple(pm.shape)}')
            self._node_pin_mask = pm.contiguous()

            if node_pos is None:
                self._node_pin_pos = self.x.clone().contiguous()
            else:
                pp = torch.as_tensor(node_pos, device=self.device, dtype=self.dtype)
                if pp.ndim == 2:
                    pp = pp[None].expand(self.batch, -1, -1)
                if pp.shape != (self.batch, self.N, 3):
                    raise ValueError(f'node_pos must have shape (N, 3) or (B, N, 3), got {tuple(pp.shape)}')
                self._node_pin_pos = pp.contiguous()
            m_n = self._node_pin_mask.bool()[..., None]
            self.x.copy_(torch.where(m_n, self._node_pin_pos, self.x))
            self.v.copy_(torch.where(m_n, torch.zeros_like(self.v), self.v))

        if elem_mask is None:
            self._elem_pin_mask = None
            self._elem_pin_quat = None
        else:
            em = torch.as_tensor(elem_mask, device=self.device, dtype=torch.uint8)
            if em.ndim == 1:
                em = em[None].expand(self.batch, -1)
            if em.shape != (self.batch, self.M):
                raise ValueError(f'elem_mask must have shape (M={self.M},) or (B, M), got {tuple(em.shape)}')
            self._elem_pin_mask = em.contiguous()

            if elem_quat is None:
                eq = self.u.clone().contiguous()
            else:
                eq = torch.as_tensor(elem_quat, device=self.device, dtype=self.dtype)
                if eq.ndim == 2:
                    eq = eq[None].expand(self.batch, -1, -1)
                if eq.shape != (self.batch, self.M, 4):
                    raise ValueError(f'elem_quat must have shape (M, 4) or (B, M, 4), got {tuple(eq.shape)}')
                eq = eq / torch.linalg.vector_norm(eq, dim=-1, keepdim=True).clamp_min(1e-12)
                eq = eq.contiguous()
            self._elem_pin_quat = eq
            m_e = self._elem_pin_mask.bool()[..., None]
            self.u.copy_(torch.where(m_e, self._elem_pin_quat, self.u))
            self.w.copy_(torch.where(m_e, torch.zeros_like(self.w), self.w))

    def reset(self) -> None:
        self.x.copy_(self.rest_pos[None].expand(self.batch, self.N, 3))
        self.v.zero_()
        self.u.copy_(self.rest_quat[None].expand(self.batch, self.M, 4))
        self.w.zero_()
        self._lam_ss.zero_()
        self._lam_bt.zero_()
        if self._node_pin_mask is not None and self._node_pin_pos is not None:
            m_n = self._node_pin_mask.bool()[..., None]
            self.x.copy_(torch.where(m_n, self._node_pin_pos, self.x))
        if self._elem_pin_mask is not None and self._elem_pin_quat is not None:
            m_e = self._elem_pin_mask.bool()[..., None]
            self.u.copy_(torch.where(m_e, self._elem_pin_quat, self.u))

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-host-sync selective reset of environments where ``env_mask`` is True."""
        if env_mask is None:
            self.reset()
            return
        mb = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        m3 = mb.reshape(self.batch, 1, 1)
        self.x.copy_(torch.where(m3, self.rest_pos[None].expand(self.batch, self.N, 3), self.x))
        self.v.copy_(torch.where(m3, torch.zeros_like(self.v), self.v))
        self.u.copy_(torch.where(m3, self.rest_quat[None].expand(self.batch, self.M, 4), self.u))
        self.w.copy_(torch.where(m3, torch.zeros_like(self.w), self.w))
        self._lam_ss.copy_(torch.where(m3, torch.zeros_like(self._lam_ss), self._lam_ss))
        self._lam_bt.copy_(torch.where(m3, torch.zeros_like(self._lam_bt), self._lam_bt))
        if self._node_pin_mask is not None and self._node_pin_pos is not None:
            pm = self._node_pin_mask.bool()[..., None] & m3
            self.x.copy_(torch.where(pm, self._node_pin_pos, self.x))
        if self._elem_pin_mask is not None and self._elem_pin_quat is not None:
            em = self._elem_pin_mask.bool()[..., None] & m3
            self.u.copy_(torch.where(em, self._elem_pin_quat, self.u))

    def step(
        self,
        dt: float | None = None,
        ext_forces: torch.Tensor | None = None,
        ext_torques: torch.Tensor | None = None,
        *,
        substeps: int | None = None,
    ) -> None:
        """Advance batched Cosserat rod state over ``dt`` with zero host sync."""
        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return
        n_sub = max(1, int(self.substeps if substeps is None else substeps))

        ext_f_t: torch.Tensor | None = None
        if ext_forces is not None:
            ef = torch.as_tensor(ext_forces, device=self.device, dtype=self.dtype)
            if ef.ndim == 2:
                ef = ef[None].expand(self.batch, -1, -1)
            if ef.shape != (self.batch, self.N, 3):
                raise ValueError(f'ext_forces must have shape (N={self.N}, 3) or (B, N, 3), got {tuple(ef.shape)}')
            ext_f_t = ef.contiguous()

        ext_tau_t: torch.Tensor | None = None
        if ext_torques is not None:
            et = torch.as_tensor(ext_torques, device=self.device, dtype=self.dtype)
            if et.ndim == 2:
                et = et[None].expand(self.batch, -1, -1)
            if et.shape != (self.batch, self.M, 3):
                raise ValueError(f'ext_torques must have shape (M={self.M}, 3) or (B, M, 3), got {tuple(et.shape)}')
            ext_tau_t = et.contiguous()

        if (
            self.use_cuda_graph
            and self.device.type == 'cuda'
            and not torch.cuda.is_current_stream_capturing()
        ):
            has_np = 1 if self._node_pin_mask is not None else 0
            has_ep = 1 if self._elem_pin_mask is not None else 0
            has_ef = 1 if ext_f_t is not None else 0
            has_et = 1 if ext_tau_t is not None else 0

            cg_ef_t: torch.Tensor | None = None
            if has_ef:
                if self._cg_ext_f is None:
                    self._cg_ext_f = torch.empty_like(self.x)
                self._cg_ext_f.copy_(ext_f_t)
                cg_ef_t = self._cg_ext_f

            cg_et_t: torch.Tensor | None = None
            if has_et:
                if self._cg_ext_tau is None:
                    self._cg_ext_tau = torch.empty_like(self.w)
                self._cg_ext_tau.copy_(ext_tau_t)
                cg_et_t = self._cg_ext_tau

            cg_key = (
                dt_tot, n_sub, self.use_fused_megakernel,
                has_np, has_ep, has_ef, has_et,
                self.xpbd_iters, self.xpbd_omega,
                self.gravity, self.rayleigh_alpha, self.angular_damping,
                self.strain_damping, self.bend_damping, self.sdf_mu,
                self.max_speed, self.max_ang_speed,
                self.EA, self.GA, self.EI_x, self.EI_y, self.GJ_t,
            )
            graph = self._cuda_graphs.get(cg_key)
            if graph is None:
                mutable_tensors = (
                    self.x, self.v, self.u, self.w,
                    self._x_prev, self._u_prev, self._lam_ss, self._lam_bt,
                )
                saved = [t.clone() for t in mutable_tensors]
                try:
                    warmup_stream = torch.cuda.Stream(device=self.device)
                    warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
                    with torch.cuda.stream(warmup_stream):
                        for _ in range(2):
                            self._step_eager(dt_tot, n_sub, cg_ef_t, cg_et_t)
                    torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)
                    for t, s in zip(mutable_tensors, saved):
                        t.copy_(s)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self._step_eager(dt_tot, n_sub, cg_ef_t, cg_et_t)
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
            return

        self._step_eager(dt_tot, n_sub, ext_f_t, ext_tau_t)

    def _step_eager(
        self,
        dt_tot: float,
        n_sub: int,
        ext_f_t: torch.Tensor | None,
        ext_tau_t: torch.Tensor | None,
    ) -> None:
        dt_sub = dt_tot / float(n_sub)
        cs = self._c_scalar

        c_B = ctypes.c_int(self.batch)
        c_N = ctypes.c_int(self.N)
        c_M = ctypes.c_int(self.M)
        c_J = ctypes.c_int(self.J)
        c_dt_sub = cs(dt_sub)
        c_omega = cs(self.xpbd_omega)
        has_np = 1 if self._node_pin_mask is not None else 0
        has_ep = 1 if self._elem_pin_mask is not None else 0
        has_ef = 1 if ext_f_t is not None else 0
        has_et = 1 if ext_tau_t is not None else 0
        c_has_np = ctypes.c_int(has_np)
        c_has_ep = ctypes.c_int(has_ep)
        c_has_ef = ctypes.c_int(has_ef)
        c_has_et = ctypes.c_int(has_et)

        p_rlen = _ptr(self.rest_len)
        p_rphi = _ptr(self.rest_phi)
        p_invm = _ptr(self.inv_node_mass)
        p_invI = _ptr(self.inv_elem_inertia)
        p_npm = _ptr(self._node_pin_mask)
        p_npp = _ptr(self._node_pin_pos)
        p_epm = _ptr(self._elem_pin_mask)
        p_epq = _ptr(self._elem_pin_quat)
        p_ef = _ptr(ext_f_t)
        p_et = _ptr(ext_tau_t)
        p_sdf = _ptr(self._sdf_buf)
        p_xp = _ptr(self._x_prev)
        p_x = _ptr(self.x)
        p_v = _ptr(self.v)
        p_up = _ptr(self._u_prev)
        p_u = _ptr(self.u)
        p_w = _ptr(self.w)
        p_lss = _ptr(self._lam_ss)
        p_lbt = _ptr(self._lam_bt)

        if self.use_fused_megakernel and self.N <= 128:
            r_sz = 8 if self.dtype == torch.float64 else 4
            al8 = lambda n: (n + 7) & ~7
            j_alloc = max(1, self.J)
            smem_bytes = 0
            for count in (
                3 * self.N,      # s_x
                3 * self.N,      # s_xp
                3 * self.N,      # s_v
                4 * self.M,      # s_u
                4 * self.M,      # s_up
                3 * self.M,      # s_w
                3 * self.M,      # s_lam_ss
                3 * j_alloc,     # s_lam_bt
                self.N,          # s_invm
                3 * self.M,      # s_invI
                self.M,          # s_rlen
                3 * j_alloc,     # s_rphi
            ):
                smem_bytes = al8(smem_bytes + count * r_sz)
            if has_np:
                smem_bytes = al8(smem_bytes + self.N)
            if has_ep:
                smem_bytes = al8(smem_bytes + self.M)
            if smem_bytes <= 46080:
                bd = min(256, max(32, ((self.N + 31) // 32) * 32))
                self._mod.launch(
                    'cosserat_rod_fused_mega_kernel',
                    (self.batch, 1, 1), (bd, 1, 1),
                    [
                        c_B, c_N, c_M, c_J,
                        ctypes.c_int(n_sub), ctypes.c_int(self.xpbd_iters),
                        c_dt_sub, cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        cs(self.rayleigh_alpha), cs(self.angular_damping),
                        cs(self.max_speed), cs(self.max_ang_speed),
                        cs(self.EA), cs(self.GA), cs(self.strain_damping),
                        cs(self.EI_x), cs(self.EI_y), cs(self.GJ_t), cs(self.bend_damping),
                        c_omega, cs(self.radius), cs(self.sdf_mu),
                        c_has_np, c_has_ep, c_has_ef, c_has_et,
                        p_rlen, p_rphi, p_invm, p_invI,
                        p_npm, p_npp, p_epm, p_epq, p_ef, p_et, p_sdf,
                        p_x, p_v, p_u, p_w,
                    ],
                    shared_mem_bytes=smem_bytes,
                )
                return

        n_blocks = (self.batch * self.N + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        ss_counts = [(self.M - p + 1) // 2 for p in (0, 1)]
        bt_counts = [(self.J - p + 1) // 2 for p in (0, 1)]

        predict_args = [
            c_B, c_N, c_M, c_dt_sub,
            cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
            cs(self.rayleigh_alpha), cs(self.angular_damping),
            cs(self.max_speed), cs(self.max_ang_speed),
            c_has_np, c_has_ep, c_has_ef, c_has_et,
            p_invm, p_invI, p_npm, p_npp, p_epm, p_epq, p_ef, p_et,
            p_xp, p_x, p_v, p_up, p_u, p_w, p_lss, p_lbt, c_J,
        ]
        c_EA, c_GA = cs(self.EA), cs(self.GA)
        c_sdamp = cs(self.strain_damping)
        c_EIx, c_EIy, c_GJt = cs(self.EI_x), cs(self.EI_y), cs(self.GJ_t)
        c_bdamp = cs(self.bend_damping)
        ss_launches = [
            (
                (self.batch * cnt + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS,
                [
                    c_B, c_N, c_M, ctypes.c_int(parity), ctypes.c_int(cnt),
                    c_EA, c_GA, c_sdamp, c_omega, c_dt_sub, c_has_np, c_has_ep,
                    p_rlen, p_invm, p_invI, p_npm, p_epm, p_xp, p_up, p_x, p_u, p_lss,
                ],
            )
            for parity, cnt in enumerate(ss_counts) if cnt > 0
        ]
        bt_launches = [
            (
                (self.batch * cnt + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS,
                [
                    c_B, c_M, c_J, ctypes.c_int(parity), ctypes.c_int(cnt),
                    c_EIx, c_EIy, c_GJt, c_bdamp, c_omega, c_dt_sub, c_has_ep,
                    p_rlen, p_rphi, p_invI, p_epm, p_up, p_u, p_lbt,
                ],
            )
            for parity, cnt in enumerate(bt_counts) if cnt > 0
        ]
        sdf_args = [
            c_B, c_N, cs(self.radius), cs(self.sdf_mu), c_has_np,
            p_npm, p_npp, p_sdf, p_xp, p_x,
        ]
        fin_args = [
            c_B, c_N, c_M, c_dt_sub, cs(self.max_speed), cs(self.max_ang_speed),
            c_has_np, c_has_ep, p_npm, p_npp, p_epm, p_epq,
            p_xp, p_up, p_x, p_v, p_u, p_w,
        ]

        for _ in range(n_sub):
            self._mod.launch(
                'cosserat_predict_kernel',
                (n_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                predict_args,
            )

            for _ in range(self.xpbd_iters):
                for blocks, args in ss_launches:
                    self._mod.launch(
                        'cosserat_stretch_shear_color_kernel',
                        (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        args,
                    )

                for blocks, args in bt_launches:
                    self._mod.launch(
                        'cosserat_bend_twist_color_kernel',
                        (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        args,
                    )

                self._mod.launch(
                    'cosserat_sdf_contact_kernel',
                    (n_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    sdf_args,
                )

            self._mod.launch(
                'cosserat_finalize_kernel',
                (n_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                fin_args,
            )

    def element_centers(self) -> torch.Tensor:
        """Return element midpoint coordinates ``[B, M, 3]``."""
        return 0.5 * (self.x[:, :-1, :] + self.x[:, 1:, :])

    def element_directors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return orthonormal material directors ``(d1, d2, d3)`` each ``[B, M, 3]``."""
        u = self.u
        zeros = torch.zeros((self.batch, self.M), device=self.device, dtype=self.dtype)
        ones = torch.ones((self.batch, self.M), device=self.device, dtype=self.dtype)
        e1 = torch.stack((ones, zeros, zeros), dim=-1)
        e2 = torch.stack((zeros, ones, zeros), dim=-1)
        e3 = torch.stack((zeros, zeros, ones), dim=-1)
        return _quat_rot_t(u, e1), _quat_rot_t(u, e2), _quat_rot_t(u, e3)

    def check_finite(self) -> bool:
        return bool(
            torch.isfinite(self.x).all().item()
            and torch.isfinite(self.v).all().item()
            and torch.isfinite(self.u).all().item()
            and torch.isfinite(self.w).all().item()
        )
