"""Universal Topology-Driven Differentiable FlexGraph NVRTC GPU Solver (`FlexGraphDiffGpuSolver`).

Compiles ANY ``RigidFlexGraph`` + ``ComposableSDFWorld`` into a paired **Forward-Tape +
Analytical Implicit Function Theorem (IFT) Reverse-Mode Adjoint** NVRTC GPU kernel (zero
``nvcc``, native ``sm_120`` CUBIN execution in both FP64 exact reference mode and fast FP32
mode), wrapped in a native ``torch.autograd.Function`` (``rollout_diff`` & ``step_diff``).

Supports exact reverse-mode VJPs w.r.t.:
  * Actuator command trajectories ``act_targets [B, T, N_act]`` (tendon servos & joint targets)
  * Initial Markov state ``(x0, v0, act_state0, ten_tens0, contact_state0)`` (rigid + interior)
  * Batched per-environment physical parameters ``diff_params [B, 4]``:
      - ``0: beam_E_scale``     (corotational beam Young's modulus / stiffness scale)
      - ``1: body_mass_scale``  (rigid body mass & inertia scale)
      - ``2: contact_mu_scale`` (contact site friction coefficient scale)
      - ``3: joint_kp_scale``   (actuated joint proportional stiffness scale)
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import math
from typing import Any

import torch

from flexgraph.contact import CONTACT_MODE_MAP
from flexgraph.gpu_nvrtc import (
    _JOINT_TYPE_MAP,
    _TENDON_MODE_MAP,
    _load_common_cuh,
    _pack_sparse26,
    _ptr,
    is_gpu_nvrtc_available,
)
from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import (
    beam_local_matrices,
    compute_section_properties,
    midpoint_frame,
    quat_conj,
    quat_log,
    quat_mul,
    quat_rotate,
    skew,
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
from flexgraph.gpu_nvrtc import _GRID_HFIELD_DEVICE_CUH, _encode_grid_hfield
from flexgraph.solver import CondensedBundleRom, _apply_timoshenko_shear
from serpworm.physics.rom_nvrtc import NvrtcModule

__all__ = [
    'DIFF_PARAM_NAMES',
    'DiffFlexGraphState',
    'FlexGraphDiffGpuSolver',
    'is_diff_gpu_available',
    'quat_to_mat_diff',
]

DIFF_PARAM_NAMES: tuple[str, ...] = (
    'beam_E_scale',
    'body_mass_scale',
    'contact_mu_scale',
    'joint_kp_scale',
)

_DIFF_MODULE_CACHE: dict[str, NvrtcModule] = {}
_NEXT_SOLVER_UID: int = 0


def is_diff_gpu_available() -> bool:
    """Return True when a CUDA GPU and bundled NVRTC runtime are available."""
    return bool(is_gpu_nvrtc_available())


def quat_to_mat_diff(q: torch.Tensor) -> torch.Tensor:
    """Differentiable quaternion ``[..., 4]`` ``(x, y, z, w)`` -> rotation matrix ``[..., 3, 3]``."""
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


@dataclass
class DiffFlexGraphState:
    """Complete Markov state of ``B`` parallel FlexGraph robots on GPU."""

    x: torch.Tensor          # [B, D, 7]
    v: torch.Tensor          # [B, D, 6]
    act_state: torch.Tensor  # [B, N_act]
    ten_tens: torch.Tensor   # [B, N_ten]
    rut: torch.Tensor        # [B, M]
    mem: torch.Tensor        # [B, M, 3]
    spin: torch.Tensor       # [B, M]
    angle: torch.Tensor      # [B, M]
    play: torch.Tensor       # [B, M]

    @property
    def batch(self) -> int:
        return int(self.x.size(0))

    def detach(self) -> DiffFlexGraphState:
        return DiffFlexGraphState(
            x=self.x.detach(),
            v=self.v.detach(),
            act_state=self.act_state.detach(),
            ten_tens=self.ten_tens.detach(),
            rut=self.rut.detach(),
            mem=self.mem.detach(),
            spin=self.spin.detach(),
            angle=self.angle.detach(),
            play=self.play.detach(),
        )

    def clone(self) -> DiffFlexGraphState:
        return DiffFlexGraphState(
            x=self.x.clone(),
            v=self.v.clone(),
            act_state=self.act_state.clone(),
            ten_tens=self.ten_tens.clone(),
            rut=self.rut.clone(),
            mem=self.mem.clone(),
            spin=self.spin.clone(),
            angle=self.angle.clone(),
            play=self.play.clone(),
        )

    def expand_batch(self, batch: int) -> DiffFlexGraphState:
        b = int(batch)
        if self.batch == b:
            return self.clone()
        if self.batch != 1:
            raise ValueError(f'Can only expand from B=1, got B={self.batch}')
        return DiffFlexGraphState(
            x=self.x.expand(b, -1, -1).clone().contiguous(),
            v=self.v.expand(b, -1, -1).clone().contiguous(),
            act_state=self.act_state.expand(b, -1).clone().contiguous(),
            ten_tens=self.ten_tens.expand(b, -1).clone().contiguous(),
            rut=self.rut.expand(b, -1).clone().contiguous(),
            mem=self.mem.expand(b, -1, -1).clone().contiguous(),
            spin=self.spin.expand(b, -1).clone().contiguous(),
            angle=self.angle.expand(b, -1).clone().contiguous(),
            play=self.play.expand(b, -1).clone().contiguous(),
        )

    def where_reset(self, mask: torch.Tensor, reset_state: DiffFlexGraphState) -> DiffFlexGraphState:
        m1 = mask[:, None]
        m2 = mask[:, None, None]
        return DiffFlexGraphState(
            x=torch.where(m2, reset_state.x, self.x),
            v=torch.where(m2, reset_state.v, self.v),
            act_state=torch.where(m1, reset_state.act_state, self.act_state),
            ten_tens=torch.where(m1, reset_state.ten_tens, self.ten_tens),
            rut=torch.where(m1, reset_state.rut, self.rut),
            mem=torch.where(m2, reset_state.mem, self.mem),
            spin=torch.where(m1, reset_state.spin, self.spin),
            angle=torch.where(m1, reset_state.angle, self.angle),
            play=torch.where(m1, reset_state.play, self.play),
        )


# ---------------------------------------------------------------------------
# Analytical Reverse-Mode CUDA Device Library (appended after flexgraph_common.cuh)
# ---------------------------------------------------------------------------
_DIFF_ADJOINT_CUH = r"""
#if FG_USE_FP64
#define QLOG_THR 1e-5
#define QEXP_THR 1e-4
#else
#define QLOG_THR 1e-3f
#define QEXP_THR 1e-2f
#endif

// ---------------------------------------------------------------------------
// Analytical Reverse-Mode 3D / SO(3) / SE(3) / Midpoint Frame Primitives
// ---------------------------------------------------------------------------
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

__device__ __forceinline__ void qmul_bwd(
    const real_t a[4], const real_t b[4], const real_t bar_out[4],
    real_t bar_a[4], real_t bar_b[4]
) {
    real_t bc[4] = {-b[0], -b[1], -b[2], b[3]};
    real_t ac[4] = {-a[0], -a[1], -a[2], a[3]};
    real_t da[4], db[4];
    qmul(bar_out, bc, da);
    qmul(ac, bar_out, db);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { bar_a[i] += da[i]; bar_b[i] += db[i]; }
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

__device__ __forceinline__ void qto_mat_bwd(
    const real_t q[4], const real_t bar_R[9], real_t bar_q[4]
) {
    real_t x = q[0], y = q[1], z = q[2], w = q[3];
    real_t b13 = bar_R[1] + bar_R[3];
    real_t b26 = bar_R[2] + bar_R[6];
    real_t b57 = bar_R[5] + bar_R[7];
    real_t d75 = bar_R[7] - bar_R[5];
    real_t d26 = bar_R[2] - bar_R[6];
    real_t d31 = bar_R[3] - bar_R[1];
    bar_q[0] += R(2.0) * (R(-2.0) * x * (bar_R[4] + bar_R[8]) + y * b13 + z * b26 + w * d75);
    bar_q[1] += R(2.0) * (R(-2.0) * y * (bar_R[0] + bar_R[8]) + x * b13 + z * b57 + w * d26);
    bar_q[2] += R(2.0) * (R(-2.0) * z * (bar_R[0] + bar_R[4]) + x * b26 + y * b57 + w * d31);
    bar_q[3] += R(2.0) * (x * d75 + y * d26 + z * d31);
}

__device__ __forceinline__ void qlog_bwd(
    const real_t q_in[4], const real_t bar_out[3], real_t bar_q[4]
) {
    real_t s = (q_in[3] < R(0.0)) ? R(-1.0) : R(1.0);
    real_t x = s * q_in[0], y = s * q_in[1], z = s * q_in[2], w = s * q_in[3];
    real_t n2 = x * x + y * y + z * z;
    real_t n = r_sqrt(n2);
    real_t r2 = r_max(n2 + w * w, EPS_NORM * EPS_NORM);
    real_t sc, d_sc_dn_over_n;
    if (n > QLOG_THR) {
        sc = (R(2.0) * r_atan2(n, w)) / n;
        d_sc_dn_over_n = (R(2.0) * w / r2 - sc) / n2;
    } else {
        real_t ws = r_max(w, EPS_SAFE);
        real_t inv_w = R(1.0) / ws;
        real_t inv_w2 = inv_w * inv_w;
        real_t t = n2 * inv_w2;
        sc = R(2.0) * inv_w * (R(1.0) - t * (R(1.0) / R(3.0)) + t * t * (R(1.0) / R(5.0)));
        d_sc_dn_over_n = inv_w * inv_w2 * (R(-4.0) / R(3.0) + (R(8.0) / R(5.0)) * t);
    }
    real_t p = bar_out[0] * x + bar_out[1] * y + bar_out[2] * z;
    bar_q[0] += s * (sc * bar_out[0] + p * d_sc_dn_over_n * x);
    bar_q[1] += s * (sc * bar_out[1] + p * d_sc_dn_over_n * y);
    bar_q[2] += s * (sc * bar_out[2] + p * d_sc_dn_over_n * z);
    bar_q[3] += s * (p * (R(-2.0) / r2));
}

__device__ __forceinline__ void qexp_step_bwd(
    const real_t q[4], const real_t ang_vel[3], real_t dt,
    const real_t bar_out[4], real_t bar_q[4], real_t bar_ang_vel[3]
) {
    real_t o[3] = {R(0.5) * dt * ang_vel[0], R(0.5) * dt * ang_vel[1], R(0.5) * dt * ang_vel[2]};
    real_t t2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
    real_t th = r_sqrt(t2);
    real_t sc = (th < QEXP_THR)
                    ? (R(1.0) - t2 * (R(1.0) / R(6.0)) + t2 * t2 * (R(1.0) / R(120.0)))
                    : (r_sin(th) / th);
    real_t c1 = (th < QEXP_THR)
                    ? (R(-1.0) / R(3.0) + t2 * (R(1.0) / R(30.0)) - t2 * t2 * (R(1.0) / R(840.0)))
                    : ((r_cos(th) - sc) / t2);
    real_t eq[4] = {o[0] * sc, o[1] * sc, o[2] * sc, r_cos(th)};
    real_t qn[4], qout[4];
    qmul(eq, q, qn);
    unit4(qn, qout);

    real_t bar_qn[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    unit4_bwd(qn, qout, bar_out, bar_qn);
    real_t bar_eq[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    qmul_bwd(eq, q, bar_qn, bar_eq, bar_q);

    real_t dot_eo = bar_eq[0] * o[0] + bar_eq[1] * o[1] + bar_eq[2] * o[2];
    real_t coef_o = c1 * dot_eo - sc * bar_eq[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        bar_ang_vel[i] += R(0.5) * dt * (sc * bar_eq[i] + coef_o * o[i]);
    }
}

__device__ __forceinline__ void align_quat_to_tangent_bwd(
    const real_t q[4], const real_t t[3], const real_t bar_out[4],
    real_t bar_q[4], real_t bar_t[3]
) {
    real_t ex[3] = {R(1.0), R(0.0), R(0.0)};
    real_t a[3]; qrot(q, ex, a);
    real_t c = dot3(a, t);
    real_t cr[3]; cross3(a, t, cr);
    real_t r_raw[4] = {cr[0], cr[1], cr[2], R(1.0) + c};
    real_t r[4]; unit4(r_raw, r);

    real_t bar_r[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    qmul_bwd(r, q, bar_out, bar_r, bar_q);
    real_t bar_r_raw[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    unit4_bwd(r_raw, r, bar_r, bar_r_raw);
    real_t bar_a[3] = {bar_r_raw[3] * t[0], bar_r_raw[3] * t[1], bar_r_raw[3] * t[2]};
    bar_t[0] += bar_r_raw[3] * a[0];
    bar_t[1] += bar_r_raw[3] * a[1];
    bar_t[2] += bar_r_raw[3] * a[2];
    cross3_bwd(a, t, bar_r_raw, bar_a, bar_t);
    real_t dummy_ex[3] = {R(0.0), R(0.0), R(0.0)};
    qrot_bwd(q, ex, bar_a, bar_q, dummy_ex);
}

__device__ __noinline__ void midpoint_frame_bwd(
    const real_t p0[3], const real_t p3[3],
    const real_t q0[4], const real_t q1[4],
    real_t L,
    const real_t bar_center[3], const real_t bar_r_out[4],
    real_t bar_p0[3], real_t bar_p3[3],
    real_t bar_q0[4], real_t bar_q1[4]
) {
    real_t ex[3] = {R(1.0), R(0.0), R(0.0)};
    real_t t0[3], t1[3];
    qrot(q0, ex, t0);
    qrot(q1, ex, t1);
    real_t L3 = L * (R(1.0) / R(3.0));
    real_t p1[3] = {p0[0] + L3 * t0[0], p0[1] + L3 * t0[1], p0[2] + L3 * t0[2]};
    real_t p2[3] = {p3[0] - L3 * t1[0], p3[1] - L3 * t1[1], p3[2] - L3 * t1[2]};
    real_t d10[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    real_t d21[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
    real_t d30[3] = {p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]};
    bool compressed = (dot3(d10, d21) < R(0.0)) && (norm3(d30) < R(0.4) * L);
    if (compressed) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            bar_p0[i] += R(0.5) * bar_center[i];
            bar_p3[i] += R(0.5) * bar_center[i];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) bar_q0[i] += bar_r_out[i];
        return;
    }

    real_t td[3] = {
        R(-0.75) * p0[0] - R(0.75) * p1[0] + R(0.75) * p2[0] + R(0.75) * p3[0],
        R(-0.75) * p0[1] - R(0.75) * p1[1] + R(0.75) * p2[1] + R(0.75) * p3[1],
        R(-0.75) * p0[2] - R(0.75) * p1[2] + R(0.75) * p2[2] + R(0.75) * p3[2]
    };
    real_t t_dir[3]; unit3(td, t_dir);
    real_t r0[4], r1_orig[4], r1[4];
    align_quat_to_tangent(q0, t_dir, r0);
    align_quat_to_tangent(q1, t_dir, r1_orig);
    real_t s_flip = (r0[0]*r1_orig[0] + r0[1]*r1_orig[1] + r0[2]*r1_orig[2] + r0[3]*r1_orig[3] < R(0.0))
                        ? R(-1.0) : R(1.0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) r1[i] = s_flip * r1_orig[i];
    real_t rsum[4] = {r0[0] + r1[0], r0[1] + r1[1], r0[2] + r1[2], r0[3] + r1[3]};
    real_t ru[4]; unit4(rsum, ru);

    real_t bar_ru[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t bar_t_dir[3] = {R(0.0), R(0.0), R(0.0)};
    align_quat_to_tangent_bwd(ru, t_dir, bar_r_out, bar_ru, bar_t_dir);

    real_t bar_rsum[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    unit4_bwd(rsum, ru, bar_ru, bar_rsum);

    real_t bar_r1_orig[4] = {s_flip * bar_rsum[0], s_flip * bar_rsum[1], s_flip * bar_rsum[2], s_flip * bar_rsum[3]};
    align_quat_to_tangent_bwd(q1, t_dir, bar_r1_orig, bar_q1, bar_t_dir);
    align_quat_to_tangent_bwd(q0, t_dir, bar_rsum, bar_q0, bar_t_dir);

    real_t bar_td[3] = {R(0.0), R(0.0), R(0.0)};
    unit3_bwd(td, t_dir, bar_t_dir, bar_td);

    real_t bar_t0[3], bar_t1[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t bp1 = R(0.375) * bar_center[i] - R(0.75) * bar_td[i];
        real_t bp2 = R(0.375) * bar_center[i] + R(0.75) * bar_td[i];
        bar_p0[i] += R(0.125) * bar_center[i] - R(0.75) * bar_td[i] + bp1;
        bar_p3[i] += R(0.125) * bar_center[i] + R(0.75) * bar_td[i] + bp2;
        bar_t0[i] = L3 * bp1;
        bar_t1[i] = -L3 * bp2;
    }
    real_t dummy_ex[3] = {R(0.0), R(0.0), R(0.0)};
    qrot_bwd(q0, ex, bar_t0, bar_q0, dummy_ex);
    qrot_bwd(q1, ex, bar_t1, bar_q1, dummy_ex);
}

// ---------------------------------------------------------------------------
// Cholesky Solve-Only Using Cached Lower-Triangular Factor (Zero Refactor!)
// ---------------------------------------------------------------------------
__device__ __noinline__ void chol_packed_solve_only_strided(
    int N, const real_t* L, int64_t stride_L, real_t* rhs, int64_t stride_rhs
) {
    for (int i = 0; i < N; ++i) {
        int ri = (i * (i + 1)) >> 1;
        real_t sum = rhs[(int64_t)i * stride_rhs];
        for (int k = 0; k < i; ++k) sum -= L[(int64_t)(ri + k) * stride_L] * rhs[(int64_t)k * stride_rhs];
        rhs[(int64_t)i * stride_rhs] = sum / L[(int64_t)(ri + i) * stride_L];
    }
    for (int i = N - 1; i >= 0; --i) {
        real_t sum = rhs[(int64_t)i * stride_rhs];
        for (int k = i + 1; k < N; ++k) {
            sum -= L[(int64_t)(((k * (k + 1)) >> 1) + i) * stride_L] * rhs[(int64_t)k * stride_rhs];
        }
        rhs[(int64_t)i * stride_rhs] = sum / L[(int64_t)(((i * (i + 1)) >> 1) + i) * stride_L];
    }
}

// ---------------------------------------------------------------------------
// Exact Reverse-Mode VJP of Sparse 26-Entry Corotational Beam Element
// ---------------------------------------------------------------------------
__device__ __noinline__ void beam_elem_eval_26_bwd(
    const real_t x0[7], const real_t x1[7],
    const real_t v0[6], const real_t v1[6],
    const real_t vn0[6], const real_t vn1[6],
    const real_t lam0[6], const real_t lam1[6],
    const real_t grav[3],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    real_t L,
    const real_t u_rest[12],
    const real_t K26[26], const real_t M26[26], const real_t A26[26],
    real_t h,
    real_t e_scale,
    real_t rayleigh_alpha,
    real_t rayleigh_beta,
    real_t bar_x0[7], real_t bar_x1[7],
    real_t bar_v0[6], real_t bar_v1[6],
    real_t& bar_e_scale
) {
    real_t q0_c[4], q1_c[4], o0[3] = {R(0.0), R(0.0), R(0.0)}, o1[3] = {R(0.0), R(0.0), R(0.0)};
    if (has_ca) {
        qmul(x0 + 3, ca + 3, q0_c);
        qrot(x0 + 3, ca, o0);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) q0_c[i] = x0[3 + i];
    }
    if (has_cb) {
        qmul(x1 + 3, cb + 3, q1_c);
        qrot(x1 + 3, cb, o1);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) q1_c[i] = x1[3 + i];
    }
    real_t p0[3] = {x0[0] + o0[0], x0[1] + o0[1], x0[2] + o0[2]};
    real_t p1[3] = {x1[0] + o1[0], x1[1] + o1[1], x1[2] + o1[2]};

    real_t center[3], r_mid[4], inv_r[4], Rm[9];
    midpoint_frame(p0, p1, q0_c, q1_c, L, center, r_mid);
    qconj(r_mid, inv_r);
    qto_mat(r_mid, Rm);

    real_t dp0[3] = {p0[0] - center[0], p0[1] - center[1], p0[2] - center[2]};
    real_t dp1[3] = {p1[0] - center[0], p1[1] - center[1], p1[2] - center[2]};
    real_t qr0[4], qr1[4], u[12], du[12];
    qmul(inv_r, q0_c, qr0);
    qmul(inv_r, q1_c, qr1);
    qrot(inv_r, dp0, u + 0);
    qlog(qr0, u + 3);
    qrot(inv_r, dp1, u + 6);
    qlog(qr1, u + 9);
    #pragma unroll
    for (int k = 0; k < 12; ++k) du[k] = u[k] - u_rest[k];

    // Clamp-transformed 12D vectors for v_k+hg, v_next, lam
    real_t vc_k[12] = {
        v0[0] + h * grav[0], v0[1] + h * grav[1], v0[2] + h * grav[2], v0[3], v0[4], v0[5],
        v1[0] + h * grav[0], v1[1] + h * grav[1], v1[2] + h * grav[2], v1[3], v1[4], v1[5]
    };
    real_t vc_n[12] = {vn0[0], vn0[1], vn0[2], vn0[3], vn0[4], vn0[5], vn1[0], vn1[1], vn1[2], vn1[3], vn1[4], vn1[5]};
    real_t lc[12]   = {lam0[0], lam0[1], lam0[2], lam0[3], lam0[4], lam0[5], lam1[0], lam1[1], lam1[2], lam1[3], lam1[4], lam1[5]};

    if (has_ca) {
        real_t c0[3], cn0[3], cl0[3];
        cross3(o0, v0 + 3, c0);
        cross3(o0, vn0 + 3, cn0);
        cross3(o0, lam0 + 3, cl0);
        #pragma unroll
        for (int i = 0; i < 3; ++i) { vc_k[i] -= c0[i]; vc_n[i] -= cn0[i]; lc[i] -= cl0[i]; }
    }
    if (has_cb) {
        real_t c1[3], cn1[3], cl1[3];
        cross3(o1, v1 + 3, c1);
        cross3(o1, vn1 + 3, cn1);
        cross3(o1, lam1 + 3, cl1);
        #pragma unroll
        for (int i = 0; i < 3; ++i) { vc_k[6+i] -= c1[i]; vc_n[6+i] -= cn1[i]; lc[6+i] -= cl1[i]; }
    }

    real_t vl_k[12], vl_n[12], ll[12];
    for (int sl = 0; sl < 4; ++sl) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            vl_k[sl*3+i] = Rm[0*3+i]*vc_k[sl*3+0] + Rm[1*3+i]*vc_k[sl*3+1] + Rm[2*3+i]*vc_k[sl*3+2];
            vl_n[sl*3+i] = Rm[0*3+i]*vc_n[sl*3+0] + Rm[1*3+i]*vc_n[sl*3+1] + Rm[2*3+i]*vc_n[sl*3+2];
            ll[sl*3+i]   = Rm[0*3+i]*lc[sl*3+0]   + Rm[1*3+i]*lc[sl*3+1]   + Rm[2*3+i]*lc[sl*3+2];
        }
    }

    real_t A_eff_buf[26];
    const real_t* Ap = A26;
    real_t cK_base = h * rayleigh_beta + h * h;
    if (e_scale != R(1.0)) {
        real_t cM = R(1.0) + h * rayleigh_alpha;
        real_t cK = cK_base * e_scale;
        for (int k = 0; k < 26; ++k) A_eff_buf[k] = cM * M26[k] + cK * K26[k];
        Ap = A_eff_buf;
    }

    real_t mv_k[12], ku[12], a_vn[12], a_ll[12], m_ll[12], k_ll[12], k_vn[12];
    matvec26(M26, vl_k, mv_k);
    matvec26(K26, du, ku);
    matvec26(Ap, vl_n, a_vn);
    matvec26(Ap, ll, a_ll);
    matvec26(M26, ll, m_ll);
    matvec26(K26, ll, k_ll);
    matvec26(K26, vl_n, k_vn);

    real_t f_eff[12], bar_u[12], bar_vln[12], bar_vlk[12];
    real_t de_acc = R(0.0);
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        f_eff[k] = mv_k[k] - h * e_scale * ku[k] - a_vn[k];
        de_acc += ll[k] * (-h * ku[k] - cK_base * k_vn[k]);
        bar_u[k] = -h * e_scale * k_ll[k];
        bar_vln[k] = -a_ll[k];
        bar_vlk[k] = m_ll[k];
    }
    bar_e_scale += de_acc;

    real_t bar_Rm[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    for (int sl = 0; sl < 4; ++sl) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                bar_Rm[i*3+j] += lc[sl*3+i] * f_eff[sl*3+j]
                               + vc_n[sl*3+i] * bar_vln[sl*3+j]
                               + vc_k[sl*3+i] * bar_vlk[sl*3+j];
            }
        }
    }

    // World clamp cotangents -> bar_v0, bar_v1, bar_o0, bar_o1
    real_t bar_lc0[3], bar_vcn0[3], bar_vck0[3], bar_vck0_w[3];
    real_t bar_lc1[3], bar_vcn1[3], bar_vck1[3], bar_vck1_w[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        bar_lc0[i]   = Rm[i*3+0]*f_eff[0]   + Rm[i*3+1]*f_eff[1]   + Rm[i*3+2]*f_eff[2];
        bar_vcn0[i]  = Rm[i*3+0]*bar_vln[0] + Rm[i*3+1]*bar_vln[1] + Rm[i*3+2]*bar_vln[2];
        bar_vck0[i]  = Rm[i*3+0]*bar_vlk[0] + Rm[i*3+1]*bar_vlk[1] + Rm[i*3+2]*bar_vlk[2];
        bar_vck0_w[i]= Rm[i*3+0]*bar_vlk[3] + Rm[i*3+1]*bar_vlk[4] + Rm[i*3+2]*bar_vlk[5];

        bar_lc1[i]   = Rm[i*3+0]*f_eff[6]   + Rm[i*3+1]*f_eff[7]   + Rm[i*3+2]*f_eff[8];
        bar_vcn1[i]  = Rm[i*3+0]*bar_vln[6] + Rm[i*3+1]*bar_vln[7] + Rm[i*3+2]*bar_vln[8];
        bar_vck1[i]  = Rm[i*3+0]*bar_vlk[6] + Rm[i*3+1]*bar_vlk[7] + Rm[i*3+2]*bar_vlk[8];
        bar_vck1_w[i]= Rm[i*3+0]*bar_vlk[9] + Rm[i*3+1]*bar_vlk[10]+ Rm[i*3+2]*bar_vlk[11];

        bar_v0[i]   += bar_vck0[i];
        bar_v0[3+i] += bar_vck0_w[i];
        bar_v1[i]   += bar_vck1[i];
        bar_v1[3+i] += bar_vck1_w[i];
    }

    real_t bar_o0[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bar_o1[3] = {R(0.0), R(0.0), R(0.0)};
    real_t dummy3[3] = {R(0.0), R(0.0), R(0.0)};
    if (has_ca) {
        real_t nv[3] = {-bar_vck0[0], -bar_vck0[1], -bar_vck0[2]};
        real_t nn[3] = {-bar_vcn0[0], -bar_vcn0[1], -bar_vcn0[2]};
        real_t nl[3] = {-bar_lc0[0],  -bar_lc0[1],  -bar_lc0[2]};
        cross3_bwd(o0, v0 + 3, nv, bar_o0, bar_v0 + 3);
        cross3_bwd(o0, vn0 + 3, nn, bar_o0, dummy3);
        cross3_bwd(o0, lam0 + 3, nl, bar_o0, dummy3);
    }
    if (has_cb) {
        real_t nv[3] = {-bar_vck1[0], -bar_vck1[1], -bar_vck1[2]};
        real_t nn[3] = {-bar_vcn1[0], -bar_vcn1[1], -bar_vcn1[2]};
        real_t nl[3] = {-bar_lc1[0],  -bar_lc1[1],  -bar_lc1[2]};
        cross3_bwd(o1, v1 + 3, nv, bar_o1, bar_v1 + 3);
        cross3_bwd(o1, vn1 + 3, nn, bar_o1, dummy3);
        cross3_bwd(o1, lam1 + 3, nl, bar_o1, dummy3);
    }

    // Pull back bar_u & bar_Rm through midpoint_frame
    real_t bar_inv_r[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t bar_dp0[3] = {R(0.0), R(0.0), R(0.0)}, bar_dp1[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bar_qr0[4] = {R(0.0), R(0.0), R(0.0), R(0.0)}, bar_qr1[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    qrot_bwd(inv_r, dp0, bar_u + 0, bar_inv_r, bar_dp0);
    qlog_bwd(qr0, bar_u + 3, bar_qr0);
    qrot_bwd(inv_r, dp1, bar_u + 6, bar_inv_r, bar_dp1);
    qlog_bwd(qr1, bar_u + 9, bar_qr1);

    real_t bar_q0_c[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t bar_q1_c[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    qmul_bwd(inv_r, q0_c, bar_qr0, bar_inv_r, bar_q0_c);
    qmul_bwd(inv_r, q1_c, bar_qr1, bar_inv_r, bar_q1_c);

    real_t bar_r_mid[4] = {-bar_inv_r[0], -bar_inv_r[1], -bar_inv_r[2], bar_inv_r[3]};
    qto_mat_bwd(r_mid, bar_Rm, bar_r_mid);

    real_t bar_p0[3] = {bar_dp0[0], bar_dp0[1], bar_dp0[2]};
    real_t bar_p1[3] = {bar_dp1[0], bar_dp1[1], bar_dp1[2]};
    real_t bar_center[3] = {-(bar_dp0[0] + bar_dp1[0]), -(bar_dp0[1] + bar_dp1[1]), -(bar_dp0[2] + bar_dp1[2])};
    midpoint_frame_bwd(p0, p1, q0_c, q1_c, L, bar_center, bar_r_mid, bar_p0, bar_p1, bar_q0_c, bar_q1_c);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        bar_x0[i] += bar_p0[i]; bar_o0[i] += bar_p0[i];
        bar_x1[i] += bar_p1[i]; bar_o1[i] += bar_p1[i];
    }
    real_t dummy4[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    if (has_ca) {
        qmul_bwd(x0 + 3, ca + 3, bar_q0_c, bar_x0 + 3, dummy4);
        qrot_bwd(x0 + 3, ca, bar_o0, bar_x0 + 3, dummy3);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) bar_x0[3 + i] += bar_q0_c[i];
    }
    if (has_cb) {
        qmul_bwd(x1 + 3, cb + 3, bar_q1_c, bar_x1 + 3, dummy4);
        qrot_bwd(x1 + 3, cb, bar_o1, bar_x1 + 3, dummy3);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) bar_x1[3 + i] += bar_q1_c[i];
    }
}

// ---------------------------------------------------------------------------
// Exact Reverse-Mode VJP of Tangent Basis & Unified AnisotropicPatchContact
// ---------------------------------------------------------------------------
__device__ __forceinline__ void safe_orthonormal_tangent_basis_bwd(
    const real_t normal_w[3],
    const real_t axle_w[3],
    const real_t fwd_hint_w[3],
    bool is_wheel,
    const real_t bar_forward_in[3],
    const real_t bar_lateral[3],
    real_t bar_normal_w[3],
    real_t bar_axle_w[3],
    real_t bar_fwd_hint_w[3]
) {
    real_t alt[3] = {
        (r_abs(normal_w[0]) < R(0.9)) ? R(1.0) : R(0.0),
        (r_abs(normal_w[0]) < R(0.9)) ? R(0.0) : R(1.0),
        R(0.0)
    };
    real_t c_fb[3], fwd_fb[3];
    cross3(normal_w, alt, c_fb);
    unit3(c_fb, fwd_fb);

    real_t dn = dot3(fwd_hint_w, normal_w);
    real_t fp[3] = {fwd_hint_w[0] - dn * normal_w[0], fwd_hint_w[1] - dn * normal_w[1], fwd_hint_w[2] - dn * normal_w[2]};
    real_t pn = norm3(fp);
    real_t fwd_other[3];
    bool use_fp = (pn > R(1e-8));
    if (use_fp) {
        real_t inv = R(1.0) / r_max(pn, EPS_NORM);
        fwd_other[0] = fp[0] * inv; fwd_other[1] = fp[1] * inv; fwd_other[2] = fp[2] * inv;
    } else {
        fwd_other[0] = fwd_fb[0]; fwd_other[1] = fwd_fb[1]; fwd_other[2] = fwd_fb[2];
    }

    real_t fw[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wn = R(0.0);
    bool use_wheel_fw = false;
    real_t forward[3];
    if (is_wheel) {
        cross3(normal_w, axle_w, fw);
        wn = norm3(fw);
        if (wn > R(1e-8)) {
            use_wheel_fw = true;
            real_t inv = R(1.0) / r_max(wn, EPS_NORM);
            forward[0] = fw[0] * inv; forward[1] = fw[1] * inv; forward[2] = fw[2] * inv;
        } else {
            forward[0] = fwd_other[0]; forward[1] = fwd_other[1]; forward[2] = fwd_other[2];
        }
    } else {
        forward[0] = fwd_other[0]; forward[1] = fwd_other[1]; forward[2] = fwd_other[2];
    }
    real_t lat_raw[3], lateral[3];
    cross3(normal_w, forward, lat_raw);
    unit3(lat_raw, lateral);

    real_t bar_forward[3] = {bar_forward_in[0], bar_forward_in[1], bar_forward_in[2]};
    real_t bar_lat_raw[3] = {R(0.0), R(0.0), R(0.0)};
    unit3_bwd(lat_raw, lateral, bar_lateral, bar_lat_raw);
    cross3_bwd(normal_w, forward, bar_lat_raw, bar_normal_w, bar_forward);

    if (use_wheel_fw) {
        real_t bar_fw[3] = {R(0.0), R(0.0), R(0.0)};
        unit3_bwd(fw, forward, bar_forward, bar_fw);
        cross3_bwd(normal_w, axle_w, bar_fw, bar_normal_w, bar_axle_w);
    } else if (use_fp) {
        real_t bar_fp[3] = {R(0.0), R(0.0), R(0.0)};
        unit3_bwd(fp, fwd_other, bar_forward, bar_fp);
        real_t bar_dn = -dot3(bar_fp, normal_w);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_fwd_hint_w[c] += bar_fp[c] + bar_dn * normal_w[c];
            bar_normal_w[c] += -dn * bar_fp[c] + bar_dn * fwd_hint_w[c];
        }
    } else {
        real_t bar_cfb[3] = {R(0.0), R(0.0), R(0.0)}, dummy[3] = {R(0.0), R(0.0), R(0.0)};
        unit3_bwd(c_fb, fwd_fb, bar_forward, bar_cfb);
        cross3_bwd(normal_w, alt, bar_cfb, bar_normal_w, dummy);
    }
}

__device__ __noinline__ void eval_arpc_site_bwd(
    real_t pen,
    const real_t normal_w[3],
    const real_t vel_site[3],
    const real_t omega_owner[3],
    const real_t arm_w[3],
    const real_t rim_w[3],
    const real_t axle_w[3],
    const real_t fwd_hint_w[3],
    const real_t lam_owner[6],
    const real_t vn_owner[6],
    int mode_id,
    real_t radius_m,
    real_t patch_radius_m,
    real_t mu_fwd_base, real_t mu_rev_base, real_t mu_lat_base, real_t mu_scale_env,
    real_t rolling,
    real_t wheel_mass_kg,
    real_t backlash_rad,
    real_t static_mu_ratio,
    real_t pivot_mu,
    real_t clutch_drag_nm,
    real_t hc_k, real_t hc_alpha, real_t soil_exp, real_t unload_ratio, real_t rut_relax_m, real_t rut_lat_k,
    bool use_kelvin_normal,
    bool implicit_contact,
    real_t dt,
    // Step-k persistent states
    real_t st_rut_k, const real_t st_mem_k[3], real_t st_spin_k, real_t st_play_k,
    // Incoming step-(k+1) persistent state cotangents
    real_t bar_rut_n, const real_t bar_mem_n[3], real_t bar_spin_n, real_t bar_angle_n, real_t bar_play_n,
    // Outgoing cotangents (accumulated!)
    real_t& bar_pen,
    real_t bar_normal_w[3],
    real_t bar_vel_site[3],
    real_t bar_omega_owner[3],
    real_t bar_arm_w[3],
    real_t bar_rim_w[3],
    real_t bar_axle_w[3],
    real_t bar_fwd_hint_w[3],
    real_t& bar_rut_k, real_t bar_mem_k[3], real_t& bar_spin_k, real_t& bar_angle_k, real_t& bar_play_k,
    real_t& bar_mu_scale_env
) {
    bool is_wheel = (mode_id == 0);
    bool is_scale = (mode_id == 1);
    real_t mu_fwd = mu_fwd_base * mu_scale_env;
    real_t mu_rev = mu_rev_base * mu_scale_env;
    real_t mu_lat = mu_lat_base * mu_scale_env;

    real_t forward[3], lateral[3];
    safe_orthonormal_tangent_basis(normal_w, axle_w, fwd_hint_w, is_wheel, forward, lateral);

    real_t vn = dot3(vel_site, normal_w);
    real_t v_tan0 = dot3(forward, vel_site);
    real_t v_tan1 = dot3(lateral, vel_site);
    real_t mem0 = dot3(forward, st_mem_k);
    real_t mem1 = dot3(lateral, st_mem_k);
    real_t v_horiz = r_hypot(v_tan0, v_tan1);

    // 1. Recompute normal channel
    real_t normal = R(0.0), new_rut = R(0.0), kn_tan = R(0.0), cn_tan = R(0.0);
    real_t rut_rel = R(0.0), exp_rut = R(1.0), f_el = R(0.0), df_el = R(0.0), damp_raw = R(1.0);
    real_t pen_pm1 = R(0.0), pen_pm2 = R(0.0);
    bool active = false, has_unload = false, in_contact = false, is_unload = false, damp_pos = false;

    if (use_kelvin_normal) {
        const real_t k_kn = R(5000.0), k_cn = R(8.0);
        real_t raw_n = k_kn * pen - k_cn * vn;
        active = (pen > R(0.0)) && (raw_n > R(0.0));
        if (active) { normal = raw_n; kn_tan = k_kn; cn_tan = k_cn; }
    } else {
        real_t pen_pos = r_max(pen, R(0.0));
        has_unload = (unload_ratio > R(1.0));
        if (has_unload) {
            real_t inv_relax = R(1.0) / r_max(rut_relax_m, R(1e-6));
            exp_rut = r_exp(-v_horiz * dt * inv_relax);
            rut_rel = st_rut_k * exp_rut;
            real_t plastic_frac = R(1.0) - R(1.0) / r_max(unload_ratio, R(1.0));
            new_rut = r_max(rut_rel, plastic_frac * pen_pos);
        }
        in_contact = (pen > rut_rel) && (pen > R(0.0));
        if (in_contact) {
            pen_pm1 = r_pow(pen, soil_exp - R(1.0));
            pen_pm2 = pen_pm1 / pen;
            real_t virgin_el = hc_k * pen * pen_pm1;
            real_t dpen = r_max(pen - rut_rel, R(0.0));
            real_t unload_el = unload_ratio * hc_k * dpen * pen_pm1;
            is_unload = has_unload && (unload_el < virgin_el);
            f_el = is_unload ? unload_el : virgin_el;
            df_el = is_unload
                        ? (unload_ratio * hc_k * (pen_pm1 + (soil_exp - R(1.0)) * dpen * pen_pm2))
                        : (soil_exp * hc_k * pen_pm1);
        }
        damp_raw = R(1.0) - hc_alpha * vn;
        damp_pos = (damp_raw > R(0.0));
        real_t damp_mult = damp_pos ? damp_raw : R(0.0);
        normal = f_el * damp_mult;
        active = (normal > R(0.0));
        if (in_contact && damp_pos) {
            kn_tan = df_el * damp_mult;
            cn_tan = f_el * hc_alpha;
        }
    }

    // 2. Recompute tangential stick-slip & wheel/scale/pad branch
    const real_t k_t = R(2000.0), c_t = R(8.0);
    const real_t gain = k_t * dt + c_t;
    real_t base_f0 = -k_t * mem0 - gain * v_tan0;
    real_t base_f1 = -k_t * mem1 - gain * v_tan1;
    real_t smr_excess = r_max(static_mu_ratio - R(1.0), R(0.0));
    const real_t v_str = R(0.03);

    // Angle update: st_angle_n = st_angle_k + dt * next_spin
    bar_angle_k += bar_angle_n;
    real_t bar_next_spin = bar_spin_n + dt * bar_angle_n;
    real_t bar_next_play = bar_play_n;
    real_t bar_new_rut = bar_rut_n;

    real_t bar_normal = R(0.0), bar_kn_tan = R(0.0), bar_cn_tan = R(0.0);
    real_t bar_v_tan0 = R(0.0), bar_v_tan1 = R(0.0), bar_vn = R(0.0);
    real_t bar_forward[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bar_lateral[3] = {R(0.0), R(0.0), R(0.0)};

    // Forward recompute of tangential outputs
    real_t tang0 = R(0.0), tang1 = R(0.0), slip0 = R(0.0), slip1 = R(0.0);
    real_t k_t0 = R(0.0), k_t1 = R(0.0), reaction_w = R(0.0);
    bool sliding = false;

    // Wheel-branch saved vars
    real_t rad = r_max(radius_m, R(1e-6));
    real_t inertia = r_max(R(0.5) * wheel_mass_kg * rad * rad, R(1e-12));
    const real_t viscous = R(2.0e-6);
    real_t inv_dt_i = inertia / r_max(dt, R(1e-9));
    real_t denom_coup = inv_dt_i + rad * rad * gain + viscous;
    real_t denom_sat = inv_dt_i + viscous;
    real_t t0_clutch = r_max(clutch_drag_nm, R(0.0));
    real_t bl_t = r_max(backlash_rad, R(0.0));
    bool has_bl = (bl_t > R(0.0));
    real_t roll_lim = rolling * normal * rad + t0_clutch;
    real_t omega_min = has_bl ? (-st_play_k / r_max(dt, R(1e-9))) : R(0.0);

    real_t n_drive = R(0.0), omega_pre_raw = R(0.0), omega_pre = R(0.0);
    real_t f0_w_pre = R(0.0), f1_w_pre = R(0.0), stribeck_w = R(1.0);
    real_t cap_w_f = R(0.0), cap_w_l = R(0.0), ell_w = R(0.0), scale_w = R(0.0);
    bool has_norm_w = false, free_rolling = false;
    real_t n_drive_sat = R(0.0), omega_w_raw = R(0.0), omega_w = R(0.0), ct_coeff_w = R(0.0);

    // Scale/pad saved vars
    real_t stribeck_s = R(1.0), w_fwd = R(0.0), th_w = R(0.0), denom_w = R(1.0);
    real_t mu_long_s = R(0.0), cap_s_0 = R(0.0), cap_s_1 = R(0.0), ell_s = R(0.0), scale_s = R(0.0);

    if (is_wheel) {
        n_drive = inv_dt_i * st_spin_k - rad * base_f0;
        omega_pre_raw = r_sign(n_drive) * r_max(r_abs(n_drive) - roll_lim, R(0.0)) / denom_coup;
        omega_pre = r_max(omega_pre_raw, omega_min);
        f0_w_pre = base_f0 + gain * rad * omega_pre;
        f1_w_pre = base_f1;
        real_t ds0 = v_tan0 - rad * omega_pre;
        real_t r_vs2 = (ds0 * ds0 + v_tan1 * v_tan1) / (v_str * v_str);
        stribeck_w = R(1.0) + smr_excess * r_exp(-r_vs2);
        cap_w_f = mu_fwd * stribeck_w * normal;
        cap_w_l = mu_lat * stribeck_w * normal;
        has_norm_w = (cap_w_f > EPS_NORM) && (cap_w_l > EPS_NORM);
        ell_w = has_norm_w ? r_hypot(f0_w_pre / r_max(cap_w_f, EPS_NORM), f1_w_pre / r_max(cap_w_l, EPS_NORM)) : R(0.0);
        sliding = (!has_norm_w) || (ell_w > R(1.0));
        scale_w = has_norm_w ? r_min(R(1.0), R(1.0) / r_max(ell_w, EPS_NORM)) : R(0.0);
        tang0 = f0_w_pre * scale_w;
        tang1 = f1_w_pre * scale_w;

        n_drive_sat = inv_dt_i * st_spin_k - rad * tang0;
        omega_w_raw = r_sign(n_drive_sat) * r_max(r_abs(n_drive_sat) - roll_lim, R(0.0)) / denom_sat;
        omega_w = r_max(omega_w_raw, omega_min);
        reaction_w = inv_dt_i * (omega_w - st_spin_k) + rad * tang0;
        slip0 = v_tan0 - rad * omega_w;
        slip1 = v_tan1;
        free_rolling = active && (r_abs(n_drive_sat) > roll_lim) && (omega_w > omega_min);
        ct_coeff_w = free_rolling ? (gain * (denom_sat / denom_coup)) : gain;
        k_t0 = active ? (ct_coeff_w * scale_w) : R(0.0);
        k_t1 = active ? (gain * scale_w) : R(0.0);
    } else {
        real_t r_vh2 = (v_tan0 * v_tan0 + v_tan1 * v_tan1) / (v_str * v_str);
        stribeck_s = R(1.0) + smr_excess * r_exp(-r_vh2);
        if (is_scale) {
            denom_w = R(0.05) * r_max(normal, R(1e-6)) + R(1e-6);
            th_w = r_tanh(-base_f0 / denom_w);
            w_fwd = R(0.5) * (R(1.0) + th_w);
            mu_long_s = (mu_rev + (mu_fwd - mu_rev) * w_fwd) * stribeck_s;
        } else {
            mu_long_s = mu_fwd * stribeck_s;
        }
        cap_s_0 = r_max(mu_long_s * normal, EPS_NORM);
        cap_s_1 = r_max(mu_lat * stribeck_s * normal, EPS_NORM);
        ell_s = r_hypot(base_f0 / cap_s_0, base_f1 / cap_s_1);
        sliding = (ell_s > R(1.0));
        scale_s = r_min(R(1.0), R(1.0) / r_max(ell_s, EPS_NORM));
        tang0 = base_f0 * scale_s;
        tang1 = base_f1 * scale_s;
        slip0 = v_tan0; slip1 = v_tan1;
        k_t0 = active ? (gain * scale_s) : R(0.0);
        k_t1 = active ? (gain * scale_s) : R(0.0);
    }

    // Bekker lateral bulldozing
    real_t rlk = r_max(rut_lat_k, R(0.0));
    real_t rut_active = (active && new_rut > R(0.0)) ? new_rut : R(0.0);
    real_t th_lat = R(0.0);
    bool has_rut_lat = (rut_active > R(0.0) && rlk > R(0.0));
    if (has_rut_lat) {
        th_lat = r_tanh(v_tan1 / R(0.02));
        tang1 += -(rlk * rut_active) * th_lat;
        k_t1 += (rlk * rut_active / R(0.02)) * r_max(R(1.0) - th_lat * th_lat, R(0.0));
    }

    // Pivot damping
    real_t omega_n = dot3(omega_owner, normal_w);
    real_t pr = r_max(patch_radius_m, R(0.0));
    real_t k_piv = R(0.0), piv_coeff = R(0.0), th_wz = R(0.0), tau_piv = R(0.0);
    bool has_piv = (active && pr > R(0.0));
    if (has_piv) {
        piv_coeff = (R(2.0) / R(3.0)) * r_max(pivot_mu, R(0.0)) * pr * normal;
        th_wz = r_tanh(omega_n / R(0.15));
        tau_piv = -piv_coeff * th_wz;
        k_piv = (piv_coeff / R(0.15)) * r_max(R(1.0) - th_wz * th_wz, R(0.0));
    }

    // --- Begin Backward Pass ---
    if (active) {
        real_t fw[3] = {
            tang0 * forward[0] + tang1 * lateral[0] + normal * normal_w[0],
            tang0 * forward[1] + tang1 * lateral[1] + normal * normal_w[1],
            tang0 * forward[2] + tang1 * lateral[2] + normal * normal_w[2]
        };

        real_t lam_f[3] = {dt * lam_owner[0], dt * lam_owner[1], dt * lam_owner[2]};
        real_t lam_t[3] = {dt * lam_owner[3], dt * lam_owner[4], dt * lam_owner[5]};

        // Pivot torque pullback: tw += tau_piv * normal_w
        real_t bar_tau_piv = R(0.0), bar_k_piv = R(0.0), bar_omega_n = R(0.0);
        if (has_piv) {
            bar_tau_piv = dot3(lam_t, normal_w);
            #pragma unroll
            for (int c = 0; c < 3; ++c) bar_normal_w[c] += tau_piv * lam_t[c];
        }

        // Wrench torque & force pullback
        real_t bar_fw[3] = {lam_f[0], lam_f[1], lam_f[2]};
        real_t bar_reaction_w = R(0.0);
        if (is_wheel) {
            real_t rt[3], off_only[3];
            cross3(rim_w, fw, rt);
            off_only[0] = arm_w[0] - rim_w[0];
            off_only[1] = arm_w[1] - rim_w[1];
            off_only[2] = arm_w[2] - rim_w[2];
            real_t rt_ax = dot3(rt, axle_w);
            bar_reaction_w = dot3(lam_t, axle_w);
            real_t bar_rt_ax = -bar_reaction_w;
            real_t bar_rt[3] = {
                lam_t[0] + bar_rt_ax * axle_w[0],
                lam_t[1] + bar_rt_ax * axle_w[1],
                lam_t[2] + bar_rt_ax * axle_w[2]
            };
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_axle_w[c] += (reaction_w - rt_ax) * lam_t[c] + bar_rt_ax * rt[c];
            }
            real_t bar_off_only[3] = {R(0.0), R(0.0), R(0.0)};
            cross3_bwd(off_only, fw, lam_t, bar_off_only, bar_fw);
            cross3_bwd(rim_w, fw, bar_rt, bar_rim_w, bar_fw);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_arm_w[c] += bar_off_only[c];
                bar_rim_w[c] -= bar_off_only[c];
            }
        } else {
            cross3_bwd(arm_w, fw, lam_t, bar_arm_w, bar_fw);
        }

        real_t bar_tang0 = dot3(bar_fw, forward);
        real_t bar_tang1 = dot3(bar_fw, lateral);
        bar_normal += dot3(bar_fw, normal_w);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_forward[c] += tang0 * bar_fw[c];
            bar_lateral[c] += tang1 * bar_fw[c];
            bar_normal_w[c] += normal * bar_fw[c];
        }

        // Implicit contact bilinear contraction
        real_t bar_k_t0 = R(0.0), bar_k_t1 = R(0.0);
        if (implicit_contact) {
            real_t la_arm[3], vn_arm[3];
            cross3(lam_owner + 3, arm_w, la_arm);
            cross3(vn_owner + 3, arm_w, vn_arm);
            real_t lam_s[3] = {lam_owner[0] + la_arm[0], lam_owner[1] + la_arm[1], lam_owner[2] + la_arm[2]};
            real_t vn_s[3]  = {vn_owner[0]  + vn_arm[0], vn_owner[1]  + vn_arm[1], vn_owner[2]  + vn_arm[2]};

            real_t l0 = dot3(lam_s, forward), u0 = dot3(vn_s, forward);
            real_t l1 = dot3(lam_s, lateral), u1 = dot3(vn_s, lateral);
            real_t ln = dot3(lam_s, normal_w), un = dot3(vn_s, normal_w);
            real_t lon = dot3(lam_owner + 3, normal_w), uon = dot3(vn_owner + 3, normal_w);

            bar_k_t0 = dt * l0 * (v_tan0 - u0);
            bar_k_t1 = dt * l1 * (v_tan1 - u1);
            bar_cn_tan = dt * ln * (vn - un);
            bar_kn_tan = -(dt * dt) * ln * un;
            bar_k_piv = dt * lon * (omega_n - uon);

            bar_v_tan0 += dt * k_t0 * l0;
            bar_v_tan1 += dt * k_t1 * l1;
            bar_vn += dt * cn_tan * ln;
            bar_omega_n += dt * k_piv * lon;

            real_t cl0 = dt * k_t0 * (v_tan0 - u0), cu0 = -(dt * k_t0) * l0;
            real_t cl1 = dt * k_t1 * (v_tan1 - u1), cu1 = -(dt * k_t1) * l1;
            real_t cln = dt * cn_tan * (vn - un) - (dt * dt) * kn_tan * un;
            real_t cun = -(dt * cn_tan + dt * dt * kn_tan) * ln;
            real_t clon = dt * k_piv * (omega_n - uon), cuon = -(dt * k_piv) * lon;

            real_t bar_lam_s[3] = {R(0.0), R(0.0), R(0.0)};
            real_t bar_vn_s[3]  = {R(0.0), R(0.0), R(0.0)};
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_forward[c]  += cl0 * lam_s[c] + cu0 * vn_s[c];
                bar_lateral[c]  += cl1 * lam_s[c] + cu1 * vn_s[c];
                bar_normal_w[c] += cln * lam_s[c] + cun * vn_s[c] + clon * lam_owner[3 + c] + cuon * vn_owner[3 + c];
                bar_lam_s[c] = cl0 * forward[c] + cl1 * lateral[c] + cln * normal_w[c];
                bar_vn_s[c]  = cu0 * forward[c] + cu1 * lateral[c] + cun * normal_w[c];
            }
            real_t dummy_l[3] = {R(0.0), R(0.0), R(0.0)};
            cross3_bwd(lam_owner + 3, arm_w, bar_lam_s, dummy_l, bar_arm_w);
            cross3_bwd(vn_owner + 3, arm_w, bar_vn_s, dummy_l, bar_arm_w);
        }

        // Pivot damping VJP
        if (has_piv) {
            real_t sech2_z = r_max(R(1.0) - th_wz * th_wz, R(0.0));
            real_t piv_s = (R(2.0) / R(3.0)) * r_max(pivot_mu, R(0.0)) * pr;
            real_t bar_piv_c = -bar_tau_piv * th_wz + bar_k_piv * (sech2_z / R(0.15));
            bar_normal += bar_piv_c * piv_s;
            bar_omega_n += -bar_tau_piv * (piv_coeff * sech2_z / R(0.15))
                         + bar_k_piv * (piv_coeff / (R(0.15) * R(0.15))) * (R(-2.0) * th_wz * sech2_z);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                bar_omega_owner[c] += bar_omega_n * normal_w[c];
                bar_normal_w[c] += bar_omega_n * omega_owner[c];
            }
        }

        // Memory update VJP (st_mem_n = mn0 * forward + mn1 * lateral, using post-rut tang1)
        real_t mn0 = sliding ? (-(tang0 + c_t * slip0) / k_t) : (mem0 + dt * slip0);
        real_t mn1 = sliding ? (-(tang1 + c_t * slip1) / k_t) : (mem1 + dt * slip1);
        real_t bar_mn0 = dot3(bar_mem_n, forward);
        real_t bar_mn1 = dot3(bar_mem_n, lateral);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_forward[c] += mn0 * bar_mem_n[c];
            bar_lateral[c] += mn1 * bar_mem_n[c];
        }
        real_t bar_mem0 = R(0.0), bar_mem1 = R(0.0);
        real_t bar_slip0 = R(0.0), bar_slip1 = R(0.0);
        if (sliding) {
            bar_tang0 += -bar_mn0 / k_t;
            bar_slip0 += -bar_mn0 * (c_t / k_t);
            bar_tang1 += -bar_mn1 / k_t;
            bar_slip1 += -bar_mn1 * (c_t / k_t);
        } else {
            bar_mem0 += bar_mn0;
            bar_slip0 += dt * bar_mn0;
            bar_mem1 += bar_mn1;
            bar_slip1 += dt * bar_mn1;
        }
        bar_v_tan0 += bar_slip0;
        bar_v_tan1 += bar_slip1;

        // Bekker lateral bulldozing VJP (runs after memory pullback so bar_tang1 includes mem1 term)
        if (has_rut_lat) {
            real_t sech2_l = r_max(R(1.0) - th_lat * th_lat, R(0.0));
            bar_new_rut += -bar_tang1 * (rlk * th_lat) + bar_k_t1 * (rlk / R(0.02)) * sech2_l;
            bar_v_tan1 += -bar_tang1 * (rlk * rut_active / R(0.02)) * sech2_l
                        + bar_k_t1 * (rlk * rut_active / (R(0.02) * R(0.02))) * (R(-2.0) * th_lat * sech2_l);
        }

        real_t bar_base_f0 = R(0.0), bar_base_f1 = R(0.0);
        if (is_wheel) {
            real_t bar_om_w = bar_next_spin - rad * bar_slip0 + inv_dt_i * bar_reaction_w;
            bar_spin_k += -inv_dt_i * bar_reaction_w;
            bar_tang0 += rad * bar_reaction_w;
            if (has_bl) {
                real_t p_cand = st_play_k + omega_w * dt;
                if (p_cand > R(0.0) && p_cand < bl_t) {
                    bar_play_k += bar_next_play;
                    bar_om_w += dt * bar_next_play;
                }
            }
            real_t bar_limit = R(0.0), bar_om_min = R(0.0);
            if (omega_w_raw > omega_min) {
                if (r_abs(n_drive_sat) > roll_lim) {
                    real_t bar_nds = bar_om_w / denom_sat;
                    bar_limit += bar_om_w * (-r_sign(n_drive_sat) / denom_sat);
                    bar_spin_k += inv_dt_i * bar_nds;
                    bar_tang0 += -rad * bar_nds;
                }
            } else {
                bar_om_min += bar_om_w;
            }

            real_t bar_f0_pre = bar_tang0 * scale_w;
            real_t bar_f1_pre = bar_tang1 * scale_w;
            real_t bar_scale_w = bar_tang0 * f0_w_pre + bar_tang1 * f1_w_pre + bar_k_t0 * ct_coeff_w + bar_k_t1 * gain;
            real_t bar_str_w = R(0.0);
            if (has_norm_w && ell_w > R(1.0)) {
                real_t ue = f0_w_pre / cap_w_f;
                real_t ve = f1_w_pre / cap_w_l;
                real_t bar_ell = -bar_scale_w / (ell_w * ell_w);
                real_t bar_ue = bar_ell * (ue / ell_w);
                real_t bar_ve = bar_ell * (ve / ell_w);
                bar_f0_pre += bar_ue / cap_w_f;
                bar_f1_pre += bar_ve / cap_w_l;
                real_t bar_cf = -bar_ue * (ue / cap_w_f);
                real_t bar_cl = -bar_ve * (ve / cap_w_l);
                bar_mu_scale_env += (bar_cf * mu_fwd_base + bar_cl * mu_lat_base) * (stribeck_w * normal);
                bar_str_w += (bar_cf * mu_fwd + bar_cl * mu_lat) * normal;
                bar_normal += (bar_cf * mu_fwd + bar_cl * mu_lat) * stribeck_w;
            }

            real_t bar_om_pre = gain * rad * bar_f0_pre;
            if (smr_excess > R(0.0) && bar_str_w != R(0.0)) {
                real_t ds0 = v_tan0 - rad * omega_pre;
                real_t r_vs2 = (ds0 * ds0 + v_tan1 * v_tan1) / (v_str * v_str);
                real_t c_st = bar_str_w * (-smr_excess * r_exp(-r_vs2)) * (R(2.0) / (v_str * v_str));
                bar_v_tan0 += c_st * ds0;
                bar_om_pre += -rad * c_st * ds0;
                bar_v_tan1 += c_st * v_tan1;
            }

            bar_base_f0 += bar_f0_pre;
            bar_base_f1 += bar_f1_pre;
            if (omega_pre_raw > omega_min) {
                if (r_abs(n_drive) > roll_lim) {
                    real_t bar_nd = bar_om_pre / denom_coup;
                    bar_limit += bar_om_pre * (-r_sign(n_drive) / denom_coup);
                    bar_spin_k += inv_dt_i * bar_nd;
                    bar_base_f0 += -rad * bar_nd;
                }
            } else {
                bar_om_min += bar_om_pre;
            }
            bar_normal += bar_limit * (rolling * rad);
            if (has_bl) bar_play_k += -bar_om_min / r_max(dt, R(1e-9));
        } else {
            bar_base_f0 += bar_tang0 * scale_s;
            bar_base_f1 += bar_tang1 * scale_s;
            real_t bar_scale_s = bar_tang0 * base_f0 + bar_tang1 * base_f1 + (bar_k_t0 + bar_k_t1) * gain;
            if (ell_s > R(1.0)) {
                real_t u0 = base_f0 / cap_s_0;
                real_t u1 = base_f1 / cap_s_1;
                real_t bar_ell = -bar_scale_s / (ell_s * ell_s);
                real_t bar_u0 = bar_ell * (u0 / ell_s);
                real_t bar_u1 = bar_ell * (u1 / ell_s);
                bar_base_f0 += bar_u0 / cap_s_0;
                bar_base_f1 += bar_u1 / cap_s_1;
                real_t bar_c0 = (mu_long_s * normal > EPS_NORM) ? (-bar_u0 * u0 / cap_s_0) : R(0.0);
                real_t bar_c1 = (mu_lat * stribeck_s * normal > EPS_NORM) ? (-bar_u1 * u1 / cap_s_1) : R(0.0);
                real_t bar_mu_long = bar_c0 * normal;
                bar_normal += bar_c0 * mu_long_s + bar_c1 * (mu_lat * stribeck_s);
                real_t bar_mu_lat = bar_c1 * (stribeck_s * normal);
                real_t bar_str_s = bar_c1 * (mu_lat * normal);
                real_t bar_mu_fwd = R(0.0), bar_mu_rev = R(0.0);
                if (is_scale) {
                    bar_mu_rev = bar_mu_long * (R(1.0) - w_fwd) * stribeck_s;
                    bar_mu_fwd = bar_mu_long * w_fwd * stribeck_s;
                    bar_str_s += bar_mu_long * (mu_rev + (mu_fwd - mu_rev) * w_fwd);
                    real_t bar_wf = bar_mu_long * (mu_fwd - mu_rev) * stribeck_s;
                    real_t sech2_w = r_max(R(1.0) - th_w * th_w, R(0.0));
                    real_t bar_arg = bar_wf * R(0.5) * sech2_w;
                    bar_base_f0 += bar_arg * (R(-1.0) / denom_w);
                    if (normal > R(1e-6)) bar_normal += bar_arg * (base_f0 * R(0.05) / (denom_w * denom_w));
                } else {
                    bar_mu_fwd = bar_mu_long * stribeck_s;
                    bar_str_s += bar_mu_long * mu_fwd;
                }
                bar_mu_scale_env += bar_mu_fwd * mu_fwd_base + bar_mu_rev * mu_rev_base + bar_mu_lat * mu_lat_base;
                if (smr_excess > R(0.0) && bar_str_s != R(0.0)) {
                    real_t r_vh2 = (v_tan0 * v_tan0 + v_tan1 * v_tan1) / (v_str * v_str);
                    real_t c_st = bar_str_s * (-smr_excess * r_exp(-r_vh2)) * (R(2.0) / (v_str * v_str));
                    bar_v_tan0 += c_st * v_tan0;
                    bar_v_tan1 += c_st * v_tan1;
                }
            }
        }

        bar_mem0 += -k_t * bar_base_f0;
        bar_v_tan0 += -gain * bar_base_f0;
        bar_mem1 += -k_t * bar_base_f1;
        bar_v_tan1 += -gain * bar_base_f1;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_mem_k[c] += bar_mem0 * forward[c] + bar_mem1 * lateral[c];
            bar_forward[c] += bar_mem0 * st_mem_k[c];
            bar_lateral[c] += bar_mem1 * st_mem_k[c];
        }
    } else if (is_wheel) {
        // Airborne wheel spin/play pullback
        if (t0_clutch > R(0.0)) {
            real_t n_air = inv_dt_i * st_spin_k;
            real_t sp_raw = r_sign(n_air) * r_max(r_abs(n_air) - t0_clutch, R(0.0)) / denom_sat;
            real_t sp_new = r_max(sp_raw, omega_min);
            real_t bar_sp_new = bar_next_spin;
            if (has_bl) {
                real_t p_cand = st_play_k + sp_new * dt;
                if (p_cand > R(0.0) && p_cand < bl_t) {
                    bar_play_k += bar_next_play;
                    bar_sp_new += dt * bar_next_play;
                }
            }
            if (sp_raw > omega_min) {
                if (r_abs(n_air) > t0_clutch) bar_spin_k += bar_sp_new * (inv_dt_i / denom_sat);
            } else if (has_bl) {
                bar_play_k += -bar_sp_new / r_max(dt, R(1e-9));
            }
        } else {
            bar_spin_k += bar_next_spin * r_max(R(1.0) - dt * viscous / inertia, R(0.0));
            bar_play_k += bar_next_play;
        }
    }

    // 3. Normal & Bekker rut pullback -> bar_pen, bar_vn, bar_v_tan0, bar_v_tan1, bar_rut_k
    real_t bar_rut_rel = R(0.0);
    if (use_kelvin_normal) {
        if (active) {
            bar_pen += bar_normal * R(5000.0);
            bar_vn += -bar_normal * R(8.0);
        }
    } else {
        if (active) {
            real_t bar_f_el = bar_normal * damp_raw + bar_cn_tan * hc_alpha;
            real_t bar_df_el = bar_kn_tan * damp_raw;
            real_t bar_damp_raw = bar_normal * f_el + bar_kn_tan * df_el;
            bar_vn += -bar_damp_raw * hc_alpha;
            real_t pen_pm3 = pen_pm2 / pen;
            if (is_unload) {
                real_t dpen = r_max(pen - rut_rel, R(0.0));
                bar_pen += bar_f_el * (unload_ratio * hc_k * (pen_pm1 + (soil_exp - R(1.0)) * dpen * pen_pm2));
                bar_rut_rel += bar_f_el * (-unload_ratio * hc_k * pen_pm1);
                real_t d2_pen = unload_ratio * hc_k * (
                    R(2.0) * (soil_exp - R(1.0)) * pen_pm2
                    + (soil_exp - R(1.0)) * (soil_exp - R(2.0)) * dpen * pen_pm3
                );
                real_t d2_rut = -unload_ratio * hc_k * (soil_exp - R(1.0)) * pen_pm2;
                bar_pen += bar_df_el * d2_pen;
                bar_rut_rel += bar_df_el * d2_rut;
            } else {
                bar_pen += bar_f_el * (soil_exp * hc_k * pen_pm1);
                bar_pen += bar_df_el * (soil_exp * (soil_exp - R(1.0)) * hc_k * pen_pm2);
            }
        }
        if (has_unload) {
            real_t plastic_frac = R(1.0) - R(1.0) / r_max(unload_ratio, R(1.0));
            real_t plast_pen = plastic_frac * r_max(pen, R(0.0));
            if (rut_rel >= plast_pen) {
                bar_rut_rel += bar_new_rut;
            } else if (pen > R(0.0)) {
                bar_pen += bar_new_rut * plastic_frac;
            }
            if (bar_rut_rel != R(0.0)) {
                bar_rut_k += bar_rut_rel * exp_rut;
                if (st_rut_k > R(0.0) && v_horiz > EPS_SAFE) {
                    real_t inv_relax = R(1.0) / r_max(rut_relax_m, R(1e-6));
                    real_t bar_vh = bar_rut_rel * rut_rel * (-dt * inv_relax);
                    bar_v_tan0 += bar_vh * (v_tan0 / v_horiz);
                    bar_v_tan1 += bar_vh * (v_tan1 / v_horiz);
                }
            }
        }
    }

    // 4. Kinematics pullback: vn, v_tan0, v_tan1 -> vel_site, normal_w, forward, lateral
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        bar_vel_site[c] += bar_vn * normal_w[c] + bar_v_tan0 * forward[c] + bar_v_tan1 * lateral[c];
        bar_normal_w[c] += bar_vn * vel_site[c];
        bar_forward[c]  += bar_v_tan0 * vel_site[c];
        bar_lateral[c]  += bar_v_tan1 * vel_site[c];
    }
    safe_orthonormal_tangent_basis_bwd(
        normal_w, axle_w, fwd_hint_w, is_wheel,
        bar_forward, bar_lateral,
        bar_normal_w, bar_axle_w, bar_fwd_hint_w
    );
}

// ---------------------------------------------------------------------------
// Analytical Reverse-Mode SDF Primitives (Exact match to flexgraph_common.cuh)
// ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Differentiable ComposableSDFWorld Codegen (Forward + Exact Reverse-Mode)
# ---------------------------------------------------------------------------
class _DiffSdfCodegen:
    """Emit paired ``sdf_world_query`` and ``sdf_world_query_bwd`` device functions."""

    def __init__(self) -> None:
        self.buf: list[float] = []
        self.tmp_id: int = 0
        self.has_voxel: bool = False
        self.has_grid_hfield: bool = False
        self._nodes: list[tuple[str, str, tuple[Any, ...]]] = []

    def _alloc(self, vals: list[float]) -> int:
        off = len(self.buf)
        self.buf.extend(float(v) for v in vals)
        return off

    def _next_var(self) -> str:
        self.tmp_id += 1
        return f'sdf_h{self.tmp_id}'

    def _emit_prim(self, prim: SDFPrimitive, fwd_lines: list[str]) -> str:
        v = self._next_var()
        if isinstance(prim, HeightFieldSDF):
            off = self._alloc([
                prim.slope_x, prim.slope_y, prim.wave_amp_m,
                prim.wave_kx, prim.wave_ky, prim.z_offset_m,
            ])
            fwd_lines.append(
                f'    SdfHit {v} = sdf_heightfield(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)});'
            )
            self._nodes.append((v, 'heightfield', (off,)))
            return v
        if isinstance(prim, BoxObstacleSDF):
            c = prim.center.detach().cpu().tolist()
            b = prim.half_extents.detach().cpu().tolist()
            off = self._alloc([c[0], c[1], c[2], b[0], b[1], b[2]])
            fwd_lines.append(
                f'    SdfHit {v} = sdf_box(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], {int(prim.mat_id)});'
            )
            self._nodes.append((v, 'box', (off,)))
            return v
        if isinstance(prim, SphereSDF):
            c = prim.center.detach().cpu().tolist()
            off = self._alloc([c[0], c[1], c[2], prim.radius_m])
            intr = 'true' if prim.interior else 'false'
            fwd_lines.append(
                f'    SdfHit {v} = sdf_sphere(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], {int(prim.mat_id)}, {intr});'
            )
            self._nodes.append((v, 'sphere', (off, intr)))
            return v
        if isinstance(prim, CapsuleSDF):
            a = prim.a.detach().cpu().tolist()
            ab = prim.ab.detach().cpu().tolist()
            td = prim.tan_dir.detach().cpu().tolist()
            off = self._alloc([
                a[0], a[1], a[2], ab[0], ab[1], ab[2],
                prim.ab_len2, prim.seg_len, td[0], td[1], td[2], prim.radius_m,
            ])
            fwd_lines.append(
                f'    SdfHit {v} = sdf_capsule(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], sb[{off+8}], sb[{off+9}], sb[{off+10}], sb[{off+11}], {int(prim.mat_id)});'
            )
            self._nodes.append((v, 'capsule', (off,)))
            return v
        if isinstance(prim, CylinderSDF):
            c = prim.center.detach().cpu().tolist()
            ax = prim.axis.detach().cpu().tolist()
            off = self._alloc([c[0], c[1], c[2], ax[0], ax[1], ax[2], prim.radius_m, prim.half_height_m])
            fwd_lines.append(
                f'    SdfHit {v} = sdf_cylinder(px, py, pz, '
                f'sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], '
                f'sb[{off+6}], sb[{off+7}], {int(prim.mat_id)});'
            )
            self._nodes.append((v, 'cylinder', (off,)))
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
            fwd_lines.append(
                f'    SdfHit {v} = sdf_spline_tube(px, py, pz, sb + {seg_off}, {K}, '
                f'sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], {int(prim.mat_id)}, {awo});'
            )
            self._nodes.append((v, 'spline_tube', (seg_off, K, meta_off, awo)))
            return v
        if isinstance(prim, GridHeightFieldSDF):
            self.has_grid_hfield = True
            meta_off, h_off, m_off, nx, ny, is_bicubic, has_mats = _encode_grid_hfield(self, prim)
            m_ptr = f'sb + {m_off}' if has_mats else 'nullptr'
            fwd_lines.append(
                f'    SdfHit {v} = sdf_grid_hfield(px, py, pz, sb + {h_off}, {m_ptr}, {nx}, {ny}, '
                f'sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], sb[{meta_off+3}], sb[{meta_off+4}], '
                f'{is_bicubic}, {has_mats}, {int(prim.mat_id)});'
            )
            self._nodes.append((v, 'grid_hfield', ()))
            return v
        if isinstance(prim, VoxelGridSDF):
            self.has_voxel = True
            grid = prim._grid.detach().cpu()
            nx, ny, nz = int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2])
            bmin = prim._bmin.detach().cpu().tolist()
            bmax = prim._bmax.detach().cpu().tolist()
            meta_off = self._alloc([bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]])
            grid_off = self._alloc(grid.reshape(-1).tolist())
            fwd_lines.append(
                f'    SdfHit {v} = sdf_voxel_grid(px, py, pz, sb + {grid_off}, {nx}, {ny}, {nz}, '
                f'sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], '
                f'sb[{meta_off+3}], sb[{meta_off+4}], sb[{meta_off+5}], {int(prim.mat_id)});'
            )
            self._nodes.append((v, 'voxel_grid', (grid_off, nx, ny, nz, meta_off)))
            return v
        if isinstance(prim, UnionSDF):
            cur = self._emit_prim(prim.primitives[0], fwd_lines)
            for child in prim.primitives[1:]:
                nxt = self._emit_prim(child, fwd_lines)
                out = self._next_var()
                fwd_lines.append(f'    SdfHit {out} = sdf_union({cur}, {nxt});')
                self._nodes.append((out, 'union', (cur, nxt)))
                cur = out
            return cur
        if isinstance(prim, SmoothUnionSDF):
            va = self._emit_prim(prim.prim_a, fwd_lines)
            vb = self._emit_prim(prim.prim_b, fwd_lines)
            k_off = self._alloc([prim.k])
            fwd_lines.append(f'    SdfHit {v} = sdf_smooth_union({va}, {vb}, sb[{k_off}]);')
            self._nodes.append((v, 'smooth_union', (va, vb, k_off)))
            return v
        if isinstance(prim, DifferenceSDF):
            va = self._emit_prim(prim.base, fwd_lines)
            vb = self._emit_prim(prim.cut, fwd_lines)
            fwd_lines.append(f'    SdfHit {v} = sdf_difference({va}, {vb});')
            self._nodes.append((v, 'difference', (va, vb)))
            return v
        if isinstance(prim, IntersectionSDF):
            va = self._emit_prim(prim.prim_a, fwd_lines)
            vb = self._emit_prim(prim.prim_b, fwd_lines)
            fwd_lines.append(f'    SdfHit {v} = sdf_intersection({va}, {vb});')
            self._nodes.append((v, 'intersection', (va, vb)))
            return v
        raise ValueError(f'Unsupported SDFPrimitive in FlexGraphDiffGpuSolver: {type(prim).__name__}')

    def emit(self, world: ComposableSDFWorld) -> tuple[str, list[float]]:
        fwd_lines: list[str] = []
        root_var: str | None = None
        if not world.primitives:
            fwd_lines.append('    return sdf_empty(px, py, pz);')
        else:
            cur = self._emit_prim(world.primitives[0], fwd_lines)
            for prim in world.primitives[1:]:
                nxt = self._emit_prim(prim, fwd_lines)
                out = self._next_var()
                fwd_lines.append(f'    SdfHit {out} = sdf_union({cur}, {nxt});')
                self._nodes.append((out, 'union', (cur, nxt)))
                cur = out
            root_var = cur

        bwd_lines: list[str] = []
        if root_var is not None:
            bwd_lines.extend(fwd_lines)
            for v, _, _ in self._nodes:
                bwd_lines.append(f'    real_t bp_{v} = R(0.0); real_t bn_{v}[3] = {{R(0.0), R(0.0), R(0.0)}};')
            bwd_lines.append(
                f'    bp_{root_var} = bar_phi; bn_{root_var}[0] = bar_n[0]; '
                f'bn_{root_var}[1] = bar_n[1]; bn_{root_var}[2] = bar_n[2];'
            )
            for v, kind, data in reversed(self._nodes):
                if kind == 'union':
                    va, vb = data
                    bwd_lines.append(
                        f'    if ({vb}.phi < {va}.phi) {{ bp_{vb} += bp_{v}; '
                        f'bn_{vb}[0] += bn_{v}[0]; bn_{vb}[1] += bn_{v}[1]; bn_{vb}[2] += bn_{v}[2]; }} '
                        f'else {{ bp_{va} += bp_{v}; '
                        f'bn_{va}[0] += bn_{v}[0]; bn_{va}[1] += bn_{v}[1]; bn_{va}[2] += bn_{v}[2]; }}'
                    )
                elif kind == 'intersection':
                    va, vb = data
                    bwd_lines.append(
                        f'    if ({vb}.phi > {va}.phi) {{ bp_{vb} += bp_{v}; '
                        f'bn_{vb}[0] += bn_{v}[0]; bn_{vb}[1] += bn_{v}[1]; bn_{vb}[2] += bn_{v}[2]; }} '
                        f'else {{ bp_{va} += bp_{v}; '
                        f'bn_{va}[0] += bn_{v}[0]; bn_{va}[1] += bn_{v}[1]; bn_{va}[2] += bn_{v}[2]; }}'
                    )
                elif kind == 'difference':
                    va, vb = data
                    bwd_lines.append(
                        f'    if (-{vb}.phi > {va}.phi) {{ bp_{vb} -= bp_{v}; '
                        f'bn_{vb}[0] -= bn_{v}[0]; bn_{vb}[1] -= bn_{v}[1]; bn_{vb}[2] -= bn_{v}[2]; }} '
                        f'else {{ bp_{va} += bp_{v}; '
                        f'bn_{va}[0] += bn_{v}[0]; bn_{va}[1] += bn_{v}[1]; bn_{va}[2] += bn_{v}[2]; }}'
                    )
                elif kind == 'smooth_union':
                    va, vb, k_off = data
                    bwd_lines.append(f"""    {{
        real_t kv = sb[{k_off}];
        if (kv <= R(1e-9)) {{
            if ({vb}.phi < {va}.phi) {{ bp_{vb} += bp_{v}; bn_{vb}[0] += bn_{v}[0]; bn_{vb}[1] += bn_{v}[1]; bn_{vb}[2] += bn_{v}[2]; }}
            else {{ bp_{va} += bp_{v}; bn_{va}[0] += bn_{v}[0]; bn_{va}[1] += bn_{v}[1]; bn_{va}[2] += bn_{v}[2]; }}
        }} else {{
            real_t hraw = R(0.5) + R(0.5) * ({vb}.phi - {va}.phi) / kv;
            real_t hf = r_clamp(hraw, R(0.0), R(1.0));
            real_t nraw[3] = {{
                (R(1.0)-hf)*{vb}.normal[0] + hf*{va}.normal[0],
                (R(1.0)-hf)*{vb}.normal[1] + hf*{va}.normal[1],
                (R(1.0)-hf)*{vb}.normal[2] + hf*{va}.normal[2]
            }};
            real_t bnraw[3] = {{R(0.0), R(0.0), R(0.0)}};
            unit3_bwd(nraw, {v}.normal, bn_{v}, bnraw);
            real_t bhf = bp_{v} * (({va}.phi - {vb}.phi) - kv * (R(1.0) - R(2.0) * hf));
            for (int c = 0; c < 3; ++c) {{
                bn_{va}[c] += hf * bnraw[c];
                bn_{vb}[c] += (R(1.0) - hf) * bnraw[c];
                bhf += bnraw[c] * ({va}.normal[c] - {vb}.normal[c]);
            }}
            bp_{va} += bp_{v} * hf;
            bp_{vb} += bp_{v} * (R(1.0) - hf);
            if (hraw > R(0.0) && hraw < R(1.0)) {{
                bp_{vb} += bhf * (R(0.5) / kv);
                bp_{va} -= bhf * (R(0.5) / kv);
            }}
        }}
    }}""")
                elif kind == 'heightfield':
                    (off,) = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0) || bn_{v}[0] != R(0.0) || bn_{v}[1] != R(0.0) || bn_{v}[2] != R(0.0)) '
                        f'sdf_heightfield_bwd(px, py, pz, sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], bp_{v}, bn_{v}, bar_p);'
                    )
                elif kind == 'box':
                    (off,) = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0) || bn_{v}[0] != R(0.0) || bn_{v}[1] != R(0.0) || bn_{v}[2] != R(0.0)) '
                        f'sdf_box_bwd(px, py, pz, sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], bp_{v}, bn_{v}, bar_p);'
                    )
                elif kind == 'sphere':
                    off, intr = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0) || bn_{v}[0] != R(0.0) || bn_{v}[1] != R(0.0) || bn_{v}[2] != R(0.0)) '
                        f'sdf_sphere_bwd(px, py, pz, sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], {intr}, bp_{v}, bn_{v}, bar_p);'
                    )
                elif kind == 'capsule':
                    (off,) = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0) || bn_{v}[0] != R(0.0) || bn_{v}[1] != R(0.0) || bn_{v}[2] != R(0.0)) '
                        f'sdf_capsule_bwd(px, py, pz, sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], sb[{off+6}], bp_{v}, bn_{v}, bar_p);'
                    )
                elif kind == 'cylinder':
                    (off,) = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0) || bn_{v}[0] != R(0.0) || bn_{v}[1] != R(0.0) || bn_{v}[2] != R(0.0)) '
                        f'sdf_cylinder_bwd(px, py, pz, sb[{off}], sb[{off+1}], sb[{off+2}], sb[{off+3}], sb[{off+4}], sb[{off+5}], sb[{off+6}], sb[{off+7}], bp_{v}, bn_{v}, bar_p);'
                    )
                elif kind == 'spline_tube':
                    seg_off, K, meta_off, awo = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0) || bn_{v}[0] != R(0.0) || bn_{v}[1] != R(0.0) || bn_{v}[2] != R(0.0)) '
                        f'sdf_spline_tube_bwd(px, py, pz, sb + {seg_off}, {K}, sb[{meta_off}], sb[{meta_off+1}], sb[{meta_off+2}], {awo}, bp_{v}, bn_{v}, bar_p);'
                    )
                elif kind == 'grid_hfield':
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0)) {{ '
                        f'bar_p[0] += bp_{v} * {v}.normal[0]; bar_p[1] += bp_{v} * {v}.normal[1]; bar_p[2] += bp_{v} * {v}.normal[2]; }}'
                    )
                elif kind == 'voxel_grid':
                    grid_off, nx, ny, nz, meta_off = data
                    bwd_lines.append(
                        f'    if (bp_{v} != R(0.0)) {{ '
                        f'bar_p[0] += bp_{v} * {v}.normal[0]; bar_p[1] += bp_{v} * {v}.normal[1]; bar_p[2] += bp_{v} * {v}.normal[2]; }}'
                    )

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
        fwd_body = '\n'.join(fwd_lines + ([f'    return {root_var};'] if root_var is not None else []))
        bwd_body = '\n'.join(bwd_lines) if bwd_lines else '    (void)px; (void)py; (void)pz; (void)sb; (void)bar_phi; (void)bar_n; (void)bar_p;'
        ghf_helper = _GRID_HFIELD_DEVICE_CUH if self.has_grid_hfield else ''
        code = (
            voxel_helper
            + ghf_helper
            + '\n__device__ __forceinline__ SdfHit sdf_world_query('
            + 'real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) {\n'
            + fwd_body
            + '\n}\n'
            + '\n__device__ __noinline__ void sdf_world_query_bwd('
            + 'real_t px, real_t py, real_t pz, const real_t* __restrict__ sb, '
            + 'real_t bar_phi, const real_t bar_n[3], real_t bar_p[3]) {\n'
            + bwd_body
            + '\n}\n'
        )
        return code, (self.buf if self.buf else [0.0])


# ---------------------------------------------------------------------------
# Universal Forward-Tape + Reverse-Mode IFT Adjoint CUDA Source Generator
# ---------------------------------------------------------------------------
def _generate_diff_cuda_source(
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
    sdf_code: str,
) -> str:
    n_int = D - P
    n_free_dof = 6 * n_free
    schur_tri = (n_pairs * 78) if route_pairs else (n_free_dof * (n_free_dof + 1) // 2)
    use_stack_schur = (not route_pairs) and (0 < n_free_dof <= 18)

    so_x = 0
    so_v = D * 7
    so_act = so_v + D * 6
    so_ten = so_act + n_act
    so_rut = so_ten + n_tendons
    so_mem = so_rut + n_sites
    so_spin = so_mem + n_sites * 3
    so_angle = so_spin + n_sites
    so_play = so_angle + n_sites
    state_sz = so_play + n_sites

    return f"""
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

#define FG_SO_X {so_x}
#define FG_SO_V {so_v}
#define FG_SO_ACT {so_act}
#define FG_SO_TEN {so_ten}
#define FG_SO_RUT {so_rut}
#define FG_SO_MEM {so_mem}
#define FG_SO_SPIN {so_spin}
#define FG_SO_ANGLE {so_angle}
#define FG_SO_PLAY {so_play}
#define FG_STATE_SZ {max(state_sz, 1)}
#define FG_BEAM_F_SZ {max(n_int * 93, 1)}

#define DP_BEAM_E 0
#define DP_BODY_MASS 1
#define DP_CONTACT_MU 2
#define DP_JOINT_KP 3
#define DP_MIN_SCALE R(1e-4)
""" + _load_common_cuh() + _DIFF_ADJOINT_CUH + f"""
{sdf_code}

__device__ __forceinline__ real_t& rhs_at(real_t* r, int d, int c, int e, int64_t S) {{
    return r[(int64_t)(d * 6 + c) * S + e];
}}

__device__ __forceinline__ void scatter_rigid_sym6(
    real_t* ws_A, int e, int64_t S, int body_id,
    const int* __restrict__ body_meta_i, const real_t B6[36]
) {{
#if FG_ROUTE_PAIRS
    if (body_meta_i[body_id] != 0) return;
    int pid = body_meta_i[2 * FG_P + FG_N_FREE + body_id];
    int slot = body_meta_i[3 * FG_P + FG_N_FREE + body_id];
    scatter_sym6_to_packed(ws_A + (int64_t)(pid * 78) * S + e, (int)S, slot * 6, B6);
#else
    int fi = body_meta_i[FG_P + body_id];
    if (fi >= 0) {{
        scatter_sym6_to_packed(ws_A + e, (int)S, fi * 6, B6);
    }}
#endif
}}

__device__ __forceinline__ void scatter_rigid_off6(
    real_t* ws_A, int e, int64_t S, int body_a, int body_b,
    const int* __restrict__ body_meta_i, const real_t Kab[36]
) {{
#if FG_ROUTE_PAIRS
    if (body_meta_i[body_a] != 0 || body_meta_i[body_b] != 0) return;
    int pid = body_meta_i[2 * FG_P + FG_N_FREE + body_a];
    int sa = body_meta_i[3 * FG_P + FG_N_FREE + body_a];
    int sb = body_meta_i[3 * FG_P + FG_N_FREE + body_b];
    scatter_off6_to_packed(ws_A + (int64_t)(pid * 78) * S + e, (int)S, sa * 6, sb * 6, Kab);
#else
    int fa = body_meta_i[FG_P + body_a];
    int fb = body_meta_i[FG_P + body_b];
    if (fa >= 0 && fb >= 0) {{
        scatter_off6_to_packed(ws_A + e, (int)S, fa * 6, fb * 6, Kab);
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

// ===========================================================================
// FORWARD KERNEL: Multi-Step Universal FlexGraph Rollout + Compact SoA Tape
// ===========================================================================
extern "C" __global__ void flexgraph_diff_fwd_kernel(
    int B, int64_t S, int T_ctrl, int substeps, real_t h,
    real_t sc_stiffness, real_t bc_k, real_t bc_c, real_t bc_mu,
    // Static graph descriptors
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
    // Base per-body / per-site static tables (unbatched, length P*36 / M)
    const real_t* __restrict__ base_body_mass,
    const real_t* __restrict__ base_site_muf,
    const real_t* __restrict__ base_site_mur,
    const real_t* __restrict__ base_site_mul,
    const real_t* __restrict__ base_site_roll,
    const real_t* __restrict__ base_site_backlash,
    const real_t* __restrict__ base_site_statr,
    const real_t* __restrict__ base_site_clutch,
    // Initial state inputs (AoS PyTorch tensors)
    const real_t* __restrict__ x0_in,
    const real_t* __restrict__ v0_in,
    const real_t* __restrict__ act0_in,
    const real_t* __restrict__ ten0_in,
    const real_t* __restrict__ rut0_in,
    const real_t* __restrict__ mem0_in,
    const real_t* __restrict__ spin0_in,
    const real_t* __restrict__ angle0_in,
    const real_t* __restrict__ play0_in,
    // Controls & differentiable params (AoS)
    const real_t* __restrict__ act_targets,  // [B, T_ctrl, N_act]
    const real_t* __restrict__ diff_params,  // [B, 4]
    // Compact SoA tapes
    real_t* __restrict__ tape_state,         // [(N_sub + 1), FG_STATE_SZ, S]
    real_t* __restrict__ tape_schur,         // [N_sub, FG_SCHUR_TRI, S]
    real_t* __restrict__ tape_beam_f,        // [N_sub, FG_BEAM_F_SZ, S]
    // Single-substep SoA scratch workspaces (stride S)
    real_t* __restrict__ ws_rhs,             // [FG_D * 6, S]
    real_t* __restrict__ ws_int_K,           // [max(FG_N_INT*6,1), S]
    real_t* __restrict__ ws_p,               // [max(FG_N_INT*6,1), S]
    real_t* __restrict__ ws_schur_r,         // [max(FG_N_FREE_DOF,1), S]
    // Trajectory & terminal AoS outputs
    real_t* __restrict__ out_x_traj,         // [B, T_ctrl, FG_D, 7]
    real_t* __restrict__ out_v_traj,         // [B, T_ctrl, FG_D, 6]
    real_t* __restrict__ out_act_traj,       // [B, T_ctrl, FG_N_ACT]
    real_t* __restrict__ out_ten_end,        // [B, FG_N_TENDONS]
    real_t* __restrict__ out_rut_end,        // [B, FG_N_SITES]
    real_t* __restrict__ out_mem_end,        // [B, FG_N_SITES, 3]
    real_t* __restrict__ out_spin_end,       // [B, FG_N_SITES]
    real_t* __restrict__ out_angle_end,      // [B, FG_N_SITES]
    real_t* __restrict__ out_play_end,       // [B, FG_N_SITES]
    uint8_t* __restrict__ out_failed         // [B]
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    const int64_t state_slice = (int64_t)FG_STATE_SZ * S;
    const int64_t schur_slice = (int64_t)FG_SCHUR_TRI * S;
    const int64_t beam_f_slice = (int64_t)FG_BEAM_F_SZ * S;

    const real_t raw_e = diff_params[(int64_t)e * 4 + DP_BEAM_E];
    const real_t raw_m = diff_params[(int64_t)e * 4 + DP_BODY_MASS];
    const real_t raw_mu = diff_params[(int64_t)e * 4 + DP_CONTACT_MU];
    const real_t raw_kp = diff_params[(int64_t)e * 4 + DP_JOINT_KP];
    bool env_failed = !(r_isfinite(raw_e) && r_isfinite(raw_m) && r_isfinite(raw_mu) && r_isfinite(raw_kp));
    const real_t e_scale = env_failed ? R(1.0) : r_max(raw_e, DP_MIN_SCALE);
    const real_t m_scale_env = env_failed ? R(1.0) : r_max(raw_m, DP_MIN_SCALE);
    const real_t mu_scale_env = env_failed ? R(1.0) : r_max(raw_mu, DP_MIN_SCALE);
    const real_t kp_scale_env = env_failed ? R(1.0) : r_max(raw_kp, DP_MIN_SCALE);

    const real_t grav[3] = {{body_static_f[0], body_static_f[1], body_static_f[2]}};
    const real_t* body_mass_s = body_static_f + 3;
    const real_t* body_ra = body_mass_s + FG_P;
    const real_t* body_inert_loc = body_ra + FG_P;
    const real_t* body_com_loc = body_inert_loc + FG_P * 9;
    const real_t* rest_poses = body_com_loc + FG_P * 3;

    // Copy initial state into tape slice 0
    real_t* st0 = tape_state;
    for (int i = 0; i < FG_D * 7; ++i) {{
        real_t val = x0_in[(int64_t)e * (FG_D * 7) + i];
        if (!r_isfinite(val)) {{ env_failed = true; val = rest_poses[i]; }}
        st0[(int64_t)(FG_SO_X + i) * S + e] = val;
    }}
    for (int i = 0; i < FG_D * 6; ++i) {{
        real_t val = v0_in[(int64_t)e * (FG_D * 6) + i];
        if (!r_isfinite(val)) {{ env_failed = true; val = R(0.0); }}
        st0[(int64_t)(FG_SO_V + i) * S + e] = val;
    }}
#if FG_N_ACT > 0
    for (int a = 0; a < FG_N_ACT; ++a) {{
        real_t val = act0_in[(int64_t)e * FG_N_ACT + a];
        if (!r_isfinite(val)) {{ env_failed = true; val = R(0.0); }}
        st0[(int64_t)(FG_SO_ACT + a) * S + e] = val;
    }}
    for (int tc_chk = 0; tc_chk < T_ctrl; ++tc_chk) {{
        for (int a = 0; a < FG_N_ACT; ++a) {{
            if (!r_isfinite(act_targets[((int64_t)e * T_ctrl + tc_chk) * FG_N_ACT + a])) env_failed = true;
        }}
    }}
#endif
#if FG_N_TENDONS > 0
    for (int t = 0; t < FG_N_TENDONS; ++t) {{
        real_t val = ten0_in[(int64_t)e * FG_N_TENDONS + t];
        if (!r_isfinite(val)) {{ env_failed = true; val = R(0.0); }}
        st0[(int64_t)(FG_SO_TEN + t) * S + e] = val;
    }}
#endif
#if FG_N_SITES > 0
    for (int m = 0; m < FG_N_SITES; ++m) {{
        real_t v_rut = rut0_in[(int64_t)e * FG_N_SITES + m];
        if (!r_isfinite(v_rut)) {{ env_failed = true; v_rut = R(0.0); }}
        st0[(int64_t)(FG_SO_RUT + m) * S + e] = v_rut;
        real_t v_spin = spin0_in[(int64_t)e * FG_N_SITES + m];
        if (!r_isfinite(v_spin)) {{ env_failed = true; v_spin = R(0.0); }}
        st0[(int64_t)(FG_SO_SPIN + m) * S + e] = v_spin;
        real_t v_angle = angle0_in[(int64_t)e * FG_N_SITES + m];
        if (!r_isfinite(v_angle)) {{ env_failed = true; v_angle = R(0.0); }}
        st0[(int64_t)(FG_SO_ANGLE + m) * S + e] = v_angle;
        real_t v_play = play0_in[(int64_t)e * FG_N_SITES + m];
        if (!r_isfinite(v_play)) {{ env_failed = true; v_play = R(0.0); }}
        st0[(int64_t)(FG_SO_PLAY + m) * S + e] = v_play;
    }}
    for (int i = 0; i < FG_N_SITES * 3; ++i) {{
        real_t v_mem = mem0_in[(int64_t)e * (FG_N_SITES * 3) + i];
        if (!r_isfinite(v_mem)) {{ env_failed = true; v_mem = R(0.0); }}
        st0[(int64_t)(FG_SO_MEM + i) * S + e] = v_mem;
    }}
#endif

    int sub_idx = 0;
    for (int tc = 0; tc < T_ctrl; ++tc) {{
        for (int sub = 0; sub < substeps; ++sub, ++sub_idx) {{
            const real_t* st_in = tape_state + (int64_t)sub_idx * state_slice;
            real_t* st_out = tape_state + (int64_t)(sub_idx + 1) * state_slice;
            real_t* schur_k = tape_schur + (int64_t)sub_idx * schur_slice;
            real_t* beam_f_k = tape_beam_f + (int64_t)sub_idx * beam_f_slice;

            auto LD = [&](int off) -> real_t {{ return st_in[(int64_t)off * S + e]; }};
            auto ST = [&](int off, real_t val) {{ st_out[(int64_t)off * S + e] = val; }};
            auto xk = [&](int d, int c) -> real_t {{ return LD(FG_SO_X + d * 7 + c); }};
            auto vk = [&](int d, int c) -> real_t {{ return LD(FG_SO_V + d * 6 + c); }};

            if (env_failed) {{
                for (int i = 0; i < FG_STATE_SZ; ++i) ST(i, LD(i));
                continue;
            }}

            // Carry forward act_state (tendons & joints overwrite their own slots)
#if FG_N_ACT > 0
            for (int a = 0; a < FG_N_ACT; ++a) ST(FG_SO_ACT + a, LD(FG_SO_ACT + a));
#endif
            // Zero rigid body f_ext & Schur matrix
            for (int p = 0; p < FG_P; ++p) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = R(0.0);
            }}
            for (int idx = 0; idx < FG_SCHUR_TRI; ++idx) {{
                schur_k[(int64_t)idx * S + e] = R(0.0);
            }}

            // -------------------------------------------------------------
            // 1. Tendons
            // -------------------------------------------------------------
#if FG_N_TENDON_GROUPS > 0
            for (int g = 0; g < FG_N_TENDON_GROUPS; ++g) {{
                const int* gi = ten_grp_i + g * 4;
                const real_t* gf = ten_grp_f + g * 8;
                int act_id = gi[0], dmode = gi[1], tid_start = gi[2], tid_count = gi[3];
                real_t r = gf[0], gd = gf[1], exp_cap = gf[3];
                real_t spd_lim = gf[4], db = gf[5], tlim = gf[6], alpha_w = gf[7];

                real_t sv = LD(FG_SO_ACT + act_id);
                real_t tgt = act_targets[((int64_t)e * T_ctrl + tc) * FG_N_ACT + act_id];
                real_t ten_sum = R(0.0);
                for (int k = 0; k < tid_count; ++k) {{
                    int orig_tid = ten_meta_i[(tid_start + k) * 3 + 2];
                    ten_sum += LD(FG_SO_TEN + orig_tid);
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
                real_t sv_new = sv + inc;
                ST(FG_SO_ACT + act_id, sv_new);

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
                real_t pull_frac = r_tanh(r_max(sv_vel, R(0.0)) / R(0.35));

                for (int k = 0; k < tid_count; ++k) {{
                    int t_id = tid_start + k;
                    int wp_s = ten_meta_i[t_id * 3 + 0];
                    int wp_n = ten_meta_i[t_id * 3 + 1];
                    int orig_tid = ten_meta_i[t_id * 3 + 2];
                    const real_t* tf = ten_meta_f + t_id * 5;
                    real_t rest_l = (tf[0] + tf[1]) - takeup;
                    real_t k_ten = tf[2], c_ten = tf[3], c_mu = tf[4];

                    real_t total_len = R(0.0), total_spd = R(0.0);
                    real_t prev_p[3], prev_v[3];
                    for (int w = 0; w < wp_n; ++w) {{
                        int bi = ten_wp_b[wp_s + w];
                        const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                        real_t qb[4] = {{xk(bi, 3), xk(bi, 4), xk(bi, 5), xk(bi, 6)}};
                        real_t arm[3]; qrot(qb, lp, arm);
                        real_t cur_p[3] = {{xk(bi, 0) + arm[0], xk(bi, 1) + arm[1], xk(bi, 2) + arm[2]}};
                        real_t wb[3] = {{vk(bi, 3), vk(bi, 4), vk(bi, 5)}};
                        real_t wxr[3]; cross3(wb, arm, wxr);
                        real_t cur_v[3] = {{vk(bi, 0) + wxr[0], vk(bi, 1) + wxr[1], vk(bi, 2) + wxr[2]}};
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
                    ST(FG_SO_TEN + orig_tid, ten_eff);

                    if (ten_eff > R(0.0)) {{
                        int prev_bi = -1;
                        real_t prev_arm[3];
                        for (int w = 0; w < wp_n; ++w) {{
                            int bi = ten_wp_b[wp_s + w];
                            const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                            real_t qb[4] = {{xk(bi, 3), xk(bi, 4), xk(bi, 5), xk(bi, 6)}};
                            real_t arm[3]; qrot(qb, lp, arm);
                            real_t cur_p[3] = {{xk(bi, 0) + arm[0], xk(bi, 1) + arm[1], xk(bi, 2) + arm[2]}};
                            if (w > 0) {{
                                real_t dl[3] = {{cur_p[0] - prev_p[0], cur_p[1] - prev_p[1], cur_p[2] - prev_p[2]}};
                                real_t sl = norm3(dl);
                                real_t inv = ten_eff / r_max(sl, EPS_NORM);
                                real_t fk[3] = {{dl[0] * inv, dl[1] * inv, dl[2] * inv}};
                                real_t ta[3], tb[3];
                                cross3(prev_arm, fk, ta);
                                cross3(arm, fk, tb);
                                for (int c = 0; c < 3; ++c) {{
                                    rhs_at(ws_rhs, prev_bi, c, e, S) += fk[c];
                                    rhs_at(ws_rhs, bi, c, e, S) -= fk[c];
                                    rhs_at(ws_rhs, prev_bi, 3 + c, e, S) += ta[c];
                                    rhs_at(ws_rhs, bi, 3 + c, e, S) -= tb[c];
                                }}
                            }}
                            prev_bi = bi;
                            prev_p[0] = cur_p[0]; prev_p[1] = cur_p[1]; prev_p[2] = cur_p[2];
                            prev_arm[0] = arm[0]; prev_arm[1] = arm[1]; prev_arm[2] = arm[2];
                        }}
                    }}
                }}
            }}
#endif

            // -------------------------------------------------------------
            // 2. Joints (all 7 types + implicit 12x12 Schur coupling)
            // -------------------------------------------------------------
#if FG_N_JOINTS > 0
            for (int jid = 0; jid < FG_N_JOINTS; ++jid) {{
                const int* ji = jnt_meta_i + jid * 7;
                const real_t* jf = jnt_meta_f + jid * 28;
                int ba = ji[0], bb = ji[1], jtype = ji[2], act_idx = ji[3];
                bool imp = (ji[4] != 0), has_ab = (ji[5] != 0);
                bool has_lim = ((ji[6] & 1) != 0), comp_ok = ((ji[6] & 2) != 0);

                real_t pa[3] = {{xk(ba, 0), xk(ba, 1), xk(ba, 2)}};
                real_t pb[3] = {{xk(bb, 0), xk(bb, 1), xk(bb, 2)}};
                real_t qa[4] = {{xk(ba, 3), xk(ba, 4), xk(ba, 5), xk(ba, 6)}};
                real_t qb[4] = {{xk(bb, 3), xk(bb, 4), xk(bb, 5), xk(bb, 6)}};
                real_t va[3] = {{vk(ba, 0), vk(ba, 1), vk(ba, 2)}};
                real_t wa[3] = {{vk(ba, 3), vk(ba, 4), vk(ba, 5)}};
                real_t vb[3] = {{vk(bb, 0), vk(bb, 1), vk(bb, 2)}};
                real_t wb[3] = {{vk(bb, 3), vk(bb, 4), vk(bb, 5)}};
                real_t Ra[9], Rb[9]; qto_mat(qa, Ra); qto_mat(qb, Rb);

                real_t kp = jf[13] * kp_scale_env, kd = jf[14], k_pos = jf[15], c_pos = jf[16];
                real_t k_align = jf[17], c_align = jf[18], tlim = jf[19], slim = jf[20];
                real_t sf = r_max(jf[21], R(0.0)), stop_gap = jf[22], k_stop = jf[23];
                real_t db = r_max(jf[24], R(0.0)), lim_lo = jf[25], lim_hi = jf[26];

#if FG_JNT_MASK & 1
                if (jtype == 0) {{
                    real_t sep[3] = {{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]}};
                    real_t ax[3] = {{-Ra[0], -Ra[3], -Ra[6]}};
                    real_t gap = dot3(sep, ax);
                    real_t pmag = k_stop * r_max(stop_gap - gap, R(0.0));
                    if (pmag > R(0.0)) {{
                        real_t push[3] = {{pmag * ax[0], pmag * ax[1], pmag * ax[2]}};
                        real_t tau[3]; cross3(sep, push, tau);
                        for (int c = 0; c < 3; ++c) {{
                            rhs_at(ws_rhs, bb, c, e, S) += push[c];
                            rhs_at(ws_rhs, ba, c, e, S) -= push[c];
                            rhs_at(ws_rhs, ba, 3 + c, e, S) -= tau[c];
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
                    cross3(wa, arm_a, waxa); cross3(wb, arm_b, wbxb);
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
                    real_t dv[3] = {{
                        (pb[0] + (has_ab ? arm_b[0] : R(0.0))) - (pa[0] + arm_a[0]),
                        (pb[1] + (has_ab ? arm_b[1] : R(0.0))) - (pa[1] + arm_a[1]),
                        (pb[2] + (has_ab ? arm_b[2] : R(0.0))) - (pa[2] + arm_a[2])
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
                            rhs_at(ws_rhs, bb, c, e, S) -= fc[c];
                            rhs_at(ws_rhs, ba, c, e, S) += fc[c];
                            rhs_at(ws_rhs, ba, 3 + c, e, S) += ta[c];
                        }}
                        if (has_ab) {{
                            cross3(arm_b, fc, tb);
                            for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, e, S) -= tb[c];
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
                    real_t fp[3];
                    for (int c = 0; c < 3; ++c) fp[c] = imp ? (-k_pos * err[c]) : (-k_pos * err[c] - c_pos * relv[c]);
                    real_t ta[3], tb[3]; cross3(eff_a, fp, ta);
                    for (int c = 0; c < 3; ++c) {{
                        rhs_at(ws_rhs, bb, c, e, S) += fp[c];
                        rhs_at(ws_rhs, ba, c, e, S) -= fp[c];
                        rhs_at(ws_rhs, ba, 3 + c, e, S) -= ta[c];
                    }}
                    if (has_ab) {{
                        cross3(arm_b, fp, tb);
                        for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, e, S) += tb[c];
                    }}
                    if (!imp) {{
                        for (int c = 0; c < 3; ++c) {{
                            real_t tc_v = -c_align * omega[c];
                            rhs_at(ws_rhs, bb, 3 + c, e, S) += tc_v;
                            rhs_at(ws_rhs, ba, 3 + c, e, S) -= tc_v;
                        }}
                    }}
#if FG_JNT_HAS_IMP
                    else {{
                        real_t kp_eff = h * (h * k_pos + c_pos);
                        real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                        real_t Kaa[36], Kbb[36], Kab[36];
                        assemble_pos_12x12(eff_a, arm_b, has_ab, km, Kaa, Kbb, Kab);
                        real_t kal = h * c_align;
                        for (int c = 0; c < 3; ++c) {{
                            Kaa[(3+c)*6+(3+c)] += kal; Kbb[(3+c)*6+(3+c)] += kal; Kab[(3+c)*6+(3+c)] -= kal;
                        }}
                        scatter_rigid_sym6(schur_k, e, S, ba, body_meta_i, Kaa);
                        scatter_rigid_sym6(schur_k, e, S, bb, body_meta_i, Kbb);
                        scatter_rigid_off6(schur_k, e, S, ba, bb, body_meta_i, Kab);
                    }}
#endif
                    continue;
                }}
#endif
#if FG_JNT_MASK & 8
                if (jtype == 3) {{
                    real_t qca[4], qab[4], qct[4], qe[4], ql[3], rot_err[3];
                    qconj(qa, qca); qmul(qca, qb, qab); qconj(jf + 9, qct); qmul(qab, qct, qe);
                    qlog(qe, ql); qrot(qa, ql, rot_err);
                    real_t fp[3], tr[3];
                    for (int c = 0; c < 3; ++c) {{
                        fp[c] = imp ? (-k_pos * err[c]) : (-k_pos * err[c] - c_pos * relv[c]);
                        tr[c] = imp ? (-k_align * rot_err[c]) : (-k_align * rot_err[c] - c_align * omega[c]);
                    }}
                    real_t ta[3], tb[3]; cross3(eff_a, fp, ta);
                    for (int c = 0; c < 3; ++c) {{
                        rhs_at(ws_rhs, bb, c, e, S) += fp[c];
                        rhs_at(ws_rhs, ba, c, e, S) -= fp[c];
                        rhs_at(ws_rhs, ba, 3 + c, e, S) -= ta[c] + tr[c];
                        rhs_at(ws_rhs, bb, 3 + c, e, S) += tr[c];
                    }}
                    if (has_ab) {{
                        cross3(arm_b, fp, tb);
                        for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, e, S) += tb[c];
                    }}
#if FG_JNT_HAS_IMP
                    if (imp) {{
                        real_t kp_eff = h * (h * k_pos + c_pos), kr_eff = h * (h * k_align + c_align);
                        real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                        real_t Kaa[36], Kbb[36], Kab[36];
                        assemble_pos_12x12(eff_a, arm_b, has_ab, km, Kaa, Kbb, Kab);
                        for (int c = 0; c < 3; ++c) {{
                            Kaa[(3+c)*6+(3+c)] += kr_eff; Kbb[(3+c)*6+(3+c)] += kr_eff; Kab[(3+c)*6+(3+c)] -= kr_eff;
                        }}
                        scatter_rigid_sym6(schur_k, e, S, ba, body_meta_i, Kaa);
                        scatter_rigid_sym6(schur_k, e, S, bb, body_meta_i, Kbb);
                        scatter_rigid_off6(schur_k, e, S, ba, bb, body_meta_i, Kab);
                    }}
#endif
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
                    real_t tgt = (act_idx >= 0) ? act_targets[((int64_t)e * T_ctrl + tc) * FG_N_ACT + act_idx] : R(0.0);
                    if (act_idx >= 0) ST(FG_SO_ACT + act_idx, q_slide);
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
                    real_t ftot[3], trot[3];
                    if (!imp) {{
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
                    real_t ta[3], tb[3]; cross3(eff_a, ftot, ta);
                    for (int c = 0; c < 3; ++c) {{
                        rhs_at(ws_rhs, bb, c, e, S) += ftot[c];
                        rhs_at(ws_rhs, ba, c, e, S) -= ftot[c];
                        rhs_at(ws_rhs, ba, 3 + c, e, S) -= ta[c] + trot[c];
                        rhs_at(ws_rhs, bb, 3 + c, e, S) += trot[c];
                    }}
                    if (has_ab) {{
                        cross3(arm_b, ftot, tb);
                        for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, e, S) += tb[c];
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
                            Kaa[(3+c)*6+(3+c)] += kr_eff; Kbb[(3+c)*6+(3+c)] += kr_eff; Kab[(3+c)*6+(3+c)] -= kr_eff;
                        }}
                        scatter_rigid_sym6(schur_k, e, S, ba, body_meta_i, Kaa);
                        scatter_rigid_sym6(schur_k, e, S, bb, body_meta_i, Kbb);
                        scatter_rigid_off6(schur_k, e, S, ba, bb, body_meta_i, Kab);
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
                real_t tgt = (act_idx >= 0) ? act_targets[((int64_t)e * T_ctrl + tc) * FG_N_ACT + act_idx] : R(0.0);
                if (act_idx >= 0) ST(FG_SO_ACT + act_idx, ang);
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
                real_t ax_ba[3]; cross3(axis_b, axis_a, ax_ba);
                if (!imp) {{
                    real_t fp[3], trq[3], ta[3], tb[3];
                    for (int c = 0; c < 3; ++c) {{
                        fp[c] = -k_pos * err[c] - c_pos * relv[c];
                        trq[c] = (tau + tau_lim) * axis_a[c] + k_align * ax_ba[c] - c_align * (omega[c] - axis_a[c] * rate);
                    }}
                    cross3(eff_a, fp, ta);
                    for (int c = 0; c < 3; ++c) {{
                        rhs_at(ws_rhs, bb, c, e, S) += fp[c];
                        rhs_at(ws_rhs, ba, c, e, S) -= fp[c];
                        rhs_at(ws_rhs, ba, 3 + c, e, S) -= ta[c] + trq[c];
                        rhs_at(ws_rhs, bb, 3 + c, e, S) += trq[c];
                    }}
                    if (has_ab) {{
                        cross3(arm_b, fp, tb);
                        for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, e, S) += tb[c];
                    }}
                }}
#if FG_JNT_HAS_IMP
                else {{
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
                        rhs_at(ws_rhs, bb, c, e, S) += fp[c];
                        rhs_at(ws_rhs, ba, c, e, S) -= fp[c];
                        rhs_at(ws_rhs, ba, 3 + c, e, S) -= ta[c] + trq[c];
                        rhs_at(ws_rhs, bb, 3 + c, e, S) += trq[c];
                    }}
                    if (has_ab) {{
                        cross3(arm_b, fp, tb);
                        for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, bb, 3 + c, e, S) += tb[c];
                    }}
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
                            Kaa[(3+r)*6+(3+c)] += kr; Kbb[(3+r)*6+(3+c)] += kr; Kab[(3+r)*6+(3+c)] -= kr;
                        }}
                    }}
                    scatter_rigid_sym6(schur_k, e, S, ba, body_meta_i, Kaa);
                    scatter_rigid_sym6(schur_k, e, S, bb, body_meta_i, Kbb);
                    scatter_rigid_off6(schur_k, e, S, ba, bb, body_meta_i, Kab);
                }}
#endif
#endif
#endif
#endif
            }}
#endif

            // -------------------------------------------------------------
            // 3. Contact Sites (ARPC vs ComposableSDFWorld)
            // -------------------------------------------------------------
#if FG_N_SITES > 0
            for (int m = 0; m < FG_N_SITES; ++m) {{
                const int* si = site_meta_i + m * 3;
                const real_t* sf = site_meta_f + m * 13;
                int ow = si[0], mode_id = si[1];
                bool sdf_only = (si[2] != 0), is_wheel = (mode_id == 0);

                real_t po[3] = {{xk(ow, 0), xk(ow, 1), xk(ow, 2)}};
                real_t qo[4] = {{xk(ow, 3), xk(ow, 4), xk(ow, 5), xk(ow, 6)}};
                real_t vo[3] = {{vk(ow, 0), vk(ow, 1), vk(ow, 2)}};
                real_t wo[3] = {{vk(ow, 3), vk(ow, 4), vk(ow, 5)}};

                real_t offset[3], axle_w[3], fwd_w[3];
                qrot(qo, sf + 0, offset);
                qrot(qo, sf + 3, axle_w);
                qrot(qo, sf + 6, fwd_w);
                real_t rad_m = sf[9], prad_m = sf[10], wmass = sf[11], piv_mu = sf[12];

                SdfHit qc = sdf_world_query(po[0] + offset[0], po[1] + offset[1], po[2] + offset[2], sdf_buf);
                real_t rim_dir[3];
                if (is_wheel) {{
                    real_t d_na = dot3(qc.normal, axle_w);
                    real_t rraw[3] = {{qc.normal[0] - axle_w[0]*d_na, qc.normal[1] - axle_w[1]*d_na, qc.normal[2] - axle_w[2]*d_na}};
                    real_t rn = norm3(rraw);
                    if (rn > R(1e-8)) {{
                        real_t inv = R(1.0) / r_max(rn, EPS_NORM);
                        rim_dir[0] = rraw[0]*inv; rim_dir[1] = rraw[1]*inv; rim_dir[2] = rraw[2]*inv;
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
                real_t mu_s = sdf_only ? R(0.0) : (mp[6] * mu_scale_env);

                real_t wxr[3]; cross3(wo, arm_w, wxr);
                real_t vel_site[3] = {{vo[0] + wxr[0], vo[1] + wxr[1], vo[2] + wxr[2]}};
                real_t rim_pass[3] = {{is_wheel ? rim_w[0] : R(0.0), is_wheel ? rim_w[1] : R(0.0), is_wheel ? rim_w[2] : R(0.0)}};

                real_t st_rut = LD(FG_SO_RUT + m);
                real_t st_mem[3] = {{LD(FG_SO_MEM + m*3 + 0), LD(FG_SO_MEM + m*3 + 1), LD(FG_SO_MEM + m*3 + 2)}};
                real_t st_spin = LD(FG_SO_SPIN + m);
                real_t st_angle = LD(FG_SO_ANGLE + m);
                real_t st_play = LD(FG_SO_PLAY + m);

                real_t fw[3], tw[3], K6[36], norm_n;
                eval_arpc_site(
                    pen, qp.normal, vel_site, wo, arm_w, rim_pass, axle_w, fwd_w,
                    mode_id, rad_m, prad_m,
                    base_site_muf[m] * mu_s,
                    base_site_mur[m] * mu_s,
                    base_site_mul[m] * mu_s,
                    base_site_roll[m], wmass, base_site_backlash[m], base_site_statr[m],
                    piv_mu, base_site_clutch[m],
                    mp[0], mp[1], mp[2], mp[3], mp[4], mp[5],
                    FG_USE_KELVIN_NORMAL != 0, FG_IMPLICIT_CONTACT != 0, h,
                    st_rut, st_mem, st_spin, st_angle, st_play,
                    fw, tw, K6, norm_n
                );

                ST(FG_SO_RUT + m, st_rut);
                ST(FG_SO_MEM + m*3 + 0, st_mem[0]);
                ST(FG_SO_MEM + m*3 + 1, st_mem[1]);
                ST(FG_SO_MEM + m*3 + 2, st_mem[2]);
                ST(FG_SO_SPIN + m, st_spin);
                ST(FG_SO_ANGLE + m, st_angle);
                ST(FG_SO_PLAY + m, st_play);

                for (int c = 0; c < 3; ++c) {{
                    rhs_at(ws_rhs, ow, c, e, S) += fw[c];
                    rhs_at(ws_rhs, ow, 3 + c, e, S) += tw[c];
                }}
                if (FG_IMPLICIT_CONTACT) {{
                    scatter_rigid_sym6(schur_k, e, S, ow, body_meta_i, K6);
                }}
            }}
#endif

            // -------------------------------------------------------------
            // 3b. Dynamic Non-Adjacent Body-Body Collision (Sphere-Sphere)
            // -------------------------------------------------------------
#if FG_ENABLE_BODY_COL && FG_N_BC_PAIRS > 0
            {{
                real_t inv_dt = R(1.0) / r_max(h, R(1e-12));
                real_t k_bc = r_max(bc_k, R(0.0)), c_bc = r_max(bc_c, R(0.0)), mu_bc = r_max(bc_mu, R(0.0));
                const real_t v_reg_bc = R(0.015);
                for (int bc = 0; bc < FG_N_BC_PAIRS; ++bc) {{
                    int bi = bc_pairs_i[bc * 2 + 0], bj = bc_pairs_i[bc * 2 + 1];
                    real_t ri = bc_radii_f[bc * 2 + 0], rj = bc_radii_f[bc * 2 + 1];
                    real_t dx = xk(bi, 0) - xk(bj, 0), dy = xk(bi, 1) - xk(bj, 1), dz = xk(bi, 2) - xk(bj, 2);
                    real_t dist = r_sqrt(dx*dx + dy*dy + dz*dz);
                    real_t pen = (ri + rj) - dist;
                    if (pen <= R(0.0) || dist < R(1e-12)) continue;
                    real_t inv_d = R(1.0) / dist;
                    real_t n[3] = {{dx * inv_d, dy * inv_d, dz * inv_d}};
                    real_t arm_i[3] = {{-ri * n[0], -ri * n[1], -ri * n[2]}};
                    real_t arm_j[3] = {{ rj * n[0],  rj * n[1],  rj * n[2]}};
                    real_t vi[6], vj[6];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{ vi[c] = vk(bi, c); vj[c] = vk(bj, c); }}
                    real_t wi_a[3], wj_a[3];
                    cross3(vi + 3, arm_i, wi_a); cross3(vj + 3, arm_j, wj_a);
                    real_t v_rel[3] = {{(vi[0]+wi_a[0])-(vj[0]+wj_a[0]), (vi[1]+wi_a[1])-(vj[1]+wj_a[1]), (vi[2]+wi_a[2])-(vj[2]+wj_a[2])}};
                    real_t vn = dot3(v_rel, n);
                    real_t fn_val = r_max(k_bc * pen - c_bc * vn, R(0.0));
                    if (fn_val <= R(0.0)) continue;
                    real_t vt[3] = {{v_rel[0]-vn*n[0], v_rel[1]-vn*n[1], v_rel[2]-vn*n[2]}};
                    real_t vt_mag = norm3(vt);
                    real_t th = r_tanh(vt_mag / v_reg_bc);
                    real_t inv_vt = (vt_mag > R(1e-9)) ? (th / vt_mag) : (R(1.0) / v_reg_bc);
                    real_t f_tot[3] = {{
                        fn_val*n[0] - mu_bc*fn_val*inv_vt*vt[0],
                        fn_val*n[1] - mu_bc*fn_val*inv_vt*vt[1],
                        fn_val*n[2] - mu_bc*fn_val*inv_vt*vt[2]
                    }};
                    real_t f_neg[3] = {{-f_tot[0], -f_tot[1], -f_tot[2]}};
                    real_t tau_i[3], tau_j[3];
                    cross3(arm_i, f_tot, tau_i); cross3(arm_j, f_neg, tau_j);
                    real_t wi[6] = {{f_tot[0], f_tot[1], f_tot[2], tau_i[0], tau_i[1], tau_i[2]}};
                    real_t wj[6] = {{f_neg[0], f_neg[1], f_neg[2], tau_j[0], tau_j[1], tau_j[2]}};
                    real_t ct = (mu_bc * fn_val / v_reg_bc) * r_max(R(1.0) - th * th, R(0.0));
                    real_t w_n = k_bc * h * h + c_bc * h, w_t = ct * h;
                    real_t K_ii[36], K_jj[36];
                    #pragma unroll
                    for (int i = 0; i < 36; ++i) {{ K_ii[i] = R(0.0); K_jj[i] = R(0.0); }}
                    for (int r = 0; r < 3; ++r) {{
                        for (int c = 0; c < 3; ++c) {{
                            real_t nn = n[r] * n[c], id = (r == c) ? R(1.0) : R(0.0);
                            real_t kv = w_n * nn + w_t * (id - nn);
                            K_ii[r * 6 + c] = kv; K_jj[r * 6 + c] = kv;
                        }}
                    }}
                    apply_clamp_congruence_6x6(K_ii, arm_i, true, arm_i, true);
                    apply_clamp_congruence_6x6(K_jj, arm_j, true, arm_j, true);
                    if (body_meta_i[bi] == 0) {{
                        for (int r = 0; r < 6; ++r) {{
                            real_t kv = R(0.0);
                            for (int c = 0; c < 6; ++c) kv += K_ii[r * 6 + c] * vi[c];
                            rhs_at(ws_rhs, bi, r, e, S) += wi[r] + kv * inv_dt;
                        }}
                        scatter_rigid_sym6(schur_k, e, S, bi, body_meta_i, K_ii);
                    }}
                    if (body_meta_i[bj] == 0) {{
                        for (int r = 0; r < 6; ++r) {{
                            real_t kv = R(0.0);
                            for (int c = 0; c < 6; ++c) kv += K_jj[r * 6 + c] * vj[c];
                            rhs_at(ws_rhs, bj, r, e, S) += wj[r] + kv * inv_dt;
                        }}
                        scatter_rigid_sym6(schur_k, e, S, bj, body_meta_i, K_jj);
                    }}
                }}
            }}
#endif

            // -------------------------------------------------------------
            // 4. Rigid Body Inertia RHS & Mass Matrix (scaled by m_scale_env)
            // -------------------------------------------------------------
            for (int p = 0; p < FG_P; ++p) {{
                real_t rp[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) rp[c] = h * rhs_at(ws_rhs, p, c, e, S);
                real_t vg[6] = {{
                    vk(p, 0) + h * grav[0], vk(p, 1) + h * grav[1], vk(p, 2) + h * grav[2],
                    vk(p, 3), vk(p, 4), vk(p, 5)
                }};
                real_t ra_p = body_ra[p];
                real_t M6[36];
#if FG_WORLD_FIXED_INERTIA
                for (int r = 0; r < 6; ++r) {{
                    real_t s_acc = R(0.0);
                    for (int c = 0; c < 6; ++c) {{
                        real_t mval = base_body_mass[(p * 6 + r) * 6 + c] * m_scale_env;
                        M6[r * 6 + c] = (R(1.0) + h * ra_p) * mval;
                        s_acc += mval * vg[c];
                    }}
                    rp[r] += s_acc;
                }}
#else
                {{
                    real_t qp[4] = {{xk(p, 3), xk(p, 4), xk(p, 5), xk(p, 6)}};
                    real_t wp[3] = {{vg[3], vg[4], vg[5]}};
                    real_t Rb[9]; qto_mat(qp, Rb);
                    real_t m0 = body_mass_s[p];
                    real_t m_eff = m0 * m_scale_env;
                    const real_t* Il = body_inert_loc + p * 9;
                    real_t tmp[9], Iw[9];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            tmp[r*3+c] = m_scale_env * (Rb[r*3+0]*Il[0*3+c] + Rb[r*3+1]*Il[1*3+c] + Rb[r*3+2]*Il[2*3+c]);
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            Iw[r*3+c] = tmp[r*3+0]*Rb[c*3+0] + tmp[r*3+1]*Rb[c*3+1] + tmp[r*3+2]*Rb[c*3+2];
                    real_t pm_w[36];
                    #pragma unroll
                    for (int i = 0; i < 36; ++i) pm_w[i] = R(0.0);
                    pm_w[0*6+0] = m_eff; pm_w[1*6+1] = m_eff; pm_w[2*6+2] = m_eff;
                    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) pm_w[(3+r)*6+(3+c)] = Iw[r*3+c];
                    real_t Iww[3] = {{
                        Iw[0]*wp[0] + Iw[1]*wp[1] + Iw[2]*wp[2],
                        Iw[3]*wp[0] + Iw[4]*wp[1] + Iw[5]*wp[2],
                        Iw[6]*wp[0] + Iw[7]*wp[1] + Iw[8]*wp[2]
                    }};
                    real_t gyro_ang[3]; cross3(wp, Iww, gyro_ang);
#if FG_HAS_BODY_COM
                    {{
                        const real_t* cl = body_com_loc + p * 3;
                        if (cl[0]*cl[0] + cl[1]*cl[1] + cl[2]*cl[2] > R(1e-24)) {{
                            real_t cw[3]; qrot(qp, cl, cw);
                            real_t cx = cw[0], cy = cw[1], cz = cw[2];
                            pm_w[0*6+4] =  m_eff * cz; pm_w[0*6+5] = -m_eff * cy;
                            pm_w[1*6+3] = -m_eff * cz; pm_w[1*6+5] =  m_eff * cx;
                            pm_w[2*6+3] =  m_eff * cy; pm_w[2*6+4] = -m_eff * cx;
                            pm_w[3*6+1] = -m_eff * cz; pm_w[3*6+2] =  m_eff * cy;
                            pm_w[4*6+0] =  m_eff * cz; pm_w[4*6+2] = -m_eff * cx;
                            pm_w[5*6+0] = -m_eff * cy; pm_w[5*6+1] =  m_eff * cx;
                            real_t c2 = cx*cx + cy*cy + cz*cz;
                            for (int r = 0; r < 3; ++r)
                                for (int c = 0; c < 3; ++c)
                                    pm_w[(3+r)*6+(3+c)] += m_eff * (((r == c) ? c2 : R(0.0)) - cw[r] * cw[c]);
                            real_t cc[3], wcc[3], cwcc[3];
                            cross3(wp, cw, cc); cross3(wp, cc, wcc); cross3(cw, wcc, cwcc);
                            for (int c = 0; c < 3; ++c) {{
                                rp[c] -= h * m_eff * wcc[c];
                                gyro_ang[c] += m_eff * cwcc[c];
                            }}
                        }}
                    }}
#endif
                    rp[3] -= h * gyro_ang[0]; rp[4] -= h * gyro_ang[1]; rp[5] -= h * gyro_ang[2];
                    for (int r = 0; r < 6; ++r) {{
                        real_t s_acc = R(0.0);
                        for (int c = 0; c < 6; ++c) {{
                            s_acc += pm_w[r*6+c] * vg[c];
                            M6[r*6+c] = (R(1.0) + h * ra_p) * pm_w[r*6+c];
                        }}
                        rp[r] += s_acc;
                    }}
                }}
#endif
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = rp[c];
                scatter_rigid_sym6(schur_k, e, S, p, body_meta_i, M6);
            }}

            // -------------------------------------------------------------
            // 5. Beam Interior Node Contacts (SDF + C2 Self-Contact)
            // -------------------------------------------------------------
#if FG_N_INT > 0
            {{
                for (int ii = 0; ii < FG_N_INT; ++ii) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, FG_P + ii, c, e, S) = R(0.0);
#if FG_HAS_BEAM_CONTACT || FG_ENABLE_SELF_CONTACT
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) ws_int_K[(int64_t)(ii * 6 + k) * S + e] = R(0.0);
#endif
                }}
#if FG_HAS_BEAM_CONTACT
                for (int s = 0; s < FG_N_BEAMS; ++s) {{
                    const int* bm = beam_meta_i + s * 7;
                    if (bm[5] == 0) continue;
                    int body_b = bm[1], E_n = bm[2], node_off = bm[4];
                    int n_int_b = (body_b < 0) ? E_n : (E_n - 1);
                    real_t r_node = beam_static_f[s * 17 + 14];
                    for (int j = 0; j < n_int_b; ++j) {{
                        int nid = beam_nodes_flat[node_off + 1 + j];
                        int rel_id = nid - FG_P;
                        SdfHit q = sdf_world_query(xk(nid, 0), xk(nid, 1), xk(nid, 2), sdf_buf);
                        real_t pen = r_max(r_node - q.phi, R(0.0));
                        if (pen > R(0.0)) {{
                            int mid = q.mat_id;
                            if (mid < 0) mid = 0;
                            if (mid >= FG_N_MATS) mid = FG_N_MATS - 1;
                            const real_t* mp = mat_table_f + mid * 9;
                            real_t kw = mp[7] * R(0.20), cw = R(4.0);
                            real_t vel[3] = {{vk(nid, 0), vk(nid, 1), vk(nid, 2)}};
                            real_t vn = dot3(vel, q.normal);
                            real_t fn = r_max(kw * pen - cw * vn, R(0.0));
                            if (fn > R(0.0)) {{
                                real_t vt[3] = {{vel[0]-vn*q.normal[0], vel[1]-vn*q.normal[1], vel[2]-vn*q.normal[2]}};
                                real_t vtn = norm3(vt);
                                const real_t vreg = R(0.015);
                                real_t muw = R(0.25) * mp[6];
                                real_t th = r_tanh(vtn / vreg);
                                real_t inv_vt = (vtn > EPS_SAFE) ? (th / vtn) : (R(1.0) / vreg);
                                real_t ftot[3] = {{
                                    fn*q.normal[0] - muw*fn*vt[0]*inv_vt,
                                    fn*q.normal[1] - muw*fn*vt[1]*inv_vt,
                                    fn*q.normal[2] - muw*fn*vt[2]*inv_vt
                                }};
                                if (FG_IMPLICIT_CONTACT) {{
                                    real_t cte = (muw * fn / vreg) * r_max(R(1.0) - th * th, R(0.0));
                                    for (int c = 0; c < 3; ++c) ftot[c] += cw * vn * q.normal[c] + cte * vt[c];
                                    real_t wni = h * (h * kw + cw), wti = h * cte;
                                    const real_t* n = q.normal;
                                    ws_int_K[(int64_t)(rel_id*6+0)*S+e] += wni*n[0]*n[0] + wti*(R(1.0) - n[0]*n[0]);
                                    ws_int_K[(int64_t)(rel_id*6+1)*S+e] += (wni - wti)*n[0]*n[1];
                                    ws_int_K[(int64_t)(rel_id*6+2)*S+e] += (wni - wti)*n[0]*n[2];
                                    ws_int_K[(int64_t)(rel_id*6+3)*S+e] += wni*n[1]*n[1] + wti*(R(1.0) - n[1]*n[1]);
                                    ws_int_K[(int64_t)(rel_id*6+4)*S+e] += (wni - wti)*n[1]*n[2];
                                    ws_int_K[(int64_t)(rel_id*6+5)*S+e] += wni*n[2]*n[2] + wti*(R(1.0) - n[2]*n[2]);
                                }}
                                for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, nid, c, e, S) += h * ftot[c];
                            }}
                        }}
                    }}
                }}
#endif
#if FG_ENABLE_SELF_CONTACT && (FG_N_BEAMS > 1) && (FG_N_INT >= 2)
                {{
                    const real_t delta = R(0.002), k1 = R(15.0) / delta;
                    for (int i = 0; i < FG_N_INT; ++i) {{
                        int bi = int_beam_owner[i];
                        real_t ri = int_node_radii[i];
                        real_t pi[3] = {{xk(FG_P + i, 0), xk(FG_P + i, 1), xk(FG_P + i, 2)}};
                        for (int j = i + 1; j < FG_N_INT; ++j) {{
                            if (int_beam_owner[j] == bi) continue;
                            real_t two_h = ri + int_node_radii[j], cutoff = two_h + delta;
                            real_t dx = pi[0] - xk(FG_P + j, 0), dy = pi[1] - xk(FG_P + j, 1), dz = pi[2] - xk(FG_P + j, 2);
                            real_t d2 = dx*dx + dy*dy + dz*dz;
                            if (d2 >= cutoff * cutoff) continue;
                            real_t d = r_max(r_sqrt(d2), R(1e-9));
                            real_t n[3] = {{dx / d, dy / d, dz / d}};
                            real_t inner = r_max(two_h - delta, R(1e-6)), gap = two_h - d;
                            real_t f_mag, k_rad;
                            if (d <= inner) {{
                                f_mag = sc_stiffness * gap; k_rad = sc_stiffness;
                            }} else {{
                                real_t z = r_clamp(k1 * gap, R(-40.0), R(40.0));
                                real_t softp = ((z > R(20.0)) ? z : r_log1p(r_exp(z))) / k1;
                                real_t sig = R(1.0) / (R(1.0) + r_exp(-z));
                                f_mag = sc_stiffness * softp * sig;
                                k_rad = sc_stiffness * (sig * sig + k1 * softp * sig * (R(1.0) - sig));
                            }}
                            real_t hkr = h * h * k_rad;
                            for (int c = 0; c < 3; ++c) {{
                                rhs_at(ws_rhs, FG_P + i, c, e, S) += h * f_mag * n[c];
                                rhs_at(ws_rhs, FG_P + j, c, e, S) -= h * f_mag * n[c];
                            }}
                            real_t k00 = hkr*n[0]*n[0], k01 = hkr*n[0]*n[1], k02 = hkr*n[0]*n[2];
                            real_t k11 = hkr*n[1]*n[1], k12 = hkr*n[1]*n[2], k22 = hkr*n[2]*n[2];
                            ws_int_K[(int64_t)(i*6+0)*S+e] += k00; ws_int_K[(int64_t)(j*6+0)*S+e] += k00;
                            ws_int_K[(int64_t)(i*6+1)*S+e] += k01; ws_int_K[(int64_t)(j*6+1)*S+e] += k01;
                            ws_int_K[(int64_t)(i*6+2)*S+e] += k02; ws_int_K[(int64_t)(j*6+2)*S+e] += k02;
                            ws_int_K[(int64_t)(i*6+3)*S+e] += k11; ws_int_K[(int64_t)(j*6+3)*S+e] += k11;
                            ws_int_K[(int64_t)(i*6+4)*S+e] += k12; ws_int_K[(int64_t)(j*6+4)*S+e] += k12;
                            ws_int_K[(int64_t)(i*6+5)*S+e] += k22; ws_int_K[(int64_t)(j*6+5)*S+e] += k22;
                        }}
                    }}
                }}
#endif
            }}
#endif

            // -------------------------------------------------------------
            // 6. Optional CondensedBundleRom Super-Elements
            // -------------------------------------------------------------
#if FG_N_ROM > 0
            for (int rb_i = 0; rb_i < FG_N_ROM; ++rb_i) {{
                const int* rmi = rom_meta_i + rb_i * 6;
                int ba = rmi[0], bb = rmi[1];
                bool cubic_nl = (rmi[2] != 0);
                const real_t* rmf = rom_static_f + rb_i * 308;
                real_t rest_len = rmf[0], ra = rmf[1], rb = rmf[2], nl_alpha = rmf[3];
                const real_t* u_rest = rmf + 8;
                const real_t* K12 = rmf + 20;
                const real_t* M12 = rmf + 164;

                real_t pa[3] = {{xk(ba, 0), xk(ba, 1), xk(ba, 2)}}, pb[3] = {{xk(bb, 0), xk(bb, 1), xk(bb, 2)}};
                real_t qa[4] = {{xk(ba, 3), xk(ba, 4), xk(ba, 5), xk(ba, 6)}}, qb[4] = {{xk(bb, 3), xk(bb, 4), xk(bb, 5), xk(bb, 6)}};
                real_t center[3], r_mid[4], inv_r[4], Rm[9];
                midpoint_frame(pa, pb, qa, qb, rest_len, center, r_mid);
                qconj(r_mid, inv_r); qto_mat(r_mid, Rm);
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
                nl_fac *= e_scale;
                real_t vg[12] = {{
                    vk(ba,0)+h*grav[0], vk(ba,1)+h*grav[1], vk(ba,2)+h*grav[2], vk(ba,3), vk(ba,4), vk(ba,5),
                    vk(bb,0)+h*grav[0], vk(bb,1)+h*grav[1], vk(bb,2)+h*grav[2], vk(bb,3), vk(bb,4), vk(bb,5)
                }};
                real_t v_loc[12], f_loc[12], rhs12[12];
                for (int sl = 0; sl < 4; ++sl)
                    for (int i = 0; i < 3; ++i)
                        v_loc[sl*3+i] = Rm[0*3+i]*vg[sl*3+0] + Rm[1*3+i]*vg[sl*3+1] + Rm[2*3+i]*vg[sl*3+2];
                for (int r = 0; r < 12; ++r) {{
                    real_t mv = R(0.0), ku = R(0.0);
                    for (int c = 0; c < 12; ++c) {{ mv += M12[r*12+c]*v_loc[c]; ku += K12[r*12+c]*du[c]; }}
                    f_loc[r] = mv - h * nl_fac * ku;
                }}
                for (int sl = 0; sl < 4; ++sl)
                    for (int i = 0; i < 3; ++i)
                        rhs12[sl*3+i] = Rm[i*3+0]*f_loc[sl*3+0] + Rm[i*3+1]*f_loc[sl*3+1] + Rm[i*3+2]*f_loc[sl*3+2];
                real_t Aaa[36], Aab[36], Abb[36];
                real_t cM = R(1.0) + h * ra, cK = (h * rb + h * h) * nl_fac;
                auto rot_block_6 = [&](int r0, int c0, real_t out[36]) {{
                    for (int br = 0; br < 2; ++br) for (int bc = 0; bc < 2; ++bc) {{
                        real_t tmp3[9];
                        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {{
                            real_t s_v = R(0.0);
                            for (int k = 0; k < 3; ++k) s_v += Rm[i*3+k] * (cM*M12[(r0+br*3+k)*12+(c0+bc*3+j)] + cK*K12[(r0+br*3+k)*12+(c0+bc*3+j)]);
                            tmp3[i*3+j] = s_v;
                        }}
                        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                            out[(br*3+i)*6+(bc*3+j)] = tmp3[i*3+0]*Rm[j*3+0] + tmp3[i*3+1]*Rm[j*3+1] + tmp3[i*3+2]*Rm[j*3+2];
                    }}
                }};
                rot_block_6(0, 0, Aaa); rot_block_6(0, 6, Aab); rot_block_6(6, 6, Abb);
                for (int c = 0; c < 6; ++c) {{
                    rhs_at(ws_rhs, ba, c, e, S) += rhs12[c];
                    rhs_at(ws_rhs, bb, c, e, S) += rhs12[6 + c];
                }}
                scatter_rigid_sym6(schur_k, e, S, ba, body_meta_i, Aaa);
                scatter_rigid_sym6(schur_k, e, S, bb, body_meta_i, Abb);
                scatter_rigid_off6(schur_k, e, S, ba, bb, body_meta_i, Aab);
            }}
#endif

            // -------------------------------------------------------------
            // 7. Stage 1: Beam Assembly & Sequential Block-Thomas Schur + Tape
            // -------------------------------------------------------------
#if FG_N_BEAMS > 0
            for (int s = 0; s < FG_N_BEAMS; ++s) {{
                const int* bm = beam_meta_i + s * 7;
                int body_a = bm[0], body_b = bm[1], E_n = bm[2];
                int elem_off = bm[3], node_off = bm[4], z_slot_off = bm[6];
                bool is_cant = (body_b < 0);
                const real_t* ca = beam_static_f + s * 17;
                const real_t* cb = ca + 7;
                real_t bm_ra = ca[15], bm_rb = ca[16];

                int n0 = beam_nodes_flat[node_off + 0], n1 = beam_nodes_flat[node_off + 1];
                real_t x0[7], x1[7], v0[6], v1[6];
                #pragma unroll
                for (int c = 0; c < 7; ++c) {{ x0[c] = xk(n0, c); x1[c] = xk(n1, c); }}
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{ v0[c] = vk(n0, c); v1[c] = vk(n1, c); }}
                const real_t* ef0 = elem_static_f + elem_off * 91;
                real_t r0_e[6], r1_e[6], A00[36], A01[36], A11[36];
                beam_elem_eval_26(
                    x0, x1, v0, v1, grav, ca, true, cb, (!is_cant && E_n == 1),
                    ef0[0], ef0 + 1, ef0 + 13, ef0 + 39, ef0 + 65, h,
                    e_scale, bm_ra, bm_rb, r0_e, r1_e, A00, A01, A11
                );
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_a, c, e, S) += r0_e[c];
                if (!is_cant && E_n == 1) {{
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, e, S) += r1_e[c];
                    scatter_rigid_sym6(schur_k, e, S, body_a, body_meta_i, A00);
                    scatter_rigid_sym6(schur_k, e, S, body_b, body_meta_i, A11);
                    scatter_rigid_off6(schur_k, e, S, body_a, body_b, body_meta_i, A01);
                    continue;
                }}

                int m_int = is_cant ? E_n : (E_n - 1);
                real_t endA_aa[36], C_a[36], D_cur[36], endr_a[6], r_cur[6];
                #pragma unroll
                for (int i = 0; i < 36; ++i) {{ endA_aa[i] = A00[i]; C_a[i] = A01[i]; D_cur[i] = A11[i]; }}
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{ endr_a[c] = R(0.0); r_cur[c] = rhs_at(ws_rhs, n1, c, e, S) + r1_e[c]; }}

                real_t endA_ab[36], endA_bb[36], endr_b[6];
                for (int ii = 0; ii < m_int; ++ii) {{
                    int nid_cur = beam_nodes_flat[node_off + 1 + ii];
                    int rel_cur = nid_cur - FG_P;
                    bool has_next_elem = (!is_cant) || (ii < E_n - 1);

                    real_t rhs1_next[6], U_i[36], A11_next[36];
                    if (has_next_elem) {{
                        int na = nid_cur, nb = beam_nodes_flat[node_off + 2 + ii];
                        real_t xa[7], xb[7], va[6], vb[6];
                        #pragma unroll
                        for (int c = 0; c < 7; ++c) {{ xa[c] = xk(na, c); xb[c] = xk(nb, c); }}
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) {{ va[c] = vk(na, c); vb[c] = vk(nb, c); }}
                        const real_t* efn = elem_static_f + (elem_off + ii + 1) * 91;
                        real_t rhs0_next[6], A00_next[36];
                        beam_elem_eval_26(
                            xa, xb, va, vb, grav, ca, false, cb, (!is_cant && ii == m_int - 1),
                            efn[0], efn + 1, efn + 13, efn + 39, efn + 65, h,
                            e_scale, bm_ra, bm_rb, rhs0_next, rhs1_next, A00_next, U_i, A11_next
                        );
                        for (int c = 0; c < 6; ++c) r_cur[c] += rhs0_next[c];
                        for (int k = 0; k < 36; ++k) D_cur[k] += A00_next[k];
                        if (!is_cant && ii == m_int - 1) {{
                            for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, e, S) += rhs1_next[c];
                        }}
                    }}
                    if (FG_HAS_BEAM_CONTACT || FG_ENABLE_SELF_CONTACT) {{
                        real_t k00 = ws_int_K[(int64_t)(rel_cur*6+0)*S+e], k01 = ws_int_K[(int64_t)(rel_cur*6+1)*S+e];
                        real_t k02 = ws_int_K[(int64_t)(rel_cur*6+2)*S+e], k11 = ws_int_K[(int64_t)(rel_cur*6+3)*S+e];
                        real_t k12 = ws_int_K[(int64_t)(rel_cur*6+4)*S+e], k22 = ws_int_K[(int64_t)(rel_cur*6+5)*S+e];
                        D_cur[0*6+0] += k00; D_cur[0*6+1] += k01; D_cur[0*6+2] += k02;
                        D_cur[1*6+0] += k01; D_cur[1*6+1] += k11; D_cur[1*6+2] += k12;
                        D_cur[2*6+0] += k02; D_cur[2*6+1] += k12; D_cur[2*6+2] += k22;
                    }}

                    real_t L6[21];
                    if (!chol6_factor(D_cur, L6)) {{ env_failed = true; break; }}
                    real_t p_i[6], Q_a[36], Q_u[36];
                    chol6_solve_vec(L6, r_cur, p_i);
                    chol6_solve_mat6_trans(L6, C_a, Q_a);
                    if (has_next_elem) {{ chol6_solve_mat6(L6, U_i, Q_u); }}
                    else {{ for (int k = 0; k < 36; ++k) Q_u[k] = R(0.0); }}

                    // Save (L6[21], Q_a[36], Q_u[36]) to tape_beam_f and p_i[6] to ws_p
                    int zslot = z_slot_off + ii;
                    int fbase = zslot * 93;
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_p[(int64_t)(zslot * 6 + c) * S + e] = p_i[c];
                    for (int k = 0; k < 21; ++k) beam_f_k[(int64_t)(fbase + k) * S + e] = L6[k];
                    for (int k = 0; k < 36; ++k) beam_f_k[(int64_t)(fbase + 21 + k) * S + e] = Q_a[k];
                    if (has_next_elem) {{
                        for (int k = 0; k < 36; ++k) beam_f_k[(int64_t)(fbase + 57 + k) * S + e] = Q_u[k];
                    }}

                    real_t tmp6[36];
                    mat6x6_mul(C_a, Q_a, tmp6);
                    for (int k = 0; k < 36; ++k) endA_aa[k] -= tmp6[k];
                    for (int r = 0; r < 6; ++r) {{
                        real_t acc = R(0.0);
                        for (int c = 0; c < 6; ++c) acc += C_a[r * 6 + c] * p_i[c];
                        endr_a[r] -= acc;
                    }}
                    if (ii < m_int - 1) {{
                        int nid_next = beam_nodes_flat[node_off + 2 + ii];
                        real_t C_next[36], UtQu[36];
                        mat6x6_mul(C_a, Q_u, C_next);
                        mat6x6_trans_mul(U_i, Q_u, UtQu);
                        for (int k = 0; k < 36; ++k) {{ C_a[k] = -C_next[k]; D_cur[k] = A11_next[k] - UtQu[k]; }}
                        for (int r = 0; r < 6; ++r) {{
                            real_t acc = R(0.0);
                            for (int c = 0; c < 6; ++c) acc += U_i[c * 6 + r] * p_i[c];
                            r_cur[r] = (rhs_at(ws_rhs, nid_next, r, e, S) + rhs1_next[r]) - acc;
                        }}
                    }} else if (!is_cant) {{
                        real_t CaQu[36], UtQu[36];
                        mat6x6_mul(C_a, Q_u, CaQu);
                        mat6x6_trans_mul(U_i, Q_u, UtQu);
                        for (int k = 0; k < 36; ++k) {{ endA_ab[k] = -CaQu[k]; endA_bb[k] = A11_next[k] - UtQu[k]; }}
                        for (int r = 0; r < 6; ++r) {{
                            real_t acc = R(0.0);
                            for (int c = 0; c < 6; ++c) acc += U_i[c * 6 + r] * p_i[c];
                            endr_b[r] = -acc;
                        }}
                    }}
                }}
                if (env_failed) break;
                for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_a, c, e, S) += endr_a[c];
                scatter_rigid_sym6(schur_k, e, S, body_a, body_meta_i, endA_aa);
                if (!is_cant) {{
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, e, S) += endr_b[c];
                    scatter_rigid_sym6(schur_k, e, S, body_b, body_meta_i, endA_bb);
                    scatter_rigid_off6(schur_k, e, S, body_a, body_b, body_meta_i, endA_ab);
                }}
            }}
#endif

            // -------------------------------------------------------------
            // 8. Stage 2: Rigid Schur Cholesky Factor & Solve (factor saved in schur_k!)
            // -------------------------------------------------------------
#if FG_N_FREE > 0
            if (!env_failed) {{
#if FG_ROUTE_PAIRS
                const int* pair_bodies = body_meta_i + 4 * FG_P + FG_N_FREE;
                for (int pid = 0; pid < FG_N_PAIRS; ++pid) {{
                    int ba = pair_bodies[pid * 2 + 0], bb = pair_bodies[pid * 2 + 1];
                    real_t S12[78], r12[12];
                    for (int k = 0; k < 78; ++k) S12[k] = schur_k[(int64_t)(pid * 78 + k) * S + e];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        r12[c] = rhs_at(ws_rhs, ba, c, e, S);
                        r12[6 + c] = rhs_at(ws_rhs, bb, c, e, S);
                    }}
                    if (!chol_packed_solve_strided(12, S12, r12, 1)) {{ env_failed = true; break; }}
                    for (int k = 0; k < 78; ++k) schur_k[(int64_t)(pid * 78 + k) * S + e] = S12[k];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        rhs_at(ws_rhs, ba, c, e, S) = r12[c];
                        rhs_at(ws_rhs, bb, c, e, S) = r12[6 + c];
                    }}
                }}
#elif FG_USE_STACK_SCHUR
                constexpr int S_SZ = (FG_N_FREE_DOF * (FG_N_FREE_DOF + 1)) / 2;
                real_t S_loc[S_SZ], r_loc[FG_N_FREE_DOF];
                const int* free_ids = body_meta_i + 2 * FG_P;
                for (int k = 0; k < S_SZ; ++k) S_loc[k] = schur_k[(int64_t)k * S + e];
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) r_loc[fi * 6 + c] = rhs_at(ws_rhs, p, c, e, S);
                }}
                if (!chol_packed_solve_strided(FG_N_FREE_DOF, S_loc, r_loc, 1)) {{
                    env_failed = true;
                }} else {{
                    for (int k = 0; k < S_SZ; ++k) schur_k[(int64_t)k * S + e] = S_loc[k];
                    for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                        int p = free_ids[fi];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = r_loc[fi * 6 + c];
                    }}
                }}
#else
                const int* free_ids = body_meta_i + 2 * FG_P;
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_schur_r[(int64_t)(fi * 6 + c) * S + e] = rhs_at(ws_rhs, p, c, e, S);
                }}
                if (!chol_packed_solve_strided(FG_N_FREE_DOF, schur_k + e, ws_schur_r + e, (int)S)) {{
                    env_failed = true;
                }} else {{
                    for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                        int p = free_ids[fi];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = ws_schur_r[(int64_t)(fi * 6 + c) * S + e];
                    }}
                }}
#endif
            }}
#endif
            for (int p = 0; p < FG_P; ++p) {{
                if (body_meta_i[p] != 0) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = R(0.0);
                }}
            }}

            // -------------------------------------------------------------
            // 9. Stage 3: Beam Interior Back-Substitution + SE(3) Integration
            // -------------------------------------------------------------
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
                        va[c] = rhs_at(ws_rhs, body_a, c, e, S);
                        v_next[c] = is_cant ? R(0.0) : rhs_at(ws_rhs, body_b, c, e, S);
                    }}
                    for (int ii = m_int - 1; ii >= 0; --ii) {{
                        int nid = beam_nodes_flat[node_off + 1 + ii];
                        int zslot = z_slot_off + ii;
                        int fbase = zslot * 93;
                        bool has_next = (!is_cant) || (ii < m_int - 1);
                        real_t vi[6];
                        for (int r = 0; r < 6; ++r) {{
                            real_t val = ws_p[(int64_t)(zslot * 6 + r) * S + e];
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) val -= beam_f_k[(int64_t)(fbase + 21 + r * 6 + c) * S + e] * va[c];
                            if (has_next) {{
                                #pragma unroll
                                for (int c = 0; c < 6; ++c) val -= beam_f_k[(int64_t)(fbase + 57 + r * 6 + c) * S + e] * v_next[c];
                            }}
                            vi[r] = val;
                        }}
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) {{ rhs_at(ws_rhs, nid, c, e, S) = vi[c]; v_next[c] = vi[c]; }}
                    }}
                }}
            }}
#endif
            for (int d = 0; d < FG_D; ++d) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) if (!r_isfinite(rhs_at(ws_rhs, d, c, e, S))) env_failed = true;
            }}
            if (env_failed) {{
                for (int i = 0; i < FG_STATE_SZ; ++i) ST(i, LD(i));
                continue;
            }}

            for (int d = 0; d < FG_D; ++d) {{
                bool is_fixed_body = (d < FG_P) && (body_meta_i[d] != 0);
                if (is_fixed_body) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ST(FG_SO_V + d * 6 + c, R(0.0));
                    #pragma unroll
                    for (int c = 0; c < 7; ++c) ST(FG_SO_X + d * 7 + c, rest_poses[d * 7 + c]);
                }} else {{
                    real_t vn[6];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        vn[c] = rhs_at(ws_rhs, d, c, e, S);
                        ST(FG_SO_V + d * 6 + c, vn[c]);
                    }}
                    ST(FG_SO_X + d * 7 + 0, xk(d, 0) + h * vn[0]);
                    ST(FG_SO_X + d * 7 + 1, xk(d, 1) + h * vn[1]);
                    ST(FG_SO_X + d * 7 + 2, xk(d, 2) + h * vn[2]);
                    real_t q_old[4] = {{xk(d, 3), xk(d, 4), xk(d, 5), xk(d, 6)}};
                    real_t q_new[4];
                    qexp_step(q_old, vn + 3, h, q_new);
                    ST(FG_SO_X + d * 7 + 3, q_new[0]);
                    ST(FG_SO_X + d * 7 + 4, q_new[1]);
                    ST(FG_SO_X + d * 7 + 5, q_new[2]);
                    ST(FG_SO_X + d * 7 + 6, q_new[3]);
                }}
            }}
        }}

        // Write end-of-control-step trajectory outputs (AoS)
        const real_t* st_ctrl = tape_state + (int64_t)sub_idx * state_slice;
        const int64_t base_tc = (int64_t)e * T_ctrl + tc;
        for (int i = 0; i < FG_D * 7; ++i) out_x_traj[base_tc * (FG_D * 7) + i] = st_ctrl[(int64_t)(FG_SO_X + i) * S + e];
        for (int i = 0; i < FG_D * 6; ++i) out_v_traj[base_tc * (FG_D * 6) + i] = st_ctrl[(int64_t)(FG_SO_V + i) * S + e];
#if FG_N_ACT > 0
        for (int a = 0; a < FG_N_ACT; ++a) out_act_traj[base_tc * FG_N_ACT + a] = st_ctrl[(int64_t)(FG_SO_ACT + a) * S + e];
#endif
    }}

    // Write terminal Markov aux states
    const real_t* st_end = tape_state + (int64_t)sub_idx * state_slice;
#if FG_N_TENDONS > 0
    for (int t = 0; t < FG_N_TENDONS; ++t) out_ten_end[(int64_t)e * FG_N_TENDONS + t] = st_end[(int64_t)(FG_SO_TEN + t) * S + e];
#endif
#if FG_N_SITES > 0
    for (int m = 0; m < FG_N_SITES; ++m) {{
        out_rut_end[(int64_t)e * FG_N_SITES + m] = st_end[(int64_t)(FG_SO_RUT + m) * S + e];
        out_spin_end[(int64_t)e * FG_N_SITES + m] = st_end[(int64_t)(FG_SO_SPIN + m) * S + e];
        out_angle_end[(int64_t)e * FG_N_SITES + m] = st_end[(int64_t)(FG_SO_ANGLE + m) * S + e];
        out_play_end[(int64_t)e * FG_N_SITES + m] = st_end[(int64_t)(FG_SO_PLAY + m) * S + e];
    }}
    for (int i = 0; i < FG_N_SITES * 3; ++i) out_mem_end[(int64_t)e * (FG_N_SITES * 3) + i] = st_end[(int64_t)(FG_SO_MEM + i) * S + e];
#endif
    out_failed[e] = env_failed ? 1 : 0;
}}

// ===========================================================================
// BACKWARD KERNEL: Exact Analytical Reverse-Mode IFT Adjoint (Zero Refactor!)
// ===========================================================================
extern "C" __global__ void flexgraph_diff_bwd_kernel(
    int B, int64_t S, int T_ctrl, int substeps, real_t h,
    real_t sc_stiffness, real_t bc_k, real_t bc_c, real_t bc_mu,
    // Static graph descriptors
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
    const real_t* __restrict__ base_body_mass,
    const real_t* __restrict__ base_site_muf,
    const real_t* __restrict__ base_site_mur,
    const real_t* __restrict__ base_site_mul,
    const real_t* __restrict__ base_site_roll,
    const real_t* __restrict__ base_site_backlash,
    const real_t* __restrict__ base_site_statr,
    const real_t* __restrict__ base_site_clutch,
    // Controls, params, forward tapes & failure mask
    const real_t* __restrict__ act_targets,
    const real_t* __restrict__ diff_params,
    const real_t* __restrict__ tape_state,
    const real_t* __restrict__ tape_schur,
    const real_t* __restrict__ tape_beam_f,
    const uint8_t* __restrict__ failed_mask,
    // Upstream output gradients (nullable!)
    const real_t* __restrict__ grad_x_traj,
    const real_t* __restrict__ grad_v_traj,
    const real_t* __restrict__ grad_act_traj,
    const real_t* __restrict__ grad_ten_end,
    const real_t* __restrict__ grad_rut_end,
    const real_t* __restrict__ grad_mem_end,
    const real_t* __restrict__ grad_spin_end,
    const real_t* __restrict__ grad_angle_end,
    const real_t* __restrict__ grad_play_end,
    // Adjoint scratch workspaces (SoA, stride S)
    real_t* __restrict__ bar_ws_a,
    real_t* __restrict__ bar_ws_b,
    real_t* __restrict__ ws_rhs,       // holds bar_v_tot -> lam_ws [FG_D * 6, S]
    real_t* __restrict__ ws_p,         // [max(FG_N_INT * 6, 1), S]
    real_t* __restrict__ ws_schur_r,   // [max(FG_N_FREE_DOF, 1), S]
    real_t* __restrict__ ws_gtgt,      // [max(FG_N_ACT, 1), S]
    // Output gradients (AoS)
    real_t* __restrict__ out_gx0,
    real_t* __restrict__ out_gv0,
    real_t* __restrict__ out_gact0,
    real_t* __restrict__ out_gten0,
    real_t* __restrict__ out_grut0,
    real_t* __restrict__ out_gmem0,
    real_t* __restrict__ out_gspin0,
    real_t* __restrict__ out_gangle0,
    real_t* __restrict__ out_gplay0,
    real_t* __restrict__ out_gact_tgt,
    real_t* __restrict__ out_gparams
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    // Clean zero-grad isolation for failed environments (never corrupt grads with NaNs!)
    if (failed_mask[e] != 0) {{
        for (int i = 0; i < FG_D * 7; ++i) out_gx0[(int64_t)e * (FG_D * 7) + i] = R(0.0);
        for (int i = 0; i < FG_D * 6; ++i) out_gv0[(int64_t)e * (FG_D * 6) + i] = R(0.0);
#if FG_N_ACT > 0
        for (int a = 0; a < FG_N_ACT; ++a) out_gact0[(int64_t)e * FG_N_ACT + a] = R(0.0);
        for (int i = 0; i < T_ctrl * FG_N_ACT; ++i) out_gact_tgt[(int64_t)e * (T_ctrl * FG_N_ACT) + i] = R(0.0);
#endif
#if FG_N_TENDONS > 0
        for (int t = 0; t < FG_N_TENDONS; ++t) out_gten0[(int64_t)e * FG_N_TENDONS + t] = R(0.0);
#endif
#if FG_N_SITES > 0
        for (int m = 0; m < FG_N_SITES; ++m) {{
            out_grut0[(int64_t)e * FG_N_SITES + m] = R(0.0);
            out_gspin0[(int64_t)e * FG_N_SITES + m] = R(0.0);
            out_gangle0[(int64_t)e * FG_N_SITES + m] = R(0.0);
            out_gplay0[(int64_t)e * FG_N_SITES + m] = R(0.0);
        }}
        for (int i = 0; i < FG_N_SITES * 3; ++i) out_gmem0[(int64_t)e * (FG_N_SITES * 3) + i] = R(0.0);
#endif
        for (int k = 0; k < 4; ++k) out_gparams[(int64_t)e * 4 + k] = R(0.0);
        return;
    }}

    const int64_t state_slice = (int64_t)FG_STATE_SZ * S;
    const int64_t schur_slice = (int64_t)FG_SCHUR_TRI * S;
    const int64_t beam_f_slice = (int64_t)FG_BEAM_F_SZ * S;

    const real_t raw_e = diff_params[(int64_t)e * 4 + DP_BEAM_E];
    const real_t raw_m = diff_params[(int64_t)e * 4 + DP_BODY_MASS];
    const real_t raw_mu = diff_params[(int64_t)e * 4 + DP_CONTACT_MU];
    const real_t raw_kp = diff_params[(int64_t)e * 4 + DP_JOINT_KP];
    const real_t e_scale = r_max(raw_e, DP_MIN_SCALE);
    const real_t m_scale_env = r_max(raw_m, DP_MIN_SCALE);
    const real_t mu_scale_env = r_max(raw_mu, DP_MIN_SCALE);
    const real_t kp_scale_env = r_max(raw_kp, DP_MIN_SCALE);

    const real_t grav[3] = {{body_static_f[0], body_static_f[1], body_static_f[2]}};
    const real_t* body_mass_s = body_static_f + 3;
    const real_t* body_ra = body_mass_s + FG_P;
    const real_t* body_inert_loc = body_ra + FG_P;
    const real_t* body_com_loc = body_inert_loc + FG_P * 9;

    real_t* bar_cur = bar_ws_a;
    real_t* bar_prev = bar_ws_b;
    for (int i = 0; i < FG_STATE_SZ; ++i) bar_cur[(int64_t)i * S + e] = R(0.0);
#if FG_N_TENDONS > 0
    if (grad_ten_end != nullptr)
        for (int t = 0; t < FG_N_TENDONS; ++t) bar_cur[(int64_t)(FG_SO_TEN + t) * S + e] = grad_ten_end[(int64_t)e * FG_N_TENDONS + t];
#endif
#if FG_N_SITES > 0
    if (grad_rut_end != nullptr)
        for (int m = 0; m < FG_N_SITES; ++m) bar_cur[(int64_t)(FG_SO_RUT + m) * S + e] = grad_rut_end[(int64_t)e * FG_N_SITES + m];
    if (grad_mem_end != nullptr)
        for (int i = 0; i < FG_N_SITES * 3; ++i) bar_cur[(int64_t)(FG_SO_MEM + i) * S + e] = grad_mem_end[(int64_t)e * (FG_N_SITES * 3) + i];
    if (grad_spin_end != nullptr)
        for (int m = 0; m < FG_N_SITES; ++m) bar_cur[(int64_t)(FG_SO_SPIN + m) * S + e] = grad_spin_end[(int64_t)e * FG_N_SITES + m];
    if (grad_angle_end != nullptr)
        for (int m = 0; m < FG_N_SITES; ++m) bar_cur[(int64_t)(FG_SO_ANGLE + m) * S + e] = grad_angle_end[(int64_t)e * FG_N_SITES + m];
    if (grad_play_end != nullptr)
        for (int m = 0; m < FG_N_SITES; ++m) bar_cur[(int64_t)(FG_SO_PLAY + m) * S + e] = grad_play_end[(int64_t)e * FG_N_SITES + m];
#endif

    real_t g_beam_E = R(0.0), g_body_mass = R(0.0), g_contact_mu = R(0.0), g_joint_kp = R(0.0);

    for (int tc = T_ctrl - 1; tc >= 0; --tc) {{
        const int64_t base_tc = (int64_t)e * T_ctrl + tc;
        if (grad_x_traj != nullptr)
            for (int i = 0; i < FG_D * 7; ++i) bar_cur[(int64_t)(FG_SO_X + i) * S + e] += grad_x_traj[base_tc * (FG_D * 7) + i];
        if (grad_v_traj != nullptr)
            for (int i = 0; i < FG_D * 6; ++i) bar_cur[(int64_t)(FG_SO_V + i) * S + e] += grad_v_traj[base_tc * (FG_D * 6) + i];
#if FG_N_ACT > 0
        if (grad_act_traj != nullptr)
            for (int a = 0; a < FG_N_ACT; ++a) bar_cur[(int64_t)(FG_SO_ACT + a) * S + e] += grad_act_traj[base_tc * FG_N_ACT + a];
        for (int a = 0; a < FG_N_ACT; ++a) ws_gtgt[(int64_t)a * S + e] = R(0.0);
#endif

        for (int sub = substeps - 1; sub >= 0; --sub) {{
            const int sub_idx = tc * substeps + sub;
            const real_t* st_k = tape_state + (int64_t)sub_idx * state_slice;
            const real_t* st_n = tape_state + (int64_t)(sub_idx + 1) * state_slice;
            const real_t* schur_k = tape_schur + (int64_t)sub_idx * schur_slice;
            const real_t* beam_f_k = tape_beam_f + (int64_t)sub_idx * beam_f_slice;

            auto LK = [&](int off) -> real_t {{ return st_k[(int64_t)off * S + e]; }};
            auto LN = [&](int off) -> real_t {{ return st_n[(int64_t)off * S + e]; }};
            auto xk = [&](int d, int c) -> real_t {{ return LK(FG_SO_X + d * 7 + c); }};
            auto vk = [&](int d, int c) -> real_t {{ return LK(FG_SO_V + d * 6 + c); }};
            auto vn_at = [&](int d, int c) -> real_t {{ return LN(FG_SO_V + d * 6 + c); }};
            auto BCUR = [&](int off) -> real_t {{ return bar_cur[(int64_t)off * S + e]; }};
            auto BPREV_ADD = [&](int off, real_t val) {{ bar_prev[(int64_t)off * S + e] += val; }};

            for (int i = 0; i < FG_STATE_SZ; ++i) bar_prev[(int64_t)i * S + e] = R(0.0);

            // -------------------------------------------------------------
            // Phase B1: SE(3) Integration Pullback -> bar_v_tot (in ws_rhs)
            // -------------------------------------------------------------
            for (int d = 0; d < FG_D; ++d) {{
                bool is_fixed_body = (d < FG_P) && (body_meta_i[d] != 0);
                if (is_fixed_body) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, d, c, e, S) = R(0.0);
                    continue;
                }}
                real_t bx[7], bv[6], qk[4], vnd[6];
                #pragma unroll
                for (int c = 0; c < 7; ++c) bx[c] = BCUR(FG_SO_X + d * 7 + c);
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{ bv[c] = BCUR(FG_SO_V + d * 6 + c); vnd[c] = vn_at(d, c); }}
                #pragma unroll
                for (int c = 0; c < 4; ++c) qk[c] = xk(d, 3 + c);

                #pragma unroll
                for (int c = 0; c < 3; ++c) {{
                    BPREV_ADD(FG_SO_X + d * 7 + c, bx[c]);
                    rhs_at(ws_rhs, d, c, e, S) = bv[c] + h * bx[c];
                }}
                real_t bar_qk[4] = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
                real_t bar_w[3] = {{bv[3], bv[4], bv[5]}};
                qexp_step_bwd(qk, vnd + 3, h, bx + 3, bar_qk, bar_w);
                #pragma unroll
                for (int c = 0; c < 4; ++c) BPREV_ADD(FG_SO_X + d * 7 + 3 + c, bar_qk[c]);
                #pragma unroll
                for (int c = 0; c < 3; ++c) rhs_at(ws_rhs, d, 3 + c, e, S) = bar_w[c];
            }}

            // -------------------------------------------------------------
            // Phase B2: Exact IFT Adjoint Linear Solve A * lam = bar_v_tot
            // (Uses ONLY cached Block-Thomas & Schur Cholesky factors!)
            // -------------------------------------------------------------
#if FG_N_BEAMS > 0 && FG_N_INT > 0
            // B2a: Forward Block-Thomas RHS sweep using cached L6, Q_a, Q_u
            for (int s = 0; s < FG_N_BEAMS; ++s) {{
                const int* bm = beam_meta_i + s * 7;
                int body_a = bm[0], body_b = bm[1], E_n = bm[2], node_off = bm[4], z_slot_off = bm[6];
                bool is_cant = (body_b < 0);
                int m_int = is_cant ? E_n : (E_n - 1);
                if (m_int <= 0) continue;

                int nid0 = beam_nodes_flat[node_off + 1];
                real_t r_cur[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) r_cur[c] = rhs_at(ws_rhs, nid0, c, e, S);

                for (int ii = 0; ii < m_int; ++ii) {{
                    int zslot = z_slot_off + ii;
                    int fbase = zslot * 93;
                    bool has_next = (!is_cant) || (ii < m_int - 1);

                    real_t L6[21], p_tilde[6];
                    for (int k = 0; k < 21; ++k) L6[k] = beam_f_k[(int64_t)(fbase + k) * S + e];
                    chol6_solve_vec(L6, r_cur, p_tilde);
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_p[(int64_t)(zslot * 6 + c) * S + e] = p_tilde[c];

                    // bar_v_tot[body_a] -= Q_a^T * r_cur
                    for (int c = 0; c < 6; ++c) {{
                        real_t acc = R(0.0);
                        #pragma unroll
                        for (int r = 0; r < 6; ++r) acc += beam_f_k[(int64_t)(fbase + 21 + r * 6 + c) * S + e] * r_cur[r];
                        rhs_at(ws_rhs, body_a, c, e, S) -= acc;
                    }}
                    if (has_next) {{
                        real_t qu_t_r[6];
                        for (int c = 0; c < 6; ++c) {{
                            real_t acc = R(0.0);
                            #pragma unroll
                            for (int r = 0; r < 6; ++r) acc += beam_f_k[(int64_t)(fbase + 57 + r * 6 + c) * S + e] * r_cur[r];
                            qu_t_r[c] = acc;
                        }}
                        if (ii < m_int - 1) {{
                            int nid_next = beam_nodes_flat[node_off + 2 + ii];
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) r_cur[c] = rhs_at(ws_rhs, nid_next, c, e, S) - qu_t_r[c];
                        }} else {{
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, body_b, c, e, S) -= qu_t_r[c];
                        }}
                    }}
                }}
            }}
#endif
            // B2b: Rigid Schur triangular back-solve using cached schur_k
#if FG_N_FREE > 0
#if FG_ROUTE_PAIRS
            {{
                const int* pair_bodies = body_meta_i + 4 * FG_P + FG_N_FREE;
                for (int pid = 0; pid < FG_N_PAIRS; ++pid) {{
                    int ba = pair_bodies[pid * 2 + 0], bb = pair_bodies[pid * 2 + 1];
                    real_t r12[12];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        r12[c] = rhs_at(ws_rhs, ba, c, e, S);
                        r12[6 + c] = rhs_at(ws_rhs, bb, c, e, S);
                    }}
                    chol_packed_solve_only_strided(12, schur_k + (int64_t)(pid * 78) * S + e, S, r12, 1);
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        rhs_at(ws_rhs, ba, c, e, S) = r12[c];
                        rhs_at(ws_rhs, bb, c, e, S) = r12[6 + c];
                    }}
                }}
            }}
#elif FG_USE_STACK_SCHUR
            {{
                real_t r_loc[FG_N_FREE_DOF];
                const int* free_ids = body_meta_i + 2 * FG_P;
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) r_loc[fi * 6 + c] = rhs_at(ws_rhs, p, c, e, S);
                }}
                chol_packed_solve_only_strided(FG_N_FREE_DOF, schur_k + e, S, r_loc, 1);
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = r_loc[fi * 6 + c];
                }}
            }}
#else
            {{
                const int* free_ids = body_meta_i + 2 * FG_P;
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ws_schur_r[(int64_t)(fi * 6 + c) * S + e] = rhs_at(ws_rhs, p, c, e, S);
                }}
                chol_packed_solve_only_strided(FG_N_FREE_DOF, schur_k + e, S, ws_schur_r + e, S);
                for (int fi = 0; fi < FG_N_FREE; ++fi) {{
                    int p = free_ids[fi];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = ws_schur_r[(int64_t)(fi * 6 + c) * S + e];
                }}
            }}
#endif
#endif
            for (int p = 0; p < FG_P; ++p) {{
                if (body_meta_i[p] != 0) {{
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) rhs_at(ws_rhs, p, c, e, S) = R(0.0);
                }}
            }}

            // B2c: Beam interior backward substitution -> ws_rhs now holds FULL lam[0..FG_D-1, 0..5]!
#if FG_N_BEAMS > 0 && FG_N_INT > 0
            for (int s = 0; s < FG_N_BEAMS; ++s) {{
                const int* bm = beam_meta_i + s * 7;
                int body_a = bm[0], body_b = bm[1], E_n = bm[2], node_off = bm[4], z_slot_off = bm[6];
                bool is_cant = (body_b < 0);
                int m_int = is_cant ? E_n : (E_n - 1);
                if (m_int <= 0) continue;
                real_t la[6], l_next[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{
                    la[c] = rhs_at(ws_rhs, body_a, c, e, S);
                    l_next[c] = is_cant ? R(0.0) : rhs_at(ws_rhs, body_b, c, e, S);
                }}
                for (int ii = m_int - 1; ii >= 0; --ii) {{
                    int nid = beam_nodes_flat[node_off + 1 + ii];
                    int zslot = z_slot_off + ii;
                    int fbase = zslot * 93;
                    bool has_next = (!is_cant) || (ii < m_int - 1);
                    real_t li[6];
                    for (int r = 0; r < 6; ++r) {{
                        real_t val = ws_p[(int64_t)(zslot * 6 + r) * S + e];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) val -= beam_f_k[(int64_t)(fbase + 21 + r * 6 + c) * S + e] * la[c];
                        if (has_next) {{
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) val -= beam_f_k[(int64_t)(fbase + 57 + r * 6 + c) * S + e] * l_next[c];
                        }}
                        li[r] = val;
                    }}
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{ rhs_at(ws_rhs, nid, c, e, S) = li[c]; l_next[c] = li[c]; }}
                }}
            }}
#endif
            auto lam_at = [&](int d, int c) -> real_t {{ return rhs_at(ws_rhs, d, c, e, S); }};

            // -------------------------------------------------------------
            // Phase B3: Rigid Body Inertia & Mass Scale VJP
            // -------------------------------------------------------------
            for (int p = 0; p < FG_P; ++p) {{
                if (body_meta_i[p] != 0) continue;
                real_t lp[6], vnp[6], vg[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{
                    lp[c] = lam_at(p, c);
                    vnp[c] = vn_at(p, c);
                    vg[c] = vk(p, c) + ((c < 3) ? (h * grav[c]) : R(0.0));
                }}
                real_t ra_p = body_ra[p], ray = R(1.0) + h * ra_p;
#if FG_WORLD_FIXED_INERTIA
                for (int r = 0; r < 6; ++r) {{
                    real_t mv_b = R(0.0), m_diff = R(0.0);
                    for (int c = 0; c < 6; ++c) {{
                        real_t mb = base_body_mass[(p * 6 + r) * 6 + c];
                        mv_b += mb * lp[c];
                        m_diff += mb * (vg[c] - ray * vnp[c]);
                    }}
                    BPREV_ADD(FG_SO_V + p * 6 + r, m_scale_env * mv_b);
                    g_body_mass += lp[r] * m_diff;
                }}
#else
                {{
                    real_t qp[4] = {{xk(p, 3), xk(p, 4), xk(p, 5), xk(p, 6)}};
                    real_t wp[3] = {{vg[3], vg[4], vg[5]}};
                    real_t Rb[9]; qto_mat(qp, Rb);
                    real_t m0 = body_mass_s[p], m_eff = m0 * m_scale_env;
                    const real_t* Il = body_inert_loc + p * 9;
                    real_t tmp[9], Iw1[9];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            tmp[r*3+c] = Rb[r*3+0]*Il[0*3+c] + Rb[r*3+1]*Il[1*3+c] + Rb[r*3+2]*Il[2*3+c];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            Iw1[r*3+c] = tmp[r*3+0]*Rb[c*3+0] + tmp[r*3+1]*Rb[c*3+1] + tmp[r*3+2]*Rb[c*3+2];
                    real_t pm1[36];
                    #pragma unroll
                    for (int i = 0; i < 36; ++i) pm1[i] = R(0.0);
                    pm1[0*6+0] = m0; pm1[1*6+1] = m0; pm1[2*6+2] = m0;
                    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) pm1[(3+r)*6+(3+c)] = Iw1[r*3+c];
                    real_t Iww1[3] = {{
                        Iw1[0]*wp[0] + Iw1[1]*wp[1] + Iw1[2]*wp[2],
                        Iw1[3]*wp[0] + Iw1[4]*wp[1] + Iw1[5]*wp[2],
                        Iw1[6]*wp[0] + Iw1[7]*wp[1] + Iw1[8]*wp[2]
                    }};
                    real_t gyro1[3]; cross3(wp, Iww1, gyro1);
                    real_t u_p[6];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) u_p[c] = vg[c] - ray * vnp[c];

                    real_t bar_qp[4] = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
                    real_t bar_wp[3] = {{R(0.0), R(0.0), R(0.0)}};
                    real_t bar_Iw[9] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};

#if FG_HAS_BODY_COM
                    const real_t* cl = body_com_loc + p * 3;
                    if (cl[0]*cl[0] + cl[1]*cl[1] + cl[2]*cl[2] > R(1e-24)) {{
                        real_t cw[3]; qrot(qp, cl, cw);
                        real_t cx = cw[0], cy = cw[1], cz = cw[2];
                        pm1[0*6+4] =  m0 * cz; pm1[0*6+5] = -m0 * cy;
                        pm1[1*6+3] = -m0 * cz; pm1[1*6+5] =  m0 * cx;
                        pm1[2*6+3] =  m0 * cy; pm1[2*6+4] = -m0 * cx;
                        pm1[3*6+1] = -m0 * cz; pm1[3*6+2] =  m0 * cy;
                        pm1[4*6+0] =  m0 * cz; pm1[4*6+2] = -m0 * cx;
                        pm1[5*6+0] = -m0 * cy; pm1[5*6+1] =  m0 * cx;
                        real_t c2 = cx*cx + cy*cy + cz*cz;
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                pm1[(3+r)*6+(3+c)] += m0 * (((r == c) ? c2 : R(0.0)) - cw[r] * cw[c]);
                        real_t cc[3], wcc[3], cwcc[3];
                        cross3(wp, cw, cc); cross3(wp, cc, wcc); cross3(cw, wcc, cwcc);
                        for (int c = 0; c < 3; ++c) {{
                            g_body_mass += lp[c] * (-h * m0 * wcc[c]);
                            gyro1[c] += m0 * cwcc[c];
                        }}
                        // Pull back COM terms wrt cw and wp
                        real_t bar_cw[3] = {{R(0.0), R(0.0), R(0.0)}};
                        real_t bar_wcc[3] = {{-h * m_eff * lp[0], -h * m_eff * lp[1], -h * m_eff * lp[2]}};
                        real_t bar_cwcc[3] = {{-h * m_eff * lp[3], -h * m_eff * lp[4], -h * m_eff * lp[5]}};
                        cross3_bwd(cw, wcc, bar_cwcc, bar_cw, bar_wcc);
                        real_t bar_cc[3] = {{R(0.0), R(0.0), R(0.0)}};
                        cross3_bwd(wp, cc, bar_wcc, bar_wp, bar_cc);
                        cross3_bwd(wp, cw, bar_cc, bar_wp, bar_cw);
                        // Off-diag & Steiner: lp_lin . (-m_eff * S(cw) * u_ang) + lp_ang . (m_eff * S(cw) * u_lin) + m_eff * (lp_ang.u_ang * c^2 - (lp_ang.cw)(u_ang.cw))
                        real_t bar_c_off[3] = {{R(0.0), R(0.0), R(0.0)}}, dummy_u[3] = {{R(0.0), R(0.0), R(0.0)}};
                        real_t n_m_lpl[3] = {{-m_eff*lp[0], -m_eff*lp[1], -m_eff*lp[2]}};
                        real_t p_m_lpa[3] = {{ m_eff*lp[3],  m_eff*lp[4],  m_eff*lp[5]}};
                        cross3_bwd(cw, u_p + 3, n_m_lpl, bar_c_off, dummy_u);
                        cross3_bwd(cw, u_p + 0, p_m_lpa, bar_c_off, dummy_u);
                        real_t lu = dot3(lp + 3, u_p + 3), lc_d = dot3(lp + 3, cw), uc_d = dot3(u_p + 3, cw);
                        for (int c = 0; c < 3; ++c) {{
                            bar_cw[c] += bar_c_off[c] + m_eff * (R(2.0) * lu * cw[c] - uc_d * lp[3 + c] - lc_d * u_p[3 + c]);
                        }}
                        qrot_bwd(qp, cl, bar_cw, bar_qp, dummy_u);
                    }}
#endif
                    // g_body_mass & bar_v_k from pm1 * u_p and -h * gyro1
                    for (int r = 0; r < 6; ++r) {{
                        real_t mv_b = R(0.0), mu_b = R(0.0);
                        for (int c = 0; c < 6; ++c) {{ mv_b += pm1[r*6+c] * lp[c]; mu_b += pm1[r*6+c] * u_p[c]; }}
                        BPREV_ADD(FG_SO_V + p * 6 + r, m_scale_env * mv_b);
                        g_body_mass += lp[r] * mu_b;
                    }}
                    g_body_mass += -h * (lp[3]*gyro1[0] + lp[4]*gyro1[1] + lp[5]*gyro1[2]);

                    // Pull back -h * lp_ang . (wp x (Iw wp)) + lp_ang . (Iw u_ang)
                    real_t Iww[3] = {{m_scale_env*Iww1[0], m_scale_env*Iww1[1], m_scale_env*Iww1[2]}};
                    real_t bar_gyro[3] = {{-h*lp[3], -h*lp[4], -h*lp[5]}};
                    real_t bar_Iww[3] = {{R(0.0), R(0.0), R(0.0)}};
                    cross3_bwd(wp, Iww, bar_gyro, bar_wp, bar_Iww);
                    for (int r = 0; r < 3; ++r) {{
                        for (int c = 0; c < 3; ++c) {{
                            bar_wp[c] += (m_scale_env * Iw1[r*3+c]) * bar_Iww[r];
                            bar_Iw[r*3+c] += bar_Iww[r] * wp[c] + lp[3 + r] * u_p[3 + c];
                        }}
                    }}
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) BPREV_ADD(FG_SO_V + p * 6 + 3 + c, bar_wp[c]);
                    // Iw = R_b * (m_scale_env * I_loc) * R_b^T => bar_Rb = (bar_Iw + bar_Iw^T) * Rb * (m_scale_env * I_loc)
                    real_t bar_Rb[9];
                    for (int i = 0; i < 3; ++i) {{
                        for (int j = 0; j < 3; ++j) {{
                            real_t acc = R(0.0);
                            for (int a = 0; a < 3; ++a) {{
                                real_t sym_ia = bar_Iw[i*3+a] + bar_Iw[a*3+i];
                                acc += sym_ia * (m_scale_env * tmp[a*3+j]);
                            }}
                            bar_Rb[i*3+j] = acc;
                        }}
                    }}
                    qto_mat_bwd(qp, bar_Rb, bar_qp);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) BPREV_ADD(FG_SO_X + p * 7 + 3 + c, bar_qp[c]);
                }}
#endif
            }}

            // -------------------------------------------------------------
            // Phase B4: Corotational Beam Elements Exact Analytical VJP
            // -------------------------------------------------------------
#if FG_N_BEAMS > 0
            for (int s = 0; s < FG_N_BEAMS; ++s) {{
                const int* bm = beam_meta_i + s * 7;
                int body_b = bm[1], E_n = bm[2], elem_off = bm[3], node_off = bm[4];
                bool is_cant = (body_b < 0);
                const real_t* ca = beam_static_f + s * 17;
                const real_t* cb = ca + 7;
                real_t bm_ra = ca[15], bm_rb = ca[16];

                for (int ei = 0; ei < E_n; ++ei) {{
                    int na = beam_nodes_flat[node_off + ei];
                    int nb = beam_nodes_flat[node_off + ei + 1];
                    real_t xa[7], xb[7], va[6], vb[6], vna[6], vnb[6], la[6], lb[6];
                    #pragma unroll
                    for (int c = 0; c < 7; ++c) {{ xa[c] = xk(na, c); xb[c] = xk(nb, c); }}
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        va[c] = vk(na, c); vb[c] = vk(nb, c);
                        vna[c] = vn_at(na, c); vnb[c] = vn_at(nb, c);
                        la[c] = lam_at(na, c); lb[c] = lam_at(nb, c);
                    }}
                    const real_t* ef = elem_static_f + (elem_off + ei) * 91;
                    real_t bxa[7] = {{R(0.0)}}, bxb[7] = {{R(0.0)}}, bva[6] = {{R(0.0)}}, bvb[6] = {{R(0.0)}};
                    beam_elem_eval_26_bwd(
                        xa, xb, va, vb, vna, vnb, la, lb, grav,
                        ca, (ei == 0), cb, (!is_cant && ei == E_n - 1),
                        ef[0], ef + 1, ef + 13, ef + 39, ef + 65, h,
                        e_scale, bm_ra, bm_rb,
                        bxa, bxb, bva, bvb, g_beam_E
                    );
                    #pragma unroll
                    for (int c = 0; c < 7; ++c) {{
                        BPREV_ADD(FG_SO_X + na * 7 + c, bxa[c]);
                        BPREV_ADD(FG_SO_X + nb * 7 + c, bxb[c]);
                    }}
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        BPREV_ADD(FG_SO_V + na * 6 + c, bva[c]);
                        BPREV_ADD(FG_SO_V + nb * 6 + c, bvb[c]);
                    }}
                }}
            }}
#endif

            // -------------------------------------------------------------
            // Phase B5: Optional CondensedBundleRom VJP
            // -------------------------------------------------------------
#if FG_N_ROM > 0
            for (int rb_i = 0; rb_i < FG_N_ROM; ++rb_i) {{
                const int* rmi = rom_meta_i + rb_i * 6;
                int ba = rmi[0], bb = rmi[1];
                bool cubic_nl = (rmi[2] != 0);
                const real_t* rmf = rom_static_f + rb_i * 308;
                real_t rest_len = rmf[0], ra = rmf[1], rb = rmf[2], nl_alpha = rmf[3];
                const real_t* u_rest = rmf + 8;
                const real_t* K12 = rmf + 20;
                const real_t* M12 = rmf + 164;

                real_t pa[3] = {{xk(ba,0), xk(ba,1), xk(ba,2)}}, pb[3] = {{xk(bb,0), xk(bb,1), xk(bb,2)}};
                real_t qa[4] = {{xk(ba,3), xk(ba,4), xk(ba,5), xk(ba,6)}}, qb[4] = {{xk(bb,3), xk(bb,4), xk(bb,5), xk(bb,6)}};
                real_t center[3], r_mid[4], inv_r[4], Rm[9];
                midpoint_frame(pa, pb, qa, qb, rest_len, center, r_mid);
                qconj(r_mid, inv_r); qto_mat(r_mid, Rm);
                real_t dpa[3] = {{pa[0]-center[0], pa[1]-center[1], pa[2]-center[2]}};
                real_t dpb[3] = {{pb[0]-center[0], pb[1]-center[1], pb[2]-center[2]}};
                real_t qra[4], qrb[4], du[12];
                qmul(inv_r, qa, qra); qmul(inv_r, qb, qrb);
                qrot(inv_r, dpa, du + 0); qlog(qra, du + 3);
                qrot(inv_r, dpb, du + 6); qlog(qrb, du + 9);
                for (int k = 0; k < 12; ++k) du[k] -= u_rest[k];
                real_t nl_base = R(1.0);
                if (cubic_nl) {{
                    real_t dx0 = du[6]-du[0], dx1 = du[7]-du[1], dx2 = du[8]-du[2];
                    nl_base = R(1.0) + nl_alpha * (dx0*dx0 + dx1*dx1 + dx2*dx2);
                }}
                real_t nl_fac = nl_base * e_scale;
                real_t vc_k[12] = {{
                    vk(ba,0)+h*grav[0], vk(ba,1)+h*grav[1], vk(ba,2)+h*grav[2], vk(ba,3), vk(ba,4), vk(ba,5),
                    vk(bb,0)+h*grav[0], vk(bb,1)+h*grav[1], vk(bb,2)+h*grav[2], vk(bb,3), vk(bb,4), vk(bb,5)
                }};
                real_t vc_n[12] = {{
                    vn_at(ba,0), vn_at(ba,1), vn_at(ba,2), vn_at(ba,3), vn_at(ba,4), vn_at(ba,5),
                    vn_at(bb,0), vn_at(bb,1), vn_at(bb,2), vn_at(bb,3), vn_at(bb,4), vn_at(bb,5)
                }};
                real_t lc[12] = {{
                    lam_at(ba,0), lam_at(ba,1), lam_at(ba,2), lam_at(ba,3), lam_at(ba,4), lam_at(ba,5),
                    lam_at(bb,0), lam_at(bb,1), lam_at(bb,2), lam_at(bb,3), lam_at(bb,4), lam_at(bb,5)
                }};
                real_t vlk[12], vln[12], ll[12];
                for (int sl = 0; sl < 4; ++sl) for (int i = 0; i < 3; ++i) {{
                    vlk[sl*3+i] = Rm[0*3+i]*vc_k[sl*3+0] + Rm[1*3+i]*vc_k[sl*3+1] + Rm[2*3+i]*vc_k[sl*3+2];
                    vln[sl*3+i] = Rm[0*3+i]*vc_n[sl*3+0] + Rm[1*3+i]*vc_n[sl*3+1] + Rm[2*3+i]*vc_n[sl*3+2];
                    ll[sl*3+i]  = Rm[0*3+i]*lc[sl*3+0]   + Rm[1*3+i]*lc[sl*3+1]   + Rm[2*3+i]*lc[sl*3+2];
                }}
                real_t cM = R(1.0) + h * ra, cKb = h * rb + h * h, cK = cKb * nl_fac;
                real_t f_eff[12], bar_du[12], bar_vln[12], bar_vlk[12];
                real_t bar_nl_fac = R(0.0);
                for (int r = 0; r < 12; ++r) {{
                    real_t mvk = R(0.0), ku = R(0.0), mvn = R(0.0), kvn = R(0.0), mll = R(0.0), kll = R(0.0);
                    for (int c = 0; c < 12; ++c) {{
                        mvk += M12[r*12+c]*vlk[c]; ku += K12[r*12+c]*du[c];
                        mvn += M12[r*12+c]*vln[c]; kvn += K12[r*12+c]*vln[c];
                        mll += M12[r*12+c]*ll[c];  kll += K12[r*12+c]*ll[c];
                    }}
                    f_eff[r] = mvk - h * nl_fac * ku - (cM * mvn + cK * kvn);
                    bar_nl_fac += ll[r] * (-h * ku - cKb * kvn);
                    bar_du[r] = -h * nl_fac * kll;
                    bar_vln[r] = -(cM * mll + cK * kll);
                    bar_vlk[r] = mll;
                }}
                g_beam_E += bar_nl_fac * nl_base;
                if (cubic_nl) {{
                    real_t bar_nlb = bar_nl_fac * e_scale;
                    for (int c = 0; c < 3; ++c) {{
                        real_t g_dx = R(2.0) * nl_alpha * bar_nlb * (du[6+c] - du[c]);
                        bar_du[6 + c] += g_dx; bar_du[c] -= g_dx;
                    }}
                }}
                real_t bar_Rm[9] = {{R(0.0)}};
                for (int sl = 0; sl < 4; ++sl) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
                    bar_Rm[i*3+j] += lc[sl*3+i]*f_eff[sl*3+j] + vc_n[sl*3+i]*bar_vln[sl*3+j] + vc_k[sl*3+i]*bar_vlk[sl*3+j];
                for (int i = 0; i < 3; ++i) {{
                    BPREV_ADD(FG_SO_V + ba*6 + i,     Rm[i*3+0]*bar_vlk[0] + Rm[i*3+1]*bar_vlk[1] + Rm[i*3+2]*bar_vlk[2]);
                    BPREV_ADD(FG_SO_V + ba*6 + 3 + i, Rm[i*3+0]*bar_vlk[3] + Rm[i*3+1]*bar_vlk[4] + Rm[i*3+2]*bar_vlk[5]);
                    BPREV_ADD(FG_SO_V + bb*6 + i,     Rm[i*3+0]*bar_vlk[6] + Rm[i*3+1]*bar_vlk[7] + Rm[i*3+2]*bar_vlk[8]);
                    BPREV_ADD(FG_SO_V + bb*6 + 3 + i, Rm[i*3+0]*bar_vlk[9] + Rm[i*3+1]*bar_vlk[10]+ Rm[i*3+2]*bar_vlk[11]);
                }}
                real_t bar_inv_r[4] = {{R(0.0)}}, bar_dpa[3] = {{R(0.0)}}, bar_dpb[3] = {{R(0.0)}};
                real_t bar_qra[4] = {{R(0.0)}}, bar_qrb[4] = {{R(0.0)}};
                qrot_bwd(inv_r, dpa, bar_du + 0, bar_inv_r, bar_dpa);
                qlog_bwd(qra, bar_du + 3, bar_qra);
                qrot_bwd(inv_r, dpb, bar_du + 6, bar_inv_r, bar_dpb);
                qlog_bwd(qrb, bar_du + 9, bar_qrb);
                real_t bar_qa[4] = {{R(0.0)}}, bar_qb[4] = {{R(0.0)}};
                qmul_bwd(inv_r, qa, bar_qra, bar_inv_r, bar_qa);
                qmul_bwd(inv_r, qb, bar_qrb, bar_inv_r, bar_qb);
                real_t bar_r_mid[4] = {{-bar_inv_r[0], -bar_inv_r[1], -bar_inv_r[2], bar_inv_r[3]}};
                qto_mat_bwd(r_mid, bar_Rm, bar_r_mid);
                real_t bar_pa[3] = {{bar_dpa[0], bar_dpa[1], bar_dpa[2]}};
                real_t bar_pb[3] = {{bar_dpb[0], bar_dpb[1], bar_dpb[2]}};
                real_t bar_cen[3] = {{-(bar_dpa[0]+bar_dpb[0]), -(bar_dpa[1]+bar_dpb[1]), -(bar_dpa[2]+bar_dpb[2])}};
                midpoint_frame_bwd(pa, pb, qa, qb, rest_len, bar_cen, bar_r_mid, bar_pa, bar_pb, bar_qa, bar_qb);
                for (int c = 0; c < 3; ++c) {{ BPREV_ADD(FG_SO_X+ba*7+c, bar_pa[c]); BPREV_ADD(FG_SO_X+bb*7+c, bar_pb[c]); }}
                for (int c = 0; c < 4; ++c) {{ BPREV_ADD(FG_SO_X+ba*7+3+c, bar_qa[c]); BPREV_ADD(FG_SO_X+bb*7+3+c, bar_qb[c]); }}
            }}
#endif

            // -------------------------------------------------------------
            // Phase B6: Beam Interior Node SDF Contact & C2 Self-Contact VJP
            // -------------------------------------------------------------
#if FG_N_INT > 0 && FG_HAS_BEAM_CONTACT
            for (int s = 0; s < FG_N_BEAMS; ++s) {{
                const int* bm = beam_meta_i + s * 7;
                if (bm[5] == 0) continue;
                int body_b = bm[1], E_n = bm[2], node_off = bm[4];
                int n_int_b = (body_b < 0) ? E_n : (E_n - 1);
                real_t r_node = beam_static_f[s * 17 + 14];
                for (int j = 0; j < n_int_b; ++j) {{
                    int nid = beam_nodes_flat[node_off + 1 + j];
                    real_t px = xk(nid, 0), py = xk(nid, 1), pz = xk(nid, 2);
                    SdfHit q = sdf_world_query(px, py, pz, sdf_buf);
                    real_t pen = r_node - q.phi;
                    if (pen <= R(0.0)) continue;
                    int mid = q.mat_id;
                    if (mid < 0) mid = 0;
                    if (mid >= FG_N_MATS) mid = FG_N_MATS - 1;
                    const real_t* mp = mat_table_f + mid * 9;
                    real_t kw = mp[7] * R(0.20), cw = R(4.0);
                    real_t vel[3] = {{vk(nid, 0), vk(nid, 1), vk(nid, 2)}};
                    real_t vn = dot3(vel, q.normal);
                    real_t fn = kw * pen - cw * vn;
                    if (fn <= R(0.0)) continue;

                    real_t lam_n[3] = {{lam_at(nid, 0), lam_at(nid, 1), lam_at(nid, 2)}};
                    real_t vn_nxt[3] = {{vn_at(nid, 0), vn_at(nid, 1), vn_at(nid, 2)}};
                    real_t vt[3] = {{vel[0]-vn*q.normal[0], vel[1]-vn*q.normal[1], vel[2]-vn*q.normal[2]}};
                    real_t vtn = norm3(vt);
                    const real_t vreg = R(0.015);
                    real_t muw = R(0.25) * mp[6];
                    real_t th = r_tanh(vtn / vreg);
                    real_t inv_vt = (vtn > EPS_SAFE) ? (th / vtn) : (R(1.0) / vreg);
                    real_t sech2 = r_max(R(1.0) - th * th, R(0.0));
                    real_t cte = (muw * fn / vreg) * sech2;

                    real_t ln = dot3(lam_n, q.normal), un = dot3(vn_nxt, q.normal);
                    real_t lt[3] = {{lam_n[0]-ln*q.normal[0], lam_n[1]-ln*q.normal[1], lam_n[2]-ln*q.normal[2]}};
                    real_t unt[3] = {{vn_nxt[0]-un*q.normal[0], vn_nxt[1]-un*q.normal[1], vn_nxt[2]-un*q.normal[2]}};

                    real_t bar_fn = h * ln - h * muw * inv_vt * dot3(lam_n, vt);
                    real_t bar_inv_vt = -h * muw * fn * dot3(lam_n, vt);
                    real_t bar_vt[3] = {{-h*muw*fn*inv_vt*lam_n[0], -h*muw*fn*inv_vt*lam_n[1], -h*muw*fn*inv_vt*lam_n[2]}};
                    real_t bar_q_n[3] = {{h*fn*lam_n[0], h*fn*lam_n[1], h*fn*lam_n[2]}};
                    real_t bar_vn = R(0.0);

                    if (FG_IMPLICIT_CONTACT) {{
                        real_t d_lt_v = dot3(lt, vt) - dot3(lt, unt);
                        real_t bar_cte = h * d_lt_v;
                        bar_fn += bar_cte * (muw / vreg) * sech2;
                        real_t bar_th_imp = bar_cte * (muw * fn / vreg) * (R(-2.0) * th);
                        bar_vn += h * cw * ln;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) bar_vt[c] += h * cte * lam_n[c];
                        // Exact n-deriv of h*cw*ln*(vn-un) - h^2*kw*ln*un + h*cte*(lam_n.vt - lam_n.vn_nxt + ln*un)
                        real_t c_lam_n = h * cw * (vn - un) - h * h * kw * un + h * cte * un;
                        real_t c_vn_n  = -(h * cw + h * h * kw) * ln + h * cte * ln;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) bar_q_n[c] += c_lam_n * lam_n[c] + c_vn_n * vn_nxt[c];
                        if (vtn > EPS_SAFE) {{
                            real_t bar_vtn_i = bar_th_imp * (sech2 / vreg);
                            #pragma unroll
                            for (int c = 0; c < 3; ++c) bar_vt[c] += bar_vtn_i * (vt[c] / vtn);
                        }}
                    }}
                    if (vtn > EPS_SAFE) {{
                        real_t d_inv_dv = (sech2 / vreg * vtn - th) / (vtn * vtn);
                        real_t bv = bar_inv_vt * d_inv_dv;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) bar_vt[c] += bv * (vt[c] / vtn);
                    }}
                    bar_vn -= dot3(bar_vt, q.normal);
                    real_t bar_vel[3] = {{bar_vt[0], bar_vt[1], bar_vt[2]}};
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) bar_q_n[c] -= vn * bar_vt[c];

                    real_t bar_pen = bar_fn * kw;
                    bar_vn += -bar_fn * cw;
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {{
                        bar_vel[c] += bar_vn * q.normal[c];
                        bar_q_n[c] += bar_vn * vel[c];
                        BPREV_ADD(FG_SO_V + nid * 6 + c, bar_vel[c]);
                    }}
                    real_t bar_p[3] = {{R(0.0), R(0.0), R(0.0)}};
                    sdf_world_query_bwd(px, py, pz, sdf_buf, -bar_pen, bar_q_n, bar_p);
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) BPREV_ADD(FG_SO_X + nid * 7 + c, bar_p[c]);
                }}
            }}
#endif
#if FG_N_INT >= 2 && FG_ENABLE_SELF_CONTACT && (FG_N_BEAMS > 1)
            {{
                const real_t delta = R(0.002), k1 = R(15.0) / delta;
                for (int i = 0; i < FG_N_INT; ++i) {{
                    int bi = int_beam_owner[i];
                    real_t ri = int_node_radii[i];
                    real_t pi[3] = {{xk(FG_P + i, 0), xk(FG_P + i, 1), xk(FG_P + i, 2)}};
                    for (int j = i + 1; j < FG_N_INT; ++j) {{
                        if (int_beam_owner[j] == bi) continue;
                        real_t two_h = ri + int_node_radii[j], cutoff = two_h + delta;
                        real_t diff[3] = {{pi[0]-xk(FG_P+j,0), pi[1]-xk(FG_P+j,1), pi[2]-xk(FG_P+j,2)}};
                        real_t d2 = diff[0]*diff[0] + diff[1]*diff[1] + diff[2]*diff[2];
                        if (d2 >= cutoff * cutoff) continue;
                        real_t d_raw = r_sqrt(d2), d = r_max(d_raw, R(1e-9));
                        real_t n[3] = {{diff[0]/d, diff[1]/d, diff[2]/d}};
                        real_t inner = r_max(two_h - delta, R(1e-6)), gap = two_h - d;
                        real_t f_mag, k_rad, df_dg, dk_dg;
                        if (d <= inner) {{
                            f_mag = sc_stiffness * gap; k_rad = sc_stiffness;
                            df_dg = sc_stiffness; dk_dg = R(0.0);
                        }} else {{
                            real_t z = r_clamp(k1 * gap, R(-40.0), R(40.0));
                            real_t softp = ((z > R(20.0)) ? z : r_log1p(r_exp(z))) / k1;
                            real_t sig = R(1.0) / (R(1.0) + r_exp(-z));
                            real_t s1s = sig * (R(1.0) - sig);
                            f_mag = sc_stiffness * softp * sig;
                            k_rad = sc_stiffness * (sig * sig + k1 * softp * s1s);
                            df_dg = k_rad;
                            dk_dg = sc_stiffness * k1 * (R(3.0) * sig * s1s + k1 * softp * s1s * (R(1.0) - R(2.0) * sig));
                        }}
                        real_t li[3] = {{lam_at(FG_P+i,0), lam_at(FG_P+i,1), lam_at(FG_P+i,2)}};
                        real_t lj[3] = {{lam_at(FG_P+j,0), lam_at(FG_P+j,1), lam_at(FG_P+j,2)}};
                        real_t vi_n[3] = {{vn_at(FG_P+i,0), vn_at(FG_P+i,1), vn_at(FG_P+i,2)}};
                        real_t vj_n[3] = {{vn_at(FG_P+j,0), vn_at(FG_P+j,1), vn_at(FG_P+j,2)}};
                        real_t lin = dot3(li, n), ljn = dot3(lj, n), vin = dot3(vi_n, n), vjn = dot3(vj_n, n);
                        real_t bar_fmag = h * (lin - ljn);
                        real_t bar_krad = -(h * h) * (lin * vin + ljn * vjn);
                        real_t bar_d = -(bar_fmag * df_dg + bar_krad * dk_dg);
                        real_t bar_n[3];
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {{
                            bar_n[c] = h * f_mag * (li[c] - lj[c])
                                     - (h * h * k_rad) * (vin * li[c] + lin * vi_n[c] + vjn * lj[c] + ljn * vj_n[c]);
                        }}
                        real_t bar_diff[3] = {{R(0.0), R(0.0), R(0.0)}};
                        if (d_raw > R(1e-9)) {{
                            unit3_bwd(diff, n, bar_n, bar_diff);
                            #pragma unroll
                            for (int c = 0; c < 3; ++c) bar_diff[c] += bar_d * n[c];
                        }}
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {{
                            BPREV_ADD(FG_SO_X + (FG_P+i)*7 + c,  bar_diff[c]);
                            BPREV_ADD(FG_SO_X + (FG_P+j)*7 + c, -bar_diff[c]);
                        }}
                    }}
                }}
            }}
#endif

            // -------------------------------------------------------------
            // Phase B7: Dynamic Body-Body Collision VJP
            // -------------------------------------------------------------
#if FG_ENABLE_BODY_COL && FG_N_BC_PAIRS > 0
            {{
                real_t k_bc = r_max(bc_k, R(0.0)), c_bc = r_max(bc_c, R(0.0)), mu_bc = r_max(bc_mu, R(0.0));
                const real_t v_reg_bc = R(0.015);
                for (int bc = 0; bc < FG_N_BC_PAIRS; ++bc) {{
                    int bi = bc_pairs_i[bc * 2 + 0], bj = bc_pairs_i[bc * 2 + 1];
                    real_t ri = bc_radii_f[bc * 2 + 0], rj = bc_radii_f[bc * 2 + 1];
                    real_t diff[3] = {{xk(bi,0)-xk(bj,0), xk(bi,1)-xk(bj,1), xk(bi,2)-xk(bj,2)}};
                    real_t dist = norm3(diff), pen = (ri + rj) - dist;
                    if (pen <= R(0.0) || dist < R(1e-12)) continue;
                    real_t n[3] = {{diff[0]/dist, diff[1]/dist, diff[2]/dist}};
                    real_t arm_i[3] = {{-ri*n[0], -ri*n[1], -ri*n[2]}}, arm_j[3] = {{rj*n[0], rj*n[1], rj*n[2]}};
                    real_t vi[6], vj[6], vni[6], vnj[6], li[6], lj[6];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {{
                        vi[c] = vk(bi, c); vj[c] = vk(bj, c);
                        vni[c] = vn_at(bi, c); vnj[c] = vn_at(bj, c);
                        li[c] = (body_meta_i[bi] == 0) ? lam_at(bi, c) : R(0.0);
                        lj[c] = (body_meta_i[bj] == 0) ? lam_at(bj, c) : R(0.0);
                    }}
                    real_t wi_a[3], wj_a[3]; cross3(vi+3, arm_i, wi_a); cross3(vj+3, arm_j, wj_a);
                    real_t v_rel[3] = {{(vi[0]+wi_a[0])-(vj[0]+wj_a[0]), (vi[1]+wi_a[1])-(vj[1]+wj_a[1]), (vi[2]+wi_a[2])-(vj[2]+wj_a[2])}};
                    real_t vn = dot3(v_rel, n);
                    real_t fn_val = k_bc * pen - c_bc * vn;
                    if (fn_val <= R(0.0)) continue;
                    real_t vt[3] = {{v_rel[0]-vn*n[0], v_rel[1]-vn*n[1], v_rel[2]-vn*n[2]}};
                    real_t vt_mag = norm3(vt);
                    real_t th = r_tanh(vt_mag / v_reg_bc);
                    real_t sech2 = r_max(R(1.0) - th * th, R(0.0));
                    real_t inv_vt = (vt_mag > R(1e-9)) ? (th / vt_mag) : (R(1.0) / v_reg_bc);
                    real_t ct = (mu_bc * fn_val / v_reg_bc) * sech2;
                    real_t w_n = k_bc * h * h + c_bc * h, w_t = ct * h;

                    // Site-frame twists: s(u, arm) = u_lin + u_ang x arm
                    auto site_tw = [](const real_t u[6], const real_t arm[3], real_t out[3]) {{
                        real_t cr[3]; cross3(u + 3, arm, cr);
                        out[0] = u[0] + cr[0]; out[1] = u[1] + cr[1]; out[2] = u[2] + cr[2];
                    }};
                    real_t li_s[3], lj_s[3], dvi_s[3], dvj_s[3];
                    real_t vi_s[3], vj_s[3], vni_s[3], vnj_s[3];
                    site_tw(li, arm_i, li_s); site_tw(lj, arm_j, lj_s);
                    site_tw(vi, arm_i, vi_s); site_tw(vj, arm_j, vj_s);
                    site_tw(vni, arm_i, vni_s); site_tw(vnj, arm_j, vnj_s);
                    for (int c = 0; c < 3; ++c) {{ dvi_s[c] = vi_s[c] - vni_s[c]; dvj_s[c] = vj_s[c] - vnj_s[c]; }}

                    real_t l_diff[3] = {{li_s[0]-lj_s[0], li_s[1]-lj_s[1], li_s[2]-lj_s[2]}};
                    real_t f_tot[3] = {{
                        fn_val*n[0] - mu_bc*fn_val*inv_vt*vt[0],
                        fn_val*n[1] - mu_bc*fn_val*inv_vt*vt[1],
                        fn_val*n[2] - mu_bc*fn_val*inv_vt*vt[2]
                    }};
                    // Phi = h * dot(l_diff, f_tot) + w_n*(dot(li_s,n)*dot(dvi_s,n) + dot(lj_s,n)*dot(dvj_s,n))
                    //     + w_t*(dot(li_s,dvi_s) - dot(li_s,n)*dot(dvi_s,n) + dot(lj_s,dvj_s) - dot(lj_s,n)*dot(dvj_s,n))
                    real_t lin = dot3(li_s, n), dvin = dot3(dvi_s, n), ljn = dot3(lj_s, n), dvjn = dot3(dvj_s, n);
                    real_t bar_wt = (dot3(li_s, dvi_s) - lin*dvin) + (dot3(lj_s, dvj_s) - ljn*dvjn);
                    real_t bar_ct = h * bar_wt;
                    real_t bar_fn = h * dot3(l_diff, n) - h * mu_bc * inv_vt * dot3(l_diff, vt) + bar_ct * (mu_bc / v_reg_bc) * sech2;
                    real_t bar_inv_vt = -h * mu_bc * fn_val * dot3(l_diff, vt);
                    real_t bar_vt[3] = {{-h*mu_bc*fn_val*inv_vt*l_diff[0], -h*mu_bc*fn_val*inv_vt*l_diff[1], -h*mu_bc*fn_val*inv_vt*l_diff[2]}};
                    if (vt_mag > R(1e-9)) {{
                        real_t bv = bar_inv_vt * ((sech2 / v_reg_bc * vt_mag - th) / (vt_mag * vt_mag))
                                  + bar_ct * (mu_bc * fn_val / v_reg_bc) * (R(-2.0) * th * sech2 / v_reg_bc);
                        for (int c = 0; c < 3; ++c) bar_vt[c] += bv * (vt[c] / vt_mag);
                    }}
                    real_t bar_n[3], bar_li_s[3], bar_lj_s[3], bar_dvi_s[3], bar_dvj_s[3];
                    for (int c = 0; c < 3; ++c) {{
                        bar_n[c] = h * fn_val * l_diff[c] + (w_n - w_t) * (dvin*li_s[c] + lin*dvi_s[c] + dvjn*lj_s[c] + ljn*dvj_s[c]) - vn * bar_vt[c];
                        bar_li_s[c] =  h * f_tot[c] + w_t * dvi_s[c] + (w_n - w_t) * dvin * n[c];
                        bar_lj_s[c] = -h * f_tot[c] + w_t * dvj_s[c] + (w_n - w_t) * dvjn * n[c];
                        bar_dvi_s[c] = w_t * li_s[c] + (w_n - w_t) * lin * n[c];
                        bar_dvj_s[c] = w_t * lj_s[c] + (w_n - w_t) * ljn * n[c];
                    }}
                    real_t bar_vn = -dot3(bar_vt, n) - bar_fn * c_bc;
                    real_t bar_v_rel[3];
                    for (int c = 0; c < 3; ++c) {{
                        bar_v_rel[c] = bar_vt[c] + bar_vn * n[c];
                        bar_n[c] += bar_vn * v_rel[c];
                    }}
                    real_t bar_vi_s[3], bar_vj_s[3], bar_arm_i[3] = {{R(0.0)}}, bar_arm_j[3] = {{R(0.0)}}, dum3[3] = {{R(0.0)}};
                    for (int c = 0; c < 3; ++c) {{
                        bar_vi_s[c] = bar_v_rel[c] + bar_dvi_s[c];
                        bar_vj_s[c] = -bar_v_rel[c] + bar_dvj_s[c];
                        BPREV_ADD(FG_SO_V + bi*6 + c, bar_vi_s[c]);
                        BPREV_ADD(FG_SO_V + bj*6 + c, bar_vj_s[c]);
                    }}
                    real_t bwi[3] = {{R(0.0)}}, bwj[3] = {{R(0.0)}};
                    cross3_bwd(vi+3, arm_i, bar_vi_s, bwi, bar_arm_i);
                    cross3_bwd(vj+3, arm_j, bar_vj_s, bwj, bar_arm_j);
                    cross3_bwd(li+3, arm_i, bar_li_s, dum3, bar_arm_i);
                    cross3_bwd(lj+3, arm_j, bar_lj_s, dum3, bar_arm_j);
                    real_t neg_dvi[3] = {{-bar_dvi_s[0], -bar_dvi_s[1], -bar_dvi_s[2]}};
                    real_t neg_dvj[3] = {{-bar_dvj_s[0], -bar_dvj_s[1], -bar_dvj_s[2]}};
                    cross3_bwd(vni+3, arm_i, neg_dvi, dum3, bar_arm_i);
                    cross3_bwd(vnj+3, arm_j, neg_dvj, dum3, bar_arm_j);
                    for (int c = 0; c < 3; ++c) {{
                        BPREV_ADD(FG_SO_V + bi*6 + 3 + c, bwi[c]);
                        BPREV_ADD(FG_SO_V + bj*6 + 3 + c, bwj[c]);
                        bar_n[c] += -ri * bar_arm_i[c] + rj * bar_arm_j[c];
                    }}
                    real_t bar_dist = -bar_fn * k_bc;
                    real_t bar_diff[3] = {{bar_dist * n[0], bar_dist * n[1], bar_dist * n[2]}};
                    unit3_bwd(diff, n, bar_n, bar_diff);
                    for (int c = 0; c < 3; ++c) {{
                        BPREV_ADD(FG_SO_X + bi*7 + c,  bar_diff[c]);
                        BPREV_ADD(FG_SO_X + bj*7 + c, -bar_diff[c]);
                    }}
                }}
            }}
#endif

            // -------------------------------------------------------------
            // Phase B8: Contact Sites Exact Analytical VJP (+ contact_mu_scale)
            // -------------------------------------------------------------
#if FG_N_SITES > 0
            for (int m = 0; m < FG_N_SITES; ++m) {{
                const int* si = site_meta_i + m * 3;
                const real_t* sf = site_meta_f + m * 13;
                int ow = si[0], mode_id = si[1];
                bool sdf_only = (si[2] != 0), is_wheel = (mode_id == 0);

                real_t po[3] = {{xk(ow, 0), xk(ow, 1), xk(ow, 2)}};
                real_t qo[4] = {{xk(ow, 3), xk(ow, 4), xk(ow, 5), xk(ow, 6)}};
                real_t vo[3] = {{vk(ow, 0), vk(ow, 1), vk(ow, 2)}};
                real_t wo[3] = {{vk(ow, 3), vk(ow, 4), vk(ow, 5)}};
                real_t lam_ow[6], vn_ow[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{ lam_ow[c] = lam_at(ow, c); vn_ow[c] = vn_at(ow, c); }}

                real_t offset[3], axle_w[3], fwd_w[3];
                qrot(qo, sf + 0, offset); qrot(qo, sf + 3, axle_w); qrot(qo, sf + 6, fwd_w);
                real_t rad_m = sf[9], prad_m = sf[10], wmass = sf[11], piv_mu = sf[12];

                SdfHit qc = sdf_world_query(po[0]+offset[0], po[1]+offset[1], po[2]+offset[2], sdf_buf);
                real_t d_na = R(0.0), rn = R(0.0), rraw[3] = {{R(0.0)}}, rim_dir[3];
                bool use_rraw = false;
                if (is_wheel) {{
                    d_na = dot3(qc.normal, axle_w);
                    rraw[0] = qc.normal[0] - axle_w[0]*d_na; rraw[1] = qc.normal[1] - axle_w[1]*d_na; rraw[2] = qc.normal[2] - axle_w[2]*d_na;
                    rn = norm3(rraw);
                    if (rn > R(1e-8)) {{
                        use_rraw = true;
                        real_t inv = R(1.0) / r_max(rn, EPS_NORM);
                        rim_dir[0] = rraw[0]*inv; rim_dir[1] = rraw[1]*inv; rim_dir[2] = rraw[2]*inv;
                    }} else {{
                        rim_dir[0] = qc.normal[0]; rim_dir[1] = qc.normal[1]; rim_dir[2] = qc.normal[2];
                    }}
                }} else {{
                    rim_dir[0] = qc.normal[0]; rim_dir[1] = qc.normal[1]; rim_dir[2] = qc.normal[2];
                }}
                real_t rim_w[3] = {{-rad_m*rim_dir[0], -rad_m*rim_dir[1], -rad_m*rim_dir[2]}};
                real_t arm_w[3] = {{offset[0]+rim_w[0], offset[1]+rim_w[1], offset[2]+rim_w[2]}};
                SdfHit qp = sdf_world_query(po[0]+arm_w[0], po[1]+arm_w[1], po[2]+arm_w[2], sdf_buf);
                real_t pen = -qp.phi;
                int mid = qp.mat_id;
                if (mid < 0) mid = 0;
                if (mid >= FG_N_MATS) mid = FG_N_MATS - 1;
                const real_t* mp = mat_table_f + mid * 9;
                real_t mu_mat = sdf_only ? R(0.0) : mp[6];

                real_t wxr[3]; cross3(wo, arm_w, wxr);
                real_t vel_site[3] = {{vo[0]+wxr[0], vo[1]+wxr[1], vo[2]+wxr[2]}};
                real_t rim_pass[3] = {{is_wheel ? rim_w[0] : R(0.0), is_wheel ? rim_w[1] : R(0.0), is_wheel ? rim_w[2] : R(0.0)}};

                real_t st_rut_k = LK(FG_SO_RUT + m);
                real_t st_mem_k[3] = {{LK(FG_SO_MEM+m*3+0), LK(FG_SO_MEM+m*3+1), LK(FG_SO_MEM+m*3+2)}};
                real_t st_spin_k = LK(FG_SO_SPIN + m);
                real_t st_play_k = LK(FG_SO_PLAY + m);
                real_t bar_mem_n[3] = {{BCUR(FG_SO_MEM+m*3+0), BCUR(FG_SO_MEM+m*3+1), BCUR(FG_SO_MEM+m*3+2)}};

                real_t bar_pen = R(0.0), bar_qp_n[3] = {{R(0.0)}}, bar_vel_s[3] = {{R(0.0)}}, bar_wo[3] = {{R(0.0)}};
                real_t bar_arm_w[3] = {{R(0.0)}}, bar_rim_pass[3] = {{R(0.0)}}, bar_axle_w[3] = {{R(0.0)}}, bar_fwd_w[3] = {{R(0.0)}};
                real_t bar_rut_k = R(0.0), bar_mem_k[3] = {{R(0.0)}}, bar_spin_k = R(0.0), bar_angle_k = R(0.0), bar_play_k = R(0.0);

                eval_arpc_site_bwd(
                    pen, qp.normal, vel_site, wo, arm_w, rim_pass, axle_w, fwd_w, lam_ow, vn_ow,
                    mode_id, rad_m, prad_m,
                    base_site_muf[m] * mu_mat, base_site_mur[m] * mu_mat, base_site_mul[m] * mu_mat, mu_scale_env,
                    base_site_roll[m], wmass, base_site_backlash[m], base_site_statr[m], piv_mu, base_site_clutch[m],
                    mp[0], mp[1], mp[2], mp[3], mp[4], mp[5],
                    FG_USE_KELVIN_NORMAL != 0, FG_IMPLICIT_CONTACT != 0, h,
                    st_rut_k, st_mem_k, st_spin_k, st_play_k,
                    BCUR(FG_SO_RUT + m), bar_mem_n, BCUR(FG_SO_SPIN + m), BCUR(FG_SO_ANGLE + m), BCUR(FG_SO_PLAY + m),
                    bar_pen, bar_qp_n, bar_vel_s, bar_wo, bar_arm_w, bar_rim_pass, bar_axle_w, bar_fwd_w,
                    bar_rut_k, bar_mem_k, bar_spin_k, bar_angle_k, bar_play_k, g_contact_mu
                );

                BPREV_ADD(FG_SO_RUT + m, bar_rut_k);
                BPREV_ADD(FG_SO_MEM + m*3 + 0, bar_mem_k[0]);
                BPREV_ADD(FG_SO_MEM + m*3 + 1, bar_mem_k[1]);
                BPREV_ADD(FG_SO_MEM + m*3 + 2, bar_mem_k[2]);
                BPREV_ADD(FG_SO_SPIN + m, bar_spin_k);
                BPREV_ADD(FG_SO_ANGLE + m, bar_angle_k);
                BPREV_ADD(FG_SO_PLAY + m, bar_play_k);

                // Pull back vel_site = vo + cross(wo, arm_w)
                cross3_bwd(wo, arm_w, bar_vel_s, bar_wo, bar_arm_w);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {{
                    BPREV_ADD(FG_SO_V + ow*6 + c, bar_vel_s[c]);
                    BPREV_ADD(FG_SO_V + ow*6 + 3 + c, bar_wo[c]);
                }}

                // Pull back qp = sdf_world_query(po + arm_w), pen = -qp.phi
                real_t bar_pt_p[3] = {{R(0.0), R(0.0), R(0.0)}};
                sdf_world_query_bwd(po[0]+arm_w[0], po[1]+arm_w[1], po[2]+arm_w[2], sdf_buf, -bar_pen, bar_qp_n, bar_pt_p);
                real_t bar_po[3] = {{bar_pt_p[0], bar_pt_p[1], bar_pt_p[2]}};
                real_t bar_offset[3] = {{R(0.0), R(0.0), R(0.0)}};
                real_t bar_rim_w[3] = {{is_wheel ? bar_rim_pass[0] : R(0.0), is_wheel ? bar_rim_pass[1] : R(0.0), is_wheel ? bar_rim_pass[2] : R(0.0)}};
                #pragma unroll
                for (int c = 0; c < 3; ++c) {{
                    bar_arm_w[c] += bar_pt_p[c];
                    bar_offset[c] += bar_arm_w[c];
                    bar_rim_w[c] += bar_arm_w[c];
                }}
                // Pull back rim_w = -rad_m * rim_dir -> qc.normal & axle_w
                real_t bar_rim_dir[3] = {{-rad_m*bar_rim_w[0], -rad_m*bar_rim_w[1], -rad_m*bar_rim_w[2]}};
                real_t bar_qc_n[3] = {{R(0.0), R(0.0), R(0.0)}};
                if (use_rraw) {{
                    real_t bar_rraw[3] = {{R(0.0), R(0.0), R(0.0)}};
                    unit3_bwd(rraw, rim_dir, bar_rim_dir, bar_rraw);
                    real_t bar_dna = -dot3(bar_rraw, axle_w);
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {{
                        bar_qc_n[c] += bar_rraw[c] + bar_dna * axle_w[c];
                        bar_axle_w[c] += -d_na * bar_rraw[c] + bar_dna * qc.normal[c];
                    }}
                }} else {{
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) bar_qc_n[c] += bar_rim_dir[c];
                }}
                if (bar_qc_n[0] != R(0.0) || bar_qc_n[1] != R(0.0) || bar_qc_n[2] != R(0.0)) {{
                    real_t bar_pt_c[3] = {{R(0.0), R(0.0), R(0.0)}};
                    sdf_world_query_bwd(po[0]+offset[0], po[1]+offset[1], po[2]+offset[2], sdf_buf, R(0.0), bar_qc_n, bar_pt_c);
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {{ bar_po[c] += bar_pt_c[c]; bar_offset[c] += bar_pt_c[c]; }}
                }}
                real_t bar_qo[4] = {{R(0.0), R(0.0), R(0.0), R(0.0)}}, dum3[3] = {{R(0.0)}};
                qrot_bwd(qo, sf + 0, bar_offset, bar_qo, dum3);
                qrot_bwd(qo, sf + 3, bar_axle_w, bar_qo, dum3);
                qrot_bwd(qo, sf + 6, bar_fwd_w, bar_qo, dum3);
                #pragma unroll
                for (int c = 0; c < 3; ++c) BPREV_ADD(FG_SO_X + ow*7 + c, bar_po[c]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) BPREV_ADD(FG_SO_X + ow*7 + 3 + c, bar_qo[c]);
            }}
#endif

            // -------------------------------------------------------------
            // Phase B9: All 7 Joint Types Exact Analytical VJP (+ joint_kp_scale)
            // -------------------------------------------------------------
#if FG_N_JOINTS > 0
            for (int jid = 0; jid < FG_N_JOINTS; ++jid) {{
                const int* ji = jnt_meta_i + jid * 7;
                const real_t* jf = jnt_meta_f + jid * 28;
                int ba = ji[0], bb = ji[1], jtype = ji[2], act_idx = ji[3];
                bool imp = (ji[4] != 0), has_ab = (ji[5] != 0);
                bool has_lim = ((ji[6] & 1) != 0), comp_ok = ((ji[6] & 2) != 0);

                real_t pa[3] = {{xk(ba,0), xk(ba,1), xk(ba,2)}}, pb[3] = {{xk(bb,0), xk(bb,1), xk(bb,2)}};
                real_t qa[4] = {{xk(ba,3), xk(ba,4), xk(ba,5), xk(ba,6)}}, qb[4] = {{xk(bb,3), xk(bb,4), xk(bb,5), xk(bb,6)}};
                real_t va[3] = {{vk(ba,0), vk(ba,1), vk(ba,2)}}, wa[3] = {{vk(ba,3), vk(ba,4), vk(ba,5)}};
                real_t vb[3] = {{vk(bb,0), vk(bb,1), vk(bb,2)}}, wb[3] = {{vk(bb,3), vk(bb,4), vk(bb,5)}};
                real_t la[6], lb[6], vna[6], vnb[6];
                #pragma unroll
                for (int c = 0; c < 6; ++c) {{
                    la[c] = lam_at(ba, c); lb[c] = lam_at(bb, c);
                    vna[c] = vn_at(ba, c); vnb[c] = vn_at(bb, c);
                }}
                real_t Ra[9], Rb[9]; qto_mat(qa, Ra); qto_mat(qb, Rb);

                real_t kp_base = jf[13], kp = kp_base * kp_scale_env, kd = jf[14], k_pos = jf[15], c_pos = jf[16];
                real_t k_align = jf[17], c_align = jf[18], tlim = jf[19], slim = jf[20];
                real_t sf = r_max(jf[21], R(0.0)), stop_gap = jf[22], k_stop = jf[23];
                real_t db = r_max(jf[24], R(0.0)), lim_lo = jf[25], lim_hi = jf[26];

                real_t bar_pa[3] = {{R(0.0)}}, bar_pb[3] = {{R(0.0)}}, bar_qa[4] = {{R(0.0)}}, bar_qb[4] = {{R(0.0)}};
                real_t bar_va[3] = {{R(0.0)}}, bar_wa[3] = {{R(0.0)}}, bar_vb[3] = {{R(0.0)}}, bar_wb[3] = {{R(0.0)}};
                real_t bar_Ra[9] = {{R(0.0)}}, bar_Rb[9] = {{R(0.0)}};

#if FG_JNT_MASK & 1
                if (jtype == 0) {{
                    real_t sep[3] = {{pb[0]-pa[0], pb[1]-pa[1], pb[2]-pa[2]}};
                    real_t ax[3] = {{-Ra[0], -Ra[3], -Ra[6]}};
                    real_t gap = dot3(sep, ax);
                    if (gap < stop_gap) {{
                        real_t pmag = k_stop * (stop_gap - gap);
                        real_t push[3] = {{pmag*ax[0], pmag*ax[1], pmag*ax[2]}};
                        real_t bar_push[3] = {{h*(lb[0]-la[0]), h*(lb[1]-la[1]), h*(lb[2]-la[2])}};
                        real_t bar_tau[3] = {{-h*la[3], -h*la[4], -h*la[5]}};
                        real_t bar_sep[3] = {{R(0.0)}};
                        cross3_bwd(sep, push, bar_tau, bar_sep, bar_push);
                        real_t bar_gap = -k_stop * dot3(bar_push, ax);
                        real_t bar_ax[3] = {{pmag*bar_push[0]+bar_gap*sep[0], pmag*bar_push[1]+bar_gap*sep[1], pmag*bar_push[2]+bar_gap*sep[2]}};
                        for (int c = 0; c < 3; ++c) {{
                            bar_sep[c] += bar_gap * ax[c];
                            bar_pb[c] += bar_sep[c]; bar_pa[c] -= bar_sep[c];
                        }}
                        bar_Ra[0] -= bar_ax[0]; bar_Ra[3] -= bar_ax[1]; bar_Ra[6] -= bar_ax[2];
                        qto_mat_bwd(qa, bar_Ra, bar_qa);
                        for (int c = 0; c < 3; ++c) {{ BPREV_ADD(FG_SO_X+ba*7+c, bar_pa[c]); BPREV_ADD(FG_SO_X+bb*7+c, bar_pb[c]); }}
                        for (int c = 0; c < 4; ++c) BPREV_ADD(FG_SO_X+ba*7+3+c, bar_qa[c]);
                    }}
                    continue;
                }}
#endif
#if (FG_JNT_MASK & ~1)
                real_t arm_a[3], arm_b[3] = {{R(0.0), R(0.0), R(0.0)}};
                qrot(qa, jf + 0, arm_a);
                real_t sep[3] = {{pb[0]-pa[0], pb[1]-pa[1], pb[2]-pa[2]}};
                real_t err[3], relv[3], eff_a[3];
                if (has_ab) {{
                    qrot(qb, jf + 3, arm_b);
                    real_t waxa[3], wbxb[3]; cross3(wa, arm_a, waxa); cross3(wb, arm_b, wbxb);
                    for (int c = 0; c < 3; ++c) {{
                        err[c] = (pb[c]+arm_b[c]) - (pa[c]+arm_a[c]);
                        relv[c] = (vb[c]+wbxb[c]) - (va[c]+waxa[c]);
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
                real_t bar_err[3] = {{R(0.0)}}, bar_relv[3] = {{R(0.0)}};
                real_t bar_eff_a[3] = {{R(0.0)}}, bar_arm_a[3] = {{R(0.0)}}, bar_arm_b[3] = {{R(0.0)}}, bar_sep[3] = {{R(0.0)}};

                auto pos_12x12_bwd = [&](const real_t km[9], real_t bar_km[9]) {{
                    // Contraction: -Delta(lam)^T km Delta(v_next)
                    real_t la_a[3], lb_b[3] = {{R(0.0)}}, va_a[3], vb_b[3] = {{R(0.0)}};
                    cross3(la+3, eff_a, la_a); cross3(vna+3, eff_a, va_a);
                    if (has_ab) {{ cross3(lb+3, arm_b, lb_b); cross3(vnb+3, arm_b, vb_b); }}
                    real_t dl[3], dv[3];
                    for (int c = 0; c < 3; ++c) {{
                        dl[c] = (lb[c] + lb_b[c]) - (la[c] + la_a[c]);
                        dv[c] = (vnb[c] + vb_b[c]) - (vna[c] + va_a[c]);
                    }}
                    real_t bar_dl[3], bar_dv[3];
                    for (int r = 0; r < 3; ++r) {{
                        real_t s1 = R(0.0), s2 = R(0.0);
                        for (int c = 0; c < 3; ++c) {{
                            bar_km[r*3+c] -= dl[r] * dv[c];
                            s1 -= km[r*3+c] * dv[c];
                            s2 -= km[c*3+r] * dl[c];
                        }}
                        bar_dl[r] = s1; bar_dv[r] = s2;
                    }}
                    real_t dum3[3] = {{R(0.0)}};
                    real_t n_bdl[3] = {{-bar_dl[0], -bar_dl[1], -bar_dl[2]}};
                    real_t n_bdv[3] = {{-bar_dv[0], -bar_dv[1], -bar_dv[2]}};
                    cross3_bwd(la+3, eff_a, n_bdl, dum3, bar_eff_a);
                    cross3_bwd(vna+3, eff_a, n_bdv, dum3, bar_eff_a);
                    if (has_ab) {{
                        cross3_bwd(lb+3, arm_b, bar_dl, dum3, bar_arm_b);
                        cross3_bwd(vnb+3, arm_b, bar_dv, dum3, bar_arm_b);
                    }}
                }};

#if FG_JNT_MASK & 2
                if (jtype == 1) {{
                    real_t dv_v[3] = {{
                        (pb[0]+(has_ab?arm_b[0]:R(0.0))) - (pa[0]+arm_a[0]),
                        (pb[1]+(has_ab?arm_b[1]:R(0.0))) - (pa[1]+arm_a[1]),
                        (pb[2]+(has_ab?arm_b[2]:R(0.0))) - (pa[2]+arm_a[2])
                    }};
                    real_t dl_raw = norm3(dv_v), dl = r_max(dl_raw, EPS_SAFE);
                    real_t dh[3] = {{dv_v[0]/dl, dv_v[1]/dl, dv_v[2]/dl}};
                    real_t ext = dl - stop_gap;
                    if (comp_ok || ext > R(0.0)) {{
                        real_t spd = dot3(relv, dh);
                        real_t fm = k_stop * ext + c_pos * spd;
                        real_t fc[3] = {{fm*dh[0], fm*dh[1], fm*dh[2]}};
                        real_t bar_fc[3] = {{h*(la[0]-lb[0]), h*(la[1]-lb[1]), h*(la[2]-lb[2])}};
                        real_t bar_ta[3] = {{h*la[3], h*la[4], h*la[5]}};
                        cross3_bwd(eff_a, fc, bar_ta, bar_eff_a, bar_fc);
                        if (has_ab) {{
                            real_t bar_tb[3] = {{-h*lb[3], -h*lb[4], -h*lb[5]}};
                            cross3_bwd(arm_b, fc, bar_tb, bar_arm_b, bar_fc);
                        }}
                        real_t bar_fm = dot3(bar_fc, dh);
                        real_t bar_dh[3] = {{fm*bar_fc[0]+bar_fm*c_pos*relv[0], fm*bar_fc[1]+bar_fm*c_pos*relv[1], fm*bar_fc[2]+bar_fm*c_pos*relv[2]}};
                        for (int c = 0; c < 3; ++c) bar_relv[c] += bar_fm * c_pos * dh[c];
                        real_t bar_dv[3] = {{R(0.0)}};
                        if (dl_raw > EPS_SAFE) {{
                            unit3_bwd(dv_v, dh, bar_dh, bar_dv);
                            for (int c = 0; c < 3; ++c) bar_dv[c] += (bar_fm * k_stop) * dh[c];
                        }}
                        for (int c = 0; c < 3; ++c) {{
                            bar_pb[c] += bar_dv[c]; bar_pa[c] -= bar_dv[c];
                            bar_arm_a[c] -= bar_dv[c];
                            if (has_ab) bar_arm_b[c] += bar_dv[c];
                        }}
                    }}
                }} else
#endif
#if (FG_JNT_MASK & ~3)
                {{
                    const real_t* ax_loc = jf + 6;
                    real_t axis_a[3], axis_b[3];
                    for (int r = 0; r < 3; ++r) {{
                        axis_a[r] = Ra[r*3+0]*ax_loc[0] + Ra[r*3+1]*ax_loc[1] + Ra[r*3+2]*ax_loc[2];
                        axis_b[r] = Rb[r*3+0]*ax_loc[0] + Rb[r*3+1]*ax_loc[1] + Rb[r*3+2]*ax_loc[2];
                    }}
                    real_t omega[3] = {{wb[0]-wa[0], wb[1]-wa[1], wb[2]-wa[2]}};
                    real_t bar_axis_a[3] = {{R(0.0)}}, bar_axis_b[3] = {{R(0.0)}}, bar_omega[3] = {{R(0.0)}};

#if FG_JNT_MASK & 4
                    if (jtype == 2) {{
                        real_t fp[3];
                        for (int c = 0; c < 3; ++c) fp[c] = imp ? (-k_pos*err[c]) : (-k_pos*err[c] - c_pos*relv[c]);
                        real_t bar_fp[3] = {{h*(lb[0]-la[0]), h*(lb[1]-la[1]), h*(lb[2]-la[2])}};
                        real_t bar_ta[3] = {{-h*la[3], -h*la[4], -h*la[5]}};
                        cross3_bwd(eff_a, fp, bar_ta, bar_eff_a, bar_fp);
                        if (has_ab) {{
                            real_t bar_tb[3] = {{h*lb[3], h*lb[4], h*lb[5]}};
                            cross3_bwd(arm_b, fp, bar_tb, bar_arm_b, bar_fp);
                        }}
                        for (int c = 0; c < 3; ++c) {{
                            bar_err[c] += -k_pos * bar_fp[c];
                            if (!imp) {{
                                bar_relv[c] += -c_pos * bar_fp[c];
                                bar_omega[c] += -c_align * h * (lb[3+c] - la[3+c]);
                            }}
                        }}
#if FG_JNT_HAS_IMP
                        if (imp) {{
                            real_t kp_eff = h * (h * k_pos + c_pos);
                            real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                            real_t dum_km[9] = {{R(0.0)}};
                            pos_12x12_bwd(km, dum_km);
                        }}
#endif
                    }} else
#endif
#if FG_JNT_MASK & 8
                    if (jtype == 3) {{
                        real_t qca[4], qab[4], qct[4], qe[4], ql[3], rot_err[3];
                        qconj(qa, qca); qmul(qca, qb, qab); qconj(jf + 9, qct); qmul(qab, qct, qe);
                        qlog(qe, ql); qrot(qa, ql, rot_err);
                        real_t fp[3];
                        for (int c = 0; c < 3; ++c) fp[c] = imp ? (-k_pos*err[c]) : (-k_pos*err[c] - c_pos*relv[c]);
                        real_t bar_fp[3] = {{h*(lb[0]-la[0]), h*(lb[1]-la[1]), h*(lb[2]-la[2])}};
                        real_t bar_tr[3] = {{h*(lb[3]-la[3]), h*(lb[4]-la[4]), h*(lb[5]-la[5])}};
                        real_t bar_ta[3] = {{-h*la[3], -h*la[4], -h*la[5]}};
                        cross3_bwd(eff_a, fp, bar_ta, bar_eff_a, bar_fp);
                        if (has_ab) {{
                            real_t bar_tb[3] = {{h*lb[3], h*lb[4], h*lb[5]}};
                            cross3_bwd(arm_b, fp, bar_tb, bar_arm_b, bar_fp);
                        }}
                        real_t bar_rot_err[3];
                        for (int c = 0; c < 3; ++c) {{
                            bar_err[c] += -k_pos * bar_fp[c];
                            bar_rot_err[c] = -k_align * bar_tr[c];
                            if (!imp) {{ bar_relv[c] += -c_pos * bar_fp[c]; bar_omega[c] += -c_align * bar_tr[c]; }}
                        }}
                        real_t bar_ql[3] = {{R(0.0)}}, bar_qe[4] = {{R(0.0)}}, bar_qab[4] = {{R(0.0)}}, bar_qca[4] = {{R(0.0)}}, d4[4] = {{R(0.0)}};
                        qrot_bwd(qa, ql, bar_rot_err, bar_qa, bar_ql);
                        qlog_bwd(qe, bar_ql, bar_qe);
                        qmul_bwd(qab, qct, bar_qe, bar_qab, d4);
                        qmul_bwd(qca, qb, bar_qab, bar_qca, bar_qb);
                        bar_qa[0] -= bar_qca[0]; bar_qa[1] -= bar_qca[1]; bar_qa[2] -= bar_qca[2]; bar_qa[3] += bar_qca[3];
#if FG_JNT_HAS_IMP
                        if (imp) {{
                            real_t kp_eff = h * (h * k_pos + c_pos);
                            real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                            real_t dum_km[9] = {{R(0.0)}};
                            pos_12x12_bwd(km, dum_km);
                        }}
#endif
                    }} else
#endif
#if FG_JNT_MASK & 16
                    if (jtype == 4) {{
                        real_t q_slide = dot3(err, axis_a), rate_ax = dot3(relv, axis_a);
                        real_t err_perp[3], relv_perp[3];
                        for (int c = 0; c < 3; ++c) {{
                            err_perp[c] = err[c] - q_slide * axis_a[c];
                            relv_perp[c] = relv[c] - rate_ax * axis_a[c];
                        }}
                        real_t qca[4], qrel[4], ql[3], rot_err[3];
                        qconj(qa, qca); qmul(qca, qb, qrel); qlog(qrel, ql); qrot(qa, ql, rot_err);
                        real_t tgt = (act_idx >= 0) ? act_targets[((int64_t)e * T_ctrl + tc) * FG_N_ACT + act_idx] : R(0.0);
                        real_t raw_e = tgt - q_slide;
                        real_t eff_e = r_sign(raw_e) * r_max(r_abs(raw_e) - db, R(0.0));
                        real_t raw_f = kp * eff_e - kd * rate_ax;
                        real_t f_db = r_sign(raw_f) * r_max(r_abs(raw_f) - sf, R(0.0));
                        real_t f_ax1 = r_clamp(f_db, -tlim, tlim);
                        bool cap_on = (slim > R(0.0)) && (f_ax1 * rate_ax > R(0.0));
                        real_t cap_raw = R(1.0) - r_abs(rate_ax) / r_max(slim, EPS_SAFE);
                        real_t cap = cap_on ? (tlim * r_clamp(cap_raw, R(0.0), R(1.0))) : tlim;
                        real_t f_ax = r_clamp(f_ax1, -cap, cap);

                        real_t f_lim = R(0.0), k_lim_on = R(0.0);
                        bool hit_lo = false, hit_hi = false;
                        if (has_lim) {{
                            real_t plo = r_max(lim_lo - q_slide, R(0.0));
                            real_t phi = r_max(q_slide - lim_hi, R(0.0));
                            f_lim = k_stop * (plo - phi);
                            hit_lo = (plo > R(0.0)); hit_hi = (phi > R(0.0));
                            if (hit_lo || hit_hi) k_lim_on = k_stop;
                        }}
                        real_t raw_el = kp * eff_e;
                        real_t f_el_db = r_sign(raw_el) * r_max(r_abs(raw_el) - sf, R(0.0));
                        real_t f_el1 = r_clamp(f_el_db, -tlim, tlim);
                        bool cap_el_on = (slim > R(0.0)) && (f_el1 * rate_ax > R(0.0));
                        real_t cap_el = cap_el_on ? (tlim * r_clamp(cap_raw, R(0.0), R(1.0))) : tlim;
                        real_t f_el = r_clamp(f_el1, -cap_el, cap_el);
                        real_t f_used = imp ? f_el : f_ax;

                        real_t ftot[3];
                        for (int c = 0; c < 3; ++c) {{
                            ftot[c] = (f_used + f_lim) * axis_a[c] - k_pos * err_perp[c] - (imp ? R(0.0) : (c_pos * relv_perp[c]));
                        }}
                        real_t bar_ftot[3] = {{h*(lb[0]-la[0]), h*(lb[1]-la[1]), h*(lb[2]-la[2])}};
                        real_t bar_trot[3] = {{h*(lb[3]-la[3]), h*(lb[4]-la[4]), h*(lb[5]-la[5])}};
                        real_t bar_ta[3] = {{-h*la[3], -h*la[4], -h*la[5]}};
                        cross3_bwd(eff_a, ftot, bar_ta, bar_eff_a, bar_ftot);
                        if (has_ab) {{
                            real_t bar_tb[3] = {{h*lb[3], h*lb[4], h*lb[5]}};
                            cross3_bwd(arm_b, ftot, bar_tb, bar_arm_b, bar_ftot);
                        }}

                        real_t bar_fused = dot3(bar_ftot, axis_a);
                        real_t bar_flim = bar_fused;
                        real_t bar_ep[3], bar_rp[3] = {{R(0.0)}}, bar_rot_err[3];
                        for (int c = 0; c < 3; ++c) {{
                            bar_axis_a[c] += (f_used + f_lim) * bar_ftot[c];
                            bar_ep[c] = -k_pos * bar_ftot[c];
                            if (!imp) {{ bar_rp[c] = -c_pos * bar_ftot[c]; bar_omega[c] += -c_align * bar_trot[c]; }}
                            bar_rot_err[c] = -k_align * bar_trot[c];
                        }}
                        real_t bar_ql[3] = {{R(0.0)}}, bar_qrel[4] = {{R(0.0)}}, bar_qca[4] = {{R(0.0)}};
                        qrot_bwd(qa, ql, bar_rot_err, bar_qa, bar_ql);
                        qlog_bwd(qrel, bar_ql, bar_qrel);
                        qmul_bwd(qca, qb, bar_qrel, bar_qca, bar_qb);
                        bar_qa[0] -= bar_qca[0]; bar_qa[1] -= bar_qca[1]; bar_qa[2] -= bar_qca[2]; bar_qa[3] += bar_qca[3];

                        real_t bar_q_slide = (act_idx >= 0) ? BCUR(FG_SO_ACT + act_idx) : R(0.0);
                        real_t bar_rate_ax = R(0.0);
                        if (hit_lo || hit_hi) bar_q_slide += -k_stop * bar_flim;

                        real_t bar_eff_e = R(0.0);
                        if (!imp) {{
                            real_t bar_fax1 = R(0.0);
                            if (cap_on) {{
                                if (f_ax1 > cap) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate_ax += bar_fused * (-tlim / slim) * r_sign(rate_ax);
                                }} else if (f_ax1 < -cap) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate_ax += (-bar_fused) * (-tlim / slim) * r_sign(rate_ax);
                                }} else bar_fax1 = bar_fused;
                            }} else bar_fax1 = bar_fused;
                            real_t bar_raw_f = (r_abs(f_db) < tlim && (sf <= R(0.0) || r_abs(raw_f) > sf)) ? bar_fax1 : R(0.0);
                            g_joint_kp += bar_raw_f * kp_base * eff_e;
                            bar_eff_e += bar_raw_f * kp;
                            bar_rate_ax += -bar_raw_f * kd;
                        }}
#if FG_JNT_HAS_IMP
                        else {{
                            real_t bar_fel1 = R(0.0);
                            if (cap_el_on) {{
                                if (f_el1 > cap_el) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate_ax += bar_fused * (-tlim / slim) * r_sign(rate_ax);
                                }} else if (f_el1 < -cap_el) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate_ax += (-bar_fused) * (-tlim / slim) * r_sign(rate_ax);
                                }} else bar_fel1 = bar_fused;
                            }} else bar_fel1 = bar_fused;
                            real_t bar_raw_el = (r_abs(f_el_db) < tlim && (sf <= R(0.0) || r_abs(raw_el) > sf)) ? bar_fel1 : R(0.0);
                            g_joint_kp += bar_raw_el * kp_base * eff_e;
                            bar_eff_e += bar_raw_el * kp;

                            real_t unsat = (r_abs(raw_f) <= cap && r_abs(raw_f) > sf) ? R(1.0) : R(0.0);
                            real_t k_ax_tr = h * (kd + h * (kp * unsat + k_lim_on));
                            real_t kp_perp = h * (h * k_pos + c_pos);
                            real_t km[9], bar_km[9] = {{R(0.0)}};
                            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {{
                                real_t aa = axis_a[r]*axis_a[c], id = (r==c)?R(1.0):R(0.0);
                                km[r*3+c] = k_ax_tr * aa + kp_perp * (id - aa);
                            }}
                            pos_12x12_bwd(km, bar_km);
                            real_t bar_k_ax_tr = R(0.0);
                            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {{
                                bar_k_ax_tr += bar_km[r*3+c] * axis_a[r] * axis_a[c];
                                real_t baa = bar_km[r*3+c] * (k_ax_tr - kp_perp);
                                bar_axis_a[r] += baa * axis_a[c];
                                bar_axis_a[c] += baa * axis_a[r];
                            }}
                            g_joint_kp += bar_k_ax_tr * (h * h * kp_base * unsat);
                        }}
#endif
                        real_t bar_raw_e = (db <= R(0.0) || r_abs(raw_e) > db) ? bar_eff_e : R(0.0);
                        if (act_idx >= 0) ws_gtgt[(int64_t)act_idx * S + e] += bar_raw_e;
                        bar_q_slide -= bar_raw_e;

                        // err_perp = err - q_slide * axis_a, relv_perp = relv - rate_ax * axis_a
                        bar_q_slide -= dot3(bar_ep, axis_a);
                        bar_rate_ax -= dot3(bar_rp, axis_a);
                        for (int c = 0; c < 3; ++c) {{
                            bar_err[c] += bar_ep[c] + bar_q_slide * axis_a[c];
                            bar_relv[c] += bar_rp[c] + bar_rate_ax * axis_a[c];
                            bar_axis_a[c] += -q_slide * bar_ep[c] - rate_ax * bar_rp[c]
                                           + bar_q_slide * err[c] + bar_rate_ax * relv[c];
                        }}
                    }} else
#endif
#if FG_JNT_MASK & 32
                    {{
                        // Revolute / connector_revolute (jtype == 5)
                        real_t qca[4], qrel[4], ql[3];
                        qconj(qa, qca); qmul(qca, qb, qrel); qlog(qrel, ql);
                        real_t ang = dot3(ql, ax_loc), rate = dot3(omega, axis_a);
                        real_t tgt = (act_idx >= 0) ? act_targets[((int64_t)e * T_ctrl + tc) * FG_N_ACT + act_idx] : R(0.0);
                        real_t raw_e = tgt - ang;
                        real_t eff_e = r_sign(raw_e) * r_max(r_abs(raw_e) - db, R(0.0));
                        real_t raw_t = kp * eff_e - kd * rate;
                        real_t tau_db = r_sign(raw_t) * r_max(r_abs(raw_t) - sf, R(0.0));
                        real_t tau1 = r_clamp(tau_db, -tlim, tlim);
                        bool cap_on = (slim > R(0.0)) && (tau1 * rate > R(0.0));
                        real_t cap_raw = R(1.0) - r_abs(rate) / r_max(slim, EPS_SAFE);
                        real_t cap = cap_on ? (tlim * r_clamp(cap_raw, R(0.0), R(1.0))) : tlim;
                        real_t tau = r_clamp(tau1, -cap, cap);

                        real_t tau_lim = R(0.0), k_lim_on = R(0.0), klv = r_max(R(20.0) * k_align, R(100.0));
                        bool hit_lo = false, hit_hi = false;
                        if (has_lim) {{
                            real_t plo = r_max(lim_lo - ang, R(0.0)), phi = r_max(ang - lim_hi, R(0.0));
                            tau_lim = klv * (plo - phi);
                            hit_lo = (plo > R(0.0)); hit_hi = (phi > R(0.0));
                            if (hit_lo || hit_hi) k_lim_on = klv;
                        }}
                        real_t raw_el = kp * eff_e;
                        real_t tel_db = r_sign(raw_el) * r_max(r_abs(raw_el) - sf, R(0.0));
                        real_t tel1 = r_clamp(tel_db, -tlim, tlim);
                        bool cap_el_on = (slim > R(0.0)) && (tel1 * rate > R(0.0));
                        real_t cap_el = cap_el_on ? (tlim * r_clamp(cap_raw, R(0.0), R(1.0))) : tlim;
                        real_t tau_el = r_clamp(tel1, -cap_el, cap_el);
                        real_t tau_used = imp ? tau_el : tau;

                        real_t fp[3];
                        for (int c = 0; c < 3; ++c) fp[c] = imp ? (-k_pos * err[c]) : (-k_pos * err[c] - c_pos * relv[c]);
                        real_t bar_fp[3] = {{h*(lb[0]-la[0]), h*(lb[1]-la[1]), h*(lb[2]-la[2])}};
                        real_t bar_trq[3] = {{h*(lb[3]-la[3]), h*(lb[4]-la[4]), h*(lb[5]-la[5])}};
                        real_t bar_ta[3] = {{-h*la[3], -h*la[4], -h*la[5]}};
                        cross3_bwd(eff_a, fp, bar_ta, bar_eff_a, bar_fp);
                        if (has_ab) {{
                            real_t bar_tb[3] = {{h*lb[3], h*lb[4], h*lb[5]}};
                            cross3_bwd(arm_b, fp, bar_tb, bar_arm_b, bar_fp);
                        }}
                        for (int c = 0; c < 3; ++c) {{
                            bar_err[c] += -k_pos * bar_fp[c];
                            if (!imp) bar_relv[c] += -c_pos * bar_fp[c];
                        }}

                        // trq = (tau_used + tau_lim)*axis_a + k_align*(axis_b x axis_a) [- c_align*(omega - axis_a*rate)]
                        real_t bar_tau_used = dot3(bar_trq, axis_a);
                        real_t bar_tau_lim = bar_tau_used;
                        real_t bar_rate = R(0.0);
                        for (int c = 0; c < 3; ++c) {{
                            bar_axis_a[c] += (tau_used + tau_lim) * bar_trq[c];
                            if (!imp) {{
                                bar_omega[c] += -c_align * bar_trq[c];
                                bar_axis_a[c] += (c_align * rate) * bar_trq[c];
                            }}
                        }}
                        if (!imp) bar_rate += c_align * dot3(bar_trq, axis_a);
                        real_t bar_ka_trq[3] = {{k_align*bar_trq[0], k_align*bar_trq[1], k_align*bar_trq[2]}};
                        cross3_bwd(axis_b, axis_a, bar_ka_trq, bar_axis_b, bar_axis_a);

                        real_t bar_ang = (act_idx >= 0) ? BCUR(FG_SO_ACT + act_idx) : R(0.0);
                        if (hit_lo || hit_hi) bar_ang += -klv * bar_tau_lim;

                        real_t bar_eff_e = R(0.0);
                        if (!imp) {{
                            real_t bar_tau1 = R(0.0);
                            if (cap_on) {{
                                if (tau1 > cap) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate += bar_tau_used * (-tlim / slim) * r_sign(rate);
                                }} else if (tau1 < -cap) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate += (-bar_tau_used) * (-tlim / slim) * r_sign(rate);
                                }} else bar_tau1 = bar_tau_used;
                            }} else bar_tau1 = bar_tau_used;
                            real_t bar_raw_t = (r_abs(tau_db) < tlim && (sf <= R(0.0) || r_abs(raw_t) > sf)) ? bar_tau1 : R(0.0);
                            g_joint_kp += bar_raw_t * kp_base * eff_e;
                            bar_eff_e += bar_raw_t * kp;
                            bar_rate += -bar_raw_t * kd;
                        }}
#if FG_JNT_HAS_IMP
                        else {{
                            real_t bar_tel1 = R(0.0);
                            if (cap_el_on) {{
                                if (tel1 > cap_el) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate += bar_tau_used * (-tlim / slim) * r_sign(rate);
                                }} else if (tel1 < -cap_el) {{
                                    if (cap_raw > R(0.0) && cap_raw < R(1.0)) bar_rate += (-bar_tau_used) * (-tlim / slim) * r_sign(rate);
                                }} else bar_tel1 = bar_tau_used;
                            }} else bar_tel1 = bar_tau_used;
                            real_t bar_raw_el = (r_abs(tel_db) < tlim && (sf <= R(0.0) || r_abs(raw_el) > sf)) ? bar_tel1 : R(0.0);
                            g_joint_kp += bar_raw_el * kp_base * eff_e;
                            bar_eff_e += bar_raw_el * kp;

                            real_t kp_eff = h * (h * k_pos + c_pos);
                            real_t km[9] = {{kp_eff, R(0.0), R(0.0), R(0.0), kp_eff, R(0.0), R(0.0), R(0.0), kp_eff}};
                            real_t dum_km[9] = {{R(0.0)}};
                            pos_12x12_bwd(km, dum_km);

                            real_t unsat = (r_abs(raw_t) <= cap && r_abs(raw_t) > sf) ? R(1.0) : R(0.0);
                            real_t k_ax = h * (kd + h * (kp * unsat + k_lim_on));
                            real_t k_al = h * (h * k_align + c_align);
                            real_t dw_l[3] = {{lb[3]-la[3], lb[4]-la[4], lb[5]-la[5]}};
                            real_t dw_v[3] = {{vnb[3]-vna[3], vnb[4]-vna[4], vnb[5]-vna[5]}};
                            real_t dw_la = dot3(dw_l, axis_a), dw_va = dot3(dw_v, axis_a);
                            g_joint_kp += -(dw_la * dw_va) * (h * h * kp_base * unsat);
                            real_t dk_ax_al = -(k_ax - k_al);
                            for (int c = 0; c < 3; ++c) bar_axis_a[c] += dk_ax_al * (dw_va * dw_l[c] + dw_la * dw_v[c]);
                        }}
#endif
                        real_t bar_raw_e = (db <= R(0.0) || r_abs(raw_e) > db) ? bar_eff_e : R(0.0);
                        if (act_idx >= 0) ws_gtgt[(int64_t)act_idx * S + e] += bar_raw_e;
                        bar_ang -= bar_raw_e;

                        // rate = dot(omega, axis_a), ang = dot(ql, ax_loc)
                        for (int c = 0; c < 3; ++c) {{
                            bar_omega[c] += bar_rate * axis_a[c];
                            bar_axis_a[c] += bar_rate * omega[c];
                        }}
                        real_t bar_ql[3] = {{bar_ang * ax_loc[0], bar_ang * ax_loc[1], bar_ang * ax_loc[2]}};
                        real_t bar_qrel[4] = {{R(0.0)}}, bar_qca[4] = {{R(0.0)}};
                        qlog_bwd(qrel, bar_ql, bar_qrel);
                        qmul_bwd(qca, qb, bar_qrel, bar_qca, bar_qb);
                        bar_qa[0] -= bar_qca[0]; bar_qa[1] -= bar_qca[1]; bar_qa[2] -= bar_qca[2]; bar_qa[3] += bar_qca[3];
                    }}
#endif
                    // Pull back bar_omega, bar_axis_a, bar_axis_b
                    for (int c = 0; c < 3; ++c) {{ bar_wb[c] += bar_omega[c]; bar_wa[c] -= bar_omega[c]; }}
                    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {{
                        bar_Ra[r*3+c] += bar_axis_a[r] * ax_loc[c];
                        bar_Rb[r*3+c] += bar_axis_b[r] * ax_loc[c];
                    }}
                }}
#endif
                // Pull back err, relv, eff_a, arm_a, arm_b, sep -> pa, pb, qa, qb, va, wa, vb, wb
                if (has_ab) {{
                    for (int c = 0; c < 3; ++c) {{
                        bar_pb[c] += bar_err[c]; bar_arm_b[c] += bar_err[c];
                        bar_pa[c] -= bar_err[c]; bar_arm_a[c] += bar_eff_a[c] - bar_err[c];
                        bar_vb[c] += bar_relv[c]; bar_va[c] -= bar_relv[c];
                    }}
                    real_t n_brv[3] = {{-bar_relv[0], -bar_relv[1], -bar_relv[2]}};
                    cross3_bwd(wb, arm_b, bar_relv, bar_wb, bar_arm_b);
                    cross3_bwd(wa, arm_a, n_brv, bar_wa, bar_arm_a);
                }} else {{
                    for (int c = 0; c < 3; ++c) {{
                        bar_sep[c] += bar_err[c] + bar_eff_a[c];
                        bar_arm_a[c] -= bar_err[c];
                        bar_vb[c] += bar_relv[c]; bar_va[c] -= bar_relv[c];
                    }}
                    real_t n_brv[3] = {{-bar_relv[0], -bar_relv[1], -bar_relv[2]}};
                    cross3_bwd(wa, sep, n_brv, bar_wa, bar_sep);
                    for (int c = 0; c < 3; ++c) {{ bar_pb[c] += bar_sep[c]; bar_pa[c] -= bar_sep[c]; }}
                }}
                real_t dum3[3] = {{R(0.0)}};
                qrot_bwd(qa, jf + 0, bar_arm_a, bar_qa, dum3);
                if (has_ab) qrot_bwd(qb, jf + 3, bar_arm_b, bar_qb, dum3);
                qto_mat_bwd(qa, bar_Ra, bar_qa);
                qto_mat_bwd(qb, bar_Rb, bar_qb);

                for (int c = 0; c < 3; ++c) {{
                    BPREV_ADD(FG_SO_X + ba*7 + c, bar_pa[c]); BPREV_ADD(FG_SO_X + bb*7 + c, bar_pb[c]);
                    BPREV_ADD(FG_SO_V + ba*6 + c, bar_va[c]); BPREV_ADD(FG_SO_V + bb*6 + c, bar_vb[c]);
                    BPREV_ADD(FG_SO_V + ba*6 + 3 + c, bar_wa[c]); BPREV_ADD(FG_SO_V + bb*6 + 3 + c, bar_wb[c]);
                }}
                for (int c = 0; c < 4; ++c) {{
                    BPREV_ADD(FG_SO_X + ba*7 + 3 + c, bar_qa[c]); BPREV_ADD(FG_SO_X + bb*7 + 3 + c, bar_qb[c]);
                }}
#endif
            }}
#endif

            // -------------------------------------------------------------
            // Phase B10: Tendons & Tendon Servos Exact Analytical VJP
            // -------------------------------------------------------------
#if FG_N_TENDON_GROUPS > 0
            for (int g = 0; g < FG_N_TENDON_GROUPS; ++g) {{
                const int* gi = ten_grp_i + g * 4;
                const real_t* gf = ten_grp_f + g * 8;
                int act_id = gi[0], dmode = gi[1], tid_start = gi[2], tid_count = gi[3];
                real_t r = gf[0], gd = gf[1], exp_cap = gf[3];
                real_t spd_lim = gf[4], db = gf[5], tlim = gf[6], alpha_w = gf[7];

                real_t sv = LK(FG_SO_ACT + act_id);
                real_t tgt = act_targets[((int64_t)e * T_ctrl + tc) * FG_N_ACT + act_id];
                real_t ten_sum = R(0.0);
                for (int k = 0; k < tid_count; ++k) {{
                    int orig_tid = ten_meta_i[(tid_start + k) * 3 + 2];
                    ten_sum += LK(FG_SO_TEN + orig_tid);
                }}
                real_t chord0 = R(1.0), lever = R(0.0), load = R(0.0);
                if (dmode == 0 || dmode == 1) {{
                    chord0 = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv), R(1e-18)));
                    lever = (dmode == 0)
                                ? r_min(r * gd * r_abs(r_sin(sv)) / chord0, r)
                                : ((sv <= alpha_w) ? (r * gd * r_sin(sv) / chord0) : r);
                    load = ten_sum * lever * exp_cap;
                }} else if (dmode == 2) {{
                    lever = r; load = ten_sum * r * exp_cap;
                }} else {{
                    lever = R(0.01); load = ten_sum * R(0.01) * exp_cap;
                }}
                real_t s_max = spd_lim * h;
                real_t raw_err = tgt - sv;
                real_t eff_err = r_sign(raw_err) * r_max(r_abs(raw_err) - db, R(0.0));
                real_t inc0 = r_clamp(eff_err, -s_max, s_max);
                real_t tlim_s = r_max(tlim, R(1e-9));
                real_t u_der = R(1.0) - load / tlim_s;
                real_t derate = (inc0 > R(0.0)) ? r_clamp(u_der, R(0.0), R(1.0)) : R(1.0);
                real_t inc = inc0 * derate;
                real_t sv_vel = inc / h;
                real_t sv_new = sv + inc;
                real_t takeup = R(0.0);
                if (dmode == 0) {{
                    real_t ch2 = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv_new), R(1e-18)));
                    takeup = ch2 - (gd - r);
                }} else if (dmode == 1) {{
                    real_t ch2 = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv_new), R(1e-18)));
                    real_t base = (sv_new <= alpha_w) ? ch2 : (r_sqrt(r_max(gd * gd - r * r, R(0.0))) + r * (sv_new - alpha_w));
                    takeup = base - (gd - r);
                }} else if (dmode == 2) {{
                    takeup = r * sv_new;
                }} else {{
                    takeup = sv_new;
                }}
                real_t pull_frac = r_tanh(r_max(sv_vel, R(0.0)) / R(0.35));

                real_t bar_takeup = R(0.0), bar_pull_frac = R(0.0);
                for (int k = 0; k < tid_count; ++k) {{
                    int t_id = tid_start + k;
                    int wp_s = ten_meta_i[t_id * 3 + 0], wp_n = ten_meta_i[t_id * 3 + 1], orig_tid = ten_meta_i[t_id * 3 + 2];
                    const real_t* tf = ten_meta_f + t_id * 5;
                    real_t rest_l = (tf[0] + tf[1]) - takeup;
                    real_t k_ten = tf[2], c_ten = tf[3], c_mu = tf[4];

                    // Forward recompute total_len & total_spd
                    real_t total_len = R(0.0), total_spd = R(0.0);
                    real_t prev_p[3], prev_v[3];
                    for (int w = 0; w < wp_n; ++w) {{
                        int bi = ten_wp_b[wp_s + w];
                        const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                        real_t qb[4] = {{xk(bi,3), xk(bi,4), xk(bi,5), xk(bi,6)}};
                        real_t arm[3]; qrot(qb, lp, arm);
                        real_t cur_p[3] = {{xk(bi,0)+arm[0], xk(bi,1)+arm[1], xk(bi,2)+arm[2]}};
                        real_t wb[3] = {{vk(bi,3), vk(bi,4), vk(bi,5)}};
                        real_t wxr[3]; cross3(wb, arm, wxr);
                        real_t cur_v[3] = {{vk(bi,0)+wxr[0], vk(bi,1)+wxr[1], vk(bi,2)+wxr[2]}};
                        if (w > 0) {{
                            real_t dl[3] = {{cur_p[0]-prev_p[0], cur_p[1]-prev_p[1], cur_p[2]-prev_p[2]}};
                            real_t sl = norm3(dl), inv = R(1.0) / r_max(sl, EPS_NORM);
                            real_t dh[3] = {{dl[0]*inv, dl[1]*inv, dl[2]*inv}};
                            real_t dv[3] = {{cur_v[0]-prev_v[0], cur_v[1]-prev_v[1], cur_v[2]-prev_v[2]}};
                            total_len += sl; total_spd += dot3(dv, dh);
                        }}
                        for (int c = 0; c < 3; ++c) {{ prev_p[c] = cur_p[c]; prev_v[c] = cur_v[c]; }}
                    }}
                    real_t ext = total_len - rest_l;
                    real_t c_eff = c_ten + R(12.0) * c_mu;
                    if (ext < R(0.0)) continue;
                    real_t ten_raw = k_ten * ext + c_eff * total_spd;
                    if (ten_raw <= R(0.0)) continue;
                    real_t cap_fac = r_exp(-c_mu * pull_frac);
                    real_t ten_eff = ten_raw * cap_fac;

                    // Pull back Pass 2 (waypoint forces & torques)
                    real_t bar_ten_eff = BCUR(FG_SO_TEN + orig_tid);
                    int prev_bi = -1;
                    real_t prev_arm[3], prev_q[4];
                    const real_t* prev_lp = nullptr;
                    for (int w = 0; w < wp_n; ++w) {{
                        int bi = ten_wp_b[wp_s + w];
                        const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                        real_t qb[4] = {{xk(bi,3), xk(bi,4), xk(bi,5), xk(bi,6)}};
                        real_t arm[3]; qrot(qb, lp, arm);
                        real_t cur_p[3] = {{xk(bi,0)+arm[0], xk(bi,1)+arm[1], xk(bi,2)+arm[2]}};
                        if (w > 0) {{
                            real_t dl[3] = {{cur_p[0]-prev_p[0], cur_p[1]-prev_p[1], cur_p[2]-prev_p[2]}};
                            real_t sl = norm3(dl), inv = R(1.0) / r_max(sl, EPS_NORM);
                            real_t dh[3] = {{dl[0]*inv, dl[1]*inv, dl[2]*inv}};
                            real_t fk[3] = {{ten_eff*dh[0], ten_eff*dh[1], ten_eff*dh[2]}};

                            real_t bar_fk[3] = {{
                                h*(lam_at(prev_bi,0) - lam_at(bi,0)),
                                h*(lam_at(prev_bi,1) - lam_at(bi,1)),
                                h*(lam_at(prev_bi,2) - lam_at(bi,2))
                            }};
                            real_t bar_ta[3] = {{h*lam_at(prev_bi,3), h*lam_at(prev_bi,4), h*lam_at(prev_bi,5)}};
                            real_t bar_tb[3] = {{-h*lam_at(bi,3), -h*lam_at(bi,4), -h*lam_at(bi,5)}};
                            real_t bar_pa_arm[3] = {{R(0.0)}}, bar_ca_arm[3] = {{R(0.0)}};
                            cross3_bwd(prev_arm, fk, bar_ta, bar_pa_arm, bar_fk);
                            cross3_bwd(arm, fk, bar_tb, bar_ca_arm, bar_fk);

                            bar_ten_eff += dot3(bar_fk, dh);
                            real_t bar_dh[3] = {{ten_eff*bar_fk[0], ten_eff*bar_fk[1], ten_eff*bar_fk[2]}};
                            real_t bar_dl[3] = {{R(0.0)}};
                            unit3_bwd(dl, dh, bar_dh, bar_dl);
                            for (int c = 0; c < 3; ++c) {{
                                BPREV_ADD(FG_SO_X + bi*7 + c, bar_dl[c]);
                                BPREV_ADD(FG_SO_X + prev_bi*7 + c, -bar_dl[c]);
                                bar_ca_arm[c] += bar_dl[c];
                                bar_pa_arm[c] -= bar_dl[c];
                            }}
                            real_t bqa[4] = {{R(0.0)}}, bqb[4] = {{R(0.0)}}, dum3[3] = {{R(0.0)}};
                            qrot_bwd(prev_q, prev_lp, bar_pa_arm, bqa, dum3);
                            qrot_bwd(qb, lp, bar_ca_arm, bqb, dum3);
                            for (int c = 0; c < 4; ++c) {{
                                BPREV_ADD(FG_SO_X + prev_bi*7 + 3 + c, bqa[c]);
                                BPREV_ADD(FG_SO_X + bi*7 + 3 + c, bqb[c]);
                            }}
                        }}
                        prev_bi = bi; prev_lp = lp;
                        for (int c = 0; c < 3; ++c) {{ prev_p[c] = cur_p[c]; prev_arm[c] = arm[c]; }}
                        for (int c = 0; c < 4; ++c) prev_q[c] = qb[c];
                    }}

                    real_t bar_ten_raw = bar_ten_eff * cap_fac;
                    bar_pull_frac += bar_ten_eff * ten_eff * (-c_mu);
                    real_t bar_tot_len = bar_ten_raw * k_ten;
                    bar_takeup += bar_ten_raw * k_ten;
                    real_t bar_tot_spd = bar_ten_raw * c_eff;

                    // Pull back Pass 1 (total_len & total_spd over segments)
                    prev_bi = -1;
                    real_t prev_w[3];
                    for (int w = 0; w < wp_n; ++w) {{
                        int bi = ten_wp_b[wp_s + w];
                        const real_t* lp = ten_wp_l + (wp_s + w) * 3;
                        real_t qb[4] = {{xk(bi,3), xk(bi,4), xk(bi,5), xk(bi,6)}};
                        real_t arm[3]; qrot(qb, lp, arm);
                        real_t cur_p[3] = {{xk(bi,0)+arm[0], xk(bi,1)+arm[1], xk(bi,2)+arm[2]}};
                        real_t wb[3] = {{vk(bi,3), vk(bi,4), vk(bi,5)}};
                        real_t wxr[3]; cross3(wb, arm, wxr);
                        real_t cur_v[3] = {{vk(bi,0)+wxr[0], vk(bi,1)+wxr[1], vk(bi,2)+wxr[2]}};
                        if (w > 0) {{
                            real_t dl[3] = {{cur_p[0]-prev_p[0], cur_p[1]-prev_p[1], cur_p[2]-prev_p[2]}};
                            real_t sl = norm3(dl), inv = R(1.0) / r_max(sl, EPS_NORM);
                            real_t dh[3] = {{dl[0]*inv, dl[1]*inv, dl[2]*inv}};
                            real_t dv[3] = {{cur_v[0]-prev_v[0], cur_v[1]-prev_v[1], cur_v[2]-prev_v[2]}};

                            real_t bar_dv[3] = {{bar_tot_spd*dh[0], bar_tot_spd*dh[1], bar_tot_spd*dh[2]}};
                            real_t bar_dh[3] = {{bar_tot_spd*dv[0], bar_tot_spd*dv[1], bar_tot_spd*dv[2]}};
                            real_t bar_dl[3] = {{bar_tot_len*dh[0], bar_tot_len*dh[1], bar_tot_len*dh[2]}};
                            unit3_bwd(dl, dh, bar_dh, bar_dl);

                            real_t bar_pa_arm[3] = {{-bar_dl[0], -bar_dl[1], -bar_dl[2]}};
                            real_t bar_ca_arm[3] = {{ bar_dl[0],  bar_dl[1],  bar_dl[2]}};
                            real_t bwa[3] = {{R(0.0)}}, bwb[3] = {{R(0.0)}};
                            real_t n_bdv[3] = {{-bar_dv[0], -bar_dv[1], -bar_dv[2]}};
                            cross3_bwd(prev_w, prev_arm, n_bdv, bwa, bar_pa_arm);
                            cross3_bwd(wb, arm, bar_dv, bwb, bar_ca_arm);

                            for (int c = 0; c < 3; ++c) {{
                                BPREV_ADD(FG_SO_X + bi*7 + c, bar_dl[c]);
                                BPREV_ADD(FG_SO_X + prev_bi*7 + c, -bar_dl[c]);
                                BPREV_ADD(FG_SO_V + bi*6 + c, bar_dv[c]);
                                BPREV_ADD(FG_SO_V + prev_bi*6 + c, -bar_dv[c]);
                                BPREV_ADD(FG_SO_V + bi*6 + 3 + c, bwb[c]);
                                BPREV_ADD(FG_SO_V + prev_bi*6 + 3 + c, bwa[c]);
                            }}
                            real_t bqa[4] = {{R(0.0)}}, bqb[4] = {{R(0.0)}}, dum3[3] = {{R(0.0)}};
                            qrot_bwd(prev_q, prev_lp, bar_pa_arm, bqa, dum3);
                            qrot_bwd(qb, lp, bar_ca_arm, bqb, dum3);
                            for (int c = 0; c < 4; ++c) {{
                                BPREV_ADD(FG_SO_X + prev_bi*7 + 3 + c, bqa[c]);
                                BPREV_ADD(FG_SO_X + bi*7 + 3 + c, bqb[c]);
                            }}
                        }}
                        prev_bi = bi; prev_lp = lp;
                        for (int c = 0; c < 3; ++c) {{ prev_p[c] = cur_p[c]; prev_v[c] = cur_v[c]; prev_arm[c] = arm[c]; prev_w[c] = wb[c]; }}
                        for (int c = 0; c < 4; ++c) prev_q[c] = qb[c];
                    }}
                }}

                // Pull back servo dynamics for group g
                real_t bar_sv_vel = R(0.0);
                if (sv_vel > R(0.0)) {{
                    real_t sech2_p = r_max(R(1.0) - pull_frac * pull_frac, R(0.0));
                    bar_sv_vel = bar_pull_frac * (sech2_p / R(0.35));
                }}
                real_t d_takeup = R(0.0);
                if (dmode == 0 || (dmode == 1 && sv_new <= alpha_w)) {{
                    real_t ch2 = r_sqrt(r_max(gd * gd + r * r - R(2.0) * gd * r * r_cos(sv_new), R(1e-18)));
                    d_takeup = (gd * r * r_sin(sv_new)) / ch2;
                }} else if (dmode == 1 || dmode == 2) {{
                    d_takeup = r;
                }} else {{
                    d_takeup = R(1.0);
                }}
                real_t bar_sv_new = BCUR(FG_SO_ACT + act_id) + bar_takeup * d_takeup;
                real_t bar_sv = bar_sv_new;
                real_t bar_inc = bar_sv_new + bar_sv_vel / h;
                real_t bar_inc0 = bar_inc * derate;
                real_t bar_load = (inc0 > R(0.0) && u_der > R(0.0) && u_der < R(1.0)) ? (bar_inc * inc0 * (R(-1.0) / tlim_s)) : R(0.0);
                if (bar_load != R(0.0)) {{
                    real_t g_t = bar_load * lever * exp_cap;
                    for (int k = 0; k < tid_count; ++k) {{
                        int orig_tid = ten_meta_i[(tid_start + k) * 3 + 2];
                        BPREV_ADD(FG_SO_TEN + orig_tid, g_t);
                    }}
                    if (dmode == 0 || dmode == 1) {{
                        real_t s_sv = r_sin(sv), c_sv = r_cos(sv);
                        real_t raw_lev = r * gd * ((dmode == 0) ? r_abs(s_sv) : s_sv) / chord0;
                        bool lev_act = (dmode == 0) ? (raw_lev < r && r_abs(s_sv) > R(1e-9)) : (sv <= alpha_w);
                        if (lev_act) {{
                            real_t sgn_s = (dmode == 0) ? r_sign(s_sv) : R(1.0);
                            real_t d_ch0 = (gd * r * s_sv) / chord0;
                            real_t num_v = (dmode == 0) ? r_abs(s_sv) : s_sv;
                            real_t d_lev = r * gd * (sgn_s * c_sv * chord0 - num_v * d_ch0) / (chord0 * chord0);
                            bar_sv += bar_load * ten_sum * exp_cap * d_lev;
                        }}
                    }}
                }}
                real_t eff_abs = r_abs(raw_err) - db;
                real_t bar_raw_err = ((db <= R(0.0) ? (r_abs(raw_err) < s_max) : (eff_abs > R(0.0) && eff_abs < s_max))) ? bar_inc0 : R(0.0);
                ws_gtgt[(int64_t)act_id * S + e] += bar_raw_err;
                bar_sv -= bar_raw_err;
                BPREV_ADD(FG_SO_ACT + act_id, bar_sv);
            }}
#endif

            real_t* tmp_ws = bar_cur; bar_cur = bar_prev; bar_prev = tmp_ws;
        }}

#if FG_N_ACT > 0
        for (int a = 0; a < FG_N_ACT; ++a) out_gact_tgt[base_tc * FG_N_ACT + a] = ws_gtgt[(int64_t)a * S + e];
#endif
    }}

    // Write initial-state gradients (AoS)
    for (int i = 0; i < FG_D * 7; ++i) out_gx0[(int64_t)e * (FG_D * 7) + i] = bar_cur[(int64_t)(FG_SO_X + i) * S + e];
    for (int i = 0; i < FG_D * 6; ++i) out_gv0[(int64_t)e * (FG_D * 6) + i] = bar_cur[(int64_t)(FG_SO_V + i) * S + e];
#if FG_N_ACT > 0
    for (int a = 0; a < FG_N_ACT; ++a) out_gact0[(int64_t)e * FG_N_ACT + a] = bar_cur[(int64_t)(FG_SO_ACT + a) * S + e];
#endif
#if FG_N_TENDONS > 0
    for (int t = 0; t < FG_N_TENDONS; ++t) out_gten0[(int64_t)e * FG_N_TENDONS + t] = bar_cur[(int64_t)(FG_SO_TEN + t) * S + e];
#endif
#if FG_N_SITES > 0
    for (int m = 0; m < FG_N_SITES; ++m) {{
        out_grut0[(int64_t)e * FG_N_SITES + m] = bar_cur[(int64_t)(FG_SO_RUT + m) * S + e];
        out_gspin0[(int64_t)e * FG_N_SITES + m] = bar_cur[(int64_t)(FG_SO_SPIN + m) * S + e];
        out_gangle0[(int64_t)e * FG_N_SITES + m] = bar_cur[(int64_t)(FG_SO_ANGLE + m) * S + e];
        out_gplay0[(int64_t)e * FG_N_SITES + m] = bar_cur[(int64_t)(FG_SO_PLAY + m) * S + e];
    }}
    for (int i = 0; i < FG_N_SITES * 3; ++i) out_gmem0[(int64_t)e * (FG_N_SITES * 3) + i] = bar_cur[(int64_t)(FG_SO_MEM + i) * S + e];
#endif

    // Write physical parameter gradients (respecting positivity clamp guards)
    out_gparams[(int64_t)e * 4 + DP_BEAM_E]     = (raw_e  > DP_MIN_SCALE) ? g_beam_E     : R(0.0);
    out_gparams[(int64_t)e * 4 + DP_BODY_MASS]  = (raw_m  > DP_MIN_SCALE) ? g_body_mass  : R(0.0);
    out_gparams[(int64_t)e * 4 + DP_CONTACT_MU] = (raw_mu > DP_MIN_SCALE) ? g_contact_mu : R(0.0);
    out_gparams[(int64_t)e * 4 + DP_JOINT_KP]   = (raw_kp > DP_MIN_SCALE) ? g_joint_kp   : R(0.0);
}}
"""


# ---------------------------------------------------------------------------
# Native torch.autograd.Function Wrapper
# ---------------------------------------------------------------------------
class _FlexGraphDiffRolloutFn(torch.autograd.Function):
    """Native ``torch.autograd.Function`` backed by NVRTC forward-tape & IFT adjoint kernels."""

    @staticmethod
    def forward(
        ctx,
        sim: FlexGraphDiffGpuSolver,
        substeps_per_step: int,
        x0: torch.Tensor,
        v0: torch.Tensor,
        act0: torch.Tensor,
        ten0: torch.Tensor,
        rut0: torch.Tensor,
        mem0: torch.Tensor,
        spin0: torch.Tensor,
        angle0: torch.Tensor,
        play0: torch.Tensor,
        act_targets: torch.Tensor,
        diff_params: torch.Tensor,
    ):
        B = int(x0.size(0))
        T_ctrl = int(act_targets.size(1))
        sub = int(substeps_per_step)
        N_sub = T_ctrl * sub
        if B != sim.batch:
            raise ValueError(f'Batch mismatch: FlexGraphDiffGpuSolver(batch={sim.batch}) vs input B={B}')
        if T_ctrl < 1 or sub < 1:
            raise ValueError(f'T_ctrl ({T_ctrl}) and substeps_per_step ({sub}) must be >= 1')

        D, N_act, N_ten, M = sim.D, sim.n_actuators, sim.n_tendons, sim.n_sites
        dev, dt_t = sim.device, sim.dtype
        expected = (
            ('x0', x0, (B, D, 7)),
            ('v0', v0, (B, D, 6)),
            ('act_state0', act0, (B, N_act)),
            ('ten_tens0', ten0, (B, N_ten)),
            ('rut0', rut0, (B, M)),
            ('mem0', mem0, (B, M, 3)),
            ('spin0', spin0, (B, M)),
            ('angle0', angle0, (B, M)),
            ('play0', play0, (B, M)),
            ('act_targets', act_targets, (B, T_ctrl, N_act)),
            ('diff_params', diff_params, (B, 4)),
        )
        for name, t, shp in expected:
            if tuple(t.shape) != shp:
                raise ValueError(f'{name} must have shape {shp}, got {tuple(t.shape)}')
            if t.device != dev:
                raise ValueError(f'{name} must be on device {dev}, got {t.device}')
            if t.dtype != dt_t:
                raise ValueError(f'{name} must have dtype {dt_t}, got {t.dtype}')

        x0_c = x0.contiguous()
        v0_c = v0.contiguous()
        act0_c = act0.contiguous()
        ten0_c = ten0.contiguous()
        rut0_c = rut0.contiguous()
        mem0_c = mem0.contiguous()
        spin0_c = spin0.contiguous()
        angle0_c = angle0.contiguous()
        play0_c = play0.contiguous()
        tgt_c = act_targets.contiguous()
        dp_c = diff_params.contiguous()

        S = sim._soa_stride
        tape_state = torch.empty((N_sub + 1, sim._state_sz, S), device=dev, dtype=dt_t)
        tape_schur = torch.empty((N_sub, sim._schur_tri, S), device=dev, dtype=dt_t)
        tape_beam_f = torch.empty((N_sub, sim._beam_f_sz, S), device=dev, dtype=dt_t)

        out_x_traj = torch.empty((B, T_ctrl, D, 7), device=dev, dtype=dt_t)
        out_v_traj = torch.empty((B, T_ctrl, D, 6), device=dev, dtype=dt_t)
        out_act_traj = torch.empty((B, T_ctrl, N_act), device=dev, dtype=dt_t)
        out_ten_end = torch.empty((B, N_ten), device=dev, dtype=dt_t)
        out_rut_end = torch.empty((B, M), device=dev, dtype=dt_t)
        out_mem_end = torch.empty((B, M, 3), device=dev, dtype=dt_t)
        out_spin_end = torch.empty((B, M), device=dev, dtype=dt_t)
        out_angle_end = torch.empty((B, M), device=dev, dtype=dt_t)
        out_play_end = torch.empty((B, M), device=dev, dtype=dt_t)
        out_failed = torch.empty((B,), device=dev, dtype=torch.uint8)

        c_real = ctypes.c_double if dt_t == torch.float64 else ctypes.c_float
        blocks = (B + sim.BLOCK_THREADS - 1) // sim.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(S),
            ctypes.c_int(T_ctrl),
            ctypes.c_int(sub),
            c_real(sim.dt),
            c_real(sim.self_contact_stiffness),
            c_real(sim.body_collision_k),
            c_real(sim.body_collision_c),
            c_real(sim.body_collision_mu),
            *sim._static_ptrs,
            _ptr(x0_c), _ptr(v0_c), _ptr(act0_c), _ptr(ten0_c),
            _ptr(rut0_c), _ptr(mem0_c), _ptr(spin0_c), _ptr(angle0_c), _ptr(play0_c),
            _ptr(tgt_c), _ptr(dp_c),
            _ptr(tape_state), _ptr(tape_schur), _ptr(tape_beam_f),
            _ptr(sim._ws_rhs), _ptr(sim._ws_int_K), _ptr(sim._ws_p), _ptr(sim._ws_schur_r),
            _ptr(out_x_traj), _ptr(out_v_traj), _ptr(out_act_traj),
            _ptr(out_ten_end), _ptr(out_rut_end), _ptr(out_mem_end),
            _ptr(out_spin_end), _ptr(out_angle_end), _ptr(out_play_end),
            _ptr(out_failed),
        ]
        sim._mod.launch('flexgraph_diff_fwd_kernel', (blocks, 1, 1), (sim.BLOCK_THREADS, 1, 1), args)

        failed_bool = out_failed != 0
        sim.last_failed = failed_bool
        sim.failed_mask = failed_bool

        ctx.sim = sim
        ctx.T_ctrl = T_ctrl
        ctx.substeps_per_step = sub
        ctx.save_for_backward(tgt_c, dp_c, tape_state, tape_schur, tape_beam_f, out_failed)

        return (
            out_x_traj,
            out_v_traj,
            out_act_traj,
            out_ten_end,
            out_rut_end,
            out_mem_end,
            out_spin_end,
            out_angle_end,
            out_play_end,
        )

    @staticmethod
    def backward(
        ctx,
        grad_x_traj: torch.Tensor | None,
        grad_v_traj: torch.Tensor | None,
        grad_act_traj: torch.Tensor | None,
        grad_ten_end: torch.Tensor | None,
        grad_rut_end: torch.Tensor | None,
        grad_mem_end: torch.Tensor | None,
        grad_spin_end: torch.Tensor | None,
        grad_angle_end: torch.Tensor | None,
        grad_play_end: torch.Tensor | None,
    ):
        sim: FlexGraphDiffGpuSolver = ctx.sim
        T_ctrl: int = ctx.T_ctrl
        sub: int = ctx.substeps_per_step
        tgt_c, dp_c, tape_state, tape_schur, tape_beam_f, out_failed = ctx.saved_tensors

        B, S = sim.batch, sim._soa_stride
        D, N_act, N_ten, M = sim.D, sim.n_actuators, sim.n_tendons, sim.n_sites
        dev, dt_t = sim.device, sim.dtype

        gx_c = None if grad_x_traj is None else grad_x_traj.contiguous()
        gv_c = None if grad_v_traj is None else grad_v_traj.contiguous()
        gact_c = None if grad_act_traj is None else grad_act_traj.contiguous()
        gten_c = None if grad_ten_end is None else grad_ten_end.contiguous()
        grut_c = None if grad_rut_end is None else grad_rut_end.contiguous()
        gmem_c = None if grad_mem_end is None else grad_mem_end.contiguous()
        gspin_c = None if grad_spin_end is None else grad_spin_end.contiguous()
        gangle_c = None if grad_angle_end is None else grad_angle_end.contiguous()
        gplay_c = None if grad_play_end is None else grad_play_end.contiguous()

        out_gx0 = torch.empty((B, D, 7), device=dev, dtype=dt_t)
        out_gv0 = torch.empty((B, D, 6), device=dev, dtype=dt_t)
        out_gact0 = torch.empty((B, N_act), device=dev, dtype=dt_t)
        out_gten0 = torch.empty((B, N_ten), device=dev, dtype=dt_t)
        out_grut0 = torch.empty((B, M), device=dev, dtype=dt_t)
        out_gmem0 = torch.empty((B, M, 3), device=dev, dtype=dt_t)
        out_gspin0 = torch.empty((B, M), device=dev, dtype=dt_t)
        out_gangle0 = torch.empty((B, M), device=dev, dtype=dt_t)
        out_gplay0 = torch.empty((B, M), device=dev, dtype=dt_t)
        out_gact_tgt = torch.empty((B, T_ctrl, N_act), device=dev, dtype=dt_t)
        out_gparams = torch.empty((B, 4), device=dev, dtype=dt_t)

        c_real = ctypes.c_double if dt_t == torch.float64 else ctypes.c_float
        blocks = (B + sim.BLOCK_THREADS - 1) // sim.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(S),
            ctypes.c_int(T_ctrl),
            ctypes.c_int(sub),
            c_real(sim.dt),
            c_real(sim.self_contact_stiffness),
            c_real(sim.body_collision_k),
            c_real(sim.body_collision_c),
            c_real(sim.body_collision_mu),
            *sim._static_ptrs,
            _ptr(tgt_c), _ptr(dp_c),
            _ptr(tape_state), _ptr(tape_schur), _ptr(tape_beam_f), _ptr(out_failed),
            _ptr(gx_c), _ptr(gv_c), _ptr(gact_c),
            _ptr(gten_c), _ptr(grut_c), _ptr(gmem_c), _ptr(gspin_c), _ptr(gangle_c), _ptr(gplay_c),
            _ptr(sim._bar_ws_a), _ptr(sim._bar_ws_b),
            _ptr(sim._ws_rhs), _ptr(sim._ws_p), _ptr(sim._ws_schur_r), _ptr(sim._ws_gtgt),
            _ptr(out_gx0), _ptr(out_gv0), _ptr(out_gact0), _ptr(out_gten0),
            _ptr(out_grut0), _ptr(out_gmem0), _ptr(out_gspin0), _ptr(out_gangle0), _ptr(out_gplay0),
            _ptr(out_gact_tgt), _ptr(out_gparams),
        ]
        sim._mod.launch('flexgraph_diff_bwd_kernel', (blocks, 1, 1), (sim.BLOCK_THREADS, 1, 1), args)

        return (
            None,  # sim
            None,  # substeps_per_step
            out_gx0,
            out_gv0,
            out_gact0,
            out_gten0,
            out_grut0,
            out_gmem0,
            out_gspin0,
            out_gangle0,
            out_gplay0,
            out_gact_tgt,
            out_gparams,
        )


# ---------------------------------------------------------------------------
# Universal Differentiable FlexGraph NVRTC GPU Solver Class
# ---------------------------------------------------------------------------
class FlexGraphDiffGpuSolver:
    """Universal topology-driven differentiable NVRTC GPU solver for ANY ``RigidFlexGraph``."""

    BLOCK_THREADS: int = 64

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
    ) -> None:
        if not is_diff_gpu_available():
            raise RuntimeError('CUDA GPU + NVRTC driver runtime required for FlexGraphDiffGpuSolver')
        if batch < 1 or not (0.0 < dt <= 0.01):
            raise ValueError(f'Invalid batch ({batch}) or dt ({dt})')

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
        if dtype not in (torch.float64, torch.float32):
            raise ValueError(f'FlexGraphDiffGpuSolver supports float64 or float32, got {dtype}')

        global _NEXT_SOLVER_UID
        _NEXT_SOLVER_UID += 1
        self._const_uid: int = _NEXT_SOLVER_UID

        self.graph = graph
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = dev
        self.dtype = dtype
        self.active_backend: str = 'diff_gpu_nvrtc'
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
        self.fixed_mask = torch.tensor([b.fixed for b in graph.bodies], device=dev, dtype=torch.bool)
        self.free_body_ids = torch.where(~self.fixed_mask)[0]
        self.n_free = int(self.free_body_ids.numel())

        # Optional CondensedBundleRom bundles
        self.rom_bundles: list[CondensedBundleRom] = []
        rom_beam_ids: set[int] = set()
        for rg in getattr(graph, 'rom_groups', ()):
            if rg.enabled and rg.body_a >= 0 and rg.body_b >= 0 and rg.beam_indices:
                self.rom_bundles.append(CondensedBundleRom(rg, graph, device=torch.device('cpu'), dtype=torch.float64))
                rom_beam_ids.update(int(idx) for idx in rg.beam_indices)

        # Exact global node ordering matching FlexGraphGpuSolver & GraphSchurSolver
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

        # 1. Body metadata & mass matrices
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

        self._body_meta_i = torch.tensor(
            [1 if b.fixed else 0 for b in graph.bodies]
            + free_map + free_ids + pair_id_of + pair_slot_of + pair_bodies_flat,
            device=dev, dtype=torch.int32,
        )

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

        rest_t64 = torch.tensor(poses, dtype=torch.float64)
        self.rest_x = rest_t64.to(device=dev, dtype=dt_t).contiguous()
        rest_flat = [float(v) for row in poses for v in row]
        self._body_static_f = torch.tensor(
            [float(grav_src[0]), float(grav_src[1]), float(grav_src[2])]
            + mass_s + ra_list + inert_flat + com_flat + rest_flat,
            device=dev, dtype=dt_t,
        )
        self._base_body_mass = pm_cpu.reshape(-1).to(device=dev, dtype=dt_t).contiguous()

        # 2. Material table & differentiable SDF codegen
        mats = self.world.materials
        mat_flat: list[float] = []
        for m in mats:
            mat_flat.extend([
                float(m.hc_k), float(m.hc_alpha), float(m.soil_exp), float(m.unload_ratio),
                float(m.rut_relax_m), float(m.rut_lat_k), float(m.mu_scale),
                float(m.linear_kn), float(m.linear_cn),
            ])
        self._mat_table_f = torch.tensor(mat_flat if mat_flat else [0.0] * 9, device=dev, dtype=dt_t)
        sdf_cg = _DiffSdfCodegen()
        sdf_code, sdf_vals = sdf_cg.emit(self.world)
        self._sdf_buf = torch.tensor(sdf_vals, device=dev, dtype=dt_t)

        # 3. Beams & elements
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
                u_r = torch.cat((
                    quat_rotate(inv_r, p_pair[0] - center),
                    quat_log(quat_mul(inv_r, q0)),
                    quat_rotate(inv_r, p_pair[1] - center),
                    quat_log(quat_mul(inv_r, q1)),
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

        # 5. Tendon descriptors
        by_act: dict[int, list[int]] = {}
        for tid, ten in enumerate(graph.tendons):
            by_act.setdefault(int(ten.actuator_idx), []).append(tid)
        ten_grp_i: list[int] = []
        ten_grp_f: list[float] = []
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

        # 7. Contact sites & non-adjacent rigid-body collision pairs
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

        def _site_vec(vals: list[float]) -> torch.Tensor:
            return torch.tensor(vals if vals else [0.0], device=dev, dtype=dt_t)

        self._base_site_muf = _site_vec([s.mu_fwd for s in graph.contact_sites])
        self._base_site_mur = _site_vec([s.mu_rev for s in graph.contact_sites])
        self._base_site_mul = _site_vec([s.mu_lat for s in graph.contact_sites])
        self._base_site_roll = _site_vec([s.rolling for s in graph.contact_sites])
        self._base_site_backlash = _site_vec([s.backlash_rad for s in graph.contact_sites])
        self._base_site_statr = _site_vec([s.static_mu_ratio for s in graph.contact_sites])
        self._base_site_clutch = _site_vec([float(getattr(s, 'clutch_drag_nm', 0.0)) for s in graph.contact_sites])

        adj_pairs: set[tuple[int, int]] = set()
        for jt in graph.joints:
            if int(jt.body_a) >= 0 and int(jt.body_b) >= 0:
                adj_pairs.add((min(int(jt.body_a), int(jt.body_b)), max(int(jt.body_a), int(jt.body_b))))
        for bm in graph.beams:
            if int(bm.body_b) >= 0:
                adj_pairs.add((min(int(bm.body_a), int(bm.body_b)), max(int(bm.body_a), int(bm.body_b))))
        bc_pairs: list[tuple[int, int]] = []
        bc_radii: list[float] = []
        if self.enable_body_collision:
            for i in range(P):
                ri = float(graph.bodies[i].collision_radius_m)
                if ri <= 0.0:
                    continue
                for j in range(i + 1, P):
                    rj = float(graph.bodies[j].collision_radius_m)
                    if rj <= 0.0 or (graph.bodies[i].fixed and graph.bodies[j].fixed):
                        continue
                    if (i, j) not in adj_pairs:
                        bc_pairs.append((i, j))
                        bc_radii.extend([ri, rj])
        n_bc_pairs = len(bc_pairs)
        self._bc_pairs_i = torch.tensor(
            [v for pair in bc_pairs for v in pair] if bc_pairs else [0, 0], device=dev, dtype=torch.int32
        )
        self._bc_radii_f = torch.tensor(bc_radii if bc_radii else [0.0, 0.0], device=dev, dtype=dt_t)

        # 8. Compile & cache topology-specialized forward+backward NVRTC module
        use_fp64 = (dt_t == torch.float64)
        M = self.n_sites
        src = _generate_diff_cuda_source(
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
            sdf_code=sdf_code,
        )
        src_hash = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
        mod_key = f'fg_diff_{"fp64" if use_fp64 else "fp32"}_{src_hash}'
        mod = _DIFF_MODULE_CACHE.get(mod_key)
        if mod is None:
            opts: tuple[str, ...] = () if use_fp64 else ('--use_fast_math',)
            mod = NvrtcModule(src, mod_key, extra_opts=opts, use_cache=True)
            mod.func('flexgraph_diff_fwd_kernel')
            mod.func('flexgraph_diff_bwd_kernel')
            _DIFF_MODULE_CACHE[mod_key] = mod
        self._mod = mod
        self.topology_hash: str = src_hash

        # 9. Allocate coalesced warp-aligned SoA scratch workspaces (never aliased across live ctx tapes!)
        self._soa_stride: int = ((B + 31) // 32) * 32
        S = self._soa_stride
        n_free_dof = 6 * self.n_free
        self._schur_tri: int = (n_pairs * 78) if route_pairs else max(n_free_dof * (n_free_dof + 1) // 2, 1)
        self._state_sz: int = max(D * 13 + self.n_actuators + self.n_tendons + M * 7, 1)
        self._beam_f_sz: int = max(self.n_int * 93, 1)

        self._ws_rhs = torch.empty((D * 6, S), device=dev, dtype=dt_t)
        self._ws_int_K = torch.empty((max(self.n_int * 6, 1), S), device=dev, dtype=dt_t)
        self._ws_p = torch.empty((max(self.n_int * 6, 1), S), device=dev, dtype=dt_t)
        self._ws_schur_r = torch.empty((max(n_free_dof, 1), S), device=dev, dtype=dt_t)
        self._ws_gtgt = torch.empty((max(self.n_actuators, 1), S), device=dev, dtype=dt_t)
        self._bar_ws_a = torch.empty((self._state_sz, S), device=dev, dtype=dt_t)
        self._bar_ws_b = torch.empty((self._state_sz, S), device=dev, dtype=dt_t)

        self.last_failed = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.failed_mask = self.last_failed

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
            _ptr(self._base_body_mass),
            _ptr(self._base_site_muf), _ptr(self._base_site_mur), _ptr(self._base_site_mul),
            _ptr(self._base_site_roll), _ptr(self._base_site_backlash), _ptr(self._base_site_statr),
            _ptr(self._base_site_clutch),
        ]

    def default_diff_params(self, *, requires_grad: bool = False) -> torch.Tensor:
        """Return default ``[B, 4]`` differentiable physical scale tensor ``(1, 1, 1, 1)``."""
        t = torch.ones((self.batch, 4), device=self.device, dtype=self.dtype)
        if requires_grad:
            t.requires_grad_(True)
        return t

    def pack_diff_params(
        self,
        diff_params: torch.Tensor | None = None,
        *,
        beam_E_scale: torch.Tensor | float | None = None,
        body_mass_scale: torch.Tensor | float | None = None,
        contact_mu_scale: torch.Tensor | float | None = None,
        joint_kp_scale: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Assemble ``[B, 4]`` differentiable physical parameter tensor preserving autograd edges."""
        overrides = (beam_E_scale, body_mass_scale, contact_mu_scale, joint_kp_scale)
        if diff_params is not None and all(v is None for v in overrides):
            dp = diff_params.to(device=self.device, dtype=self.dtype)
            if dp.ndim == 1:
                return dp[None, :].expand(self.batch, 4).contiguous()
            return dp
        base = diff_params.to(device=self.device, dtype=self.dtype) if diff_params is not None else self.default_diff_params()
        if base.ndim == 1:
            base = base[None, :].expand(self.batch, 4)
        cols: list[torch.Tensor] = []
        for idx, ov in enumerate(overrides):
            if ov is None:
                cols.append(base[:, idx])
            elif isinstance(ov, torch.Tensor):
                col = ov.to(device=self.device, dtype=self.dtype)
                col = col.expand(self.batch) if col.ndim == 0 else col.reshape(self.batch)
                cols.append(col)
            else:
                cols.append(torch.full((self.batch,), float(ov), device=self.device, dtype=self.dtype))
        return torch.stack(cols, dim=-1).contiguous()

    def initial_state(
        self,
        *,
        settle_steps: int = 0,
        act_target: torch.Tensor | None = None,
        diff_params: torch.Tensor | None = None,
    ) -> DiffFlexGraphState:
        """Create rest (or settled) initial ``DiffFlexGraphState`` for ``self.batch`` environments."""
        B, dev, dt_t = self.batch, self.device, self.dtype
        state = DiffFlexGraphState(
            x=self.rest_x[None].repeat(B, 1, 1).contiguous(),
            v=torch.zeros((B, self.D, 6), device=dev, dtype=dt_t),
            act_state=torch.zeros((B, self.n_actuators), device=dev, dtype=dt_t),
            ten_tens=torch.zeros((B, self.n_tendons), device=dev, dtype=dt_t),
            rut=torch.zeros((B, self.n_sites), device=dev, dtype=dt_t),
            mem=torch.zeros((B, self.n_sites, 3), device=dev, dtype=dt_t),
            spin=torch.zeros((B, self.n_sites), device=dev, dtype=dt_t),
            angle=torch.zeros((B, self.n_sites), device=dev, dtype=dt_t),
            play=torch.zeros((B, self.n_sites), device=dev, dtype=dt_t),
        )
        n_set = int(settle_steps)
        if n_set > 0:
            with torch.no_grad():
                dp = self.pack_diff_params(diff_params)
                if act_target is None:
                    tgt = torch.zeros((B, 1, self.n_actuators), device=dev, dtype=dt_t)
                else:
                    tgt = torch.as_tensor(act_target, device=dev, dtype=dt_t)
                    if tgt.ndim == 1:
                        tgt = tgt[None, None, :].expand(B, 1, -1).contiguous()
                    elif tgt.ndim == 2:
                        tgt = tgt[:, None, :].contiguous()
                _, _, _, state = self.rollout_diff(state, tgt, dp, substeps_per_step=n_set)
            state = state.detach()
        return state

    def _coerce_state(self, state0: DiffFlexGraphState | tuple[torch.Tensor, torch.Tensor] | None) -> DiffFlexGraphState:
        if state0 is None:
            return self.initial_state()
        if isinstance(state0, DiffFlexGraphState):
            return state0
        if isinstance(state0, tuple) and len(state0) == 2:
            x0, v0 = state0
            base = self.initial_state()
            if int(x0.size(1)) == self.P and self.D > self.P:
                x_full = torch.cat((x0, base.x[:, self.P:]), dim=1)
                v_full = torch.cat((v0, base.v[:, self.P:]), dim=1)
            else:
                x_full, v_full = x0, v0
            return DiffFlexGraphState(
                x=x_full,
                v=v_full,
                act_state=base.act_state,
                ten_tens=base.ten_tens,
                rut=base.rut,
                mem=base.mem,
                spin=base.spin,
                angle=base.angle,
                play=base.play,
            )
        raise TypeError(f'Unsupported state0 type {type(state0).__name__}')

    def rollout_diff(
        self,
        state0: DiffFlexGraphState | tuple[torch.Tensor, torch.Tensor] | None,
        act_targets: torch.Tensor | None = None,
        diff_params: torch.Tensor | None = None,
        *,
        substeps_per_step: int = 1,
        steps: int | None = None,
        beam_E_scale: torch.Tensor | float | None = None,
        body_mass_scale: torch.Tensor | float | None = None,
        contact_mu_scale: torch.Tensor | float | None = None,
        joint_kp_scale: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, DiffFlexGraphState]:
        """Differentiable ``T``-step GPU rollout returning ``(x_traj, v_traj, act_traj, final_state)``."""
        st = self._coerce_state(state0)
        dp = self.pack_diff_params(
            diff_params,
            beam_E_scale=beam_E_scale,
            body_mass_scale=body_mass_scale,
            contact_mu_scale=contact_mu_scale,
            joint_kp_scale=joint_kp_scale,
        )
        if act_targets is None:
            T = int(steps) if steps is not None else 1
            tgt = torch.zeros((self.batch, T, self.n_actuators), device=self.device, dtype=self.dtype)
        else:
            tgt = act_targets
            if tgt.ndim == 2:
                tgt = tgt[None, :, :].expand(self.batch, int(tgt.size(0)), int(tgt.size(1))).contiguous()
            elif tgt.ndim == 1:
                tgt = tgt[None, None, :].expand(self.batch, 1, int(tgt.size(0))).contiguous()

        x_tr, v_tr, act_tr, ten_e, rut_e, mem_e, sp_e, ang_e, pl_e = _FlexGraphDiffRolloutFn.apply(
            self,
            int(substeps_per_step),
            st.x,
            st.v,
            st.act_state,
            st.ten_tens,
            st.rut,
            st.mem,
            st.spin,
            st.angle,
            st.play,
            tgt,
            dp,
        )
        final_state = DiffFlexGraphState(
            x=x_tr[:, -1],
            v=v_tr[:, -1],
            act_state=act_tr[:, -1],
            ten_tens=ten_e,
            rut=rut_e,
            mem=mem_e,
            spin=sp_e,
            angle=ang_e,
            play=pl_e,
        )
        return x_tr, v_tr, act_tr, final_state

    def step_diff(
        self,
        state0: DiffFlexGraphState | tuple[torch.Tensor, torch.Tensor] | None,
        act_target: torch.Tensor | None = None,
        diff_params: torch.Tensor | None = None,
        *,
        substeps: int = 1,
        beam_E_scale: torch.Tensor | float | None = None,
        body_mass_scale: torch.Tensor | float | None = None,
        contact_mu_scale: torch.Tensor | float | None = None,
        joint_kp_scale: torch.Tensor | float | None = None,
    ) -> DiffFlexGraphState:
        """Single differentiable control step (``substeps`` implicit substeps) returning ``DiffFlexGraphState``."""
        if act_target is None:
            tgt = torch.zeros((self.batch, 1, self.n_actuators), device=self.device, dtype=self.dtype)
        else:
            tgt = act_target
            if tgt.ndim == 1:
                tgt = tgt[None, None, :].expand(self.batch, 1, -1).contiguous()
            elif tgt.ndim == 2:
                tgt = tgt[:, None, :]
        _, _, _, final_state = self.rollout_diff(
            state0,
            tgt,
            diff_params,
            substeps_per_step=int(substeps),
            beam_E_scale=beam_E_scale,
            body_mass_scale=body_mass_scale,
            contact_mu_scale=contact_mu_scale,
            joint_kp_scale=joint_kp_scale,
        )
        return final_state
