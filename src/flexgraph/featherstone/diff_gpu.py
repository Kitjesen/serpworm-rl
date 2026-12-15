"""Differentiable Generalized-Coordinate Featherstone NVRTC Adjoint Solver (`flexgraph.featherstone.diff_gpu`).

Compiles any rigid ``ArticulationTree`` / ``RigidFlexGraph`` + ``ComposableSDFWorld`` into a paired
**Forward-Tape + Exact Analytical Reverse-Mode IFT/Adjoint** 1-thread-per-env SoA NVRTC GPU engine
(zero ``nvcc``, native ``sm_120`` CUBIN execution in both exact FP64 and fast FP32), wrapped in a
native ``torch.autograd.Function`` (``rollout_diff`` / ``step_diff``).

Key capabilities:
  * Compact generalized-coordinate SoA forward tape storing ``(q, qd)``, cached zero-fill branching
    sparse ``L^T D L`` factors of ``M_eff`` (zero re-factorization in backward!), and active contact
    / unilateral joint-limit descriptors & primal-dual impulses.
  * Exact analytical reverse-mode VJPs w.r.t.:
      - Actuator trajectories ``act_targets [B, T, n_act]``
      - Initial generalized state ``(q0, qd0)``
      - Per-env physical SysID scales ``diff_params [B, 4]`` =
        ``(mass_scale, mu_scale, kp_scale, kd_scale)``
  * Exact bit-level forward parity with ``FeatherstoneRefSolver`` / ``FeatherstoneGpuSolver`` when
    ``soft_cone_eps = 0.0`` (default), plus optional C-infinity smooth Coulomb cone (``soft_cone_eps > 0``).
  * Built-in ``FeatherstoneGpuSysId`` (millisecond parallel multi-start GPU system identification)
    and ``FeatherstoneShacDemo`` (first-order analytic-gradient SHAC locomotion / height-tracking).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import math
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from flexgraph.diff_gpu import (
    _DIFF_ADJOINT_CUH,
    _DiffSdfCodegen,
    quat_to_mat_diff,
)
from flexgraph.featherstone.tree import (
    ArticulationTree,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    compile_articulation_tree,
)
from flexgraph.gpu_nvrtc import (
    _load_common_cuh,
    _ptr,
    is_gpu_nvrtc_available,
)
from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import quat_mul, quat_rotate, unit
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import NvrtcModule

__all__ = [
    'FEATHERSTONE_DIFF_PARAM_NAMES',
    'DEFAULT_FEATHERSTONE_SYSID_BOUNDS',
    'DiffFeatherstoneState',
    'FeatherstoneDiffGpuSolver',
    'is_featherstone_diff_gpu_available',
    'FeatherstoneSysIdConfig',
    'FeatherstoneSysIdResult',
    'FeatherstoneGpuSysId',
    'FeatherstoneShacConfig',
    'FeatherstoneShacMetrics',
    'FeatherstoneShacResult',
    'FeatherstoneShacDemo',
]

FEATHERSTONE_DIFF_PARAM_NAMES: tuple[str, ...] = (
    'mass_scale',
    'mu_scale',
    'kp_scale',
    'kd_scale',
)

DEFAULT_FEATHERSTONE_SYSID_BOUNDS: dict[str, tuple[float, float]] = {
    'mass_scale': (0.45, 2.10),
    'mu_scale': (0.25, 2.20),
    'kp_scale': (0.40, 2.20),
    'kd_scale': (0.30, 2.50),
}

_FS_DIFF_MODULE_CACHE: dict[tuple[str, int], NvrtcModule] = {}
_NEXT_FS_DIFF_UID: int = 0


def is_featherstone_diff_gpu_available() -> bool:
    """Return True when a CUDA GPU and bundled NVRTC runtime are available."""
    return bool(is_gpu_nvrtc_available())


# ---------------------------------------------------------------------------
# Differentiable Generalized-Coordinate State Container
# ---------------------------------------------------------------------------
@dataclass
class DiffFeatherstoneState:
    """Generalized-coordinate Markov state ``(q, qd)`` of ``B`` parallel Featherstone robots."""

    q: torch.Tensor   # [B, n_q]
    qd: torch.Tensor  # [B, n_v]

    @property
    def batch(self) -> int:
        return int(self.q.size(0))

    def detach(self) -> DiffFeatherstoneState:
        return DiffFeatherstoneState(q=self.q.detach(), qd=self.qd.detach())

    def clone(self) -> DiffFeatherstoneState:
        return DiffFeatherstoneState(q=self.q.clone(), qd=self.qd.clone())

    def expand_batch(self, batch: int) -> DiffFeatherstoneState:
        b = int(batch)
        if self.batch == b:
            return self.clone()
        if self.batch != 1:
            raise ValueError(f'Can only expand from B=1, got B={self.batch}')
        return DiffFeatherstoneState(
            q=self.q.expand(b, -1).clone().contiguous(),
            qd=self.qd.expand(b, -1).clone().contiguous(),
        )

    def where_reset(self, mask: torch.Tensor, reset_state: DiffFeatherstoneState) -> DiffFeatherstoneState:
        m = mask[:, None]
        return DiffFeatherstoneState(
            q=torch.where(m, reset_state.q, self.q),
            qd=torch.where(m, reset_state.qd, self.qd),
        )


# ---------------------------------------------------------------------------
# Featherstone Spatial-Algebra Forward + Reverse-Mode CUDA Device Library
# ---------------------------------------------------------------------------
_FEATHERSTONE_SPATIAL_CUH = r"""
// ---------------------------------------------------------------------------
// Featherstone Spatial Plucker Forward & Exact Reverse-Mode Primitives
// Body-frame Plucker convention: motion = [omega(3), v_lin(3)], force = [tau(3), f_lin(3)]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mat3_mul_vec(const real_t M[9], const real_t v[3], real_t out[3]) {
    out[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    out[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    out[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

__device__ __forceinline__ void mat3T_mul_vec(const real_t M[9], const real_t v[3], real_t out[3]) {
    out[0] = M[0] * v[0] + M[3] * v[1] + M[6] * v[2];
    out[1] = M[1] * v[0] + M[4] * v[1] + M[7] * v[2];
    out[2] = M[2] * v[0] + M[5] * v[1] + M[8] * v[2];
}

__device__ __forceinline__ void mat3_outer_add(const real_t a[3], const real_t b[3], real_t M[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            M[r * 3 + c] += a[r] * b[c];
        }
    }
}

__device__ __forceinline__ void mat6_mul_vec(const real_t A[36], const real_t x[6], real_t y[6]) {
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        real_t s = R(0.0);
        #pragma unroll
        for (int c = 0; c < 6; ++c) s += A[r * 6 + c] * x[c];
        y[r] = s;
    }
}

__device__ __forceinline__ void plucker_motion_xform(
    const real_t E[9], const real_t r[3], const real_t v_p[6], real_t v_i[6]
) {
    real_t wxr[3];
    cross3(v_p, r, wxr);
    real_t t[3] = {v_p[3] + wxr[0], v_p[4] + wxr[1], v_p[5] + wxr[2]};
    mat3_mul_vec(E, v_p, v_i);
    mat3_mul_vec(E, t, v_i + 3);
}

__device__ __forceinline__ void plucker_motion_xform_bwd(
    const real_t E[9], const real_t r[3], const real_t v_p[6],
    const real_t bar_v_i[6],
    real_t bar_E[9], real_t bar_r[3], real_t bar_v_p[6]
) {
    real_t wxr[3];
    cross3(v_p, r, wxr);
    real_t t[3] = {v_p[3] + wxr[0], v_p[4] + wxr[1], v_p[5] + wxr[2]};

    real_t bw_p[3], bt[3];
    mat3T_mul_vec(E, bar_v_i, bw_p);
    mat3T_mul_vec(E, bar_v_i + 3, bt);
    mat3_outer_add(bar_v_i, v_p, bar_E);
    mat3_outer_add(bar_v_i + 3, t, bar_E);

    bar_v_p[0] += bw_p[0]; bar_v_p[1] += bw_p[1]; bar_v_p[2] += bw_p[2];
    bar_v_p[3] += bt[0];   bar_v_p[4] += bt[1];   bar_v_p[5] += bt[2];
    cross3_bwd(v_p, r, bt, bar_v_p, bar_r);
}

__device__ __forceinline__ void plucker_force_xform(
    const real_t E[9], const real_t r[3], const real_t f_i[6], real_t f_p[6]
) {
    real_t lin_p[3], tau_e[3], rxf[3];
    mat3T_mul_vec(E, f_i + 3, lin_p);
    mat3T_mul_vec(E, f_i, tau_e);
    cross3(r, lin_p, rxf);
    f_p[0] = tau_e[0] + rxf[0];
    f_p[1] = tau_e[1] + rxf[1];
    f_p[2] = tau_e[2] + rxf[2];
    f_p[3] = lin_p[0];
    f_p[4] = lin_p[1];
    f_p[5] = lin_p[2];
}

__device__ __forceinline__ void plucker_force_xform_bwd(
    const real_t E[9], const real_t r[3], const real_t f_i[6],
    const real_t bar_f_p[6],
    real_t bar_E[9], real_t bar_r[3], real_t bar_f_i[6]
) {
    real_t lin_p[3];
    mat3T_mul_vec(E, f_i + 3, lin_p);

    real_t bar_lin_p[3] = {bar_f_p[3], bar_f_p[4], bar_f_p[5]};
    cross3_bwd(r, lin_p, bar_f_p, bar_r, bar_lin_p);

    real_t bt_i[3], bl_i[3];
    mat3_mul_vec(E, bar_f_p, bt_i);
    mat3_mul_vec(E, bar_lin_p, bl_i);
    bar_f_i[0] += bt_i[0]; bar_f_i[1] += bt_i[1]; bar_f_i[2] += bt_i[2];
    bar_f_i[3] += bl_i[0]; bar_f_i[4] += bl_i[1]; bar_f_i[5] += bl_i[2];

    mat3_outer_add(f_i, bar_f_p, bar_E);
    mat3_outer_add(f_i + 3, bar_lin_p, bar_E);
}

__device__ __forceinline__ void spatial_cross_motion(
    const real_t v1[6], const real_t v2[6], real_t out[6]
) {
    real_t c1[3], c2[3];
    cross3(v1, v2, out);
    cross3(v1, v2 + 3, c1);
    cross3(v1 + 3, v2, c2);
    out[3] = c1[0] + c2[0];
    out[4] = c1[1] + c2[1];
    out[5] = c1[2] + c2[2];
}

__device__ __forceinline__ void spatial_cross_motion_bwd(
    const real_t v1[6], const real_t v2[6], const real_t bar_out[6],
    real_t bar_v1[6], real_t bar_v2[6]
) {
    cross3_bwd(v1, v2, bar_out, bar_v1, bar_v2);
    cross3_bwd(v1, v2 + 3, bar_out + 3, bar_v1, bar_v2 + 3);
    cross3_bwd(v1 + 3, v2, bar_out + 3, bar_v1 + 3, bar_v2);
}

__device__ __forceinline__ void spatial_cross_force(
    const real_t v[6], const real_t f[6], real_t out[6]
) {
    real_t c1[3], c2[3];
    cross3(v, f, c1);
    cross3(v + 3, f + 3, c2);
    out[0] = c1[0] + c2[0];
    out[1] = c1[1] + c2[1];
    out[2] = c1[2] + c2[2];
    cross3(v, f + 3, out + 3);
}

__device__ __forceinline__ void spatial_cross_force_bwd(
    const real_t v[6], const real_t f[6], const real_t bar_out[6],
    real_t bar_v[6], real_t bar_f[6]
) {
    cross3_bwd(v, f, bar_out, bar_v, bar_f);
    cross3_bwd(v + 3, f + 3, bar_out, bar_v + 3, bar_f + 3);
    cross3_bwd(v, f + 3, bar_out + 3, bar_v, bar_f + 3);
}

__device__ __forceinline__ void build_plucker_X(
    const real_t E[9], const real_t r[3], real_t X[36]
) {
    // X = [[E, 0], [-E * skew(r), E]]
    real_t Sr[9] = {
         R(0.0), -r[2],   r[1],
         r[2],    R(0.0), -r[0],
        -r[1],    r[0],   R(0.0)
    };
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            X[i * 6 + j] = E[i * 3 + j];
            X[i * 6 + (3 + j)] = R(0.0);
            X[(3 + i) * 6 + (3 + j)] = E[i * 3 + j];
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 3; ++k) s -= E[i * 3 + k] * Sr[k * 3 + j];
            X[(3 + i) * 6 + j] = s;
        }
    }
}

__device__ __noinline__ void plucker_inertia_xform(
    const real_t E[9], const real_t r[3], const real_t I_i[36], real_t out[36]
) {
    // out = X^T * I_i * X
    real_t X[36], IX[36];
    build_plucker_X(E, r, X);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += I_i[i * 6 + k] * X[k * 6 + j];
            IX[i * 6 + j] = s;
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += X[k * 6 + i] * IX[k * 6 + j];
            out[i * 6 + j] = s;
            out[j * 6 + i] = s;
        }
    }
}

__device__ __noinline__ void plucker_inertia_xform_bwd(
    const real_t E[9], const real_t r[3], const real_t I_i[36],
    const real_t bar_out_raw[36],
    real_t bar_E[9], real_t bar_r[3], real_t bar_I_i[36]
) {
    // Symmetrize incoming cotangent G = 0.5 * (bar_out + bar_out^T)
    real_t G[36];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            G[i * 6 + j] = R(0.5) * (bar_out_raw[i * 6 + j] + bar_out_raw[j * 6 + i]);
        }
    }
    real_t X[36], T[36];
    build_plucker_X(E, r, X);

    // T = X * G
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += X[i * 6 + k] * G[k * 6 + j];
            T[i * 6 + j] = s;
        }
    }
    // bar_I_i += T * X^T
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += T[i * 6 + k] * X[j * 6 + k];
            bar_I_i[i * 6 + j] += s;
        }
    }
    // bar_X = 2 * I_i * T (only blocks (0,0), (1,0), (1,1) depend on E, r)
    real_t bX00[9], bX10[9], bX11[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            real_t s00 = R(0.0), s10 = R(0.0), s11 = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                s00 += I_i[i * 6 + k] * T[k * 6 + j];
                s10 += I_i[(3 + i) * 6 + k] * T[k * 6 + j];
                s11 += I_i[(3 + i) * 6 + k] * T[k * 6 + (3 + j)];
            }
            bX00[i * 3 + j] = R(2.0) * s00;
            bX10[i * 3 + j] = R(2.0) * s10;
            bX11[i * 3 + j] = R(2.0) * s11;
        }
    }
    real_t Sr[9] = {
         R(0.0), -r[2],   r[1],
         r[2],    R(0.0), -r[0],
        -r[1],    r[0],   R(0.0)
    };
    // bar_E += bX00 + bX11 + bX10 * Sr
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            real_t add = bX00[i * 3 + k] + bX11[i * 3 + k];
            #pragma unroll
            for (int j = 0; j < 3; ++j) add += bX10[i * 3 + j] * Sr[j * 3 + k];
            bar_E[i * 3 + k] += add;
        }
    }
    // bar_Sr = -E^T * bX10
    real_t bSr[9];
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 3; ++j) {
            real_t s = R(0.0);
            #pragma unroll
            for (int i = 0; i < 3; ++i) s -= E[i * 3 + k] * bX10[i * 3 + j];
            bSr[k * 3 + j] = s;
        }
    }
    bar_r[0] += bSr[2 * 3 + 1] - bSr[1 * 3 + 2];
    bar_r[1] += bSr[0 * 3 + 2] - bSr[2 * 3 + 0];
    bar_r[2] += bSr[1 * 3 + 0] - bSr[0 * 3 + 1];
}

__device__ __forceinline__ void contact_tangent_basis(
    const real_t n[3], real_t t1[3], real_t t2[3]
) {
    real_t u[3] = {
        (r_abs(n[0]) < R(0.9)) ? R(1.0) : R(0.0),
        (r_abs(n[0]) < R(0.9)) ? R(0.0) : R(1.0),
        R(0.0)
    };
    real_t un = dot3(u, n);
    real_t t1_raw[3] = {u[0] - un * n[0], u[1] - un * n[1], u[2] - un * n[2]};
    unit3(t1_raw, t1);
    cross3(n, t1, t2);
}

__device__ __forceinline__ void contact_tangent_basis_bwd(
    const real_t n[3], const real_t t1[3],
    const real_t bar_t1_in[3], const real_t bar_t2[3],
    real_t bar_n[3]
) {
    real_t u[3] = {
        (r_abs(n[0]) < R(0.9)) ? R(1.0) : R(0.0),
        (r_abs(n[0]) < R(0.9)) ? R(0.0) : R(1.0),
        R(0.0)
    };
    real_t un = dot3(u, n);
    real_t t1_raw[3] = {u[0] - un * n[0], u[1] - un * n[1], u[2] - un * n[2]};

    real_t bar_t1[3] = {bar_t1_in[0], bar_t1_in[1], bar_t1_in[2]};
    cross3_bwd(n, t1, bar_t2, bar_n, bar_t1);

    real_t bar_t1_raw[3] = {R(0.0), R(0.0), R(0.0)};
    unit3_bwd(t1_raw, t1, bar_t1, bar_t1_raw);

    real_t bar_un = -dot3(bar_t1_raw, n);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        bar_n[c] += -un * bar_t1_raw[c] + bar_un * u[c];
    }
}
"""


_LEAN_CUH_CACHE: str | None = None


def _load_lean_cuh() -> str:
    """Slice ONLY math/quat/SDF primitives from common + adjoint CUH (omits 2000+ lines of beam/ARPC code)."""
    global _LEAN_CUH_CACHE
    if _LEAN_CUH_CACHE is not None:
        return _LEAN_CUH_CACHE
    common = _load_common_cuh()
    c_end1 = common.index('// Packed Lower-Triangular SPD Cholesky')
    c_beg2 = common.index('// SDF Primitive Evaluators')
    common_lean = common[:c_end1] + '\n' + common[c_beg2:]

    adj = _DIFF_ADJOINT_CUH
    a_end1 = adj.index('// Cholesky Solve-Only')
    a_beg2 = adj.index('// Analytical Reverse-Mode SDF Primitives')
    adj_lean = adj[:a_end1] + '\n' + adj[a_beg2:]
    _LEAN_CUH_CACHE = common_lean + '\n' + adj_lean
    return _LEAN_CUH_CACHE


# ---------------------------------------------------------------------------
# Topology-Specialized Forward-Tape + Exact Reverse-Mode Adjoint CUDA Codegen
# ---------------------------------------------------------------------------
def _generate_fs_diff_cuda_source(
    *,
    use_fp64: bool,
    nb: int,
    nq: int,
    nv: int,
    n_act: int,
    n_col: int,
    nnz_ltdl: int,
    max_depth: int,
    max_contacts: int,
    max_limits: int,
    pgs_iters: int,
    n_mats: int,
    sdf_code: str,
) -> str:
    pivot_eps = '1e-24' if use_fp64 else '1e-14f'
    return f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}
#define FS_NB {nb}
#define FS_NQ {max(nq, 1)}
#define FS_NQ_RAW {nq}
#define FS_NV {max(nv, 1)}
#define FS_NV_RAW {nv}
#define FS_NACT {n_act}
#define FS_NCOL {n_col}
#define FS_NNZ_LTDL {max(nnz_ltdl, 1)}
#define FS_NNZ_LTDL_RAW {nnz_ltdl}
#define FS_MAX_DEPTH {max(max_depth, 1)}
#define FS_MAX_CONTACTS {max(max_contacts, 1)}
#define FS_MAX_LIMITS {max(max_limits, 1)}
#define FS_PGS_ITERS {max(pgs_iters, 0)}
#define FS_N_MATS {max(n_mats, 1)}

#define FS_JT_FREE 0
#define FS_JT_FIXED 1
#define FS_JT_REVOLUTE 2
#define FS_JT_PRISMATIC 3

#define DP_MASS 0
#define DP_MU 1
#define DP_KP 2
#define DP_KD 3
#define DP_MIN_SCALE R(1e-4)
#define FS_EPS_PIVOT {pivot_eps}

""" + _load_lean_cuh() + _FEATHERSTONE_SPATIAL_CUH + f"""
{sdf_code}

__device__ __noinline__ SdfHit fs_sdf_query(real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) {{
    return sdf_world_query(px, py, pz, sb);
}}

// Static body descriptor helpers (55 real_t per body)
// [0..2]: X_T_pos, [3..6]: X_T_quat, [7..9]: axis_local, [10..12]: axis_in_parent,
// [13..18]: kp, kd, tau_max, omega_max, q_min, q_max, [19..54]: I_spatial (6x6)
__device__ __forceinline__ void get_joint_S(int jt, const real_t* bf, real_t S_vec[6]) {{
    if (jt == FS_JT_REVOLUTE) {{
        S_vec[0] = bf[7]; S_vec[1] = bf[8]; S_vec[2] = bf[9];
        S_vec[3] = R(0.0); S_vec[4] = R(0.0); S_vec[5] = R(0.0);
    }} else if (jt == FS_JT_PRISMATIC) {{
        S_vec[0] = R(0.0); S_vec[1] = R(0.0); S_vec[2] = R(0.0);
        S_vec[3] = bf[7]; S_vec[4] = bf[8]; S_vec[5] = bf[9];
    }} else {{
        #pragma unroll
        for (int k = 0; k < 6; ++k) S_vec[k] = R(0.0);
    }}
}}

__device__ __forceinline__ real_t pt_kind_u(int ptk) {{
    if (ptk == 0) return R(0.0);
    if (ptk == 1) return R(1.0);
    if (ptk == 2) return R(0.5);
    if (ptk == 3) return R(0.25);
    return R(0.75);
}}

// SoA indexing helpers
__device__ __forceinline__ real_t& ws_M_at(real_t* M, int r, int c, int e, int64_t S) {{
    return M[(int64_t)(r * FS_NV + c) * S + e];
}}
__device__ __forceinline__ real_t& ws_Ic_at(real_t* Ic, int b, int idx36, int e, int64_t S) {{
    return Ic[(int64_t)(b * 36 + idx36) * S + e];
}}
__device__ __forceinline__ real_t& ws_J_at(real_t* J, int ci, int d, int col, int e, int64_t S) {{
    return J[(int64_t)((ci * 3 + d) * FS_NV + col) * S + e];
}}
__device__ __forceinline__ real_t& ws_lim_at(real_t* Lz, int li, int col, int e, int64_t S) {{
    return Lz[(int64_t)(li * FS_NV + col) * S + e];
}}
__device__ __forceinline__ real_t& ws_hist_at(real_t* H, int it, int ci, int d, int e, int64_t S) {{
    return H[(int64_t)((it * FS_MAX_CONTACTS + ci) * 3 + d) * S + e];
}}
__device__ __forceinline__ real_t& ws_lhist_at(real_t* H, int it, int li, int e, int64_t S) {{
    return H[(int64_t)(it * FS_MAX_LIMITS + li) * S + e];
}}

// Zero-fill branching sparse bottom-up L^T D L factorization (exact match to tree.py)
__device__ __noinline__ bool fs_ltdl_factor(
    const real_t* __restrict__ ws_M,
    int e, int64_t S,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const int* __restrict__ pairs_k,
    const int* __restrict__ upd_idx,
    real_t L_vals[FS_NNZ_LTDL],
    real_t D_vec[FS_NV]
) {{
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        D_vec[k] = ws_M[(int64_t)(k * FS_NV + k) * S + e];
    }}
    for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) {{
        int k = pairs_k[idx];
        int i = col_idx[idx];
        L_vals[idx] = ws_M[(int64_t)(k * FS_NV + i) * S + e];
    }}
    int u_ptr = 0;
    real_t orig_row[FS_NV];
    for (int k = FS_NV_RAW - 1; k >= 0; --k) {{
        real_t dk = D_vec[k];
        if (!(dk > FS_EPS_PIVOT) || !r_isfinite(dk)) return false;
        int rs = row_ptr[k];
        int re = row_ptr[k + 1];
        int n_row = re - rs;
        for (int p = 0; p < n_row; ++p) orig_row[p] = L_vals[rs + p];
        for (int p_i = 0; p_i < n_row; ++p_i) {{
            int i = col_idx[rs + p_i];
            real_t l_ki_orig = orig_row[p_i];
            real_t a = l_ki_orig / dk;
            L_vals[rs + p_i] = a;
            D_vec[i] -= a * l_ki_orig;
            for (int p_j = 0; p_j < p_i; ++p_j) {{
                int dst = upd_idx[u_ptr++];
                L_vals[dst] -= a * orig_row[p_j];
            }}
        }}
    }}
    return true;
}}

// Solve L^T D L x = rhs using cached sparse factors (zero refactorization!)
__device__ __noinline__ void fs_ltdl_solve(
    const real_t L_vals[FS_NNZ_LTDL],
    const real_t D_vec[FS_NV],
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const real_t rhs[FS_NV],
    real_t x[FS_NV]
) {{
    for (int k = 0; k < FS_NV_RAW; ++k) x[k] = rhs[k];
    for (int k = FS_NV_RAW - 1; k >= 0; --k) {{
        real_t xk = x[k];
        int rs = row_ptr[k], re = row_ptr[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            x[col_idx[idx]] -= L_vals[idx] * xk;
        }}
    }}
    for (int k = 0; k < FS_NV_RAW; ++k) x[k] /= D_vec[k];
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t acc = x[k];
        int rs = row_ptr[k], re = row_ptr[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            acc -= L_vals[idx] * x[col_idx[idx]];
        }}
        x[k] = acc;
    }}
}}

// Forward Kinematics (exact match to FeatherstoneRefSolver.fk)
__device__ __noinline__ void fs_fk_eval(
    const real_t q[FS_NQ],
    const real_t qd[FS_NV],
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    real_t p_w[FS_NB * 3],
    real_t q_w[FS_NB * 4],
    real_t R_w[FS_NB * 9],
    real_t E_rel[FS_NB * 9],
    real_t r_rel[FS_NB * 3],
    real_t v_b[FS_NB * 6]
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int par = bi[0], jt = bi[1], qo = bi[2], vo = bi[3];
        real_t* pb = p_w + b * 3;
        real_t* qb = q_w + b * 4;
        real_t* Rb = R_w + b * 9;
        real_t* Eb = E_rel + b * 9;
        real_t* rb = r_rel + b * 3;
        real_t* vb = v_b + b * 6;

        if (jt == FS_JT_FREE) {{
            pb[0] = q[qo + 0]; pb[1] = q[qo + 1]; pb[2] = q[qo + 2];
            unit4(q + qo + 3, qb);
            qto_mat(qb, Rb);
            #pragma unroll
            for (int k = 0; k < 6; ++k) vb[k] = qd[vo + k];
            #pragma unroll
            for (int k = 0; k < 9; ++k) Eb[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rb[0] = R(0.0); rb[1] = R(0.0); rb[2] = R(0.0);
        }} else if (par < 0) {{
            pb[0] = bf[0]; pb[1] = bf[1]; pb[2] = bf[2];
            qb[0] = bf[3]; qb[1] = bf[4]; qb[2] = bf[5]; qb[3] = bf[6];
            qto_mat(qb, Rb);
            #pragma unroll
            for (int k = 0; k < 6; ++k) vb[k] = R(0.0);
            #pragma unroll
            for (int k = 0; k < 9; ++k) Eb[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rb[0] = R(0.0); rb[1] = R(0.0); rb[2] = R(0.0);
        }} else {{
            real_t q_rel[4];
            real_t v_j[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
            if (jt == FS_JT_FIXED) {{
                #pragma unroll
                for (int k = 0; k < 4; ++k) q_rel[k] = bf[3 + k];
                rb[0] = bf[0]; rb[1] = bf[1]; rb[2] = bf[2];
            }} else if (jt == FS_JT_REVOLUTE) {{
                real_t half = R(0.5) * q[qo];
                real_t s = r_sin(half), c = r_cos(half);
                real_t q_j[4] = {{bf[7] * s, bf[8] * s, bf[9] * s, c}};
                real_t q_raw[4];
                qmul(bf + 3, q_j, q_raw);
                unit4(q_raw, q_rel);
                rb[0] = bf[0]; rb[1] = bf[1]; rb[2] = bf[2];
                real_t qdv = qd[vo];
                v_j[0] = bf[7] * qdv; v_j[1] = bf[8] * qdv; v_j[2] = bf[9] * qdv;
            }} else {{
                #pragma unroll
                for (int k = 0; k < 4; ++k) q_rel[k] = bf[3 + k];
                real_t disp = q[qo];
                rb[0] = bf[0] + disp * bf[10];
                rb[1] = bf[1] + disp * bf[11];
                rb[2] = bf[2] + disp * bf[12];
                real_t qdv = qd[vo];
                v_j[3] = bf[7] * qdv; v_j[4] = bf[8] * qdv; v_j[5] = bf[9] * qdv;
            }}
            real_t R_rel[9];
            qto_mat(q_rel, R_rel);
            #pragma unroll
            for (int r = 0; r < 3; ++r) {{
                #pragma unroll
                for (int c = 0; c < 3; ++c) Eb[r * 3 + c] = R_rel[c * 3 + r];
            }}
            real_t Rp_r[3];
            mat3_mul_vec(R_w + par * 9, rb, Rp_r);
            pb[0] = p_w[par * 3 + 0] + Rp_r[0];
            pb[1] = p_w[par * 3 + 1] + Rp_r[1];
            pb[2] = p_w[par * 3 + 2] + Rp_r[2];
            real_t qw_raw[4];
            qmul(q_w + par * 4, q_rel, qw_raw);
            unit4(qw_raw, qb);
            qto_mat(qb, Rb);
            real_t v_tr[6];
            plucker_motion_xform(Eb, rb, v_b + par * 6, v_tr);
            #pragma unroll
            for (int k = 0; k < 6; ++k) vb[k] = v_tr[k] + v_j[k];
        }}
    }}
}}

// RNEA Bias Force C(q, qd; alpha_m) (exact match to FeatherstoneRefSolver.rnea with qdd=0)
__device__ __noinline__ void fs_rnea_bias(
    const real_t qd[FS_NV],
    real_t mass_scale,
    const real_t grav[3],
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    const real_t v_b[FS_NB * 6],
    real_t a_b[FS_NB * 6],
    real_t f_acc[FS_NB * 6],
    real_t c_bias[FS_NV]
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int par = bi[0], jt = bi[1], vo = bi[3];
        real_t* ab = a_b + b * 6;
        if (par < 0) {{
            real_t rg[3];
            mat3T_mul_vec(R_w + b * 9, grav, rg);
            ab[0] = R(0.0); ab[1] = R(0.0); ab[2] = R(0.0);
            ab[3] = -rg[0]; ab[4] = -rg[1]; ab[5] = -rg[2];
        }} else {{
            plucker_motion_xform(E_rel + b * 9, r_rel + b * 3, a_b + par * 6, ab);
            if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
                real_t S_vec[6], v_j[6], vxv[6];
                get_joint_S(jt, bf, S_vec);
                real_t qdv = qd[vo];
                #pragma unroll
                for (int k = 0; k < 6; ++k) v_j[k] = S_vec[k] * qdv;
                spatial_cross_motion(v_b + b * 6, v_j, vxv);
                #pragma unroll
                for (int k = 0; k < 6; ++k) ab[k] += vxv[k];
            }}
        }}
        const real_t* I0 = bf + 19;
        real_t Ia[6], Iv[6], vxIv[6];
        mat6_mul_vec(I0, ab, Ia);
        mat6_mul_vec(I0, v_b + b * 6, Iv);
        spatial_cross_force(v_b + b * 6, Iv, vxIv);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {{
            f_acc[b * 6 + k] = mass_scale * (Ia[k] + vxIv[k]);
        }}
    }}
    for (int k = 0; k < FS_NV_RAW; ++k) c_bias[k] = R(0.0);
    for (int b = FS_NB - 1; b >= 0; --b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int par = bi[0], jt = bi[1], vo = bi[3];
        const real_t* fb = f_acc + b * 6;
        if (jt == FS_JT_FREE) {{
            #pragma unroll
            for (int k = 0; k < 6; ++k) c_bias[vo + k] = fb[k];
        }} else if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
            real_t S_vec[6];
            get_joint_S(jt, bf, S_vec);
            real_t s = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) s += S_vec[k] * fb[k];
            c_bias[vo] = s;
        }}
        if (par >= 0) {{
            real_t fp[6];
            plucker_force_xform(E_rel + b * 9, r_rel + b * 3, fb, fp);
            #pragma unroll
            for (int k = 0; k < 6; ++k) f_acc[par * 6 + k] += fp[k];
        }}
    }}
}}

// CRBA Composite Rigid Body Algorithm -> ws_Ic and ws_M (exact match to FeatherstoneRefSolver.crba)
__device__ __noinline__ void fs_crba_eval(
    real_t mass_scale,
    int e, int64_t S,
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    real_t* __restrict__ ws_Ic,
    real_t* __restrict__ ws_M
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        const real_t* I0 = body_static_f + b * 55 + 19;
        for (int k = 0; k < 36; ++k) {{
            ws_Ic_at(ws_Ic, b, k, e, S) = mass_scale * I0[k];
        }}
    }}
    for (int b = FS_NB - 1; b >= 0; --b) {{
        int par = body_meta_i[b * 6 + 0];
        if (par >= 0) {{
            real_t Ib[36], Itr[36];
            for (int k = 0; k < 36; ++k) Ib[k] = ws_Ic_at(ws_Ic, b, k, e, S);
            plucker_inertia_xform(E_rel + b * 9, r_rel + b * 3, Ib, Itr);
            for (int k = 0; k < 36; ++k) ws_Ic_at(ws_Ic, par, k, e, S) += Itr[k];
        }}
    }}
    for (int r = 0; r < FS_NV_RAW; ++r) {{
        for (int c = 0; c < FS_NV_RAW; ++c) {{
            ws_M_at(ws_M, r, c, e, S) = R(0.0);
        }}
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int jt = bi[1], vo = bi[3];
        if (jt == FS_JT_FIXED) continue;
        if (jt == FS_JT_FREE) {{
            for (int r = 0; r < 6; ++r) {{
                for (int c = 0; c < 6; ++c) {{
                    ws_M_at(ws_M, vo + r, vo + c, e, S) = ws_Ic_at(ws_Ic, b, r * 6 + c, e, S);
                }}
            }}
        }} else {{
            real_t S_b[6], Ib[36], F[6];
            get_joint_S(jt, bf, S_b);
            for (int k = 0; k < 36; ++k) Ib[k] = ws_Ic_at(ws_Ic, b, k, e, S);
            mat6_mul_vec(Ib, S_b, F);
            real_t diag = R(0.0);
            #pragma unroll
            for (int k = 0; k < 6; ++k) diag += S_b[k] * F[k];
            ws_M_at(ws_M, vo, vo, e, S) = diag;

            int j = b;
            while (body_meta_i[j * 6 + 0] >= 0) {{
                real_t F_next[6];
                plucker_force_xform(E_rel + j * 9, r_rel + j * 3, F, F_next);
                #pragma unroll
                for (int k = 0; k < 6; ++k) F[k] = F_next[k];
                j = body_meta_i[j * 6 + 0];
                int jt_j = body_meta_i[j * 6 + 1];
                int vj = body_meta_i[j * 6 + 3];
                if (jt_j == FS_JT_REVOLUTE || jt_j == FS_JT_PRISMATIC) {{
                    real_t S_j[6];
                    get_joint_S(jt_j, body_static_f + j * 55, S_j);
                    real_t val = R(0.0);
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) val += S_j[k] * F[k];
                    ws_M_at(ws_M, vo, vj, e, S) = val;
                    ws_M_at(ws_M, vj, vo, e, S) = val;
                }} else if (jt_j == FS_JT_FREE) {{
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) {{
                        ws_M_at(ws_M, vo, vj + k, e, S) = F[k];
                        ws_M_at(ws_M, vj + k, vo, e, S) = F[k];
                    }}
                }}
            }}
        }}
    }}
}}

// Point Contact Jacobian 3 x NV (exact match to FeatherstoneRefSolver._point_contact_jacobian)
__device__ __noinline__ void fs_point_contact_jacobian(
    int body_id,
    const real_t p_con[3],
    const real_t dir0[3], const real_t dir1[3], const real_t dir2[3],
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t p_w[FS_NB * 3],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    int ci, int e, int64_t S,
    real_t* __restrict__ ws_Jc
) {{
    for (int d = 0; d < 3; ++d) {{
        for (int k = 0; k < FS_NV_RAW; ++k) ws_J_at(ws_Jc, ci, d, k, e, S) = R(0.0);
    }}
    const real_t* Rb = R_w + body_id * 9;
    real_t dp[3] = {{
        p_con[0] - p_w[body_id * 3 + 0],
        p_con[1] - p_w[body_id * 3 + 1],
        p_con[2] - p_w[body_id * 3 + 2]
    }};
    real_t r_arm_b[3];
    mat3T_mul_vec(Rb, dp, r_arm_b);

    const real_t* dirs[3] = {{dir0, dir1, dir2}};
    real_t W[3][6];
    for (int d = 0; d < 3; ++d) {{
        real_t fb[3], tb[3];
        mat3T_mul_vec(Rb, dirs[d], fb);
        cross3(r_arm_b, fb, tb);
        W[d][0] = tb[0]; W[d][1] = tb[1]; W[d][2] = tb[2];
        W[d][3] = fb[0]; W[d][4] = fb[1]; W[d][5] = fb[2];
    }}

    int j = body_id;
    while (true) {{
        const int* bi = body_meta_i + j * 6;
        int par = bi[0], jt = bi[1], vo = bi[3];
        if (jt == FS_JT_FREE) {{
            for (int d = 0; d < 3; ++d) {{
                #pragma unroll
                for (int k = 0; k < 6; ++k) ws_J_at(ws_Jc, ci, d, vo + k, e, S) = W[d][k];
            }}
        }} else if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
            real_t S_j[6];
            get_joint_S(jt, body_static_f + j * 55, S_j);
            for (int d = 0; d < 3; ++d) {{
                real_t s = R(0.0);
                #pragma unroll
                for (int k = 0; k < 6; ++k) s += S_j[k] * W[d][k];
                ws_J_at(ws_Jc, ci, d, vo, e, S) = s;
            }}
        }}
        if (par < 0) break;
        for (int d = 0; d < 3; ++d) {{
            real_t W_next[6];
            plucker_force_xform(E_rel + j * 9, r_rel + j * 3, W[d], W_next);
            #pragma unroll
            for (int k = 0; k < 6; ++k) W[d][k] = W_next[k];
        }}
        j = par;
    }}
}}

// Exact Reverse-Mode VJP of Point Contact Jacobian
__device__ __noinline__ void fs_point_contact_jacobian_bwd(
    int body_id,
    const real_t p_con[3],
    const real_t dir0[3], const real_t dir1[3], const real_t dir2[3],
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t p_w[FS_NB * 3],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    int ci, int e, int64_t S,
    const real_t* __restrict__ ws_bar_Jc,
    real_t bar_p_con[3],
    real_t bar_dir0[3], real_t bar_dir1[3], real_t bar_dir2[3],
    real_t bar_p_w[FS_NB * 3],
    real_t bar_R_w[FS_NB * 9],
    real_t bar_E_rel[FS_NB * 9],
    real_t bar_r_rel[FS_NB * 3]
) {{
    const real_t* Rb = R_w + body_id * 9;
    real_t dp[3] = {{
        p_con[0] - p_w[body_id * 3 + 0],
        p_con[1] - p_w[body_id * 3 + 1],
        p_con[2] - p_w[body_id * 3 + 2]
    }};
    real_t r_arm_b[3];
    mat3T_mul_vec(Rb, dp, r_arm_b);

    const real_t* dirs[3] = {{dir0, dir1, dir2}};
    real_t W_hist[FS_MAX_DEPTH][3][6];
    int path[FS_MAX_DEPTH];
    int L = 0;

    for (int d = 0; d < 3; ++d) {{
        real_t fb[3], tb[3];
        mat3T_mul_vec(Rb, dirs[d], fb);
        cross3(r_arm_b, fb, tb);
        W_hist[0][d][0] = tb[0]; W_hist[0][d][1] = tb[1]; W_hist[0][d][2] = tb[2];
        W_hist[0][d][3] = fb[0]; W_hist[0][d][4] = fb[1]; W_hist[0][d][5] = fb[2];
    }}
    int j = body_id;
    while (true) {{
        path[L] = j;
        int par = body_meta_i[j * 6 + 0];
        if (par < 0 || L + 1 >= FS_MAX_DEPTH) {{
            L += 1;
            break;
        }}
        for (int d = 0; d < 3; ++d) {{
            plucker_force_xform(E_rel + j * 9, r_rel + j * 3, W_hist[L][d], W_hist[L + 1][d]);
        }}
        L += 1;
        j = par;
    }}

    real_t bar_W[3][6];
    for (int d = 0; d < 3; ++d) {{
        #pragma unroll
        for (int k = 0; k < 6; ++k) bar_W[d][k] = R(0.0);
    }}

    for (int s = L - 1; s >= 0; --s) {{
        int bj = path[s];
        const int* bi = body_meta_i + bj * 6;
        int jt = bi[1], vo = bi[3];
        if (s < L - 1) {{
            real_t bar_W_child[3][6];
            for (int d = 0; d < 3; ++d) {{
                #pragma unroll
                for (int k = 0; k < 6; ++k) bar_W_child[d][k] = R(0.0);
                plucker_force_xform_bwd(
                    E_rel + bj * 9, r_rel + bj * 3, W_hist[s][d], bar_W[d],
                    bar_E_rel + bj * 9, bar_r_rel + bj * 3, bar_W_child[d]
                );
                #pragma unroll
                for (int k = 0; k < 6; ++k) bar_W[d][k] = bar_W_child[d][k];
            }}
        }}
        if (jt == FS_JT_FREE) {{
            for (int d = 0; d < 3; ++d) {{
                #pragma unroll
                for (int k = 0; k < 6; ++k) bar_W[d][k] += ws_bar_Jc[(int64_t)((ci * 3 + d) * FS_NV + (vo + k)) * S + e];
            }}
        }} else if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
            real_t S_j[6];
            get_joint_S(jt, body_static_f + bj * 55, S_j);
            for (int d = 0; d < 3; ++d) {{
                real_t b_val = ws_bar_Jc[(int64_t)((ci * 3 + d) * FS_NV + vo) * S + e];
                #pragma unroll
                for (int k = 0; k < 6; ++k) bar_W[d][k] += S_j[k] * b_val;
            }}
        }}
    }}

    real_t bar_r_arm_b[3] = {{R(0.0), R(0.0), R(0.0)}};
    real_t* bar_dirs[3] = {{bar_dir0, bar_dir1, bar_dir2}};
    for (int d = 0; d < 3; ++d) {{
        real_t fb[3] = {{W_hist[0][d][3], W_hist[0][d][4], W_hist[0][d][5]}};
        real_t bar_fb[3] = {{bar_W[d][3], bar_W[d][4], bar_W[d][5]}};
        cross3_bwd(r_arm_b, fb, bar_W[d], bar_r_arm_b, bar_fb);
        real_t bd_w[3];
        mat3_mul_vec(Rb, bar_fb, bd_w);
        bar_dirs[d][0] += bd_w[0]; bar_dirs[d][1] += bd_w[1]; bar_dirs[d][2] += bd_w[2];
        mat3_outer_add(dirs[d], bar_fb, bar_R_w + body_id * 9);
    }}
    real_t bar_dp[3];
    mat3_mul_vec(Rb, bar_r_arm_b, bar_dp);
    bar_p_con[0] += bar_dp[0]; bar_p_con[1] += bar_dp[1]; bar_p_con[2] += bar_dp[2];
    bar_p_w[body_id * 3 + 0] -= bar_dp[0];
    bar_p_w[body_id * 3 + 1] -= bar_dp[1];
    bar_p_w[body_id * 3 + 2] -= bar_dp[2];
    mat3_outer_add(dp, bar_r_arm_b, bar_R_w + body_id * 9);
}}

// Helper: insert contact candidate keeping feet first, then deepest penetration
__device__ __noinline__ void insert_contact_cand(
    int cid, int ptk, int is_foot, real_t pen,
    int& n_c,
    int c_cid[FS_MAX_CONTACTS],
    int c_ptk[FS_MAX_CONTACTS],
    int c_foot[FS_MAX_CONTACTS],
    real_t c_pen[FS_MAX_CONTACTS]
) {{
    if (n_c < FS_MAX_CONTACTS) {{
        c_cid[n_c] = cid; c_ptk[n_c] = ptk; c_foot[n_c] = is_foot; c_pen[n_c] = pen;
        n_c += 1;
        return;
    }}
    // Find worst currently stored slot (non-foot worse than foot; smaller pen worse)
    int worst = 0;
    for (int i = 1; i < FS_MAX_CONTACTS; ++i) {{
        bool i_worse = false;
        if (c_foot[i] != c_foot[worst]) {{
            i_worse = (c_foot[i] < c_foot[worst]);
        }} else {{
            i_worse = (c_pen[i] < c_pen[worst]);
        }}
        if (i_worse) worst = i;
    }}
    bool better = (is_foot != c_foot[worst]) ? (is_foot > c_foot[worst]) : (pen > c_pen[worst]);
    if (better) {{
        c_cid[worst] = cid; c_ptk[worst] = ptk; c_foot[worst] = is_foot; c_pen[worst] = pen;
    }}
}}

// ---------------------------------------------------------------------------
// FORWARD-TAPE NVRTC KERNEL (1 thread = 1 robot env, coalesced SoA tape)
// ---------------------------------------------------------------------------
extern "C" __global__ void featherstone_diff_fwd_kernel(
    int B,
    int64_t S,
    int T_ctrl,
    int substeps,
    real_t h,
    real_t erp,
    real_t cfm,
    real_t spec_margin,
    real_t max_baumgarte_vel,
    real_t soft_cone_eps,
    // Static topology & SDF descriptors
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t* __restrict__ armature_f,
    const real_t* __restrict__ q_default_f,
    const real_t* __restrict__ grav_f,
    const int* __restrict__ ltdl_row_ptr,
    const int* __restrict__ ltdl_col_idx,
    const int* __restrict__ ltdl_pairs_k,
    const int* __restrict__ ltdl_upd_idx,
    const int* __restrict__ col_meta_i,
    const real_t* __restrict__ col_static_f,
    const real_t* __restrict__ mat_mu_f,
    const real_t* __restrict__ sdf_buf,
    // Inputs (AoS)
    const real_t* __restrict__ in_q0,
    const real_t* __restrict__ in_qd0,
    const real_t* __restrict__ in_act_tgt,
    const real_t* __restrict__ in_diff_params,
    // Forward Tape (SoA)
    real_t* __restrict__ tape_q,
    real_t* __restrict__ tape_qd,
    real_t* __restrict__ tape_L,
    real_t* __restrict__ tape_D,
    int* __restrict__ tape_con_meta,
    real_t* __restrict__ tape_con_lam,
    int* __restrict__ tape_lim_meta,
    // Reusable SoA workspaces
    real_t* __restrict__ ws_Ic,
    real_t* __restrict__ ws_M,
    real_t* __restrict__ ws_Jc,
    real_t* __restrict__ ws_Zc,
    real_t* __restrict__ ws_lim_Z,
    // Outputs (AoS)
    real_t* __restrict__ out_q_traj,
    real_t* __restrict__ out_qd_traj,
    uint8_t* __restrict__ out_failed
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    int N_sub = T_ctrl * substeps;
    real_t q_cur[FS_NQ];
    real_t qd_cur[FS_NV];

    // 1. Validate all inputs for env `e` before stepping
    bool failed = false;
    real_t raw_m  = in_diff_params[(int64_t)e * 4 + DP_MASS];
    real_t raw_mu = in_diff_params[(int64_t)e * 4 + DP_MU];
    real_t raw_kp = in_diff_params[(int64_t)e * 4 + DP_KP];
    real_t raw_kd = in_diff_params[(int64_t)e * 4 + DP_KD];
    if (!r_isfinite(raw_m) || !r_isfinite(raw_mu) || !r_isfinite(raw_kp) || !r_isfinite(raw_kd)) {{
        failed = true;
    }}
    for (int i = 0; i < FS_NQ_RAW; ++i) {{
        real_t v = in_q0[(int64_t)e * FS_NQ_RAW + i];
        q_cur[i] = v;
        if (!r_isfinite(v)) failed = true;
    }}
    for (int i = 0; i < FS_NV_RAW; ++i) {{
        real_t v = in_qd0[(int64_t)e * FS_NV_RAW + i];
        qd_cur[i] = v;
        if (!r_isfinite(v)) failed = true;
    }}
#if FS_NACT > 0
    for (int tc = 0; tc < T_ctrl; ++tc) {{
        int64_t base_t = ((int64_t)e * T_ctrl + tc) * FS_NACT;
        for (int a = 0; a < FS_NACT; ++a) {{
            if (!r_isfinite(in_act_tgt[base_t + a])) failed = true;
        }}
    }}
#endif

    if (failed) {{
        for (int i = 0; i < FS_NQ_RAW; ++i) q_cur[i] = q_default_f[i];
        for (int i = 0; i < FS_NV_RAW; ++i) qd_cur[i] = R(0.0);
        for (int tc = 0; tc < T_ctrl; ++tc) {{
            int64_t oq = ((int64_t)e * T_ctrl + tc) * FS_NQ_RAW;
            int64_t ov = ((int64_t)e * T_ctrl + tc) * FS_NV_RAW;
            for (int i = 0; i < FS_NQ_RAW; ++i) out_q_traj[oq + i] = q_cur[i];
            for (int i = 0; i < FS_NV_RAW; ++i) out_qd_traj[ov + i] = R(0.0);
        }}
        out_failed[e] = 1;
        return;
    }}

    real_t mass_scale = r_max(raw_m, DP_MIN_SCALE);
    real_t mu_scale   = r_max(raw_mu, DP_MIN_SCALE);
    real_t kp_scale   = r_max(raw_kp, DP_MIN_SCALE);
    real_t kd_scale   = r_max(raw_kd, DP_MIN_SCALE);
    real_t grav[3] = {{grav_f[0], grav_f[1], grav_f[2]}};

    // Record initial state at tape slot 0
    for (int i = 0; i < FS_NQ_RAW; ++i) tape_q[(int64_t)i * S + e] = q_cur[i];
    for (int i = 0; i < FS_NV_RAW; ++i) tape_qd[(int64_t)i * S + e] = qd_cur[i];

    real_t p_w[FS_NB * 3], q_w[FS_NB * 4], R_w[FS_NB * 9];
    real_t E_rel[FS_NB * 9], r_rel[FS_NB * 3], v_b[FS_NB * 6];
    real_t a_b[FS_NB * 6], f_acc[FS_NB * 6];
    real_t c_bias[FS_NV], rhs_q[FS_NV], qd_free[FS_NV], qd_next[FS_NV], q_next[FS_NQ];
    real_t L_vals[FS_NNZ_LTDL], D_vec[FS_NV];

    int con_meta_stride = 1 + 2 * FS_MAX_CONTACTS;
    int lim_meta_stride = 1 + 2 * FS_MAX_LIMITS;

    for (int tc = 0; tc < T_ctrl; ++tc) {{
#if FS_NACT > 0
        const real_t* q_tgt = in_act_tgt + ((int64_t)e * T_ctrl + tc) * FS_NACT;
#endif
        for (int sub_i = 0; sub_i < substeps; ++sub_i) {{
            int s = tc * substeps + sub_i;
            if (!failed) {{
                // 1. FK, RNEA, CRBA
                fs_fk_eval(q_cur, qd_cur, body_meta_i, body_static_f, p_w, q_w, R_w, E_rel, r_rel, v_b);
                fs_rnea_bias(qd_cur, mass_scale, grav, body_meta_i, body_static_f, R_w, E_rel, r_rel, v_b, a_b, f_acc, c_bias);
                fs_crba_eval(mass_scale, e, S, body_meta_i, body_static_f, E_rel, r_rel, ws_Ic, ws_M);

                // 2. M_eff = M + armature, rhs_q = (M + armature) * qd - h * c_bias
                for (int r = 0; r < FS_NV_RAW; ++r) {{
                    ws_M_at(ws_M, r, r, e, S) += armature_f[r];
                }}
                for (int r = 0; r < FS_NV_RAW; ++r) {{
                    real_t acc = R(0.0);
                    for (int c = 0; c < FS_NV_RAW; ++c) acc += ws_M_at(ws_M, r, c, e, S) * qd_cur[c];
                    rhs_q[r] = acc - h * c_bias[r];
                }}

                // 3. Implicit joint PD + speed-derated torque saturation
                for (int b = 0; b < FS_NB; ++b) {{
                    const int* bi = body_meta_i + b * 6;
                    int jt = bi[1];
                    if (jt != FS_JT_REVOLUTE && jt != FS_JT_PRISMATIC) continue;
                    int qo = bi[2], vo = bi[3], aid = bi[4];
                    const real_t* bf = body_static_f + b * 55;
                    real_t kp = (aid >= 0) ? (bf[13] * kp_scale) : R(0.0);
                    real_t kd = bf[14] * kd_scale;
                    if (aid >= 0) {{
#if FS_NACT > 0
                        real_t tgt = q_tgt[aid];
#else
                        real_t tgt = R(0.0);
#endif
                        real_t qk = q_cur[qo], qdk = qd_cur[vo];
                        real_t tau_pred = kp * (tgt - qk) - kd * qdk;
                        real_t tlim = bf[15], wlim = bf[16];
                        real_t tcap = tlim;
                        if (wlim > R(0.0) && tau_pred * qdk > R(0.0)) {{
                            tcap = tlim * r_clamp(R(1.0) - r_abs(qdk) / wlim, R(0.0), R(1.0));
                        }}
                        if (r_abs(tau_pred) <= tcap) {{
                            ws_M_at(ws_M, vo, vo, e, S) += h * kd + h * h * kp;
                            rhs_q[vo] += h * kp * (tgt - qk);
                        }} else {{
                            real_t tau_sat = r_clamp(tau_pred, -tcap, tcap);
                            ws_M_at(ws_M, vo, vo, e, S) += h * kd;
                            rhs_q[vo] += h * (tau_sat + kd * qdk);
                        }}
                    }} else {{
                        ws_M_at(ws_M, vo, vo, e, S) += h * kd;
                    }}
                }}

                // 4. Branching sparse L^T D L factorization + unconstrained free velocity
                bool ok_fac = fs_ltdl_factor(ws_M, e, S, ltdl_row_ptr, ltdl_col_idx, ltdl_pairs_k, ltdl_upd_idx, L_vals, D_vec);
                if (!ok_fac) {{
                    failed = true;
                }} else {{
                    // Record sparse L^T D L factors to tape (zero re-factorization in backward!)
                    int64_t base_L = (int64_t)s * FS_NNZ_LTDL * S;
                    int64_t base_D = (int64_t)s * FS_NV * S;
                    for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) tape_L[base_L + (int64_t)idx * S + e] = L_vals[idx];
                    for (int k = 0; k < FS_NV_RAW; ++k) tape_D[base_D + (int64_t)k * S + e] = D_vec[k];

                    fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, rhs_q, qd_free);

                    // 5. Capsule-SDF & Sphere-SDF contact detection
                    int n_c = 0;
                    int c_cid[FS_MAX_CONTACTS], c_ptk[FS_MAX_CONTACTS], c_foot[FS_MAX_CONTACTS];
                    real_t c_pen_tmp[FS_MAX_CONTACTS];
#if FS_NCOL > 0
                    for (int cid = 0; cid < FS_NCOL; ++cid) {{
                        const int* ci_i = col_meta_i + cid * 3;
                        const real_t* ci_f = col_static_f + cid * 10;
                        int b = ci_i[0], is_sph = ci_i[1], is_ft = ci_i[2];
                        real_t r_c = ci_f[6], seg_len = ci_f[7];
                        real_t Rpa[3];
                        mat3_mul_vec(R_w + b * 9, ci_f + 0, Rpa);
                        real_t pa_w[3] = {{p_w[b * 3 + 0] + Rpa[0], p_w[b * 3 + 1] + Rpa[1], p_w[b * 3 + 2] + Rpa[2]}};
                        if (is_sph) {{
                            SdfHit hs = fs_sdf_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
                            real_t gap = hs.phi - r_c;
                            if (gap < spec_margin) {{
                                insert_contact_cand(cid, 0, is_ft, -gap, n_c, c_cid, c_ptk, c_foot, c_pen_tmp);
                            }}
                        }} else {{
                            real_t Rpb[3];
                            mat3_mul_vec(R_w + b * 9, ci_f + 3, Rpb);
                            real_t pb_w[3] = {{p_w[b * 3 + 0] + Rpb[0], p_w[b * 3 + 1] + Rpb[1], p_w[b * 3 + 2] + Rpb[2]}};
                            real_t mid_w[3] = {{R(0.5)*(pa_w[0]+pb_w[0]), R(0.5)*(pa_w[1]+pb_w[1]), R(0.5)*(pa_w[2]+pb_w[2])}};
                            SdfHit hm = fs_sdf_query(mid_w[0], mid_w[1], mid_w[2], sdf_buf);
                            if (hm.phi > r_c + R(0.55) * seg_len + spec_margin) continue;
                            SdfHit ha = fs_sdf_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
                            SdfHit hb = fs_sdf_query(pb_w[0], pb_w[1], pb_w[2], sdf_buf);
                            if (ha.phi - r_c < spec_margin) {{
                                insert_contact_cand(cid, 0, is_ft, r_c - ha.phi, n_c, c_cid, c_ptk, c_foot, c_pen_tmp);
                            }}
                            if (hb.phi - r_c < spec_margin) {{
                                insert_contact_cand(cid, 1, is_ft, r_c - hb.phi, n_c, c_cid, c_ptk, c_foot, c_pen_tmp);
                            }}
                            SdfHit hbest = hm;
                            int best_ptk = 2;
                            real_t p25[3] = {{R(0.75)*pa_w[0]+R(0.25)*pb_w[0], R(0.75)*pa_w[1]+R(0.25)*pb_w[1], R(0.75)*pa_w[2]+R(0.25)*pb_w[2]}};
                            SdfHit h25 = fs_sdf_query(p25[0], p25[1], p25[2], sdf_buf);
                            if (h25.phi < hbest.phi) {{ hbest = h25; best_ptk = 3; }}
                            real_t p75[3] = {{R(0.25)*pa_w[0]+R(0.75)*pb_w[0], R(0.25)*pa_w[1]+R(0.75)*pb_w[1], R(0.25)*pa_w[2]+R(0.75)*pb_w[2]}};
                            SdfHit h75 = fs_sdf_query(p75[0], p75[1], p75[2], sdf_buf);
                            if (h75.phi < hbest.phi) {{ hbest = h75; best_ptk = 4; }}
                            if (hbest.phi - r_c < spec_margin) {{
                                real_t end_min = r_min(ha.phi, hb.phi);
                                real_t da = dot3(hbest.normal, ha.normal);
                                real_t db = dot3(hbest.normal, hb.normal);
                                if ((hbest.phi < end_min - R(1e-4)) || (da < R(0.995) && db < R(0.995))) {{
                                    insert_contact_cand(cid, best_ptk, is_ft, r_c - hbest.phi, n_c, c_cid, c_ptk, c_foot, c_pen_tmp);
                                }}
                            }}
                        }}
                    }}
#endif
                    // Record contact metadata to tape
                    int64_t base_cm = (int64_t)s * con_meta_stride * S;
                    tape_con_meta[base_cm + e] = n_c;
                    for (int ci = 0; ci < n_c; ++ci) {{
                        tape_con_meta[base_cm + (int64_t)(1 + 2 * ci) * S + e] = c_cid[ci];
                        tape_con_meta[base_cm + (int64_t)(2 + 2 * ci) * S + e] = c_ptk[ci];
                    }}

                    // 6. Active unilateral joint limits
                    int n_l = 0;
                    int lim_body[FS_MAX_LIMITS], lim_dof[FS_MAX_LIMITS], lim_sgn_i[FS_MAX_LIMITS];
                    real_t lim_vtgt[FS_MAX_LIMITS], lim_W[FS_MAX_LIMITS], lim_lam[FS_MAX_LIMITS];
                    for (int b = 0; b < FS_NB; ++b) {{
                        const int* bi = body_meta_i + b * 6;
                        int jt = bi[1];
                        if ((jt != FS_JT_REVOLUTE && jt != FS_JT_PRISMATIC) || !bi[5]) continue;
                        int qo = bi[2], vo = bi[3];
                        const real_t* bf = body_static_f + b * 55;
                        real_t qk = q_cur[qo];
                        real_t q_pred = qk + h * qd_free[vo];
                        real_t qmin = bf[17], qmax = bf[18];
                        if (qk < qmin || q_pred < qmin) {{
                            if (n_l < FS_MAX_LIMITS) {{
                                real_t pen = qmin - qk;
                                real_t vt = (pen > R(0.0)) ? (erp * pen / h) : (pen / h);
                                lim_body[n_l] = b; lim_dof[n_l] = vo; lim_sgn_i[n_l] = +1;
                                lim_vtgt[n_l] = r_min(vt, max_baumgarte_vel);
                                lim_lam[n_l] = R(0.0);
                                n_l += 1;
                            }}
                        }} else if (qk > qmax || q_pred > qmax) {{
                            if (n_l < FS_MAX_LIMITS) {{
                                real_t pen = qk - qmax;
                                real_t vt = (pen > R(0.0)) ? (erp * pen / h) : (pen / h);
                                lim_body[n_l] = b; lim_dof[n_l] = vo; lim_sgn_i[n_l] = -1;
                                lim_vtgt[n_l] = r_min(vt, max_baumgarte_vel);
                                lim_lam[n_l] = R(0.0);
                                n_l += 1;
                            }}
                        }}
                    }}
                    int64_t base_lm = (int64_t)s * lim_meta_stride * S;
                    tape_lim_meta[base_lm + e] = n_l;
                    for (int li = 0; li < n_l; ++li) {{
                        tape_lim_meta[base_lm + (int64_t)(1 + 2 * li) * S + e] = lim_body[li];
                        tape_lim_meta[base_lm + (int64_t)(2 + 2 * li) * S + e] = lim_sgn_i[li];
                    }}

                    // 7. Build Contact Jacobians Jc, Delassus columns Zc = M_eff^-1 Jc^T, diagonal blocks Wc
                    real_t con_W00[FS_MAX_CONTACTS], con_W11[FS_MAX_CONTACTS], con_W12[FS_MAX_CONTACTS], con_W22[FS_MAX_CONTACTS];
                    real_t con_bias[FS_MAX_CONTACTS], con_mu[FS_MAX_CONTACTS];
                    real_t con_lam[FS_MAX_CONTACTS * 3];

                    for (int ci = 0; ci < n_c; ++ci) {{
                        int cid = c_cid[ci], ptk = c_ptk[ci];
                        const int* ci_i = col_meta_i + cid * 3;
                        const real_t* ci_f = col_static_f + cid * 10;
                        int b = ci_i[0];
                        real_t r_c = ci_f[6];
                        real_t u_s = pt_kind_u(ptk);
                        real_t p_loc[3] = {{
                            (R(1.0) - u_s) * ci_f[0] + u_s * ci_f[3],
                            (R(1.0) - u_s) * ci_f[1] + u_s * ci_f[4],
                            (R(1.0) - u_s) * ci_f[2] + u_s * ci_f[5]
                        }};
                        real_t Rp[3];
                        mat3_mul_vec(R_w + b * 9, p_loc, Rp);
                        real_t p_q[3] = {{p_w[b * 3 + 0] + Rp[0], p_w[b * 3 + 1] + Rp[1], p_w[b * 3 + 2] + Rp[2]}};
                        SdfHit hit = fs_sdf_query(p_q[0], p_q[1], p_q[2], sdf_buf);
                        real_t pen = r_c - hit.phi;
                        real_t p_con[3] = {{
                            p_q[0] - r_c * hit.normal[0],
                            p_q[1] - r_c * hit.normal[1],
                            p_q[2] - r_c * hit.normal[2]
                        }};
                        real_t t1[3], t2[3];
                        contact_tangent_basis(hit.normal, t1, t2);
                        fs_point_contact_jacobian(
                            b, p_con, hit.normal, t1, t2,
                            body_meta_i, body_static_f, p_w, R_w, E_rel, r_rel,
                            ci, e, S, ws_Jc
                        );
                        real_t j_row[FS_NV], z_col[FS_NV];
                        for (int d = 0; d < 3; ++d) {{
                            for (int k = 0; k < FS_NV_RAW; ++k) j_row[k] = ws_J_at(ws_Jc, ci, d, k, e, S);
                            fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, j_row, z_col);
                            for (int k = 0; k < FS_NV_RAW; ++k) ws_J_at(ws_Zc, ci, d, k, e, S) = z_col[k];
                        }}
                        real_t w00 = R(0.0), w11 = R(0.0), w12 = R(0.0), w22 = R(0.0), vn_pre = R(0.0);
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            real_t j0 = ws_J_at(ws_Jc, ci, 0, k, e, S);
                            real_t j1 = ws_J_at(ws_Jc, ci, 1, k, e, S);
                            real_t j2 = ws_J_at(ws_Jc, ci, 2, k, e, S);
                            w00 += j0 * ws_J_at(ws_Zc, ci, 0, k, e, S);
                            w11 += j1 * ws_J_at(ws_Zc, ci, 1, k, e, S);
                            w12 += j1 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                            w22 += j2 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                            vn_pre += j0 * qd_cur[k];
                        }}
                        con_W00[ci] = w00; con_W11[ci] = w11; con_W12[ci] = w12; con_W22[ci] = w22;
                        int mid = hit.mat_id;
                        if (mid < 0) mid = 0;
                        if (mid >= FS_N_MATS) mid = FS_N_MATS - 1;
                        con_mu[ci] = ci_f[8] * mat_mu_f[mid] * mu_scale;
                        real_t rest = ci_f[9];
                        real_t v_rest = (rest > R(0.0) && vn_pre < R(-0.5)) ? (-rest * vn_pre) : R(0.0);
                        if (pen > R(0.0)) {{
                            con_bias[ci] = r_max(r_min(erp * pen / h, max_baumgarte_vel), v_rest);
                        }} else {{
                            con_bias[ci] = pen / h;
                        }}
                        con_lam[ci * 3 + 0] = R(0.0);
                        con_lam[ci * 3 + 1] = R(0.0);
                        con_lam[ci * 3 + 2] = R(0.0);
                    }}

                    for (int li = 0; li < n_l; ++li) {{
                        real_t e_row[FS_NV], z_l[FS_NV];
                        for (int k = 0; k < FS_NV_RAW; ++k) e_row[k] = R(0.0);
                        real_t sgn = (real_t)lim_sgn_i[li];
                        e_row[lim_dof[li]] = sgn;
                        fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, e_row, z_l);
                        for (int k = 0; k < FS_NV_RAW; ++k) ws_lim_at(ws_lim_Z, li, k, e, S) = z_l[k];
                        lim_W[li] = sgn * z_l[lim_dof[li]];
                    }}

                    // 8. Primal-velocity-cached Delassus PGS iterations
                    for (int k = 0; k < FS_NV_RAW; ++k) qd_next[k] = qd_free[k];

                    for (int it = 0; it < FS_PGS_ITERS; ++it) {{
                        for (int ci = 0; ci < n_c; ++ci) {{
                            // Normal impulse
                            real_t vn = R(0.0);
                            for (int k = 0; k < FS_NV_RAW; ++k) vn += ws_J_at(ws_Jc, ci, 0, k, e, S) * qd_next[k];
                            real_t w_nn = con_W00[ci] + cfm;
                            real_t dlam_n = (con_bias[ci] - vn) / w_nn;
                            real_t lam_n_old = con_lam[ci * 3 + 0];
                            real_t lam_n_new = r_max(lam_n_old + dlam_n, R(0.0));
                            real_t delta_n = lam_n_new - lam_n_old;
                            if (delta_n != R(0.0)) {{
                                con_lam[ci * 3 + 0] = lam_n_new;
                                for (int k = 0; k < FS_NV_RAW; ++k) qd_next[k] += delta_n * ws_J_at(ws_Zc, ci, 0, k, e, S);
                            }}

                            // Coupled 2x2 tangential impulse + Coulomb cone projection (hard or smooth)
                            real_t cap = con_mu[ci] * lam_n_new;
                            real_t t1_new = R(0.0), t2_new = R(0.0);
                            if (cap > R(1e-15)) {{
                                real_t vt1 = R(0.0), vt2 = R(0.0);
                                for (int k = 0; k < FS_NV_RAW; ++k) {{
                                    vt1 += ws_J_at(ws_Jc, ci, 1, k, e, S) * qd_next[k];
                                    vt2 += ws_J_at(ws_Jc, ci, 2, k, e, S) * qd_next[k];
                                }}
                                real_t w11 = con_W11[ci] + cfm;
                                real_t w12 = con_W12[ci];
                                real_t w22 = con_W22[ci] + cfm;
                                real_t det = r_max(w11 * w22 - w12 * w12, R(1e-24));
                                real_t d1 = (-w22 * vt1 + w12 * vt2) / det;
                                real_t d2 = (w12 * vt1 - w11 * vt2) / det;
                                real_t t1_try = con_lam[ci * 3 + 1] + d1;
                                real_t t2_try = con_lam[ci * 3 + 2] + d2;
                                real_t r_t = r_hypot(t1_try, t2_try);
                                if (soft_cone_eps > R(0.0)) {{
                                    real_t rho = r_t / cap;
                                    real_t u = rho - R(1.0);
                                    real_t sc = R(2.0) / (R(1.0) + rho + r_sqrt(u * u + soft_cone_eps * soft_cone_eps));
                                    t1_new = t1_try * sc;
                                    t2_new = t2_try * sc;
                                }} else if (r_t > cap) {{
                                    real_t sc = cap / r_t;
                                    t1_new = t1_try * sc;
                                    t2_new = t2_try * sc;
                                }} else {{
                                    t1_new = t1_try;
                                    t2_new = t2_try;
                                }}
                            }}
                            real_t dt1 = t1_new - con_lam[ci * 3 + 1];
                            real_t dt2 = t2_new - con_lam[ci * 3 + 2];
                            if (dt1 != R(0.0) || dt2 != R(0.0)) {{
                                con_lam[ci * 3 + 1] = t1_new;
                                con_lam[ci * 3 + 2] = t2_new;
                                for (int k = 0; k < FS_NV_RAW; ++k) {{
                                    qd_next[k] += dt1 * ws_J_at(ws_Zc, ci, 1, k, e, S)
                                                + dt2 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                                }}
                            }}
                        }}
                        for (int li = 0; li < n_l; ++li) {{
                            real_t sgn = (real_t)lim_sgn_i[li];
                            real_t v_l = sgn * qd_next[lim_dof[li]];
                            real_t dlam = (lim_vtgt[li] - v_l) / (lim_W[li] + cfm);
                            real_t lam_new = r_max(lim_lam[li] + dlam, R(0.0));
                            real_t dl = lam_new - lim_lam[li];
                            if (dl != R(0.0)) {{
                                lim_lam[li] = lam_new;
                                for (int k = 0; k < FS_NV_RAW; ++k) qd_next[k] += dl * ws_lim_at(ws_lim_Z, li, k, e, S);
                            }}
                        }}
                    }}

                    // Record primal-dual contact impulses to tape
                    int64_t base_cl = (int64_t)s * (3 * FS_MAX_CONTACTS) * S;
                    for (int ci = 0; ci < n_c; ++ci) {{
                        tape_con_lam[base_cl + (int64_t)(ci * 3 + 0) * S + e] = con_lam[ci * 3 + 0];
                        tape_con_lam[base_cl + (int64_t)(ci * 3 + 1) * S + e] = con_lam[ci * 3 + 1];
                        tape_con_lam[base_cl + (int64_t)(ci * 3 + 2) * S + e] = con_lam[ci * 3 + 2];
                    }}

                    // 9. Semi-implicit Euler integration of q
                    for (int i = 0; i < FS_NQ_RAW; ++i) q_next[i] = q_cur[i];
                    for (int b = 0; b < FS_NB; ++b) {{
                        const int* bi = body_meta_i + b * 6;
                        int jt = bi[1], qo = bi[2], vo = bi[3];
                        if (jt == FS_JT_FREE) {{
                            real_t q_old[4], R_old[9], v_w[3], w_w[3];
                            unit4(q_cur + qo + 3, q_old);
                            qto_mat(q_old, R_old);
                            mat3_mul_vec(R_old, qd_next + vo + 3, v_w);
                            mat3_mul_vec(R_old, qd_next + vo + 0, w_w);
                            q_next[qo + 0] = q_cur[qo + 0] + h * v_w[0];
                            q_next[qo + 1] = q_cur[qo + 1] + h * v_w[1];
                            q_next[qo + 2] = q_cur[qo + 2] + h * v_w[2];
                            qexp_step(q_old, w_w, h, q_next + qo + 3);
                        }} else if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
                            q_next[qo] = q_cur[qo] + h * qd_next[vo];
                        }}
                    }}

                    // Finite check on next state
                    bool ok_st = true;
                    for (int i = 0; i < FS_NQ_RAW; ++i) if (!r_isfinite(q_next[i])) ok_st = false;
                    for (int i = 0; i < FS_NV_RAW; ++i) if (!r_isfinite(qd_next[i])) ok_st = false;
                    if (!ok_st) {{
                        failed = true;
                    }} else {{
                        for (int i = 0; i < FS_NQ_RAW; ++i) q_cur[i] = q_next[i];
                        for (int i = 0; i < FS_NV_RAW; ++i) qd_cur[i] = qd_next[i];
                    }}
                }}
            }}
            // Record state at tape slot s + 1
            int64_t base_q = (int64_t)(s + 1) * FS_NQ * S;
            int64_t base_qd = (int64_t)(s + 1) * FS_NV * S;
            for (int i = 0; i < FS_NQ_RAW; ++i) tape_q[base_q + (int64_t)i * S + e] = q_cur[i];
            for (int i = 0; i < FS_NV_RAW; ++i) tape_qd[base_qd + (int64_t)i * S + e] = qd_cur[i];
        }}

        // Write control-step trajectory outputs (AoS)
        int64_t oq = ((int64_t)e * T_ctrl + tc) * FS_NQ_RAW;
        int64_t ov = ((int64_t)e * T_ctrl + tc) * FS_NV_RAW;
        for (int i = 0; i < FS_NQ_RAW; ++i) out_q_traj[oq + i] = q_cur[i];
        for (int i = 0; i < FS_NV_RAW; ++i) out_qd_traj[ov + i] = qd_cur[i];
    }}
    out_failed[e] = failed ? 1 : 0;
}}

// ---------------------------------------------------------------------------
// Modular __noinline__ Backward Stage Functions (fast NVRTC compilation & low reg pressure)
// ---------------------------------------------------------------------------
__device__ __noinline__ void fs_euler_bwd(
    real_t h,
    const int* __restrict__ body_meta_i,
    const real_t q_k[FS_NQ],
    const real_t qd_next_taped[FS_NV],
    const real_t bar_q_cur[FS_NQ],
    real_t bar_q_prev[FS_NQ],
    real_t bar_qd_new[FS_NV]
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        const int* bi = body_meta_i + b * 6;
        int jt = bi[1], qo = bi[2], vo = bi[3];
        if (jt == FS_JT_FREE) {{
            real_t q_old[4], R_old[9], w_w[3];
            unit4(q_k + qo + 3, q_old);
            qto_mat(q_old, R_old);
            mat3_mul_vec(R_old, qd_next_taped + vo + 0, w_w);

            bar_q_prev[qo + 0] += bar_q_cur[qo + 0];
            bar_q_prev[qo + 1] += bar_q_cur[qo + 1];
            bar_q_prev[qo + 2] += bar_q_cur[qo + 2];
            real_t bv_b[3];
            mat3T_mul_vec(R_old, bar_q_cur + qo, bv_b);
            bar_qd_new[vo + 3] += h * bv_b[0];
            bar_qd_new[vo + 4] += h * bv_b[1];
            bar_qd_new[vo + 5] += h * bv_b[2];

            real_t bar_R_old[9] = {{R(0.0),R(0.0),R(0.0),R(0.0),R(0.0),R(0.0),R(0.0),R(0.0),R(0.0)}};
            real_t h_bp[3] = {{h * bar_q_cur[qo + 0], h * bar_q_cur[qo + 1], h * bar_q_cur[qo + 2]}};
            mat3_outer_add(h_bp, qd_next_taped + vo + 3, bar_R_old);

            real_t bar_q_old[4] = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
            real_t bar_w_w[3] = {{R(0.0), R(0.0), R(0.0)}};
            qexp_step_bwd(q_old, w_w, h, bar_q_cur + qo + 3, bar_q_old, bar_w_w);

            real_t bw_b[3];
            mat3T_mul_vec(R_old, bar_w_w, bw_b);
            bar_qd_new[vo + 0] += bw_b[0];
            bar_qd_new[vo + 1] += bw_b[1];
            bar_qd_new[vo + 2] += bw_b[2];
            mat3_outer_add(bar_w_w, qd_next_taped + vo + 0, bar_R_old);

            qto_mat_bwd(q_old, bar_R_old, bar_q_old);
            unit4_bwd(q_k + qo + 3, q_old, bar_q_old, bar_q_prev + qo + 3);
        }} else if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
            bar_q_prev[qo] += bar_q_cur[qo];
            bar_qd_new[vo] += h * bar_q_cur[qo];
        }}
    }}
}}

__device__ __noinline__ void fs_crba_bwd(
    int e, int64_t S,
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    const real_t* __restrict__ ws_Ic,
    const real_t* __restrict__ ws_bar_M,
    real_t* __restrict__ ws_bar_Ic,
    real_t bar_E_rel[FS_NB * 9],
    real_t bar_r_rel[FS_NB * 3],
    real_t& g_mass
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        for (int k = 0; k < 36; ++k) ws_Ic_at(ws_bar_Ic, b, k, e, S) = R(0.0);
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int jt = bi[1], vo = bi[3];
        if (jt == FS_JT_FIXED) continue;
        if (jt == FS_JT_FREE) {{
            for (int r = 0; r < 6; ++r) {{
                for (int c = 0; c < 6; ++c) {{
                    ws_Ic_at(ws_bar_Ic, b, r * 6 + c, e, S) += ws_bar_M[(int64_t)((vo + r) * FS_NV + (vo + c)) * S + e];
                }}
            }}
        }} else {{
            real_t S_b[6], Ib[36];
            get_joint_S(jt, bf, S_b);
            for (int k = 0; k < 36; ++k) Ib[k] = ws_Ic[(int64_t)(b * 36 + k) * S + e];

            real_t F_hist[FS_MAX_DEPTH][6];
            int path[FS_MAX_DEPTH];
            int L = 0;
            mat6_mul_vec(Ib, S_b, F_hist[0]);
            int j = b;
            while (true) {{
                path[L] = j;
                int par = body_meta_i[j * 6 + 0];
                if (par < 0 || L + 1 >= FS_MAX_DEPTH) {{
                    L += 1;
                    break;
                }}
                plucker_force_xform(E_rel + j * 9, r_rel + j * 3, F_hist[L], F_hist[L + 1]);
                L += 1;
                j = par;
            }}

            real_t bar_F[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
            for (int sp = L - 1; sp >= 0; --sp) {{
                int bj = path[sp];
                const int* bij = body_meta_i + bj * 6;
                int jt_j = bij[1], vj = bij[3];
                if (sp < L - 1) {{
                    real_t bar_F_child[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
                    plucker_force_xform_bwd(
                        E_rel + bj * 9, r_rel + bj * 3, F_hist[sp], bar_F,
                        bar_E_rel + bj * 9, bar_r_rel + bj * 3, bar_F_child
                    );
                    for (int k = 0; k < 6; ++k) bar_F[k] = bar_F_child[k];
                }}
                if (sp == 0) {{
                    real_t bm_d = ws_bar_M[(int64_t)(vo * FS_NV + vo) * S + e];
                    for (int k = 0; k < 6; ++k) bar_F[k] += bm_d * S_b[k];
                    for (int r = 0; r < 6; ++r) {{
                        for (int c = 0; c < 6; ++c) {{
                            ws_Ic_at(ws_bar_Ic, b, r * 6 + c, e, S) += R(0.5) * (bar_F[r] * S_b[c] + S_b[r] * bar_F[c]);
                        }}
                    }}
                }} else {{
                    if (jt_j == FS_JT_REVOLUTE || jt_j == FS_JT_PRISMATIC) {{
                        real_t S_j[6];
                        get_joint_S(jt_j, body_static_f + bj * 55, S_j);
                        real_t bm_o = R(2.0) * ws_bar_M[(int64_t)(vo * FS_NV + vj) * S + e];
                        for (int k = 0; k < 6; ++k) bar_F[k] += bm_o * S_j[k];
                    }} else if (jt_j == FS_JT_FREE) {{
                        for (int k = 0; k < 6; ++k) bar_F[k] += R(2.0) * ws_bar_M[(int64_t)(vo * FS_NV + (vj + k)) * S + e];
                    }}
                }}
            }}
        }}
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        int par = body_meta_i[b * 6 + 0];
        if (par >= 0) {{
            real_t Ib[36], bIp[36], bIb[36];
            for (int k = 0; k < 36; ++k) {{
                Ib[k] = ws_Ic[(int64_t)(b * 36 + k) * S + e];
                bIp[k] = ws_Ic_at(ws_bar_Ic, par, k, e, S);
                bIb[k] = ws_Ic_at(ws_bar_Ic, b, k, e, S);
            }}
            plucker_inertia_xform_bwd(E_rel + b * 9, r_rel + b * 3, Ib, bIp, bar_E_rel + b * 9, bar_r_rel + b * 3, bIb);
            for (int k = 0; k < 36; ++k) ws_Ic_at(ws_bar_Ic, b, k, e, S) = bIb[k];
        }}
        const real_t* I0 = body_static_f + b * 55 + 19;
        for (int k = 0; k < 36; ++k) {{
            g_mass += ws_Ic_at(ws_bar_Ic, b, k, e, S) * I0[k];
        }}
    }}
}}

__device__ __noinline__ void fs_rnea_bwd(
    real_t mass_scale,
    const real_t grav[3],
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t qd_k[FS_NV],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    const real_t v_b[FS_NB * 6],
    const real_t a_b[FS_NB * 6],
    const real_t f_acc[FS_NB * 6],
    const real_t bar_c_bias[FS_NV],
    real_t bar_R_w[FS_NB * 9],
    real_t bar_E_rel[FS_NB * 9],
    real_t bar_r_rel[FS_NB * 3],
    real_t bar_v_b[FS_NB * 6],
    real_t bar_a_b[FS_NB * 6],
    real_t bar_f_acc[FS_NB * 6],
    real_t bar_qd_prev[FS_NV],
    real_t& g_mass
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int par = bi[0], jt = bi[1], vo = bi[3];
        if (par >= 0) {{
            plucker_force_xform_bwd(
                E_rel + b * 9, r_rel + b * 3, f_acc + b * 6, bar_f_acc + par * 6,
                bar_E_rel + b * 9, bar_r_rel + b * 3, bar_f_acc + b * 6
            );
        }}
        if (jt == FS_JT_FREE) {{
            for (int k = 0; k < 6; ++k) bar_f_acc[b * 6 + k] += bar_c_bias[vo + k];
        }} else if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
            real_t S_b[6];
            get_joint_S(jt, bf, S_b);
            real_t bc = bar_c_bias[vo];
            for (int k = 0; k < 6; ++k) bar_f_acc[b * 6 + k] += S_b[k] * bc;
        }}
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        const real_t* I0 = body_static_f + b * 55 + 19;
        const real_t* vb = v_b + b * 6;
        const real_t* ab = a_b + b * 6;
        const real_t* bfb = bar_f_acc + b * 6;

        real_t I0a[6], I0v[6], vxI0v[6];
        mat6_mul_vec(I0, ab, I0a);
        mat6_mul_vec(I0, vb, I0v);
        spatial_cross_force(vb, I0v, vxI0v);
        for (int k = 0; k < 6; ++k) g_mass += bfb[k] * (I0a[k] + vxI0v[k]);

        real_t scaled_bf[6];
        for (int k = 0; k < 6; ++k) scaled_bf[k] = mass_scale * bfb[k];

        real_t ba[6];
        mat6_mul_vec(I0, scaled_bf, ba);
        for (int k = 0; k < 6; ++k) bar_a_b[b * 6 + k] += ba[k];

        real_t bar_I0v[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
        spatial_cross_force_bwd(vb, I0v, scaled_bf, bar_v_b + b * 6, bar_I0v);
        real_t bv_from_I[6];
        mat6_mul_vec(I0, bar_I0v, bv_from_I);
        for (int k = 0; k < 6; ++k) bar_v_b[b * 6 + k] += bv_from_I[k];
    }}
    for (int b = FS_NB - 1; b >= 0; --b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int par = bi[0], jt = bi[1], vo = bi[3];
        const real_t* bab = bar_a_b + b * 6;
        if (par < 0) {{
            real_t neg_ba[3] = {{-bab[3], -bab[4], -bab[5]}};
            mat3_outer_add(grav, neg_ba, bar_R_w + b * 9);
        }} else {{
            if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
                real_t S_b[6], v_j[6];
                get_joint_S(jt, bf, S_b);
                real_t qdv = qd_k[vo];
                for (int k = 0; k < 6; ++k) v_j[k] = S_b[k] * qdv;
                real_t bar_vj[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
                spatial_cross_motion_bwd(v_b + b * 6, v_j, bab, bar_v_b + b * 6, bar_vj);
                real_t bqd = R(0.0);
                for (int k = 0; k < 6; ++k) bqd += S_b[k] * bar_vj[k];
                bar_qd_prev[vo] += bqd;
            }}
            plucker_motion_xform_bwd(
                E_rel + b * 9, r_rel + b * 3, a_b + par * 6, bab,
                bar_E_rel + b * 9, bar_r_rel + b * 3, bar_a_b + par * 6
            );
        }}
    }}
}}

__device__ __noinline__ void fs_fk_bwd(
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t q_k[FS_NQ],
    const real_t q_w[FS_NB * 4],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    const real_t v_b[FS_NB * 6],
    real_t bar_p_w[FS_NB * 3],
    real_t bar_q_w[FS_NB * 4],
    real_t bar_R_w[FS_NB * 9],
    real_t bar_E_rel[FS_NB * 9],
    real_t bar_r_rel[FS_NB * 3],
    real_t bar_v_b[FS_NB * 6],
    real_t bar_q_prev[FS_NQ],
    real_t bar_qd_prev[FS_NV]
) {{
    for (int b = FS_NB - 1; b >= 0; --b) {{
        const int* bi = body_meta_i + b * 6;
        const real_t* bf = body_static_f + b * 55;
        int par = bi[0], jt = bi[1], qo = bi[2], vo = bi[3];

        qto_mat_bwd(q_w + b * 4, bar_R_w + b * 9, bar_q_w + b * 4);

        if (jt == FS_JT_FREE) {{
            bar_q_prev[qo + 0] += bar_p_w[b * 3 + 0];
            bar_q_prev[qo + 1] += bar_p_w[b * 3 + 1];
            bar_q_prev[qo + 2] += bar_p_w[b * 3 + 2];
            unit4_bwd(q_k + qo + 3, q_w + b * 4, bar_q_w + b * 4, bar_q_prev + qo + 3);
            for (int k = 0; k < 6; ++k) bar_qd_prev[vo + k] += bar_v_b[b * 6 + k];
        }} else if (par >= 0) {{
            plucker_motion_xform_bwd(
                E_rel + b * 9, r_rel + b * 3, v_b + par * 6, bar_v_b + b * 6,
                bar_E_rel + b * 9, bar_r_rel + b * 3, bar_v_b + par * 6
            );
            if (jt == FS_JT_REVOLUTE || jt == FS_JT_PRISMATIC) {{
                real_t S_b[6];
                get_joint_S(jt, bf, S_b);
                real_t bqd = R(0.0);
                for (int k = 0; k < 6; ++k) bqd += S_b[k] * bar_v_b[b * 6 + k];
                bar_qd_prev[vo] += bqd;
            }}

            bar_p_w[par * 3 + 0] += bar_p_w[b * 3 + 0];
            bar_p_w[par * 3 + 1] += bar_p_w[b * 3 + 1];
            bar_p_w[par * 3 + 2] += bar_p_w[b * 3 + 2];
            mat3_outer_add(bar_p_w + b * 3, r_rel + b * 3, bar_R_w + par * 9);
            real_t br_from_p[3];
            mat3T_mul_vec(R_w + par * 9, bar_p_w + b * 3, br_from_p);
            bar_r_rel[b * 3 + 0] += br_from_p[0];
            bar_r_rel[b * 3 + 1] += br_from_p[1];
            bar_r_rel[b * 3 + 2] += br_from_p[2];

            real_t q_rel[4], q_j[4], q_rel_raw[4];
            if (jt == FS_JT_REVOLUTE) {{
                real_t half = R(0.5) * q_k[qo];
                real_t sv = r_sin(half), cv = r_cos(half);
                q_j[0] = bf[7] * sv; q_j[1] = bf[8] * sv; q_j[2] = bf[9] * sv; q_j[3] = cv;
                qmul(bf + 3, q_j, q_rel_raw);
                unit4(q_rel_raw, q_rel);
            }} else {{
                for (int k = 0; k < 4; ++k) q_rel[k] = bf[3 + k];
            }}

            real_t qw_raw[4];
            qmul(q_w + par * 4, q_rel, qw_raw);
            real_t bar_qw_raw[4] = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
            real_t bar_q_rel[4]  = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
            unit4_bwd(qw_raw, q_w + b * 4, bar_q_w + b * 4, bar_qw_raw);
            qmul_bwd(q_w + par * 4, q_rel, bar_qw_raw, bar_q_w + par * 4, bar_q_rel);

            real_t bar_R_rel[9];
            for (int r = 0; r < 3; ++r) {{
                for (int c = 0; c < 3; ++c) bar_R_rel[r * 3 + c] = bar_E_rel[b * 9 + c * 3 + r];
            }}
            qto_mat_bwd(q_rel, bar_R_rel, bar_q_rel);

            if (jt == FS_JT_REVOLUTE) {{
                real_t bar_q_rel_raw[4] = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
                real_t bar_qt_dum[4]    = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
                real_t bar_qj[4]        = {{R(0.0), R(0.0), R(0.0), R(0.0)}};
                unit4_bwd(q_rel_raw, q_rel, bar_q_rel, bar_q_rel_raw);
                qmul_bwd(bf + 3, q_j, bar_q_rel_raw, bar_qt_dum, bar_qj);
                real_t half = R(0.5) * q_k[qo];
                real_t sv = r_sin(half), cv = r_cos(half);
                real_t dot_ax = bar_qj[0] * bf[7] + bar_qj[1] * bf[8] + bar_qj[2] * bf[9];
                bar_q_prev[qo] += R(0.5) * (cv * dot_ax - sv * bar_qj[3]);
            }} else if (jt == FS_JT_PRISMATIC) {{
                bar_q_prev[qo] += bar_r_rel[b * 3 + 0] * bf[10]
                                + bar_r_rel[b * 3 + 1] * bf[11]
                                + bar_r_rel[b * 3 + 2] * bf[12];
            }}
        }}
    }}
}}

// ---------------------------------------------------------------------------
// REVERSE-MODE IFT/ADJOINT NVRTC KERNEL (Zero Re-Factorization of M_eff!)
// ---------------------------------------------------------------------------
extern "C" __global__ void featherstone_diff_bwd_kernel(
    int B,
    int64_t S,
    int T_ctrl,
    int substeps,
    real_t h,
    real_t erp,
    real_t cfm,
    real_t spec_margin,
    real_t max_baumgarte_vel,
    real_t soft_cone_eps,
    // Static descriptors
    const int* __restrict__ body_meta_i,
    const real_t* __restrict__ body_static_f,
    const real_t* __restrict__ armature_f,
    const real_t* __restrict__ q_default_f,
    const real_t* __restrict__ grav_f,
    const int* __restrict__ ltdl_row_ptr,
    const int* __restrict__ ltdl_col_idx,
    const int* __restrict__ ltdl_pairs_k,
    const int* __restrict__ ltdl_upd_idx,
    const int* __restrict__ col_meta_i,
    const real_t* __restrict__ col_static_f,
    const real_t* __restrict__ mat_mu_f,
    const real_t* __restrict__ sdf_buf,
    // Saved inputs & Forward Tape
    const real_t* __restrict__ in_act_tgt,
    const real_t* __restrict__ in_diff_params,
    const real_t* __restrict__ tape_q,
    const real_t* __restrict__ tape_qd,
    const real_t* __restrict__ tape_L,
    const real_t* __restrict__ tape_D,
    const int* __restrict__ tape_con_meta,
    const real_t* __restrict__ tape_con_lam,
    const int* __restrict__ tape_lim_meta,
    const uint8_t* __restrict__ out_failed,
    // Upstream gradients (nullable)
    const real_t* __restrict__ grad_q_traj,
    const real_t* __restrict__ grad_qd_traj,
    // Reusable SoA workspaces
    real_t* __restrict__ ws_Ic,
    real_t* __restrict__ ws_bar_Ic,
    real_t* __restrict__ ws_M,
    real_t* __restrict__ ws_bar_M,
    real_t* __restrict__ ws_Jc,
    real_t* __restrict__ ws_Zc,
    real_t* __restrict__ ws_bar_Jc,
    real_t* __restrict__ ws_bar_Zc,
    real_t* __restrict__ ws_lim_Z,
    real_t* __restrict__ ws_bar_lim_Z,
    real_t* __restrict__ ws_lam_hist,
    real_t* __restrict__ ws_lim_hist,
    // Output gradients (AoS)
    real_t* __restrict__ out_gq0,
    real_t* __restrict__ out_gqd0,
    real_t* __restrict__ out_gact_tgt,
    real_t* __restrict__ out_gparams
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    // Full-horizon failed-env zero-grad isolation (even if upstream grads contain NaN!)
    if (out_failed[e] != 0) {{
        for (int i = 0; i < FS_NQ_RAW; ++i) out_gq0[(int64_t)e * FS_NQ_RAW + i] = R(0.0);
        for (int i = 0; i < FS_NV_RAW; ++i) out_gqd0[(int64_t)e * FS_NV_RAW + i] = R(0.0);
#if FS_NACT > 0
        int64_t tot_a = (int64_t)T_ctrl * FS_NACT;
        int64_t base_a = (int64_t)e * tot_a;
        for (int64_t i = 0; i < tot_a; ++i) out_gact_tgt[base_a + i] = R(0.0);
#endif
        for (int i = 0; i < 4; ++i) out_gparams[(int64_t)e * 4 + i] = R(0.0);
        return;
    }}

    real_t raw_m  = in_diff_params[(int64_t)e * 4 + DP_MASS];
    real_t raw_mu = in_diff_params[(int64_t)e * 4 + DP_MU];
    real_t raw_kp = in_diff_params[(int64_t)e * 4 + DP_KP];
    real_t raw_kd = in_diff_params[(int64_t)e * 4 + DP_KD];
    real_t mass_scale = r_max(raw_m, DP_MIN_SCALE);
    real_t mu_scale   = r_max(raw_mu, DP_MIN_SCALE);
    real_t kp_scale   = r_max(raw_kp, DP_MIN_SCALE);
    real_t kd_scale   = r_max(raw_kd, DP_MIN_SCALE);
    real_t grav[3] = {{grav_f[0], grav_f[1], grav_f[2]}};

    real_t g_mass = R(0.0), g_mu = R(0.0), g_kp = R(0.0), g_kd = R(0.0);
    real_t bar_q_cur[FS_NQ], bar_qd_cur[FS_NV];
    for (int i = 0; i < FS_NQ_RAW; ++i) bar_q_cur[i] = R(0.0);
    for (int i = 0; i < FS_NV_RAW; ++i) bar_qd_cur[i] = R(0.0);

    real_t q_k[FS_NQ], qd_k[FS_NV], qd_next_taped[FS_NV];
    real_t L_vals[FS_NNZ_LTDL], D_vec[FS_NV];
    real_t p_w[FS_NB * 3], q_w[FS_NB * 4], R_w[FS_NB * 9];
    real_t E_rel[FS_NB * 9], r_rel[FS_NB * 3], v_b[FS_NB * 6];
    real_t a_b[FS_NB * 6], f_acc[FS_NB * 6];
    real_t c_bias[FS_NV], rhs_q[FS_NV], qd_free[FS_NV];

    real_t bar_q_prev[FS_NQ], bar_qd_prev[FS_NV];
    real_t bar_p_w[FS_NB * 3], bar_q_w[FS_NB * 4], bar_R_w[FS_NB * 9];
    real_t bar_E_rel[FS_NB * 9], bar_r_rel[FS_NB * 3], bar_v_b[FS_NB * 6];
    real_t bar_a_b[FS_NB * 6], bar_f_acc[FS_NB * 6];

    int con_meta_stride = 1 + 2 * FS_MAX_CONTACTS;
    int lim_meta_stride = 1 + 2 * FS_MAX_LIMITS;

    for (int tc = T_ctrl - 1; tc >= 0; --tc) {{
        // Inject upstream cotangents at control step tc
        int64_t oq = ((int64_t)e * T_ctrl + tc) * FS_NQ_RAW;
        int64_t ov = ((int64_t)e * T_ctrl + tc) * FS_NV_RAW;
        if (grad_q_traj != nullptr) {{
            for (int i = 0; i < FS_NQ_RAW; ++i) bar_q_cur[i] += grad_q_traj[oq + i];
        }}
        if (grad_qd_traj != nullptr) {{
            for (int i = 0; i < FS_NV_RAW; ++i) bar_qd_cur[i] += grad_qd_traj[ov + i];
        }}

#if FS_NACT > 0
        const real_t* q_tgt = in_act_tgt + ((int64_t)e * T_ctrl + tc) * FS_NACT;
        real_t g_tgt_step[FS_NACT];
        for (int a = 0; a < FS_NACT; ++a) g_tgt_step[a] = R(0.0);
#endif

        for (int sub_i = substeps - 1; sub_i >= 0; --sub_i) {{
            int s = tc * substeps + sub_i;

            // Load taped q_k, qd_k, qd_next, and cached L^T D L factors (ZERO refactor!)
            int64_t bq_k = (int64_t)s * FS_NQ * S;
            int64_t bqd_k = (int64_t)s * FS_NV * S;
            int64_t bqd_n = (int64_t)(s + 1) * FS_NV * S;
            for (int i = 0; i < FS_NQ_RAW; ++i) q_k[i] = tape_q[bq_k + (int64_t)i * S + e];
            for (int i = 0; i < FS_NV_RAW; ++i) {{
                qd_k[i] = tape_qd[bqd_k + (int64_t)i * S + e];
                qd_next_taped[i] = tape_qd[bqd_n + (int64_t)i * S + e];
            }}
            int64_t base_L = (int64_t)s * FS_NNZ_LTDL * S;
            int64_t base_D = (int64_t)s * FS_NV * S;
            for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) L_vals[idx] = tape_L[base_L + (int64_t)idx * S + e];
            for (int k = 0; k < FS_NV_RAW; ++k) D_vec[k] = tape_D[base_D + (int64_t)k * S + e];

            // =================================================================
            // STAGE 8 (Reverse): Semi-Implicit Euler Integration (q_k, qd_next) -> q_next
            // =================================================================
            real_t bar_qd_new[FS_NV];
            for (int i = 0; i < FS_NV_RAW; ++i) bar_qd_new[i] = bar_qd_cur[i];
            for (int i = 0; i < FS_NQ_RAW; ++i) bar_q_prev[i] = R(0.0);
            for (int i = 0; i < FS_NV_RAW; ++i) bar_qd_prev[i] = R(0.0);
            fs_euler_bwd(h, body_meta_i, q_k, qd_next_taped, bar_q_cur, bar_q_prev, bar_qd_new);

            // =================================================================
            // Replay Forward Kinematics, RNEA, CRBA, RHS, and Free Velocity
            // =================================================================
            fs_fk_eval(q_k, qd_k, body_meta_i, body_static_f, p_w, q_w, R_w, E_rel, r_rel, v_b);
            fs_rnea_bias(qd_k, mass_scale, grav, body_meta_i, body_static_f, R_w, E_rel, r_rel, v_b, a_b, f_acc, c_bias);
            fs_crba_eval(mass_scale, e, S, body_meta_i, body_static_f, E_rel, r_rel, ws_Ic, ws_M);

            for (int r = 0; r < FS_NV_RAW; ++r) {{
                real_t acc = (ws_M_at(ws_M, r, r, e, S) + armature_f[r]) * qd_k[r];
                for (int c = 0; c < FS_NV_RAW; ++c) {{
                    if (c != r) acc += ws_M_at(ws_M, r, c, e, S) * qd_k[c];
                }}
                rhs_q[r] = acc - h * c_bias[r];
            }}
            for (int b = 0; b < FS_NB; ++b) {{
                const int* bi = body_meta_i + b * 6;
                int jt = bi[1];
                if (jt != FS_JT_REVOLUTE && jt != FS_JT_PRISMATIC) continue;
                int qo = bi[2], vo = bi[3], aid = bi[4];
                if (aid < 0) continue;
                const real_t* bf = body_static_f + b * 55;
                real_t kp = bf[13] * kp_scale, kd = bf[14] * kd_scale;
#if FS_NACT > 0
                real_t tgt = q_tgt[aid];
#else
                real_t tgt = R(0.0);
#endif
                real_t qk = q_k[qo], qdk = qd_k[vo];
                real_t tau_pred = kp * (tgt - qk) - kd * qdk;
                real_t tlim = bf[15], wlim = bf[16];
                real_t tcap = tlim;
                if (wlim > R(0.0) && tau_pred * qdk > R(0.0)) {{
                    tcap = tlim * r_clamp(R(1.0) - r_abs(qdk) / wlim, R(0.0), R(1.0));
                }}
                if (r_abs(tau_pred) <= tcap) {{
                    rhs_q[vo] += h * kp * (tgt - qk);
                }} else {{
                    real_t tau_sat = r_clamp(tau_pred, -tcap, tcap);
                    rhs_q[vo] += h * (tau_sat + kd * qdk);
                }}
            }}
            fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, rhs_q, qd_free);

            // =================================================================
            // Replay Active Contacts & Joint Limits + PGS History (Exact Match!)
            // =================================================================
            int64_t base_cm = (int64_t)s * con_meta_stride * S;
            int n_c = tape_con_meta[base_cm + e];
            int c_cid[FS_MAX_CONTACTS], c_ptk[FS_MAX_CONTACTS];
            real_t con_W00[FS_MAX_CONTACTS], con_W11[FS_MAX_CONTACTS], con_W12[FS_MAX_CONTACTS], con_W22[FS_MAX_CONTACTS];
            real_t con_bias[FS_MAX_CONTACTS], con_mu[FS_MAX_CONTACTS], con_mu_base[FS_MAX_CONTACTS];
            real_t con_pen[FS_MAX_CONTACTS], con_vn_pre[FS_MAX_CONTACTS];
            real_t con_pq[FS_MAX_CONTACTS * 3], con_pcon[FS_MAX_CONTACTS * 3];
            real_t con_n[FS_MAX_CONTACTS * 3], con_t1[FS_MAX_CONTACTS * 3], con_t2[FS_MAX_CONTACTS * 3];
            real_t con_lam[FS_MAX_CONTACTS * 3];

            for (int ci = 0; ci < n_c; ++ci) {{
                int cid = tape_con_meta[base_cm + (int64_t)(1 + 2 * ci) * S + e];
                int ptk = tape_con_meta[base_cm + (int64_t)(2 + 2 * ci) * S + e];
                c_cid[ci] = cid; c_ptk[ci] = ptk;
                const int* ci_i = col_meta_i + cid * 3;
                const real_t* ci_f = col_static_f + cid * 10;
                int b = ci_i[0];
                real_t r_c = ci_f[6];
                real_t u_s = pt_kind_u(ptk);
                real_t p_loc[3] = {{
                    (R(1.0) - u_s) * ci_f[0] + u_s * ci_f[3],
                    (R(1.0) - u_s) * ci_f[1] + u_s * ci_f[4],
                    (R(1.0) - u_s) * ci_f[2] + u_s * ci_f[5]
                }};
                real_t Rp[3];
                mat3_mul_vec(R_w + b * 9, p_loc, Rp);
                real_t pq[3] = {{p_w[b * 3 + 0] + Rp[0], p_w[b * 3 + 1] + Rp[1], p_w[b * 3 + 2] + Rp[2]}};
                SdfHit hit = fs_sdf_query(pq[0], pq[1], pq[2], sdf_buf);
                real_t pen = r_c - hit.phi;
                real_t pcon[3] = {{
                    pq[0] - r_c * hit.normal[0],
                    pq[1] - r_c * hit.normal[1],
                    pq[2] - r_c * hit.normal[2]
                }};
                real_t t1[3], t2[3];
                contact_tangent_basis(hit.normal, t1, t2);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {{
                    con_pq[ci * 3 + c] = pq[c];
                    con_pcon[ci * 3 + c] = pcon[c];
                    con_n[ci * 3 + c] = hit.normal[c];
                    con_t1[ci * 3 + c] = t1[c];
                    con_t2[ci * 3 + c] = t2[c];
                }}
                con_pen[ci] = pen;
                fs_point_contact_jacobian(
                    b, pcon, hit.normal, t1, t2,
                    body_meta_i, body_static_f, p_w, R_w, E_rel, r_rel,
                    ci, e, S, ws_Jc
                );
                real_t j_row[FS_NV], z_col[FS_NV];
                for (int d = 0; d < 3; ++d) {{
                    for (int k = 0; k < FS_NV_RAW; ++k) j_row[k] = ws_J_at(ws_Jc, ci, d, k, e, S);
                    fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, j_row, z_col);
                    for (int k = 0; k < FS_NV_RAW; ++k) ws_J_at(ws_Zc, ci, d, k, e, S) = z_col[k];
                }}
                real_t w00 = R(0.0), w11 = R(0.0), w12 = R(0.0), w22 = R(0.0), vn_pre = R(0.0);
                for (int k = 0; k < FS_NV_RAW; ++k) {{
                    real_t j0 = ws_J_at(ws_Jc, ci, 0, k, e, S);
                    real_t j1 = ws_J_at(ws_Jc, ci, 1, k, e, S);
                    real_t j2 = ws_J_at(ws_Jc, ci, 2, k, e, S);
                    w00 += j0 * ws_J_at(ws_Zc, ci, 0, k, e, S);
                    w11 += j1 * ws_J_at(ws_Zc, ci, 1, k, e, S);
                    w12 += j1 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                    w22 += j2 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                    vn_pre += j0 * qd_k[k];
                }}
                con_W00[ci] = w00; con_W11[ci] = w11; con_W12[ci] = w12; con_W22[ci] = w22;
                con_vn_pre[ci] = vn_pre;
                int mid = hit.mat_id;
                if (mid < 0) mid = 0;
                if (mid >= FS_N_MATS) mid = FS_N_MATS - 1;
                real_t mub = ci_f[8] * mat_mu_f[mid];
                con_mu_base[ci] = mub;
                con_mu[ci] = mub * mu_scale;
                real_t rest = ci_f[9];
                real_t v_rest = (rest > R(0.0) && vn_pre < R(-0.5)) ? (-rest * vn_pre) : R(0.0);
                if (pen > R(0.0)) {{
                    con_bias[ci] = r_max(r_min(erp * pen / h, max_baumgarte_vel), v_rest);
                }} else {{
                    con_bias[ci] = pen / h;
                }}
                con_lam[ci * 3 + 0] = R(0.0);
                con_lam[ci * 3 + 1] = R(0.0);
                con_lam[ci * 3 + 2] = R(0.0);
            }}

            int64_t base_lm = (int64_t)s * lim_meta_stride * S;
            int n_l = tape_lim_meta[base_lm + e];
            int lim_body[FS_MAX_LIMITS], lim_dof[FS_MAX_LIMITS], lim_sgn_i[FS_MAX_LIMITS];
            real_t lim_vtgt[FS_MAX_LIMITS], lim_W[FS_MAX_LIMITS], lim_lam[FS_MAX_LIMITS];
            for (int li = 0; li < n_l; ++li) {{
                int b = tape_lim_meta[base_lm + (int64_t)(1 + 2 * li) * S + e];
                int sgn_i = tape_lim_meta[base_lm + (int64_t)(2 + 2 * li) * S + e];
                const int* bi = body_meta_i + b * 6;
                const real_t* bf = body_static_f + b * 55;
                int qo = bi[2], vo = bi[3];
                real_t qk = q_k[qo];
                real_t pen = (sgn_i > 0) ? (bf[17] - qk) : (qk - bf[18]);
                real_t vt = (pen > R(0.0)) ? (erp * pen / h) : (pen / h);
                lim_body[li] = b; lim_dof[li] = vo; lim_sgn_i[li] = sgn_i;
                lim_vtgt[li] = r_min(vt, max_baumgarte_vel);
                lim_lam[li] = R(0.0);

                real_t e_row[FS_NV], z_l[FS_NV];
                for (int k = 0; k < FS_NV_RAW; ++k) e_row[k] = R(0.0);
                e_row[vo] = (real_t)sgn_i;
                fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, e_row, z_l);
                for (int k = 0; k < FS_NV_RAW; ++k) ws_lim_at(ws_lim_Z, li, k, e, S) = z_l[k];
                lim_W[li] = (real_t)sgn_i * z_l[vo];
            }}

            // Forward PGS replay storing pre-update multipliers into ws_lam_hist / ws_lim_hist
            real_t qd_pgs[FS_NV];
            for (int k = 0; k < FS_NV_RAW; ++k) qd_pgs[k] = qd_free[k];

            for (int it = 0; it < FS_PGS_ITERS; ++it) {{
                for (int ci = 0; ci < n_c; ++ci) {{
                    ws_hist_at(ws_lam_hist, it, ci, 0, e, S) = con_lam[ci * 3 + 0];
                    ws_hist_at(ws_lam_hist, it, ci, 1, e, S) = con_lam[ci * 3 + 1];
                    ws_hist_at(ws_lam_hist, it, ci, 2, e, S) = con_lam[ci * 3 + 2];

                    real_t vn = R(0.0);
                    for (int k = 0; k < FS_NV_RAW; ++k) vn += ws_J_at(ws_Jc, ci, 0, k, e, S) * qd_pgs[k];
                    real_t w_nn = con_W00[ci] + cfm;
                    real_t dlam_n = (con_bias[ci] - vn) / w_nn;
                    real_t lam_n_old = con_lam[ci * 3 + 0];
                    real_t lam_n_new = r_max(lam_n_old + dlam_n, R(0.0));
                    real_t delta_n = lam_n_new - lam_n_old;
                    if (delta_n != R(0.0)) {{
                        con_lam[ci * 3 + 0] = lam_n_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) qd_pgs[k] += delta_n * ws_J_at(ws_Zc, ci, 0, k, e, S);
                    }}

                    real_t cap = con_mu[ci] * lam_n_new;
                    real_t t1_new = R(0.0), t2_new = R(0.0);
                    if (cap > R(1e-15)) {{
                        real_t vt1 = R(0.0), vt2 = R(0.0);
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            vt1 += ws_J_at(ws_Jc, ci, 1, k, e, S) * qd_pgs[k];
                            vt2 += ws_J_at(ws_Jc, ci, 2, k, e, S) * qd_pgs[k];
                        }}
                        real_t w11 = con_W11[ci] + cfm;
                        real_t w12 = con_W12[ci];
                        real_t w22 = con_W22[ci] + cfm;
                        real_t det = r_max(w11 * w22 - w12 * w12, R(1e-24));
                        real_t d1 = (-w22 * vt1 + w12 * vt2) / det;
                        real_t d2 = (w12 * vt1 - w11 * vt2) / det;
                        real_t t1_try = con_lam[ci * 3 + 1] + d1;
                        real_t t2_try = con_lam[ci * 3 + 2] + d2;
                        real_t r_t = r_hypot(t1_try, t2_try);
                        if (soft_cone_eps > R(0.0)) {{
                            real_t rho = r_t / cap;
                            real_t u = rho - R(1.0);
                            real_t sc = R(2.0) / (R(1.0) + rho + r_sqrt(u * u + soft_cone_eps * soft_cone_eps));
                            t1_new = t1_try * sc;
                            t2_new = t2_try * sc;
                        }} else if (r_t > cap) {{
                            real_t sc = cap / r_t;
                            t1_new = t1_try * sc;
                            t2_new = t2_try * sc;
                        }} else {{
                            t1_new = t1_try;
                            t2_new = t2_try;
                        }}
                    }}
                    real_t dt1 = t1_new - con_lam[ci * 3 + 1];
                    real_t dt2 = t2_new - con_lam[ci * 3 + 2];
                    if (dt1 != R(0.0) || dt2 != R(0.0)) {{
                        con_lam[ci * 3 + 1] = t1_new;
                        con_lam[ci * 3 + 2] = t2_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_pgs[k] += dt1 * ws_J_at(ws_Zc, ci, 1, k, e, S)
                                       + dt2 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                        }}
                    }}
                }}
                for (int li = 0; li < n_l; ++li) {{
                    ws_lhist_at(ws_lim_hist, it, li, e, S) = lim_lam[li];
                    real_t sgn = (real_t)lim_sgn_i[li];
                    real_t v_l = sgn * qd_pgs[lim_dof[li]];
                    real_t dlam = (lim_vtgt[li] - v_l) / (lim_W[li] + cfm);
                    real_t lam_new = r_max(lim_lam[li] + dlam, R(0.0));
                    real_t dl = lam_new - lim_lam[li];
                    if (dl != R(0.0)) {{
                        lim_lam[li] = lam_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) qd_pgs[k] += dl * ws_lim_at(ws_lim_Z, li, k, e, S);
                    }}
                }}
            }}

            // =================================================================
            // STAGE 7 (Reverse): Exact Adjoint of Primal-Velocity-Cached PGS
            // =================================================================
            real_t bar_qd_pgs[FS_NV];
            for (int k = 0; k < FS_NV_RAW; ++k) bar_qd_pgs[k] = bar_qd_new[k];

            real_t bar_con_lam[FS_MAX_CONTACTS * 3];
            real_t bar_W00[FS_MAX_CONTACTS], bar_W11[FS_MAX_CONTACTS], bar_W12[FS_MAX_CONTACTS], bar_W22[FS_MAX_CONTACTS];
            real_t bar_bias[FS_MAX_CONTACTS], bar_mu_c[FS_MAX_CONTACTS];
            for (int ci = 0; ci < n_c; ++ci) {{
                bar_con_lam[ci * 3 + 0] = R(0.0);
                bar_con_lam[ci * 3 + 1] = R(0.0);
                bar_con_lam[ci * 3 + 2] = R(0.0);
                bar_W00[ci] = R(0.0); bar_W11[ci] = R(0.0); bar_W12[ci] = R(0.0); bar_W22[ci] = R(0.0);
                bar_bias[ci] = R(0.0); bar_mu_c[ci] = R(0.0);
                for (int d = 0; d < 3; ++d) {{
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        ws_J_at(ws_bar_Jc, ci, d, k, e, S) = R(0.0);
                        ws_J_at(ws_bar_Zc, ci, d, k, e, S) = R(0.0);
                    }}
                }}
            }}

            real_t bar_lim_lam[FS_MAX_LIMITS], bar_lim_W[FS_MAX_LIMITS], bar_lim_vtgt[FS_MAX_LIMITS];
            for (int li = 0; li < n_l; ++li) {{
                bar_lim_lam[li] = R(0.0); bar_lim_W[li] = R(0.0); bar_lim_vtgt[li] = R(0.0);
                for (int k = 0; k < FS_NV_RAW; ++k) ws_lim_at(ws_bar_lim_Z, li, k, e, S) = R(0.0);
            }}

            for (int it = FS_PGS_ITERS - 1; it >= 0; --it) {{
                // A. Reverse Unilateral Joint Limits
                for (int li = n_l - 1; li >= 0; --li) {{
                    real_t lam_new = lim_lam[li];
                    real_t lam_old = ws_lhist_at(ws_lim_hist, it, li, e, S);
                    real_t dl = lam_new - lam_old;
                    if (dl != R(0.0)) {{
                        for (int k = 0; k < FS_NV_RAW; ++k) qd_pgs[k] -= dl * ws_lim_at(ws_lim_Z, li, k, e, S);
                    }}
                    lim_lam[li] = lam_old;

                    real_t bar_dl = R(0.0);
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        bar_dl += bar_qd_pgs[k] * ws_lim_at(ws_lim_Z, li, k, e, S);
                        ws_lim_at(ws_bar_lim_Z, li, k, e, S) += dl * bar_qd_pgs[k];
                    }}
                    real_t bar_lam_new = bar_lim_lam[li] + bar_dl;
                    real_t bar_lam_old = -bar_dl;

                    real_t sgn = (real_t)lim_sgn_i[li];
                    real_t v_l = sgn * qd_pgs[lim_dof[li]];
                    real_t denom = lim_W[li] + cfm;
                    real_t dlam = (lim_vtgt[li] - v_l) / denom;
                    real_t lam_try = lam_old + dlam;
                    if (lam_try > R(0.0)) {{
                        bar_lam_old += bar_lam_new;
                        real_t bar_dlam = bar_lam_new;
                        bar_lim_vtgt[li] += bar_dlam / denom;
                        bar_qd_pgs[lim_dof[li]] += sgn * (-bar_dlam / denom);
                        bar_lim_W[li] += -bar_dlam * dlam / denom;
                    }}
                    bar_lim_lam[li] = bar_lam_old;
                }}

                // B. Reverse Contacts
                for (int ci = n_c - 1; ci >= 0; --ci) {{
                    real_t lam_n_new = con_lam[ci * 3 + 0];
                    real_t t1_new    = con_lam[ci * 3 + 1];
                    real_t t2_new    = con_lam[ci * 3 + 2];
                    real_t lam_n_old = ws_hist_at(ws_lam_hist, it, ci, 0, e, S);
                    real_t t1_old    = ws_hist_at(ws_lam_hist, it, ci, 1, e, S);
                    real_t t2_old    = ws_hist_at(ws_lam_hist, it, ci, 2, e, S);

                    // B1. Reverse Tangential Update
                    real_t dt1 = t1_new - t1_old;
                    real_t dt2 = t2_new - t2_old;
                    if (dt1 != R(0.0) || dt2 != R(0.0)) {{
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_pgs[k] -= dt1 * ws_J_at(ws_Zc, ci, 1, k, e, S)
                                       + dt2 * ws_J_at(ws_Zc, ci, 2, k, e, S);
                        }}
                    }}
                    con_lam[ci * 3 + 1] = t1_old;
                    con_lam[ci * 3 + 2] = t2_old;

                    real_t bar_dt1 = R(0.0), bar_dt2 = R(0.0);
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        bar_dt1 += bar_qd_pgs[k] * ws_J_at(ws_Zc, ci, 1, k, e, S);
                        bar_dt2 += bar_qd_pgs[k] * ws_J_at(ws_Zc, ci, 2, k, e, S);
                        ws_J_at(ws_bar_Zc, ci, 1, k, e, S) += dt1 * bar_qd_pgs[k];
                        ws_J_at(ws_bar_Zc, ci, 2, k, e, S) += dt2 * bar_qd_pgs[k];
                    }}
                    real_t bar_t1_new = bar_con_lam[ci * 3 + 1] + bar_dt1;
                    real_t bar_t2_new = bar_con_lam[ci * 3 + 2] + bar_dt2;
                    real_t bar_t1_old = -bar_dt1;
                    real_t bar_t2_old = -bar_dt2;
                    real_t bar_lam_n_from_tan = R(0.0);

                    real_t cap = con_mu[ci] * lam_n_new;
                    if (cap > R(1e-15)) {{
                        real_t vt1 = R(0.0), vt2 = R(0.0);
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            vt1 += ws_J_at(ws_Jc, ci, 1, k, e, S) * qd_pgs[k];
                            vt2 += ws_J_at(ws_Jc, ci, 2, k, e, S) * qd_pgs[k];
                        }}
                        real_t w11 = con_W11[ci] + cfm;
                        real_t w12 = con_W12[ci];
                        real_t w22 = con_W22[ci] + cfm;
                        real_t det_raw = w11 * w22 - w12 * w12;
                        real_t det = r_max(det_raw, R(1e-24));
                        real_t d1 = (-w22 * vt1 + w12 * vt2) / det;
                        real_t d2 = (w12 * vt1 - w11 * vt2) / det;
                        real_t t1_try = t1_old + d1;
                        real_t t2_try = t2_old + d2;
                        real_t r_t = r_hypot(t1_try, t2_try);

                        real_t bar_t1_try = R(0.0), bar_t2_try = R(0.0), bar_cap = R(0.0);
                        if (soft_cone_eps > R(0.0)) {{
                            real_t rho = r_t / cap;
                            real_t u = rho - R(1.0);
                            real_t sv = r_sqrt(u * u + soft_cone_eps * soft_cone_eps);
                            real_t sc = R(2.0) / (R(1.0) + rho + sv);
                            real_t dsc_drho = R(-0.5) * sc * sc * (R(1.0) + u / sv);
                            real_t bar_sc = bar_t1_new * t1_try + bar_t2_new * t2_try;
                            bar_t1_try = bar_t1_new * sc;
                            bar_t2_try = bar_t2_new * sc;
                            real_t bar_rho = bar_sc * dsc_drho;
                            bar_cap = -bar_rho * rho / cap;
                            real_t bar_rt = bar_rho / cap;
                            if (r_t > R(1e-15)) {{
                                bar_t1_try += bar_rt * (t1_try / r_t);
                                bar_t2_try += bar_rt * (t2_try / r_t);
                            }}
                        }} else if (r_t > cap) {{
                            real_t sc = cap / r_t;
                            real_t bar_sc = bar_t1_new * t1_try + bar_t2_new * t2_try;
                            bar_t1_try = bar_t1_new * sc;
                            bar_t2_try = bar_t2_new * sc;
                            bar_cap = bar_sc / r_t;
                            real_t bar_rt = -bar_sc * sc / r_t;
                            bar_t1_try += bar_rt * (t1_try / r_t);
                            bar_t2_try += bar_rt * (t2_try / r_t);
                        }} else {{
                            bar_t1_try = bar_t1_new;
                            bar_t2_try = bar_t2_new;
                        }}

                        bar_mu_c[ci] += bar_cap * lam_n_new;
                        bar_lam_n_from_tan += bar_cap * con_mu[ci];

                        bar_t1_old += bar_t1_try;
                        bar_t2_old += bar_t2_try;
                        real_t bar_d1 = bar_t1_try, bar_d2 = bar_t2_try;

                        real_t bar_vt1 = (-w22 * bar_d1 + w12 * bar_d2) / det;
                        real_t bar_vt2 = ( w12 * bar_d1 - w11 * bar_d2) / det;
                        real_t bar_det = (det_raw > R(1e-24)) ? (-(bar_d1 * d1 + bar_d2 * d2) / det) : R(0.0);
                        bar_W11[ci] += -bar_d2 * vt2 / det + bar_det * w22;
                        bar_W22[ci] += -bar_d1 * vt1 / det + bar_det * w11;
                        bar_W12[ci] += (bar_d1 * vt2 + bar_d2 * vt1) / det - R(2.0) * bar_det * w12;

                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            ws_J_at(ws_bar_Jc, ci, 1, k, e, S) += bar_vt1 * qd_pgs[k];
                            ws_J_at(ws_bar_Jc, ci, 2, k, e, S) += bar_vt2 * qd_pgs[k];
                            bar_qd_pgs[k] += bar_vt1 * ws_J_at(ws_Jc, ci, 1, k, e, S)
                                           + bar_vt2 * ws_J_at(ws_Jc, ci, 2, k, e, S);
                        }}
                    }}
                    bar_con_lam[ci * 3 + 1] = bar_t1_old;
                    bar_con_lam[ci * 3 + 2] = bar_t2_old;

                    // B2. Reverse Normal Update
                    real_t delta_n = lam_n_new - lam_n_old;
                    if (delta_n != R(0.0)) {{
                        for (int k = 0; k < FS_NV_RAW; ++k) qd_pgs[k] -= delta_n * ws_J_at(ws_Zc, ci, 0, k, e, S);
                    }}
                    con_lam[ci * 3 + 0] = lam_n_old;

                    real_t bar_delta_n = R(0.0);
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        bar_delta_n += bar_qd_pgs[k] * ws_J_at(ws_Zc, ci, 0, k, e, S);
                        ws_J_at(ws_bar_Zc, ci, 0, k, e, S) += delta_n * bar_qd_pgs[k];
                    }}
                    real_t bar_lam_n_new = bar_con_lam[ci * 3 + 0] + bar_lam_n_from_tan + bar_delta_n;
                    real_t bar_lam_n_old = -bar_delta_n;

                    real_t vn = R(0.0);
                    for (int k = 0; k < FS_NV_RAW; ++k) vn += ws_J_at(ws_Jc, ci, 0, k, e, S) * qd_pgs[k];
                    real_t w_nn = con_W00[ci] + cfm;
                    real_t dlam_n = (con_bias[ci] - vn) / w_nn;
                    real_t lam_n_try = lam_n_old + dlam_n;
                    if (lam_n_try > R(0.0)) {{
                        bar_lam_n_old += bar_lam_n_new;
                        real_t bar_dlam_n = bar_lam_n_new;
                        bar_bias[ci] += bar_dlam_n / w_nn;
                        real_t bar_vn = -bar_dlam_n / w_nn;
                        bar_W00[ci] += -bar_dlam_n * dlam_n / w_nn;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            ws_J_at(ws_bar_Jc, ci, 0, k, e, S) += bar_vn * qd_pgs[k];
                            bar_qd_pgs[k] += bar_vn * ws_J_at(ws_Jc, ci, 0, k, e, S);
                        }}
                    }}
                    bar_con_lam[ci * 3 + 0] = bar_lam_n_old;
                }}
            }}

            // =================================================================
            // STAGE 6 (Reverse): Bias, Delassus W_c & Z_c, Joint Limits, Free Solve
            // Reuses cached L^T D L factors (ZERO re-factorization of M_eff!)
            // Sparse L1-resident bar_M accumulation (only diagonal + ltdl_pairs!)
            // =================================================================
            real_t bar_M_diag[FS_NV], bar_M_off[FS_NNZ_LTDL];
            for (int k = 0; k < FS_NV_RAW; ++k) bar_M_diag[k] = R(0.0);
            for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) bar_M_off[idx] = R(0.0);

            real_t bar_pen[FS_MAX_CONTACTS];
            for (int ci = 0; ci < n_c; ++ci) {{
                bar_pen[ci] = R(0.0);
                g_mu += bar_mu_c[ci] * con_mu_base[ci];

                // Pull back con_bias[ci]
                const real_t* ci_f = col_static_f + c_cid[ci] * 10;
                real_t rest = ci_f[9];
                real_t pen = con_pen[ci];
                real_t vn_pre = con_vn_pre[ci];
                real_t v_rest = (rest > R(0.0) && vn_pre < R(-0.5)) ? (-rest * vn_pre) : R(0.0);
                if (pen > R(0.0)) {{
                    real_t v_erp = erp * pen / h;
                    real_t v_erp_c = r_min(v_erp, max_baumgarte_vel);
                    if (v_erp_c >= v_rest) {{
                        if (v_erp < max_baumgarte_vel) {{
                            bar_pen[ci] += bar_bias[ci] * (erp / h);
                        }}
                    }} else if (rest > R(0.0) && vn_pre < R(-0.5)) {{
                        real_t bar_vn_pre = -rest * bar_bias[ci];
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            ws_J_at(ws_bar_Jc, ci, 0, k, e, S) += bar_vn_pre * qd_k[k];
                            bar_qd_prev[k] += bar_vn_pre * ws_J_at(ws_Jc, ci, 0, k, e, S);
                        }}
                    }}
                }} else {{
                    bar_pen[ci] += bar_bias[ci] / h;
                }}

                // Pull back W_c = J_c Z_c
                for (int k = 0; k < FS_NV_RAW; ++k) {{
                    ws_J_at(ws_bar_Jc, ci, 0, k, e, S) += bar_W00[ci] * ws_J_at(ws_Zc, ci, 0, k, e, S);
                    ws_J_at(ws_bar_Zc, ci, 0, k, e, S) += bar_W00[ci] * ws_J_at(ws_Jc, ci, 0, k, e, S);

                    ws_J_at(ws_bar_Jc, ci, 1, k, e, S) += bar_W11[ci] * ws_J_at(ws_Zc, ci, 1, k, e, S)
                                                        + bar_W12[ci] * ws_J_at(ws_Zc, ci, 2, k, e, S);
                    ws_J_at(ws_bar_Zc, ci, 1, k, e, S) += bar_W11[ci] * ws_J_at(ws_Jc, ci, 1, k, e, S);
                    ws_J_at(ws_bar_Zc, ci, 2, k, e, S) += bar_W12[ci] * ws_J_at(ws_Jc, ci, 1, k, e, S);

                    ws_J_at(ws_bar_Jc, ci, 2, k, e, S) += bar_W22[ci] * ws_J_at(ws_Zc, ci, 2, k, e, S);
                    ws_J_at(ws_bar_Zc, ci, 2, k, e, S) += bar_W22[ci] * ws_J_at(ws_Jc, ci, 2, k, e, S);
                }}

                // Pull back M_eff * Z_c[:, d] = J_c[d, :] via cached L^T D L
                real_t bzc[FS_NV], z_loc[FS_NV], eta[FS_NV];
                for (int d = 0; d < 3; ++d) {{
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        bzc[k] = ws_J_at(ws_bar_Zc, ci, d, k, e, S);
                        z_loc[k] = ws_J_at(ws_Zc, ci, d, k, e, S);
                    }}
                    fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, bzc, eta);
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        ws_J_at(ws_bar_Jc, ci, d, k, e, S) += eta[k];
                        bar_M_diag[k] -= eta[k] * z_loc[k];
                    }}
                    for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) {{
                        int rk = ltdl_pairs_k[idx], ci_k = ltdl_col_idx[idx];
                        bar_M_off[idx] -= R(0.5) * (eta[rk] * z_loc[ci_k] + z_loc[rk] * eta[ci_k]);
                    }}
                }}
            }}

            // Pull back active unilateral joint limits
            for (int li = 0; li < n_l; ++li) {{
                int b = lim_body[li], vo = lim_dof[li], sgn_i = lim_sgn_i[li];
                const int* bi = body_meta_i + b * 6;
                const real_t* bf = body_static_f + b * 55;
                int qo = bi[2];
                real_t qk = q_k[qo];
                real_t pen = (sgn_i > 0) ? (bf[17] - qk) : (qk - bf[18]);
                real_t vt_raw = (pen > R(0.0)) ? (erp * pen / h) : (pen / h);
                if (vt_raw < max_baumgarte_vel) {{
                    real_t b_pen = bar_lim_vtgt[li] * ((pen > R(0.0)) ? (erp / h) : (R(1.0) / h));
                    bar_q_prev[qo] += (sgn_i > 0) ? (-b_pen) : (+b_pen);
                }}
                ws_lim_at(ws_bar_lim_Z, li, vo, e, S) += (real_t)sgn_i * bar_lim_W[li];
                real_t bzl[FS_NV], z_loc[FS_NV], eta[FS_NV];
                for (int k = 0; k < FS_NV_RAW; ++k) {{
                    bzl[k] = ws_lim_at(ws_bar_lim_Z, li, k, e, S);
                    z_loc[k] = ws_lim_at(ws_lim_Z, li, k, e, S);
                }}
                fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, bzl, eta);
                for (int k = 0; k < FS_NV_RAW; ++k) bar_M_diag[k] -= eta[k] * z_loc[k];
                for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) {{
                    int rk = ltdl_pairs_k[idx], ci_k = ltdl_col_idx[idx];
                    bar_M_off[idx] -= R(0.5) * (eta[rk] * z_loc[ci_k] + z_loc[rk] * eta[ci_k]);
                }}
            }}

            // Pull back M_eff * qd_free = rhs_q via cached L^T D L
            real_t bar_rhs_q[FS_NV];
            fs_ltdl_solve(L_vals, D_vec, ltdl_row_ptr, ltdl_col_idx, bar_qd_pgs, bar_rhs_q);
            for (int k = 0; k < FS_NV_RAW; ++k) bar_M_diag[k] -= bar_rhs_q[k] * qd_free[k];
            for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) {{
                int rk = ltdl_pairs_k[idx], ci_k = ltdl_col_idx[idx];
                bar_M_off[idx] -= R(0.5) * (bar_rhs_q[rk] * qd_free[ci_k] + qd_free[rk] * bar_rhs_q[ci_k]);
            }}

            // =================================================================
            // STAGE 5 (Reverse): Contact Jacobians, Tangent Basis & SDF World Query
            // =================================================================
            for (int i = 0; i < FS_NB * 3; ++i) {{ bar_p_w[i] = R(0.0); bar_r_rel[i] = R(0.0); }}
            for (int i = 0; i < FS_NB * 4; ++i) bar_q_w[i] = R(0.0);
            for (int i = 0; i < FS_NB * 9; ++i) {{ bar_R_w[i] = R(0.0); bar_E_rel[i] = R(0.0); }}
            for (int i = 0; i < FS_NB * 6; ++i) {{ bar_v_b[i] = R(0.0); bar_a_b[i] = R(0.0); bar_f_acc[i] = R(0.0); }}

            for (int ci = 0; ci < n_c; ++ci) {{
                int cid = c_cid[ci], ptk = c_ptk[ci];
                const int* ci_i = col_meta_i + cid * 3;
                const real_t* ci_f = col_static_f + cid * 10;
                int b = ci_i[0];
                real_t r_c = ci_f[6];

                real_t bar_pcon[3] = {{R(0.0), R(0.0), R(0.0)}};
                real_t bar_n[3]    = {{R(0.0), R(0.0), R(0.0)}};
                real_t bar_t1[3]   = {{R(0.0), R(0.0), R(0.0)}};
                real_t bar_t2[3]   = {{R(0.0), R(0.0), R(0.0)}};

                fs_point_contact_jacobian_bwd(
                    b, con_pcon + ci * 3,
                    con_n + ci * 3, con_t1 + ci * 3, con_t2 + ci * 3,
                    body_meta_i, body_static_f, p_w, R_w, E_rel, r_rel,
                    ci, e, S, ws_bar_Jc,
                    bar_pcon, bar_n, bar_t1, bar_t2,
                    bar_p_w, bar_R_w, bar_E_rel, bar_r_rel
                );
                contact_tangent_basis_bwd(con_n + ci * 3, con_t1 + ci * 3, bar_t1, bar_t2, bar_n);

                real_t bar_pq[3] = {{bar_pcon[0], bar_pcon[1], bar_pcon[2]}};
                bar_n[0] -= r_c * bar_pcon[0];
                bar_n[1] -= r_c * bar_pcon[1];
                bar_n[2] -= r_c * bar_pcon[2];
                real_t bar_phi = -bar_pen[ci];

                sdf_world_query_bwd(
                    con_pq[ci * 3 + 0], con_pq[ci * 3 + 1], con_pq[ci * 3 + 2],
                    sdf_buf, bar_phi, bar_n, bar_pq
                );

                real_t u_s = pt_kind_u(ptk);
                real_t p_loc[3] = {{
                    (R(1.0) - u_s) * ci_f[0] + u_s * ci_f[3],
                    (R(1.0) - u_s) * ci_f[1] + u_s * ci_f[4],
                    (R(1.0) - u_s) * ci_f[2] + u_s * ci_f[5]
                }};
                bar_p_w[b * 3 + 0] += bar_pq[0];
                bar_p_w[b * 3 + 1] += bar_pq[1];
                bar_p_w[b * 3 + 2] += bar_pq[2];
                mat3_outer_add(bar_pq, p_loc, bar_R_w + b * 9);
            }}

            // =================================================================
            // STAGE 4 (Reverse): Implicit Joint PD & rhs_q = M * qd - h * c_bias
            // =================================================================
            for (int b = 0; b < FS_NB; ++b) {{
                const int* bi = body_meta_i + b * 6;
                int jt = bi[1];
                if (jt != FS_JT_REVOLUTE && jt != FS_JT_PRISMATIC) continue;
                int qo = bi[2], vo = bi[3], aid = bi[4];
                const real_t* bf = body_static_f + b * 55;
                real_t kp0 = bf[13], kd0 = bf[14];
                real_t bM_diag = bar_M_diag[vo];
                real_t br = bar_rhs_q[vo];
                if (aid >= 0) {{
                    real_t kp = kp0 * kp_scale, kd = kd0 * kd_scale;
#if FS_NACT > 0
                    real_t tgt = q_tgt[aid];
#else
                    real_t tgt = R(0.0);
#endif
                    real_t qk = q_k[qo], qdk = qd_k[vo];
                    real_t tau_pred = kp * (tgt - qk) - kd * qdk;
                    real_t tlim = bf[15], wlim = bf[16];
                    real_t tcap = tlim;
                    bool derate_active = false;
                    real_t derate_raw = R(1.0);
                    if (wlim > R(0.0) && tau_pred * qdk > R(0.0)) {{
                        derate_raw = R(1.0) - r_abs(qdk) / wlim;
                        tcap = tlim * r_clamp(derate_raw, R(0.0), R(1.0));
                        derate_active = (derate_raw > R(0.0) && derate_raw < R(1.0));
                    }}
                    if (r_abs(tau_pred) <= tcap) {{
                        g_kp += kp0 * (h * h * bM_diag + h * (tgt - qk) * br);
                        g_kd += kd0 * (h * bM_diag);
#if FS_NACT > 0
                        g_tgt_step[aid] += h * kp * br;
#endif
                        bar_q_prev[qo] -= h * kp * br;
                    }} else {{
                        g_kd += kd0 * (h * bM_diag + h * qdk * br);
                        real_t d_qdk = h * kd * br;
                        if (derate_active) {{
                            real_t s_tau = (tau_pred >= R(0.0)) ? R(1.0) : R(-1.0);
                            real_t s_qd  = (qdk >= R(0.0)) ? R(1.0) : R(-1.0);
                            d_qdk += h * br * s_tau * (-tlim / wlim) * s_qd;
                        }}
                        bar_qd_prev[vo] += d_qdk;
                    }}
                }} else {{
                    g_kd += kd0 * (h * bM_diag);
                }}
            }}

            real_t bar_c_bias[FS_NV];
            for (int k = 0; k < FS_NV_RAW; ++k) {{
                bar_c_bias[k] = -h * bar_rhs_q[k];
                bar_qd_prev[k] += (ws_M_at(ws_M, k, k, e, S) + armature_f[k]) * bar_rhs_q[k];
                bar_M_diag[k] += bar_rhs_q[k] * qd_k[k];
                ws_M_at(ws_bar_M, k, k, e, S) = bar_M_diag[k];
            }}
            for (int idx = 0; idx < FS_NNZ_LTDL_RAW; ++idx) {{
                int rk = ltdl_pairs_k[idx], ci_k = ltdl_col_idx[idx];
                real_t mv = ws_M_at(ws_M, rk, ci_k, e, S);
                bar_qd_prev[rk] += mv * bar_rhs_q[ci_k];
                bar_qd_prev[ci_k] += mv * bar_rhs_q[rk];
                real_t bm = bar_M_off[idx] + R(0.5) * (bar_rhs_q[rk] * qd_k[ci_k] + qd_k[rk] * bar_rhs_q[ci_k]);
                ws_M_at(ws_bar_M, rk, ci_k, e, S) = bm;
                ws_M_at(ws_bar_M, ci_k, rk, e, S) = bm;
            }}

            // =================================================================
            // STAGES 3, 2, 1 (Reverse): Exact CRBA, RNEA, FK Adjoints
            // =================================================================
            fs_crba_bwd(
                e, S, body_meta_i, body_static_f, E_rel, r_rel,
                ws_Ic, ws_bar_M, ws_bar_Ic, bar_E_rel, bar_r_rel, g_mass
            );
            fs_rnea_bwd(
                mass_scale, grav, body_meta_i, body_static_f, qd_k,
                E_rel, r_rel, v_b, a_b, f_acc, bar_c_bias,
                bar_R_w, bar_E_rel, bar_r_rel, bar_v_b, bar_a_b, bar_f_acc,
                bar_qd_prev, g_mass
            );
            fs_fk_bwd(
                body_meta_i, body_static_f, q_k, q_w, R_w, E_rel, r_rel, v_b,
                bar_p_w, bar_q_w, bar_R_w, bar_E_rel, bar_r_rel, bar_v_b,
                bar_q_prev, bar_qd_prev
            );

            for (int i = 0; i < FS_NQ_RAW; ++i) bar_q_cur[i] = bar_q_prev[i];
            for (int i = 0; i < FS_NV_RAW; ++i) bar_qd_cur[i] = bar_qd_prev[i];
        }}

#if FS_NACT > 0
        int64_t base_tc = ((int64_t)e * T_ctrl + tc) * FS_NACT;
        for (int a = 0; a < FS_NACT; ++a) out_gact_tgt[base_tc + a] = g_tgt_step[a];
#endif
    }}

    // Write initial-state gradients
    for (int i = 0; i < FS_NQ_RAW; ++i) out_gq0[(int64_t)e * FS_NQ_RAW + i] = bar_q_cur[i];
    for (int i = 0; i < FS_NV_RAW; ++i) out_gqd0[(int64_t)e * FS_NV_RAW + i] = bar_qd_cur[i];

    // Write physical parameter gradients respecting positivity clamp guards
    out_gparams[(int64_t)e * 4 + DP_MASS] = (raw_m  > DP_MIN_SCALE) ? g_mass : R(0.0);
    out_gparams[(int64_t)e * 4 + DP_MU]   = (raw_mu > DP_MIN_SCALE) ? g_mu   : R(0.0);
    out_gparams[(int64_t)e * 4 + DP_KP]   = (raw_kp > DP_MIN_SCALE) ? g_kp   : R(0.0);
    out_gparams[(int64_t)e * 4 + DP_KD]   = (raw_kd > DP_MIN_SCALE) ? g_kd   : R(0.0);
}}
"""


# ---------------------------------------------------------------------------
# Native torch.autograd.Function Wrapper
# ---------------------------------------------------------------------------
class _FeatherstoneDiffRolloutFn(torch.autograd.Function):
    """Native ``torch.autograd.Function`` backed by NVRTC forward-tape & exact adjoint kernels."""

    @staticmethod
    def forward(
        ctx,
        sim: FeatherstoneDiffGpuSolver,
        substeps_per_step: int,
        q0: torch.Tensor,
        qd0: torch.Tensor,
        act_targets: torch.Tensor,
        diff_params: torch.Tensor,
    ):
        B = int(q0.size(0))
        T_ctrl = int(act_targets.size(1))
        sub = int(substeps_per_step)
        N_sub = T_ctrl * sub
        if B != sim.batch:
            raise ValueError(f'Batch mismatch: FeatherstoneDiffGpuSolver(batch={sim.batch}) vs input B={B}')
        if T_ctrl < 1 or sub < 1:
            raise ValueError(f'T_ctrl ({T_ctrl}) and substeps_per_step ({sub}) must be >= 1')

        nq, nv, n_act = sim.n_q, sim.n_v, sim.n_act
        dev, dt_t = sim.device, sim.dtype
        for name, t, shp in (
            ('q0', q0, (B, nq)),
            ('qd0', qd0, (B, nv)),
            ('act_targets', act_targets, (B, T_ctrl, n_act)),
            ('diff_params', diff_params, (B, 4)),
        ):
            if tuple(t.shape) != shp:
                raise ValueError(f'{name} must have shape {shp}, got {tuple(t.shape)}')
            if t.device != dev:
                raise ValueError(f'{name} must be on device {dev}, got {t.device}')
            if t.dtype != dt_t:
                raise ValueError(f'{name} must have dtype {dt_t}, got {t.dtype}')

        q0_c = q0.contiguous()
        qd0_c = qd0.contiguous()
        tgt_c = act_targets.contiguous()
        dp_c = diff_params.contiguous()

        S = sim._soa_stride
        tape_q = torch.empty((N_sub + 1, max(nq, 1), S), device=dev, dtype=dt_t)
        tape_qd = torch.empty((N_sub + 1, max(nv, 1), S), device=dev, dtype=dt_t)
        tape_L = torch.empty((N_sub, max(sim.nnz_ltdl, 1), S), device=dev, dtype=dt_t)
        tape_D = torch.empty((N_sub, max(nv, 1), S), device=dev, dtype=dt_t)
        tape_con_meta = torch.empty((N_sub, 1 + 2 * sim.max_contacts, S), device=dev, dtype=torch.int32)
        tape_con_lam = torch.empty((N_sub, 3 * sim.max_contacts, S), device=dev, dtype=dt_t)
        tape_lim_meta = torch.empty((N_sub, 1 + 2 * sim._max_limits, S), device=dev, dtype=torch.int32)

        out_q_traj = torch.empty((B, T_ctrl, nq), device=dev, dtype=dt_t)
        out_qd_traj = torch.empty((B, T_ctrl, nv), device=dev, dtype=dt_t)
        out_failed = torch.empty((B,), device=dev, dtype=torch.uint8)

        c_real = ctypes.c_double if dt_t == torch.float64 else ctypes.c_float
        blocks = (B + sim.BLOCK_THREADS - 1) // sim.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(S),
            ctypes.c_int(T_ctrl),
            ctypes.c_int(sub),
            c_real(sim.dt),
            c_real(sim.erp),
            c_real(sim.cfm),
            c_real(sim.speculative_margin),
            c_real(sim.max_baumgarte_vel),
            c_real(sim.soft_cone_eps),
            *sim._static_ptrs,
            _ptr(q0_c),
            _ptr(qd0_c),
            _ptr(tgt_c),
            _ptr(dp_c),
            _ptr(tape_q),
            _ptr(tape_qd),
            _ptr(tape_L),
            _ptr(tape_D),
            _ptr(tape_con_meta),
            _ptr(tape_con_lam),
            _ptr(tape_lim_meta),
            _ptr(sim._ws_Ic),
            _ptr(sim._ws_M),
            _ptr(sim._ws_Jc),
            _ptr(sim._ws_Zc),
            _ptr(sim._ws_lim_Z),
            _ptr(out_q_traj),
            _ptr(out_qd_traj),
            _ptr(out_failed),
        ]
        sim._mod.launch('featherstone_diff_fwd_kernel', (blocks, 1, 1), (sim.BLOCK_THREADS, 1, 1), args)

        failed_bool = out_failed != 0
        sim.last_failed = failed_bool
        sim.failed_mask = failed_bool

        ctx.sim = sim
        ctx.T_ctrl = T_ctrl
        ctx.substeps_per_step = sub
        ctx.save_for_backward(
            tgt_c, dp_c, tape_q, tape_qd, tape_L, tape_D,
            tape_con_meta, tape_con_lam, tape_lim_meta, out_failed,
        )
        return out_q_traj, out_qd_traj

    @staticmethod
    def backward(
        ctx,
        grad_q_traj: torch.Tensor | None,
        grad_qd_traj: torch.Tensor | None,
    ):
        sim: FeatherstoneDiffGpuSolver = ctx.sim
        T_ctrl: int = ctx.T_ctrl
        sub: int = ctx.substeps_per_step
        (
            tgt_c, dp_c, tape_q, tape_qd, tape_L, tape_D,
            tape_con_meta, tape_con_lam, tape_lim_meta, out_failed,
        ) = ctx.saved_tensors

        B, S = sim.batch, sim._soa_stride
        nq, nv, n_act = sim.n_q, sim.n_v, sim.n_act
        dev, dt_t = sim.device, sim.dtype

        gq_c = None if grad_q_traj is None else grad_q_traj.contiguous()
        gqd_c = None if grad_qd_traj is None else grad_qd_traj.contiguous()

        out_gq0 = torch.empty((B, nq), device=dev, dtype=dt_t)
        out_gqd0 = torch.empty((B, nv), device=dev, dtype=dt_t)
        out_gact_tgt = torch.empty((B, T_ctrl, n_act), device=dev, dtype=dt_t)
        out_gparams = torch.empty((B, 4), device=dev, dtype=dt_t)

        c_real = ctypes.c_double if dt_t == torch.float64 else ctypes.c_float
        blocks = (B + sim.BLOCK_THREADS - 1) // sim.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(S),
            ctypes.c_int(T_ctrl),
            ctypes.c_int(sub),
            c_real(sim.dt),
            c_real(sim.erp),
            c_real(sim.cfm),
            c_real(sim.speculative_margin),
            c_real(sim.max_baumgarte_vel),
            c_real(sim.soft_cone_eps),
            *sim._static_ptrs,
            _ptr(tgt_c),
            _ptr(dp_c),
            _ptr(tape_q),
            _ptr(tape_qd),
            _ptr(tape_L),
            _ptr(tape_D),
            _ptr(tape_con_meta),
            _ptr(tape_con_lam),
            _ptr(tape_lim_meta),
            _ptr(out_failed),
            _ptr(gq_c),
            _ptr(gqd_c),
            _ptr(sim._ws_Ic),
            _ptr(sim._ws_bar_Ic),
            _ptr(sim._ws_M),
            _ptr(sim._ws_bar_M),
            _ptr(sim._ws_Jc),
            _ptr(sim._ws_Zc),
            _ptr(sim._ws_bar_Jc),
            _ptr(sim._ws_bar_Zc),
            _ptr(sim._ws_lim_Z),
            _ptr(sim._ws_bar_lim_Z),
            _ptr(sim._ws_lam_hist),
            _ptr(sim._ws_lim_hist),
            _ptr(out_gq0),
            _ptr(out_gqd0),
            _ptr(out_gact_tgt),
            _ptr(out_gparams),
        ]
        sim._mod.launch('featherstone_diff_bwd_kernel', (blocks, 1, 1), (sim.BLOCK_THREADS, 1, 1), args)

        return None, None, out_gq0, out_gqd0, out_gact_tgt, out_gparams


# ---------------------------------------------------------------------------
# Differentiable Generalized-Coordinate Featherstone NVRTC GPU Solver Class
# ---------------------------------------------------------------------------
class FeatherstoneDiffGpuSolver:
    """Differentiable generalized-coordinate Featherstone + Delassus PGS NVRTC GPU engine."""

    BLOCK_THREADS: int = 64

    def __init__(
        self,
        graph: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.005,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float64,
        pgs_iters: int = 8,
        erp: float = 0.25,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_contacts: int = 16,
        max_baumgarte_vel: float = 2.0,
        soft_cone_eps: float = 0.0,
    ) -> None:
        if not is_featherstone_diff_gpu_available():
            raise RuntimeError('CUDA GPU + NVRTC driver runtime required for FeatherstoneDiffGpuSolver')
        if batch < 1 or not (0.0 < dt <= 0.05):
            raise ValueError(f'Invalid batch ({batch}) or dt ({dt})')
        if pgs_iters < 0 or max_contacts < 1 or soft_cone_eps < 0.0:
            raise ValueError(
                f'Invalid pgs_iters ({pgs_iters}), max_contacts ({max_contacts}), or soft_cone_eps ({soft_cone_eps})'
            )

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
        if dtype not in (torch.float64, torch.float32):
            raise ValueError(f'FeatherstoneDiffGpuSolver supports float64 or float32, got {dtype}')

        if isinstance(graph, ArticulationTree):
            self.tree = graph
            self.graph = graph.source_graph
        else:
            self.graph = graph
            self.tree = compile_articulation_tree(graph)

        if self.tree.has_beams:
            raise ValueError(
                'FeatherstoneDiffGpuSolver supports rigid articulation trees (n_beams == 0); '
                'use FlexGraphDiffGpuSolver for flexible-beam graphs'
            )

        global _NEXT_FS_DIFF_UID
        _NEXT_FS_DIFF_UID += 1
        self._const_uid: int = _NEXT_FS_DIFF_UID

        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = dev
        self.dtype = dtype
        self.active_backend: str = 'featherstone_diff_gpu_nvrtc'
        self.pgs_iters = int(pgs_iters)
        self.erp = float(erp)
        self.cfm = float(cfm)
        self.speculative_margin = float(speculative_margin)
        self.max_contacts = int(max_contacts)
        self.max_baumgarte_vel = float(max_baumgarte_vel)
        self.soft_cone_eps = float(soft_cone_eps)

        self.n_bodies = int(self.tree.n_bodies)
        self.n_q = int(self.tree.n_q)
        self.n_v = int(self.tree.n_v)
        self.n_act = int(self.tree.n_act)
        self.n_actuators = self.n_act
        self.n_feet = int(self.tree.n_feet)
        self.n_colliders = int(self.tree.n_colliders)
        self.nnz_ltdl = int(self.tree.nnz_ltdl)
        self._max_limits = max(sum(1 for h in self.tree.has_limits if h), 1)

        self._compile_and_allocate()

    def _compile_and_allocate(self) -> None:
        tree = self.tree
        dev, dt_t = self.device, self.dtype
        B = self.batch

        # 1. Body metadata & spatial inertias (matching FeatherstoneRefSolver bit-for-bit)
        body_meta_i: list[int] = []
        body_static_f: list[float] = []
        eye3 = np.eye(3, dtype=np.float64)
        for b in range(tree.n_bodies):
            body_meta_i.extend([
                int(tree.parent[b]),
                int(tree.joint_type[b]),
                int(tree.q_offset[b]),
                int(tree.v_offset[b]),
                int(tree.act_idx_of_body[b]),
                1 if tree.has_limits[b] else 0,
            ])
            q_t = torch.tensor(tree.X_T_quat[b], dtype=torch.float64)
            ax_l = torch.tensor(tree.axis_local[b], dtype=torch.float64)
            ax_in_p = quat_rotate(q_t, ax_l).tolist()

            m = float(tree.mass[b])
            c = np.asarray(tree.com[b], dtype=np.float64)
            Ic = np.asarray(tree.I_body[b], dtype=np.float64).reshape(3, 3)
            Sc = np.array([
                [0.0, -c[2], c[1]],
                [c[2], 0.0, -c[0]],
                [-c[1], c[0], 0.0],
            ], dtype=np.float64)
            I0 = Ic + m * (float(np.dot(c, c)) * eye3 - np.outer(c, c))
            Isp = np.zeros((6, 6), dtype=np.float64)
            Isp[:3, :3] = I0
            Isp[:3, 3:] = m * Sc
            Isp[3:, :3] = -m * Sc
            Isp[3:, 3:] = m * eye3

            body_static_f.extend([
                float(tree.X_T_pos[b][0]), float(tree.X_T_pos[b][1]), float(tree.X_T_pos[b][2]),
                float(tree.X_T_quat[b][0]), float(tree.X_T_quat[b][1]),
                float(tree.X_T_quat[b][2]), float(tree.X_T_quat[b][3]),
                float(tree.axis_local[b][0]), float(tree.axis_local[b][1]), float(tree.axis_local[b][2]),
                float(ax_in_p[0]), float(ax_in_p[1]), float(ax_in_p[2]),
                float(tree.kp[b]), float(tree.kd[b]), float(tree.tau_max[b]),
                float(tree.omega_max[b]), float(tree.q_min[b]), float(tree.q_max[b]),
            ])
            body_static_f.extend(Isp.reshape(-1).tolist())

        self._body_meta_i = torch.tensor(body_meta_i, device=dev, dtype=torch.int32)
        self._body_static_f = torch.tensor(body_static_f, device=dev, dtype=dt_t)
        self._armature_f = torch.tensor(
            tree.armature if tree.armature else [0.0], device=dev, dtype=dt_t
        )
        self.q_default = torch.tensor(
            tree.q_default if tree.q_default else [0.0], device=dev, dtype=dt_t
        )
        self.act_default = torch.tensor(
            tree.act_default if tree.act_default else [], device=dev, dtype=dt_t
        )

        grav = self.world.gravity_m_s2 if self.world is not None else tree.gravity
        if grav == (0.0, 0.0, -9.81) and tree.gravity != (0.0, 0.0, -9.81):
            grav = tree.gravity
        self._grav_f = torch.tensor([float(grav[0]), float(grav[1]), float(grav[2])], device=dev, dtype=dt_t)

        # 2. Precompute flat L^T D L update index table (zero lookup in CUDA!)
        ltdl_upd_idx: list[int] = []
        row_ptr = tree.ltdl_row_ptr
        col_idx = tree.ltdl_col_idx
        emap = tree.ltdl_entry_map
        for k in range(tree.n_v - 1, -1, -1):
            rs, re = row_ptr[k], row_ptr[k + 1]
            for p_i in range(re - rs):
                i = col_idx[rs + p_i]
                for p_j in range(p_i):
                    j = col_idx[rs + p_j]
                    ltdl_upd_idx.append(int(emap[(i, j)]))
        pairs_k = [int(k) for k, _ in tree.ltdl_pairs]

        self._ltdl_row_ptr = torch.tensor(row_ptr, device=dev, dtype=torch.int32)
        self._ltdl_col_idx = torch.tensor(col_idx if col_idx else [0], device=dev, dtype=torch.int32)
        self._ltdl_pairs_k = torch.tensor(pairs_k if pairs_k else [0], device=dev, dtype=torch.int32)
        self._ltdl_upd_idx = torch.tensor(ltdl_upd_idx if ltdl_upd_idx else [0], device=dev, dtype=torch.int32)

        # 3. Capsule/Sphere colliders & world materials + differentiable SDF codegen
        col_meta_i: list[int] = []
        col_static_f: list[float] = []
        for col in tree.colliders:
            col_meta_i.extend([
                int(col.body_id),
                1 if col.is_sphere else 0,
                1 if col.is_foot else 0,
            ])
            col_static_f.extend([
                float(col.p_a[0]), float(col.p_a[1]), float(col.p_a[2]),
                float(col.p_b[0]), float(col.p_b[1]), float(col.p_b[2]),
                float(col.radius_m), float(col.length), float(col.mu), float(col.restitution),
            ])
        self._col_meta_i = torch.tensor(col_meta_i if col_meta_i else [0, 1, 0], device=dev, dtype=torch.int32)
        self._col_static_f = torch.tensor(col_static_f if col_static_f else [0.0] * 10, device=dev, dtype=dt_t)

        mats = self.world.materials
        mat_mu = [float(m.mu_scale) for m in mats] if mats else [1.0]
        self._mat_mu_f = torch.tensor(mat_mu, device=dev, dtype=dt_t)

        sdf_cg = _DiffSdfCodegen()
        sdf_code, sdf_vals = sdf_cg.emit(self.world)
        self._sdf_buf = torch.tensor(sdf_vals, device=dev, dtype=dt_t)

        # Cached PyTorch tensors for differentiable fk_diff
        self._fk_X_T_pos = torch.tensor(tree.X_T_pos, device=dev, dtype=dt_t)
        self._fk_X_T_quat = torch.tensor(tree.X_T_quat, device=dev, dtype=dt_t)
        self._fk_axis = torch.tensor(tree.axis_local, device=dev, dtype=dt_t)
        self._fk_anchor_b = torch.tensor(tree.anchor_b, device=dev, dtype=dt_t)

        # 4. Compile & cache topology-specialized NVRTC forward + backward module
        use_fp64 = (dt_t == torch.float64)
        max_depth = max((len(ch) for ch in tree.body_ancestors), default=1)
        src = _generate_fs_diff_cuda_source(
            use_fp64=use_fp64,
            nb=tree.n_bodies,
            nq=tree.n_q,
            nv=tree.n_v,
            n_act=tree.n_act,
            n_col=tree.n_colliders,
            nnz_ltdl=tree.nnz_ltdl,
            max_depth=max_depth,
            max_contacts=self.max_contacts,
            max_limits=self._max_limits,
            pgs_iters=self.pgs_iters,
            n_mats=len(mat_mu),
            sdf_code=sdf_code,
        )
        src_hash = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
        mod_key = f'fs_diff_{"fp64" if use_fp64 else "fp32"}_{src_hash}'
        cache_key = (mod_key, int(dev.index or 0))
        mod = _FS_DIFF_MODULE_CACHE.get(cache_key)
        if mod is None:
            opts: tuple[str, ...] = () if use_fp64 else ('--use_fast_math',)
            mod = NvrtcModule(src, mod_key, extra_opts=opts, use_cache=True)
            mod.func('featherstone_diff_fwd_kernel')
            mod.func('featherstone_diff_bwd_kernel')
            _FS_DIFF_MODULE_CACHE[cache_key] = mod
        self._mod = mod
        self.topology_hash: str = src_hash

        # 5. Allocate reusable warp-aligned SoA scratch workspaces
        self._soa_stride: int = ((B + 31) // 32) * 32
        S = self._soa_stride
        nv_alloc = max(tree.n_v, 1)
        mc = self.max_contacts
        ml = self._max_limits
        pgs_alloc = max(self.pgs_iters, 1)

        self._ws_Ic = torch.empty((tree.n_bodies * 36, S), device=dev, dtype=dt_t)
        self._ws_bar_Ic = torch.empty((tree.n_bodies * 36, S), device=dev, dtype=dt_t)
        self._ws_M = torch.empty((nv_alloc * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_bar_M = torch.empty((nv_alloc * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_Jc = torch.empty((mc * 3 * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_Zc = torch.empty((mc * 3 * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_bar_Jc = torch.empty((mc * 3 * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_bar_Zc = torch.empty((mc * 3 * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_lim_Z = torch.empty((ml * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_bar_lim_Z = torch.empty((ml * nv_alloc, S), device=dev, dtype=dt_t)
        self._ws_lam_hist = torch.empty((pgs_alloc * mc * 3, S), device=dev, dtype=dt_t)
        self._ws_lim_hist = torch.empty((pgs_alloc * ml, S), device=dev, dtype=dt_t)

        self.last_failed = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.failed_mask = self.last_failed

        self._static_ptrs = [
            _ptr(self._body_meta_i),
            _ptr(self._body_static_f),
            _ptr(self._armature_f),
            _ptr(self.q_default),
            _ptr(self._grav_f),
            _ptr(self._ltdl_row_ptr),
            _ptr(self._ltdl_col_idx),
            _ptr(self._ltdl_pairs_k),
            _ptr(self._ltdl_upd_idx),
            _ptr(self._col_meta_i),
            _ptr(self._col_static_f),
            _ptr(self._mat_mu_f),
            _ptr(self._sdf_buf),
        ]

    # ------------------------------------------------------------------
    # Parameter & State Helpers
    # ------------------------------------------------------------------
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
        mass_scale: torch.Tensor | float | None = None,
        mu_scale: torch.Tensor | float | None = None,
        kp_scale: torch.Tensor | float | None = None,
        kd_scale: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Assemble ``[B, 4]`` differentiable physical parameter tensor preserving autograd edges."""
        overrides = (mass_scale, mu_scale, kp_scale, kd_scale)
        if diff_params is not None and all(v is None for v in overrides):
            dp = diff_params
            if dp.ndim == 1:
                if dp.device != self.device or dp.dtype != self.dtype:
                    raise ValueError(
                        f'diff_params must be on ({self.device}, {self.dtype}), got ({dp.device}, {dp.dtype})'
                    )
                if int(dp.size(0)) != 4:
                    raise ValueError(f'1D diff_params must have length 4, got {int(dp.size(0))}')
                return dp[None, :].expand(self.batch, 4).contiguous()
            return dp
        if diff_params is not None:
            if diff_params.device != self.device or diff_params.dtype != self.dtype:
                raise ValueError(
                    f'diff_params must be on ({self.device}, {self.dtype}), got ({diff_params.device}, {diff_params.dtype})'
                )
            base = diff_params[None, :].expand(self.batch, 4) if diff_params.ndim == 1 else diff_params
        else:
            base = self.default_diff_params()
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
    ) -> DiffFeatherstoneState:
        """Create default (or settled) ``DiffFeatherstoneState`` for ``self.batch`` environments."""
        B, dev, dt_t = self.batch, self.device, self.dtype
        q0 = self.q_default[None, : self.n_q].repeat(B, 1).contiguous()
        qd0 = torch.zeros((B, self.n_v), device=dev, dtype=dt_t)
        state = DiffFeatherstoneState(q=q0, qd=qd0)
        n_set = int(settle_steps)
        if n_set > 0:
            with torch.no_grad():
                dp = self.pack_diff_params(diff_params)
                if act_target is None:
                    tgt = self.act_default[None, None, :].expand(B, 1, self.n_act).contiguous()
                else:
                    tgt = torch.as_tensor(act_target, device=dev, dtype=dt_t)
                    if tgt.ndim == 1:
                        tgt = tgt[None, None, :].expand(B, 1, self.n_act).contiguous()
                    elif tgt.ndim == 2:
                        tgt = tgt[:, None, :].contiguous()
                _, _, state = self.rollout_diff(state, tgt, dp, substeps_per_step=n_set)
            state = state.detach()
        return state

    def _coerce_state(
        self,
        state0: DiffFeatherstoneState | tuple[torch.Tensor, torch.Tensor] | None,
    ) -> DiffFeatherstoneState:
        if state0 is None:
            return self.initial_state()
        if isinstance(state0, DiffFeatherstoneState):
            return state0
        if isinstance(state0, tuple) and len(state0) == 2:
            return DiffFeatherstoneState(q=state0[0], qd=state0[1])
        raise TypeError(f'Unsupported state0 type {type(state0).__name__}')

    # ------------------------------------------------------------------
    # Differentiable Forward Kinematics (Exact Autograd Match to tree.py)
    # ------------------------------------------------------------------
    def fk_diff(
        self,
        q: torch.Tensor,
        qd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable FK mapping ``q [..., n_q]``, ``qd [..., n_v]`` -> graph ``(x [..., NB, 7], v [..., NB, 6])``."""
        tree = self.tree
        nb = tree.n_bodies
        lead = q.shape[:-1]
        q_flat = q.reshape(-1, self.n_q)
        N = int(q_flat.size(0))
        qd_flat = (
            qd.reshape(-1, self.n_v)
            if qd is not None
            else torch.zeros((N, self.n_v), device=q.device, dtype=q.dtype)
        )

        p_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        q_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        R_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        v_b: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]

        z3 = torch.zeros((N, 3), device=q.device, dtype=q.dtype)
        z6 = torch.zeros((N, 6), device=q.device, dtype=q.dtype)

        for b in range(nb):
            jt = tree.joint_type[b]
            par = tree.parent[b]
            qo = tree.q_offset[b]
            vo = tree.v_offset[b]
            if jt == JOINT_FREE:
                pb = q_flat[:, qo : qo + 3]
                qb = unit(q_flat[:, qo + 3 : qo + 7])
                Rb = quat_to_mat_diff(qb)
                vb = qd_flat[:, vo : vo + 6]
            elif par < 0:
                pb = self._fk_X_T_pos[b][None, :].expand(N, 3)
                qb = self._fk_X_T_quat[b][None, :].expand(N, 4)
                Rb = quat_to_mat_diff(qb)
                vb = z6
            else:
                q_t = self._fk_X_T_quat[b][None, :].expand(N, 4)
                r_t = self._fk_X_T_pos[b][None, :].expand(N, 3)
                ax = self._fk_axis[b][None, :]
                if jt == JOINT_FIXED:
                    q_rel = q_t
                    r_p = r_t
                    vj = z6
                elif jt == JOINT_REVOLUTE:
                    half = 0.5 * q_flat[:, qo : qo + 1]
                    q_j = torch.cat((ax * torch.sin(half), torch.cos(half)), dim=-1)
                    q_rel = unit(quat_mul(q_t, q_j))
                    r_p = r_t
                    vj = torch.cat((ax * qd_flat[:, vo : vo + 1], z3), dim=-1)
                else:
                    q_rel = q_t
                    ax_p = quat_rotate(q_t, ax.expand(N, 3))
                    r_p = r_t + q_flat[:, qo : qo + 1] * ax_p
                    vj = torch.cat((z3, ax * qd_flat[:, vo : vo + 1]), dim=-1)

                R_rel = quat_to_mat_diff(q_rel)
                E_b = R_rel.transpose(-1, -2)
                pb = p_w[par] + torch.bmm(R_w[par], r_p.unsqueeze(-1)).squeeze(-1)
                qb = unit(quat_mul(q_w[par], q_rel))
                Rb = quat_to_mat_diff(qb)
                wp = v_b[par][:, :3]
                up = v_b[par][:, 3:]
                wi = torch.bmm(E_b, wp.unsqueeze(-1)).squeeze(-1)
                ui = torch.bmm(E_b, (up + torch.linalg.cross(wp, r_p, dim=-1)).unsqueeze(-1)).squeeze(-1)
                vb = torch.cat((wi, ui), dim=-1) + vj

            p_w[b] = pb
            q_w[b] = qb
            R_w[b] = Rb
            v_b[b] = vb

        x_list: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        v_list: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        for b in range(nb):
            gb = tree.tree_to_graph_body[b]
            ab_b = self._fk_anchor_b[b][None, :].expand(N, 3)
            ab_w = torch.bmm(R_w[b], ab_b.unsqueeze(-1)).squeeze(-1)
            p_spec = p_w[b] - ab_w
            w_w = torch.bmm(R_w[b], v_b[b][:, :3].unsqueeze(-1)).squeeze(-1)
            v_lin_w = torch.bmm(R_w[b], v_b[b][:, 3:].unsqueeze(-1)).squeeze(-1) - torch.linalg.cross(w_w, ab_w, dim=-1)
            x_list[gb] = torch.cat((p_spec, q_w[b]), dim=-1)
            v_list[gb] = torch.cat((v_lin_w, w_w), dim=-1)

        x_out = torch.stack(x_list, dim=1).reshape(*lead, nb, 7)
        v_out = torch.stack(v_list, dim=1).reshape(*lead, nb, 6)
        return x_out, v_out

    # ------------------------------------------------------------------
    # Differentiable Rollout & Single-Step APIs
    # ------------------------------------------------------------------
    def rollout_diff(
        self,
        state0: DiffFeatherstoneState | tuple[torch.Tensor, torch.Tensor] | None,
        act_targets: torch.Tensor | None = None,
        diff_params: torch.Tensor | None = None,
        *,
        substeps_per_step: int = 1,
        steps: int | None = None,
        mass_scale: torch.Tensor | float | None = None,
        mu_scale: torch.Tensor | float | None = None,
        kp_scale: torch.Tensor | float | None = None,
        kd_scale: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, DiffFeatherstoneState]:
        """Differentiable ``T``-step GPU rollout returning ``(q_traj, qd_traj, final_state)``."""
        st = self._coerce_state(state0)
        dp = self.pack_diff_params(
            diff_params,
            mass_scale=mass_scale,
            mu_scale=mu_scale,
            kp_scale=kp_scale,
            kd_scale=kd_scale,
        )
        if act_targets is None:
            T = int(steps) if steps is not None else 1
            tgt = self.act_default[None, None, :].expand(self.batch, T, self.n_act).contiguous()
        else:
            tgt = act_targets
            if tgt.ndim == 2:
                tgt = tgt[None, :, :].expand(self.batch, int(tgt.size(0)), int(tgt.size(1))).contiguous()
            elif tgt.ndim == 1:
                tgt = tgt[None, None, :].expand(self.batch, 1, int(tgt.size(0))).contiguous()

        q_tr, qd_tr = _FeatherstoneDiffRolloutFn.apply(
            self,
            int(substeps_per_step),
            st.q,
            st.qd,
            tgt,
            dp,
        )
        final_state = DiffFeatherstoneState(q=q_tr[:, -1], qd=qd_tr[:, -1])
        return q_tr, qd_tr, final_state

    def step_diff(
        self,
        state0: DiffFeatherstoneState | tuple[torch.Tensor, torch.Tensor] | None,
        act_target: torch.Tensor | None = None,
        diff_params: torch.Tensor | None = None,
        *,
        substeps: int = 1,
        mass_scale: torch.Tensor | float | None = None,
        mu_scale: torch.Tensor | float | None = None,
        kp_scale: torch.Tensor | float | None = None,
        kd_scale: torch.Tensor | float | None = None,
    ) -> DiffFeatherstoneState:
        """Single differentiable control step (``substeps`` substeps) returning ``DiffFeatherstoneState``."""
        if act_target is None:
            tgt = self.act_default[None, None, :].expand(self.batch, 1, self.n_act).contiguous()
        else:
            tgt = act_target
            if tgt.ndim == 1:
                tgt = tgt[None, None, :].expand(self.batch, 1, -1).contiguous()
            elif tgt.ndim == 2:
                tgt = tgt[:, None, :]
        _, _, final_state = self.rollout_diff(
            state0,
            tgt,
            diff_params,
            substeps_per_step=int(substeps),
            mass_scale=mass_scale,
            mu_scale=mu_scale,
            kp_scale=kp_scale,
            kd_scale=kd_scale,
        )
        return final_state


# ===========================================================================
# 1. Millisecond Parallel GPU SysID for Featherstone Articulations
# ===========================================================================
def _halton_sequence(n: int, dim: int) -> torch.Tensor:
    primes = (2, 3, 5, 7, 11, 13, 17, 19)
    out = torch.empty((n, dim), dtype=torch.float64)
    for d in range(dim):
        base = primes[d]
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            out[i, d] = r
    return out


@dataclass
class FeatherstoneSysIdConfig:
    """Configuration for parallel multi-start GPU system identification."""

    n_hypotheses: int = 32
    param_names: tuple[str, ...] = FEATHERSTONE_DIFF_PARAM_NAMES
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_FEATHERSTONE_SYSID_BOUNDS)
    )
    max_iters: int = 40
    lr: float = 0.30
    lr_min_frac: float = 0.12
    grad_clip_norm: float = 10.0
    dt: float = 0.005
    pgs_iters: int = 8
    soft_cone_eps: float = 0.0
    dtype: torch.dtype = torch.float32
    w_q: float = 1.0
    w_qd: float = 0.05
    early_stop_rmse: float = 1e-4


@dataclass
class FeatherstoneSysIdResult:
    """Recovered physical scales, trajectory residual RMSE, and wall-clock GPU telemetry."""

    best_params: dict[str, float]
    best_params_tensor: torch.Tensor
    q_rmse: float
    qd_rmse: float
    initial_loss: float
    best_loss: float
    elapsed_ms: float
    iterations: int
    n_hypotheses: int
    best_hypothesis_idx: int
    loss_history: list[float] = field(default_factory=list)


class FeatherstoneGpuSysId:
    """Parallel GPU multi-start SysID recovering ``(mass_scale, mu_scale, kp_scale, kd_scale)`` in milliseconds."""

    def __init__(
        self,
        graph: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        cfg: FeatherstoneSysIdConfig | None = None,
        *,
        solver: FeatherstoneDiffGpuSolver | None = None,
        device: str | torch.device = 'cuda',
        **solver_kwargs,
    ) -> None:
        self.cfg = cfg if cfg is not None else FeatherstoneSysIdConfig()
        if self.cfg.n_hypotheses < 1 or self.cfg.max_iters < 1:
            raise ValueError('n_hypotheses and max_iters must be >= 1')
        if not self.cfg.param_names:
            raise ValueError('param_names must be non-empty')

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        self.device = dev

        if solver is not None:
            if solver.batch != self.cfg.n_hypotheses:
                raise ValueError(f'solver.batch={solver.batch} != n_hypotheses={self.cfg.n_hypotheses}')
            self.solver = solver
            self.dtype = solver.dtype
        else:
            self.dtype = self.cfg.dtype
            self.solver = FeatherstoneDiffGpuSolver(
                graph,
                world=world,
                batch=self.cfg.n_hypotheses,
                dt=self.cfg.dt,
                pgs_iters=self.cfg.pgs_iters,
                soft_cone_eps=self.cfg.soft_cone_eps,
                device=dev,
                dtype=self.dtype,
                **solver_kwargs,
            )

        for pname in self.cfg.param_names:
            if pname not in FEATHERSTONE_DIFF_PARAM_NAMES:
                raise ValueError(f'Unknown parameter {pname!r}; expected subset of {FEATHERSTONE_DIFF_PARAM_NAMES}')
            lo, hi = self.cfg.bounds[pname]
            if not (hi > lo > 0.0):
                raise ValueError(f'Invalid bounds for {pname!r}: ({lo}, {hi})')

        self._param_indices = [FEATHERSTONE_DIFF_PARAM_NAMES.index(n) for n in self.cfg.param_names]
        self._n_opt = len(self._param_indices)
        self._lo = torch.tensor(
            [float(self.cfg.bounds[n][0]) for n in self.cfg.param_names],
            device=self.device,
            dtype=self.dtype,
        )
        self._hi = torch.tensor(
            [float(self.cfg.bounds[n][1]) for n in self.cfg.param_names],
            device=self.device,
            dtype=self.dtype,
        )
        self._span = self._hi - self._lo

    def _u_to_theta(self, u: torch.Tensor) -> torch.Tensor:
        return self._lo[None, :] + self._span[None, :] * torch.sigmoid(u)

    def _theta_to_u(self, theta: torch.Tensor) -> torch.Tensor:
        frac = ((theta - self._lo[None, :]) / self._span[None, :]).clamp(1e-4, 1.0 - 1e-4)
        return torch.log(frac / (1.0 - frac))

    def _assemble_dp(self, base_dp: torch.Tensor, theta_opt: torch.Tensor) -> torch.Tensor:
        cols = [base_dp[:, i] for i in range(4)]
        for k, pidx in enumerate(self._param_indices):
            cols[pidx] = theta_opt[:, k]
        return torch.stack(cols, dim=-1).contiguous()

    def _init_logits(self, prior: dict[str, float] | None) -> torch.Tensor:
        B, K = self.cfg.n_hypotheses, self._n_opt
        halton = _halton_sequence(B, K).to(device=self.device, dtype=self.dtype)
        theta0 = self._lo[None, :] + self._span[None, :] * (0.10 + 0.80 * halton)
        if prior is not None:
            p_vec = torch.tensor(
                [float(prior.get(n, 1.0)) for n in self.cfg.param_names],
                device=self.device,
                dtype=self.dtype,
            )
            theta0[0] = p_vec.clamp(self._lo + 0.02 * self._span, self._hi - 0.02 * self._span)
        else:
            theta0[0] = torch.ones((K,), device=self.device, dtype=self.dtype).clamp(
                self._lo + 0.02 * self._span, self._hi - 0.02 * self._span
            )
        return self._theta_to_u(theta0).detach().clone()

    def identify(
        self,
        act_targets: torch.Tensor,
        obs_q_traj: torch.Tensor,
        *,
        obs_qd_traj: torch.Tensor | None = None,
        state0: DiffFeatherstoneState | tuple[torch.Tensor, torch.Tensor] | None = None,
        substeps_per_step: int = 1,
        prior: dict[str, float] | None = None,
        base_params: dict[str, float] | None = None,
        max_iters: int | None = None,
    ) -> FeatherstoneSysIdResult:
        """Recover unknown ``(mass_scale, mu_scale, kp_scale, kd_scale)`` across ``B`` GPU hypotheses."""
        cfg = self.cfg
        B = cfg.n_hypotheses
        dev, dt_t = self.device, self.dtype
        n_iters = int(cfg.max_iters if max_iters is None else max_iters)
        if n_iters < 1:
            raise ValueError(f'max_iters must be >= 1, got {n_iters}')
        sub = int(substeps_per_step)
        if sub < 1:
            raise ValueError(f'substeps_per_step must be >= 1, got {sub}')

        tgt = torch.as_tensor(act_targets, device=dev, dtype=dt_t)
        if tgt.ndim == 2:
            if int(tgt.size(0)) < 1 or int(tgt.size(1)) != self.solver.n_act:
                raise ValueError(
                    f'act_targets must have shape (T, {self.solver.n_act}) with T>=1, got {tuple(tgt.shape)}'
                )
            tgt_b = tgt[None, :, :].expand(B, -1, -1).contiguous()
        elif tgt.ndim == 3 and int(tgt.size(0)) in (1, B):
            if int(tgt.size(1)) < 1 or int(tgt.size(2)) != self.solver.n_act:
                raise ValueError(
                    f'act_targets must have shape (1|{B}, T, {self.solver.n_act}) with T>=1, got {tuple(tgt.shape)}'
                )
            tgt_b = tgt.expand(B, -1, -1).contiguous() if int(tgt.size(0)) == 1 else tgt.contiguous()
        else:
            raise ValueError(f'Unexpected act_targets shape {tuple(tgt.shape)}')
        T = int(tgt_b.size(1))

        oq_in = torch.as_tensor(obs_q_traj, device=dev, dtype=dt_t)
        oq = oq_in[0] if (oq_in.ndim == 3 and int(oq_in.size(0)) == 1) else oq_in
        if oq.ndim != 2 or tuple(oq.shape) != (T, self.solver.n_q):
            raise ValueError(
                f'obs_q_traj must have shape ({T}, {self.solver.n_q}) or (1, {T}, {self.solver.n_q}), '
                f'got {tuple(oq_in.shape)}'
            )

        oqd = None
        if obs_qd_traj is not None:
            oqd_in = torch.as_tensor(obs_qd_traj, device=dev, dtype=dt_t)
            oqd = oqd_in[0] if (oqd_in.ndim == 3 and int(oqd_in.size(0)) == 1) else oqd_in
            if oqd.ndim != 2 or tuple(oqd.shape) != (T, self.solver.n_v):
                raise ValueError(
                    f'obs_qd_traj must have shape ({T}, {self.solver.n_v}) or (1, {T}, {self.solver.n_v}), '
                    f'got {tuple(oqd_in.shape)}'
                )

        if state0 is None:
            st0 = self.solver.initial_state()
        else:
            st_c = self.solver._coerce_state(state0)
            if st_c.q.ndim != 2 or st_c.qd.ndim != 2:
                raise ValueError(
                    f'state0 must have 2D (q, qd), got {tuple(st_c.q.shape)} and {tuple(st_c.qd.shape)}'
                )
            if int(st_c.q.size(0)) != int(st_c.qd.size(0)) or int(st_c.q.size(0)) not in (1, B):
                raise ValueError(
                    f'state0 batch must be 1 or {B}, got q={tuple(st_c.q.shape)}, qd={tuple(st_c.qd.shape)}'
                )
            if int(st_c.q.size(1)) != self.solver.n_q or int(st_c.qd.size(1)) != self.solver.n_v:
                raise ValueError(
                    f'state0 widths must be (n_q={self.solver.n_q}, n_v={self.solver.n_v}), '
                    f'got ({int(st_c.q.size(1))}, {int(st_c.qd.size(1))})'
                )
            st0 = st_c.detach().expand_batch(B) if st_c.batch == 1 else st_c.detach().clone()

        base_dp = self.solver.default_diff_params(requires_grad=False)
        if base_params is not None:
            for k, val in base_params.items():
                if k in FEATHERSTONE_DIFF_PARAM_NAMES:
                    base_dp[:, FEATHERSTONE_DIFF_PARAM_NAMES.index(k)] = float(val)

        # Build per-coordinate scaling weights so root xyz (m) & joint angles (rad) are balanced
        q_scale = torch.ones((self.solver.n_q,), device=dev, dtype=dt_t)
        for b in range(self.solver.n_bodies):
            if self.solver.tree.joint_type[b] == JOINT_FREE:
                qo = self.solver.tree.q_offset[b]
                q_scale[qo : qo + 3] = 5.0
                q_scale[qo + 3 : qo + 7] = 2.0

        u = self._init_logits(prior).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=cfg.lr, betas=(0.8, 0.98))

        best_loss_val = float('inf')
        best_u = u.detach().clone()
        best_idx = 0
        best_q_rmse = float('inf')
        best_qd_rmse = float('inf')
        initial_loss = float('inf')
        loss_history: list[float] = []

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters_done = 0

        for it in range(n_iters):
            iters_done = it + 1
            lr_mult = cfg.lr_min_frac + (1.0 - cfg.lr_min_frac) * 0.5 * (
                1.0 + math.cos(math.pi * it / max(n_iters - 1, 1))
            )
            for pg in opt.param_groups:
                pg['lr'] = cfg.lr * lr_mult

            opt.zero_grad(set_to_none=True)
            theta_opt = self._u_to_theta(u)
            dp = self._assemble_dp(base_dp, theta_opt)
            q_tr, qd_tr, _ = self.solver.rollout_diff(st0, tgt_b, dp, substeps_per_step=sub)

            q_diff = (q_tr - oq[None]) * q_scale[None, None, :]
            loss_q = q_diff.square().mean(dim=(1, 2))
            q_mse_raw = (q_tr - oq[None]).square().mean(dim=(1, 2))
            loss_env = cfg.w_q * loss_q * 1e4
            if oqd is not None and cfg.w_qd > 0.0:
                qd_mse = (qd_tr - oqd[None]).square().mean(dim=(1, 2))
                loss_env = loss_env + cfg.w_qd * qd_mse * 1e3
            else:
                qd_mse = torch.zeros_like(loss_q)

            valid = torch.isfinite(loss_env) & (~self.solver.last_failed)
            safe_loss = torch.where(valid, loss_env, torch.zeros_like(loss_env))
            safe_loss.sum().backward()

            if u.grad is not None:
                torch.nan_to_num_(u.grad, nan=0.0, posinf=0.0, neginf=0.0)
                if cfg.grad_clip_norm > 0.0:
                    gn = u.grad.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    u.grad.mul_((cfg.grad_clip_norm / gn).clamp_max(1.0))

            with torch.no_grad():
                eval_losses = torch.where(valid, loss_env, torch.full_like(loss_env, float('inf')))
                cur_best_val, cur_best_i = eval_losses.min(dim=0)
                cbv = float(cur_best_val.item())
                cbi = int(cur_best_i.item())
                if it == 0:
                    initial_loss = cbv
                loss_history.append(cbv)
                if cbv < best_loss_val:
                    best_loss_val = cbv
                    best_idx = cbi
                    best_u = u.detach().clone()
                    best_q_rmse = math.sqrt(max(float(q_mse_raw[cbi].item()), 0.0))
                    best_qd_rmse = math.sqrt(max(float(qd_mse[cbi].item()), 0.0))
                if best_q_rmse <= cfg.early_stop_rmse:
                    break

            opt.step()

        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            final_dp = self._assemble_dp(base_dp, self._u_to_theta(best_u))
            best_dp_vec = final_dp[best_idx].detach().clone()
            best_dict = {
                name: float(best_dp_vec[i].item()) for i, name in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES)
            }

        return FeatherstoneSysIdResult(
            best_params=best_dict,
            best_params_tensor=best_dp_vec,
            q_rmse=best_q_rmse,
            qd_rmse=best_qd_rmse,
            initial_loss=initial_loss,
            best_loss=best_loss_val,
            elapsed_ms=elapsed_ms,
            iterations=iters_done,
            n_hypotheses=B,
            best_hypothesis_idx=best_idx,
            loss_history=loss_history,
        )


# ===========================================================================
# 2. First-Order Analytic-Gradient SHAC Demo for Go2 / Rigid Articulations
# ===========================================================================
class _FsGradDecayClamp(torch.autograd.Function):
    """Identity forward; backward multiplies gradients by ``decay`` and clips per-env L2 norm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, decay: float, max_norm: float) -> torch.Tensor:
        ctx.decay = float(decay)
        ctx.max_norm = float(max_norm)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor | None):
        if g is None:
            return None, None, None
        g_clean = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) * ctx.decay
        if ctx.max_norm > 0.0 and g_clean.numel() > 0:
            flat = g_clean.reshape(g_clean.size(0), -1)
            n = flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (ctx.max_norm / n).clamp_max(1.0)
            g_clean = (flat * scale).reshape_as(g_clean)
        return g_clean, None, None


@dataclass
class FeatherstoneShacConfig:
    """Hyperparameters for first-order analytic-gradient SHAC on Featherstone articulations."""

    batch_size: int = 32
    horizon: int = 8
    substeps_per_step: int = 4
    dt: float = 0.005
    pgs_iters: int = 8
    soft_cone_eps: float = 0.02
    dtype: torch.dtype = torch.float32
    iterations: int = 24
    episode_steps: int = 80
    settle_steps: int = 12
    target_vx: float = 0.80
    target_height_m: float = 0.32
    gait_freq_hz: float = 2.0
    action_scale_rad: float = 0.45
    actor_lr: float = 4.0e-3
    critic_lr: float = 4.0e-3
    critic_epochs: int = 4
    gamma: float = 0.98
    td_lambda: float = 0.95
    target_critic_tau: float = 0.25
    horizon_grad_decay: float = 0.85
    state_grad_max_norm: float = 25.0
    action_grad_max_norm: float = 12.0
    max_grad_norm: float = 1.5
    action_noise_std: float = 0.04
    hidden_dim: int = 96
    seed: int = 42


@dataclass
class FeatherstoneShacMetrics:
    iteration: int
    mean_reward: float
    mean_vx: float
    mean_height_m: float
    actor_loss: float
    critic_loss: float
    n_failed_envs: int
    step_ms: float


@dataclass
class FeatherstoneShacResult:
    initial_reward: float
    final_reward: float
    initial_eval_vx: float
    final_eval_vx: float
    initial_eval_height_m: float
    final_eval_height_m: float
    initial_eval_return: float
    final_eval_return: float
    elapsed_s: float
    nan_count: int
    history: list[FeatherstoneShacMetrics] = field(default_factory=list)
    actor: nn.Module | None = None
    critic: nn.Module | None = None


class _ShacHarmonicActor(nn.Module):
    """Differentiable phase-modulated closed-loop actor for legged locomotion."""

    def __init__(self, state_dim: int, phase_dim: int, act_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.phase_dim = int(phase_dim)
        self.act_dim = int(act_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, self.act_dim * (self.phase_dim + 1)),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward_with_raw(
        self,
        obs: torch.Tensor,
        *,
        noise_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_obs = obs[:, : self.state_dim]
        ph = obs[:, self.state_dim : self.state_dim + self.phase_dim]
        h_out = self.net(s_obs).view(-1, self.act_dim, self.phase_dim + 1)
        raw = h_out[:, :, 0] + (h_out[:, :, 1:] * ph[:, None, :]).sum(dim=-1)
        if noise_std > 0.0:
            eps = torch.randn(raw.shape, device=raw.device, dtype=raw.dtype, generator=generator)
            noisy = raw + float(noise_std) * eps
        else:
            noisy = raw
        return torch.tanh(noisy), raw


class _ShacCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class FeatherstoneShacDemo:
    """First-order analytic-gradient SHAC optimizer for Go2 / rigid Featherstone robots."""

    def __init__(
        self,
        graph: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        cfg: FeatherstoneShacConfig | None = None,
        *,
        solver: FeatherstoneDiffGpuSolver | None = None,
        reward_fn: Callable[[DiffFeatherstoneState, DiffFeatherstoneState, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        device: str | torch.device = 'cuda',
    ) -> None:
        self.cfg = cfg if cfg is not None else FeatherstoneShacConfig()
        if (
            self.cfg.batch_size < 1
            or self.cfg.horizon < 1
            or self.cfg.substeps_per_step < 1
            or self.cfg.iterations < 1
            or self.cfg.episode_steps < 1
        ):
            raise ValueError(
                'batch_size, horizon, substeps_per_step, iterations, and episode_steps must be >= 1'
            )
        self.custom_reward_fn = reward_fn
        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        self.device = dev

        if solver is not None:
            if solver.batch != self.cfg.batch_size:
                raise ValueError(f'solver.batch={solver.batch} != batch_size={self.cfg.batch_size}')
            self.solver = solver
            self.dtype = solver.dtype
        else:
            self.dtype = self.cfg.dtype
            self.solver = FeatherstoneDiffGpuSolver(
                graph,
                world=world,
                batch=self.cfg.batch_size,
                dt=self.cfg.dt,
                pgs_iters=self.cfg.pgs_iters,
                soft_cone_eps=self.cfg.soft_cone_eps,
                device=dev,
                dtype=self.dtype,
            )

        if self.solver.n_act < 1:
            raise ValueError('FeatherstoneShacDemo requires >= 1 actuator')

        tree = self.solver.tree
        self.ctrl_dt = float(self.cfg.substeps_per_step) * float(self.solver.dt)
        self._root_qo = tree.q_offset[0]
        self._root_vo = tree.v_offset[0]
        self._has_free_root = (tree.joint_type[0] == JOINT_FREE)
        bound_a = [
            a for a in range(tree.n_act)
            if tree.body_of_act[a] >= 0 and tree.q_idx_of_act[a] >= 0 and tree.v_idx_of_act[a] >= 0
        ]
        if not bound_a:
            raise ValueError('FeatherstoneShacDemo requires >= 1 bound actuator')
        self._bound_act_idx = torch.tensor(bound_a, device=dev, dtype=torch.long)
        self._q_idx_act = torch.tensor([tree.q_idx_of_act[a] for a in bound_a], device=dev, dtype=torch.long)
        self._v_idx_act = torch.tensor([tree.v_idx_of_act[a] for a in bound_a], device=dev, dtype=torch.long)
        self._act_default = self.solver.act_default.clone()
        self._bound_act_default = self._act_default[self._bound_act_idx]

        q_min_a = [
            tree.q_min[tree.body_of_act[a]]
            if (tree.body_of_act[a] >= 0 and tree.has_limits[tree.body_of_act[a]])
            else -3.14
            for a in range(tree.n_act)
        ]
        q_max_a = [
            tree.q_max[tree.body_of_act[a]]
            if (tree.body_of_act[a] >= 0 and tree.has_limits[tree.body_of_act[a]])
            else +3.14
            for a in range(tree.n_act)
        ]
        self._act_min = torch.tensor(q_min_a, device=dev, dtype=self.dtype)
        self._act_max = torch.tensor(q_max_a, device=dev, dtype=self.dtype)

        torch.manual_seed(self.cfg.seed)
        self._gen = torch.Generator(device=dev).manual_seed(self.cfg.seed)
        self._diff_params = self.solver.default_diff_params(requires_grad=False)
        self._reset_template = self.solver.initial_state(settle_steps=self.cfg.settle_steps)

        dummy_ph = torch.zeros((self.cfg.batch_size,), device=dev, dtype=self.dtype)
        sample_obs = self._compute_obs(self._reset_template, dummy_ph)
        self.obs_dim = int(sample_obs.size(1))
        self.phase_dim = 4
        self.state_dim = self.obs_dim - self.phase_dim

        self.actor = _ShacHarmonicActor(
            self.state_dim, self.phase_dim, self.solver.n_act, self.cfg.hidden_dim
        ).to(device=dev, dtype=self.dtype)
        self.critic = _ShacCritic(self.obs_dim, self.cfg.hidden_dim).to(device=dev, dtype=self.dtype)
        self.target_critic = _ShacCritic(self.obs_dim, self.cfg.hidden_dim).to(device=dev, dtype=self.dtype)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr, betas=(0.7, 0.95))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr, betas=(0.7, 0.95))

    def _compute_obs(self, state: DiffFeatherstoneState, phase_rad: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self._has_free_root:
            qo, vo = self._root_qo, self._root_vo
            z_root = (state.q[:, qo + 2 : qo + 3] - self.cfg.target_height_m) * 4.0
            quat = unit(state.q[:, qo + 3 : qo + 7])
            R = quat_to_mat_diff(quat)
            proj_g = R[:, 2, :]  # world up expressed in body frame
            v_root = state.qd[:, vo : vo + 6] * torch.tensor(
                [0.5, 0.5, 0.5, 1.0, 1.0, 1.0], device=self.device, dtype=self.dtype
            )[None, :]
            parts.extend([z_root, proj_g, v_root])
        j_pos = state.q[:, self._q_idx_act] - self._bound_act_default[None, :]
        j_vel = state.qd[:, self._v_idx_act] * 0.15
        ph = torch.stack(
            (torch.sin(phase_rad), torch.cos(phase_rad), torch.sin(2.0 * phase_rad), torch.cos(2.0 * phase_rad)),
            dim=-1,
        )
        parts.extend([j_pos, j_vel, ph])
        return torch.cat(parts, dim=-1)

    def _map_action(self, action: torch.Tensor, *, clamp_grad: bool = False) -> torch.Tensor:
        tgt = (self._act_default[None, :] + float(self.cfg.action_scale_rad) * action).clamp(
            self._act_min[None, :], self._act_max[None, :]
        )
        if clamp_grad and self.cfg.action_grad_max_norm > 0.0:
            tgt = _FsGradDecayClamp.apply(tgt, 1.0, self.cfg.action_grad_max_norm)
        return tgt

    def _step_reward(
        self,
        prev_state: DiffFeatherstoneState,
        next_state: DiffFeatherstoneState,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        raw_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        if self._has_free_root:
            qo = self._root_qo
            vx = (next_state.q[:, qo] - prev_state.q[:, qo]) / self.ctrl_dt
            hz = next_state.q[:, qo + 2]
        else:
            vx = next_state.q.new_zeros((next_state.batch,))
            hz = next_state.q.new_zeros((next_state.batch,))

        if self.custom_reward_fn is not None:
            rew = self.custom_reward_fn(prev_state, next_state, action, prev_action)
            return rew, vx, hz

        if not self._has_free_root:
            j_dev = (next_state.q[:, self._q_idx_act] - self._bound_act_default[None, :]).square().mean(dim=-1)
            j_vel = next_state.qd[:, self._v_idx_act].square().mean(dim=-1)
            rew = (
                -2.0 * j_dev
                - 0.05 * j_vel
                - 0.04 * action.square().mean(dim=-1)
                - 0.08 * (action - prev_action).square().mean(dim=-1)
                - 0.01 * raw_action.square().mean(dim=-1)
                + 1.0
            )
            return rew, vx, hz

        qo, vo = self._root_qo, self._root_vo
        # Forward world velocity via finite displacement (clean direct gradient into base position!)
        vy = (next_state.q[:, qo + 1] - prev_state.q[:, qo + 1]) / self.ctrl_dt
        quat = unit(next_state.q[:, qo + 3 : qo + 7])
        R = quat_to_mat_diff(quat)
        upright_err = (1.0 - R[:, 2, 2]).clamp_min(0.0)
        yaw_rate = next_state.qd[:, vo + 2]
        j_dev = (next_state.q[:, self._q_idx_act] - self._bound_act_default[None, :]).square().mean(dim=-1)

        # Forward-velocity + height-tracking + upright + smoothness objective
        vx_track = -2.5 * (vx - cfg.target_vx).square() + 2.0 * vx.clamp(-0.5, cfg.target_vx + 0.4)
        h_track = -25.0 * (hz - cfg.target_height_m).square()
        reg = (
            -0.8 * vy.square()
            - 4.0 * upright_err
            - 0.25 * yaw_rate.square()
            - 0.25 * j_dev
            - 0.04 * action.square().mean(dim=-1)
            - 0.08 * (action - prev_action).square().mean(dim=-1)
            - 0.01 * raw_action.square().mean(dim=-1)
        )
        rew = vx_track + h_track + reg + 1.0
        return rew, vx, hz

    @torch.no_grad()
    def evaluate(self, steps: int = 24) -> tuple[float, float, float]:
        """Deterministic evaluation returning ``(mean_vx_m_s, mean_height_m, mean_step_reward)``."""
        B = self.cfg.batch_size
        state = self._reset_template.clone()
        phase = torch.zeros((B,), device=self.device, dtype=self.dtype)
        prev_act = torch.zeros((B, self.solver.n_act), device=self.device, dtype=self.dtype)
        dphase = 2.0 * math.pi * self.cfg.gait_freq_hz * self.ctrl_dt

        rew_sum = 0.0
        vx_sum = 0.0
        hz_sum = 0.0
        for _ in range(int(steps)):
            obs = self._compute_obs(state, phase)
            act, raw = self.actor.forward_with_raw(obs, noise_std=0.0)
            tgt = self._map_action(act, clamp_grad=False)
            nxt = self.solver.step_diff(state, tgt, self._diff_params, substeps=self.cfg.substeps_per_step)
            rew, vx, hz = self._step_reward(state, nxt, act, prev_act, raw)
            rew_sum += float(rew.mean().item())
            vx_sum += float(vx.mean().item())
            hz_sum += float(hz.mean().item())
            state = nxt
            prev_act = act
            phase = phase + dphase
        inv_s = 1.0 / max(int(steps), 1)
        return vx_sum * inv_s, hz_sum * inv_s, rew_sum * inv_s

    def train(self, iterations: int | None = None) -> FeatherstoneShacResult:
        """Run analytic-gradient SHAC training loop on GPU."""
        cfg = self.cfg
        n_iters = int(cfg.iterations if iterations is None else iterations)
        if n_iters < 1:
            raise ValueError(f'iterations must be >= 1, got {n_iters}')
        B, H = cfg.batch_size, cfg.horizon
        dphase = 2.0 * math.pi * cfg.gait_freq_hz * self.ctrl_dt

        init_vx, init_hz, init_ret = self.evaluate(steps=20)
        state = self._reset_template.clone()
        phase = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(B, 1)), B, device=self.device, dtype=self.dtype)
        ep_steps = torch.zeros((B,), device=self.device, dtype=torch.int32)
        prev_action = torch.zeros((B, self.solver.n_act), device=self.device, dtype=self.dtype)

        t_start = time.perf_counter()
        history: list[FeatherstoneShacMetrics] = []
        best_eval_ret = init_ret
        best_actor_state = {k: v.detach().clone() for k, v in self.actor.state_dict().items()}
        nan_count = 0

        for it in range(n_iters):
            t_it = time.perf_counter()
            lr_scale = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters - 1, 1)))
            for pg in self.actor_opt.param_groups:
                pg['lr'] = cfg.actor_lr * lr_scale

            self.actor_opt.zero_grad(set_to_none=True)
            cur_state = state.detach()
            cur_phase = phase.clone()
            cur_prev_act = prev_action.detach()

            obs_list: list[torch.Tensor] = []
            rew_list: list[torch.Tensor] = []
            vx_list: list[torch.Tensor] = []
            hz_list: list[torch.Tensor] = []
            disc_ret = torch.zeros((B,), device=self.device, dtype=self.dtype)
            horizon_failed = torch.zeros((B,), device=self.device, dtype=torch.bool)
            gamma_pow = 1.0

            for h_i in range(H):
                if h_i > 0:
                    cur_state = DiffFeatherstoneState(
                        q=_FsGradDecayClamp.apply(cur_state.q, cfg.horizon_grad_decay, cfg.state_grad_max_norm),
                        qd=_FsGradDecayClamp.apply(cur_state.qd, cfg.horizon_grad_decay, cfg.state_grad_max_norm),
                    )
                obs_t = self._compute_obs(cur_state, cur_phase)
                obs_list.append(obs_t.detach())
                act_t, raw_t = self.actor.forward_with_raw(
                    obs_t, noise_std=cfg.action_noise_std, generator=self._gen
                )
                tgt_t = self._map_action(act_t, clamp_grad=True)
                next_state = self.solver.step_diff(
                    cur_state, tgt_t, self._diff_params, substeps=cfg.substeps_per_step
                )
                horizon_failed = horizon_failed | self.solver.last_failed
                rew_t, vx_t, hz_t = self._step_reward(cur_state, next_state, act_t, cur_prev_act, raw_t)
                disc_ret = disc_ret + gamma_pow * rew_t
                gamma_pow *= cfg.gamma

                rew_list.append(rew_t.detach())
                vx_list.append(vx_t.detach())
                hz_list.append(hz_t.detach())
                cur_state = next_state
                cur_phase = cur_phase + dphase
                cur_prev_act = act_t

            obs_H = self._compute_obs(cur_state, cur_phase)
            total_return = disc_ret + gamma_pow * self.target_critic(obs_H)
            valid = torch.isfinite(total_return) & (~horizon_failed)
            if bool(valid.any()):
                actor_loss = -total_return[valid].mean()
                actor_loss.backward()
                for p in self.actor.parameters():
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                        nan_count += 1
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.actor_opt.step()
                actor_loss_val = float(actor_loss.item())
            else:
                actor_loss_val = 0.0

            # Critic TD(lambda) update
            with torch.no_grad():
                obs_batch = torch.stack(obs_list, dim=0)
                rew_batch = torch.stack(rew_list, dim=0)
                lam_ret = self.target_critic(obs_H.detach())
                v_targets = torch.empty((H, B), device=self.device, dtype=self.dtype)
                for t in range(H - 1, -1, -1):
                    v_t = self.target_critic(obs_batch[t])
                    lam_ret = rew_batch[t] + cfg.gamma * lam_ret
                    v_targets[t] = lam_ret
                    lam_ret = (1.0 - cfg.td_lambda) * v_t + cfg.td_lambda * lam_ret
                obs_flat = obs_batch.reshape(H * B, self.obs_dim)
                vt_flat = v_targets.reshape(H * B)
                v_ok = torch.isfinite(obs_flat).all(dim=-1) & torch.isfinite(vt_flat)

            critic_loss_val = 0.0
            if bool(v_ok.any()):
                obs_ok, vt_ok = obs_flat[v_ok], vt_flat[v_ok]
                for _ in range(cfg.critic_epochs):
                    self.critic_opt.zero_grad(set_to_none=True)
                    c_loss = nn.functional.mse_loss(self.critic(obs_ok), vt_ok)
                    c_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm * 5.0)
                    self.critic_opt.step()
                    critic_loss_val = float(c_loss.item())
                with torch.no_grad():
                    tau = cfg.target_critic_tau
                    for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
                        pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

            # Carry-over & selective reset on fall / episode end
            with torch.no_grad():
                state = cur_state.detach()
                phase = torch.remainder(cur_phase, 2.0 * math.pi)
                prev_action = cur_prev_act.detach()
                ep_steps = ep_steps + H
                nonfinite = (~torch.isfinite(state.q).all(dim=-1)) | (~torch.isfinite(state.qd).all(dim=-1))
                if self._has_free_root:
                    qo = self._root_qo
                    R_end = quat_to_mat_diff(unit(state.q[:, qo + 3 : qo + 7]))
                    fallen = (R_end[:, 2, 2] < 0.45) | (state.q[:, qo + 2] < 0.14)
                else:
                    fallen = torch.zeros((B,), device=self.device, dtype=torch.bool)
                done = (ep_steps >= cfg.episode_steps) | fallen | nonfinite | horizon_failed
                if bool(done.any()):
                    state = state.where_reset(done, self._reset_template)
                    ep_steps = torch.where(done, torch.zeros_like(ep_steps), ep_steps)
                    prev_action = torch.where(done[:, None], torch.zeros_like(prev_action), prev_action)
                    rand_ph = torch.rand((B,), device=self.device, dtype=self.dtype, generator=self._gen) * (2.0 * math.pi)
                    phase = torch.where(done, rand_ph, phase)

                if (it + 1) % max(n_iters // 4, 1) == 0 or it == n_iters - 1:
                    _, _, ev_ret = self.evaluate(steps=20)
                    if ev_ret > best_eval_ret:
                        best_eval_ret = ev_ret
                        best_actor_state = {k: v.detach().clone() for k, v in self.actor.state_dict().items()}

            history.append(
                FeatherstoneShacMetrics(
                    iteration=it,
                    mean_reward=float(rew_batch.mean().item()),
                    mean_vx=float(torch.stack(vx_list, dim=0).mean().item()),
                    mean_height_m=float(torch.stack(hz_list, dim=0).mean().item()),
                    actor_loss=actor_loss_val,
                    critic_loss=critic_loss_val,
                    n_failed_envs=int(horizon_failed.sum().item()),
                    step_ms=(time.perf_counter() - t_it) * 1000.0,
                )
            )

        self.actor.load_state_dict(best_actor_state)
        fin_vx, fin_hz, fin_ret = self.evaluate(steps=20)
        elapsed_s = time.perf_counter() - t_start

        return FeatherstoneShacResult(
            initial_reward=history[0].mean_reward if history else 0.0,
            final_reward=history[-1].mean_reward if history else 0.0,
            initial_eval_vx=init_vx,
            final_eval_vx=fin_vx,
            initial_eval_height_m=init_hz,
            final_eval_height_m=fin_hz,
            initial_eval_return=init_ret,
            final_eval_return=fin_ret,
            elapsed_s=elapsed_s,
            nan_count=nan_count,
            history=history,
            actor=self.actor,
            critic=self.critic,
        )
