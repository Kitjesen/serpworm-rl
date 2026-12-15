"""Generalized-Coordinate Loop-Closure & Equality Constraints on GPU (NVRTC ``sm_120``).

``ConstrainedFeatherstoneGpuSolver`` extends the generalized-coordinate Featherstone pipeline of
``FeatherstoneRefSolver`` / ``FeatherstoneGpuSolver`` (identical Plucker conventions, FK, RNEA, CRBA,
zero-fill branching ``L^T D L`` factorization, implicit joint PD, Capsule/Sphere-SDF contacts and
unilateral joint limits) with **bilateral equality constraints** solved jointly with contacts and
limits in ONE unified Delassus projected Gauss-Seidel loop:

  * ``weld``      6 rows: position + orientation lock between two body frames (or body <-> world)
  * ``connect``   3 rows: spherical ball-joint loop closure (classic closed 4-bar / parallel legs)
  * ``mimic``     1 row : linear joint coupling ``q_b = multiplier * q_a + offset`` (URDF ``<mimic>``)
  * ``distance``  1 row : massless pushrod ``|p_b - p_a| = distance``

Per substep (1 CUDA thread = 1 environment, fully fused multi-substep launches, zero host sync):

  1. FK + RNEA bias + CRBA ``M(q)`` + armature / implicit PD -> ``M_eff``; tree ``L^T D L`` factor (O(N d^2)).
  2. Free velocity ``qd_free = M_eff^-1 rhs``.
  3. Constraint rows ``J`` (equality block, SDF contacts (n, t1, t2), active limits), ``Z = M_eff^-1 J^T``.
  4. Block PGS: exact dense Cholesky solve of the small equality Delassus block ``J_e Z_e`` (bilateral,
     unbounded) interleaved with Coulomb-cone contact rows and unilateral limit rows; final bilateral pass.
  5. Semi-implicit integration + nonlinear mass-metric post-stabilization (Gauss-Newton projection
     ``dq = -Z_e (J_e Z_e)^-1 C(q)``) so bilateral drift stays at round-off level over long horizons.

The CUDA source is topology-specialized and cached via ``serpworm.physics.rom_nvrtc.NvrtcModule``.
NVRTC rules respected: no capturing lambdas, POD structs + ``__device__`` functions only, constant
uploads keyed by monotonic UIDs (never raw ``data_ptr()``).
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.featherstone.tree import (
    ArticulationTree,
    FeatherstoneRefSolver,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    _quat_conj_np,
    _quat_from_axis_angle_np,
    _quat_mul_np,
    _quat_rotate_np,
    compile_articulation_tree,
)
from flexgraph.gpu_nvrtc import _SdfCodegen, _load_common_cuh
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'EQ_KINDS',
    'EqualityConstraintSpec',
    'ConstrainedFeatherstoneGpuSolver',
    'equalities_from_graph',
    'build_fourbar_linkage_graph',
    'build_mimic_parallel_gripper_graph',
    'build_welded_dual_arm_graph',
    'build_slider_crank_pushrod_graph',
]

EQ_KINDS: dict[str, int] = {'weld': 0, 'connect': 1, 'mimic': 2, 'distance': 3}
_EQ_ROWS: dict[str, int] = {'weld': 6, 'connect': 3, 'mimic': 1, 'distance': 1}

_MODULE_CACHE: dict[tuple[str, int], NvrtcModule] = {}
_NEXT_SOLVER_UID = itertools.count(1)


# ---------------------------------------------------------------------------
# Equality Constraint Specification
# ---------------------------------------------------------------------------
@dataclass
class EqualityConstraintSpec:
    """Bilateral equality constraint descriptor (MuJoCo ``<equality>`` / URDF ``<mimic>`` compatible).

    * ``body_a`` / ``body_b``: graph body index or body name (``-1`` / ``None`` = world).
    * ``anchor_a`` / ``anchor_b``: anchor points in each body's graph (spec) frame, or world frame for
      the world side. ``anchor_b=None`` auto-closes the constraint at the default configuration.
    * ``joint_a`` / ``joint_b``: joint names or graph joint indices for ``mimic``
      (``q_b = multiplier * q_a + offset``).
    * ``distance``: pushrod length for ``distance`` (``<= 0`` -> measured at default configuration).
    * ``rel_quat``: optional xyzw weld rotation ``q_b = q_a * rel_quat`` (``None`` -> default configuration).
    * ``erp`` / ``cfm``: Baumgarte velocity bias fraction and relative Delassus regularization.
    """

    kind: str
    body_a: int | str | None = None
    body_b: int | str | None = None
    anchor_a: tuple[float, float, float] = (0.0, 0.0, 0.0)
    anchor_b: tuple[float, float, float] | None = None
    joint_a: int | str | None = None
    joint_b: int | str | None = None
    multiplier: float = 1.0
    offset: float = 0.0
    distance: float = 0.0
    erp: float = 0.35
    cfm: float = 1e-7
    rel_quat: tuple[float, float, float, float] | None = None
    name: str = ''

    def __post_init__(self) -> None:
        k = str(self.kind).lower()
        if k not in EQ_KINDS:
            raise ValueError(f'Unknown equality kind {self.kind!r}; expected one of {sorted(EQ_KINDS)}')
        self.kind = k

    @property
    def n_rows(self) -> int:
        return _EQ_ROWS[self.kind]


def _coerce_equalities(items: Sequence[Any]) -> list[EqualityConstraintSpec]:
    out: list[EqualityConstraintSpec] = []
    for item in items:
        if isinstance(item, EqualityConstraintSpec):
            out.append(item)
        elif hasattr(item, 'to_spec') and callable(item.to_spec):
            out.append(item.to_spec())
        elif isinstance(item, dict):
            out.append(EqualityConstraintSpec(**item))
        else:
            fields = {
                k: getattr(item, k)
                for k in EqualityConstraintSpec.__dataclass_fields__
                if hasattr(item, k)
            }
            out.append(EqualityConstraintSpec(**fields))
    return out


def equalities_from_graph(graph: RigidFlexGraph | None) -> list[EqualityConstraintSpec]:
    """Return ``EqualityConstraintSpec`` list stored in ``graph.metadata['equality_constraints']``."""
    if graph is None:
        return []
    raw = graph.metadata.get('equality_constraints', []) or []
    return _coerce_equalities(raw)


@dataclass
class _CompiledEq:
    kind: int
    tb_a: int
    tb_b: int
    anc_a: tuple[float, float, float]
    anc_b: tuple[float, float, float]
    qrel: tuple[float, float, float, float]
    qa: int
    qb: int
    va: int
    vb: int
    mult: float
    off: float
    dist: float
    erp: float
    cfm: float
    row0: int
    n_rows: int
    name: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _fr(vals: Sequence[float], fp64: bool) -> str:
    if not vals:
        return 'R(0.0)'
    if fp64:
        return ', '.join(f'{float(v):.17e}' for v in vals)
    return ', '.join(f'{float(v):.9e}f' for v in vals)


def _fi(vals: Sequence[int]) -> str:
    if not vals:
        return '0'
    return ', '.join(str(int(v)) for v in vals)


def _pack_rb10(mass: float, com: Sequence[float], I_body: Sequence[float]) -> list[float]:
    m = float(mass)
    cx, cy, cz = (float(c) for c in com)
    c2 = cx * cx + cy * cy + cz * cz
    I = [float(v) for v in I_body]
    I00 = I[0] + m * (c2 - cx * cx)
    I01 = I[1] - m * cx * cy
    I02 = I[2] - m * cx * cz
    I10 = I[3] - m * cy * cx
    I11 = I[4] + m * (c2 - cy * cy)
    I12 = I[5] - m * cy * cz
    I20 = I[6] - m * cz * cx
    I21 = I[7] - m * cz * cy
    I22 = I[8] + m * (c2 - cz * cz)
    return [I00, 0.5 * (I10 + I01), I11, 0.5 * (I20 + I02), 0.5 * (I21 + I12), I22, m * cx, m * cy, m * cz, m]


# ---------------------------------------------------------------------------
# CUDA Source Generator
# ---------------------------------------------------------------------------
_KERNEL_BODY = r"""
// ---------------------------------------------------------------------------
// SoA per-env workspace accessor (POD struct, no lambdas)
// ---------------------------------------------------------------------------
struct CfWs {
    real_t* p;
    int s;
};
#define WSA(w, off) ((w).p[(size_t)(off) * (size_t)(w).s])

#define K_R 0
#define K_P 9
#define K_QW 12
#define K_E 16
#define K_RR 25
#define K_V 28
#define KIN_STRIDE 34
#define KO(b, f) (CF_OFF_KIN + (b) * KIN_STRIDE + (f))
#define AO(b, f) (CF_OFF_ACC + (b) * 12 + (f))
#define IO(b, f) (CF_OFF_IC + (b) * 10 + (f))
#define HO(i, j) (CF_OFF_H + (i) * CF_NV + (j))
#define JO(r, k) (CF_OFF_J + (r) * CF_NV + (k))
#define ZO(r, k) (CF_OFF_Z + (r) * CF_NV + (k))
#define EAO(i, j) (CF_OFF_EQA + (i) * CF_MEQ + (j))
#define EVO(f, k) (CF_OFF_EQV + (f) * CF_MEQ + (k))
#define CO(c, f) (CF_OFF_CON + (c) * CF_CON_STRIDE + (f))
#define LO(l, f) (CF_OFF_LIM + (l) * 6 + (f))

// contact record fields
#define C_BODY 0
#define C_FOOT 1
#define C_P 2
#define C_N 5
#define C_PEN 8
#define C_MU 9
#define C_T1 10
#define C_T2 13
#define C_W 16
#define C_BIAS 25
#define C_LAM 26
#define C_REST 29

// equality value fields
#define EV_BIAS 0
#define EV_LAM 1
#define EV_C 2
#define EV_TMP 3

__device__ __forceinline__ void cf_ld(const CfWs& w, int off, int n, real_t* out) {
    for (int i = 0; i < n; ++i) out[i] = WSA(w, off + i);
}
__device__ __forceinline__ void cf_st(const CfWs& w, int off, int n, const real_t* in) {
    for (int i = 0; i < n; ++i) WSA(w, off + i) = in[i];
}

__device__ __forceinline__ void cf_mat3_mul_vec(const real_t M[9], const real_t v[3], real_t o[3]) {
    real_t x = M[0]*v[0] + M[1]*v[1] + M[2]*v[2];
    real_t y = M[3]*v[0] + M[4]*v[1] + M[5]*v[2];
    real_t z = M[6]*v[0] + M[7]*v[1] + M[8]*v[2];
    o[0] = x; o[1] = y; o[2] = z;
}
__device__ __forceinline__ void cf_mat3T_mul_vec(const real_t M[9], const real_t v[3], real_t o[3]) {
    real_t x = M[0]*v[0] + M[3]*v[1] + M[6]*v[2];
    real_t y = M[1]*v[0] + M[4]*v[1] + M[7]*v[2];
    real_t z = M[2]*v[0] + M[5]*v[1] + M[8]*v[2];
    o[0] = x; o[1] = y; o[2] = z;
}

// {^i X_p} v_p with E = {^i R_p}, r = {^p r_{p->i}}
__device__ __forceinline__ void cf_xm(const real_t E[9], const real_t r[3], const real_t vp[6], real_t o[6]) {
    real_t wxr[3];
    cross3(vp, r, wxr);
    real_t u[3] = {vp[3] + wxr[0], vp[4] + wxr[1], vp[5] + wxr[2]};
    real_t w0[3];
    cf_mat3_mul_vec(E, vp, w0);
    real_t u0[3];
    cf_mat3_mul_vec(E, u, u0);
    o[0] = w0[0]; o[1] = w0[1]; o[2] = w0[2];
    o[3] = u0[0]; o[4] = u0[1]; o[5] = u0[2];
}

// {^p X_i^*} f_i
__device__ __forceinline__ void cf_xf(const real_t E[9], const real_t r[3], const real_t fi[6], real_t o[6]) {
    real_t lin_p[3], tau_r[3], rxf[3];
    cf_mat3T_mul_vec(E, fi + 3, lin_p);
    cf_mat3T_mul_vec(E, fi, tau_r);
    cross3(r, lin_p, rxf);
    o[0] = tau_r[0] + rxf[0]; o[1] = tau_r[1] + rxf[1]; o[2] = tau_r[2] + rxf[2];
    o[3] = lin_p[0]; o[4] = lin_p[1]; o[5] = lin_p[2];
}

__device__ __forceinline__ void cf_crm(const real_t v1[6], const real_t v2[6], real_t o[6]) {
    real_t c0[3], c1[3], c2[3];
    cross3(v1, v2, c0);
    cross3(v1, v2 + 3, c1);
    cross3(v1 + 3, v2, c2);
    o[0] = c0[0]; o[1] = c0[1]; o[2] = c0[2];
    o[3] = c1[0] + c2[0]; o[4] = c1[1] + c2[1]; o[5] = c1[2] + c2[2];
}

__device__ __forceinline__ void cf_crf(const real_t v[6], const real_t f[6], real_t o[6]) {
    real_t c0[3], c1[3], c2[3];
    cross3(v, f, c0);
    cross3(v + 3, f + 3, c1);
    cross3(v, f + 3, c2);
    o[0] = c0[0] + c1[0]; o[1] = c0[1] + c1[1]; o[2] = c0[2] + c1[2];
    o[3] = c2[0]; o[4] = c2[1]; o[5] = c2[2];
}

// compact rigid-body inertia [I00, I10, I11, I20, I21, I22, hx, hy, hz, m]
__device__ __forceinline__ void cf_rb_mul(const real_t s[10], const real_t v[6], real_t o[6]) {
    real_t w0 = v[0], w1 = v[1], w2 = v[2], v0 = v[3], v1 = v[4], v2 = v[5];
    real_t hx = s[6], hy = s[7], hz = s[8], m = s[9];
    o[0] = s[0]*w0 + s[1]*w1 + s[3]*w2 + (hy*v2 - hz*v1);
    o[1] = s[1]*w0 + s[2]*w1 + s[4]*w2 + (hz*v0 - hx*v2);
    o[2] = s[3]*w0 + s[4]*w1 + s[5]*w2 + (hx*v1 - hy*v0);
    o[3] = m*v0 + (w1*hz - w2*hy);
    o[4] = m*v1 + (w2*hx - w0*hz);
    o[5] = m*v2 + (w0*hy - w1*hx);
}

// dst += X^* I X (compact form)
__device__ __forceinline__ void cf_rb_xform_acc(const real_t E[9], const real_t r[3], const real_t I10[10], real_t d[10]) {
    real_t a00 = I10[0], a10 = I10[1], a11 = I10[2], a20 = I10[3], a21 = I10[4], a22 = I10[5];
    real_t h[3] = {I10[6], I10[7], I10[8]};
    real_t m = I10[9];
    real_t hp[3];
    cf_mat3T_mul_vec(E, h, hp);
    real_t t00 = E[0]*a00 + E[3]*a10 + E[6]*a20;
    real_t t01 = E[0]*a10 + E[3]*a11 + E[6]*a21;
    real_t t02 = E[0]*a20 + E[3]*a21 + E[6]*a22;
    real_t t10 = E[1]*a00 + E[4]*a10 + E[7]*a20;
    real_t t11 = E[1]*a10 + E[4]*a11 + E[7]*a21;
    real_t t12 = E[1]*a20 + E[4]*a21 + E[7]*a22;
    real_t t20 = E[2]*a00 + E[5]*a10 + E[8]*a20;
    real_t t21 = E[2]*a10 + E[5]*a11 + E[8]*a21;
    real_t t22 = E[2]*a20 + E[5]*a21 + E[8]*a22;
    real_t ap00 = t00*E[0] + t01*E[3] + t02*E[6];
    real_t ap10 = t10*E[0] + t11*E[3] + t12*E[6];
    real_t ap11 = t10*E[1] + t11*E[4] + t12*E[7];
    real_t ap20 = t20*E[0] + t21*E[3] + t22*E[6];
    real_t ap21 = t20*E[1] + t21*E[4] + t22*E[7];
    real_t ap22 = t20*E[2] + t21*E[5] + t22*E[8];
    real_t rx = r[0], ry = r[1], rz = r[2];
    real_t rh = rx*hp[0] + ry*hp[1] + rz*hp[2];
    real_t rr = rx*rx + ry*ry + rz*rz;
    real_t dd = R(2.0)*rh + m*rr;
    d[0] += ap00 + dd - R(2.0)*hp[0]*rx - m*rx*rx;
    d[1] += ap10 - (hp[1]*rx + ry*hp[0] + m*ry*rx);
    d[2] += ap11 + dd - R(2.0)*hp[1]*ry - m*ry*ry;
    d[3] += ap20 - (hp[2]*rx + rz*hp[0] + m*rz*rx);
    d[4] += ap21 - (hp[2]*ry + rz*hp[1] + m*rz*ry);
    d[5] += ap22 + dd - R(2.0)*hp[2]*rz - m*rz*rz;
    d[6] += hp[0] + m*rx;
    d[7] += hp[1] + m*ry;
    d[8] += hp[2] + m*rz;
    d[9] += m;
}

__device__ __forceinline__ void cf_S(int b, real_t S[6]) {
    real_t ax = CF_AXIS[3*b], ay = CF_AXIS[3*b+1], az = CF_AXIS[3*b+2];
    if (CF_JTYPE[b] == CF_J_PRIS) {
        S[0] = R(0.0); S[1] = R(0.0); S[2] = R(0.0); S[3] = ax; S[4] = ay; S[5] = az;
    } else {
        S[0] = ax; S[1] = ay; S[2] = az; S[3] = R(0.0); S[4] = R(0.0); S[5] = R(0.0);
    }
}

__device__ __forceinline__ real_t cf_dot6(const real_t a[6], const real_t b[6]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3] + a[4]*b[4] + a[5]*b[5];
}

// ---------------------------------------------------------------------------
// Forward kinematics (positions always, body twists when qd != nullptr)
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_fk(CfWs w, const real_t* q, const real_t* qd) {
    for (int b = 0; b < CF_NB; ++b) {
        int jt = CF_JTYPE[b];
        int par = CF_PARENT[b];
        int qo = CF_QOFF[b];
        int vo = CF_VOFF[b];
        real_t pw[3], qw[4], E[9], rr[3], vb[6];
        for (int k = 0; k < 6; ++k) vb[k] = R(0.0);
        if (jt == CF_J_FREE) {
            pw[0] = q[qo]; pw[1] = q[qo+1]; pw[2] = q[qo+2];
            real_t qq[4] = {q[qo+3], q[qo+4], q[qo+5], q[qo+6]};
            unit4(qq, qw);
            for (int k = 0; k < 9; ++k) E[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rr[0] = R(0.0); rr[1] = R(0.0); rr[2] = R(0.0);
            if (qd != nullptr) { for (int k = 0; k < 6; ++k) vb[k] = qd[vo + k]; }
        } else if (par < 0) {
            pw[0] = CF_XT_POS[3*b]; pw[1] = CF_XT_POS[3*b+1]; pw[2] = CF_XT_POS[3*b+2];
            qw[0] = CF_XT_QUAT[4*b]; qw[1] = CF_XT_QUAT[4*b+1]; qw[2] = CF_XT_QUAT[4*b+2]; qw[3] = CF_XT_QUAT[4*b+3];
            for (int k = 0; k < 9; ++k) E[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rr[0] = R(0.0); rr[1] = R(0.0); rr[2] = R(0.0);
        } else {
            real_t qt[4] = {CF_XT_QUAT[4*b], CF_XT_QUAT[4*b+1], CF_XT_QUAT[4*b+2], CF_XT_QUAT[4*b+3]};
            real_t qrel[4] = {qt[0], qt[1], qt[2], qt[3]};
            rr[0] = CF_XT_POS[3*b]; rr[1] = CF_XT_POS[3*b+1]; rr[2] = CF_XT_POS[3*b+2];
            real_t vj[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
            if (jt == CF_J_REV) {
                real_t hang = R(0.5) * q[qo];
                real_t sh = r_sin(hang), ch = r_cos(hang);
                real_t qj[4] = {CF_AXIS[3*b] * sh, CF_AXIS[3*b+1] * sh, CF_AXIS[3*b+2] * sh, ch};
                real_t tq[4];
                qmul(qt, qj, tq);
                unit4(tq, qrel);
                if (qd != nullptr) {
                    real_t S[6];
                    cf_S(b, S);
                    for (int k = 0; k < 6; ++k) vj[k] = S[k] * qd[vo];
                }
            } else if (jt == CF_J_PRIS) {
                real_t axl[3] = {CF_AXIS[3*b], CF_AXIS[3*b+1], CF_AXIS[3*b+2]};
                real_t axp[3];
                qrot(qt, axl, axp);
                rr[0] += q[qo] * axp[0]; rr[1] += q[qo] * axp[1]; rr[2] += q[qo] * axp[2];
                if (qd != nullptr) {
                    real_t S[6];
                    cf_S(b, S);
                    for (int k = 0; k < 6; ++k) vj[k] = S[k] * qd[vo];
                }
            }
            real_t Rrel[9];
            qto_mat(qrel, Rrel);
            E[0] = Rrel[0]; E[1] = Rrel[3]; E[2] = Rrel[6];
            E[3] = Rrel[1]; E[4] = Rrel[4]; E[5] = Rrel[7];
            E[6] = Rrel[2]; E[7] = Rrel[5]; E[8] = Rrel[8];
            real_t Rp[9], pp[3], qp[4], vp[6];
            cf_ld(w, KO(par, K_R), 9, Rp);
            cf_ld(w, KO(par, K_P), 3, pp);
            cf_ld(w, KO(par, K_QW), 4, qp);
            cf_ld(w, KO(par, K_V), 6, vp);
            real_t Rr[3];
            cf_mat3_mul_vec(Rp, rr, Rr);
            pw[0] = pp[0] + Rr[0]; pw[1] = pp[1] + Rr[1]; pw[2] = pp[2] + Rr[2];
            real_t tq2[4];
            qmul(qp, qrel, tq2);
            unit4(tq2, qw);
            if (qd != nullptr) {
                real_t xv[6];
                cf_xm(E, rr, vp, xv);
                for (int k = 0; k < 6; ++k) vb[k] = xv[k] + vj[k];
            }
        }
        real_t Rw[9];
        qto_mat(qw, Rw);
        cf_st(w, KO(b, K_R), 9, Rw);
        cf_st(w, KO(b, K_P), 3, pw);
        cf_st(w, KO(b, K_QW), 4, qw);
        cf_st(w, KO(b, K_E), 9, E);
        cf_st(w, KO(b, K_RR), 3, rr);
        cf_st(w, KO(b, K_V), 6, vb);
    }
}

// ---------------------------------------------------------------------------
// RNEA bias c(q, qd) (gravity + Coriolis), stored in out[CF_NV]
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_rnea(CfWs w, const real_t* qd, real_t* out) {
    for (int b = 0; b < CF_NB; ++b) {
        int par = CF_PARENT[b];
        int jt = CF_JTYPE[b];
        real_t Rw[9], vb[6], a[6];
        cf_ld(w, KO(b, K_R), 9, Rw);
        cf_ld(w, KO(b, K_V), 6, vb);
        if (par < 0) {
            real_t g[3] = {CF_GRAV[0], CF_GRAV[1], CF_GRAV[2]};
            real_t gb[3];
            cf_mat3T_mul_vec(Rw, g, gb);
            a[0] = R(0.0); a[1] = R(0.0); a[2] = R(0.0);
            a[3] = -gb[0]; a[4] = -gb[1]; a[5] = -gb[2];
        } else {
            real_t E[9], rr[3], ap[6];
            cf_ld(w, KO(b, K_E), 9, E);
            cf_ld(w, KO(b, K_RR), 3, rr);
            cf_ld(w, AO(par, 0), 6, ap);
            cf_xm(E, rr, ap, a);
            if (jt == CF_J_REV || jt == CF_J_PRIS) {
                real_t S[6], Sq[6], cr[6];
                cf_S(b, S);
                real_t qdv = qd[CF_VOFF[b]];
                for (int k = 0; k < 6; ++k) Sq[k] = S[k] * qdv;
                cf_crm(vb, Sq, cr);
                for (int k = 0; k < 6; ++k) a[k] += cr[k];
            }
        }
        real_t I10[10];
        for (int k = 0; k < 10; ++k) I10[k] = CF_I10[10*b + k];
        real_t Ia[6], Iv[6], cr2[6], f[6];
        cf_rb_mul(I10, a, Ia);
        cf_rb_mul(I10, vb, Iv);
        cf_crf(vb, Iv, cr2);
        for (int k = 0; k < 6; ++k) f[k] = Ia[k] + cr2[k];
        cf_st(w, AO(b, 0), 6, a);
        cf_st(w, AO(b, 6), 6, f);
    }
    for (int k = 0; k < CF_NV; ++k) out[k] = R(0.0);
    for (int b = CF_NB - 1; b >= 0; --b) {
        int jt = CF_JTYPE[b];
        int vo = CF_VOFF[b];
        real_t f[6];
        cf_ld(w, AO(b, 6), 6, f);
        if (jt == CF_J_FREE) {
            for (int k = 0; k < 6; ++k) out[vo + k] = f[k];
        } else if (jt == CF_J_REV || jt == CF_J_PRIS) {
            real_t S[6];
            cf_S(b, S);
            out[vo] = cf_dot6(S, f);
        }
        int par = CF_PARENT[b];
        if (par >= 0) {
            real_t E[9], rr[3], fp[6], xf[6];
            cf_ld(w, KO(b, K_E), 9, E);
            cf_ld(w, KO(b, K_RR), 3, rr);
            cf_xf(E, rr, f, xf);
            cf_ld(w, AO(par, 6), 6, fp);
            for (int k = 0; k < 6; ++k) fp[k] += xf[k];
            cf_st(w, AO(par, 6), 6, fp);
        }
    }
}

// ---------------------------------------------------------------------------
// CRBA mass matrix M(q) (dense symmetric, stored in H)
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_crba(CfWs w) {
    for (int b = 0; b < CF_NB; ++b) {
        for (int k = 0; k < 10; ++k) WSA(w, IO(b, k)) = CF_I10[10*b + k];
    }
    for (int b = CF_NB - 1; b >= 0; --b) {
        int par = CF_PARENT[b];
        if (par < 0) continue;
        real_t E[9], rr[3], Ib[10], Ip[10];
        cf_ld(w, KO(b, K_E), 9, E);
        cf_ld(w, KO(b, K_RR), 3, rr);
        cf_ld(w, IO(b, 0), 10, Ib);
        cf_ld(w, IO(par, 0), 10, Ip);
        cf_rb_xform_acc(E, rr, Ib, Ip);
        cf_st(w, IO(par, 0), 10, Ip);
    }
    for (int i = 0; i < CF_NV * CF_NV; ++i) WSA(w, CF_OFF_H + i) = R(0.0);
    for (int b = 0; b < CF_NB; ++b) {
        int nvb = CF_NVB[b];
        if (nvb == 0) continue;
        int vo = CF_VOFF[b];
        real_t Ic[10];
        cf_ld(w, IO(b, 0), 10, Ic);
        if (nvb == 6) {
            for (int c = 0; c < 6; ++c) {
                real_t ec[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
                ec[c] = R(1.0);
                real_t col[6];
                cf_rb_mul(Ic, ec, col);
                for (int r = 0; r < 6; ++r) WSA(w, HO(vo + r, vo + c)) = col[r];
            }
        } else {
            real_t S[6], F[6];
            cf_S(b, S);
            cf_rb_mul(Ic, S, F);
            WSA(w, HO(vo, vo)) = cf_dot6(S, F);
            int j = b;
            while (CF_PARENT[j] >= 0) {
                real_t E[9], rr[3], Fn[6];
                cf_ld(w, KO(j, K_E), 9, E);
                cf_ld(w, KO(j, K_RR), 3, rr);
                cf_xf(E, rr, F, Fn);
                for (int k = 0; k < 6; ++k) F[k] = Fn[k];
                j = CF_PARENT[j];
                int nvj = CF_NVB[j];
                int vj = CF_VOFF[j];
                if (nvj == 1) {
                    real_t Sj[6];
                    cf_S(j, Sj);
                    real_t val = cf_dot6(Sj, F);
                    WSA(w, HO(vo, vj)) = val;
                    WSA(w, HO(vj, vo)) = val;
                } else if (nvj == 6) {
                    for (int k = 0; k < 6; ++k) {
                        WSA(w, HO(vo, vj + k)) = F[k];
                        WSA(w, HO(vj + k, vo)) = F[k];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Featherstone zero-fill branching L^T D L factorization (in place, lower triangle)
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_ltdl_factor(CfWs w) {
    for (int k = CF_NV - 1; k >= 0; --k) {
        real_t hkk = r_max(WSA(w, HO(k, k)), EPS_PIVOT);
        WSA(w, HO(k, k)) = hkk;
        int i = CF_LAMBDA[k];
        while (i >= 0) {
            real_t a = WSA(w, HO(k, i)) / hkk;
            int j = i;
            while (j >= 0) {
                WSA(w, HO(i, j)) -= a * WSA(w, HO(k, j));
                j = CF_LAMBDA[j];
            }
            WSA(w, HO(k, i)) = a;
            i = CF_LAMBDA[i];
        }
    }
}

__device__ __noinline__ void cf_ltdl_solve(CfWs w, real_t* x) {
    for (int k = CF_NV - 1; k >= 0; --k) {
        real_t xk = x[k];
        int i = CF_LAMBDA[k];
        while (i >= 0) {
            x[i] -= WSA(w, HO(k, i)) * xk;
            i = CF_LAMBDA[i];
        }
    }
    for (int k = 0; k < CF_NV; ++k) x[k] /= WSA(w, HO(k, k));
    for (int k = 0; k < CF_NV; ++k) {
        real_t acc = x[k];
        int i = CF_LAMBDA[k];
        while (i >= 0) {
            acc -= WSA(w, HO(k, i)) * x[i];
            i = CF_LAMBDA[i];
        }
        x[k] = acc;
    }
}

// Solve row r of J into Z (Z_r = M_eff^-1 J_r^T)
__device__ __forceinline__ void cf_make_z(CfWs w, int r) {
    real_t x[CF_NV];
    for (int k = 0; k < CF_NV; ++k) x[k] = WSA(w, JO(r, k));
    cf_ltdl_solve(w, x);
    for (int k = 0; k < CF_NV; ++k) WSA(w, ZO(r, k)) = x[k];
}

__device__ __forceinline__ real_t cf_row_dot(CfWs w, int r, const real_t* v) {
    real_t s = R(0.0);
    for (int k = 0; k < CF_NV; ++k) s += WSA(w, JO(r, k)) * v[k];
    return s;
}

__device__ __forceinline__ void cf_zero_row(CfWs w, int r) {
    for (int k = 0; k < CF_NV; ++k) WSA(w, JO(r, k)) = R(0.0);
}

// Accumulate sign * (body-frame Plucker wrench W at body tb) mapped through the ancestor chain into J row r
__device__ __noinline__ void cf_walk_row(CfWs w, int tb, const real_t W_in[6], real_t sgn, int r) {
    real_t W[6];
    for (int k = 0; k < 6; ++k) W[k] = W_in[k];
    int j = tb;
    while (j >= 0) {
        int nvj = CF_NVB[j];
        int vo = CF_VOFF[j];
        if (nvj == 6) {
            for (int k = 0; k < 6; ++k) WSA(w, JO(r, vo + k)) += sgn * W[k];
        } else if (nvj == 1) {
            real_t S[6];
            cf_S(j, S);
            WSA(w, JO(r, vo)) += sgn * cf_dot6(S, W);
        }
        int par = CF_PARENT[j];
        if (par < 0) break;
        real_t E[9], rr[3], Wn[6];
        cf_ld(w, KO(j, K_E), 9, E);
        cf_ld(w, KO(j, K_RR), 3, rr);
        cf_xf(E, rr, W, Wn);
        for (int k = 0; k < 6; ++k) W[k] = Wn[k];
        j = par;
    }
}

// Linear velocity row of world point p_w (on body tb) along world dir d
__device__ __forceinline__ void cf_point_row(CfWs w, int tb, const real_t p_w[3], const real_t d[3], real_t sgn, int r) {
    if (tb < 0) return;
    real_t Rb[9], pb[3];
    cf_ld(w, KO(tb, K_R), 9, Rb);
    cf_ld(w, KO(tb, K_P), 3, pb);
    real_t dp[3] = {p_w[0] - pb[0], p_w[1] - pb[1], p_w[2] - pb[2]};
    real_t arm[3], fb[3], tb3[3];
    cf_mat3T_mul_vec(Rb, dp, arm);
    cf_mat3T_mul_vec(Rb, d, fb);
    cross3(arm, fb, tb3);
    real_t W[6] = {tb3[0], tb3[1], tb3[2], fb[0], fb[1], fb[2]};
    cf_walk_row(w, tb, W, sgn, r);
}

// Angular velocity row of body tb along world dir d
__device__ __forceinline__ void cf_ang_row(CfWs w, int tb, const real_t d[3], real_t sgn, int r) {
    if (tb < 0) return;
    real_t Rb[9];
    cf_ld(w, KO(tb, K_R), 9, Rb);
    real_t db[3];
    cf_mat3T_mul_vec(Rb, d, db);
    real_t W[6] = {db[0], db[1], db[2], R(0.0), R(0.0), R(0.0)};
    cf_walk_row(w, tb, W, sgn, r);
}

__device__ __forceinline__ void cf_anchor_world(CfWs w, int tb, const real_t* anc, real_t out[3]) {
    if (tb < 0) {
        out[0] = anc[0]; out[1] = anc[1]; out[2] = anc[2];
        return;
    }
    real_t Rb[9], pb[3], ra[3];
    cf_ld(w, KO(tb, K_R), 9, Rb);
    cf_ld(w, KO(tb, K_P), 3, pb);
    cf_mat3_mul_vec(Rb, anc, ra);
    out[0] = pb[0] + ra[0]; out[1] = pb[1] + ra[1]; out[2] = pb[2] + ra[2];
}

#if CF_MEQ_RAW > 0
// ---------------------------------------------------------------------------
// Equality constraint evaluation: C(q) -> EV_C, J rows 0..CF_MEQ-1 (requires positional FK)
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_eq_eval(CfWs w, const real_t* q, int with_j) {
    for (int c = 0; c < CF_NEQ; ++c) {
        int kind = CF_EQ_KIND[c];
        int r0 = CF_EQ_ROW0[c];
        int nr = CF_EQ_NROWS[c];
        int ta = CF_EQ_BA[c];
        int tb = CF_EQ_BB[c];
        if (with_j) { for (int r = 0; r < nr; ++r) cf_zero_row(w, r0 + r); }
        if (kind == 2) {
            real_t Cv = q[CF_EQ_QB[c]] - CF_EQ_MULT[c] * q[CF_EQ_QA[c]] - CF_EQ_OFF[c];
            WSA(w, EVO(EV_C, r0)) = Cv;
            if (with_j) {
                WSA(w, JO(r0, CF_EQ_VB[c])) += R(1.0);
                WSA(w, JO(r0, CF_EQ_VA[c])) -= CF_EQ_MULT[c];
            }
            continue;
        }
        real_t aa[3] = {CF_EQ_ANC_A[3*c], CF_EQ_ANC_A[3*c+1], CF_EQ_ANC_A[3*c+2]};
        real_t ab[3] = {CF_EQ_ANC_B[3*c], CF_EQ_ANC_B[3*c+1], CF_EQ_ANC_B[3*c+2]};
        real_t pa[3], pb[3];
        cf_anchor_world(w, ta, aa, pa);
        cf_anchor_world(w, tb, ab, pb);
        real_t dpos[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        if (kind == 3) {
            real_t L = norm3(dpos);
            real_t n[3];
            if (L > EPS_SAFE) {
                n[0] = dpos[0] / L; n[1] = dpos[1] / L; n[2] = dpos[2] / L;
            } else {
                n[0] = R(1.0); n[1] = R(0.0); n[2] = R(0.0);
            }
            WSA(w, EVO(EV_C, r0)) = L - CF_EQ_DIST[c];
            if (with_j) {
                cf_point_row(w, tb, pb, n, R(1.0), r0);
                cf_point_row(w, ta, pa, n, R(-1.0), r0);
            }
            continue;
        }
        // connect / weld positional rows
        for (int d = 0; d < 3; ++d) {
            WSA(w, EVO(EV_C, r0 + d)) = dpos[d];
            if (with_j) {
                real_t ed[3] = {R(0.0), R(0.0), R(0.0)};
                ed[d] = R(1.0);
                cf_point_row(w, tb, pb, ed, R(1.0), r0 + d);
                cf_point_row(w, ta, pa, ed, R(-1.0), r0 + d);
            }
        }
        if (kind == 0) {
            real_t qa[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            real_t qb[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            if (ta >= 0) cf_ld(w, KO(ta, K_QW), 4, qa);
            if (tb >= 0) cf_ld(w, KO(tb, K_QW), 4, qb);
            real_t qrel[4] = {CF_EQ_QREL[4*c], CF_EQ_QREL[4*c+1], CF_EQ_QREL[4*c+2], CF_EQ_QREL[4*c+3]};
            real_t tgt[4], tgt_c[4], qerr[4], ev[3];
            qmul(qa, qrel, tgt);
            qconj(tgt, tgt_c);
            qmul(qb, tgt_c, qerr);
            qlog(qerr, ev);
            for (int d = 0; d < 3; ++d) {
                WSA(w, EVO(EV_C, r0 + 3 + d)) = ev[d];
                if (with_j) {
                    real_t ed[3] = {R(0.0), R(0.0), R(0.0)};
                    ed[d] = R(1.0);
                    cf_ang_row(w, tb, ed, R(1.0), r0 + 3 + d);
                    cf_ang_row(w, ta, ed, R(-1.0), r0 + 3 + d);
                }
            }
        }
    }
}

// Build Z_e, dense Delassus block A_e = J_e Z_e + reg and factor it (Cholesky with redundancy guard)
__device__ __noinline__ void cf_eq_factor(CfWs w) {
    for (int r = 0; r < CF_MEQ; ++r) cf_make_z(w, r);
    real_t maxd = R(0.0);
    for (int i = 0; i < CF_MEQ; ++i) {
        for (int j = 0; j <= i; ++j) {
            real_t s = R(0.0);
            for (int k = 0; k < CF_NV; ++k) s += WSA(w, JO(i, k)) * WSA(w, ZO(j, k));
            WSA(w, EAO(i, j)) = s;
        }
        maxd = r_max(maxd, WSA(w, EAO(i, i)));
    }
    for (int i = 0; i < CF_MEQ; ++i) WSA(w, EAO(i, i)) += CF_EQ_ROW_CFM[i] * WSA(w, EAO(i, i));
    real_t tol = r_max(CF_PIV_REL * maxd, R(1e-30));
    for (int j = 0; j < CF_MEQ; ++j) {
        real_t s = WSA(w, EAO(j, j));
        for (int k = 0; k < j; ++k) s -= WSA(w, EAO(j, k)) * WSA(w, EAO(j, k));
        if (s <= tol) {
            WSA(w, EAO(j, j)) = R(0.0);
            for (int i = j + 1; i < CF_MEQ; ++i) WSA(w, EAO(i, j)) = R(0.0);
            continue;
        }
        real_t ljj = r_sqrt(s);
        WSA(w, EAO(j, j)) = ljj;
        real_t inv = R(1.0) / ljj;
        for (int i = j + 1; i < CF_MEQ; ++i) {
            real_t t = WSA(w, EAO(i, j));
            for (int k = 0; k < j; ++k) t -= WSA(w, EAO(i, k)) * WSA(w, EAO(j, k));
            WSA(w, EAO(i, j)) = t * inv;
        }
    }
}

__device__ __forceinline__ void cf_eq_chol_solve(CfWs w, real_t* x) {
    for (int j = 0; j < CF_MEQ; ++j) {
        real_t ljj = WSA(w, EAO(j, j));
        if (ljj == R(0.0)) { x[j] = R(0.0); continue; }
        real_t s = x[j];
        for (int k = 0; k < j; ++k) s -= WSA(w, EAO(j, k)) * x[k];
        x[j] = s / ljj;
    }
    for (int j = CF_MEQ - 1; j >= 0; --j) {
        real_t ljj = WSA(w, EAO(j, j));
        if (ljj == R(0.0)) { x[j] = R(0.0); continue; }
        real_t s = x[j];
        for (int k = j + 1; k < CF_MEQ; ++k) s -= WSA(w, EAO(k, j)) * x[k];
        x[j] = s / ljj;
    }
}

// Exact bilateral block Gauss-Seidel update of the equality rows
__device__ __forceinline__ void cf_eq_block(CfWs w, real_t* qdc) {
    real_t r[CF_MEQ];
    for (int k = 0; k < CF_MEQ; ++k) r[k] = WSA(w, EVO(EV_BIAS, k)) - cf_row_dot(w, k, qdc);
    cf_eq_chol_solve(w, r);
    for (int k = 0; k < CF_MEQ; ++k) {
        real_t dl = r[k];
        if (dl == R(0.0)) continue;
        WSA(w, EVO(EV_LAM, k)) += dl;
        for (int i = 0; i < CF_NV; ++i) qdc[i] += dl * WSA(w, ZO(k, i));
    }
}
#endif

// Integrate generalized coordinates q += h * v (quaternion exponential on free roots)
__device__ __forceinline__ void cf_integrate(real_t* q, const real_t* v, real_t h) {
    for (int b = 0; b < CF_NB; ++b) {
        int jt = CF_JTYPE[b];
        int qo = CF_QOFF[b];
        int vo = CF_VOFF[b];
        if (jt == CF_J_FREE) {
            real_t qq[4] = {q[qo+3], q[qo+4], q[qo+5], q[qo+6]};
            real_t qn[4];
            unit4(qq, qn);
            real_t Rm[9];
            qto_mat(qn, Rm);
            real_t wb[3] = {v[vo], v[vo+1], v[vo+2]};
            real_t vl[3] = {v[vo+3], v[vo+4], v[vo+5]};
            real_t vw[3], ww[3];
            cf_mat3_mul_vec(Rm, vl, vw);
            cf_mat3_mul_vec(Rm, wb, ww);
            q[qo] += h * vw[0]; q[qo+1] += h * vw[1]; q[qo+2] += h * vw[2];
            real_t qo4[4];
            qexp_step(qn, ww, h, qo4);
            q[qo+3] = qo4[0]; q[qo+4] = qo4[1]; q[qo+5] = qo4[2]; q[qo+6] = qo4[3];
        } else if (jt == CF_J_REV || jt == CF_J_PRIS) {
            q[qo] += h * v[vo];
        }
    }
}

#if CF_NCOL > 0
__device__ __forceinline__ void cf_add_contact(
    CfWs w, int* nc, int body, int foot, const real_t p[3], const real_t n[3], real_t pen, real_t mu, real_t rest
) {
    int slot = *nc;
    if (slot >= CF_MAX_C) {
        // replace the lowest-priority record (feet first, then deepest)
        real_t key_new = (foot >= 0 ? R(1e6) : R(0.0)) + pen;
        int worst = -1;
        real_t worst_key = key_new;
        for (int c = 0; c < CF_MAX_C; ++c) {
            real_t kc = (WSA(w, CO(c, C_FOOT)) >= R(0.0) ? R(1e6) : R(0.0)) + WSA(w, CO(c, C_PEN));
            if (kc < worst_key) { worst_key = kc; worst = c; }
        }
        if (worst < 0) return;
        slot = worst;
    } else {
        *nc = slot + 1;
    }
    WSA(w, CO(slot, C_BODY)) = (real_t)body;
    WSA(w, CO(slot, C_FOOT)) = (real_t)foot;
    for (int k = 0; k < 3; ++k) {
        WSA(w, CO(slot, C_P + k)) = p[k];
        WSA(w, CO(slot, C_N + k)) = n[k];
    }
    WSA(w, CO(slot, C_PEN)) = pen;
    WSA(w, CO(slot, C_MU)) = mu;
    WSA(w, CO(slot, C_REST)) = rest;
}

__device__ __forceinline__ real_t cf_mat_mu(const real_t* mat_mu, int mid) {
    int m = mid < 0 ? 0 : (mid >= CF_NMATS ? CF_NMATS - 1 : mid);
    return mat_mu[m];
}

// Deterministic Capsule-SDF & Sphere-SDF detection (FeatherstoneRefSolver.detect_contacts semantics)
__device__ __noinline__ int cf_detect(CfWs w, const real_t* sdf_buf, const real_t* mat_mu) {
    int nc = 0;
    const real_t margin = CF_SPEC_MARGIN;
    for (int cid = 0; cid < CF_NCOL; ++cid) {
        int b = CF_COL_BODY[cid];
        int fi = CF_COL_FOOT[cid];
        real_t rc = CF_COL_RAD[cid];
        real_t Rb[9], pb[3];
        cf_ld(w, KO(b, K_R), 9, Rb);
        cf_ld(w, KO(b, K_P), 3, pb);
        real_t la[3] = {CF_COL_PA[3*cid], CF_COL_PA[3*cid+1], CF_COL_PA[3*cid+2]};
        real_t t3[3];
        cf_mat3_mul_vec(Rb, la, t3);
        real_t pa_w[3] = {pb[0] + t3[0], pb[1] + t3[1], pb[2] + t3[2]};
        real_t mu0 = CF_COL_MU[cid];
        real_t rest = CF_COL_REST[cid];
        if (CF_COL_SPH[cid]) {
            SdfHit hh = sdf_world_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
            real_t gap = hh.phi - rc;
            if (gap < margin) {
                real_t pc[3] = {pa_w[0] - rc * hh.normal[0], pa_w[1] - rc * hh.normal[1], pa_w[2] - rc * hh.normal[2]};
                cf_add_contact(w, &nc, b, fi, pc, hh.normal, -gap, mu0 * cf_mat_mu(mat_mu, hh.mat_id), rest);
            }
            continue;
        }
        real_t lb[3] = {CF_COL_PB[3*cid], CF_COL_PB[3*cid+1], CF_COL_PB[3*cid+2]};
        cf_mat3_mul_vec(Rb, lb, t3);
        real_t pb_w[3] = {pb[0] + t3[0], pb[1] + t3[1], pb[2] + t3[2]};
        real_t mid[3] = {R(0.5) * (pa_w[0] + pb_w[0]), R(0.5) * (pa_w[1] + pb_w[1]), R(0.5) * (pa_w[2] + pb_w[2])};
        real_t seg = CF_COL_LEN[cid];
        SdfHit hm = sdf_world_query(mid[0], mid[1], mid[2], sdf_buf);
        if (hm.phi > rc + R(0.55) * seg + margin) continue;
        SdfHit ha = sdf_world_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
        SdfHit hb = sdf_world_query(pb_w[0], pb_w[1], pb_w[2], sdf_buf);
        if (ha.phi - rc < margin) {
            real_t pc[3] = {pa_w[0] - rc * ha.normal[0], pa_w[1] - rc * ha.normal[1], pa_w[2] - rc * ha.normal[2]};
            cf_add_contact(w, &nc, b, fi, pc, ha.normal, rc - ha.phi, mu0 * cf_mat_mu(mat_mu, ha.mat_id), rest);
        }
        if (hb.phi - rc < margin) {
            real_t pc[3] = {pb_w[0] - rc * hb.normal[0], pb_w[1] - rc * hb.normal[1], pb_w[2] - rc * hb.normal[2]};
            cf_add_contact(w, &nc, b, fi, pc, hb.normal, rc - hb.phi, mu0 * cf_mat_mu(mat_mu, hb.mat_id), rest);
        }
        SdfHit best = hm;
        real_t best_pt[3] = {mid[0], mid[1], mid[2]};
        for (int s = 0; s < 2; ++s) {
            real_t u = (s == 0) ? R(0.25) : R(0.75);
            real_t pt[3] = {(R(1.0) - u) * pa_w[0] + u * pb_w[0], (R(1.0) - u) * pa_w[1] + u * pb_w[1], (R(1.0) - u) * pa_w[2] + u * pb_w[2]};
            SdfHit hs = sdf_world_query(pt[0], pt[1], pt[2], sdf_buf);
            if (hs.phi < best.phi) {
                best = hs;
                best_pt[0] = pt[0]; best_pt[1] = pt[1]; best_pt[2] = pt[2];
            }
        }
        if (best.phi - rc < margin) {
            real_t end_min = r_min(ha.phi, hb.phi);
            real_t nda = dot3(best.normal, ha.normal);
            real_t ndb = dot3(best.normal, hb.normal);
            if ((best.phi < end_min - R(1e-4)) || (nda < R(0.995) && ndb < R(0.995))) {
                real_t pc[3] = {best_pt[0] - rc * best.normal[0], best_pt[1] - rc * best.normal[1], best_pt[2] - rc * best.normal[2]};
                cf_add_contact(w, &nc, b, fi, pc, best.normal, rc - best.phi, mu0 * cf_mat_mu(mat_mu, best.mat_id), rest);
            }
        }
    }
    return nc;
}
#endif

// ---------------------------------------------------------------------------
// One complete constrained substep
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_substep(
    CfWs w, real_t* q, real_t* qd, const real_t* tgt, const real_t* tau_ext, const real_t* wrench,
    real_t h, const real_t* sdf_buf, const real_t* mat_mu,
    real_t* body_f, real_t* jtrq, int* n_contacts
) {
    real_t cbias[CF_NV], rhs[CF_NV], qdc[CF_NV];
    cf_fk(w, q, qd);
    cf_rnea(w, qd, cbias);
    cf_crba(w);

    // M_eff = M + armature ; rhs = M_eff qd - h c
    for (int k = 0; k < CF_NV; ++k) WSA(w, HO(k, k)) += CF_ARMATURE[k];
    for (int i = 0; i < CF_NV; ++i) {
        real_t s = R(0.0);
        for (int j = 0; j < CF_NV; ++j) s += WSA(w, HO(i, j)) * qd[j];
        rhs[i] = s - h * cbias[i] + h * (tau_ext != nullptr ? tau_ext[i] : R(0.0));
    }

    // External world wrenches [f_w, tau_w] about body COM (graph body order)
    if (wrench != nullptr) {
        for (int b = 0; b < CF_NB; ++b) {
            int gb = CF_T2G[b];
            real_t fw[3] = {wrench[6*gb], wrench[6*gb+1], wrench[6*gb+2]};
            real_t tw[3] = {wrench[6*gb+3], wrench[6*gb+4], wrench[6*gb+5]};
            if (fw[0] == R(0.0) && fw[1] == R(0.0) && fw[2] == R(0.0) && tw[0] == R(0.0) && tw[1] == R(0.0) && tw[2] == R(0.0)) continue;
            real_t Rb[9];
            cf_ld(w, KO(b, K_R), 9, Rb);
            real_t fb[3], tbb[3], cxf[3];
            cf_mat3T_mul_vec(Rb, fw, fb);
            cf_mat3T_mul_vec(Rb, tw, tbb);
            real_t com[3] = {CF_COM[3*b], CF_COM[3*b+1], CF_COM[3*b+2]};
            cross3(com, fb, cxf);
            real_t W[6] = {tbb[0] + cxf[0], tbb[1] + cxf[1], tbb[2] + cxf[2], fb[0], fb[1], fb[2]};
            int j = b;
            while (j >= 0) {
                int nvj = CF_NVB[j];
                int vo = CF_VOFF[j];
                if (nvj == 6) {
                    for (int k = 0; k < 6; ++k) rhs[vo + k] += h * W[k];
                } else if (nvj == 1) {
                    real_t S[6];
                    cf_S(j, S);
                    rhs[vo] += h * cf_dot6(S, W);
                }
                int par = CF_PARENT[j];
                if (par < 0) break;
                real_t E[9], rr[3], Wn[6];
                cf_ld(w, KO(j, K_E), 9, E);
                cf_ld(w, KO(j, K_RR), 3, rr);
                cf_xf(E, rr, W, Wn);
                for (int k = 0; k < 6; ++k) W[k] = Wn[k];
                j = par;
            }
        }
    }

    // Implicit joint PD + speed-derated torque saturation
    int unsat[CF_NB];
    real_t tsat[CF_NB];
    for (int b = 0; b < CF_NB; ++b) {
        unsat[b] = 0;
        tsat[b] = R(0.0);
        if (CF_NVB[b] != 1) continue;
        int vo = CF_VOFF[b];
        int qo = CF_QOFF[b];
        int aid = CF_ACT_OF_BODY[b];
        real_t kp = (aid >= 0) ? CF_KP[b] : R(0.0);
        real_t kd = CF_KD[b];
        if (aid >= 0) {
            real_t tg = tgt[aid];
            real_t qk = q[qo];
            real_t qdk = qd[vo];
            real_t tau_pred = kp * (tg - qk) - kd * qdk;
            real_t tlim = CF_TAU_MAX[b];
            real_t wlim = CF_OMEGA_MAX[b];
            real_t tcap = tlim;
            if (wlim > R(0.0) && tau_pred * qdk > R(0.0)) {
                tcap = tlim * r_max(R(0.0), r_min(R(1.0), R(1.0) - r_abs(qdk) / wlim));
            }
            if (r_abs(tau_pred) <= tcap) {
                unsat[b] = 1;
                WSA(w, HO(vo, vo)) += h * kd + h * h * kp;
                rhs[vo] += h * kp * (tg - qk);
            } else {
                real_t ts = r_max(-tcap, r_min(tcap, tau_pred));
                tsat[b] = ts;
                WSA(w, HO(vo, vo)) += h * kd;
                rhs[vo] += h * (ts + kd * qdk);
            }
        } else {
            WSA(w, HO(vo, vo)) += h * kd;
        }
    }

    cf_ltdl_factor(w);
    for (int k = 0; k < CF_NV; ++k) qdc[k] = rhs[k];
    cf_ltdl_solve(w, qdc);

    // ---- Contacts ----
    int nc = 0;
#if CF_NCOL > 0
    nc = cf_detect(w, sdf_buf, mat_mu);
    for (int c = 0; c < nc; ++c) {
        real_t n[3] = {WSA(w, CO(c, C_N)), WSA(w, CO(c, C_N + 1)), WSA(w, CO(c, C_N + 2))};
        real_t u[3];
        if (r_abs(n[0]) < R(0.9)) { u[0] = R(1.0); u[1] = R(0.0); u[2] = R(0.0); }
        else { u[0] = R(0.0); u[1] = R(1.0); u[2] = R(0.0); }
        real_t un = dot3(u, n);
        real_t t1r[3] = {u[0] - un * n[0], u[1] - un * n[1], u[2] - un * n[2]};
        real_t t1[3], t2[3];
        unit3(t1r, t1);
        cross3(n, t1, t2);
        for (int k = 0; k < 3; ++k) { WSA(w, CO(c, C_T1 + k)) = t1[k]; WSA(w, CO(c, C_T2 + k)) = t2[k]; }
        int body = (int)WSA(w, CO(c, C_BODY));
        real_t p[3] = {WSA(w, CO(c, C_P)), WSA(w, CO(c, C_P + 1)), WSA(w, CO(c, C_P + 2))};
        int r0 = CF_MEQ + 3 * c;
        cf_zero_row(w, r0); cf_zero_row(w, r0 + 1); cf_zero_row(w, r0 + 2);
        cf_point_row(w, body, p, n, R(1.0), r0);
        cf_point_row(w, body, p, t1, R(1.0), r0 + 1);
        cf_point_row(w, body, p, t2, R(1.0), r0 + 2);
        cf_make_z(w, r0); cf_make_z(w, r0 + 1); cf_make_z(w, r0 + 2);
        for (int a = 0; a < 3; ++a) {
            for (int bb = 0; bb < 3; ++bb) {
                real_t s = R(0.0);
                for (int k = 0; k < CF_NV; ++k) s += WSA(w, JO(r0 + a, k)) * WSA(w, ZO(r0 + bb, k));
                WSA(w, CO(c, C_W + 3 * a + bb)) = s;
            }
        }
        real_t pen = WSA(w, CO(c, C_PEN));
        real_t vn_pre = cf_row_dot(w, r0, qd);
        real_t rest = WSA(w, CO(c, C_REST));
        real_t v_rest = (rest > R(0.0) && vn_pre < R(-0.5)) ? (-rest * vn_pre) : R(0.0);
        real_t bias;
        if (pen > R(0.0)) bias = r_max(r_min(CF_ERP * pen / h, CF_MAX_BAUM), v_rest);
        else bias = pen / h;
        WSA(w, CO(c, C_BIAS)) = bias;
        WSA(w, CO(c, C_LAM)) = R(0.0); WSA(w, CO(c, C_LAM + 1)) = R(0.0); WSA(w, CO(c, C_LAM + 2)) = R(0.0);
    }
#endif
    *n_contacts = nc;

    // ---- Unilateral joint limits ----
    int nl = 0;
#if CF_NLIM_RAW > 0
    for (int b = 0; b < CF_NB; ++b) {
        if (CF_NVB[b] != 1 || !CF_HAS_LIM[b]) continue;
        int qo = CF_QOFF[b];
        int vo = CF_VOFF[b];
        real_t qk = q[qo];
        real_t qpred = qk + h * qdc[vo];
        real_t sgn = R(0.0), vt = R(0.0);
        if (qk < CF_QMIN[b] || qpred < CF_QMIN[b]) {
            real_t pen = CF_QMIN[b] - qk;
            vt = (pen > R(0.0)) ? (CF_ERP * pen / h) : (pen / h);
            sgn = R(1.0);
        } else if (qk > CF_QMAX[b] || qpred > CF_QMAX[b]) {
            real_t pen = qk - CF_QMAX[b];
            vt = (pen > R(0.0)) ? (CF_ERP * pen / h) : (pen / h);
            sgn = R(-1.0);
        } else {
            continue;
        }
        int rl = CF_MEQ + 3 * CF_MAX_C + nl;
        cf_zero_row(w, rl);
        WSA(w, JO(rl, vo)) = sgn;
        cf_make_z(w, rl);
        WSA(w, LO(nl, 0)) = (real_t)vo;
        WSA(w, LO(nl, 1)) = sgn;
        WSA(w, LO(nl, 2)) = r_min(vt, CF_MAX_BAUM);
        WSA(w, LO(nl, 3)) = sgn * WSA(w, ZO(rl, vo));
        WSA(w, LO(nl, 4)) = R(0.0);
        nl += 1;
    }
#endif

    // ---- Equality rows ----
#if CF_MEQ_RAW > 0
    cf_eq_eval(w, q, 1);
    cf_eq_factor(w);
    for (int c = 0; c < CF_NEQ; ++c) {
        int r0 = CF_EQ_ROW0[c];
        for (int r = 0; r < CF_EQ_NROWS[c]; ++r) {
            WSA(w, EVO(EV_BIAS, r0 + r)) = -CF_EQ_ERP[c] * WSA(w, EVO(EV_C, r0 + r)) / h;
            WSA(w, EVO(EV_LAM, r0 + r)) = R(0.0);
        }
    }
#endif

    // ---- Unified Delassus projected Gauss-Seidel ----
    const real_t eps_reg = CF_CFM;
    for (int it = 0; it < CF_PGS_ITERS; ++it) {
#if CF_MEQ_RAW > 0
        cf_eq_block(w, qdc);
#endif
#if CF_NCOL > 0
        for (int c = 0; c < nc; ++c) {
            int r0 = CF_MEQ + 3 * c;
            real_t lam_n = WSA(w, CO(c, C_LAM));
            real_t vn = cf_row_dot(w, r0, qdc);
            real_t wnn = WSA(w, CO(c, C_W)) + eps_reg;
            real_t ln_new = r_max(lam_n + (WSA(w, CO(c, C_BIAS)) - vn) / wnn, R(0.0));
            real_t dn = ln_new - lam_n;
            if (dn != R(0.0)) {
                WSA(w, CO(c, C_LAM)) = ln_new;
                for (int k = 0; k < CF_NV; ++k) qdc[k] += dn * WSA(w, ZO(r0, k));
            }
            real_t cap = WSA(w, CO(c, C_MU)) * ln_new;
            real_t l1 = WSA(w, CO(c, C_LAM + 1)), l2 = WSA(w, CO(c, C_LAM + 2));
            real_t t1n = R(0.0), t2n = R(0.0);
            if (cap > R(1e-15)) {
                real_t vt1 = cf_row_dot(w, r0 + 1, qdc);
                real_t vt2 = cf_row_dot(w, r0 + 2, qdc);
                real_t w11 = WSA(w, CO(c, C_W + 4)) + eps_reg;
                real_t w12 = WSA(w, CO(c, C_W + 5));
                real_t w22 = WSA(w, CO(c, C_W + 8)) + eps_reg;
                real_t det = r_max(w11 * w22 - w12 * w12, R(1e-24));
                real_t d1 = (-w22 * vt1 + w12 * vt2) / det;
                real_t d2 = (w12 * vt1 - w11 * vt2) / det;
                real_t a1 = l1 + d1, a2 = l2 + d2;
                real_t rt = r_hypot(a1, a2);
                if (rt > cap) { real_t sc = cap / rt; t1n = a1 * sc; t2n = a2 * sc; }
                else { t1n = a1; t2n = a2; }
            }
            real_t dt1 = t1n - l1, dt2 = t2n - l2;
            if (dt1 != R(0.0) || dt2 != R(0.0)) {
                WSA(w, CO(c, C_LAM + 1)) = t1n;
                WSA(w, CO(c, C_LAM + 2)) = t2n;
                for (int k = 0; k < CF_NV; ++k) qdc[k] += dt1 * WSA(w, ZO(r0 + 1, k)) + dt2 * WSA(w, ZO(r0 + 2, k));
            }
        }
#endif
#if CF_NLIM_RAW > 0
        for (int l = 0; l < nl; ++l) {
            int dof = (int)WSA(w, LO(l, 0));
            real_t sgn = WSA(w, LO(l, 1));
            real_t vl = sgn * qdc[dof];
            real_t lam = WSA(w, LO(l, 4));
            real_t ln = r_max(lam + (WSA(w, LO(l, 2)) - vl) / (WSA(w, LO(l, 3)) + eps_reg), R(0.0));
            real_t dl = ln - lam;
            if (dl != R(0.0)) {
                WSA(w, LO(l, 4)) = ln;
                int rl = CF_MEQ + 3 * CF_MAX_C + l;
                for (int k = 0; k < CF_NV; ++k) qdc[k] += dl * WSA(w, ZO(rl, k));
            }
        }
#endif
    }
#if CF_MEQ_RAW > 0
    // Final exact bilateral pass so loop-closure velocities are satisfied to round-off
    cf_eq_block(w, qdc);
#endif

    for (int k = 0; k < CF_NV; ++k) qd[k] = qdc[k];
    cf_integrate(q, qd, h);

#if CF_MEQ_RAW > 0
    // Nonlinear mass-metric post-stabilization (Gauss-Newton projection onto C(q) = 0)
    for (int it = 0; it < CF_PROJ_ITERS; ++it) {
        cf_fk(w, q, nullptr);
        cf_eq_eval(w, q, 1);
        real_t cmax = R(0.0);
        for (int k = 0; k < CF_MEQ; ++k) cmax = r_max(cmax, r_abs(WSA(w, EVO(EV_C, k))));
        if (cmax < CF_PROJ_TOL) break;
        cf_eq_factor(w);
        real_t mu[CF_MEQ];
        for (int k = 0; k < CF_MEQ; ++k) mu[k] = -WSA(w, EVO(EV_C, k));
        cf_eq_chol_solve(w, mu);
        real_t dv[CF_NV];
        for (int i = 0; i < CF_NV; ++i) dv[i] = R(0.0);
        for (int k = 0; k < CF_MEQ; ++k) {
            if (mu[k] == R(0.0)) continue;
            for (int i = 0; i < CF_NV; ++i) dv[i] += mu[k] * WSA(w, ZO(k, i));
        }
        cf_integrate(q, dv, R(1.0));
    }
#endif

    // ---- Telemetry: contact forces & joint torques ----
    const real_t inv_h = R(1.0) / h;
    for (int k = 0; k < 3 * CF_NB; ++k) body_f[k] = R(0.0);
#if CF_NCOL > 0
    for (int c = 0; c < nc; ++c) {
        int body = (int)WSA(w, CO(c, C_BODY));
        int gb = CF_T2G[body];
        real_t l0 = WSA(w, CO(c, C_LAM)), l1 = WSA(w, CO(c, C_LAM + 1)), l2 = WSA(w, CO(c, C_LAM + 2));
        for (int k = 0; k < 3; ++k) {
            body_f[3 * gb + k] += inv_h * (l0 * WSA(w, CO(c, C_N + k)) + l1 * WSA(w, CO(c, C_T1 + k)) + l2 * WSA(w, CO(c, C_T2 + k)));
        }
    }
#endif
    for (int b = 0; b < CF_NB; ++b) {
        int aid = CF_ACT_OF_BODY[b];
        if (aid < 0 || CF_NVB[b] != 1) continue;
        real_t ta;
        if (unsat[b]) {
            ta = CF_KP[b] * (tgt[aid] - q[CF_QOFF[b]]) - CF_KD[b] * qd[CF_VOFF[b]];
            ta = r_max(-CF_TAU_MAX[b], r_min(CF_TAU_MAX[b], ta));
        } else {
            ta = tsat[b];
        }
        jtrq[aid] = ta;
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__device__ __noinline__ void cf_write_outputs(
    CfWs w, const real_t* q, const real_t* qd, real_t* x_out, real_t* v_out, real_t* jpos, real_t* jvel, real_t* eqC
) {
    cf_fk(w, q, qd);
    for (int b = 0; b < CF_NB; ++b) {
        int gb = CF_T2G[b];
        real_t Rb[9], pb[3], qw[4], vb[6];
        cf_ld(w, KO(b, K_R), 9, Rb);
        cf_ld(w, KO(b, K_P), 3, pb);
        cf_ld(w, KO(b, K_QW), 4, qw);
        cf_ld(w, KO(b, K_V), 6, vb);
        real_t ab[3] = {CF_ANCHOR_B[3*b], CF_ANCHOR_B[3*b+1], CF_ANCHOR_B[3*b+2]};
        real_t abw[3], ww[3], vl[3], wxa[3];
        cf_mat3_mul_vec(Rb, ab, abw);
        cf_mat3_mul_vec(Rb, vb, ww);
        cf_mat3_mul_vec(Rb, vb + 3, vl);
        cross3(ww, abw, wxa);
        for (int k = 0; k < 3; ++k) {
            x_out[7 * gb + k] = pb[k] - abw[k];
            v_out[6 * gb + k] = vl[k] - wxa[k];
            v_out[6 * gb + 3 + k] = ww[k];
        }
        for (int k = 0; k < 4; ++k) x_out[7 * gb + 3 + k] = qw[k];
    }
    for (int a = 0; a < CF_NACT; ++a) {
        int qi = CF_Q_OF_ACT[a];
        int vi = CF_V_OF_ACT[a];
        jpos[a] = (qi >= 0) ? q[qi] : R(0.0);
        jvel[a] = (vi >= 0) ? qd[vi] : R(0.0);
    }
#if CF_MEQ_RAW > 0
    cf_eq_eval(w, q, 0);
    for (int k = 0; k < CF_MEQ; ++k) eqC[k] = WSA(w, EVO(EV_C, k));
#endif
}

extern "C" __global__ void cf_step_kernel(
    int B, int n_steps, real_t h, int use_tau, int use_wrench,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ mat_mu,
    real_t* __restrict__ q_all,
    real_t* __restrict__ qd_all,
    const real_t* __restrict__ tgt_all,
    const real_t* __restrict__ tau_all,
    const real_t* __restrict__ wrench_all,
    real_t* __restrict__ x_out,
    real_t* __restrict__ v_out,
    real_t* __restrict__ jpos_out,
    real_t* __restrict__ jvel_out,
    real_t* __restrict__ jtrq_out,
    real_t* __restrict__ body_f_out,
    real_t* __restrict__ eqC_out,
    real_t* __restrict__ eqF_out,
    int* __restrict__ nc_out,
    real_t* __restrict__ ws
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    CfWs w;
    w.p = ws + e;
    w.s = B;
    real_t q[CF_NQ], qd[CF_NV], tgt[CF_NACT_ALLOC], jtrq[CF_NACT_ALLOC];
    for (int k = 0; k < CF_NQ_RAW; ++k) q[k] = q_all[(size_t)e * CF_NQ_RAW + k];
    for (int k = CF_NQ_RAW; k < CF_NQ; ++k) q[k] = R(0.0);
    for (int k = 0; k < CF_NV_RAW; ++k) qd[k] = qd_all[(size_t)e * CF_NV_RAW + k];
    for (int k = CF_NV_RAW; k < CF_NV; ++k) qd[k] = R(0.0);
    for (int k = 0; k < CF_NACT; ++k) { tgt[k] = tgt_all[(size_t)e * CF_NACT + k]; jtrq[k] = R(0.0); }
    const real_t* tau_e = use_tau ? (tau_all + (size_t)e * CF_NV_RAW) : nullptr;
    const real_t* wr_e = use_wrench ? (wrench_all + (size_t)e * CF_NB * 6) : nullptr;
    real_t* bf = body_f_out + (size_t)e * CF_NB * 3;
    int nc = 0;
    for (int s = 0; s < n_steps; ++s) {
        cf_substep(w, q, qd, tgt, tau_e, wr_e, h, sdf_buf, mat_mu, bf, jtrq, &nc);
    }
    for (int k = 0; k < CF_NQ_RAW; ++k) q_all[(size_t)e * CF_NQ_RAW + k] = q[k];
    for (int k = 0; k < CF_NV_RAW; ++k) qd_all[(size_t)e * CF_NV_RAW + k] = qd[k];
    for (int k = 0; k < CF_NACT; ++k) jtrq_out[(size_t)e * CF_NACT + k] = jtrq[k];
    nc_out[e] = nc;
#if CF_MEQ_RAW > 0
    for (int k = 0; k < CF_MEQ; ++k) eqF_out[(size_t)e * CF_MEQ + k] = WSA(w, EVO(EV_LAM, k)) / h;
#endif
    cf_write_outputs(w, q, qd, x_out + (size_t)e * CF_NB * 7, v_out + (size_t)e * CF_NB * 6,
                     jpos_out + (size_t)e * CF_NACT_ALLOC, jvel_out + (size_t)e * CF_NACT_ALLOC,
                     eqC_out + (size_t)e * CF_MEQ);
}

extern "C" __global__ void cf_fk_kernel(
    int B,
    const real_t* __restrict__ q_all,
    const real_t* __restrict__ qd_all,
    real_t* __restrict__ x_out,
    real_t* __restrict__ v_out,
    real_t* __restrict__ jpos_out,
    real_t* __restrict__ jvel_out,
    real_t* __restrict__ eqC_out,
    real_t* __restrict__ ws
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    CfWs w;
    w.p = ws + e;
    w.s = B;
    real_t q[CF_NQ], qd[CF_NV];
    for (int k = 0; k < CF_NQ_RAW; ++k) q[k] = q_all[(size_t)e * CF_NQ_RAW + k];
    for (int k = CF_NQ_RAW; k < CF_NQ; ++k) q[k] = R(0.0);
    for (int k = 0; k < CF_NV_RAW; ++k) qd[k] = qd_all[(size_t)e * CF_NV_RAW + k];
    for (int k = CF_NV_RAW; k < CF_NV; ++k) qd[k] = R(0.0);
    cf_write_outputs(w, q, qd, x_out + (size_t)e * CF_NB * 7, v_out + (size_t)e * CF_NB * 6,
                     jpos_out + (size_t)e * CF_NACT_ALLOC, jvel_out + (size_t)e * CF_NACT_ALLOC,
                     eqC_out + (size_t)e * CF_MEQ);
}
"""


def _generate_source(
    tree: ArticulationTree,
    eqs: list[_CompiledEq],
    *,
    use_fp64: bool,
    sdf_code: str,
    n_mats: int,
    max_contacts: int,
    pgs_iters: int,
    proj_iters: int,
    erp: float,
    cfm: float,
    margin: float,
    max_baum: float,
    gravity: tuple[float, float, float],
) -> tuple[str, dict[str, int]]:
    nb, nq, nv, nact = tree.n_bodies, tree.n_q, tree.n_v, tree.n_act
    nv_a = max(nv, 1)
    meq = sum(c.n_rows for c in eqs)
    meq_a = max(meq, 1)
    ncol = tree.n_colliders
    nlim = sum(1 for b in range(nb) if tree.has_limits[b] and tree.n_v_body[b] == 1)
    max_c = max(int(max_contacts), 1) if ncol > 0 else 1
    max_rows = meq_a + 3 * max_c + max(nlim, 1)
    con_stride = 32

    off: dict[str, int] = {}
    cur = 0
    for key, size in (
        ('KIN', nb * 34),
        ('ACC', nb * 12),
        ('IC', nb * 10),
        ('H', nv_a * nv_a),
        ('J', max_rows * nv_a),
        ('Z', max_rows * nv_a),
        ('EQA', meq_a * meq_a),
        ('EQV', 4 * meq_a),
        ('CON', max_c * con_stride),
        ('LIM', max(nlim, 1) * 6),
    ):
        off[key] = cur
        cur += size
    off['TOTAL'] = cur

    i10 = [v for b in range(nb) for v in _pack_rb10(tree.mass[b], tree.com[b], tree.I_body[b])]
    foot_rank = {cid: fi for fi, cid in enumerate(tree.foot_collider_ids)}
    cols = tree.colliders
    row_cfm: list[float] = []
    for c in eqs:
        row_cfm.extend([c.cfm] * c.n_rows)
    if not row_cfm:
        row_cfm = [0.0]

    def eqa(attr: str, default: float | int = 0) -> list[Any]:
        vals = [getattr(c, attr) for c in eqs]
        return vals if vals else [default]

    anc_a = [v for c in eqs for v in c.anc_a] or [0.0, 0.0, 0.0]
    anc_b = [v for c in eqs for v in c.anc_b] or [0.0, 0.0, 0.0]
    qrel = [v for c in eqs for v in c.qrel] or [0.0, 0.0, 0.0, 1.0]
    fp = use_fp64
    piv_rel = 1e-9 if use_fp64 else 2e-5
    proj_tol = 1e-13 if use_fp64 else 2e-7

    hdr = f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}
#define CF_NB {nb}
#define CF_NQ {max(nq, 1)}
#define CF_NQ_RAW {nq}
#define CF_NV {nv_a}
#define CF_NV_RAW {nv}
#define CF_NACT {nact}
#define CF_NACT_ALLOC {max(nact, 1)}
#define CF_NCOL {ncol}
#define CF_NMATS {max(n_mats, 1)}
#define CF_MAX_C {max_c}
#define CF_NEQ {len(eqs)}
#define CF_MEQ {meq_a}
#define CF_MEQ_RAW {meq}
#define CF_NLIM_RAW {nlim}
#define CF_PGS_ITERS {int(pgs_iters)}
#define CF_PROJ_ITERS {int(proj_iters)}
#define CF_CON_STRIDE {con_stride}
#define CF_J_FREE {JOINT_FREE}
#define CF_J_FIXED {JOINT_FIXED}
#define CF_J_REV {JOINT_REVOLUTE}
#define CF_J_PRIS {JOINT_PRISMATIC}
#define CF_OFF_KIN {off['KIN']}
#define CF_OFF_ACC {off['ACC']}
#define CF_OFF_IC {off['IC']}
#define CF_OFF_H {off['H']}
#define CF_OFF_J {off['J']}
#define CF_OFF_Z {off['Z']}
#define CF_OFF_EQA {off['EQA']}
#define CF_OFF_EQV {off['EQV']}
#define CF_OFF_CON {off['CON']}
#define CF_OFF_LIM {off['LIM']}
""" + _load_common_cuh() + f"""
#define CF_ERP R({float(erp)!r})
#define CF_CFM R({float(cfm)!r})
#define CF_SPEC_MARGIN R({float(margin)!r})
#define CF_MAX_BAUM R({float(max_baum)!r})
#define CF_PIV_REL R({piv_rel!r})
#define CF_PROJ_TOL R({proj_tol!r})

{sdf_code}

__device__ static const int CF_PARENT[CF_NB] = {{{_fi(tree.parent)}}};
__device__ static const int CF_JTYPE[CF_NB] = {{{_fi(tree.joint_type)}}};
__device__ static const int CF_QOFF[CF_NB] = {{{_fi(tree.q_offset)}}};
__device__ static const int CF_VOFF[CF_NB] = {{{_fi(tree.v_offset)}}};
__device__ static const int CF_NVB[CF_NB] = {{{_fi(tree.n_v_body)}}};
__device__ static const int CF_T2G[CF_NB] = {{{_fi(tree.tree_to_graph_body)}}};
__device__ static const int CF_ACT_OF_BODY[CF_NB] = {{{_fi(tree.act_idx_of_body)}}};
__device__ static const int CF_HAS_LIM[CF_NB] = {{{_fi([1 if x else 0 for x in tree.has_limits])}}};
__device__ static const int CF_LAMBDA[CF_NV] = {{{_fi(tree.dof_parent if nv > 0 else [-1])}}};
__device__ static const int CF_Q_OF_ACT[CF_NACT_ALLOC] = {{{_fi(tree.q_idx_of_act if nact > 0 else [-1])}}};
__device__ static const int CF_V_OF_ACT[CF_NACT_ALLOC] = {{{_fi(tree.v_idx_of_act if nact > 0 else [-1])}}};
__device__ static const real_t CF_XT_POS[CF_NB * 3] = {{{_fr([v for p in tree.X_T_pos for v in p], fp)}}};
__device__ static const real_t CF_XT_QUAT[CF_NB * 4] = {{{_fr([v for p in tree.X_T_quat for v in p], fp)}}};
__device__ static const real_t CF_ANCHOR_B[CF_NB * 3] = {{{_fr([v for p in tree.anchor_b for v in p], fp)}}};
__device__ static const real_t CF_AXIS[CF_NB * 3] = {{{_fr([v for p in tree.axis_local for v in p], fp)}}};
__device__ static const real_t CF_COM[CF_NB * 3] = {{{_fr([v for p in tree.com for v in p], fp)}}};
__device__ static const real_t CF_I10[CF_NB * 10] = {{{_fr(i10, fp)}}};
__device__ static const real_t CF_KP[CF_NB] = {{{_fr(tree.kp, fp)}}};
__device__ static const real_t CF_KD[CF_NB] = {{{_fr(tree.kd, fp)}}};
__device__ static const real_t CF_TAU_MAX[CF_NB] = {{{_fr(tree.tau_max, fp)}}};
__device__ static const real_t CF_OMEGA_MAX[CF_NB] = {{{_fr(tree.omega_max, fp)}}};
__device__ static const real_t CF_QMIN[CF_NB] = {{{_fr(tree.q_min, fp)}}};
__device__ static const real_t CF_QMAX[CF_NB] = {{{_fr(tree.q_max, fp)}}};
__device__ static const real_t CF_ARMATURE[CF_NV] = {{{_fr(tree.armature if nv > 0 else [0.0], fp)}}};
__device__ static const real_t CF_GRAV[3] = {{{_fr(gravity, fp)}}};

__device__ static const int CF_EQ_KIND[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('kind'))}}};
__device__ static const int CF_EQ_BA[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('tb_a', -1))}}};
__device__ static const int CF_EQ_BB[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('tb_b', -1))}}};
__device__ static const int CF_EQ_QA[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('qa'))}}};
__device__ static const int CF_EQ_QB[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('qb'))}}};
__device__ static const int CF_EQ_VA[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('va'))}}};
__device__ static const int CF_EQ_VB[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('vb'))}}};
__device__ static const int CF_EQ_ROW0[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('row0'))}}};
__device__ static const int CF_EQ_NROWS[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fi(eqa('n_rows'))}}};
__device__ static const real_t CF_EQ_MULT[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fr(eqa('mult', 0.0), fp)}}};
__device__ static const real_t CF_EQ_OFF[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fr(eqa('off', 0.0), fp)}}};
__device__ static const real_t CF_EQ_DIST[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fr(eqa('dist', 0.0), fp)}}};
__device__ static const real_t CF_EQ_ERP[CF_NEQ > 0 ? CF_NEQ : 1] = {{{_fr(eqa('erp', 0.0), fp)}}};
__device__ static const real_t CF_EQ_ANC_A[(CF_NEQ > 0 ? CF_NEQ : 1) * 3] = {{{_fr(anc_a, fp)}}};
__device__ static const real_t CF_EQ_ANC_B[(CF_NEQ > 0 ? CF_NEQ : 1) * 3] = {{{_fr(anc_b, fp)}}};
__device__ static const real_t CF_EQ_QREL[(CF_NEQ > 0 ? CF_NEQ : 1) * 4] = {{{_fr(qrel, fp)}}};
__device__ static const real_t CF_EQ_ROW_CFM[CF_MEQ] = {{{_fr(row_cfm, fp)}}};
"""
    if ncol > 0:
        hdr += f"""
__device__ static const int CF_COL_BODY[CF_NCOL] = {{{_fi([c.body_id for c in cols])}}};
__device__ static const int CF_COL_FOOT[CF_NCOL] = {{{_fi([foot_rank.get(i, -1) for i in range(ncol)])}}};
__device__ static const int CF_COL_SPH[CF_NCOL] = {{{_fi([1 if c.is_sphere else 0 for c in cols])}}};
__device__ static const real_t CF_COL_PA[CF_NCOL * 3] = {{{_fr([v for c in cols for v in c.p_a], fp)}}};
__device__ static const real_t CF_COL_PB[CF_NCOL * 3] = {{{_fr([v for c in cols for v in c.p_b], fp)}}};
__device__ static const real_t CF_COL_RAD[CF_NCOL] = {{{_fr([c.radius_m for c in cols], fp)}}};
__device__ static const real_t CF_COL_LEN[CF_NCOL] = {{{_fr([c.length for c in cols], fp)}}};
__device__ static const real_t CF_COL_MU[CF_NCOL] = {{{_fr([c.mu for c in cols], fp)}}};
__device__ static const real_t CF_COL_REST[CF_NCOL] = {{{_fr([c.restitution for c in cols], fp)}}};
"""
    return hdr + _KERNEL_BODY, off


# ---------------------------------------------------------------------------
# Constrained GPU Solver
# ---------------------------------------------------------------------------
class ConstrainedFeatherstoneGpuSolver:
    """Generalized-coordinate Featherstone + unified Delassus PGS with bilateral equality constraints.

    Drop-in tensor API (``q``, ``qd``, ``act_target``, ``x``, ``v``, ``joint_pos``, ``joint_vel``,
    ``joint_torque``, ``body_contact_forces``) plus constraint telemetry (``eq_violation``,
    ``eq_force``) and external inputs (``tau_ext`` generalized forces, ``body_wrench_ext`` world
    wrenches ``[f, tau]`` about each graph body's COM) for actuator models and fluid coupling.
    """

    BLOCK_THREADS: int = 32

    def __init__(
        self,
        graph: RigidFlexGraph | ArticulationTree,
        equalities: Sequence[EqualityConstraintSpec] | None = None,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.005,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float64,
        pgs_iters: int = 12,
        proj_iters: int = 3,
        erp: float = 0.25,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_contacts: int = 16,
        max_baumgarte_vel: float = 2.0,
        use_cuda_graph: bool = False,
    ) -> None:
        if not is_nvrtc_available():
            raise RuntimeError('CUDA GPU + bundled NVRTC runtime required for ConstrainedFeatherstoneGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if isinstance(graph, ArticulationTree):
            self.tree = graph
            self.graph = graph.source_graph
        else:
            self.graph = graph
            self.tree = compile_articulation_tree(graph)
        if self.tree.has_beams:
            raise ValueError('ConstrainedFeatherstoneGpuSolver supports rigid articulation trees (no beams)')
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = dev
        self.dtype = dtype
        self.pgs_iters = int(pgs_iters)
        self.proj_iters = int(proj_iters)
        self.erp = float(erp)
        self.cfm = float(cfm)
        self.speculative_margin = float(speculative_margin)
        self.max_contacts = max(int(max_contacts), 1)
        self.max_baumgarte_vel = float(max_baumgarte_vel)
        self.use_cuda_graph = bool(use_cuda_graph)
        self._const_uid = next(_NEXT_SOLVER_UID)
        self._cuda_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self.active_backend = 'constrained_featherstone_gpu_nvrtc'

        specs = _coerce_equalities(equalities) if equalities is not None else equalities_from_graph(self.graph)
        self.equalities: list[EqualityConstraintSpec] = specs
        self._eqs = self._compile_equalities(specs)
        self.n_eq = len(self._eqs)
        self.n_eq_rows = sum(c.n_rows for c in self._eqs)

        tree = self.tree
        self.n_bodies = tree.n_bodies
        self.n_q, self.n_v, self.n_act = tree.n_q, tree.n_v, tree.n_act
        grav = self.world.gravity_m_s2
        if grav == (0.0, 0.0, -9.81) and tree.gravity != (0.0, 0.0, -9.81):
            grav = tree.gravity
        self._gravity = tuple(float(g) for g in grav)
        self._compile()
        self._allocate()
        self.reset()

    # ------------------------------------------------------------------
    # Equality compilation
    # ------------------------------------------------------------------
    def _body_tb(self, ref: int | str | None) -> int:
        if ref is None:
            return -1
        if isinstance(ref, str):
            names = [b.name for b in self.graph.bodies] if self.graph is not None else self.tree.body_names
            if ref not in names:
                raise KeyError(f'Unknown body {ref!r}')
            gb = names.index(ref)
        else:
            gb = int(ref)
            if gb < 0:
                return -1
        return int(self.tree.graph_to_tree_body[gb])

    def _joint_tb(self, ref: int | str | None) -> int:
        if ref is None:
            raise ValueError('mimic constraints require joint_a and joint_b')
        if isinstance(ref, str):
            for tb, jn in enumerate(self.tree.joint_names):
                if jn == ref:
                    return tb
            raise KeyError(f'Unknown joint {ref!r}')
        jid = int(ref)
        for tb, j in enumerate(self.tree.joint_idx_of_body):
            if j == jid:
                return tb
        raise KeyError(f'Unknown joint index {jid}')

    def _compile_equalities(self, specs: Sequence[EqualityConstraintSpec]) -> list[_CompiledEq]:
        tree = self.tree
        ref = FeatherstoneRefSolver(tree, world=self.world, device='cpu', dtype=torch.float64)
        fk = ref.fk(torch.tensor(tree.q_default, dtype=torch.float64))
        p_w = [p.numpy() for p in fk['p_w']]
        R_w = [R.numpy() for R in fk['R_w']]
        q_w = [q.numpy() for q in fk['q_w']]

        def world_pt(tb: int, anc_sim: np.ndarray) -> np.ndarray:
            return anc_sim.copy() if tb < 0 else p_w[tb] + R_w[tb] @ anc_sim

        out: list[_CompiledEq] = []
        row = 0
        for i, s in enumerate(specs):
            kind = EQ_KINDS[s.kind]
            nr = s.n_rows
            if s.kind == 'mimic':
                ta_b = self._joint_tb(s.joint_a)
                tb_b = self._joint_tb(s.joint_b)
                if tree.n_v_body[ta_b] != 1 or tree.n_v_body[tb_b] != 1:
                    raise ValueError('mimic constraints require 1-DoF revolute/prismatic joints')
                out.append(
                    _CompiledEq(
                        kind, -1, -1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                        tree.q_offset[ta_b], tree.q_offset[tb_b], tree.v_offset[ta_b], tree.v_offset[tb_b],
                        float(s.multiplier), float(s.offset), 0.0, float(s.erp), float(s.cfm), row, nr,
                        s.name or f'eq{i}_mimic',
                    )
                )
                row += nr
                continue
            ta = self._body_tb(s.body_a)
            tb = self._body_tb(s.body_b)
            if ta < 0 and tb < 0:
                raise ValueError(f'equality {i} connects world to world')
            anc_a = np.asarray(s.anchor_a, dtype=np.float64)
            if ta >= 0:
                anc_a = anc_a - np.asarray(tree.anchor_b[ta], dtype=np.float64)
            pa_w = world_pt(ta, anc_a)
            if s.anchor_b is None:
                if s.kind == 'distance':
                    raise ValueError('distance constraints require an explicit anchor_b')
                anc_b = pa_w.copy() if tb < 0 else R_w[tb].T @ (pa_w - p_w[tb])
            else:
                anc_b = np.asarray(s.anchor_b, dtype=np.float64)
                if tb >= 0:
                    anc_b = anc_b - np.asarray(tree.anchor_b[tb], dtype=np.float64)
            pb_w = world_pt(tb, anc_b)
            qa = q_w[ta] if ta >= 0 else np.array([0.0, 0.0, 0.0, 1.0])
            qb = q_w[tb] if tb >= 0 else np.array([0.0, 0.0, 0.0, 1.0])
            if s.rel_quat is not None:
                qrel = np.asarray(s.rel_quat, dtype=np.float64)
                qrel = qrel / max(float(np.linalg.norm(qrel)), 1e-15)
            else:
                qrel = _quat_mul_np(_quat_conj_np(qa), qb)
            dist = float(s.distance)
            if s.kind == 'distance' and dist <= 0.0:
                dist = float(np.linalg.norm(pb_w - pa_w))
            out.append(
                _CompiledEq(
                    kind, ta, tb,
                    tuple(float(v) for v in anc_a), tuple(float(v) for v in anc_b),
                    tuple(float(v) for v in qrel),
                    0, 0, 0, 0, float(s.multiplier), float(s.offset), dist, float(s.erp), float(s.cfm),
                    row, nr, s.name or f'eq{i}_{s.kind}',
                )
            )
            row += nr
        return out

    # ------------------------------------------------------------------
    # Compile & allocate
    # ------------------------------------------------------------------
    def _compile(self) -> None:
        use_fp64 = self.dtype == torch.float64
        sdf_code, sdf_vals = _SdfCodegen().emit(self.world)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        mats = self.world.materials
        mu_vals = [float(m.mu_scale) for m in mats] if mats else [1.0]
        self._mat_mu = torch.tensor(mu_vals, device=self.device, dtype=self.dtype)
        src, off = _generate_source(
            self.tree, self._eqs,
            use_fp64=use_fp64, sdf_code=sdf_code, n_mats=len(mu_vals),
            max_contacts=self.max_contacts, pgs_iters=self.pgs_iters, proj_iters=self.proj_iters,
            erp=self.erp, cfm=self.cfm, margin=self.speculative_margin,
            max_baum=self.max_baumgarte_vel, gravity=self._gravity,
        )
        self._ws_reals = int(off['TOTAL'])
        digest = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
        key = f'cf_eq_nvrtc_v1_{"fp64" if use_fp64 else "fp32"}_{digest}'
        with torch.cuda.device(self.device):
            dev_idx = self.device.index if self.device.index is not None else int(torch.cuda.current_device())
            mod = _MODULE_CACHE.get((key, dev_idx))
            if mod is None:
                mod = NvrtcModule(src, key, extra_opts=(), use_cache=True)
                mod.func('cf_step_kernel')
                mod.func('cf_fk_kernel')
                _MODULE_CACHE[(key, dev_idx)] = mod
        self._mod = mod
        self.topology_hash = digest

    def _allocate(self) -> None:
        B, dev, dt_t = self.batch, self.device, self.dtype
        nb = self.n_bodies
        self.q_default = torch.tensor(self.tree.q_default, device=dev, dtype=dt_t)
        self.act_default = torch.tensor(self.tree.act_default, device=dev, dtype=dt_t)
        self.q = torch.zeros((B, self.n_q), device=dev, dtype=dt_t)
        self.qd = torch.zeros((B, self.n_v), device=dev, dtype=dt_t)
        self.act_target = torch.zeros((B, self.n_act), device=dev, dtype=dt_t)
        self.tau_ext = torch.zeros((B, self.n_v), device=dev, dtype=dt_t)
        self.body_wrench_ext = torch.zeros((B, nb, 6), device=dev, dtype=dt_t)
        self.use_tau_ext = False
        self.use_body_wrench = False
        self.x = torch.zeros((B, nb, 7), device=dev, dtype=dt_t)
        self.v = torch.zeros((B, nb, 6), device=dev, dtype=dt_t)
        na = max(self.n_act, 1)
        self._jpos = torch.zeros((B, na), device=dev, dtype=dt_t)
        self._jvel = torch.zeros((B, na), device=dev, dtype=dt_t)
        self._jtrq = torch.zeros((B, na), device=dev, dtype=dt_t)
        self.joint_pos = self._jpos[:, : self.n_act]
        self.joint_vel = self._jvel[:, : self.n_act]
        self.joint_torque = self._jtrq[:, : self.n_act]
        self.body_contact_forces = torch.zeros((B, nb, 3), device=dev, dtype=dt_t)
        me = max(self.n_eq_rows, 1)
        self._eqC = torch.zeros((B, me), device=dev, dtype=dt_t)
        self._eqF = torch.zeros((B, me), device=dev, dtype=dt_t)
        self.eq_violation = self._eqC[:, : self.n_eq_rows]
        self.eq_force = self._eqF[:, : self.n_eq_rows]
        self.n_active_contacts = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._ws = torch.zeros((self._ws_reals * B,), device=dev, dtype=dt_t)

    # ------------------------------------------------------------------
    # State API
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.q.copy_(self.q_default.expand_as(self.q))
        self.qd.zero_()
        self.act_target.copy_(self.act_default.expand_as(self.act_target))
        self.body_contact_forces.zero_()
        self._eqF.zero_()
        self.sync_fk()

    def reset_envs(self, env_mask: torch.Tensor) -> None:
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(-1, 1)
        self.q.copy_(torch.where(m, self.q_default.expand_as(self.q), self.q))
        self.qd.copy_(torch.where(m, torch.zeros_like(self.qd), self.qd))
        self.act_target.copy_(torch.where(m, self.act_default.expand_as(self.act_target), self.act_target))
        self.sync_fk()

    def set_joint_state(
        self,
        position: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
    ) -> None:
        """Write actuated joint positions / velocities into ``q`` / ``qd`` and refresh FK."""
        qi = [c for c in self.tree.q_idx_of_act if c >= 0]
        vi = [c for c in self.tree.v_idx_of_act if c >= 0]
        ai = [a for a, c in enumerate(self.tree.q_idx_of_act) if c >= 0]
        if position is not None and qi:
            p = torch.as_tensor(position, device=self.device, dtype=self.dtype)
            p = p[None].expand(self.batch, -1) if p.ndim == 1 else p
            self.q[:, qi] = p[:, ai]
        if velocity is not None and vi:
            v = torch.as_tensor(velocity, device=self.device, dtype=self.dtype)
            v = v[None].expand(self.batch, -1) if v.ndim == 1 else v
            self.qd[:, vi] = v[:, ai]
        self.sync_fk()

    def sync_fk(self) -> None:
        blocks = (self.batch + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        self._mod.launch(
            'cf_fk_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), _ptr(self.q), _ptr(self.qd), _ptr(self.x), _ptr(self.v),
                _ptr(self._jpos), _ptr(self._jvel), _ptr(self._eqC), _ptr(self._ws),
            ],
        )

    def _launch(self, n_steps: int) -> None:
        cs = ctypes.c_double if self.dtype == torch.float64 else ctypes.c_float
        blocks = (self.batch + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        h = self.dt
        self._mod.launch(
            'cf_step_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(int(n_steps)), cs(h),
                ctypes.c_int(1 if self.use_tau_ext else 0), ctypes.c_int(1 if self.use_body_wrench else 0),
                _ptr(self._sdf_buf), _ptr(self._mat_mu),
                _ptr(self.q), _ptr(self.qd), _ptr(self.act_target), _ptr(self.tau_ext),
                _ptr(self.body_wrench_ext), _ptr(self.x), _ptr(self.v), _ptr(self._jpos), _ptr(self._jvel),
                _ptr(self._jtrq), _ptr(self.body_contact_forces), _ptr(self._eqC), _ptr(self._eqF),
                _ptr(self.n_active_contacts), _ptr(self._ws),
            ],
        )

    def step(self, targets: torch.Tensor | None = None, steps: int = 1) -> None:
        """Advance all environments by ``steps`` fused substeps (single launch, zero host sync)."""
        if targets is not None and self.n_act > 0:
            t = torch.as_tensor(targets, device=self.device, dtype=self.dtype)
            self.act_target.copy_(t[None].expand(self.batch, -1) if t.ndim == 1 else t)
        n = int(steps)
        if n <= 0:
            return
        if not self.use_cuda_graph:
            self._launch(n)
            return
        key = (self._const_uid, n, self.dt, self.use_tau_ext, self.use_body_wrench)
        g = self._cuda_graphs.get(key)
        if g is None:
            mutable = (
                self.q, self.qd, self.x, self.v, self._jpos, self._jvel, self._jtrq,
                self.body_contact_forces, self._eqC, self._eqF, self.n_active_contacts,
            )
            saved = [t.clone() for t in mutable]
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                self._launch(n)
            torch.cuda.current_stream(self.device).wait_stream(side)
            for t, s in zip(mutable, saved):
                t.copy_(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._launch(n)
            for t, s in zip(mutable, saved):
                t.copy_(s)
            self._cuda_graphs[key] = g
        g.replay()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def constraint_violation(self) -> torch.Tensor:
        """Per-constraint violation norms ``[B, n_eq]`` (m for positional rows, rad for rotational)."""
        out = []
        for c in self._eqs:
            seg = self.eq_violation[:, c.row0 : c.row0 + c.n_rows]
            if c.kind == EQ_KINDS['weld']:
                out.append(torch.maximum(seg[:, :3].norm(dim=-1), seg[:, 3:].norm(dim=-1)))
            else:
                out.append(seg.norm(dim=-1))
        if not out:
            return torch.zeros((self.batch, 0), device=self.device, dtype=self.dtype)
        return torch.stack(out, dim=-1)

    def close(self) -> None:
        self._cuda_graphs.clear()


# ---------------------------------------------------------------------------
# Built-in Closed-Loop Mechanism Builders
# ---------------------------------------------------------------------------
def _rod_body(name: str, mass: float, length: float, pose7: Sequence[float], axis: int = 0) -> RigidBodySpec:
    i_long = 1e-6 * mass
    i_tr = mass * length * length / 12.0 + 1e-7
    diag = [i_tr, i_tr, i_tr]
    diag[axis] = i_long
    com = [0.0, 0.0, 0.0]
    com[axis] = 0.5 * length
    return RigidBodySpec(
        name=name,
        mass_kg=float(mass),
        inertia_diag=(diag[0], diag[1], diag[2]),
        rest_pose_7d=tuple(float(v) for v in pose7),  # type: ignore[arg-type]
        fixed=False,
        collision_radius_m=0.0,
        com_local=(com[0], com[1], com[2]),
        rayleigh_alpha=0.0,
    )


def _ground_body(name: str = 'ground', pos: Sequence[float] = (0.0, 0.0, 0.0)) -> RigidBodySpec:
    return RigidBodySpec(
        name=name,
        mass_kg=1.0,
        inertia_diag=(0.01, 0.01, 0.01),
        rest_pose_7d=(float(pos[0]), float(pos[1]), float(pos[2]), 0.0, 0.0, 0.0, 1.0),
        fixed=True,
        collision_radius_m=0.0,
    )


def _qy(angle: float) -> np.ndarray:
    return _quat_from_axis_angle_np((0.0, 1.0, 0.0), angle)


def _ang_xz(d: np.ndarray) -> float:
    """World angle about +y of a vector in the xz-plane (link +x rotated by angle about +y)."""
    return math.atan2(-float(d[2]), float(d[0]))


def _rev(
    name: str, a: int, b: int, anchor_a: Sequence[float], *, axis=(0.0, 1.0, 0.0), act: int = -1,
    kp: float = 0.0, kd: float = 0.0, tau_max: float = 50.0, limits: tuple[float, float] | None = None,
    joint_type: str = 'revolute',
) -> JointEdgeSpec:
    return JointEdgeSpec(
        name=name, body_a=a, body_b=b, joint_type=joint_type,
        anchor_a=tuple(float(v) for v in anchor_a), anchor_b=(0.0, 0.0, 0.0),
        axis_local=tuple(float(v) for v in axis), actuator_idx=act, kp=kp, kd=kd,
        tau_max=tau_max, omega_max=0.0, limits=limits,
    )


def _act(name: str, body: int, lo: float = -3.14, hi: float = 3.14, role: str = 'revolute') -> ActuatorMeta:
    return ActuatorMeta(name=name, act_type='joint', segment_norm=0.0, side=0.0, min_cmd=lo, max_cmd=hi, body_id=body, dof_role=role)


def build_fourbar_linkage_graph(
    *,
    ground_len: float = 0.30,
    crank_len: float = 0.10,
    coupler_len: float = 0.30,
    rocker_len: float = 0.22,
    crank_angle0: float = 1.1,
    height_m: float = 0.6,
    link_mass: float = 0.25,
    actuated_crank: bool = True,
    kp: float = 0.0,
    kd: float = 0.0,
) -> RigidFlexGraph:
    """Classic planar closed-loop 4-bar linkage (crank-coupler-rocker) in the vertical xz-plane.

    Spanning tree: ground -> crank -> coupler, ground -> rocker; the loop is closed by a ``connect``
    (spherical) equality between the coupler tip and the rocker tip. 1 mobility DoF (Grubler).
    Equalities are returned in ``graph.metadata['equality_constraints']``.
    """
    O_a = np.array([0.0, 0.0, height_m])
    O_d = np.array([ground_len, 0.0, height_m])
    th1 = float(crank_angle0)
    u1 = np.array([math.cos(th1), 0.0, -math.sin(th1)])
    Bp = O_a + crank_len * u1
    # circle-circle intersection in xz-plane: |C - B| = coupler, |C - O_d| = rocker
    d_vec = O_d - Bp
    d = float(np.linalg.norm(d_vec))
    if d > coupler_len + rocker_len or d < abs(coupler_len - rocker_len):
        raise ValueError('4-bar geometry cannot close at the requested crank angle')
    a = (coupler_len ** 2 - rocker_len ** 2 + d ** 2) / (2.0 * d)
    hh = math.sqrt(max(coupler_len ** 2 - a * a, 0.0))
    e_d = d_vec / d
    perp = np.array([-e_d[2], 0.0, e_d[0]])  # rotate +90 deg in xz
    C1 = Bp + a * e_d + hh * perp
    C2 = Bp + a * e_d - hh * perp
    Cp = C1 if C1[2] >= C2[2] else C2
    th2 = _ang_xz(Cp - Bp)
    th3 = _ang_xz(Cp - O_d)

    bodies = [
        _ground_body('ground', (0.0, 0.0, 0.0)),
        _rod_body('crank', link_mass, crank_len, (*O_a, *_qy(th1))),
        _rod_body('coupler', link_mass, coupler_len, (*Bp, *_qy(th2))),
        _rod_body('rocker', link_mass, rocker_len, (*O_d, *_qy(th3))),
    ]
    actuators: list[ActuatorMeta] = []
    if actuated_crank:
        actuators.append(_act('crank_joint', 0))
    joints = [
        _rev('crank_joint', 0, 1, O_a, act=0 if actuated_crank else -1, kp=kp, kd=kd),
        _rev('coupler_joint', 1, 2, (crank_len, 0.0, 0.0)),
        _rev('rocker_joint', 0, 3, O_d),
    ]
    eqs = [
        EqualityConstraintSpec(
            kind='connect', body_a='coupler', body_b='rocker',
            anchor_a=(coupler_len, 0.0, 0.0), anchor_b=(rocker_len, 0.0, 0.0), name='fourbar_loop',
        )
    ]
    return RigidFlexGraph(
        name='fourbar_linkage',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        metadata={
            'archetype': 'fourbar_linkage',
            'default_joint_pos': {'crank_joint': th1, 'coupler_joint': th2 - th1, 'rocker_joint': th3},
            'equality_constraints': eqs,
            'link_lengths_m': (ground_len, crank_len, coupler_len, rocker_len),
        },
    )


def build_mimic_parallel_gripper_graph(
    *,
    palm_height_m: float = 0.5,
    finger_len: float = 0.09,
    finger_offset: float = 0.035,
    finger_mass_a: float = 0.06,
    finger_mass_b: float = 0.09,
    finger_limit: float = 0.7,
    wrist_kp: float = 8.0,
    wrist_kd: float = 0.3,
    finger_kp: float = 6.0,
    finger_kd: float = 0.08,
) -> RigidFlexGraph:
    """2-finger symmetric parallel gripper: actuated wrist (z) + actuated finger A + mimic finger B.

    ``finger_b = -1.0 * finger_a`` (URDF ``<mimic multiplier="-1"/>``) is enforced by a ``mimic``
    equality jointly with symmetric finger joint limits. Fingers carry asymmetric masses so the
    mimic coupling must transmit real torque.
    """
    p_palm = np.array([0.0, 0.0, palm_height_m])
    bodies = [
        _ground_body('mount', (0.0, 0.0, palm_height_m + 0.05)),
        RigidBodySpec(
            name='palm', mass_kg=0.4, inertia_diag=(4e-4, 4e-4, 6e-4),
            rest_pose_7d=(*p_palm, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            rayleigh_alpha=0.0,
        ),
    ]
    q_down = _quat_from_axis_angle_np((0.0, 1.0, 0.0), math.pi / 2.0)  # link +x -> world -z
    for nm, xo, m in (('finger_a', +finger_offset, finger_mass_a), ('finger_b', -finger_offset, finger_mass_b)):
        bodies.append(_rod_body(nm, m, finger_len, (p_palm[0] + xo, 0.0, p_palm[2], *q_down)))
    actuators = [_act('wrist_joint', 0), _act('finger_a_joint', 1, -finger_limit, finger_limit)]
    joints = [
        _rev('wrist_joint', 0, 1, (0.0, 0.0, -0.05), axis=(0.0, 0.0, 1.0), act=0, kp=wrist_kp, kd=wrist_kd, tau_max=5.0),
        JointEdgeSpec(
            name='finger_a_joint', body_a=1, body_b=2, joint_type='revolute',
            anchor_a=(finger_offset, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
            actuator_idx=1, kp=finger_kp, kd=finger_kd, tau_max=3.0, omega_max=0.0,
            limits=(-finger_limit, finger_limit), rel_pose_quat=tuple(float(v) for v in q_down),
        ),
        JointEdgeSpec(
            name='finger_b_joint', body_a=1, body_b=3, joint_type='revolute',
            anchor_a=(-finger_offset, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
            actuator_idx=-1, kp=0.0, kd=0.002, tau_max=0.0, omega_max=0.0,
            limits=(-finger_limit, finger_limit), rel_pose_quat=tuple(float(v) for v in q_down),
        ),
    ]
    eqs = [
        EqualityConstraintSpec(
            kind='mimic', joint_a='finger_a_joint', joint_b='finger_b_joint', multiplier=-1.0, offset=0.0,
            name='gripper_mimic',
        )
    ]
    return RigidFlexGraph(
        name='mimic_parallel_gripper',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        metadata={
            'archetype': 'mimic_parallel_gripper',
            'default_joint_pos': {'wrist_joint': 0.0, 'finger_a_joint': 0.0, 'finger_b_joint': 0.0},
            'equality_constraints': eqs,
        },
    )


def build_welded_dual_arm_graph(
    *,
    height_m: float = 0.8,
    base_sep: float = 0.30,
    link_len: float = 0.16,
    link_mass: float = 0.2,
) -> RigidFlexGraph:
    """Two planar 3R arms from a fixed base whose tips are rigidly ``weld``-ed (6-row closed chain)."""
    O1 = np.array([0.0, 0.0, height_m])
    O2 = np.array([base_sep, 0.0, height_m])
    tip = np.array([0.5 * base_sep, 0.0, height_m - 0.25])

    def _arm(origin: np.ndarray, bend_sign: float) -> list[tuple[np.ndarray, float]]:
        # 3 equal links (theta - b, theta, theta + b) reach |tip - origin| along theta
        dv = tip - origin
        L = float(np.linalg.norm(dv))
        c_b = min(max((L / link_len - 1.0) / 2.0, -1.0), 1.0)
        b = bend_sign * math.acos(c_b)
        th = _ang_xz(dv)
        p = origin.copy()
        pts: list[tuple[np.ndarray, float]] = []
        for ang in (th - b, th, th + b):
            pts.append((p.copy(), float(ang)))
            p = p + link_len * np.array([math.cos(ang), 0.0, -math.sin(ang)])
        return pts

    pts1 = _arm(O1, +1.0)
    pts2 = _arm(O2, -1.0)
    bodies = [_ground_body('base', (0.0, 0.0, 0.0))]
    joints: list[JointEdgeSpec] = []
    default_q: dict[str, float] = {}
    for arm, pts in (('l', pts1), ('r', pts2)):
        prev_body = 0
        prev_ang = 0.0
        for k, (pk, angk) in enumerate(pts):
            bid = len(bodies)
            bodies.append(_rod_body(f'{arm}{k}', link_mass, link_len, (*pk, *_qy(angk))))
            anc = (O1 if arm == 'l' else O2) if k == 0 else np.array([link_len, 0.0, 0.0])
            jn = f'{arm}{k}_joint'
            joints.append(_rev(jn, prev_body, bid, anc, kd=0.0))
            default_q[jn] = angk - prev_ang
            prev_body, prev_ang = bid, angk
    eqs = [
        EqualityConstraintSpec(
            kind='weld', body_a='l2', body_b='r2', anchor_a=(link_len, 0.0, 0.0), anchor_b=None,
            name='dual_arm_weld',
        )
    ]
    return RigidFlexGraph(
        name='welded_dual_arm',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=[],
        metadata={'archetype': 'welded_dual_arm', 'default_joint_pos': default_q, 'equality_constraints': eqs},
    )


def build_slider_crank_pushrod_graph(
    *,
    height_m: float = 0.5,
    crank_len: float = 0.06,
    rod_len: float = 0.18,
    crank_angle0: float = 0.4,
    slider_mass: float = 0.5,
    crank_kp: float = 40.0,
    crank_kd: float = 0.5,
) -> RigidFlexGraph:
    """Slider-crank: actuated crank + horizontal prismatic slider coupled by a ``distance`` pushrod."""
    O = np.array([0.0, 0.0, height_m])
    u = np.array([math.cos(crank_angle0), 0.0, -math.sin(crank_angle0)])
    pin = O + crank_len * u
    dz = pin[2] - height_m
    sx = pin[0] + math.sqrt(max(rod_len ** 2 - dz ** 2, 1e-12))
    bodies = [
        _ground_body('frame', (0.0, 0.0, 0.0)),
        _rod_body('crank', 0.2, crank_len, (*O, *_qy(crank_angle0))),
        RigidBodySpec(
            name='slider', mass_kg=float(slider_mass), inertia_diag=(1e-4, 1e-4, 1e-4),
            rest_pose_7d=(0.0, 0.0, height_m, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            rayleigh_alpha=0.0,
        ),
    ]
    joints = [
        _rev('crank_joint', 0, 1, O, act=0, kp=crank_kp, kd=crank_kd, tau_max=20.0),
        JointEdgeSpec(
            name='slider_joint', body_a=0, body_b=2, joint_type='prismatic',
            anchor_a=(0.0, 0.0, height_m), anchor_b=(0.0, 0.0, 0.0), axis_local=(1.0, 0.0, 0.0),
            actuator_idx=-1, kp=0.0, kd=0.05, tau_max=0.0, omega_max=0.0,
        ),
    ]
    eqs = [
        EqualityConstraintSpec(
            kind='distance', body_a='crank', body_b='slider', anchor_a=(crank_len, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0), distance=rod_len, name='pushrod',
        )
    ]
    return RigidFlexGraph(
        name='slider_crank_pushrod',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=[_act('crank_joint', 0, -1e3, 1e3)],
        metadata={
            'archetype': 'slider_crank_pushrod',
            'default_joint_pos': {'crank_joint': crank_angle0, 'slider_joint': float(sx)},
            'equality_constraints': eqs,
        },
    )
