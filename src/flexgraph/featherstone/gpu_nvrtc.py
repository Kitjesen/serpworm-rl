"""Ultra-Fast 1-Thread-Per-Env SoA NVRTC `sm_120` Hybrid Featherstone + Delassus PGS GPU Engine.

Compiles any ``ArticulationTree`` (pure articulated rigid trees like Unitree Go2 / Humanoid / URDF / MJCF,
OR hybrid rigid-flexible beam systems like ``quadruped_flex_spine``) + any ``ComposableSDFWorld`` into a
topology-specialized, disk-cached CUDA C++ kernel via ``serpworm.physics.rom_nvrtc.NvrtcModule``
(zero ``nvcc``, native Blackwell ``sm_120`` CUBIN execution, full ``torch.cuda.CUDAGraph`` compatibility).

Key architectural properties:
  * 1 thread = 1 robot (32 robots/warp, 100% ALU lane utilization) with 128-byte aligned SoA state
  * Compile-time topology tables in constant memory + zero-fill branching sparse L^T D L factorization
  * Fused 3-RHS zero-skip sparse Delassus solve + in-register 12x12 Delassus PGS fast path (n_c <= 4)
  * Implicit joint PD + speed-derated torque saturation + unilateral PGS joint limits (rock-solid at dt = 4-5 ms)
  * In-kernel Capsule-SDF & Sphere-SDF contact detection over any ``ComposableSDFWorld`` (reusing ``_SdfCodegen``)
  * Exact O(1)-register 6x6 Block-Thomas flexible-beam Schur projection ``J^T K_beam_schur J`` when ``tree.has_beams``
  * Fused multi-substep kernel (``step(targets, steps=4)`` runs all substeps in one launch, zero host sync)
  * Strict per-env ``failed_mask`` early-exit & state-freeze isolation
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
from typing import Any, Sequence

import torch

from flexgraph.featherstone.tree import (
    ArticulationTree,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_SPHERICAL,
    compile_articulation_tree,
    resolve_frictionloss_for_tree,
)
from flexgraph.gpu_nvrtc import _SdfCodegen, _load_common_cuh, _pack_sparse26
from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import quat_conj, quat_rotate, unit
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'FeatherstoneGpuSolver',
    'is_featherstone_gpu_available',
]

_MODULE_CACHE: dict[tuple[str, int], NvrtcModule] = {}
_NEXT_SOLVER_UID = itertools.count(1)


def is_featherstone_gpu_available() -> bool:
    """Return True when CUDA + bundled NVRTC runtime are available."""
    return bool(is_nvrtc_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _fmt_real_array(vals: Sequence[float], use_fp64: bool) -> str:
    if not vals:
        return 'R(0.0)'
    if use_fp64:
        return ', '.join(f'{float(v):.17e}' for v in vals)
    return ', '.join(f'{float(v):.9e}f' for v in vals)


def _fmt_int_array(vals: Sequence[int]) -> str:
    if not vals:
        return '0'
    return ', '.join(str(int(v)) for v in vals)


def _pack_spatial_inertia_10(mass: float, com: tuple[float, float, float], I_body: tuple[float, ...]) -> list[float]:
    """Pack rigid-body spatial inertia in [omega; v] convention into 10 scalars:
    [I00, I10, I11, I20, I21, I22, hx, hy, hz, m] where h = m * com and B = [h]_x, C = m * I3.
    """
    m = float(mass)
    cx, cy, cz = float(com[0]), float(com[1]), float(com[2])
    c2 = cx * cx + cy * cy + cz * cz
    I00 = float(I_body[0]) + m * (c2 - cx * cx)
    I01 = float(I_body[1]) - m * (cx * cy)
    I02 = float(I_body[2]) - m * (cx * cz)
    I10 = float(I_body[3]) - m * (cy * cx)
    I11 = float(I_body[4]) + m * (c2 - cy * cy)
    I12 = float(I_body[5]) - m * (cy * cz)
    I20 = float(I_body[6]) - m * (cz * cx)
    I21 = float(I_body[7]) - m * (cz * cy)
    I22 = float(I_body[8]) + m * (c2 - cz * cz)
    return [
        I00,
        0.5 * (I10 + I01),
        I11,
        0.5 * (I20 + I02),
        0.5 * (I21 + I12),
        I22,
        m * cx,
        m * cy,
        m * cz,
        m,
    ]


# ---------------------------------------------------------------------------
# Topology-Specialized CUDA C++ Source Generator
# ---------------------------------------------------------------------------
def _generate_featherstone_cuda_source(
    tree: ArticulationTree,
    *,
    use_fp64: bool,
    n_sites: int,
    n_joints_graph: int,
    n_mats: int,
    max_contacts: int,
    pgs_iters: int,
    erp: float,
    cfm: float,
    speculative_margin: float,
    max_baumgarte_vel: float,
    gravity: tuple[float, float, float],
    sdf_code: str,
    condim: int = 3,
    torsional_mu: float = 0.0,
    rolling_mu: float = 0.0,
    split_impulse: bool = False,
    frictionloss: Sequence[float] | None = None,
    solref: tuple[float, float] | None = None,
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0),
    noslip_iters: int = 0,
    noslip_tol: float = 1e-6,
    coupled_elliptic_cone: bool = False,
    warm_start_factor: float = 0.0,
    contact_solver: str = 'pgs',
    tgs_substeps: int = 4,
    has_mat_props: bool = False,
    golden_iters: int = 0,
) -> str:
    nb = tree.n_bodies
    nq = tree.n_q
    nv = tree.n_v
    nact = tree.n_act
    nfeet = tree.n_feet
    ncol = tree.n_colliders
    nbeams = tree.n_beams
    nint = tree.n_beam_int_nodes
    D = tree.n_graph_nodes
    nnz_l = tree.nnz_ltdl
    max_lim = max(sum(1 for flg in tree.has_limits if flg), 1)
    has_beams = nbeams > 0
    fl_vec = [max(float(v), 0.0) for v in (frictionloss if frictionloss is not None else tree.frictionloss)]
    if len(fl_vec) != nv:
        fl_vec = [0.0] * nv
    n_fric_raw = sum(
        1 for b in range(nb) if tree.n_v_body[b] in (1, 3) for d in range(tree.n_v_body[b]) if fl_vec[tree.v_offset[b] + d] > 0.0
    )
    has_fricloss = n_fric_raw > 0
    n_fric = max(n_fric_raw, 1)
    cd = int(condim)

    # Identify internal bodies (bodies that are parents of at least one child) so CRBA skips ws_Ic for leaves
    has_child = [0] * nb
    for b in range(nb):
        p = tree.parent[b]
        if p >= 0:
            has_child[p] = 1
    int_body_idx = [-1] * nb
    n_internal = 0
    for b in range(nb):
        if has_child[b]:
            int_body_idx[b] = n_internal
            n_internal += 1

    # Detect identity X_T_quat for fast Rodrigues FK
    xt_is_id = [
        1
        if (abs(q[0]) < 1e-12 and abs(q[1]) < 1e-12 and abs(q[2]) < 1e-12 and abs(abs(q[3]) - 1.0) < 1e-12)
        else 0
        for q in tree.X_T_quat
    ]

    # Dense (nv x nv) lookup table into compact L_vals [0..nnz_l-1] (-1 if absent)
    lut = [-1] * (nv * nv)
    for idx, (k, i) in enumerate(tree.ltdl_pairs):
        lut[k * nv + i] = idx
        lut[i * nv + k] = idx

    # Pack static body spatial inertias (10 compact rigid-body scalars per body: I6, h3, m)
    i_sp_flat: list[float] = []
    for b in range(nb):
        i_sp_flat.extend(_pack_spatial_inertia_10(tree.mass[b], tree.com[b], tree.I_body[b]))

    xt_pos_flat = [v for p in tree.X_T_pos for v in p]
    xt_quat_flat = [v for q in tree.X_T_quat for v in q]
    anc_b_flat = [v for a in tree.anchor_b for v in a]
    axis_flat = [v for a in tree.axis_local for v in a]

    foot_rank = {cid: fi for fi, cid in enumerate(tree.foot_collider_ids)}
    col_body = [c.body_id for c in tree.colliders]
    col_foot = [foot_rank.get(cid, -1) for cid in range(ncol)]
    col_site = [c.site_idx for c in tree.colliders]
    col_sph = [1 if c.is_sphere else 0 for c in tree.colliders]
    col_pa = [v for c in tree.colliders for v in c.p_a]
    col_pb = [v for c in tree.colliders for v in c.p_b]
    col_mid = [0.5 * (c.p_a[k] + c.p_b[k]) for c in tree.colliders for k in range(3)]
    col_rad = [c.radius_m for c in tree.colliders]
    col_len = [c.length for c in tree.colliders]
    col_mu = [c.mu for c in tree.colliders]
    col_rest = [c.restitution for c in tree.colliders]

    body_of_act = tree.body_of_act if nact > 0 else [0]
    q_of_act = tree.q_idx_of_act if nact > 0 else [0]
    v_of_act = tree.v_idx_of_act if nact > 0 else [0]
    act_def = tree.act_default if nact > 0 else [0.0]

    has_anchor_b = any(abs(v) > 1e-12 for v in anc_b_flat)
    has_prismatic = any(jt == JOINT_PRISMATIC for jt in tree.joint_type)
    has_fixed_child = any(jt == JOINT_FIXED for jt in tree.joint_type)
    has_spherical = any(jt == JOINT_SPHERICAL for jt in tree.joint_type)

    # Ancestor-chain sparse DoF column indices per body (J is strictly zero outside ancestor DoFs)
    anc_start: list[int] = []
    anc_cnt: list[int] = []
    anc_dofs: list[int] = []
    for b in range(nb):
        dofs_b: list[int] = []
        for anc_b in reversed(tree.body_ancestors[b]):
            vo_b = tree.v_offset[anc_b]
            for d in range(tree.n_v_body[anc_b]):
                dofs_b.append(vo_b + d)
        dofs_b.sort()
        anc_start.append(len(anc_dofs))
        anc_cnt.append(len(dofs_b))
        anc_dofs.extend(dofs_b)
    n_anc_dofs = max(len(anc_dofs), 1)
    if not anc_dofs:
        anc_dofs = [0]

    cs_mode = 0 if contact_solver == 'pgs' else (1 if contact_solver == 'tgs' else 2)
    sr0 = float(solref[0]) if solref is not None else 0.02
    sr1 = float(solref[1]) if solref is not None else 1.0
    si0, si1, si2, si3, si4 = (float(v) for v in solimp)

    src = f"""
#define FG_USE_FP64 {1 if use_fp64 else 0}
#define FS_BLOCK_THREADS 32
#define FS_NB {nb}
#define FS_N_INTERNAL {max(n_internal, 1)}
#define FS_D {D}
#define FS_NQ {max(nq, 1)}
#define FS_NV {max(nv, 1)}
#define FS_NQ_RAW {nq}
#define FS_NV_RAW {nv}
#define FS_NACT {nact}
#define FS_NACT_ALLOC {max(nact, 1)}
#define FS_NFEET {nfeet}
#define FS_NFEET_ALLOC {max(nfeet, 1)}
#define FS_NCOL {ncol}
#define FS_NSITES {n_sites}
#define FS_NSITES_ALLOC {max(n_sites, 1)}
#define FS_NJNT_GRAPH {n_joints_graph}
#define FS_NMATS {max(n_mats, 1)}
#define FS_NBEAMS {nbeams}
#define FS_NINT {nint}
#define FS_HAS_BEAMS {1 if has_beams else 0}
#define FS_HAS_ANCHOR_B {1 if has_anchor_b else 0}
#define FS_HAS_PRISMATIC {1 if has_prismatic else 0}
#define FS_HAS_FIXED {1 if has_fixed_child else 0}
#define FS_HAS_SPHERICAL {1 if has_spherical else 0}
#define FS_NNZ_L {max(nnz_l, 1)}
#define FS_NNZ_L_RAW {nnz_l}
#define FS_N_ANC_DOFS {n_anc_dofs}
#define FS_MAX_C {max(max_contacts, 1)}
#define FS_FAST_C 4
#define FS_MAX_LIM {max_lim}
#define FS_PGS_ITERS {pgs_iters}
#define FS_CONDIM {cd}
#define FS_TORSIONAL_MU R({float(torsional_mu)!r})
#define FS_ROLLING_MU R({float(rolling_mu)!r})
#define FS_SPLIT_IMPULSE {1 if split_impulse else 0}
#define FS_HAS_FRICLOSS {1 if has_fricloss else 0}
#define FS_N_FRIC_RAW {n_fric_raw}
#define FS_N_FRIC {n_fric}
#define FS_USE_SOLREF {1 if solref is not None else 0}
#define FS_SOLREF_0 R({sr0!r})
#define FS_SOLREF_1 R({sr1!r})
#define FS_SOLIMP_DMIN R({si0!r})
#define FS_SOLIMP_DMAX R({si1!r})
#define FS_SOLIMP_WIDTH R({si2!r})
#define FS_SOLIMP_MID R({si3!r})
#define FS_SOLIMP_POW R({si4!r})
#define FS_NOSLIP_ITERS {max(int(noslip_iters), 0)}
#define FS_NOSLIP_TOL R({float(noslip_tol)!r})
#define FS_ELLIPTIC_CONE {1 if coupled_elliptic_cone else 0}
#define FS_WARM_ENABLED {1 if float(warm_start_factor) > 0.0 else 0}
#define FS_WARM_FACTOR R({float(warm_start_factor)!r})
#define FS_SOLVER_PGS 0
#define FS_SOLVER_TGS 1
#define FS_SOLVER_NEWTON 2
#define FS_CONTACT_SOLVER {cs_mode}
#define FS_TGS_SUBSTEPS {max(int(tgs_substeps), 1)}
#define FS_HAS_MAT_PROPS {1 if has_mat_props else 0}
#define FS_GOLDEN_ITERS {max(int(golden_iters), 0)}
#define FS_J_FREE {JOINT_FREE}
#define FS_J_FIXED {JOINT_FIXED}
#define FS_J_REV {JOINT_REVOLUTE}
#define FS_J_PRIS {JOINT_PRISMATIC}
#define FS_J_SPH {JOINT_SPHERICAL}
""" + _load_common_cuh() + f"""

#if FG_USE_FP64
__device__ __forceinline__ void r_sincos(double x, double* s, double* c) {{ sincos(x, s, c); }}
__device__ __forceinline__ double r_floor(double x) {{ return floor(x); }}
#else
__device__ __forceinline__ void r_sincos(float x, float* s, float* c) {{ sincosf(x, s, c); }}
__device__ __forceinline__ float r_floor(float x) {{ return floorf(x); }}
#endif

{sdf_code}

// Compile-time constant topology tables (broadcast in 1 cycle from constant cache)
__device__ static const int FS_PARENT[FS_NB] = {{{_fmt_int_array(tree.parent)}}};
__device__ static const int FS_JTYPE[FS_NB] = {{{_fmt_int_array(tree.joint_type)}}};
__device__ static const int FS_Q_OFF[FS_NB] = {{{_fmt_int_array(tree.q_offset)}}};
__device__ static const int FS_V_OFF[FS_NB] = {{{_fmt_int_array(tree.v_offset)}}};
__device__ static const int FS_NV_BODY[FS_NB] = {{{_fmt_int_array(tree.n_v_body)}}};
__device__ static const int FS_TREE_TO_GRAPH[FS_NB] = {{{_fmt_int_array(tree.tree_to_graph_body)}}};
__device__ static const int FS_ACT_OF_BODY[FS_NB] = {{{_fmt_int_array(tree.act_idx_of_body)}}};
__device__ static const int FS_JNT_OF_BODY[FS_NB] = {{{_fmt_int_array(tree.joint_idx_of_body)}}};
__device__ static const int FS_HAS_LIM[FS_NB] = {{{_fmt_int_array([1 if x else 0 for x in tree.has_limits])}}};
__device__ static const int FS_INT_IDX[FS_NB] = {{{_fmt_int_array(int_body_idx)}}};
__device__ static const int FS_XT_IS_ID[FS_NB] = {{{_fmt_int_array(xt_is_id)}}};

__device__ static const int FS_BODY_OF_ACT[FS_NACT_ALLOC] = {{{_fmt_int_array(body_of_act)}}};
__device__ static const int FS_Q_OF_ACT[FS_NACT_ALLOC] = {{{_fmt_int_array(q_of_act)}}};
__device__ static const int FS_V_OF_ACT[FS_NACT_ALLOC] = {{{_fmt_int_array(v_of_act)}}};

__device__ static const real_t FS_XT_POS[FS_NB * 3] = {{{_fmt_real_array(xt_pos_flat, use_fp64)}}};
__device__ static const real_t FS_XT_QUAT[FS_NB * 4] = {{{_fmt_real_array(xt_quat_flat, use_fp64)}}};
__device__ static const real_t FS_ANCHOR_B[FS_NB * 3] = {{{_fmt_real_array(anc_b_flat, use_fp64)}}};
__device__ static const real_t FS_AXIS[FS_NB * 3] = {{{_fmt_real_array(axis_flat, use_fp64)}}};
__device__ static const real_t FS_I_SPATIAL[FS_NB * 10] = {{{_fmt_real_array(i_sp_flat, use_fp64)}}};
__device__ static const real_t FS_KP[FS_NB] = {{{_fmt_real_array(tree.kp, use_fp64)}}};
__device__ static const real_t FS_KD[FS_NB] = {{{_fmt_real_array(tree.kd, use_fp64)}}};
__device__ static const real_t FS_TAU_MAX[FS_NB] = {{{_fmt_real_array(tree.tau_max, use_fp64)}}};
__device__ static const real_t FS_OMEGA_MAX[FS_NB] = {{{_fmt_real_array(tree.omega_max, use_fp64)}}};
__device__ static const real_t FS_Q_MIN[FS_NB] = {{{_fmt_real_array(tree.q_min, use_fp64)}}};
__device__ static const real_t FS_Q_MAX[FS_NB] = {{{_fmt_real_array(tree.q_max, use_fp64)}}};
__device__ static const real_t FS_Q_DEFAULT[FS_NQ] = {{{_fmt_real_array(tree.q_default, use_fp64)}}};
__device__ static const real_t FS_ACT_DEFAULT[FS_NACT_ALLOC] = {{{_fmt_real_array(act_def, use_fp64)}}};
__device__ static const real_t FS_ARMATURE[FS_NV] = {{{_fmt_real_array(tree.armature, use_fp64)}}};
__device__ static const real_t FS_FRICLOSS[FS_NV] = {{{_fmt_real_array(fl_vec, use_fp64)}}};
__device__ static const real_t FS_GRAV[3] = {{{_fmt_real_array(gravity, use_fp64)}}};

__device__ static const int FS_LTDL_ROW_PTR[FS_NV + 1] = {{{_fmt_int_array(tree.ltdl_row_ptr)}}};
__device__ static const int FS_LTDL_COL_IDX[FS_NNZ_L] = {{{_fmt_int_array(tree.ltdl_col_idx)}}};
__device__ static const int16_t FS_LTDL_LUT[FS_NV * FS_NV] = {{{_fmt_int_array(lut)}}};
__device__ static const int FS_BODY_ANC_START[FS_NB] = {{{_fmt_int_array(anc_start)}}};
__device__ static const int FS_BODY_ANC_CNT[FS_NB] = {{{_fmt_int_array(anc_cnt)}}};
__device__ static const int FS_BODY_ANC_DOFS[FS_N_ANC_DOFS] = {{{_fmt_int_array(anc_dofs)}}};

#if FS_NCOL > 0
__device__ static const int FS_COL_BODY[FS_NCOL] = {{{_fmt_int_array(col_body)}}};
__device__ static const int FS_COL_FOOT[FS_NCOL] = {{{_fmt_int_array(col_foot)}}};
__device__ static const int FS_COL_SITE[FS_NCOL] = {{{_fmt_int_array(col_site)}}};
__device__ static const int FS_COL_SPH[FS_NCOL] = {{{_fmt_int_array(col_sph)}}};
__device__ static const real_t FS_COL_PA[FS_NCOL * 3] = {{{_fmt_real_array(col_pa, use_fp64)}}};
__device__ static const real_t FS_COL_PB[FS_NCOL * 3] = {{{_fmt_real_array(col_pb, use_fp64)}}};
__device__ static const real_t FS_COL_MID[FS_NCOL * 3] = {{{_fmt_real_array(col_mid, use_fp64)}}};
__device__ static const real_t FS_COL_RAD[FS_NCOL] = {{{_fmt_real_array(col_rad, use_fp64)}}};
__device__ static const real_t FS_COL_LEN[FS_NCOL] = {{{_fmt_real_array(col_len, use_fp64)}}};
__device__ static const real_t FS_COL_MU[FS_NCOL] = {{{_fmt_real_array(col_mu, use_fp64)}}};
__device__ static const real_t FS_COL_REST[FS_NCOL] = {{{_fmt_real_array(col_rest, use_fp64)}}};
#endif

// ---------------------------------------------------------------------------
// Compact Plucker Spatial Vector & Symmetric 6x6 Inertia Primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fs_mat3_mul_vec(const real_t R_m[9], const real_t v[3], real_t out[3]) {{
    real_t x = R_m[0]*v[0] + R_m[1]*v[1] + R_m[2]*v[2];
    real_t y = R_m[3]*v[0] + R_m[4]*v[1] + R_m[5]*v[2];
    real_t z = R_m[6]*v[0] + R_m[7]*v[1] + R_m[8]*v[2];
    out[0] = x; out[1] = y; out[2] = z;
}}

__device__ __forceinline__ void fs_mat3_T_mul_vec(const real_t R_m[9], const real_t v[3], real_t out[3]) {{
    real_t x = R_m[0]*v[0] + R_m[3]*v[1] + R_m[6]*v[2];
    real_t y = R_m[1]*v[0] + R_m[4]*v[1] + R_m[7]*v[2];
    real_t z = R_m[2]*v[0] + R_m[5]*v[1] + R_m[8]*v[2];
    out[0] = x; out[1] = y; out[2] = z;
}}

__device__ __forceinline__ void fs_mat3_mul(const real_t A[9], const real_t B[9], real_t C[9]) {{
    #pragma unroll
    for (int r = 0; r < 3; ++r) {{
        real_t a0 = A[r*3+0], a1 = A[r*3+1], a2 = A[r*3+2];
        C[r*3+0] = a0*B[0] + a1*B[3] + a2*B[6];
        C[r*3+1] = a0*B[1] + a1*B[4] + a2*B[7];
        C[r*3+2] = a0*B[2] + a1*B[5] + a2*B[8];
    }}
}}

__device__ __forceinline__ void fs_plucker_motion(
    const real_t E[9], const real_t r[3], const real_t vp[6], real_t out[6]
) {{
    real_t wxr[3];
    cross3(vp, r, wxr);
    real_t u_shift[3] = {{vp[3] + wxr[0], vp[4] + wxr[1], vp[5] + wxr[2]}};
    fs_mat3_mul_vec(E, vp, out);
    fs_mat3_mul_vec(E, u_shift, out + 3);
}}

__device__ __forceinline__ void fs_plucker_force(
    const real_t E[9], const real_t r[3], const real_t fi[6], real_t out[6]
) {{
    real_t lin_p[3], tau_rot[3], rxf[3];
    fs_mat3_T_mul_vec(E, fi + 3, lin_p);
    fs_mat3_T_mul_vec(E, fi, tau_rot);
    cross3(r, lin_p, rxf);
    out[0] = tau_rot[0] + rxf[0];
    out[1] = tau_rot[1] + rxf[1];
    out[2] = tau_rot[2] + rxf[2];
    out[3] = lin_p[0];
    out[4] = lin_p[1];
    out[5] = lin_p[2];
}}

__device__ __forceinline__ void fs_spatial_cross_m(const real_t v1[6], const real_t v2[6], real_t out[6]) {{
    real_t c0[3], c1[3], c2[3];
    cross3(v1, v2, c0);
    cross3(v1, v2 + 3, c1);
    cross3(v1 + 3, v2, c2);
    out[0] = c0[0]; out[1] = c0[1]; out[2] = c0[2];
    out[3] = c1[0] + c2[0]; out[4] = c1[1] + c2[1]; out[5] = c1[2] + c2[2];
}}

__device__ __forceinline__ void fs_spatial_cross_f(const real_t v[6], const real_t f[6], real_t out[6]) {{
    real_t c0[3], c1[3], c2[3];
    cross3(v, f, c0);
    cross3(v + 3, f + 3, c1);
    cross3(v, f + 3, c2);
    out[0] = c0[0] + c1[0]; out[1] = c0[1] + c1[1]; out[2] = c0[2] + c1[2];
    out[3] = c2[0]; out[4] = c2[1]; out[5] = c2[2];
}}

// Compact 10-scalar rigid-body spatial inertia: [I00, I10, I11, I20, I21, I22, hx, hy, hz, m]
__device__ __forceinline__ void fs_rb10_mul_vec(const real_t s10[10], const real_t v[6], real_t out[6]) {{
    real_t w0 = v[0], w1 = v[1], w2 = v[2];
    real_t v0 = v[3], v1 = v[4], v2 = v[5];
    real_t hx = s10[6], hy = s10[7], hz = s10[8], m = s10[9];
    out[0] = s10[0]*w0 + s10[1]*w1 + s10[3]*w2 + (hy*v2 - hz*v1);
    out[1] = s10[1]*w0 + s10[2]*w1 + s10[4]*w2 + (hz*v0 - hx*v2);
    out[2] = s10[3]*w0 + s10[4]*w1 + s10[5]*w2 + (hx*v1 - hy*v0);
    out[3] = m*v0 + (w1*hz - w2*hy);
    out[4] = m*v1 + (w2*hx - w0*hz);
    out[5] = m*v2 + (w0*hy - w1*hx);
}}

// Compute X^* I X directly in compact 10-scalar rigid-body form (~60 FMAs vs ~270 FMAs!)
__device__ __forceinline__ void fs_plucker_inertia_accum(
    const real_t E[9], const real_t r[3], const real_t I10[10], real_t dst10[10]
) {{
    real_t a00 = I10[0], a10 = I10[1], a11 = I10[2], a20 = I10[3], a21 = I10[4], a22 = I10[5];
    real_t h[3] = {{I10[6], I10[7], I10[8]}};
    real_t m = I10[9];

    // hp = E^T * h
    real_t hp[3];
    fs_mat3_T_mul_vec(E, h, hp);

    // T = E^T * A (3x3)
    real_t t00 = E[0]*a00 + E[3]*a10 + E[6]*a20;
    real_t t01 = E[0]*a10 + E[3]*a11 + E[6]*a21;
    real_t t02 = E[0]*a20 + E[3]*a21 + E[6]*a22;
    real_t t10 = E[1]*a00 + E[4]*a10 + E[7]*a20;
    real_t t11 = E[1]*a10 + E[4]*a11 + E[7]*a21;
    real_t t12 = E[1]*a20 + E[4]*a21 + E[7]*a22;
    real_t t20 = E[2]*a00 + E[5]*a10 + E[8]*a20;
    real_t t21 = E[2]*a10 + E[5]*a11 + E[8]*a21;
    real_t t22 = E[2]*a20 + E[5]*a21 + E[8]*a22;

    // Ap = T * E (only 6 lower-triangular entries needed)
    real_t ap00 = t00*E[0] + t01*E[3] + t02*E[6];
    real_t ap10 = t10*E[0] + t11*E[3] + t12*E[6];
    real_t ap11 = t10*E[1] + t11*E[4] + t12*E[7];
    real_t ap20 = t20*E[0] + t21*E[3] + t22*E[6];
    real_t ap21 = t20*E[1] + t21*E[4] + t22*E[7];
    real_t ap22 = t20*E[2] + t21*E[5] + t22*E[8];

    // Parallel-axis shift: (2 r.hp + m r.r) I - (hp r^T + r hp^T + m r r^T)
    real_t rx = r[0], ry = r[1], rz = r[2];
    real_t rh = rx*hp[0] + ry*hp[1] + rz*hp[2];
    real_t rr = rx*rx + ry*ry + rz*rz;
    real_t d_add = R(2.0)*rh + m*rr;

    dst10[0] += ap00 + d_add - R(2.0)*hp[0]*rx - m*rx*rx;
    dst10[1] += ap10 - (hp[1]*rx + ry*hp[0] + m*ry*rx);
    dst10[2] += ap11 + d_add - R(2.0)*hp[1]*ry - m*ry*ry;
    dst10[3] += ap20 - (hp[2]*rx + rz*hp[0] + m*rz*rx);
    dst10[4] += ap21 - (hp[2]*ry + rz*hp[1] + m*rz*ry);
    dst10[5] += ap22 + d_add - R(2.0)*hp[2]*rz - m*rz*rz;
    dst10[6] += hp[0] + m*rx;
    dst10[7] += hp[1] + m*ry;
    dst10[8] += hp[2] + m*rz;
    dst10[9] += m;
}}

// Contiguous POD FK frame buffer (eliminates sm_120 NVRTC local-memory stack-slot aliasing of q_w / R_w!)
struct FsFkBuf {{
    real_t p_w[FS_NB * 3];
    real_t q_w[FS_NB * 4];
    real_t R_w[FS_NB * 9];
    real_t E_rel[FS_NB * 9];
    real_t r_rel[FS_NB * 3];
    real_t v_b[FS_NB * 6];
}};

// ---------------------------------------------------------------------------
// Core Featherstone Device Routines (Fully Inlined, Zero ABI Stack Spills)
// ---------------------------------------------------------------------------
template <bool NEED_QUAT>
__device__ __forceinline__ void fs_fk(
    const real_t q[FS_NQ],
    const real_t qd[FS_NV],
    real_t p_w[FS_NB * 3],
    real_t q_w[FS_NB * 4],
    real_t R_w[FS_NB * 9],
    real_t E_rel[FS_NB * 9],
    real_t r_rel[FS_NB * 3],
    real_t v_b[FS_NB * 6]
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        int jt = FS_JTYPE[b];
        int par = FS_PARENT[b];
        int qo = FS_Q_OFF[b];
        int vo = FS_V_OFF[b];
        real_t* pb = p_w + b * 3;
        real_t* Rb = R_w + b * 9;
        real_t* Eb = E_rel + b * 9;
        real_t* rb = r_rel + b * 3;
        real_t* vb = v_b + b * 6;

        if (jt == FS_J_FREE) {{
            pb[0] = q[qo + 0]; pb[1] = q[qo + 1]; pb[2] = q[qo + 2];
            real_t qraw[4] = {{q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]}};
            real_t qb_loc[4];
            unit4(qraw, qb_loc);
            if (NEED_QUAT) {{
                real_t* qb = q_w + b * 4;
                qb[0] = qb_loc[0]; qb[1] = qb_loc[1]; qb[2] = qb_loc[2]; qb[3] = qb_loc[3];
            }}
            qto_mat(qb_loc, Rb);
            #pragma unroll
            for (int c = 0; c < 6; ++c) vb[c] = qd[vo + c];
            #pragma unroll
            for (int k = 0; k < 9; ++k) Eb[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rb[0] = R(0.0); rb[1] = R(0.0); rb[2] = R(0.0);
        }} else if (par < 0) {{
            pb[0] = FS_XT_POS[b*3+0]; pb[1] = FS_XT_POS[b*3+1]; pb[2] = FS_XT_POS[b*3+2];
            const real_t* qt = FS_XT_QUAT + b * 4;
            if (NEED_QUAT) {{
                real_t* qb = q_w + b * 4;
                qb[0] = qt[0]; qb[1] = qt[1]; qb[2] = qt[2]; qb[3] = qt[3];
            }}
            qto_mat(qt, Rb);
            #pragma unroll
            for (int c = 0; c < 6; ++c) vb[c] = R(0.0);
            #pragma unroll
            for (int k = 0; k < 9; ++k) Eb[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rb[0] = R(0.0); rb[1] = R(0.0); rb[2] = R(0.0);
        }} else {{
            const real_t* qt = FS_XT_QUAT + b * 4;
            const real_t* rt = FS_XT_POS + b * 3;
            const real_t* ax = FS_AXIS + b * 3;
            real_t R_rel[9];
            real_t q_rel[4];

            if (jt == FS_J_REV && FS_XT_IS_ID[b] != 0) {{
                real_t ang = q[qo];
                if (NEED_QUAT) {{
                    real_t s2, c2;
                    r_sincos(R(0.5) * ang, &s2, &c2);
                    q_rel[0] = ax[0]*s2; q_rel[1] = ax[1]*s2; q_rel[2] = ax[2]*s2; q_rel[3] = c2;
                    qto_mat(q_rel, R_rel);
                }} else {{
                    real_t s, c;
                    r_sincos(ang, &s, &c);
                    real_t oc = R(1.0) - c;
                    R_rel[0] = c + oc*ax[0]*ax[0];         R_rel[1] = oc*ax[0]*ax[1] - s*ax[2]; R_rel[2] = oc*ax[0]*ax[2] + s*ax[1];
                    R_rel[3] = oc*ax[1]*ax[0] + s*ax[2];   R_rel[4] = c + oc*ax[1]*ax[1];       R_rel[5] = oc*ax[1]*ax[2] - s*ax[0];
                    R_rel[6] = oc*ax[2]*ax[0] - s*ax[1];   R_rel[7] = oc*ax[2]*ax[1] + s*ax[0]; R_rel[8] = c + oc*ax[2]*ax[2];
                }}
                rb[0] = rt[0]; rb[1] = rt[1]; rb[2] = rt[2];
            }} else if (jt == FS_J_REV) {{
                real_t s2, c2;
                r_sincos(R(0.5) * q[qo], &s2, &c2);
                real_t qj[4] = {{ax[0]*s2, ax[1]*s2, ax[2]*s2, c2}};
                real_t qr_raw[4];
                qmul(qt, qj, qr_raw);
                unit4(qr_raw, q_rel);
                qto_mat(q_rel, R_rel);
                rb[0] = rt[0]; rb[1] = rt[1]; rb[2] = rt[2];
            }} else if (jt == FS_J_FIXED) {{
                q_rel[0] = qt[0]; q_rel[1] = qt[1]; q_rel[2] = qt[2]; q_rel[3] = qt[3];
                qto_mat(q_rel, R_rel);
                rb[0] = rt[0]; rb[1] = rt[1]; rb[2] = rt[2];
#if FS_HAS_SPHERICAL
            }} else if (jt == FS_J_SPH) {{
                real_t qj_raw[4] = {{q[qo+0], q[qo+1], q[qo+2], q[qo+3]}};
                real_t qj[4], qr_raw[4];
                unit4(qj_raw, qj);
                qmul(qt, qj, qr_raw);
                unit4(qr_raw, q_rel);
                qto_mat(q_rel, R_rel);
                rb[0] = rt[0]; rb[1] = rt[1]; rb[2] = rt[2];
#endif
            }} else {{
                q_rel[0] = qt[0]; q_rel[1] = qt[1]; q_rel[2] = qt[2]; q_rel[3] = qt[3];
                qto_mat(q_rel, R_rel);
                real_t ax_p[3];
                qrot(qt, ax, ax_p);
                real_t disp = q[qo];
                rb[0] = rt[0] + disp * ax_p[0];
                rb[1] = rt[1] + disp * ax_p[1];
                rb[2] = rt[2] + disp * ax_p[2];
            }}

            #pragma unroll
            for (int r = 0; r < 3; ++r) {{
                #pragma unroll
                for (int c = 0; c < 3; ++c) Eb[r*3+c] = R_rel[c*3+r];
            }}
            const real_t* Rp = R_w + par * 9;
            const real_t* pp = p_w + par * 3;
            real_t r_w[3];
            fs_mat3_mul_vec(Rp, rb, r_w);
            pb[0] = pp[0] + r_w[0]; pb[1] = pp[1] + r_w[1]; pb[2] = pp[2] + r_w[2];

            if (NEED_QUAT) {{
                real_t qw_raw[4];
                qmul(q_w + par * 4, q_rel, qw_raw);
                unit4(qw_raw, q_w + b * 4);
                qto_mat(q_w + b * 4, Rb);
            }} else {{
                fs_mat3_mul(Rp, R_rel, Rb);
            }}

            fs_plucker_motion(Eb, rb, v_b + par * 6, vb);
            if (jt == FS_J_REV) {{
                real_t qdk = qd[vo];
                vb[0] += ax[0] * qdk; vb[1] += ax[1] * qdk; vb[2] += ax[2] * qdk;
            }}
#if FS_HAS_PRISMATIC
            else if (jt == FS_J_PRIS) {{
                real_t qdk = qd[vo];
                vb[3] += ax[0] * qdk; vb[4] += ax[1] * qdk; vb[5] += ax[2] * qdk;
            }}
#endif
#if FS_HAS_SPHERICAL
            else if (jt == FS_J_SPH) {{
                vb[0] += qd[vo+0]; vb[1] += qd[vo+1]; vb[2] += qd[vo+2];
            }}
#endif
        }}
    }}
}}

__device__ __forceinline__ void fs_rnea(
    const real_t qd[FS_NV],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    const real_t v_b[FS_NB * 6],
    real_t mass_scale,
    real_t c_bias[FS_NV]
) {{
    real_t a_b[FS_NB * 6];
    real_t f_b[FS_NB * 6];

    for (int b = 0; b < FS_NB; ++b) {{
        int jt = FS_JTYPE[b];
        int par = FS_PARENT[b];
        int vo = FS_V_OFF[b];
        real_t* ab = a_b + b * 6;
        const real_t* vb = v_b + b * 6;
        if (par < 0) {{
            real_t g_loc[3];
            fs_mat3_T_mul_vec(R_w + b * 9, FS_GRAV, g_loc);
            ab[0] = R(0.0); ab[1] = R(0.0); ab[2] = R(0.0);
            ab[3] = -g_loc[0]; ab[4] = -g_loc[1]; ab[5] = -g_loc[2];
        }} else {{
            fs_plucker_motion(E_rel + b * 9, r_rel + b * 3, a_b + par * 6, ab);
            if (jt == FS_J_REV || jt == FS_J_PRIS) {{
                const real_t* ax = FS_AXIS + b * 3;
                real_t qdk = qd[vo];
                real_t s_qd[6] = {{
                    (jt == FS_J_REV) ? ax[0] * qdk : R(0.0),
                    (jt == FS_J_REV) ? ax[1] * qdk : R(0.0),
                    (jt == FS_J_REV) ? ax[2] * qdk : R(0.0),
                    (jt == FS_J_PRIS) ? ax[0] * qdk : R(0.0),
                    (jt == FS_J_PRIS) ? ax[1] * qdk : R(0.0),
                    (jt == FS_J_PRIS) ? ax[2] * qdk : R(0.0),
                }};
                real_t vxs[6];
                fs_spatial_cross_m(vb, s_qd, vxs);
                #pragma unroll
                for (int c = 0; c < 6; ++c) ab[c] += vxs[c];
            }}
#if FS_HAS_SPHERICAL
            else if (jt == FS_J_SPH) {{
                real_t s_qd[6] = {{qd[vo+0], qd[vo+1], qd[vo+2], R(0.0), R(0.0), R(0.0)}};
                real_t vxs[6];
                fs_spatial_cross_m(vb, s_qd, vxs);
                #pragma unroll
                for (int c = 0; c < 6; ++c) ab[c] += vxs[c];
            }}
#endif
        }}
        real_t Ia[6], Iv[6], vxIv[6];
        fs_rb10_mul_vec(FS_I_SPATIAL + b * 10, ab, Ia);
        fs_rb10_mul_vec(FS_I_SPATIAL + b * 10, vb, Iv);
        fs_spatial_cross_f(vb, Iv, vxIv);
        real_t* fb = f_b + b * 6;
        #pragma unroll
        for (int c = 0; c < 6; ++c) fb[c] = mass_scale * (Ia[c] + vxIv[c]);
    }}

    for (int b = FS_NB - 1; b >= 0; --b) {{
        int jt = FS_JTYPE[b];
        int vo = FS_V_OFF[b];
        const real_t* fb = f_b + b * 6;
        if (jt == FS_J_FREE) {{
            #pragma unroll
            for (int c = 0; c < 6; ++c) c_bias[vo + c] = fb[c];
#if FS_HAS_SPHERICAL
        }} else if (jt == FS_J_SPH) {{
            c_bias[vo + 0] = fb[0]; c_bias[vo + 1] = fb[1]; c_bias[vo + 2] = fb[2];
#endif
        }} else if (jt == FS_J_REV) {{
            const real_t* ax = FS_AXIS + b * 3;
            c_bias[vo] = ax[0]*fb[0] + ax[1]*fb[1] + ax[2]*fb[2];
        }}
#if FS_HAS_PRISMATIC
        else if (jt == FS_J_PRIS) {{
            const real_t* ax = FS_AXIS + b * 3;
            c_bias[vo] = ax[0]*fb[3] + ax[1]*fb[4] + ax[2]*fb[5];
        }}
#endif
        int par = FS_PARENT[b];
        if (par >= 0) {{
            real_t fp[6];
            fs_plucker_force(E_rel + b * 9, r_rel + b * 3, fb, fp);
            real_t* f_par = f_b + par * 6;
            #pragma unroll
            for (int c = 0; c < 6; ++c) f_par[c] += fp[c];
        }}
    }}
}}

__device__ __forceinline__ void fs_crba_sparse(
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    real_t mass_scale,
    real_t* ws_Ic, int tid, int wsB,
    real_t D_vec[FS_NV],
    real_t L_vals[FS_NNZ_L]
) {{
    for (int k = 0; k < FS_NV_RAW; ++k) D_vec[k] = R(0.0);
    for (int k = 0; k < FS_NNZ_L_RAW; ++k) L_vals[k] = R(0.0);

#if FS_N_INTERNAL <= 16
    // Keep internal composite inertias (10 reals/body!) in fast L1-cached local memory
    real_t Ic_loc[FS_N_INTERNAL * 10];
    for (int b = 0; b < FS_NB; ++b) {{
        int ii = FS_INT_IDX[b];
        if (ii >= 0) {{
            const real_t* Ib = FS_I_SPATIAL + b * 10;
            #pragma unroll
            for (int k = 0; k < 10; ++k) Ic_loc[ii * 10 + k] = mass_scale * Ib[k];
        }}
    }}
    for (int b = FS_NB - 1; b >= 0; --b) {{
        int par = FS_PARENT[b];
        if (par >= 0) {{
            int ib = FS_INT_IDX[b];
            int ip = FS_INT_IDX[par];
            if (ib >= 0) {{
                fs_plucker_inertia_accum(E_rel + b * 9, r_rel + b * 3, Ic_loc + ib * 10, Ic_loc + ip * 10);
            }} else {{
                real_t Ic_b[10];
                const real_t* Ib = FS_I_SPATIAL + b * 10;
                #pragma unroll
                for (int k = 0; k < 10; ++k) Ic_b[k] = mass_scale * Ib[k];
                fs_plucker_inertia_accum(E_rel + b * 9, r_rel + b * 3, Ic_b, Ic_loc + ip * 10);
            }}
        }}
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        int nvb = FS_NV_BODY[b];
        if (nvb == 0) continue;
        int vo = FS_V_OFF[b];
        real_t Ic_b[10];
        int ib = FS_INT_IDX[b];
        if (ib >= 0) {{
            #pragma unroll
            for (int k = 0; k < 10; ++k) Ic_b[k] = Ic_loc[ib * 10 + k];
        }} else {{
            const real_t* Ib = FS_I_SPATIAL + b * 10;
            #pragma unroll
            for (int k = 0; k < 10; ++k) Ic_b[k] = mass_scale * Ib[k];
        }}
#else
    for (int b = 0; b < FS_NB; ++b) {{
        int ii = FS_INT_IDX[b];
        if (ii >= 0) {{
            const real_t* Ib = FS_I_SPATIAL + b * 10;
            for (int k = 0; k < 10; ++k) ws_Ic[(ii * 10 + k) * wsB + tid] = mass_scale * Ib[k];
        }}
    }}
    for (int b = FS_NB - 1; b >= 0; --b) {{
        int par = FS_PARENT[b];
        if (par >= 0) {{
            real_t Ic_b[10];
            int ib = FS_INT_IDX[b];
            if (ib >= 0) {{
                for (int k = 0; k < 10; ++k) Ic_b[k] = ws_Ic[(ib * 10 + k) * wsB + tid];
            }} else {{
                const real_t* Ib = FS_I_SPATIAL + b * 10;
                for (int k = 0; k < 10; ++k) Ic_b[k] = mass_scale * Ib[k];
            }}
            int ip = FS_INT_IDX[par];
            real_t Ic_p[10];
            for (int k = 0; k < 10; ++k) Ic_p[k] = ws_Ic[(ip * 10 + k) * wsB + tid];
            fs_plucker_inertia_accum(E_rel + b * 9, r_rel + b * 3, Ic_b, Ic_p);
            for (int k = 0; k < 10; ++k) ws_Ic[(ip * 10 + k) * wsB + tid] = Ic_p[k];
        }}
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        int nvb = FS_NV_BODY[b];
        if (nvb == 0) continue;
        int vo = FS_V_OFF[b];
        real_t Ic_b[10];
        int ib = FS_INT_IDX[b];
        if (ib >= 0) {{
            for (int k = 0; k < 10; ++k) Ic_b[k] = ws_Ic[(ib * 10 + k) * wsB + tid];
        }} else {{
            const real_t* Ib = FS_I_SPATIAL + b * 10;
            for (int k = 0; k < 10; ++k) Ic_b[k] = mass_scale * Ib[k];
        }}
#endif

        if (nvb == 6) {{
            real_t hx = Ic_b[6], hy = Ic_b[7], hz = Ic_b[8], mm = Ic_b[9];
            D_vec[vo + 0] = Ic_b[0];
            D_vec[vo + 1] = Ic_b[2];
            D_vec[vo + 2] = Ic_b[5];
            D_vec[vo + 3] = mm;
            D_vec[vo + 4] = mm;
            D_vec[vo + 5] = mm;
            // Lower-triangular entries of 6x6 symmetric spatial inertia:
            // (1,0)=I10, (2,0)=I20, (2,1)=I21, (3,1)=hz, (3,2)=-hy, (4,0)=-hz, (4,2)=hx, (5,0)=hy, (5,1)=-hx
            const int pairs_r[9] = {{1, 2, 2, 3, 3, 4, 4, 5, 5}};
            const int pairs_c[9] = {{0, 0, 1, 1, 2, 0, 2, 0, 1}};
            const real_t vals[9] = {{Ic_b[1], Ic_b[3], Ic_b[4], hz, -hy, -hz, hx, hy, -hx}};
            #pragma unroll
            for (int pi = 0; pi < 9; ++pi) {{
                int idx = FS_LTDL_LUT[(vo + pairs_r[pi]) * FS_NV + (vo + pairs_c[pi])];
                if (idx >= 0) L_vals[idx] = vals[pi];
            }}
        }} else if (nvb == 1) {{
            int jt = FS_JTYPE[b];
            const real_t* ax = FS_AXIS + b * 3;
            real_t S[6] = {{
                (jt == FS_J_REV) ? ax[0] : R(0.0),
                (jt == FS_J_REV) ? ax[1] : R(0.0),
                (jt == FS_J_REV) ? ax[2] : R(0.0),
                (jt == FS_J_PRIS) ? ax[0] : R(0.0),
                (jt == FS_J_PRIS) ? ax[1] : R(0.0),
                (jt == FS_J_PRIS) ? ax[2] : R(0.0),
            }};
            real_t F[6];
            fs_rb10_mul_vec(Ic_b, S, F);
            D_vec[vo] = S[0]*F[0] + S[1]*F[1] + S[2]*F[2] + S[3]*F[3] + S[4]*F[4] + S[5]*F[5];
            int j = b;
            while (FS_PARENT[j] >= 0) {{
                real_t F_next[6];
                fs_plucker_force(E_rel + j * 9, r_rel + j * 3, F, F_next);
                #pragma unroll
                for (int c = 0; c < 6; ++c) F[c] = F_next[c];
                j = FS_PARENT[j];
                int nvj = FS_NV_BODY[j];
                int vj = FS_V_OFF[j];
                if (nvj == 1) {{
                    int jtj = FS_JTYPE[j];
                    const real_t* axj = FS_AXIS + j * 3;
                    real_t val = (jtj == FS_J_REV)
                                     ? (axj[0]*F[0] + axj[1]*F[1] + axj[2]*F[2])
                                     : (axj[0]*F[3] + axj[1]*F[4] + axj[2]*F[5]);
                    int idx = FS_LTDL_LUT[vo * FS_NV + vj];
                    if (idx >= 0) L_vals[idx] = val;
#if FS_HAS_SPHERICAL
                }} else if (nvj == 3) {{
                    #pragma unroll
                    for (int d = 0; d < 3; ++d) {{
                        int idx = FS_LTDL_LUT[vo * FS_NV + (vj + d)];
                        if (idx >= 0) L_vals[idx] = F[d];
                    }}
#endif
                }} else if (nvj == 6) {{
                    #pragma unroll
                    for (int d = 0; d < 6; ++d) {{
                        int idx = FS_LTDL_LUT[vo * FS_NV + (vj + d)];
                        if (idx >= 0) L_vals[idx] = F[d];
                    }}
                }}
            }}
        }}
#if FS_HAS_SPHERICAL
        if (nvb == 3) {{
            D_vec[vo + 0] = Ic_b[0];
            D_vec[vo + 1] = Ic_b[2];
            D_vec[vo + 2] = Ic_b[5];
            const int spr[3] = {{1, 2, 2}};
            const int spc[3] = {{0, 0, 1}};
            const real_t spv[3] = {{Ic_b[1], Ic_b[3], Ic_b[4]}};
            #pragma unroll
            for (int pi = 0; pi < 3; ++pi) {{
                int idx = FS_LTDL_LUT[(vo + spr[pi]) * FS_NV + (vo + spc[pi])];
                if (idx >= 0) L_vals[idx] = spv[pi];
            }}
            for (int dc = 0; dc < 3; ++dc) {{
                real_t Sc[6] = {{R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)}};
                Sc[dc] = R(1.0);
                real_t F[6];
                fs_rb10_mul_vec(Ic_b, Sc, F);
                int j = b;
                while (FS_PARENT[j] >= 0) {{
                    real_t F_next[6];
                    fs_plucker_force(E_rel + j * 9, r_rel + j * 3, F, F_next);
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) F[c] = F_next[c];
                    j = FS_PARENT[j];
                    int nvj = FS_NV_BODY[j];
                    int vj = FS_V_OFF[j];
                    if (nvj == 1) {{
                        int jtj = FS_JTYPE[j];
                        const real_t* axj = FS_AXIS + j * 3;
                        real_t val = (jtj == FS_J_REV)
                                         ? (axj[0]*F[0] + axj[1]*F[1] + axj[2]*F[2])
                                         : (axj[0]*F[3] + axj[1]*F[4] + axj[2]*F[5]);
                        int idx = FS_LTDL_LUT[(vo + dc) * FS_NV + vj];
                        if (idx >= 0) L_vals[idx] = val;
                    }} else if (nvj == 3) {{
                        #pragma unroll
                        for (int d = 0; d < 3; ++d) {{
                            int idx = FS_LTDL_LUT[(vo + dc) * FS_NV + (vj + d)];
                            if (idx >= 0) L_vals[idx] = F[d];
                        }}
                    }} else if (nvj == 6) {{
                        #pragma unroll
                        for (int d = 0; d < 6; ++d) {{
                            int idx = FS_LTDL_LUT[(vo + dc) * FS_NV + (vj + d)];
                            if (idx >= 0) L_vals[idx] = F[d];
                        }}
                    }}
                }}
            }}
        }}
#endif
    }}
}}

__device__ __forceinline__ bool fs_ltdl_factor(real_t L_vals[FS_NNZ_L], real_t D_vec[FS_NV]) {{
    for (int k = FS_NV_RAW - 1; k >= 0; --k) {{
        real_t dk = D_vec[k];
        if (!(dk > EPS_PIVOT) || !r_isfinite(dk)) return false;
        real_t inv_dk = R(1.0) / dk;
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx_i = rs; idx_i < re; ++idx_i) {{
            int i = FS_LTDL_COL_IDX[idx_i];
            real_t l_ki_orig = L_vals[idx_i];
            real_t a = l_ki_orig * inv_dk;
            D_vec[i] -= a * l_ki_orig;
            for (int idx_j = rs; idx_j < idx_i; ++idx_j) {{
                int j = FS_LTDL_COL_IDX[idx_j];
                int dst = FS_LTDL_LUT[i * FS_NV + j];
                if (dst >= 0) L_vals[dst] -= a * L_vals[idx_j];
            }}
        }}
        for (int idx_i = rs; idx_i < re; ++idx_i) {{
            L_vals[idx_i] *= inv_dk;
        }}
    }}
    return true;
}}

__device__ __forceinline__ void fs_ltdl_solve(
    const real_t L_vals[FS_NNZ_L], const real_t D_vec[FS_NV],
    const real_t rhs[FS_NV], real_t x[FS_NV]
) {{
    #pragma unroll
    for (int k = 0; k < FS_NV_RAW; ++k) x[k] = rhs[k];
    for (int k = FS_NV_RAW - 1; k >= 0; --k) {{
        real_t xk = x[k];
        if (xk == R(0.0)) continue;
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            x[FS_LTDL_COL_IDX[idx]] -= L_vals[idx] * xk;
        }}
    }}
    #pragma unroll
    for (int k = 0; k < FS_NV_RAW; ++k) x[k] /= D_vec[k];
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t acc = x[k];
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            acc -= L_vals[idx] * x[FS_LTDL_COL_IDX[idx]];
        }}
        x[k] = acc;
    }}
}}

// Fused 3-RHS sparse solve: reads L_vals and D_vec ONCE for (J0, J1, J2) with zero-branch skipping
__device__ __forceinline__ void fs_ltdl_solve3(
    const real_t L_vals[FS_NNZ_L], const real_t D_vec[FS_NV],
    const real_t r0[FS_NV], const real_t r1[FS_NV], const real_t r2[FS_NV],
    real_t x0[FS_NV], real_t x1[FS_NV], real_t x2[FS_NV]
) {{
    #pragma unroll
    for (int k = 0; k < FS_NV_RAW; ++k) {{ x0[k] = r0[k]; x1[k] = r1[k]; x2[k] = r2[k]; }}
    for (int k = FS_NV_RAW - 1; k >= 0; --k) {{
        real_t a0 = x0[k], a1 = x1[k], a2 = x2[k];
        if (a0 == R(0.0) && a1 == R(0.0) && a2 == R(0.0)) continue;
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            int i = FS_LTDL_COL_IDX[idx];
            real_t lv = L_vals[idx];
            x0[i] -= lv * a0;
            x1[i] -= lv * a1;
            x2[i] -= lv * a2;
        }}
    }}
    #pragma unroll
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t inv_d = R(1.0) / D_vec[k];
        x0[k] *= inv_d;
        x1[k] *= inv_d;
        x2[k] *= inv_d;
    }}
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t s0 = x0[k], s1 = x1[k], s2 = x2[k];
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            int i = FS_LTDL_COL_IDX[idx];
            real_t lv = L_vals[idx];
            s0 -= lv * x0[i];
            s1 -= lv * x1[i];
            s2 -= lv * x2[i];
        }}
        x0[k] = s0; x1[k] = s1; x2[k] = s2;
    }}
}}

__device__ __forceinline__ void fs_contact_tangent_basis(
    const real_t n[3], real_t t1[3], real_t t2[3]
) {{
    real_t u[3] = {{
        (r_abs(n[0]) < R(0.9)) ? R(1.0) : R(0.0),
        (r_abs(n[0]) < R(0.9)) ? R(0.0) : R(1.0),
        R(0.0)
    }};
    real_t d = dot3(u, n);
    real_t raw[3] = {{u[0] - d * n[0], u[1] - d * n[1], u[2] - d * n[2]}};
    unit3(raw, t1);
    cross3(n, t1, t2);
}}

#if FS_HAS_MAT_PROPS
__device__ __forceinline__ void fs_contact_tangent_basis_aniso(
    const real_t n[3], const real_t Rb[9], real_t t1[3], real_t t2[3]
) {{
    // Align t1 with body local +X projected onto contact tangent plane
    real_t bx[3] = {{Rb[0], Rb[3], Rb[6]}};
    real_t d = dot3(bx, n);
    real_t raw[3] = {{bx[0] - d * n[0], bx[1] - d * n[1], bx[2] - d * n[2]}};
    if (dot3(raw, raw) > R(1e-10)) {{
        unit3(raw, t1);
        cross3(n, t1, t2);
    }} else {{
        fs_contact_tangent_basis(n, t1, t2);
    }}
}}
#endif

__device__ __forceinline__ void fs_point_contact_jacobian(
    int body_id,
    const real_t p_con[3],
    const real_t dir0[3], const real_t dir1[3], const real_t dir2[3],
    const real_t p_w[FS_NB * 3],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    real_t J0[FS_NV], real_t J1[FS_NV], real_t J2[FS_NV]
) {{
    #pragma unroll
    for (int k = 0; k < FS_NV_RAW; ++k) {{ J0[k] = R(0.0); J1[k] = R(0.0); J2[k] = R(0.0); }}

    const real_t* Rb = R_w + body_id * 9;
    const real_t* pb = p_w + body_id * 3;
    real_t arm_w[3] = {{p_con[0] - pb[0], p_con[1] - pb[1], p_con[2] - pb[2]}};
    real_t arm_b[3];
    fs_mat3_T_mul_vec(Rb, arm_w, arm_b);

    real_t W[3][6];
    const real_t* dirs[3] = {{dir0, dir1, dir2}};
    #pragma unroll
    for (int d = 0; d < 3; ++d) {{
        real_t fb[3], tb[3];
        fs_mat3_T_mul_vec(Rb, dirs[d], fb);
        cross3(arm_b, fb, tb);
        W[d][0] = tb[0]; W[d][1] = tb[1]; W[d][2] = tb[2];
        W[d][3] = fb[0]; W[d][4] = fb[1]; W[d][5] = fb[2];
    }}

    int j = body_id;
    while (true) {{
        int nvj = FS_NV_BODY[j];
        int vo = FS_V_OFF[j];
        if (nvj == 6) {{
            #pragma unroll
            for (int c = 0; c < 6; ++c) {{
                J0[vo + c] = W[0][c];
                J1[vo + c] = W[1][c];
                J2[vo + c] = W[2][c];
            }}
        }} else if (nvj == 1) {{
            int jtj = FS_JTYPE[j];
            const real_t* ax = FS_AXIS + j * 3;
            int off = (jtj == FS_J_REV) ? 0 : 3;
            J0[vo] = ax[0]*W[0][off+0] + ax[1]*W[0][off+1] + ax[2]*W[0][off+2];
            J1[vo] = ax[0]*W[1][off+0] + ax[1]*W[1][off+1] + ax[2]*W[1][off+2];
            J2[vo] = ax[0]*W[2][off+0] + ax[1]*W[2][off+1] + ax[2]*W[2][off+2];
#if FS_HAS_SPHERICAL
        }} else if (nvj == 3) {{
            #pragma unroll
            for (int c = 0; c < 3; ++c) {{
                J0[vo + c] = W[0][c];
                J1[vo + c] = W[1][c];
                J2[vo + c] = W[2][c];
            }}
#endif
        }}
        int par = FS_PARENT[j];
        if (par < 0) break;
        #pragma unroll
        for (int d = 0; d < 3; ++d) {{
            real_t Wn[6];
            fs_plucker_force(E_rel + j * 9, r_rel + j * 3, W[d], Wn);
            #pragma unroll
            for (int c = 0; c < 6; ++c) W[d][c] = Wn[c];
        }}
        j = par;
    }}
}}

#if FS_CONDIM >= 4
__device__ __forceinline__ void fs_ang_contact_row(
    int body_id,
    const real_t dir_w[3],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    real_t J_out[FS_NV]
) {{
    #pragma unroll
    for (int k = 0; k < FS_NV_RAW; ++k) J_out[k] = R(0.0);
    const real_t* Rb = R_w + body_id * 9;
    real_t tb[3];
    fs_mat3_T_mul_vec(Rb, dir_w, tb);
    real_t W[6] = {{tb[0], tb[1], tb[2], R(0.0), R(0.0), R(0.0)}};
    int j = body_id;
    while (true) {{
        int nvj = FS_NV_BODY[j];
        int vo = FS_V_OFF[j];
        if (nvj == 6) {{
            #pragma unroll
            for (int c = 0; c < 6; ++c) J_out[vo + c] = W[c];
        }} else if (nvj == 1) {{
            int jtj = FS_JTYPE[j];
            const real_t* ax = FS_AXIS + j * 3;
            int off = (jtj == FS_J_REV) ? 0 : 3;
            J_out[vo] = ax[0]*W[off+0] + ax[1]*W[off+1] + ax[2]*W[off+2];
#if FS_HAS_SPHERICAL
        }} else if (nvj == 3) {{
            #pragma unroll
            for (int c = 0; c < 3; ++c) J_out[vo + c] = W[c];
#endif
        }}
        int par = FS_PARENT[j];
        if (par < 0) break;
        real_t Wn[6];
        fs_plucker_force(E_rel + j * 9, r_rel + j * 3, W, Wn);
        #pragma unroll
        for (int c = 0; c < 6; ++c) W[c] = Wn[c];
        j = par;
    }}
}}
#endif

#if FS_HAS_BEAMS
__device__ __noinline__ void fs_body_world_jacobian(
    int body_id,
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    real_t J6[6 * FS_NV]
) {{
    for (int k = 0; k < 6 * FS_NV_RAW; ++k) J6[k] = R(0.0);
    const real_t* Rb = R_w + body_id * 9;
    real_t W[6][6];
    for (int r = 0; r < 3; ++r) {{
        W[r][0] = R(0.0); W[r][1] = R(0.0); W[r][2] = R(0.0);
        W[r][3] = Rb[r*3+0]; W[r][4] = Rb[r*3+1]; W[r][5] = Rb[r*3+2];
        W[3+r][0] = Rb[r*3+0]; W[3+r][1] = Rb[r*3+1]; W[3+r][2] = Rb[r*3+2];
        W[3+r][3] = R(0.0); W[3+r][4] = R(0.0); W[3+r][5] = R(0.0);
    }}
    int j = body_id;
    while (true) {{
        int nvj = FS_NV_BODY[j];
        int vo = FS_V_OFF[j];
        if (nvj == 6) {{
            for (int r = 0; r < 6; ++r) {{
                #pragma unroll
                for (int c = 0; c < 6; ++c) J6[r * FS_NV + (vo + c)] = W[r][c];
            }}
        }} else if (nvj == 1) {{
            int jtj = FS_JTYPE[j];
            const real_t* ax = FS_AXIS + j * 3;
            int off = (jtj == FS_J_REV) ? 0 : 3;
            for (int r = 0; r < 6; ++r) {{
                J6[r * FS_NV + vo] = ax[0]*W[r][off+0] + ax[1]*W[r][off+1] + ax[2]*W[r][off+2];
            }}
#if FS_HAS_SPHERICAL
        }} else if (nvj == 3) {{
            for (int r = 0; r < 6; ++r) {{
                #pragma unroll
                for (int c = 0; c < 3; ++c) J6[r * FS_NV + (vo + c)] = W[r][c];
            }}
#endif
        }}
        int par = FS_PARENT[j];
        if (par < 0) break;
        for (int r = 0; r < 6; ++r) {{
            real_t Wn[6];
            fs_plucker_force(E_rel + j * 9, r_rel + j * 3, W[r], Wn);
            #pragma unroll
            for (int c = 0; c < 6; ++c) W[r][c] = Wn[c];
        }}
        j = par;
    }}
}}

__device__ __noinline__ void fs_project_beam_sym(
    const real_t J[6 * FS_NV], const real_t A6[36], const real_t r6[6],
    real_t D_vec[FS_NV], real_t L_vals[FS_NNZ_L], real_t rhs[FS_NV]
) {{
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t acc = R(0.0);
        #pragma unroll
        for (int r = 0; r < 6; ++r) acc += J[r * FS_NV + k] * r6[r];
        rhs[k] += acc;
    }}
    real_t AJ[6 * FS_NV];
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        for (int r = 0; r < 6; ++r) {{
            real_t s = R(0.0);
            #pragma unroll
            for (int m = 0; m < 6; ++m) s += A6[r * 6 + m] * J[m * FS_NV + k];
            AJ[r * FS_NV + k] = s;
        }}
    }}
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t dval = R(0.0);
        #pragma unroll
        for (int r = 0; r < 6; ++r) dval += J[r * FS_NV + k] * AJ[r * FS_NV + k];
        D_vec[k] += dval;
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            int i = FS_LTDL_COL_IDX[idx];
            real_t v = R(0.0);
            #pragma unroll
            for (int r = 0; r < 6; ++r) v += J[r * FS_NV + k] * AJ[r * FS_NV + i];
            L_vals[idx] += v;
        }}
    }}
}}

__device__ __noinline__ void fs_project_beam_cross(
    const real_t Ja[6 * FS_NV], const real_t Jb[6 * FS_NV], const real_t Aab[36],
    real_t D_vec[FS_NV], real_t L_vals[FS_NNZ_L]
) {{
    real_t AB_Jb[6 * FS_NV];
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        for (int r = 0; r < 6; ++r) {{
            real_t s = R(0.0);
            #pragma unroll
            for (int m = 0; m < 6; ++m) s += Aab[r * 6 + m] * Jb[m * FS_NV + k];
            AB_Jb[r * FS_NV + k] = s;
        }}
    }}
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t dval = R(0.0);
        #pragma unroll
        for (int r = 0; r < 6; ++r) dval += Ja[r * FS_NV + k] * AB_Jb[r * FS_NV + k];
        D_vec[k] += R(2.0) * dval;
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            int i = FS_LTDL_COL_IDX[idx];
            real_t v1 = R(0.0), v2 = R(0.0);
            #pragma unroll
            for (int r = 0; r < 6; ++r) {{
                v1 += Ja[r * FS_NV + k] * AB_Jb[r * FS_NV + i];
                v2 += Ja[r * FS_NV + i] * AB_Jb[r * FS_NV + k];
            }}
            L_vals[idx] += v1 + v2;
        }}
    }}
}}
#endif

__device__ __forceinline__ real_t fs_mat_mu(const real_t* __restrict__ mat_mu_table, int mid) {{
    int idx = (mid < 0) ? 0 : ((mid >= FS_NMATS) ? (FS_NMATS - 1) : mid);
    return mat_mu_table[idx];
}}

__device__ __forceinline__ real_t fs_w_fast_get(const real_t W_fast[78], int r, int c) {{
    return (r >= c) ? W_fast[tri_idx(r, c)] : W_fast[tri_idx(c, r)];
}}

#if FS_HAS_BEAMS
__device__ __forceinline__ void fs_get_sim_xv(
    int tb,
    const real_t p_w[FS_NB * 3],
    const real_t q_w[FS_NB * 4],
    const real_t R_w[FS_NB * 9],
    const real_t v_b[FS_NB * 6],
    real_t x_out[7], real_t v_out[6]
) {{
    const real_t* pb = p_w + tb * 3;
    const real_t* qb = q_w + tb * 4;
    const real_t* Rb = R_w + tb * 9;
    const real_t* vb = v_b + tb * 6;
    x_out[0] = pb[0]; x_out[1] = pb[1]; x_out[2] = pb[2];
    x_out[3] = qb[0]; x_out[4] = qb[1]; x_out[5] = qb[2]; x_out[6] = qb[3];
    fs_mat3_mul_vec(Rb, vb + 3, v_out);
    fs_mat3_mul_vec(Rb, vb, v_out + 3);
}}

__device__ __forceinline__ void fs_get_beam_node_xv(
    int k_loc, int tb_a, int tb_b, int E_n, int int_off, bool is_cant,
    int e, int S,
    const real_t p_w[FS_NB * 3],
    const real_t q_w[FS_NB * 4],
    const real_t R_w[FS_NB * 9],
    const real_t v_b[FS_NB * 6],
    const real_t* __restrict__ x_soa,
    const real_t* __restrict__ v_soa,
    real_t x_out[7], real_t v_out[6]
) {{
    if (k_loc == 0) {{
        fs_get_sim_xv(tb_a, p_w, q_w, R_w, v_b, x_out, v_out);
    }} else if (!is_cant && k_loc == E_n) {{
        fs_get_sim_xv(tb_b, p_w, q_w, R_w, v_b, x_out, v_out);
    }} else {{
        int d = FS_NB + int_off + (k_loc - 1);
        #pragma unroll
        for (int c = 0; c < 7; ++c) x_out[c] = x_soa[(d * 7 + c) * S + e];
        #pragma unroll
        for (int c = 0; c < 6; ++c) v_out[c] = v_soa[(d * 6 + c) * S + e];
    }}
}}
#endif

// Contiguous POD contact/limit/joint-mode buffer (eliminates sm_120 NVRTC local-memory stack-slot aliasing!)
struct FsContactBuf {{
    int n_c;
    int n_lim;
    bool fast_ok;
    int body[FS_MAX_C];
    int foot[FS_MAX_C];
    int site[FS_MAX_C];
    real_t n[FS_MAX_C * 3];
    real_t t1[FS_MAX_C * 3];
    real_t t2[FS_MAX_C * 3];
    real_t mu[FS_MAX_C];
#if FS_HAS_MAT_PROPS
    real_t mu_rev[FS_MAX_C];
    real_t mu_lat[FS_MAX_C];
#endif
    real_t pen[FS_MAX_C];
    real_t bias[FS_MAX_C];
#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
    real_t r_reg[FS_MAX_C];
    uint8_t use_sr[FS_MAX_C];
#endif
#if FS_WARM_ENABLED
    int64_t key[FS_MAX_C];
#endif
    real_t W[FS_MAX_C * 4];
    real_t lam[FS_MAX_C * 3];
    real_t W_fast[78];
    real_t v_free_fast[12];
    real_t p_fast[FS_FAST_C * 3];
    int lim_dof[FS_MAX_LIM];
    real_t lim_sgn[FS_MAX_LIM];
#if FS_HAS_SPHERICAL
    real_t lim_axis[FS_MAX_LIM * 3];
#endif
    real_t lim_bias[FS_MAX_LIM];
    real_t lim_W[FS_MAX_LIM];
    real_t lim_lam[FS_MAX_LIM];
    uint8_t j_unsat[FS_NB];
    real_t j_tau_sat[FS_NB];
#if FS_CONDIM >= 4
    real_t W_ang[FS_MAX_C * 4];
    real_t lam_ang[FS_MAX_C * 3];
#endif
#if FS_SPLIT_IMPULSE
    real_t lam_p[FS_MAX_C];
    real_t qd_p[FS_NV];
#endif
#if FS_HAS_FRICLOSS
    int n_fric;
    int fric_dof[FS_N_FRIC];
    real_t fric_cap[FS_N_FRIC];
    real_t fric_W[FS_N_FRIC];
    real_t fric_lam[FS_N_FRIC];
#endif
}};

#if FS_NCOL > 0
#if FS_WARM_ENABLED
__device__ __forceinline__ int64_t fs_pack_warm_key(
    int body_id, int cid, int sub_id, int mat_id, const real_t p_con[3]
) {{
    int64_t gx = (int64_t)r_clamp(r_floor((p_con[0] + R(0.125)) * R(4.0)), R(-1023.0), R(1023.0)) + 1024;
    int64_t gy = (int64_t)r_clamp(r_floor((p_con[1] + R(0.125)) * R(4.0)), R(-1023.0), R(1023.0)) + 1024;
    int64_t gz = (int64_t)r_clamp(r_floor((p_con[2] + R(0.125)) * R(4.0)), R(-1023.0), R(1023.0)) + 1024;
    int64_t b  = (int64_t)(body_id & 0xFF);
    int64_t c  = (int64_t)(((cid * 4 + (sub_id & 3)) & 0x3FF));
    int64_t m  = (int64_t)(mat_id & 0x3F);
    return ((int64_t)1 << 60)
         | (b << 50)
         | (c << 40)
         | (m << 34)
         | (gx << 22)
         | (gy << 11)
         | gz;
}}
#endif

__device__ __forceinline__ void fs_solve_2x2_unconstrained(
    real_t w11, real_t w12, real_t w22,
    real_t v1, real_t v2,
    real_t l1_old, real_t l2_old,
    real_t* a1_out, real_t* a2_out
) {{
    real_t det = w11 * w22 - w12 * w12;
    real_t tr = w11 + w22;
    real_t dl1, dl2;
    if (det > r_max(R(1e-12) * tr * tr, EPS_PIVOT)) {{
        real_t inv_det = R(1.0) / det;
        dl1 = (-w22 * v1 + w12 * v2) * inv_det;
        dl2 = ( w12 * v1 - w11 * v2) * inv_det;
    }} else {{
        real_t half_tr = R(0.5) * tr;
        real_t half_df = R(0.5) * (w11 - w22);
        real_t w_max = r_max(half_tr + r_hypot(half_df, w12), EPS_PIVOT);
        dl1 = -v1 / w_max;
        dl2 = -v2 / w_max;
    }}
    *a1_out = l1_old + dl1;
    *a2_out = l2_old + dl2;
}}

__device__ __forceinline__ void fs_project_2d_iso(
    real_t a1, real_t a2, real_t cap, real_t* out1, real_t* out2
) {{
    real_t rt = r_hypot(a1, a2);
    if (rt > cap && rt > EPS_NORM) {{
        real_t sc = cap / rt;
        *out1 = a1 * sc;
        *out2 = a2 * sc;
    }} else {{
        *out1 = a1;
        *out2 = a2;
    }}
}}

// Exact Euclidean closest-point projection of `a` onto the N-dimensional axis-aligned
// ellipsoid `sum_i (t_i / c_i)^2 <= 1` via safeguarded 1D KKT secular Newton-bisection.
// Always executes the secular solve in FP64 so extreme anisotropy (e.g. mu >> mu_spin >> mu_roll)
// remains overflow/underflow-safe in both FP32 and FP64 kernel builds.
// Matches Rust `fg_solver::featherstone::project_ellipsoid_kkt`.
template <int N>
__device__ __forceinline__ void fs_project_ellipsoid_kkt(
    const real_t a[N], const real_t c[N], double eps_cap, real_t out[N]
) {{
    double af[N], cf[N];
    bool active[N];
    double c_max = 0.0;
    #pragma unroll
    for (int i = 0; i < N; ++i) {{
        out[i] = R(0.0);
        af[i] = 0.0;
        cf[i] = 0.0;
        active[i] = false;
        double ci = (double)c[i];
        double ai = (double)a[i];
        if (isfinite(ci) && ci > eps_cap && isfinite(ai)) {{
            active[i] = true;
            cf[i] = ci;
            af[i] = ai;
            if (ci > c_max) c_max = ci;
        }}
    }}
    if (c_max <= 0.0) return;

    // Normalize by 1 / c_max so semi-axes lie in (0, 1].
    double inv_cmax = 1.0 / c_max;
    double u2_sum = 0.0;
    double r2_sum = 0.0;
    double c_min = 1.0;
    double s_lb_axis = 0.0;
    double a_hat[N], ca[N], c2[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {{
        a_hat[i] = 0.0;
        ca[i] = 0.0;
        c2[i] = 0.0;
        if (!active[i]) continue;
        double ch = cf[i] * inv_cmax;
        if (ch < 1e-150) {{
            active[i] = false;
            continue;
        }}
        double ah = af[i] * inv_cmax;
        a_hat[i] = ah;
        double u = ah / ch;
        u2_sum += u * u;
        double cai = ch * ah;
        double c2i = ch * ch;
        ca[i] = cai;
        c2[i] = c2i;
        r2_sum += cai * cai;
        if (ch < c_min) c_min = ch;
        double lb_i = fabs(cai) - c2i;
        if (lb_i > s_lb_axis) s_lb_axis = lb_i;
    }}
    if (u2_sum <= 1.0) {{
        #pragma unroll
        for (int i = 0; i < N; ++i) {{
            if (active[i]) out[i] = a[i];
        }}
        return;
    }}

    // Solve g(s) = sum_i (c_i * a_i / (c_i^2 + s))^2 - 1 = 0 for s > 0 (decreasing & convex).
    double r = sqrt(r2_sum);
    double c_min2 = c_min * c_min;
    double lo = fmax(fmax(r - 1.0, s_lb_axis), 0.0);
    double hi = fmax(r - c_min2, lo);
    hi = hi * (1.0 + 1e-12) + 1e-15 * r;

    double g0 = -1.0;
    #pragma unroll
    for (int i = 0; i < N; ++i) {{
        if (active[i]) {{
            double q = ca[i] / (c2[i] + lo);
            g0 += q * q;
        }}
    }}

    double s = lo;
    if (g0 < -1e-13) {{
        hi = lo;
        lo = 0.0;
        s = 0.5 * hi;
    }}

    if (fabs(g0) > 1e-13) {{
        for (int iter = 0; iter < 64; ++iter) {{
            double g = -1.0;
            double gp = 0.0;
            #pragma unroll
            for (int i = 0; i < N; ++i) {{
                if (active[i]) {{
                    double d = c2[i] + s;
                    double q = ca[i] / d;
                    double q2 = q * q;
                    g += q2;
                    gp -= 2.0 * q2 / d;
                }}
            }}
            if (fabs(g) <= 1e-13) break;
            if (g > 0.0) lo = s;
            else hi = s;
            double span = hi - lo;
            double scale_s = fmax(fmax(lo, hi), fmax(c_min2, 1e-30));
            if (span <= 1e-14 * scale_s) break;
            double s_next = 0.5 * (lo + hi);
            if (gp < 0.0 && isfinite(gp)) {{
                double cand = s - g / gp;
                if (isfinite(cand) && cand > lo && cand < hi) s_next = cand;
            }}
            if (fabs(s_next - s) <= 1e-14 * fmax(s, fmax(c_min2, 1e-30))) {{
                s = s_next;
                break;
            }}
            s = s_next;
        }}
    }}

    #pragma unroll
    for (int i = 0; i < N; ++i) {{
        if (active[i]) {{
            double ti = c_max * (c2[i] * a_hat[i]) / (c2[i] + s);
            out[i] = (real_t)ti;
        }}
    }}
}}

#if FS_HAS_MAT_PROPS
__device__ __forceinline__ void fs_project_2d_aniso(
    real_t a1, real_t a2, real_t c_fwd, real_t c_rev, real_t c_lat,
    real_t* out1, real_t* out2
) {{
    real_t c1 = (a1 <= R(0.0)) ? c_fwd : c_rev;
    real_t a_arr[2] = {{a1, a2}};
    real_t c_arr[2] = {{c1, c_lat}};
    real_t p_arr[2];
    fs_project_ellipsoid_kkt<2>(a_arr, c_arr, (double)EPS_NORM, p_arr);
    *out1 = p_arr[0];
    *out2 = p_arr[1];
}}
#endif

__device__ __forceinline__ real_t fs_row_anc_dot(
    int body_id, int ws_row_off, int wsB, int tid,
    const real_t* __restrict__ ws_J, const real_t qd_cur[FS_NV]
) {{
    int st = FS_BODY_ANC_START[body_id];
    int cnt = FS_BODY_ANC_CNT[body_id];
    real_t acc = R(0.0);
    for (int p = 0; p < cnt; ++p) {{
        int k = FS_BODY_ANC_DOFS[st + p];
        acc += ws_J[(ws_row_off + k) * wsB + tid] * qd_cur[k];
    }}
    return acc;
}}

#if FS_HAS_BEAMS
__device__ __noinline__ real_t fs_general_friction_step(
#else
__device__ __forceinline__ real_t fs_general_friction_step(
#endif
    FsContactBuf* cb, int ci, real_t eps_reg,
    real_t qd_cur[FS_NV],
    const real_t* __restrict__ ws_J,
    const real_t* __restrict__ ws_Z,
    int tid, int wsB
) {{
    real_t lam_n = cb->lam[ci * 3 + 0];
    int base = ci * FS_CONDIM * FS_NV_RAW;
    int bi = cb->body[ci];
    int st = FS_BODY_ANC_START[bi];
    int cnt = FS_BODY_ANC_CNT[bi];
    real_t l1_old = cb->lam[ci * 3 + 1];
    real_t l2_old = cb->lam[ci * 3 + 2];
    real_t t1_new = R(0.0), t2_new = R(0.0);
    real_t max_d = R(0.0);
#if FS_CONDIM >= 4
    real_t ls_old = cb->lam_ang[ci * 3 + 0];
    real_t ls_new = R(0.0);
#endif
#if FS_CONDIM >= 6
    real_t r1_old = cb->lam_ang[ci * 3 + 1];
    real_t r2_old = cb->lam_ang[ci * 3 + 2];
    real_t r1_new = R(0.0), r2_new = R(0.0);
#endif

#if FS_ELLIPTIC_CONE && FS_CONDIM >= 4
    if (lam_n > EPS_NORM) {{
        real_t mu_f = cb->mu[ci];
#if FS_HAS_MAT_PROPS
        real_t mu_r = cb->mu_rev[ci];
        real_t mu_l = cb->mu_lat[ci];
        bool has_tan = (mu_f > EPS_NORM || mu_r > EPS_NORM || mu_l > EPS_NORM);
#else
        bool has_tan = (mu_f > EPS_NORM);
#endif
        if (has_tan) {{
            real_t vt1 = R(0.0), vt2 = R(0.0);
            for (int p = 0; p < cnt; ++p) {{
                int k = FS_BODY_ANC_DOFS[st + p];
                real_t qk = qd_cur[k];
                vt1 += ws_J[(base + FS_NV_RAW + k) * wsB + tid] * qk;
                vt2 += ws_J[(base + 2 * FS_NV_RAW + k) * wsB + tid] * qk;
            }}
            real_t w11 = cb->W[ci * 4 + 1] + eps_reg;
            real_t w12 = cb->W[ci * 4 + 2];
            real_t w22 = cb->W[ci * 4 + 3] + eps_reg;
            fs_solve_2x2_unconstrained(w11, w12, w22, vt1, vt2, l1_old, l2_old, &t1_new, &t2_new);
        }}

        if (FS_TORSIONAL_MU > EPS_NORM) {{
            real_t ws = R(0.0);
            for (int p = 0; p < cnt; ++p) {{
                int k = FS_BODY_ANC_DOFS[st + p];
                ws += ws_J[(base + 3 * FS_NV_RAW + k) * wsB + tid] * qd_cur[k];
            }}
            real_t wss = r_max(cb->W_ang[ci * 4 + 0] + eps_reg, EPS_PIVOT);
            ls_new = ls_old - ws / wss;
        }}

#if FS_CONDIM >= 6
        if (FS_ROLLING_MU > EPS_NORM) {{
            real_t wr1 = R(0.0), wr2 = R(0.0);
            for (int p = 0; p < cnt; ++p) {{
                int k = FS_BODY_ANC_DOFS[st + p];
                real_t qk = qd_cur[k];
                wr1 += ws_J[(base + 4 * FS_NV_RAW + k) * wsB + tid] * qk;
                wr2 += ws_J[(base + 5 * FS_NV_RAW + k) * wsB + tid] * qk;
            }}
            real_t w44 = cb->W_ang[ci * 4 + 1] + eps_reg;
            real_t w45 = cb->W_ang[ci * 4 + 2];
            real_t w55 = cb->W_ang[ci * 4 + 3] + eps_reg;
            fs_solve_2x2_unconstrained(w44, w45, w55, wr1, wr2, r1_old, r2_old, &r1_new, &r2_new);
        }}
#endif

#if FS_HAS_MAT_PROPS
        real_t mu1_e = (t1_new <= R(0.0)) ? mu_f : mu_r;
        real_t c1 = (mu1_e > EPS_NORM) ? (mu1_e * lam_n) : R(0.0);
        real_t c2 = (mu_l > EPS_NORM) ? (mu_l * lam_n) : R(0.0);
#else
        real_t c1 = (mu_f > EPS_NORM) ? (mu_f * lam_n) : R(0.0);
        real_t c2 = c1;
#endif
        real_t cs = (FS_TORSIONAL_MU > EPS_NORM) ? (FS_TORSIONAL_MU * lam_n) : R(0.0);
#if FS_CONDIM >= 6
        real_t cr = (FS_ROLLING_MU > EPS_NORM) ? (FS_ROLLING_MU * lam_n) : R(0.0);
        real_t a_ell[5] = {{t1_new, t2_new, ls_new, r1_new, r2_new}};
        real_t c_ell[5] = {{c1, c2, cs, cr, cr}};
        real_t p_ell[5];
        fs_project_ellipsoid_kkt<5>(a_ell, c_ell, 0.0, p_ell);
        t1_new = p_ell[0];
        t2_new = p_ell[1];
        ls_new = p_ell[2];
        r1_new = p_ell[3];
        r2_new = p_ell[4];
#else
        real_t a_ell[3] = {{t1_new, t2_new, ls_new}};
        real_t c_ell[3] = {{c1, c2, cs}};
        real_t p_ell[3];
        fs_project_ellipsoid_kkt<3>(a_ell, c_ell, 0.0, p_ell);
        t1_new = p_ell[0];
        t2_new = p_ell[1];
        ls_new = p_ell[2];
#endif
    }}

    real_t dt1 = t1_new - l1_old;
    real_t dt2 = t2_new - l2_old;
    if (dt1 != R(0.0) || dt2 != R(0.0)) {{
        max_d = r_max(max_d, r_max(r_abs(dt1), r_abs(dt2)));
        cb->lam[ci * 3 + 1] = t1_new;
        cb->lam[ci * 3 + 2] = t2_new;
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            qd_cur[k] += dt1 * ws_Z[(base + FS_NV_RAW + k) * wsB + tid]
                       + dt2 * ws_Z[(base + 2 * FS_NV_RAW + k) * wsB + tid];
        }}
    }}
    real_t dls = ls_new - ls_old;
    if (dls != R(0.0)) {{
        max_d = r_max(max_d, r_abs(dls));
        cb->lam_ang[ci * 3 + 0] = ls_new;
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            qd_cur[k] += dls * ws_Z[(base + 3 * FS_NV_RAW + k) * wsB + tid];
        }}
    }}
#if FS_CONDIM >= 6
    real_t dr1 = r1_new - r1_old;
    real_t dr2 = r2_new - r2_old;
    if (dr1 != R(0.0) || dr2 != R(0.0)) {{
        max_d = r_max(max_d, r_max(r_abs(dr1), r_abs(dr2)));
        cb->lam_ang[ci * 3 + 1] = r1_new;
        cb->lam_ang[ci * 3 + 2] = r2_new;
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            qd_cur[k] += dr1 * ws_Z[(base + 4 * FS_NV_RAW + k) * wsB + tid]
                       + dr2 * ws_Z[(base + 5 * FS_NV_RAW + k) * wsB + tid];
        }}
    }}
#endif
#else
    // Sequential Gauss-Seidel updates matching FeatherstoneRefSolver:
    // apply dt1/dt2 to qd_cur BEFORE torsional spin, and dls BEFORE rolling.
    if (lam_n > EPS_NORM) {{
        real_t mu_f = cb->mu[ci];
#if FS_HAS_MAT_PROPS
        real_t mu_r = cb->mu_rev[ci];
        real_t mu_l = cb->mu_lat[ci];
        bool has_tan = ((mu_f * lam_n) > EPS_NORM || (mu_r * lam_n) > EPS_NORM || (mu_l * lam_n) > EPS_NORM);
#else
        bool has_tan = ((mu_f * lam_n) > EPS_NORM);
#endif
        if (has_tan) {{
            real_t vt1 = R(0.0), vt2 = R(0.0);
            for (int p = 0; p < cnt; ++p) {{
                int k = FS_BODY_ANC_DOFS[st + p];
                real_t qk = qd_cur[k];
                vt1 += ws_J[(base + FS_NV_RAW + k) * wsB + tid] * qk;
                vt2 += ws_J[(base + 2 * FS_NV_RAW + k) * wsB + tid] * qk;
            }}
            real_t w11 = cb->W[ci * 4 + 1] + eps_reg;
            real_t w12 = cb->W[ci * 4 + 2];
            real_t w22 = cb->W[ci * 4 + 3] + eps_reg;
            real_t a1 = R(0.0), a2 = R(0.0);
            fs_solve_2x2_unconstrained(w11, w12, w22, vt1, vt2, l1_old, l2_old, &a1, &a2);
#if FS_HAS_MAT_PROPS
            fs_project_2d_aniso(a1, a2, mu_f * lam_n, mu_r * lam_n, mu_l * lam_n, &t1_new, &t2_new);
#else
            fs_project_2d_iso(a1, a2, mu_f * lam_n, &t1_new, &t2_new);
#endif
        }}
    }}
    real_t dt1 = t1_new - l1_old;
    real_t dt2 = t2_new - l2_old;
    if (dt1 != R(0.0) || dt2 != R(0.0)) {{
        max_d = r_max(max_d, r_max(r_abs(dt1), r_abs(dt2)));
        cb->lam[ci * 3 + 1] = t1_new;
        cb->lam[ci * 3 + 2] = t2_new;
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            qd_cur[k] += dt1 * ws_Z[(base + FS_NV_RAW + k) * wsB + tid]
                       + dt2 * ws_Z[(base + 2 * FS_NV_RAW + k) * wsB + tid];
        }}
    }}

#if FS_CONDIM >= 4
    {{
        real_t cap_s = FS_TORSIONAL_MU * lam_n;
        if (lam_n > EPS_NORM && cap_s > EPS_NORM) {{
            real_t ws = R(0.0);
            for (int p = 0; p < cnt; ++p) {{
                int k = FS_BODY_ANC_DOFS[st + p];
                ws += ws_J[(base + 3 * FS_NV_RAW + k) * wsB + tid] * qd_cur[k];
            }}
            real_t wss = r_max(cb->W_ang[ci * 4 + 0] + eps_reg, EPS_PIVOT);
            ls_new = r_clamp(ls_old - ws / wss, -cap_s, cap_s);
        }}
        real_t dls = ls_new - ls_old;
        if (dls != R(0.0)) {{
            max_d = r_max(max_d, r_abs(dls));
            cb->lam_ang[ci * 3 + 0] = ls_new;
            for (int k = 0; k < FS_NV_RAW; ++k) {{
                qd_cur[k] += dls * ws_Z[(base + 3 * FS_NV_RAW + k) * wsB + tid];
            }}
        }}
    }}
#endif

#if FS_CONDIM >= 6
    {{
        real_t cap_r = FS_ROLLING_MU * lam_n;
        if (lam_n > EPS_NORM && cap_r > EPS_NORM) {{
            real_t wr1 = R(0.0), wr2 = R(0.0);
            for (int p = 0; p < cnt; ++p) {{
                int k = FS_BODY_ANC_DOFS[st + p];
                real_t qk = qd_cur[k];
                wr1 += ws_J[(base + 4 * FS_NV_RAW + k) * wsB + tid] * qk;
                wr2 += ws_J[(base + 5 * FS_NV_RAW + k) * wsB + tid] * qk;
            }}
            real_t w44 = cb->W_ang[ci * 4 + 1] + eps_reg;
            real_t w45 = cb->W_ang[ci * 4 + 2];
            real_t w55 = cb->W_ang[ci * 4 + 3] + eps_reg;
            real_t ar1 = R(0.0), ar2 = R(0.0);
            fs_solve_2x2_unconstrained(w44, w45, w55, wr1, wr2, r1_old, r2_old, &ar1, &ar2);
            fs_project_2d_iso(ar1, ar2, cap_r, &r1_new, &r2_new);
        }}
        real_t dr1 = r1_new - r1_old;
        real_t dr2 = r2_new - r2_old;
        if (dr1 != R(0.0) || dr2 != R(0.0)) {{
            max_d = r_max(max_d, r_max(r_abs(dr1), r_abs(dr2)));
            cb->lam_ang[ci * 3 + 1] = r1_new;
            cb->lam_ang[ci * 3 + 2] = r2_new;
            for (int k = 0; k < FS_NV_RAW; ++k) {{
                qd_cur[k] += dr1 * ws_Z[(base + 4 * FS_NV_RAW + k) * wsB + tid]
                           + dr2 * ws_Z[(base + 5 * FS_NV_RAW + k) * wsB + tid];
            }}
        }}
    }}
#endif
#endif
    return max_d;
}}

#if FS_CONTACT_SOLVER == FS_SOLVER_NEWTON
__device__ __forceinline__ bool fs_chol_solve_ws(
    int k_act, const int idx_map[FS_MAX_C], real_t damp,
    const real_t b_red[FS_MAX_C], real_t x_red[FS_MAX_C],
    const real_t* __restrict__ ws_A,
    real_t* __restrict__ ws_L,
    int wsB, int tid
) {{
    for (int i = 0; i < k_act; ++i) {{
        int ir = idx_map[i];
        for (int j = 0; j <= i; ++j) {{
            int jc = idx_map[j];
            real_t sum = ws_A[(ir * FS_MAX_C + jc) * wsB + tid];
            if (i == j) sum += damp;
            for (int m = 0; m < j; ++m) {{
                sum -= ws_L[(i * FS_MAX_C + m) * wsB + tid] * ws_L[(j * FS_MAX_C + m) * wsB + tid];
            }}
            if (i == j) {{
                if (!(sum > R(1e-18))) return false;
                ws_L[(i * FS_MAX_C + i) * wsB + tid] = r_sqrt(sum);
            }} else {{
                ws_L[(i * FS_MAX_C + j) * wsB + tid] = sum / ws_L[(j * FS_MAX_C + j) * wsB + tid];
            }}
        }}
    }}
    for (int i = 0; i < k_act; ++i) {{
        real_t s = b_red[i];
        for (int m = 0; m < i; ++m) s -= ws_L[(i * FS_MAX_C + m) * wsB + tid] * x_red[m];
        x_red[i] = s / ws_L[(i * FS_MAX_C + i) * wsB + tid];
    }}
    for (int i = k_act - 1; i >= 0; --i) {{
        real_t s = x_red[i];
        for (int m = i + 1; m < k_act; ++m) s -= ws_L[(m * FS_MAX_C + i) * wsB + tid] * x_red[m];
        x_red[i] = s / ws_L[(i * FS_MAX_C + i) * wsB + tid];
    }}
    return true;
}}

__device__ __noinline__ bool fs_newton_normal_solve(
    FsContactBuf* cb, int n_c,
    real_t qd_cur[FS_NV],
    const real_t* __restrict__ ws_J,
    const real_t* __restrict__ ws_Z,
    const real_t* __restrict__ ws_A,
    real_t* __restrict__ ws_L,
    int wsB, int tid
) {{
    real_t res[FS_MAX_C], lam_old[FS_MAX_C], dlam[FS_MAX_C];
    bool active[FS_MAX_C];
    for (int i = 0; i < n_c; ++i) {{
        int ibase = i * FS_CONDIM * FS_NV_RAW;
        real_t vn = fs_row_anc_dot(cb->body[i], ibase, wsB, tid, ws_J, qd_cur);
        real_t ln = cb->lam[i * 3 + 0];
        lam_old[i] = ln;
        real_t r_i = cb->bias[i] - vn;
#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
        if (cb->use_sr[i] != 0) r_i -= cb->r_reg[i] * ln;
#endif
        res[i] = r_i;
        dlam[i] = R(0.0);
        active[i] = true;
    }}
    const int max_passes = (n_c * 2 + 4 < 24) ? (n_c * 2 + 4) : 24;
    int last_dropped = -1;
    bool solved = true;
    for (int pass = 0; pass < max_passes; ++pass) {{
        int idx_map[FS_MAX_C];
        real_t b_red[FS_MAX_C], x_red[FS_MAX_C];
        int k_act = 0;
        for (int i = 0; i < n_c; ++i) {{
            if (active[i]) idx_map[k_act++] = i;
            else dlam[i] = -lam_old[i];
        }}
        if (k_act > 0) {{
            real_t tr = R(0.0);
            for (int r = 0; r < k_act; ++r) {{
                int ir = idx_map[r];
                real_t br = res[ir];
                for (int j = 0; j < n_c; ++j) {{
                    if (!active[j]) br -= ws_A[(ir * FS_MAX_C + j) * wsB + tid] * (-lam_old[j]);
                }}
                b_red[r] = br;
                tr += ws_A[(ir * FS_MAX_C + ir) * wsB + tid];
            }}
            real_t avg_diag = tr / (real_t)k_act;
            bool ok = fs_chol_solve_ws(k_act, idx_map, R(0.0), b_red, x_red, ws_A, ws_L, wsB, tid);
            if (!ok) {{
                real_t damp1 = r_max(R(1e-6) * avg_diag, R(1e-7));
                ok = fs_chol_solve_ws(k_act, idx_map, damp1, b_red, x_red, ws_A, ws_L, wsB, tid);
            }}
            if (!ok) {{
                real_t damp2 = r_max(R(1e-3) * avg_diag, R(1e-4));
                ok = fs_chol_solve_ws(k_act, idx_map, damp2, b_red, x_red, ws_A, ws_L, wsB, tid);
            }}
            if (!ok) {{ solved = false; break; }}
            for (int r = 0; r < k_act; ++r) dlam[idx_map[r]] = x_red[r];
        }}

        int bad_primal = -1;
        real_t min_lam = -R(1e-9);
        for (int i = 0; i < n_c; ++i) {{
            if (!active[i]) continue;
            real_t lnew = lam_old[i] + dlam[i];
            if (lnew < min_lam) {{
                min_lam = lnew;
                bad_primal = i;
            }}
        }}
        if (bad_primal >= 0) {{
            active[bad_primal] = false;
            last_dropped = bad_primal;
            continue;
        }}

        int bad_dual = -1;
        real_t min_grad = R(0.0);
        for (int i = 0; i < n_c; ++i) {{
            if (active[i] || i == last_dropped) continue;
            real_t g = -res[i];
            for (int j = 0; j < n_c; ++j) g += ws_A[(i * FS_MAX_C + j) * wsB + tid] * dlam[j];
            real_t thr = -R(1e-7) * r_max(R(1.0), r_abs(res[i]));
            if (g < thr && g < min_grad) {{
                min_grad = g;
                bad_dual = i;
            }}
        }}
        if (bad_dual >= 0) {{
            active[bad_dual] = true;
            last_dropped = -1;
            continue;
        }}
        break;
    }}
    if (!solved) return false;
    for (int i = 0; i < n_c; ++i) {{
        real_t ln_new = r_max(lam_old[i] + dlam[i], R(0.0));
        real_t dn = ln_new - lam_old[i];
        if (dn != R(0.0)) {{
            cb->lam[i * 3 + 0] = ln_new;
            int ibase = i * FS_CONDIM * FS_NV_RAW;
            for (int k = 0; k < FS_NV_RAW; ++k) {{
                qd_cur[k] += dn * ws_Z[(ibase + k) * wsB + tid];
            }}
        }}
    }}
    return true;
}}
#endif

#if FS_HAS_BEAMS
__device__ __noinline__ void fs_add_contact(
#else
__device__ __forceinline__ void fs_add_contact(
#endif
    FsContactBuf* cb,
    int body_id, int foot_id, int site_id,
    int cid, int sub_id, int mat_id,
    const real_t p_con[3], const real_t n_w[3],
    real_t pen, real_t muc, real_t rest_c,
    real_t erp, real_t cfm, real_t h_step, real_t inv_h, real_t max_bvel,
    const real_t* __restrict__ mat_mu_table,
    const real_t* __restrict__ mat_props_table,
    const real_t p_w[FS_NB * 3],
    const real_t R_w[FS_NB * 9],
    const real_t E_rel[FS_NB * 9],
    const real_t r_rel[FS_NB * 3],
    const real_t L_vals[FS_NNZ_L],
    const real_t D_vec[FS_NV],
    const real_t qd[FS_NV],
    const real_t qd_cur[FS_NV],
    real_t* __restrict__ ws_J,
    real_t* __restrict__ ws_Z,
    int tid, int wsB
) {{
    int slot = cb->n_c;
    bool replaced = false;
    if (slot >= FS_MAX_C) {{
        int worst = -1;
        real_t worst_score = R(1e30);
        for (int s = 0; s < FS_MAX_C; ++s) {{
            real_t sc = (cb->foot[s] >= 0 ? R(1e6) : R(0.0)) + cb->pen[s];
            if (sc < worst_score) {{ worst_score = sc; worst = s; }}
        }}
        real_t my_score = (foot_id >= 0 ? R(1e6) : R(0.0)) + pen;
        if (worst < 0 || my_score <= worst_score) return;
        slot = worst;
        replaced = true;
    }} else {{
        cb->n_c = slot + 1;
    }}

    real_t t1[3], t2[3];
#if FS_HAS_MAT_PROPS
    fs_contact_tangent_basis_aniso(n_w, R_w + body_id * 9, t1, t2);
#else
    fs_contact_tangent_basis(n_w, t1, t2);
#endif
    real_t J0[FS_NV], J1[FS_NV], J2[FS_NV];
    fs_point_contact_jacobian(body_id, p_con, n_w, t1, t2, p_w, R_w, E_rel, r_rel, J0, J1, J2);
    real_t Z0[FS_NV], Z1[FS_NV], Z2[FS_NV];
    fs_ltdl_solve3(L_vals, D_vec, J0, J1, J2, Z0, Z1, Z2);

    real_t w00 = R(0.0), w01 = R(0.0), w02 = R(0.0);
    real_t w11 = R(0.0), w12 = R(0.0), w22 = R(0.0);
    real_t vn_pre = R(0.0), vf0 = R(0.0), vf1 = R(0.0), vf2 = R(0.0);
    int base = slot * FS_CONDIM * FS_NV_RAW;
    bool use_fast = cb->fast_ok && (!replaced) && (slot < FS_FAST_C) && (cb->n_c <= FS_FAST_C);
    if (!use_fast && cb->fast_ok) {{
        cb->fast_ok = false;
        int n_backfill = replaced ? cb->n_c : slot;
        for (int prev = 0; prev < n_backfill; ++prev) {{
            if (replaced && prev == slot) continue;
            real_t pJ0[FS_NV], pJ1[FS_NV], pJ2[FS_NV];
            fs_point_contact_jacobian(
                cb->body[prev], cb->p_fast + prev * 3,
                cb->n + prev * 3, cb->t1 + prev * 3, cb->t2 + prev * 3,
                p_w, R_w, E_rel, r_rel, pJ0, pJ1, pJ2
            );
            int pbase = prev * FS_CONDIM * FS_NV_RAW;
            for (int k = 0; k < FS_NV_RAW; ++k) {{
                ws_J[(pbase + 0 * FS_NV_RAW + k) * wsB + tid] = pJ0[k];
                ws_J[(pbase + 1 * FS_NV_RAW + k) * wsB + tid] = pJ1[k];
                ws_J[(pbase + 2 * FS_NV_RAW + k) * wsB + tid] = pJ2[k];
            }}
        }}
    }}

    for (int k = 0; k < FS_NV_RAW; ++k) {{
        real_t j0k = J0[k], j1k = J1[k], j2k = J2[k];
        real_t z0k = Z0[k], z1k = Z1[k], z2k = Z2[k];
        if (!cb->fast_ok) {{
            ws_J[(base + 0 * FS_NV_RAW + k) * wsB + tid] = j0k;
            ws_J[(base + 1 * FS_NV_RAW + k) * wsB + tid] = j1k;
            ws_J[(base + 2 * FS_NV_RAW + k) * wsB + tid] = j2k;
        }}
        ws_Z[(base + 0 * FS_NV_RAW + k) * wsB + tid] = z0k;
        ws_Z[(base + 1 * FS_NV_RAW + k) * wsB + tid] = z1k;
        ws_Z[(base + 2 * FS_NV_RAW + k) * wsB + tid] = z2k;
        w00 += j0k * z0k;
        w01 += j0k * z1k;
        w02 += j0k * z2k;
        w11 += j1k * z1k;
        w12 += j1k * z2k;
        w22 += j2k * z2k;
        vn_pre += j0k * qd[k];
        vf0 += j0k * qd_cur[k];
        vf1 += j1k * qd_cur[k];
        vf2 += j2k * qd_cur[k];
    }}

    if (cb->fast_ok) {{
        cb->p_fast[slot*3+0] = p_con[0]; cb->p_fast[slot*3+1] = p_con[1]; cb->p_fast[slot*3+2] = p_con[2];
        int r0 = slot * 3;
        cb->v_free_fast[r0 + 0] = vf0;
        cb->v_free_fast[r0 + 1] = vf1;
        cb->v_free_fast[r0 + 2] = vf2;
        cb->W_fast[tri_idx(r0 + 0, r0 + 0)] = w00;
        cb->W_fast[tri_idx(r0 + 1, r0 + 0)] = w01;
        cb->W_fast[tri_idx(r0 + 1, r0 + 1)] = w11;
        cb->W_fast[tri_idx(r0 + 2, r0 + 0)] = w02;
        cb->W_fast[tri_idx(r0 + 2, r0 + 1)] = w12;
        cb->W_fast[tri_idx(r0 + 2, r0 + 2)] = w22;
        for (int prev = 0; prev < slot; ++prev) {{
            int pbase = prev * FS_CONDIM * FS_NV_RAW;
            int c0 = prev * 3;
            real_t b00=R(0.0), b01=R(0.0), b02=R(0.0);
            real_t b10=R(0.0), b11=R(0.0), b12=R(0.0);
            real_t b20=R(0.0), b21=R(0.0), b22=R(0.0);
            for (int k = 0; k < FS_NV_RAW; ++k) {{
                real_t j0k = J0[k], j1k = J1[k], j2k = J2[k];
                if (j0k == R(0.0) && j1k == R(0.0) && j2k == R(0.0)) continue;
                real_t pz0 = ws_Z[(pbase + 0 * FS_NV_RAW + k) * wsB + tid];
                real_t pz1 = ws_Z[(pbase + 1 * FS_NV_RAW + k) * wsB + tid];
                real_t pz2 = ws_Z[(pbase + 2 * FS_NV_RAW + k) * wsB + tid];
                b00 += j0k * pz0; b01 += j0k * pz1; b02 += j0k * pz2;
                b10 += j1k * pz0; b11 += j1k * pz1; b12 += j1k * pz2;
                b20 += j2k * pz0; b21 += j2k * pz1; b22 += j2k * pz2;
            }}
            cb->W_fast[tri_idx(r0 + 0, c0 + 0)] = b00; cb->W_fast[tri_idx(r0 + 0, c0 + 1)] = b01; cb->W_fast[tri_idx(r0 + 0, c0 + 2)] = b02;
            cb->W_fast[tri_idx(r0 + 1, c0 + 0)] = b10; cb->W_fast[tri_idx(r0 + 1, c0 + 1)] = b11; cb->W_fast[tri_idx(r0 + 1, c0 + 2)] = b12;
            cb->W_fast[tri_idx(r0 + 2, c0 + 0)] = b20; cb->W_fast[tri_idx(r0 + 2, c0 + 1)] = b21; cb->W_fast[tri_idx(r0 + 2, c0 + 2)] = b22;
        }}
    }}

#if FS_CONDIM >= 4
    {{
        real_t va[FS_NV];
        fs_ang_contact_row(body_id, n_w, R_w, E_rel, r_rel, va);
        for (int k = 0; k < FS_NV_RAW; ++k) ws_J[(base + 3 * FS_NV_RAW + k) * wsB + tid] = va[k];
        fs_ltdl_solve(L_vals, D_vec, va, va);
        real_t wss = R(0.0);
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            ws_Z[(base + 3 * FS_NV_RAW + k) * wsB + tid] = va[k];
            wss += ws_J[(base + 3 * FS_NV_RAW + k) * wsB + tid] * va[k];
        }}
        cb->W_ang[slot * 4 + 0] = wss;
        cb->W_ang[slot * 4 + 1] = R(0.0);
        cb->W_ang[slot * 4 + 2] = R(0.0);
        cb->W_ang[slot * 4 + 3] = R(0.0);
        cb->lam_ang[slot * 3 + 0] = R(0.0);
        cb->lam_ang[slot * 3 + 1] = R(0.0);
        cb->lam_ang[slot * 3 + 2] = R(0.0);
    }}
#endif
#if FS_CONDIM >= 6
    {{
        real_t va[FS_NV];
        fs_ang_contact_row(body_id, t1, R_w, E_rel, r_rel, va);
        for (int k = 0; k < FS_NV_RAW; ++k) ws_J[(base + 4 * FS_NV_RAW + k) * wsB + tid] = va[k];
        fs_ltdl_solve(L_vals, D_vec, va, va);
        for (int k = 0; k < FS_NV_RAW; ++k) ws_Z[(base + 4 * FS_NV_RAW + k) * wsB + tid] = va[k];
        fs_ang_contact_row(body_id, t2, R_w, E_rel, r_rel, va);
        for (int k = 0; k < FS_NV_RAW; ++k) ws_J[(base + 5 * FS_NV_RAW + k) * wsB + tid] = va[k];
        fs_ltdl_solve(L_vals, D_vec, va, va);
        real_t wr11 = R(0.0), wr12 = R(0.0), wr22 = R(0.0);
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            real_t j1k = ws_J[(base + 4 * FS_NV_RAW + k) * wsB + tid];
            real_t z1k = ws_Z[(base + 4 * FS_NV_RAW + k) * wsB + tid];
            real_t j2k = ws_J[(base + 5 * FS_NV_RAW + k) * wsB + tid];
            ws_Z[(base + 5 * FS_NV_RAW + k) * wsB + tid] = va[k];
            wr11 += j1k * z1k;
            wr12 += j1k * va[k];
            wr22 += j2k * va[k];
        }}
        cb->W_ang[slot * 4 + 1] = wr11;
        cb->W_ang[slot * 4 + 2] = wr12;
        cb->W_ang[slot * 4 + 3] = wr22;
    }}
#endif

    real_t rest_eff = rest_c;
    real_t mu_eff = muc;
#if FS_HAS_MAT_PROPS
    int mid = (mat_id < 0) ? 0 : ((mat_id >= FS_NMATS) ? (FS_NMATS - 1) : mat_id);
    const real_t* mp = mat_props_table + mid * 6;
    mu_eff = muc * mp[0];
    real_t mu_rev_eff = muc * mp[1];
    real_t mu_lat_eff = muc * mp[2];
    real_t mat_sr0 = mp[3];
    real_t mat_sr1 = mp[4];
    rest_eff = r_max(rest_c, r_max(mp[5], R(0.0)));
#else
    mu_eff = muc * fs_mat_mu(mat_mu_table, mat_id);
#endif

#if FS_SPLIT_IMPULSE
    real_t v_rest = (rest_eff > R(0.0) && vn_pre < R(-0.05) && (pen > vn_pre / inv_h)) ? (-rest_eff * vn_pre) : R(0.0);
#else
    real_t v_rest = (rest_eff > R(0.0) && vn_pre < R(-0.5) && (pen > vn_pre * h_step)) ? (-rest_eff * vn_pre) : R(0.0);
#endif

#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
    real_t sr0_c = FS_SOLREF_0, sr1_c = FS_SOLREF_1;
    bool use_sr_c = (FS_USE_SOLREF != 0);
#if FS_HAS_MAT_PROPS
    if (mat_sr0 != R(0.0)) {{
        sr0_c = mat_sr0;
        sr1_c = (mat_sr1 != R(0.0)) ? mat_sr1 : R(1.0);
        use_sr_c = true;
    }}
#endif
    real_t r_reg_c = cfm;
    real_t bias = R(0.0);
    if (use_sr_c && pen >= R(0.0)) {{
        real_t d_min = FS_SOLIMP_DMIN, d_max = FS_SOLIMP_DMAX;
        real_t x_imp = (FS_SOLIMP_WIDTH > R(1e-9)) ? r_clamp(pen / FS_SOLIMP_WIDTH, R(0.0), R(1.0)) : R(1.0);
        real_t p_imp = FS_SOLIMP_POW;
        real_t m_imp = r_clamp(FS_SOLIMP_MID, R(1e-4), R(1.0) - R(1e-4));
        real_t y_imp;
        if (r_abs(p_imp - R(1.0)) < R(1e-6)) {{
            y_imp = x_imp;
        }} else if (x_imp <= R(0.0)) {{
            y_imp = R(0.0);
        }} else if (x_imp >= R(1.0)) {{
            y_imp = R(1.0);
        }} else if (x_imp <= m_imp) {{
            y_imp = r_pow(x_imp, p_imp) / r_max(r_pow(m_imp, p_imp - R(1.0)), R(1e-12));
        }} else {{
            y_imp = R(1.0) - r_pow(R(1.0) - x_imp, p_imp) / r_max(r_pow(R(1.0) - m_imp, p_imp - R(1.0)), R(1e-12));
        }}
        real_t d_val = r_clamp(d_min + y_imp * (d_max - d_min), R(1e-4), R(1.0) - R(1e-4));
        real_t k_imp = R(0.0), b_imp = R(0.0);
        if (sr0_c > R(0.0) && sr1_c > R(0.0)) {{
            b_imp = R(2.0) / (d_max * sr0_c);
            k_imp = R(1.0) / (d_max * d_max * sr0_c * sr0_c * sr1_c * sr1_c);
        }} else {{
            k_imp = (sr0_c < R(0.0)) ? (-sr0_c / (d_max * d_max)) : R(0.0);
            b_imp = (sr1_c < R(0.0)) ? (-sr1_c / d_max) : R(0.0);
        }}
        r_reg_c = ((R(1.0) - d_val) / d_val) * r_max(w00, R(1e-9)) + cfm;
#if FS_SPLIT_IMPULSE
        bias = v_rest;
#else
        real_t v_sd = (vn_pre + h_step * k_imp * pen) / (R(1.0) + h_step * b_imp + h_step * h_step * k_imp);
        bias = r_min(v_sd, max_bvel);
        if (v_rest > R(0.0)) bias = r_max(bias, v_rest);
#endif
    }} else {{
#if FS_SPLIT_IMPULSE
        bias = (pen >= R(0.0)) ? r_max(R(0.0), v_rest) : r_max(pen * inv_h, v_rest);
#else
        bias = (pen > R(0.0)) ? r_max(r_min(erp * pen * inv_h, max_bvel), v_rest) : ((v_rest > R(0.0)) ? v_rest : (pen * inv_h));
#endif
    }}
    cb->r_reg[slot] = r_reg_c;
    cb->use_sr[slot] = (use_sr_c && pen >= R(0.0)) ? 1 : 0;
#else
    real_t r_reg_c = cfm;
#if FS_SPLIT_IMPULSE
    real_t bias = (pen >= R(0.0)) ? r_max(R(0.0), v_rest) : r_max(pen * inv_h, v_rest);
#else
    real_t bias = (pen > R(0.0)) ? r_max(r_min(erp * pen * inv_h, max_bvel), v_rest) : ((v_rest > R(0.0)) ? v_rest : (pen * inv_h));
#endif
#endif

    cb->body[slot] = body_id;
    cb->foot[slot] = foot_id;
    cb->site[slot] = site_id;
    cb->n[slot*3+0] = n_w[0]; cb->n[slot*3+1] = n_w[1]; cb->n[slot*3+2] = n_w[2];
    cb->t1[slot*3+0] = t1[0]; cb->t1[slot*3+1] = t1[1]; cb->t1[slot*3+2] = t1[2];
    cb->t2[slot*3+0] = t2[0]; cb->t2[slot*3+1] = t2[1]; cb->t2[slot*3+2] = t2[2];
    cb->mu[slot] = mu_eff;
#if FS_HAS_MAT_PROPS
    cb->mu_rev[slot] = mu_rev_eff;
    cb->mu_lat[slot] = mu_lat_eff;
#endif
#if FS_WARM_ENABLED
    cb->key[slot] = fs_pack_warm_key(body_id, cid, sub_id, mat_id, p_con);
#endif
    cb->pen[slot] = pen;
    cb->bias[slot] = bias;
    cb->W[slot*4+0] = w00 + r_reg_c;
    cb->W[slot*4+1] = w11;
    cb->W[slot*4+2] = w12;
    cb->W[slot*4+3] = w22;
    cb->lam[slot*3+0] = R(0.0);
    cb->lam[slot*3+1] = R(0.0);
    cb->lam[slot*3+2] = R(0.0);
}}

#if FS_GOLDEN_ITERS > 0
#if FS_HAS_BEAMS
__device__ __noinline__ void fs_capsule_golden_refine(
#else
__device__ __forceinline__ void fs_capsule_golden_refine(
#endif
    const real_t pa_w[3], const real_t pb_w[3], real_t best_u,
    const real_t* __restrict__ sdf_buf,
    SdfHit* best_h_inout, real_t best_pt_inout[3]
) {{
    SdfHit best_h = *best_h_inout;
    real_t best_pt[3] = {{best_pt_inout[0], best_pt_inout[1], best_pt_inout[2]}};
    real_t u_lo = r_max(R(0.0), best_u - R(0.25));
    real_t u_hi = r_min(R(1.0), best_u + R(0.25));
    const real_t gr = R(0.6180339887498949);
    real_t u1 = u_hi - gr * (u_hi - u_lo);
    real_t u2 = u_lo + gr * (u_hi - u_lo);
    real_t p1[3] = {{
        (R(1.0) - u1)*pa_w[0] + u1*pb_w[0],
        (R(1.0) - u1)*pa_w[1] + u1*pb_w[1],
        (R(1.0) - u1)*pa_w[2] + u1*pb_w[2],
    }};
    real_t p2[3] = {{
        (R(1.0) - u2)*pa_w[0] + u2*pb_w[0],
        (R(1.0) - u2)*pa_w[1] + u2*pb_w[1],
        (R(1.0) - u2)*pa_w[2] + u2*pb_w[2],
    }};
    SdfHit h1 = sdf_world_query(p1[0], p1[1], p1[2], sdf_buf);
    SdfHit h2 = sdf_world_query(p2[0], p2[1], p2[2], sdf_buf);
    if (h1.phi < best_h.phi) {{ best_h = h1; best_pt[0] = p1[0]; best_pt[1] = p1[1]; best_pt[2] = p1[2]; }}
    if (h2.phi < best_h.phi) {{ best_h = h2; best_pt[0] = p2[0]; best_pt[1] = p2[1]; best_pt[2] = p2[2]; }}
    #pragma unroll 1
    for (int gi = 0; gi < FS_GOLDEN_ITERS; ++gi) {{
        bool go_left = (h1.phi < h2.phi);
        if (go_left) {{
            u_hi = u2; u2 = u1; h2 = h1;
            u1 = u_hi - gr * (u_hi - u_lo);
        }} else {{
            u_lo = u1; u1 = u2; h1 = h2;
            u2 = u_lo + gr * (u_hi - u_lo);
        }}
        real_t ux = go_left ? u1 : u2;
        real_t px[3] = {{
            (R(1.0) - ux)*pa_w[0] + ux*pb_w[0],
            (R(1.0) - ux)*pa_w[1] + ux*pb_w[1],
            (R(1.0) - ux)*pa_w[2] + ux*pb_w[2],
        }};
        SdfHit hx = sdf_world_query(px[0], px[1], px[2], sdf_buf);
        if (hx.phi < best_h.phi) {{ best_h = hx; best_pt[0] = px[0]; best_pt[1] = px[1]; best_pt[2] = px[2]; }}
        if (go_left) h1 = hx;
        else h2 = hx;
    }}
    *best_h_inout = best_h;
    best_pt_inout[0] = best_pt[0];
    best_pt_inout[1] = best_pt[1];
    best_pt_inout[2] = best_pt[2];
}}
#endif
#endif

__device__ __forceinline__ void fs_write_world_xv(
    int e, int S,
    const real_t p_w[FS_NB * 3],
    const real_t q_w[FS_NB * 4],
    const real_t R_w[FS_NB * 9],
    const real_t v_b[FS_NB * 6],
    real_t* __restrict__ x_soa,
    real_t* __restrict__ v_soa
) {{
    for (int b = 0; b < FS_NB; ++b) {{
        int gb = FS_TREE_TO_GRAPH[b];
        const real_t* Rb = R_w + b * 9;
        const real_t* pb = p_w + b * 3;
        const real_t* qb = q_w + b * 4;
        const real_t* vb = v_b + b * 6;
        real_t ww[3], vw_sim[3];
        fs_mat3_mul_vec(Rb, vb, ww);
        fs_mat3_mul_vec(Rb, vb + 3, vw_sim);
#if FS_HAS_ANCHOR_B
        real_t ab_w[3], wxab[3];
        fs_mat3_mul_vec(Rb, FS_ANCHOR_B + b * 3, ab_w);
        cross3(ww, ab_w, wxab);
        x_soa[(gb * 7 + 0) * S + e] = pb[0] - ab_w[0];
        x_soa[(gb * 7 + 1) * S + e] = pb[1] - ab_w[1];
        x_soa[(gb * 7 + 2) * S + e] = pb[2] - ab_w[2];
        v_soa[(gb * 6 + 0) * S + e] = vw_sim[0] - wxab[0];
        v_soa[(gb * 6 + 1) * S + e] = vw_sim[1] - wxab[1];
        v_soa[(gb * 6 + 2) * S + e] = vw_sim[2] - wxab[2];
#else
        x_soa[(gb * 7 + 0) * S + e] = pb[0];
        x_soa[(gb * 7 + 1) * S + e] = pb[1];
        x_soa[(gb * 7 + 2) * S + e] = pb[2];
        v_soa[(gb * 6 + 0) * S + e] = vw_sim[0];
        v_soa[(gb * 6 + 1) * S + e] = vw_sim[1];
        v_soa[(gb * 6 + 2) * S + e] = vw_sim[2];
#endif
        x_soa[(gb * 7 + 3) * S + e] = qb[0];
        x_soa[(gb * 7 + 4) * S + e] = qb[1];
        x_soa[(gb * 7 + 5) * S + e] = qb[2];
        x_soa[(gb * 7 + 6) * S + e] = qb[3];
        v_soa[(gb * 6 + 3) * S + e] = ww[0];
        v_soa[(gb * 6 + 4) * S + e] = ww[1];
        v_soa[(gb * 6 + 5) * S + e] = ww[2];
    }}
}}

// ---------------------------------------------------------------------------
// Kernel 1: Selective / Full GPU Reset (Zero Host Sync)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(FS_BLOCK_THREADS) void featherstone_reset_kernel(
    int B, int S,
    const uint8_t* __restrict__ mask,
    const real_t* __restrict__ beam_rest_int,
    real_t* __restrict__ q_soa,
    real_t* __restrict__ qd_soa,
    real_t* __restrict__ q_tgt_soa,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ v_soa,
    real_t* __restrict__ jpos_soa,
    real_t* __restrict__ jvel_soa,
    real_t* __restrict__ jtrq_soa,
    real_t* __restrict__ all_jtrq_soa,
    real_t* __restrict__ foot_f_soa,
    real_t* __restrict__ body_f_soa,
    real_t* __restrict__ body_col_f_soa,
    real_t* __restrict__ site_norm_soa,
    uint8_t* __restrict__ failed_mask,
    int64_t* __restrict__ warm_key,
    real_t* __restrict__ warm_lam
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    if (mask != nullptr && mask[e] == 0) return;

    real_t q[FS_NQ], qd[FS_NV];
    for (int k = 0; k < FS_NQ_RAW; ++k) {{
        q[k] = FS_Q_DEFAULT[k];
        q_soa[k * S + e] = q[k];
    }}
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        qd[k] = R(0.0);
        qd_soa[k * S + e] = R(0.0);
    }}
    for (int a = 0; a < FS_NACT; ++a) {{
        real_t ad = FS_ACT_DEFAULT[a];
        q_tgt_soa[a * S + e] = ad;
        jpos_soa[a * S + e] = ad;
        jvel_soa[a * S + e] = R(0.0);
        jtrq_soa[a * S + e] = R(0.0);
    }}
    for (int j = 0; j < FS_NJNT_GRAPH; ++j) all_jtrq_soa[j * S + e] = R(0.0);
    for (int fi = 0; fi < FS_NFEET; ++fi) {{
        foot_f_soa[(fi * 3 + 0) * S + e] = R(0.0);
        foot_f_soa[(fi * 3 + 1) * S + e] = R(0.0);
        foot_f_soa[(fi * 3 + 2) * S + e] = R(0.0);
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        for (int c = 0; c < 3; ++c) {{
            body_f_soa[(b * 3 + c) * S + e] = R(0.0);
            body_col_f_soa[(b * 3 + c) * S + e] = R(0.0);
        }}
    }}
    for (int m = 0; m < FS_NSITES; ++m) site_norm_soa[m * S + e] = R(0.0);

    FsFkBuf fkb;
    fs_fk<true>(q, qd, fkb.p_w, fkb.q_w, fkb.R_w, fkb.E_rel, fkb.r_rel, fkb.v_b);
    fs_write_world_xv(e, S, fkb.p_w, fkb.q_w, fkb.R_w, fkb.v_b, x_soa, v_soa);

#if FS_HAS_BEAMS && FS_NINT > 0
    for (int ii = 0; ii < FS_NINT; ++ii) {{
        int d = FS_NB + ii;
        for (int c = 0; c < 7; ++c) x_soa[(d * 7 + c) * S + e] = beam_rest_int[ii * 7 + c];
        for (int c = 0; c < 6; ++c) v_soa[(d * 6 + c) * S + e] = R(0.0);
    }}
#endif
#if FS_WARM_ENABLED
    if (warm_key != nullptr && warm_lam != nullptr) {{
        for (int c = 0; c < FS_MAX_C; ++c) {{
            warm_key[c * S + e] = 0;
            warm_lam[(c * 3 + 0) * S + e] = R(0.0);
            warm_lam[(c * 3 + 1) * S + e] = R(0.0);
            warm_lam[(c * 3 + 2) * S + e] = R(0.0);
        }}
    }}
#endif
    failed_mask[e] = 0;
}}

// ---------------------------------------------------------------------------
// Kernel 2: Fast FK Sync Kernel (after direct q/qd mutation)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(FS_BLOCK_THREADS) void featherstone_fk_kernel(
    int B, int S,
    const real_t* __restrict__ q_soa,
    const real_t* __restrict__ qd_soa,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ v_soa,
    real_t* __restrict__ jpos_soa,
    real_t* __restrict__ jvel_soa
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    real_t q[FS_NQ], qd[FS_NV];
    for (int k = 0; k < FS_NQ_RAW; ++k) q[k] = q_soa[k * S + e];
    for (int k = 0; k < FS_NV_RAW; ++k) qd[k] = qd_soa[k * S + e];
    FsFkBuf fkb;
    fs_fk<true>(q, qd, fkb.p_w, fkb.q_w, fkb.R_w, fkb.E_rel, fkb.r_rel, fkb.v_b);
    fs_write_world_xv(e, S, fkb.p_w, fkb.q_w, fkb.R_w, fkb.v_b, x_soa, v_soa);
    for (int a = 0; a < FS_NACT; ++a) {{
        int qa = FS_Q_OF_ACT[a];
        int va = FS_V_OF_ACT[a];
        jpos_soa[a * S + e] = (qa >= 0) ? q[qa] : R(0.0);
        jvel_soa[a * S + e] = (va >= 0) ? qd[va] : R(0.0);
    }}
}}

// ---------------------------------------------------------------------------
// Kernel 3: Exact FP64/FP32 Diagnostics Kernel (FK, RNEA, CRBA, Sparse LTDL)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(FS_BLOCK_THREADS) void featherstone_diagnostics_kernel(
    int B, int S,
    const real_t* __restrict__ q_soa,
    const real_t* __restrict__ qd_soa,
    const real_t* __restrict__ dr_mass_scale,
    const real_t* __restrict__ rhs_in,
    real_t* __restrict__ ws_Ic,
    real_t* __restrict__ out_x,
    real_t* __restrict__ out_v,
    real_t* __restrict__ out_c_bias,
    real_t* __restrict__ out_M_dense,
    real_t* __restrict__ out_solve
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    real_t q[FS_NQ], qd[FS_NV];
    for (int k = 0; k < FS_NQ_RAW; ++k) q[k] = q_soa[k * S + e];
    for (int k = 0; k < FS_NV_RAW; ++k) qd[k] = qd_soa[k * S + e];
    real_t m_sc = dr_mass_scale[e];

    FsFkBuf fkb;
    fs_fk<true>(q, qd, fkb.p_w, fkb.q_w, fkb.R_w, fkb.E_rel, fkb.r_rel, fkb.v_b);
    fs_write_world_xv(e, B, fkb.p_w, fkb.q_w, fkb.R_w, fkb.v_b, out_x, out_v);

    real_t c_bias[FS_NV];
    fs_rnea(qd, fkb.R_w, fkb.E_rel, fkb.r_rel, fkb.v_b, m_sc, c_bias);
    for (int k = 0; k < FS_NV_RAW; ++k) out_c_bias[e * FS_NV_RAW + k] = c_bias[k];

    real_t D_vec[FS_NV], L_vals[FS_NNZ_L];
    fs_crba_sparse(fkb.E_rel, fkb.r_rel, m_sc, ws_Ic, e, B, D_vec, L_vals);

    real_t* M_out = out_M_dense + e * (FS_NV_RAW * FS_NV_RAW);
    for (int k = 0; k < FS_NV_RAW * FS_NV_RAW; ++k) M_out[k] = R(0.0);
    for (int k = 0; k < FS_NV_RAW; ++k) {{
        M_out[k * FS_NV_RAW + k] = D_vec[k];
        int rs = FS_LTDL_ROW_PTR[k];
        int re = FS_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {{
            int i = FS_LTDL_COL_IDX[idx];
            M_out[k * FS_NV_RAW + i] = L_vals[idx];
            M_out[i * FS_NV_RAW + k] = L_vals[idx];
        }}
    }}

    if (rhs_in != nullptr && out_solve != nullptr) {{
        real_t rhs[FS_NV], sol[FS_NV];
        for (int k = 0; k < FS_NV_RAW; ++k) rhs[k] = rhs_in[e * FS_NV_RAW + k];
        if (fs_ltdl_factor(L_vals, D_vec)) {{
            fs_ltdl_solve(L_vals, D_vec, rhs, sol);
            for (int k = 0; k < FS_NV_RAW; ++k) out_solve[e * FS_NV_RAW + k] = sol[k];
        }}
    }}
}}

// ---------------------------------------------------------------------------
// Kernel 4: Fused Multi-Substep Hybrid Featherstone + Delassus PGS Kernel
// ---------------------------------------------------------------------------
#if !FG_USE_FP64 && !FS_HAS_BEAMS && (FS_CONTACT_SOLVER != FS_SOLVER_NEWTON)
extern "C" __global__ __launch_bounds__(FS_BLOCK_THREADS, 12) void featherstone_step_kernel(
#else
extern "C" __global__ __launch_bounds__(FS_BLOCK_THREADS) void featherstone_step_kernel(
#endif
    int B, int S, int env_offset, int wsB, int steps, real_t h_macro, real_t baked_dt,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ mat_mu_table,
    const real_t* __restrict__ mat_props_table,
    const int* __restrict__ beam_meta_i,
    const real_t* __restrict__ beam_static_f,
    const real_t* __restrict__ elem_static_f,
    const real_t* __restrict__ dr_mass_scale,
    const real_t* __restrict__ dr_mu_scale,
    const real_t* __restrict__ dr_kp_scale,
    const real_t* __restrict__ dr_kd_scale,
    const real_t* __restrict__ dr_beam_scale,
    real_t* __restrict__ q_soa,
    real_t* __restrict__ qd_soa,
    const real_t* __restrict__ q_tgt_soa,
    real_t* __restrict__ x_soa,
    real_t* __restrict__ v_soa,
    real_t* __restrict__ jpos_soa,
    real_t* __restrict__ jvel_soa,
    real_t* __restrict__ jtrq_soa,
    real_t* __restrict__ all_jtrq_soa,
    real_t* __restrict__ foot_f_soa,
    real_t* __restrict__ body_f_soa,
    real_t* __restrict__ body_col_f_soa,
    real_t* __restrict__ site_norm_soa,
    uint8_t* __restrict__ failed_mask,
    uint8_t* __restrict__ failed_any,
    real_t* __restrict__ ws_Ic,
    real_t* __restrict__ ws_J,
    real_t* __restrict__ ws_Z,
    real_t* __restrict__ ws_beam_z,
    real_t* __restrict__ ws_A,
    real_t* __restrict__ ws_L,
    int64_t* __restrict__ warm_key,
    real_t* __restrict__ warm_lam
) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= wsB) return;
    int e = env_offset + tid;
    if (e >= B) return;
    if (failed_mask[e] != 0) return;

    const real_t m_sc = dr_mass_scale[e];
    const real_t mu_sc = dr_mu_scale[e];
    const real_t kp_sc = dr_kp_scale[e];
    const real_t kd_sc = dr_kd_scale[e];
#if FS_HAS_BEAMS
    const real_t bm_sc = dr_beam_scale[e];
#endif

    real_t q[FS_NQ], qd[FS_NV], q_tgt[FS_NACT_ALLOC];
    for (int k = 0; k < FS_NQ_RAW; ++k) q[k] = q_soa[k * S + e];
    for (int k = 0; k < FS_NV_RAW; ++k) qd[k] = qd_soa[k * S + e];
    for (int a = 0; a < FS_NACT; ++a) q_tgt[a] = q_tgt_soa[a * S + e];

    FsFkBuf fkb;
    real_t* p_w = fkb.p_w;
    real_t* q_w = fkb.q_w;
    real_t* R_w = fkb.R_w;
    real_t* E_rel = fkb.E_rel;
    real_t* r_rel = fkb.r_rel;
    real_t* v_b = fkb.v_b;
    real_t last_foot_f[FS_NFEET_ALLOC * 3];
    real_t last_body_f[FS_NB * 3];
    real_t last_body_col_f[FS_NB * 3];
    real_t last_site_norm[FS_NSITES_ALLOC];
    real_t last_jtrq[FS_NACT_ALLOC];
    for (int fi = 0; fi < FS_NFEET; ++fi) {{
        last_foot_f[fi*3+0] = R(0.0); last_foot_f[fi*3+1] = R(0.0); last_foot_f[fi*3+2] = R(0.0);
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        for (int c = 0; c < 3; ++c) {{
            last_body_f[b*3+c] = R(0.0);
            last_body_col_f[b*3+c] = R(0.0);
        }}
    }}
    for (int m = 0; m < FS_NSITES; ++m) last_site_norm[m] = R(0.0);
    for (int a = 0; a < FS_NACT; ++a) last_jtrq[a] = R(0.0);

    const real_t erp = R({erp:.17g});
    const real_t cfm = R({cfm:.17g});
    const real_t margin = R({speculative_margin:.17g});
    const real_t max_bvel = R({max_baumgarte_vel:.17g});
    const int n_tgs = (FS_CONTACT_SOLVER == FS_SOLVER_TGS) ? FS_TGS_SUBSTEPS : 1;
    const int total_substeps = steps * n_tgs;
    const real_t h = h_macro / (real_t)n_tgs;
    const real_t inv_h = R(1.0) / h;
    const real_t macro_inv_tgs = R(1.0) / (real_t)n_tgs;
    const int macro_tail_start = (steps - 1) * n_tgs;

    bool env_failed = false;

    for (int step_i = 0; step_i < total_substeps; ++step_i) {{
        // 1. Forward Kinematics (skip quaternion computation unless hybrid beams need it)
        fs_fk<(FS_HAS_BEAMS != 0)>(q, qd, p_w, q_w, R_w, E_rel, r_rel, v_b);

        // 2. RNEA bias forces (Coriolis + gravity)
        real_t c_bias[FS_NV];
        fs_rnea(qd, R_w, E_rel, r_rel, v_b, m_sc, c_bias);

        // 3. CRBA directly into sparse (D_vec, L_vals)
        real_t D_vec[FS_NV], L_vals[FS_NNZ_L];
        fs_crba_sparse(E_rel, r_rel, m_sc, ws_Ic, tid, wsB, D_vec, L_vals);

        // Add joint armature to diagonal BEFORE forming momentum RHS: M_eff = M + diag(arm)
        for (int k = 0; k < FS_NV_RAW; ++k) D_vec[k] += FS_ARMATURE[k];

        // rhs = M_eff * qd - h * c_bias
        real_t rhs[FS_NV];
        for (int k = 0; k < FS_NV_RAW; ++k) rhs[k] = D_vec[k] * qd[k] - h * c_bias[k];
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            int rs = FS_LTDL_ROW_PTR[k];
            int re = FS_LTDL_ROW_PTR[k + 1];
            for (int idx = rs; idx < re; ++idx) {{
                int i = FS_LTDL_COL_IDX[idx];
                real_t m_ki = L_vals[idx];
                rhs[k] += m_ki * qd[i];
                rhs[i] += m_ki * qd[k];
            }}
        }}

        // 4. Implicit Joint PD + Speed-Derated Torque Saturation
        FsContactBuf cbuf;
        cbuf.n_c = 0;
        cbuf.n_lim = 0;
        cbuf.fast_ok = (FS_CONDIM == 3 && !FS_HAS_FRICLOSS && !FS_SPLIT_IMPULSE && !FS_HAS_MAT_PROPS && FS_CONTACT_SOLVER != FS_SOLVER_NEWTON);
#if FS_HAS_FRICLOSS
        cbuf.n_fric = 0;
#endif
        for (int b = 0; b < FS_NB; ++b) {{
            cbuf.j_unsat[b] = 0;
            cbuf.j_tau_sat[b] = R(0.0);
#if FS_HAS_SPHERICAL
            if (FS_JTYPE[b] == FS_J_SPH) {{
                int vo = FS_V_OFF[b];
                int qo = FS_Q_OFF[b];
                real_t kd = FS_KD[b] * kd_sc;
                real_t kp = FS_KP[b] * kp_sc;
                real_t diag_add = h * kd + h * h * kp;
                D_vec[vo + 0] += diag_add;
                D_vec[vo + 1] += diag_add;
                D_vec[vo + 2] += diag_add;
                if (kp > R(0.0)) {{
                    real_t q_raw[4] = {{q[qo+0], q[qo+1], q[qo+2], q[qo+3]}};
                    real_t qc[4], qr[4], qci[4], qe[4];
                    unit4(q_raw, qc);
                    real_t qr_raw[4] = {{FS_Q_DEFAULT[qo+0], FS_Q_DEFAULT[qo+1], FS_Q_DEFAULT[qo+2], FS_Q_DEFAULT[qo+3]}};
                    unit4(qr_raw, qr);
                    qconj(qc, qci);
                    qmul(qci, qr, qe);
                    if (qe[3] < R(0.0)) {{ qe[0] = -qe[0]; qe[1] = -qe[1]; qe[2] = -qe[2]; qe[3] = -qe[3]; }}
                    real_t vn = r_sqrt(qe[0]*qe[0] + qe[1]*qe[1] + qe[2]*qe[2]);
                    if (vn > R(1e-12)) {{
                        real_t sc = R(2.0) * r_atan2(vn, qe[3]) / vn;
                        rhs[vo + 0] += h * kp * qe[0] * sc;
                        rhs[vo + 1] += h * kp * qe[1] * sc;
                        rhs[vo + 2] += h * kp * qe[2] * sc;
                    }}
                }}
                continue;
            }}
#endif
            if (FS_NV_BODY[b] != 1) continue;
            int vo = FS_V_OFF[b];
            int qo = FS_Q_OFF[b];
            int aid = FS_ACT_OF_BODY[b];
            real_t kd = FS_KD[b] * kd_sc;
            if (aid >= 0) {{
                real_t kp = FS_KP[b] * kp_sc;
                real_t tgt = q_tgt[aid];
                real_t qk = q[qo];
                real_t qdk = qd[vo];
                real_t tau_pred = kp * (tgt - qk) - kd * qdk;
                real_t tlim = FS_TAU_MAX[b];
                real_t wlim = FS_OMEGA_MAX[b];
                real_t tcap = tlim;
                if (wlim > R(0.0) && tau_pred * qdk > R(0.0)) {{
                    tcap = tlim * r_clamp(R(1.0) - r_abs(qdk) / wlim, R(0.0), R(1.0));
                }}
                if (r_abs(tau_pred) <= tcap) {{
                    cbuf.j_unsat[b] = 1;
                    D_vec[vo] += h * kd + h * h * kp;
                    rhs[vo] += h * kp * (tgt - qk);
                }} else {{
                    real_t tsat = r_clamp(tau_pred, -tcap, tcap);
                    cbuf.j_tau_sat[b] = tsat;
                    D_vec[vo] += h * kd;
                    rhs[vo] += h * (tsat + kd * qdk);
                }}
            }} else {{
                D_vec[vo] += h * kd;
            }}
        }}

        // 5. Optional Hybrid Rigid-Flexible Beam 6x6 Block-Thomas Schur Projection
#if FS_HAS_BEAMS
        for (int s = 0; s < FS_NBEAMS; ++s) {{
            const int* bm = beam_meta_i + s * 6;
            int tb_a = bm[0], tb_b = bm[1], E_n = bm[2], elem_off = bm[3], int_off = bm[4], z_off = bm[5];
            bool is_cant = (tb_b < 0);
            const real_t* ca = beam_static_f + s * 16;
            const real_t* cb = ca + 7;
            real_t bm_ra = ca[14], bm_rb = ca[15];

            real_t x0[7], x1[7], v0[6], v1[6];
            fs_get_beam_node_xv(0, tb_a, tb_b, E_n, int_off, is_cant, e, S, p_w, q_w, R_w, v_b, x_soa, v_soa, x0, v0);
            fs_get_beam_node_xv(1, tb_a, tb_b, E_n, int_off, is_cant, e, S, p_w, q_w, R_w, v_b, x_soa, v_soa, x1, v1);
            const real_t* ef0 = elem_static_f + elem_off * 91;
            real_t r0_e[6], r1_e[6], A00[36], A01[36], A11[36];
            beam_elem_eval_26(
                x0, x1, v0, v1, FS_GRAV,
                ca, true, cb, (!is_cant && E_n == 1),
                ef0[0], ef0 + 1, ef0 + 13, ef0 + 39, ef0 + 65, h, baked_dt,
                bm_sc, bm_ra, bm_rb,
                r0_e, r1_e, A00, A01, A11
            );

            real_t endA_aa[36], endA_ab[36], endA_bb[36], endr_a[6], endr_b[6];
            if (!is_cant && E_n == 1) {{
                for (int k = 0; k < 36; ++k) {{ endA_aa[k] = A00[k]; endA_ab[k] = A01[k]; endA_bb[k] = A11[k]; }}
                for (int c = 0; c < 6; ++c) {{ endr_a[c] = r0_e[c]; endr_b[c] = r1_e[c]; }}
            }} else {{
                int m_int = is_cant ? E_n : (E_n - 1);
                real_t C_a[36], D_cur[36], r_cur[6];
                for (int k = 0; k < 36; ++k) {{ endA_aa[k] = A00[k]; C_a[k] = A01[k]; D_cur[k] = A11[k]; endA_ab[k] = R(0.0); endA_bb[k] = R(0.0); }}
                for (int c = 0; c < 6; ++c) {{ endr_a[c] = r0_e[c]; r_cur[c] = r1_e[c]; endr_b[c] = R(0.0); }}

                for (int ii = 0; ii < m_int; ++ii) {{
                    bool has_next = (!is_cant) || (ii < E_n - 1);
                    real_t r1_next[6], U_i[36], A11_next[36];
                    if (has_next) {{
                        real_t xa[7], xb[7], va[6], vb[6];
                        fs_get_beam_node_xv(ii + 1, tb_a, tb_b, E_n, int_off, is_cant, e, S, p_w, q_w, R_w, v_b, x_soa, v_soa, xa, va);
                        fs_get_beam_node_xv(ii + 2, tb_a, tb_b, E_n, int_off, is_cant, e, S, p_w, q_w, R_w, v_b, x_soa, v_soa, xb, vb);
                        const real_t* efn = elem_static_f + (elem_off + ii + 1) * 91;
                        real_t r0_next[6], A00_next[36];
                        beam_elem_eval_26(
                            xa, xb, va, vb, FS_GRAV,
                            ca, false, cb, (!is_cant && ii == m_int - 1),
                            efn[0], efn + 1, efn + 13, efn + 39, efn + 65, h, baked_dt,
                            bm_sc, bm_ra, bm_rb,
                            r0_next, r1_next, A00_next, U_i, A11_next
                        );
                        for (int c = 0; c < 6; ++c) r_cur[c] += r0_next[c];
                        for (int k = 0; k < 36; ++k) D_cur[k] += A00_next[k];
                        if (!is_cant && ii == m_int - 1) {{
                            for (int c = 0; c < 6; ++c) endr_b[c] += r1_next[c];
                        }}
                    }}
                    real_t L6[21];
                    if (!chol6_factor(D_cur, L6)) {{ env_failed = true; break; }}
                    real_t p_i[6], Q_a[36], Q_u[36];
                    chol6_solve_vec(L6, r_cur, p_i);
                    chol6_solve_mat6_trans(L6, C_a, Q_a);
                    if (has_next) chol6_solve_mat6(L6, U_i, Q_u);
                    else for (int k = 0; k < 36; ++k) Q_u[k] = R(0.0);

                    int zbase = (z_off + ii) * 78;
                    for (int c = 0; c < 6; ++c) ws_beam_z[(zbase + c) * wsB + tid] = p_i[c];
                    for (int k = 0; k < 36; ++k) ws_beam_z[(zbase + 6 + k) * wsB + tid] = Q_a[k];
                    if (has_next) for (int k = 0; k < 36; ++k) ws_beam_z[(zbase + 42 + k) * wsB + tid] = Q_u[k];

                    for (int r = 0; r < 6; ++r) {{
                        real_t acc = R(0.0);
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) acc += C_a[r * 6 + c] * p_i[c];
                        endr_a[r] -= acc;
                        for (int c = 0; c < 6; ++c) {{
                            real_t s6 = R(0.0);
                            #pragma unroll
                            for (int m = 0; m < 6; ++m) s6 += C_a[r * 6 + m] * Q_a[m * 6 + c];
                            endA_aa[r * 6 + c] -= s6;
                        }}
                    }}
                    if (ii < m_int - 1) {{
                        real_t C_next[36], UtQu[36];
                        for (int r = 0; r < 6; ++r) {{
                            for (int c = 0; c < 6; ++c) {{
                                real_t sc = R(0.0), su = R(0.0);
                                #pragma unroll
                                for (int m = 0; m < 6; ++m) {{
                                    sc += C_a[r * 6 + m] * Q_u[m * 6 + c];
                                    su += U_i[m * 6 + r] * Q_u[m * 6 + c];
                                }}
                                C_next[r * 6 + c] = -sc;
                                UtQu[r * 6 + c] = su;
                            }}
                        }}
                        for (int k = 0; k < 36; ++k) {{ C_a[k] = C_next[k]; D_cur[k] = A11_next[k] - UtQu[k]; }}
                        for (int r = 0; r < 6; ++r) {{
                            real_t acc = R(0.0);
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) acc += U_i[c * 6 + r] * p_i[c];
                            r_cur[r] = r1_next[r] - acc;
                        }}
                    }} else if (!is_cant) {{
                        for (int r = 0; r < 6; ++r) {{
                            real_t acc = R(0.0);
                            #pragma unroll
                            for (int c = 0; c < 6; ++c) acc += U_i[c * 6 + r] * p_i[c];
                            endr_b[r] -= acc;
                            for (int c = 0; c < 6; ++c) {{
                                real_t sc = R(0.0), su = R(0.0);
                                #pragma unroll
                                for (int m = 0; m < 6; ++m) {{
                                    sc += C_a[r * 6 + m] * Q_u[m * 6 + c];
                                    su += U_i[m * 6 + r] * Q_u[m * 6 + c];
                                }}
                                endA_ab[r * 6 + c] = -sc;
                                endA_bb[r * 6 + c] = A11_next[r * 6 + c] - su;
                            }}
                        }}
                    }}
                }}
                if (env_failed) break;
            }}

            for (int r = 0; r < 6; ++r) {{
                for (int c = r + 1; c < 6; ++c) {{
                    real_t va = R(0.5) * (endA_aa[r*6+c] + endA_aa[c*6+r]);
                    endA_aa[r*6+c] = va; endA_aa[c*6+r] = va;
                    real_t vb = R(0.5) * (endA_bb[r*6+c] + endA_bb[c*6+r]);
                    endA_bb[r*6+c] = vb; endA_bb[c*6+r] = vb;
                }}
            }}
            real_t Ja[6 * FS_NV];
            fs_body_world_jacobian(tb_a, R_w, E_rel, r_rel, Ja);
            fs_project_beam_sym(Ja, endA_aa, endr_a, D_vec, L_vals, rhs);
            if (!is_cant) {{
                real_t Jb[6 * FS_NV];
                fs_body_world_jacobian(tb_b, R_w, E_rel, r_rel, Jb);
                fs_project_beam_sym(Jb, endA_bb, endr_b, D_vec, L_vals, rhs);
                fs_project_beam_cross(Ja, Jb, endA_ab, D_vec, L_vals);
            }}
        }}
        if (env_failed) break;
#endif

        // 6. Branching Sparse L^T D L Factorization & Unconstrained Free Velocity
        if (!fs_ltdl_factor(L_vals, D_vec)) {{
            env_failed = true;
            break;
        }}
        real_t qd_cur[FS_NV];
        fs_ltdl_solve(L_vals, D_vec, rhs, qd_cur);

        // 7. Capsule-SDF & Sphere-SDF Contact Detection + Delassus Assembly
#if FS_NCOL > 0
        for (int cid = 0; cid < FS_NCOL; ++cid) {{
            int b = FS_COL_BODY[cid];
            int fi = FS_COL_FOOT[cid];
            int si = FS_COL_SITE[cid];
            real_t rc = FS_COL_RAD[cid];
            real_t muc = FS_COL_MU[cid] * mu_sc;
            real_t restc = FS_COL_REST[cid];
            const real_t* Rb = R_w + b * 9;
            const real_t* pb = p_w + b * 3;

            if (FS_COL_SPH[cid] != 0) {{
                real_t pa_off[3];
                fs_mat3_mul_vec(Rb, FS_COL_PA + cid * 3, pa_off);
                real_t pa_w[3] = {{pb[0] + pa_off[0], pb[1] + pa_off[1], pb[2] + pa_off[2]}};
                SdfHit h0 = sdf_world_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
                real_t gap = h0.phi - rc;
                if (gap < margin) {{
                    real_t p_con[3] = {{pa_w[0] - rc * h0.normal[0], pa_w[1] - rc * h0.normal[1], pa_w[2] - rc * h0.normal[2]}};
                    fs_add_contact(
                        &cbuf, b, fi, si, cid, 0, h0.mat_id,
                        p_con, h0.normal, -gap,
                        muc, restc, erp, cfm, h, inv_h, max_bvel,
                        mat_mu_table, mat_props_table,
                        p_w, R_w, E_rel, r_rel, L_vals, D_vec, qd, qd_cur,
                        ws_J, ws_Z, tid, wsB
                    );
                }}
            }} else {{
                // 1-Lipschitz bounding-sphere early-out using precomputed midpoint (1 matvec instead of 2!)
                real_t mid_off[3];
                fs_mat3_mul_vec(Rb, FS_COL_MID + cid * 3, mid_off);
                real_t mid_w[3] = {{pb[0] + mid_off[0], pb[1] + mid_off[1], pb[2] + mid_off[2]}};
                SdfHit hm = sdf_world_query(mid_w[0], mid_w[1], mid_w[2], sdf_buf);
                if (hm.phi > rc + R(0.55) * FS_COL_LEN[cid] + margin) continue;

                real_t pa_off[3], pb_off[3];
                fs_mat3_mul_vec(Rb, FS_COL_PA + cid * 3, pa_off);
                fs_mat3_mul_vec(Rb, FS_COL_PB + cid * 3, pb_off);
                real_t pa_w[3] = {{pb[0] + pa_off[0], pb[1] + pa_off[1], pb[2] + pa_off[2]}};
                real_t pb_w[3] = {{pb[0] + pb_off[0], pb[1] + pb_off[1], pb[2] + pb_off[2]}};

                SdfHit ha = sdf_world_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
                SdfHit hb = sdf_world_query(pb_w[0], pb_w[1], pb_w[2], sdf_buf);
                if (ha.phi - rc < margin) {{
                    real_t p_con[3] = {{pa_w[0] - rc*ha.normal[0], pa_w[1] - rc*ha.normal[1], pa_w[2] - rc*ha.normal[2]}};
                    fs_add_contact(
                        &cbuf, b, fi, si, cid, 0, ha.mat_id,
                        p_con, ha.normal, rc - ha.phi,
                        muc, restc, erp, cfm, h, inv_h, max_bvel,
                        mat_mu_table, mat_props_table,
                        p_w, R_w, E_rel, r_rel, L_vals, D_vec, qd, qd_cur,
                        ws_J, ws_Z, tid, wsB
                    );
                }}
                if (hb.phi - rc < margin) {{
                    real_t p_con[3] = {{pb_w[0] - rc*hb.normal[0], pb_w[1] - rc*hb.normal[1], pb_w[2] - rc*hb.normal[2]}};
                    fs_add_contact(
                        &cbuf, b, fi, si, cid, 1, hb.mat_id,
                        p_con, hb.normal, rc - hb.phi,
                        muc, restc, erp, cfm, h, inv_h, max_bvel,
                        mat_mu_table, mat_props_table,
                        p_w, R_w, E_rel, r_rel, L_vals, D_vec, qd, qd_cur,
                        ws_J, ws_Z, tid, wsB
                    );
                }}

                SdfHit best_h = hm;
                real_t best_pt[3] = {{mid_w[0], mid_w[1], mid_w[2]}};
                real_t best_u = R(0.5);
                const real_t u_s[2] = {{R(0.25), R(0.75)}};
                for (int ui = 0; ui < 2; ++ui) {{
                    real_t u = u_s[ui];
                    real_t pt[3] = {{
                        (R(1.0) - u)*pa_w[0] + u*pb_w[0],
                        (R(1.0) - u)*pa_w[1] + u*pb_w[1],
                        (R(1.0) - u)*pa_w[2] + u*pb_w[2],
                    }};
                    SdfHit hs = sdf_world_query(pt[0], pt[1], pt[2], sdf_buf);
                    if (hs.phi < best_h.phi) {{
                        best_h = hs;
                        best_pt[0] = pt[0]; best_pt[1] = pt[1]; best_pt[2] = pt[2];
                        best_u = u;
                    }}
                }}
#if FS_GOLDEN_ITERS > 0
                if ((best_h.phi < r_min(ha.phi, hb.phi) - R(1e-4))
                    || dot3(ha.normal, hb.normal) < R(0.998)
                    || dot3(best_h.normal, ha.normal) < R(0.998)) {{
                    fs_capsule_golden_refine(pa_w, pb_w, best_u, sdf_buf, &best_h, best_pt);
                }}
#endif
                if (best_h.phi - rc < margin) {{
                    real_t end_min = r_min(ha.phi, hb.phi);
                    real_t nda = dot3(best_h.normal, ha.normal);
                    real_t ndb = dot3(best_h.normal, hb.normal);
                    if ((best_h.phi < end_min - R(1e-4)) || (nda < R(0.995) && ndb < R(0.995))) {{
                        real_t p_con[3] = {{
                            best_pt[0] - rc*best_h.normal[0],
                            best_pt[1] - rc*best_h.normal[1],
                            best_pt[2] - rc*best_h.normal[2],
                        }};
                        fs_add_contact(
                            &cbuf, b, fi, si, cid, 2, best_h.mat_id,
                            p_con, best_h.normal, rc - best_h.phi,
                            muc, restc, erp, cfm, h, inv_h, max_bvel,
                            mat_mu_table, mat_props_table,
                            p_w, R_w, E_rel, r_rel, L_vals, D_vec, qd, qd_cur,
                            ws_J, ws_Z, tid, wsB
                        );
                    }}
                }}
            }}
        }}
#endif

        // 8. Active Unilateral Joint Limits (stored inside cbuf to prevent sm_120 stack-slot aliasing)
        for (int b = 0; b < FS_NB; ++b) {{
            if (FS_HAS_LIM[b] == 0) continue;
            int qo = FS_Q_OFF[b];
            int vo = FS_V_OFF[b];
            if (FS_NV_BODY[b] == 1) {{
                real_t qk = q[qo];
                real_t q_pred = qk + h * qd_cur[vo];
                if (qk < FS_Q_MIN[b] || q_pred < FS_Q_MIN[b]) {{
                    if (cbuf.n_lim < FS_MAX_LIM) {{
                        int li = cbuf.n_lim;
                        real_t pen = FS_Q_MIN[b] - qk;
                        real_t v_tgt = (pen > R(0.0)) ? r_min(erp * pen * inv_h, max_bvel) : (pen * inv_h);
                        cbuf.lim_dof[li] = vo;
                        cbuf.lim_sgn[li] = R(1.0);
                        cbuf.lim_bias[li] = v_tgt;
                        cbuf.lim_lam[li] = R(0.0);
                        cbuf.n_lim = li + 1;
                    }}
                }} else if (qk > FS_Q_MAX[b] || q_pred > FS_Q_MAX[b]) {{
                    if (cbuf.n_lim < FS_MAX_LIM) {{
                        int li = cbuf.n_lim;
                        real_t pen = qk - FS_Q_MAX[b];
                        real_t v_tgt = (pen > R(0.0)) ? r_min(erp * pen * inv_h, max_bvel) : (pen * inv_h);
                        cbuf.lim_dof[li] = vo;
                        cbuf.lim_sgn[li] = R(-1.0);
                        cbuf.lim_bias[li] = v_tgt;
                        cbuf.lim_lam[li] = R(0.0);
                        cbuf.n_lim = li + 1;
                    }}
                }}
#if FS_HAS_SPHERICAL
            }} else if (FS_JTYPE[b] == FS_J_SPH && FS_Q_MAX[b] < R(1e8)) {{
                real_t q_raw[4] = {{q[qo+0], q[qo+1], q[qo+2], q[qo+3]}};
                real_t qr_raw[4] = {{FS_Q_DEFAULT[qo+0], FS_Q_DEFAULT[qo+1], FS_Q_DEFAULT[qo+2], FS_Q_DEFAULT[qo+3]}};
                real_t qc[4], qr[4], qri[4], qrel[4];
                unit4(q_raw, qc);
                unit4(qr_raw, qr);
                qconj(qr, qri);
                qmul(qri, qc, qrel);
                if (qrel[3] < R(0.0)) {{ qrel[0] = -qrel[0]; qrel[1] = -qrel[1]; qrel[2] = -qrel[2]; qrel[3] = -qrel[3]; }}
                real_t vn = norm3(qrel);
                if (vn > R(1e-8)) {{
                    real_t theta = R(2.0) * r_atan2(vn, qrel[3]);
                    real_t u[3] = {{qrel[0] / vn, qrel[1] / vn, qrel[2] / vn}};
                    real_t theta_pred = theta + h * (u[0]*qd_cur[vo+0] + u[1]*qd_cur[vo+1] + u[2]*qd_cur[vo+2]);
                    if ((theta > FS_Q_MAX[b] || theta_pred > FS_Q_MAX[b]) && cbuf.n_lim < FS_MAX_LIM) {{
                        int li = cbuf.n_lim;
                        real_t pen = theta - FS_Q_MAX[b];
                        real_t v_tgt = (pen > R(0.0)) ? r_min(erp * pen * inv_h, max_bvel) : (pen * inv_h);
                        cbuf.lim_dof[li] = vo;
                        cbuf.lim_sgn[li] = R(0.0);
                        cbuf.lim_axis[li * 3 + 0] = -u[0];
                        cbuf.lim_axis[li * 3 + 1] = -u[1];
                        cbuf.lim_axis[li * 3 + 2] = -u[2];
                        cbuf.lim_bias[li] = v_tgt;
                        cbuf.lim_lam[li] = R(0.0);
                        cbuf.n_lim = li + 1;
                    }}
                }}
#endif
            }}
        }}

        // 9. Delassus PGS Friction-Cone Solver
        const int n_c = cbuf.n_c;
        const int n_lim = cbuf.n_lim;
#if FS_HAS_FRICLOSS
        for (int b = 0; b < FS_NB; ++b) {{
            int nvb = FS_NV_BODY[b];
            if (nvb != 1 && nvb != 3) continue;
            int vo = FS_V_OFF[b];
            for (int d = 0; d < nvb; ++d) {{
                real_t fl = FS_FRICLOSS[vo + d];
                if (fl > R(0.0) && cbuf.n_fric < FS_N_FRIC) {{
                    int fi = cbuf.n_fric++;
                    cbuf.fric_dof[fi] = vo + d;
                    cbuf.fric_cap[fi] = h * fl;
                    cbuf.fric_lam[fi] = R(0.0);
                }}
            }}
        }}
        const int n_fric = cbuf.n_fric;
#else
        const int n_fric = 0;
#endif
        const bool will_use_fast = (n_c > 0 && n_lim == 0 && n_fric == 0 && cbuf.fast_ok);
#if FS_WARM_ENABLED && FS_NCOL > 0
        if (n_c > 0 && FS_WARM_FACTOR > R(0.0) && warm_key != nullptr && warm_lam != nullptr) {{
            uint64_t used_w = 0;
            for (int ci = 0; ci < n_c; ++ci) {{
                if (cbuf.pen[ci] < R(-5e-4)) continue;
                int64_t ck = cbuf.key[ci];
                if (ck == 0) continue;
                int match_wi = -1;
                for (int wi = 0; wi < FS_MAX_C; ++wi) {{
                    if (wi < 64 && ((used_w >> wi) & 1ULL)) continue;
                    if (warm_key[wi * S + e] == ck) {{
                        match_wi = wi;
                        if (wi < 64) used_w |= (1ULL << wi);
                        break;
                    }}
                }}
                if (match_wi < 0) continue;
                real_t px = warm_lam[(match_wi * 3 + 0) * S + e] * FS_WARM_FACTOR;
                real_t py = warm_lam[(match_wi * 3 + 1) * S + e] * FS_WARM_FACTOR;
                real_t pz = warm_lam[(match_wi * 3 + 2) * S + e] * FS_WARM_FACTOR;
                if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz)) continue;
                const real_t* nc = cbuf.n + ci * 3;
                const real_t* t1c = cbuf.t1 + ci * 3;
                const real_t* t2c = cbuf.t2 + ci * 3;
                real_t ln = px * nc[0] + py * nc[1] + pz * nc[2];
                if (ln <= R(0.0)) continue;
                real_t lt1 = px * t1c[0] + py * t1c[1] + pz * t1c[2];
                real_t lt2 = px * t2c[0] + py * t2c[1] + pz * t2c[2];
#if FS_HAS_MAT_PROPS
                fs_project_2d_aniso(
                    lt1, lt2,
                    cbuf.mu[ci] * ln, cbuf.mu_rev[ci] * ln, cbuf.mu_lat[ci] * ln,
                    &lt1, &lt2
                );
#else
                fs_project_2d_iso(lt1, lt2, cbuf.mu[ci] * ln, &lt1, &lt2);
#endif
                cbuf.lam[ci * 3 + 0] = ln;
                cbuf.lam[ci * 3 + 1] = lt1;
                cbuf.lam[ci * 3 + 2] = lt2;
                if (!will_use_fast) {{
                    int base = ci * FS_CONDIM * FS_NV_RAW;
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        qd_cur[k] += ln  * ws_Z[(base + 0 * FS_NV_RAW + k) * wsB + tid]
                                   + lt1 * ws_Z[(base + 1 * FS_NV_RAW + k) * wsB + tid]
                                   + lt2 * ws_Z[(base + 2 * FS_NV_RAW + k) * wsB + tid];
                    }}
                }}
            }}
        }}
#endif
#if FS_NCOL > 0
        if (will_use_fast) {{
            // ULTRA-FAST IN-REGISTER 12x12 DELASSUS PGS (ZERO global loads in all PGS iterations!)
            const int n_rows = n_c * 3;
            for (int it = 0; it < FS_PGS_ITERS; ++it) {{
                for (int ci = 0; ci < n_c; ++ci) {{
                    int r0 = ci * 3;
                    real_t vn = cbuf.v_free_fast[r0];
                    for (int col = 0; col < n_rows; ++col) vn += fs_w_fast_get(cbuf.W_fast, r0, col) * cbuf.lam[col];
                    real_t lam_n_old = cbuf.lam[r0];
#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
                    real_t r_c = (cbuf.use_sr[ci] != 0) ? cbuf.r_reg[ci] : R(0.0);
                    real_t dlam_n = (cbuf.bias[ci] - vn - r_c * lam_n_old) / cbuf.W[ci * 4 + 0];
#else
                    real_t dlam_n = (cbuf.bias[ci] - vn) / cbuf.W[ci * 4 + 0];
#endif
                    real_t lam_n_new = r_max(lam_n_old + dlam_n, R(0.0));
                    cbuf.lam[r0] = lam_n_new;

                    real_t cap = cbuf.mu[ci] * lam_n_new;
                    if (cap > EPS_NORM) {{
                        real_t vt1 = cbuf.v_free_fast[r0 + 1];
                        real_t vt2 = cbuf.v_free_fast[r0 + 2];
                        for (int col = 0; col < n_rows; ++col) {{
                            real_t lc = cbuf.lam[col];
                            vt1 += fs_w_fast_get(cbuf.W_fast, r0 + 1, col) * lc;
                            vt2 += fs_w_fast_get(cbuf.W_fast, r0 + 2, col) * lc;
                        }}
                        real_t w11 = cbuf.W[ci * 4 + 1] + cfm;
                        real_t w12 = cbuf.W[ci * 4 + 2];
                        real_t w22 = cbuf.W[ci * 4 + 3] + cfm;
                        real_t inv_det = R(1.0) / r_max(w11 * w22 - w12 * w12, EPS_PIVOT);
                        real_t dl1 = (-w22 * vt1 + w12 * vt2) * inv_det;
                        real_t dl2 = ( w12 * vt1 - w11 * vt2) * inv_det;
                        real_t try1 = cbuf.lam[r0 + 1] + dl1;
                        real_t try2 = cbuf.lam[r0 + 2] + dl2;
                        real_t rt = r_hypot(try1, try2);
                        if (rt > cap) {{
                            real_t sc = cap / rt;
                            cbuf.lam[r0 + 1] = try1 * sc;
                            cbuf.lam[r0 + 2] = try2 * sc;
                        }} else {{
                            cbuf.lam[r0 + 1] = try1;
                            cbuf.lam[r0 + 2] = try2;
                        }}
                    }} else {{
                        cbuf.lam[r0 + 1] = R(0.0);
                        cbuf.lam[r0 + 2] = R(0.0);
                    }}
                }}
            }}
#if FS_NOSLIP_ITERS > 0
            for (int it = 0; it < FS_NOSLIP_ITERS; ++it) {{
                real_t max_d = R(0.0);
                for (int ci = 0; ci < n_c; ++ci) {{
                    int r0 = ci * 3;
                    real_t lam_n_cur = cbuf.lam[r0];
                    real_t l1_old = cbuf.lam[r0 + 1], l2_old = cbuf.lam[r0 + 2];
                    real_t cap = cbuf.mu[ci] * lam_n_cur;
                    real_t t1n = R(0.0), t2n = R(0.0);
                    if (cap > EPS_NORM) {{
                        real_t vt1 = cbuf.v_free_fast[r0 + 1];
                        real_t vt2 = cbuf.v_free_fast[r0 + 2];
                        for (int col = 0; col < n_rows; ++col) {{
                            real_t lc = cbuf.lam[col];
                            vt1 += fs_w_fast_get(cbuf.W_fast, r0 + 1, col) * lc;
                            vt2 += fs_w_fast_get(cbuf.W_fast, r0 + 2, col) * lc;
                        }}
                        real_t a1 = R(0.0), a2 = R(0.0);
                        fs_solve_2x2_unconstrained(
                            cbuf.W[ci * 4 + 1], cbuf.W[ci * 4 + 2], cbuf.W[ci * 4 + 3],
                            vt1, vt2, l1_old, l2_old, &a1, &a2
                        );
                        fs_project_2d_iso(a1, a2, cap, &t1n, &t2n);
                    }}
                    max_d = r_max(max_d, r_max(r_abs(t1n - l1_old), r_abs(t2n - l2_old)));
                    cbuf.lam[r0 + 1] = t1n;
                    cbuf.lam[r0 + 2] = t2n;
                }}
                if (max_d < FS_NOSLIP_TOL) break;
            }}
#endif
            // Apply final contact impulse via ONE sparse solve (ZERO ws_Z global reads!):
            // tau_imp = sum_c J_c^T * lam_c, then dq = M_eff^-1 * tau_imp
            real_t tau_imp[FS_NV];
            for (int k = 0; k < FS_NV_RAW; ++k) tau_imp[k] = R(0.0);
            for (int ci = 0; ci < n_c; ++ci) {{
                real_t l0 = cbuf.lam[ci*3+0], l1 = cbuf.lam[ci*3+1], l2 = cbuf.lam[ci*3+2];
                if (l0 == R(0.0) && l1 == R(0.0) && l2 == R(0.0)) continue;
                real_t fw[3] = {{
                    l0*cbuf.n[ci*3+0] + l1*cbuf.t1[ci*3+0] + l2*cbuf.t2[ci*3+0],
                    l0*cbuf.n[ci*3+1] + l1*cbuf.t1[ci*3+1] + l2*cbuf.t2[ci*3+1],
                    l0*cbuf.n[ci*3+2] + l1*cbuf.t1[ci*3+2] + l2*cbuf.t2[ci*3+2],
                }};
                int j = cbuf.body[ci];
                const real_t* Rb = R_w + j * 9;
                const real_t* pb = p_w + j * 3;
                real_t arm_w[3] = {{cbuf.p_fast[ci*3+0] - pb[0], cbuf.p_fast[ci*3+1] - pb[1], cbuf.p_fast[ci*3+2] - pb[2]}};
                real_t arm_b[3], fb[3], tb[3];
                fs_mat3_T_mul_vec(Rb, arm_w, arm_b);
                fs_mat3_T_mul_vec(Rb, fw, fb);
                cross3(arm_b, fb, tb);
                real_t w6[6] = {{tb[0], tb[1], tb[2], fb[0], fb[1], fb[2]}};
                while (true) {{
                    int nvj = FS_NV_BODY[j];
                    int vo = FS_V_OFF[j];
                    if (nvj == 6) {{
                        for (int c = 0; c < 6; ++c) tau_imp[vo + c] += w6[c];
                    }} else if (nvj == 1) {{
                        int jtj = FS_JTYPE[j];
                        const real_t* ax = FS_AXIS + j * 3;
                        int off = (jtj == FS_J_REV) ? 0 : 3;
                        tau_imp[vo] += ax[0]*w6[off+0] + ax[1]*w6[off+1] + ax[2]*w6[off+2];
#if FS_HAS_SPHERICAL
                    }} else if (nvj == 3) {{
                        for (int c = 0; c < 3; ++c) tau_imp[vo + c] += w6[c];
#endif
                    }}
                    int par = FS_PARENT[j];
                    if (par < 0) break;
                    real_t wn[6];
                    fs_plucker_force(E_rel + j * 9, r_rel + j * 3, w6, wn);
                    for (int c = 0; c < 6; ++c) w6[c] = wn[c];
                    j = par;
                }}
            }}
            real_t dqd[FS_NV];
            fs_ltdl_solve(L_vals, D_vec, tau_imp, dqd);
            for (int k = 0; k < FS_NV_RAW; ++k) qd_cur[k] += dqd[k];
        }} else if (n_c > 0 || n_lim > 0 || n_fric > 0) {{
            // General primal-velocity-cached solver (supports n_c > 4, condim 3/4/6, limits, frictionloss, aniso, elliptic, newton)
            if (cbuf.fast_ok && n_c > 0) {{
                for (int prev = 0; prev < n_c; ++prev) {{
                    real_t pJ0[FS_NV], pJ1[FS_NV], pJ2[FS_NV];
                    fs_point_contact_jacobian(
                        cbuf.body[prev], cbuf.p_fast + prev * 3,
                        cbuf.n + prev * 3, cbuf.t1 + prev * 3, cbuf.t2 + prev * 3,
                        p_w, R_w, E_rel, r_rel, pJ0, pJ1, pJ2
                    );
                    int pbase = prev * FS_CONDIM * FS_NV_RAW;
                    for (int k = 0; k < FS_NV_RAW; ++k) {{
                        ws_J[(pbase + 0 * FS_NV_RAW + k) * wsB + tid] = pJ0[k];
                        ws_J[(pbase + 1 * FS_NV_RAW + k) * wsB + tid] = pJ1[k];
                        ws_J[(pbase + 2 * FS_NV_RAW + k) * wsB + tid] = pJ2[k];
                    }}
                }}
            }}
#else
        if (n_lim > 0 || n_fric > 0) {{
#endif
            const int lim_z_base = FS_MAX_C * FS_CONDIM * FS_NV_RAW;
            for (int li = 0; li < n_lim; ++li) {{
                real_t erow[FS_NV], zl[FS_NV];
                #pragma unroll
                for (int k = 0; k < FS_NV_RAW; ++k) erow[k] = R(0.0);
                int dof_i = cbuf.lim_dof[li];
                real_t sgn_i = cbuf.lim_sgn[li];
#if FS_HAS_SPHERICAL
                if (sgn_i == R(0.0)) {{
                    for (int c = 0; c < 3; ++c) erow[dof_i + c] = cbuf.lim_axis[li * 3 + c];
                    fs_ltdl_solve(L_vals, D_vec, erow, zl);
                    cbuf.lim_W[li] = (
                        cbuf.lim_axis[li * 3 + 0] * zl[dof_i + 0]
                        + cbuf.lim_axis[li * 3 + 1] * zl[dof_i + 1]
                        + cbuf.lim_axis[li * 3 + 2] * zl[dof_i + 2]
                    ) + cfm;
                }} else {{
                    erow[dof_i] = sgn_i;
                    fs_ltdl_solve(L_vals, D_vec, erow, zl);
                    cbuf.lim_W[li] = sgn_i * zl[dof_i] + cfm;
                }}
#else
                erow[dof_i] = sgn_i;
                fs_ltdl_solve(L_vals, D_vec, erow, zl);
                cbuf.lim_W[li] = sgn_i * zl[dof_i] + cfm;
#endif
                for (int k = 0; k < FS_NV_RAW; ++k) {{
                    ws_Z[(lim_z_base + li * FS_NV_RAW + k) * wsB + tid] = zl[k];
                }}
            }}
#if FS_HAS_FRICLOSS
            const int fric_z_base = lim_z_base + FS_MAX_LIM * FS_NV_RAW;
            for (int fi = 0; fi < n_fric; ++fi) {{
                real_t zf[FS_NV];
                #pragma unroll
                for (int k = 0; k < FS_NV_RAW; ++k) zf[k] = R(0.0);
                int dof_i = cbuf.fric_dof[fi];
                zf[dof_i] = R(1.0);
                fs_ltdl_solve(L_vals, D_vec, zf, zf);
                cbuf.fric_W[fi] = zf[dof_i];
                for (int k = 0; k < FS_NV_RAW; ++k) {{
                    ws_Z[(fric_z_base + fi * FS_NV_RAW + k) * wsB + tid] = zf[k];
                }}
            }}
#endif
#if FS_CONTACT_SOLVER == FS_SOLVER_NEWTON
#if FS_NCOL > 0
            if (n_c > 0 && ws_A != nullptr && ws_L != nullptr) {{
                for (int i = 0; i < n_c; ++i) {{
                    int ibase = i * FS_CONDIM * FS_NV_RAW;
                    int bi = cbuf.body[i];
                    int st_i = FS_BODY_ANC_START[bi];
                    int cnt_i = FS_BODY_ANC_CNT[bi];
                    for (int j = 0; j <= i; ++j) {{
                        int jbase = j * FS_CONDIM * FS_NV_RAW;
                        real_t aij = R(0.0);
                        for (int p = 0; p < cnt_i; ++p) {{
                            int k = FS_BODY_ANC_DOFS[st_i + p];
                            aij += ws_J[(ibase + k) * wsB + tid] * ws_Z[(jbase + k) * wsB + tid];
                        }}
                        if (i == j) {{
                            real_t r_diag = cfm;
#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
                            r_diag = r_max(cbuf.r_reg[i], cfm);
#endif
                            aij += r_diag;
                        }}
                        ws_A[(i * FS_MAX_C + j) * wsB + tid] = aij;
                        if (j != i) ws_A[(j * FS_MAX_C + i) * wsB + tid] = aij;
                    }}
                }}
            }}
#endif
            const int n_outer = (FS_PGS_ITERS > 8) ? FS_PGS_ITERS : 8;
            for (int it = 0; it < n_outer; ++it) {{
#if FS_NCOL > 0
                if (n_c > 0) {{
                    bool ok_n = false;
                    if (ws_A != nullptr && ws_L != nullptr) {{
                        ok_n = fs_newton_normal_solve(&cbuf, n_c, qd_cur, ws_J, ws_Z, ws_A, ws_L, wsB, tid);
                    }}
                    if (!ok_n) {{
                        for (int ci = 0; ci < n_c; ++ci) {{
                            int base = ci * FS_CONDIM * FS_NV_RAW;
                            real_t vn = fs_row_anc_dot(cbuf.body[ci], base, wsB, tid, ws_J, qd_cur);
                            real_t lam_n_old = cbuf.lam[ci * 3 + 0];
#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
                            real_t r_c = (cbuf.use_sr[ci] != 0) ? cbuf.r_reg[ci] : R(0.0);
                            real_t dlam_n = (cbuf.bias[ci] - vn - r_c * lam_n_old) / cbuf.W[ci * 4 + 0];
#else
                            real_t dlam_n = (cbuf.bias[ci] - vn) / cbuf.W[ci * 4 + 0];
#endif
                            real_t lam_n_new = r_max(lam_n_old + dlam_n, R(0.0));
                            real_t dn = lam_n_new - lam_n_old;
                            if (dn != R(0.0)) {{
                                cbuf.lam[ci * 3 + 0] = lam_n_new;
                                for (int k = 0; k < FS_NV_RAW; ++k) qd_cur[k] += dn * ws_Z[(base + k) * wsB + tid];
                            }}
                        }}
                    }}
                    for (int ci = 0; ci < n_c; ++ci) {{
                        (void)fs_general_friction_step(&cbuf, ci, cfm, qd_cur, ws_J, ws_Z, tid, wsB);
                    }}
                }}
#endif
                for (int li = 0; li < n_lim; ++li) {{
                    int dof_i = cbuf.lim_dof[li];
                    real_t sgn_i = cbuf.lim_sgn[li];
#if FS_HAS_SPHERICAL
                    real_t vl = (sgn_i != R(0.0))
                        ? (sgn_i * qd_cur[dof_i])
                        : (cbuf.lim_axis[li * 3 + 0] * qd_cur[dof_i + 0]
                           + cbuf.lim_axis[li * 3 + 1] * qd_cur[dof_i + 1]
                           + cbuf.lim_axis[li * 3 + 2] * qd_cur[dof_i + 2]);
#else
                    real_t vl = sgn_i * qd_cur[dof_i];
#endif
                    real_t dlam = (cbuf.lim_bias[li] - vl) / cbuf.lim_W[li];
                    real_t l_new = r_max(cbuf.lim_lam[li] + dlam, R(0.0));
                    real_t dl = l_new - cbuf.lim_lam[li];
                    if (dl != R(0.0)) {{
                        cbuf.lim_lam[li] = l_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_cur[k] += dl * ws_Z[(lim_z_base + li * FS_NV_RAW + k) * wsB + tid];
                        }}
                    }}
                }}
#if FS_HAS_FRICLOSS
                for (int fi = 0; fi < n_fric; ++fi) {{
                    real_t vf = qd_cur[cbuf.fric_dof[fi]];
                    real_t l_old = cbuf.fric_lam[fi];
                    real_t cap_f = cbuf.fric_cap[fi];
                    real_t l_new = r_clamp(l_old - vf / (cbuf.fric_W[fi] + cfm), -cap_f, cap_f);
                    real_t dl = l_new - l_old;
                    if (dl != R(0.0)) {{
                        cbuf.fric_lam[fi] = l_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_cur[k] += dl * ws_Z[(fric_z_base + fi * FS_NV_RAW + k) * wsB + tid];
                        }}
                    }}
                }}
#endif
            }}
#else
            for (int it = 0; it < FS_PGS_ITERS; ++it) {{
#if FS_NCOL > 0
                for (int ci = 0; ci < n_c; ++ci) {{
                    int base = ci * FS_CONDIM * FS_NV_RAW;
                    real_t vn = fs_row_anc_dot(cbuf.body[ci], base, wsB, tid, ws_J, qd_cur);
                    real_t lam_n_old = cbuf.lam[ci * 3 + 0];
#if FS_USE_SOLREF || FS_HAS_MAT_PROPS
                    real_t r_c = (cbuf.use_sr[ci] != 0) ? cbuf.r_reg[ci] : R(0.0);
                    real_t dlam_n = (cbuf.bias[ci] - vn - r_c * lam_n_old) / cbuf.W[ci * 4 + 0];
#else
                    real_t dlam_n = (cbuf.bias[ci] - vn) / cbuf.W[ci * 4 + 0];
#endif
                    real_t lam_n_new = r_max(lam_n_old + dlam_n, R(0.0));
                    real_t dn = lam_n_new - lam_n_old;
                    if (dn != R(0.0)) {{
                        cbuf.lam[ci * 3 + 0] = lam_n_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_cur[k] += dn * ws_Z[(base + k) * wsB + tid];
                        }}
                    }}
                    (void)fs_general_friction_step(&cbuf, ci, cfm, qd_cur, ws_J, ws_Z, tid, wsB);
                }}
#endif
                for (int li = 0; li < n_lim; ++li) {{
                    int dof_i = cbuf.lim_dof[li];
                    real_t sgn_i = cbuf.lim_sgn[li];
#if FS_HAS_SPHERICAL
                    real_t vl = (sgn_i != R(0.0))
                        ? (sgn_i * qd_cur[dof_i])
                        : (cbuf.lim_axis[li * 3 + 0] * qd_cur[dof_i + 0]
                           + cbuf.lim_axis[li * 3 + 1] * qd_cur[dof_i + 1]
                           + cbuf.lim_axis[li * 3 + 2] * qd_cur[dof_i + 2]);
#else
                    real_t vl = sgn_i * qd_cur[dof_i];
#endif
                    real_t dlam = (cbuf.lim_bias[li] - vl) / cbuf.lim_W[li];
                    real_t l_new = r_max(cbuf.lim_lam[li] + dlam, R(0.0));
                    real_t dl = l_new - cbuf.lim_lam[li];
                    if (dl != R(0.0)) {{
                        cbuf.lim_lam[li] = l_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_cur[k] += dl * ws_Z[(lim_z_base + li * FS_NV_RAW + k) * wsB + tid];
                        }}
                    }}
                }}
#if FS_HAS_FRICLOSS
                for (int fi = 0; fi < n_fric; ++fi) {{
                    real_t vf = qd_cur[cbuf.fric_dof[fi]];
                    real_t l_old = cbuf.fric_lam[fi];
                    real_t cap_f = cbuf.fric_cap[fi];
                    real_t l_new = r_clamp(l_old - vf / (cbuf.fric_W[fi] + cfm), -cap_f, cap_f);
                    real_t dl = l_new - l_old;
                    if (dl != R(0.0)) {{
                        cbuf.fric_lam[fi] = l_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_cur[k] += dl * ws_Z[(fric_z_base + fi * FS_NV_RAW + k) * wsB + tid];
                        }}
                    }}
                }}
#endif
            }}
#endif
#if FS_NOSLIP_ITERS > 0
            for (int it = 0; it < FS_NOSLIP_ITERS; ++it) {{
                real_t max_d = R(0.0);
#if FS_NCOL > 0
                for (int ci = 0; ci < n_c; ++ci) {{
                    int c_ord = (it & 1) ? (n_c - 1 - ci) : ci;
                    real_t dm = fs_general_friction_step(&cbuf, c_ord, R(0.0), qd_cur, ws_J, ws_Z, tid, wsB);
                    max_d = r_max(max_d, dm);
                }}
#endif
#if FS_HAS_FRICLOSS
                for (int fi = 0; fi < n_fric; ++fi) {{
                    real_t vf = qd_cur[cbuf.fric_dof[fi]];
                    real_t l_old = cbuf.fric_lam[fi];
                    real_t cap_f = cbuf.fric_cap[fi];
                    real_t wff = r_max(cbuf.fric_W[fi], EPS_PIVOT);
                    real_t l_new = r_clamp(l_old - vf / wff, -cap_f, cap_f);
                    real_t dl = l_new - l_old;
                    if (dl != R(0.0)) {{
                        max_d = r_max(max_d, r_abs(dl));
                        cbuf.fric_lam[fi] = l_new;
                        for (int k = 0; k < FS_NV_RAW; ++k) {{
                            qd_cur[k] += dl * ws_Z[(fric_z_base + fi * FS_NV_RAW + k) * wsB + tid];
                        }}
                    }}
                }}
#endif
                if (max_d < FS_NOSLIP_TOL) break;
            }}
#endif
        }}
#if FS_WARM_ENABLED && FS_NCOL > 0
        if (warm_key != nullptr && warm_lam != nullptr) {{
            int wi = 0;
            for (int ci = 0; ci < n_c; ++ci) {{
                real_t l0 = cbuf.lam[ci * 3 + 0];
                if (l0 <= R(0.0) || !r_isfinite(l0)) continue;
                real_t l1 = cbuf.lam[ci * 3 + 1], l2 = cbuf.lam[ci * 3 + 2];
                if (!r_isfinite(l1) || !r_isfinite(l2)) continue;
                const real_t* nc = cbuf.n + ci * 3;
                const real_t* t1c = cbuf.t1 + ci * 3;
                const real_t* t2c = cbuf.t2 + ci * 3;
                warm_key[wi * S + e] = cbuf.key[ci];
                warm_lam[(wi * 3 + 0) * S + e] = l0 * nc[0] + l1 * t1c[0] + l2 * t2c[0];
                warm_lam[(wi * 3 + 1) * S + e] = l0 * nc[1] + l1 * t1c[1] + l2 * t2c[1];
                warm_lam[(wi * 3 + 2) * S + e] = l0 * nc[2] + l1 * t1c[2] + l2 * t2c[2];
                wi += 1;
            }}
            for (; wi < FS_MAX_C; ++wi) {{
                warm_key[wi * S + e] = 0;
                warm_lam[(wi * 3 + 0) * S + e] = R(0.0);
                warm_lam[(wi * 3 + 1) * S + e] = R(0.0);
                warm_lam[(wi * 3 + 2) * S + e] = R(0.0);
            }}
        }}
#endif

#if FS_SPLIT_IMPULSE
        for (int k = 0; k < FS_NV_RAW; ++k) cbuf.qd_p[k] = qd_cur[k];
#if FS_NCOL > 0
        if (n_c > 0) {{
            bool any_pen = false;
            for (int ci = 0; ci < n_c; ++ci) {{
                cbuf.lam_p[ci] = R(0.0);
                if (cbuf.pen[ci] > R(0.0)) any_pen = true;
            }}
            if (any_pen) {{
                real_t qdp_only[FS_NV];
                for (int k = 0; k < FS_NV_RAW; ++k) qdp_only[k] = R(0.0);
                const int sp_iters = (FS_PGS_ITERS < 16) ? FS_PGS_ITERS : 16;
                for (int it = 0; it < sp_iters; ++it) {{
                    for (int ci = 0; ci < n_c; ++ci) {{
                        if (cbuf.pen[ci] <= R(0.0)) continue;
                        int base = ci * FS_CONDIM * FS_NV_RAW;
                        real_t vn_p = fs_row_anc_dot(cbuf.body[ci], base, wsB, tid, ws_J, qdp_only);
                        real_t bp = r_min(erp * cbuf.pen[ci] * inv_h, max_bvel);
                        real_t lp_new = r_max(cbuf.lam_p[ci] + (bp - vn_p) / cbuf.W[ci * 4 + 0], R(0.0));
                        real_t dlp = lp_new - cbuf.lam_p[ci];
                        if (dlp != R(0.0)) {{
                            cbuf.lam_p[ci] = lp_new;
                            for (int k = 0; k < FS_NV_RAW; ++k) qdp_only[k] += dlp * ws_Z[(base + k) * wsB + tid];
                        }}
                    }}
                }}
                for (int k = 0; k < FS_NV_RAW; ++k) cbuf.qd_p[k] = qd_cur[k] + qdp_only[k];
            }}
        }}
#endif
        const real_t* qd_int = cbuf.qd_p;
#else
        const real_t* qd_int = qd_cur;
#endif

        // 10. Semi-Implicit Integration of Generalized Coordinates (q, qd) + Finiteness Check
        real_t q_next[FS_NQ];
        for (int k = 0; k < FS_NV_RAW; ++k) {{
            if (!r_isfinite(qd_cur[k])) env_failed = true;
        }}
        if (env_failed) break;

        for (int b = 0; b < FS_NB; ++b) {{
            int jt = FS_JTYPE[b];
            int qo = FS_Q_OFF[b];
            int vo = FS_V_OFF[b];
            if (jt == FS_J_FREE) {{
                real_t q_old[4] = {{q[qo+3], q[qo+4], q[qo+5], q[qo+6]}};
                real_t qu[4]; unit4(q_old, qu);
                const real_t* R_old = R_w + b * 9;
                real_t v_w_lin[3], w_w[3];
                fs_mat3_mul_vec(R_old, qd_int + vo + 3, v_w_lin);
                fs_mat3_mul_vec(R_old, qd_int + vo + 0, w_w);
                q_next[qo+0] = q[qo+0] + h * v_w_lin[0];
                q_next[qo+1] = q[qo+1] + h * v_w_lin[1];
                q_next[qo+2] = q[qo+2] + h * v_w_lin[2];
                real_t q_upd[4];
                qexp_step(qu, w_w, h, q_upd);
                q_next[qo+3] = q_upd[0]; q_next[qo+4] = q_upd[1]; q_next[qo+5] = q_upd[2]; q_next[qo+6] = q_upd[3];
            }} else if (jt == FS_J_REV || jt == FS_J_PRIS) {{
                q_next[qo] = q[qo] + h * qd_int[vo];
#if FS_HAS_SPHERICAL
            }} else if (jt == FS_J_SPH) {{
                real_t q_old[4] = {{q[qo+0], q[qo+1], q[qo+2], q[qo+3]}};
                real_t qu[4], w_p[3], q_upd[4];
                unit4(q_old, qu);
                qrot(qu, qd_int + vo, w_p);
                qexp_step(qu, w_p, h, q_upd);
                q_next[qo+0] = q_upd[0]; q_next[qo+1] = q_upd[1]; q_next[qo+2] = q_upd[2]; q_next[qo+3] = q_upd[3];
#endif
            }}
        }}
        for (int k = 0; k < FS_NQ_RAW; ++k) {{
            if (!r_isfinite(q_next[k])) env_failed = true;
        }}
        if (env_failed) break;

        // 11. Hybrid Beam Interior Node Back-Substitution & SE(3) Integration
#if FS_HAS_BEAMS && FS_NINT > 0
        for (int s = 0; s < FS_NBEAMS; ++s) {{
            const int* bm = beam_meta_i + s * 6;
            int tb_a = bm[0], tb_b = bm[1], E_n = bm[2], int_off = bm[4], z_off = bm[5];
            bool is_cant = (tb_b < 0);
            int m_int = is_cant ? E_n : (E_n - 1);
            if (m_int <= 0) continue;

            real_t Ja[6 * FS_NV], va[6], v_next[6];
            fs_body_world_jacobian(tb_a, R_w, E_rel, r_rel, Ja);
            for (int r = 0; r < 6; ++r) {{
                real_t acc = R(0.0);
                for (int k = 0; k < FS_NV_RAW; ++k) acc += Ja[r * FS_NV + k] * qd_cur[k];
                va[r] = acc;
            }}
            if (is_cant) {{
                for (int r = 0; r < 6; ++r) v_next[r] = R(0.0);
            }} else {{
                real_t Jb[6 * FS_NV];
                fs_body_world_jacobian(tb_b, R_w, E_rel, r_rel, Jb);
                for (int r = 0; r < 6; ++r) {{
                    real_t acc = R(0.0);
                    for (int k = 0; k < FS_NV_RAW; ++k) acc += Jb[r * FS_NV + k] * qd_cur[k];
                    v_next[r] = acc;
                }}
            }}
            for (int ii = m_int - 1; ii >= 0; --ii) {{
                int zbase = (z_off + ii) * 78;
                bool has_next = (!is_cant) || (ii < m_int - 1);
                real_t vi[6];
                for (int r = 0; r < 6; ++r) {{
                    real_t val = ws_beam_z[(zbase + r) * wsB + tid];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) val -= ws_beam_z[(zbase + 6 + r * 6 + c) * wsB + tid] * va[c];
                    if (has_next) {{
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) val -= ws_beam_z[(zbase + 42 + r * 6 + c) * wsB + tid] * v_next[c];
                    }}
                    vi[r] = val;
                    if (!r_isfinite(val)) env_failed = true;
                }}
                if (env_failed) break;
                int d = FS_NB + int_off + ii;
                for (int c = 0; c < 6; ++c) {{
                    v_soa[(d * 6 + c) * S + e] = vi[c];
                    v_next[c] = vi[c];
                }}
                x_soa[(d * 7 + 0) * S + e] += h * vi[0];
                x_soa[(d * 7 + 1) * S + e] += h * vi[1];
                x_soa[(d * 7 + 2) * S + e] += h * vi[2];
                real_t q_old[4] = {{
                    x_soa[(d * 7 + 3) * S + e], x_soa[(d * 7 + 4) * S + e],
                    x_soa[(d * 7 + 5) * S + e], x_soa[(d * 7 + 6) * S + e],
                }};
                real_t q_upd[4];
                qexp_step(q_old, vi + 3, h, q_upd);
                x_soa[(d * 7 + 3) * S + e] = q_upd[0];
                x_soa[(d * 7 + 4) * S + e] = q_upd[1];
                x_soa[(d * 7 + 5) * S + e] = q_upd[2];
                x_soa[(d * 7 + 6) * S + e] = q_upd[3];
            }}
            if (env_failed) break;
        }}
        if (env_failed) break;
#endif

        // Commit substep state to registers
        for (int k = 0; k < FS_NQ_RAW; ++k) q[k] = q_next[k];
        for (int k = 0; k < FS_NV_RAW; ++k) qd[k] = qd_cur[k];

        // Record telemetry on final macro step (averaged over TGS substeps)
        if (step_i >= macro_tail_start) {{
            const real_t scale_f = inv_h * macro_inv_tgs;
            for (int ci = 0; ci < n_c; ++ci) {{
                real_t ln = cbuf.lam[ci*3+0] * scale_f;
                real_t lt1 = cbuf.lam[ci*3+1] * scale_f;
                real_t lt2 = cbuf.lam[ci*3+2] * scale_f;
                real_t fx = ln*cbuf.n[ci*3+0] + lt1*cbuf.t1[ci*3+0] + lt2*cbuf.t2[ci*3+0];
                real_t fy = ln*cbuf.n[ci*3+1] + lt1*cbuf.t1[ci*3+1] + lt2*cbuf.t2[ci*3+1];
                real_t fz = ln*cbuf.n[ci*3+2] + lt1*cbuf.t1[ci*3+2] + lt2*cbuf.t2[ci*3+2];
                int gb = FS_TREE_TO_GRAPH[cbuf.body[ci]];
                last_body_f[gb*3+0] += fx; last_body_f[gb*3+1] += fy; last_body_f[gb*3+2] += fz;
                if (cbuf.foot[ci] >= 0) {{
                    int fi = cbuf.foot[ci];
                    last_foot_f[fi*3+0] += fx; last_foot_f[fi*3+1] += fy; last_foot_f[fi*3+2] += fz;
                }}
                if (cbuf.site[ci] >= 0 && cbuf.site[ci] < FS_NSITES) {{
                    last_site_norm[cbuf.site[ci]] += ln;
                }} else {{
                    last_body_col_f[gb*3+0] += fx; last_body_col_f[gb*3+1] += fy; last_body_col_f[gb*3+2] += fz;
                }}
            }}
        }}
        if (step_i == total_substeps - 1) {{
            for (int b = 0; b < FS_NB; ++b) {{
                int aid = FS_ACT_OF_BODY[b];
                if (aid < 0) continue;
                int qo = FS_Q_OFF[b], vo = FS_V_OFF[b];
                real_t tau_a;
                if (cbuf.j_unsat[b] != 0) {{
                    real_t kp = FS_KP[b] * kp_sc;
                    real_t kd = FS_KD[b] * kd_sc;
                    tau_a = r_clamp(kp * (q_tgt[aid] - q[qo]) - kd * qd[vo], -FS_TAU_MAX[b], FS_TAU_MAX[b]);
                }} else {{
                    tau_a = cbuf.j_tau_sat[b];
                }}
                last_jtrq[aid] = tau_a;
                int jid = FS_JNT_OF_BODY[b];
                if (jid >= 0 && jid < FS_NJNT_GRAPH) all_jtrq_soa[jid * S + e] = tau_a;
            }}
        }}
    }}

    if (env_failed) {{
        failed_mask[e] = 1;
        failed_any[0] = 1;
        return;
    }}

    // Write back persistent generalized state + final FK world poses/velocities + telemetry ONCE!
    for (int k = 0; k < FS_NQ_RAW; ++k) q_soa[k * S + e] = q[k];
    for (int k = 0; k < FS_NV_RAW; ++k) qd_soa[k * S + e] = qd[k];
    for (int a = 0; a < FS_NACT; ++a) {{
        int qa = FS_Q_OF_ACT[a];
        int va = FS_V_OF_ACT[a];
        jpos_soa[a * S + e] = (qa >= 0) ? q[qa] : R(0.0);
        jvel_soa[a * S + e] = (va >= 0) ? qd[va] : R(0.0);
        jtrq_soa[a * S + e] = last_jtrq[a];
    }}
    for (int fi = 0; fi < FS_NFEET; ++fi) {{
        foot_f_soa[(fi * 3 + 0) * S + e] = last_foot_f[fi * 3 + 0];
        foot_f_soa[(fi * 3 + 1) * S + e] = last_foot_f[fi * 3 + 1];
        foot_f_soa[(fi * 3 + 2) * S + e] = last_foot_f[fi * 3 + 2];
    }}
    for (int b = 0; b < FS_NB; ++b) {{
        for (int c = 0; c < 3; ++c) {{
            body_f_soa[(b * 3 + c) * S + e] = last_body_f[b * 3 + c];
            body_col_f_soa[(b * 3 + c) * S + e] = last_body_col_f[b * 3 + c];
        }}
    }}
    for (int m = 0; m < FS_NSITES; ++m) site_norm_soa[m * S + e] = last_site_norm[m];

    fs_fk<true>(q, qd, p_w, q_w, R_w, E_rel, r_rel, v_b);
    fs_write_world_xv(e, S, p_w, q_w, R_w, v_b, x_soa, v_soa);
}}
"""
    return src


# ---------------------------------------------------------------------------
# High-Throughput Featherstone GPU Solver Class
# ---------------------------------------------------------------------------
class FeatherstoneGpuSolver:
    """1-Thread-Per-Env SoA NVRTC ``sm_120`` Hybrid Featherstone + Delassus PGS GPU Engine.

    Exposes both raw 128-byte-aligned SoA handles (``st_q_soa``, ``st_qd_soa``, ``st_q_tgt_soa``,
    ``soa_stride``) for fused RL kernels AND standard zero-copy PyTorch tensor properties
    (``q``, ``qd``, ``x``, ``v``, ``joint_pos``, ``joint_vel``, ``joint_torque``,
    ``foot_contact_forces``, ``body_contact_forces``, ``failed_mask``, ``act_target``) for
    drop-in ``flexgraph.lab`` compatibility.
    """

    BLOCK_THREADS: int = 32
    MAX_WS_BYTES: int = 256 * 1024 * 1024

    def __init__(
        self,
        graph: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.005,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        pgs_iters: int = 8,
        erp: float = 0.25,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_contacts: int = 16,
        max_baumgarte_vel: float = 2.0,
        condim: int = 3,
        torsional_mu: float = 0.0,
        rolling_mu: float = 0.0,
        split_impulse: bool = False,
        frictionloss: float | Sequence[float] | dict[str, float] | None = None,
        solref: tuple[float, float] | None = None,
        solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0),
        noslip_iters: int = 0,
        noslip_tol: float = 1e-6,
        coupled_elliptic_cone: bool = False,
        warm_start_factor: float = 0.0,
        contact_solver: str = 'pgs',
        tgs_substeps: int = 4,
        mat_props: Sequence[tuple[float, ...]] | None = None,
        fast_math: bool = False,
        capsule_golden_iters: int | None = None,
        use_cuda_graph: bool = False,
        bvh: Any = None,
        **_ignored_compat_kwargs: Any,
    ) -> None:
        if not is_featherstone_gpu_available():
            raise RuntimeError('CUDA GPU + bundled NVRTC runtime required for FeatherstoneGpuSolver')
        if int(condim) not in (3, 4, 6):
            raise ValueError(f'condim must be 3, 4, or 6, got {condim}')
        cs_norm = str(contact_solver).lower()
        if cs_norm not in ('pgs', 'tgs', 'newton'):
            raise ValueError(f"contact_solver must be 'pgs', 'tgs', or 'newton', got {contact_solver!r}")
        if solref is not None:
            if len(solref) != 2:
                raise ValueError(f'solref must have 2 elements (tc, dr), got {solref!r}')
            solref_clean: tuple[float, float] | None = (float(solref[0]), float(solref[1]))
        else:
            solref_clean = None
        solimp_clean = tuple(float(v) for v in solimp)
        if len(solimp_clean) != 5:
            raise ValueError(f'solimp must have 5 elements (dmin, dmax, width, midpoint, power), got {solimp!r}')
        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'FeatherstoneGpuSolver supports float32 or float64, got {dtype}')

        if isinstance(graph, ArticulationTree):
            self.tree: ArticulationTree = graph
            self.graph: RigidFlexGraph | None = graph.source_graph
        else:
            self.graph = graph
            self.tree = compile_articulation_tree(graph)

        self.world: ComposableSDFWorld = (
            world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        )
        self.bvh = bvh
        self.batch: int = int(batch)
        self.dt: float = float(dt)
        self._baked_dt: float = float(dt)
        self.device: torch.device = dev
        self.dtype: torch.dtype = dtype
        self.pgs_iters: int = int(pgs_iters)
        self.erp: float = float(erp)
        self.cfm: float = float(cfm)
        self.speculative_margin: float = float(speculative_margin)
        self.max_contacts: int = max(int(max_contacts), 1)
        self.max_baumgarte_vel: float = float(max_baumgarte_vel)
        self.condim: int = int(condim)
        self.torsional_mu: float = max(float(torsional_mu), 0.0)
        self.rolling_mu: float = max(float(rolling_mu), 0.0)
        self.split_impulse: bool = bool(split_impulse)
        self.frictionloss: list[float] = resolve_frictionloss_for_tree(self.tree, frictionloss)
        self.solref: tuple[float, float] | None = solref_clean
        self.solimp: tuple[float, float, float, float, float] = solimp_clean  # type: ignore[assignment]
        self.noslip_iters: int = max(int(noslip_iters), 0)
        self.noslip_tol: float = max(float(noslip_tol), 0.0)
        self.coupled_elliptic_cone: bool = bool(coupled_elliptic_cone)
        self.warm_start_factor: float = max(float(warm_start_factor), 0.0)
        self.contact_solver: str = cs_norm
        self.tgs_substeps: int = max(int(tgs_substeps), 1)
        self.fast_math: bool = bool(fast_math)
        self._mat_props_rows: list[tuple[float, float, float, float, float, float]] | None = None
        if mat_props is not None:
            rows: list[tuple[float, float, float, float, float, float]] = []
            for row in mat_props:
                vals = [float(x) for x in row]
                if len(vals) < 6:
                    defaults = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
                    vals = vals + defaults[len(vals):]
                rows.append((vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]))
            if not rows:
                rows = [(1.0, 1.0, 1.0, 0.0, 0.0, 0.0)]
            self._mat_props_rows = rows
        if capsule_golden_iters is None:
            legacy_fp64_default = (
                dtype == torch.float64
                and self.contact_solver == 'pgs'
                and self.solref is None
                and self.noslip_iters == 0
                and not self.coupled_elliptic_cone
                and self.warm_start_factor <= 0.0
                and self._mat_props_rows is None
            )
            self.capsule_golden_iters: int = 0 if legacy_fp64_default else 4
        else:
            self.capsule_golden_iters = max(int(capsule_golden_iters), 0)
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self._cuda_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._const_uid: int = next(_NEXT_SOLVER_UID)
        self.active_backend: str = 'featherstone_gpu_nvrtc'

        self.P: int = self.tree.n_bodies
        self.D: int = self.tree.n_graph_nodes
        self.n_int: int = self.tree.n_beam_int_nodes
        self.n_q: int = self.tree.n_q
        self.n_v: int = self.tree.n_v
        self.n_act: int = self.tree.n_act
        self.n_actuators: int = self.tree.n_act
        self.n_feet: int = self.tree.n_feet
        self.n_colliders: int = self.tree.n_colliders
        self.n_beams: int = self.tree.n_beams
        self.n_tendons: int = 0
        self.n_joints: int = len(self.graph.joints) if self.graph is not None else self.tree.n_act
        self.n_sites: int = len(self.graph.contact_sites) if self.graph is not None else 0

        # 128-byte coalesced SoA stride (multiple of 32 lanes)
        self.soa_stride: int = ((self.batch + 31) // 32) * 32

        self._compile_and_allocate()
        self.reset()

    def _compile_and_allocate(self) -> None:
        tree = self.tree
        dev, dt_t = self.device, self.dtype
        B, S = self.batch, self.soa_stride
        use_fp64 = (dt_t == torch.float64)

        grav = self.world.gravity_m_s2 if self.world is not None else tree.gravity
        if grav == (0.0, 0.0, -9.81) and tree.gravity != (0.0, 0.0, -9.81):
            grav = tree.gravity
        self._gravity = tuple(float(g) for g in grav)

        sdf_cg = _SdfCodegen()
        sdf_code, sdf_vals = sdf_cg.emit(self.world)
        self._sdf_buf = torch.tensor(sdf_vals, device=dev, dtype=dt_t)
        mats = self.world.materials
        mat_mu_vals = [float(m.mu_scale) for m in mats] if mats else [1.0]
        n_mats_eff = max(len(mat_mu_vals), len(self._mat_props_rows) if self._mat_props_rows is not None else 0, 1)
        if len(mat_mu_vals) < n_mats_eff:
            mat_mu_vals = mat_mu_vals + [1.0] * (n_mats_eff - len(mat_mu_vals))
        self._mat_mu_table = torch.tensor(mat_mu_vals, device=dev, dtype=dt_t)
        if self._mat_props_rows is not None:
            mp_rows = list(self._mat_props_rows)
            if len(mp_rows) < n_mats_eff:
                mp_rows = mp_rows + [(1.0, 1.0, 1.0, 0.0, 0.0, 0.0)] * (n_mats_eff - len(mp_rows))
            self._mat_props = torch.tensor(mp_rows, device=dev, dtype=dt_t).contiguous()
        else:
            self._mat_props = torch.zeros((0,), device=dev, dtype=dt_t)

        beam_meta_i: list[int] = []
        beam_static_f: list[float] = []
        elem_static_f: list[float] = []
        beam_rest_int_flat: list[float] = []
        elem_cursor = 0
        z_cursor = 0
        max_e_pa = 0.0
        for bm in tree.beams:
            is_cant = bm.body_b < 0
            n_e = bm.n_elem
            m_int = n_e if is_cant else (n_e - 1)
            beam_meta_i.extend([bm.body_a, bm.body_b, n_e, elem_cursor, bm.int_node_start, z_cursor])
            beam_static_f.extend(float(v) for v in bm.clamp_a_7d)
            beam_static_f.extend(float(v) for v in bm.clamp_b_7d)
            beam_static_f.extend([float(bm.rayleigh_alpha), float(bm.rayleigh_beta)])

            if self.graph is not None and 0 <= bm.beam_idx < len(self.graph.beams):
                max_e_pa = max(max_e_pa, float(self.graph.beams[bm.beam_idx].youngs_modulus_pa))

            h_dt = self.dt
            K_t = torch.from_numpy(bm.K_e)
            M_t = torch.from_numpy(bm.M_e)
            A_t = (1.0 + h_dt * bm.rayleigh_alpha) * M_t + (h_dt * bm.rayleigh_beta + h_dt * h_dt) * K_t
            for ei in range(n_e):
                elem_static_f.append(float(bm.element_lengths_m[ei]))
                elem_static_f.extend(float(v) for v in bm.u_rest[ei].tolist())
                elem_static_f.extend(_pack_sparse26(K_t[ei]))
                elem_static_f.extend(_pack_sparse26(M_t[ei]))
                elem_static_f.extend(_pack_sparse26(A_t[ei]))

            int_poses = bm.node_poses_7d[1:] if is_cant else bm.node_poses_7d[1:n_e]
            for p7 in int_poses:
                beam_rest_int_flat.extend(float(v) for v in p7)

            elem_cursor += n_e
            z_cursor += m_int

        self._beam_meta_i = torch.tensor(beam_meta_i if beam_meta_i else [0], device=dev, dtype=torch.int32)
        self._beam_static_f = torch.tensor(beam_static_f if beam_static_f else [0.0], device=dev, dtype=dt_t)
        self._elem_static_f = torch.tensor(elem_static_f if elem_static_f else [0.0], device=dev, dtype=dt_t)
        self._beam_rest_int = torch.tensor(beam_rest_int_flat if beam_rest_int_flat else [0.0], device=dev, dtype=dt_t)

        src = _generate_featherstone_cuda_source(
            tree,
            use_fp64=use_fp64,
            n_sites=self.n_sites,
            n_joints_graph=self.n_joints,
            n_mats=n_mats_eff,
            max_contacts=self.max_contacts,
            pgs_iters=self.pgs_iters,
            erp=self.erp,
            cfm=self.cfm,
            speculative_margin=self.speculative_margin,
            max_baumgarte_vel=self.max_baumgarte_vel,
            gravity=self._gravity,
            sdf_code=sdf_code,
            condim=self.condim,
            torsional_mu=self.torsional_mu,
            rolling_mu=self.rolling_mu,
            split_impulse=self.split_impulse,
            frictionloss=self.frictionloss,
            solref=self.solref,
            solimp=self.solimp,
            noslip_iters=self.noslip_iters,
            noslip_tol=self.noslip_tol,
            coupled_elliptic_cone=self.coupled_elliptic_cone,
            warm_start_factor=self.warm_start_factor,
            contact_solver=self.contact_solver,
            tgs_substeps=self.tgs_substeps,
            has_mat_props=(self._mat_props_rows is not None),
            golden_iters=self.capsule_golden_iters,
        )
        src_hash = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
        stiff_fp32_guard = (not use_fp64) and (max_e_pa >= 1e10)
        use_fast_math = bool(self.fast_math) and (not use_fp64) and (not stiff_fp32_guard)
        prec_tag = 'fp64' if use_fp64 else ('fp32_fm' if use_fast_math else ('fp32_exact' if stiff_fp32_guard else 'fp32'))
        mod_key = f'fs_nvrtc_v9_{prec_tag}_{src_hash}'
        with torch.cuda.device(dev):
            dev_idx = dev.index if dev.index is not None else int(torch.cuda.current_device())
            cache_key = (mod_key, dev_idx)
            mod = _MODULE_CACHE.get(cache_key)
            if mod is None:
                opts: tuple[str, ...] = ('--use_fast_math',) if use_fast_math else ()
                mod = NvrtcModule(src, mod_key, extra_opts=opts, use_cache=True)
                mod.func('featherstone_reset_kernel')
                mod.func('featherstone_fk_kernel')
                mod.func('featherstone_diagnostics_kernel')
                mod.func('featherstone_step_kernel')
                _MODULE_CACHE[cache_key] = mod
        self._mod = mod
        self.topology_hash: str = f'{prec_tag}_{src_hash}' if use_fast_math else src_hash

        # Persistent 128-byte coalesced SoA state
        self.q_default = torch.tensor(tree.q_default, device=dev, dtype=dt_t)
        self.act_default = torch.tensor(tree.act_default, device=dev, dtype=dt_t)

        self.st_q_soa = torch.zeros((max(self.n_q, 1), S), device=dev, dtype=dt_t)
        self.st_qd_soa = torch.zeros((max(self.n_v, 1), S), device=dev, dtype=dt_t)
        self.st_q_tgt_soa = torch.zeros((max(self.n_act, 1), S), device=dev, dtype=dt_t)
        self.st_x_soa = torch.zeros((self.D, 7, S), device=dev, dtype=dt_t)
        self.st_v_soa = torch.zeros((self.D, 6, S), device=dev, dtype=dt_t)
        self._jpos_soa = torch.zeros((max(self.n_act, 1), S), device=dev, dtype=dt_t)
        self._jvel_soa = torch.zeros((max(self.n_act, 1), S), device=dev, dtype=dt_t)
        self.st_joint_torque_soa = torch.zeros((max(self.n_act, 1), S), device=dev, dtype=dt_t)
        self._all_jtrq_soa = torch.zeros((max(self.n_joints, 1), S), device=dev, dtype=dt_t)
        self.st_foot_f_soa = torch.zeros((max(self.n_feet, 1), 3, S), device=dev, dtype=dt_t)
        self.st_body_f_soa = torch.zeros((self.P, 3, S), device=dev, dtype=dt_t)
        self._body_col_f_soa = torch.zeros((self.P, 3, S), device=dev, dtype=dt_t)
        self._site_norm_soa = torch.zeros((max(self.n_sites, 1), S), device=dev, dtype=dt_t)

        self.st_dr_mass_scale = torch.ones((S,), device=dev, dtype=dt_t)
        self.st_dr_mu_scale = torch.ones((S,), device=dev, dtype=dt_t)
        self.st_dr_kp_scale = torch.ones((S,), device=dev, dtype=dt_t)
        self.st_dr_kd_scale = torch.ones((S,), device=dev, dtype=dt_t)
        self.st_dr_beam_scale = torch.ones((S,), device=dev, dtype=dt_t)

        # Zero-copy standard [B, ...] PyTorch tensor views
        self.q = self.st_q_soa[: self.n_q, :B].T
        self.qd = self.st_qd_soa[: self.n_v, :B].T
        self.act_target = self.st_q_tgt_soa[: self.n_act, :B].T
        self.x = self.st_x_soa[:, :, :B].permute(2, 0, 1)
        self.v = self.st_v_soa[:, :, :B].permute(2, 0, 1)
        self.joint_pos = self._jpos_soa[: self.n_act, :B].T
        self.joint_vel = self._jvel_soa[: self.n_act, :B].T
        self.joint_torque = self.st_joint_torque_soa[: self.n_act, :B].T
        self.act_state = self.joint_pos
        self.joint_torques = self._all_jtrq_soa[: self.n_joints, :B].T
        self.tendon_tensions = torch.zeros((B, 0), device=dev, dtype=dt_t)
        self.foot_contact_forces = (
            self.st_foot_f_soa[: self.n_feet, :, :B].permute(2, 0, 1)
            if self.n_feet > 0
            else torch.zeros((B, 0, 3), device=dev, dtype=dt_t)
        )
        self.body_contact_forces = self.st_body_f_soa[:, :, :B].permute(2, 0, 1)
        self.last_body_col_force = self._body_col_f_soa[:, :, :B].permute(2, 0, 1)
        self.last_site_normal = (
            self._site_norm_soa[: self.n_sites, :B].T
            if self.n_sites > 0
            else torch.zeros((B, 0), device=dev, dtype=dt_t)
        )
        self.last_self_contact_energy = torch.zeros((B,), device=dev, dtype=dt_t)

        self._failed_mask_u8 = torch.zeros((B,), device=dev, dtype=torch.uint8)
        self.failed_mask = self._failed_mask_u8.view(torch.bool)
        self._failed_any_u8 = torch.zeros((), device=dev, dtype=torch.uint8)
        self.failed = self._failed_any_u8.view(torch.bool)

        # Compact coalesced SoA scratch workspace (only internal bodies in ws_Ic!)
        n_internal = max(len({p for p in tree.parent if p >= 0}), 1)
        elem_bytes = 8 if use_fp64 else 4
        max_lim = max(sum(1 for flg in tree.has_limits if flg), 1)
        n_fric_raw = sum(
            1 for b in range(self.P) if tree.n_v_body[b] in (1, 3) for d in range(tree.n_v_body[b]) if self.frictionloss[tree.v_offset[b] + d] > 0.0
        )
        n_fric = max(n_fric_raw, 1) if n_fric_raw > 0 else 0
        nv_eff = max(self.n_v, 1)
        ic_reals = n_internal * 10
        j_reals = self.max_contacts * self.condim * nv_eff
        z_reals = (self.max_contacts * self.condim + max_lim + n_fric) * nv_eff
        bm_reals = max(self.n_int * 78, 1) if tree.has_beams else 1
        a_reals = (self.max_contacts * self.max_contacts) if self.contact_solver == 'newton' else 0
        l_reals = a_reals
        per_env_bytes = max((ic_reals + j_reals + z_reals + bm_reals + a_reals + l_reals) * elem_bytes, 1)
        raw_chunk = max(self.BLOCK_THREADS, self.MAX_WS_BYTES // per_env_bytes)
        aligned_chunk = max(self.BLOCK_THREADS, (raw_chunk // self.BLOCK_THREADS) * self.BLOCK_THREADS)
        if aligned_chunk > 16384:
            aligned_chunk = 16384
        self._ws_chunk = min(B, aligned_chunk)
        wsB = self._ws_chunk

        self._n_internal_bodies = n_internal
        self._ws_Ic = torch.empty((ic_reals, wsB), device=dev, dtype=dt_t)
        self._ws_J = torch.empty((j_reals, wsB), device=dev, dtype=dt_t)
        self._ws_Z = torch.empty((z_reals, wsB), device=dev, dtype=dt_t)
        self._ws_beam_z = torch.empty((bm_reals, wsB), device=dev, dtype=dt_t)
        if self.contact_solver == 'newton':
            self._ws_A = torch.empty((a_reals, wsB), device=dev, dtype=dt_t)
            self._ws_L = torch.empty((l_reals, wsB), device=dev, dtype=dt_t)
        else:
            self._ws_A = torch.empty((0,), device=dev, dtype=dt_t)
            self._ws_L = torch.empty((0,), device=dev, dtype=dt_t)

        if self.warm_start_factor > 0.0:
            self._warm_key = torch.zeros((self.max_contacts, S), device=dev, dtype=torch.int64)
            self._warm_lam = torch.zeros((self.max_contacts * 3, S), device=dev, dtype=dt_t)
        else:
            self._warm_key = torch.zeros((0,), device=dev, dtype=torch.int64)
            self._warm_lam = torch.zeros((0,), device=dev, dtype=dt_t)

        self._step_static_ptrs = [
            _ptr(self._sdf_buf),
            _ptr(self._mat_mu_table),
            _ptr(self._mat_props),
            _ptr(self._beam_meta_i),
            _ptr(self._beam_static_f),
            _ptr(self._elem_static_f),
            _ptr(self.st_dr_mass_scale),
            _ptr(self.st_dr_mu_scale),
            _ptr(self.st_dr_kp_scale),
            _ptr(self.st_dr_kd_scale),
            _ptr(self.st_dr_beam_scale),
            _ptr(self.st_q_soa),
            _ptr(self.st_qd_soa),
            _ptr(self.st_q_tgt_soa),
            _ptr(self.st_x_soa),
            _ptr(self.st_v_soa),
            _ptr(self._jpos_soa),
            _ptr(self._jvel_soa),
            _ptr(self.st_joint_torque_soa),
            _ptr(self._all_jtrq_soa),
            _ptr(self.st_foot_f_soa),
            _ptr(self.st_body_f_soa),
            _ptr(self._body_col_f_soa),
            _ptr(self._site_norm_soa),
            _ptr(self._failed_mask_u8),
            _ptr(self._failed_any_u8),
            _ptr(self._ws_Ic),
            _ptr(self._ws_J),
            _ptr(self._ws_Z),
            _ptr(self._ws_beam_z),
            _ptr(self._ws_A),
            _ptr(self._ws_L),
            _ptr(self._warm_key),
            _ptr(self._warm_lam),
        ]

        self.rest = torch.zeros((B, self.D, 7), device=dev, dtype=dt_t)
        self._rest_initialized = False

    def _launch_reset(self, mask_u8: torch.Tensor | None) -> None:
        B, S = self.batch, self.soa_stride
        blocks = (B + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int(S),
            _ptr(mask_u8),
            _ptr(self._beam_rest_int),
            _ptr(self.st_q_soa),
            _ptr(self.st_qd_soa),
            _ptr(self.st_q_tgt_soa),
            _ptr(self.st_x_soa),
            _ptr(self.st_v_soa),
            _ptr(self._jpos_soa),
            _ptr(self._jvel_soa),
            _ptr(self.st_joint_torque_soa),
            _ptr(self._all_jtrq_soa),
            _ptr(self.st_foot_f_soa),
            _ptr(self.st_body_f_soa),
            _ptr(self._body_col_f_soa),
            _ptr(self._site_norm_soa),
            _ptr(self._failed_mask_u8),
            _ptr(self._warm_key),
            _ptr(self._warm_lam),
        ]
        self._mod.launch('featherstone_reset_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def reset(self) -> None:
        """Reset all ``B`` environments to ``tree.q_default`` on GPU with zero host sync."""
        self._launch_reset(None)
        self._failed_any_u8.zero_()
        if not self._rest_initialized:
            self.rest.copy_(self.x)
            self._rest_initialized = True

    def reset_envs(self, env_mask: torch.Tensor) -> None:
        """Selectively reset only environments where ``env_mask`` is True on GPU (zero host sync)."""
        mask_u8 = torch.as_tensor(env_mask, device=self.device, dtype=torch.uint8).reshape(-1).contiguous()
        if mask_u8.numel() != self.batch:
            raise ValueError(f'env_mask length {mask_u8.numel()} does not match batch size {self.batch}')
        self._launch_reset(mask_u8)
        self.failed.copy_(self.failed_mask.any())

    def sync_fk(self) -> None:
        """Refresh ``.x``, ``.v``, ``.joint_pos``, and ``.joint_vel`` from current ``.q`` and ``.qd`` on GPU."""
        B, S = self.batch, self.soa_stride
        blocks = (B + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int(S),
            _ptr(self.st_q_soa),
            _ptr(self.st_qd_soa),
            _ptr(self.st_x_soa),
            _ptr(self.st_v_soa),
            _ptr(self._jpos_soa),
            _ptr(self._jvel_soa),
        ]
        self._mod.launch('featherstone_fk_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def set_root_state(
        self,
        *,
        pos: torch.Tensor | None = None,
        quat_xyzw: torch.Tensor | None = None,
        lin_vel_w: torch.Tensor | None = None,
        ang_vel_w: torch.Tensor | None = None,
        env_ids: torch.Tensor | Sequence[int] | None = None,
        root_idx: int = 0,
    ) -> None:
        """Write floating-base pose/velocity in world coordinates into ``q/qd`` and sync FK."""
        free_roots = [b for b in range(self.tree.n_bodies) if self.tree.joint_type[b] == JOINT_FREE]
        if root_idx >= len(free_roots):
            return
        tb = free_roots[root_idx]
        qo = self.tree.q_offset[tb]
        vo = self.tree.v_offset[tb]
        eids = (
            None
            if env_ids is None
            else (
                torch.where(env_ids.to(device=self.device).reshape(-1))[0]
                if isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.bool
                else torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
            )
        )
        if pos is not None:
            p = torch.as_tensor(pos, device=self.device, dtype=self.dtype)
            if p.ndim == 1:
                p = p[None]
            if eids is None:
                self.q[:, qo : qo + 3] = p
            else:
                self.q[eids, qo : qo + 3] = p
        if quat_xyzw is not None:
            q_in = unit(torch.as_tensor(quat_xyzw, device=self.device, dtype=self.dtype))
            if q_in.ndim == 1:
                q_in = q_in[None]
            if eids is None:
                self.q[:, qo + 3 : qo + 7] = q_in
            else:
                self.q[eids, qo + 3 : qo + 7] = q_in
        if lin_vel_w is not None or ang_vel_w is not None:
            q_cur = self.q[:, qo + 3 : qo + 7] if eids is None else self.q[eids, qo + 3 : qo + 7]
            q_inv = quat_conj(q_cur)
            if ang_vel_w is not None:
                ww = torch.as_tensor(ang_vel_w, device=self.device, dtype=self.dtype)
                if ww.ndim == 1:
                    ww = ww[None].expand(q_cur.shape[0], -1)
                wb = quat_rotate(q_inv, ww)
                if eids is None:
                    self.qd[:, vo : vo + 3] = wb
                else:
                    self.qd[eids, vo : vo + 3] = wb
            if lin_vel_w is not None:
                vw = torch.as_tensor(lin_vel_w, device=self.device, dtype=self.dtype)
                if vw.ndim == 1:
                    vw = vw[None].expand(q_cur.shape[0], -1)
                vb = quat_rotate(q_inv, vw)
                if eids is None:
                    self.qd[:, vo + 3 : vo + 6] = vb
                else:
                    self.qd[eids, vo + 3 : vo + 6] = vb
        self.sync_fk()

    def set_joint_state(
        self,
        position: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
        env_ids: torch.Tensor | Sequence[int] | None = None,
    ) -> None:
        """Write actuated joint positions/velocities directly into ``q/qd`` and sync FK."""
        if self.n_act == 0:
            return
        valid_q_pairs = [(i, c) for i, c in enumerate(self.tree.q_idx_of_act) if c >= 0]
        valid_v_pairs = [(i, c) for i, c in enumerate(self.tree.v_idx_of_act) if c >= 0]
        eids = (
            None
            if env_ids is None
            else (
                torch.where(env_ids.to(device=self.device).reshape(-1))[0]
                if isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.bool
                else torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
            )
        )
        if position is not None and valid_q_pairs:
            pos = torch.as_tensor(position, device=self.device, dtype=self.dtype)
            if pos.ndim == 1:
                pos = pos[None]
            a_idx = torch.tensor([p[0] for p in valid_q_pairs], device=self.device, dtype=torch.long)
            q_cols = torch.tensor([p[1] for p in valid_q_pairs], device=self.device, dtype=torch.long)
            pos_sel = pos[:, a_idx]
            if eids is None:
                self.q[:, q_cols] = pos_sel
            else:
                self.q[eids[:, None], q_cols[None, :]] = pos_sel
        if velocity is not None and valid_v_pairs:
            vel = torch.as_tensor(velocity, device=self.device, dtype=self.dtype)
            if vel.ndim == 1:
                vel = vel[None]
            a_idx = torch.tensor([p[0] for p in valid_v_pairs], device=self.device, dtype=torch.long)
            v_cols = torch.tensor([p[1] for p in valid_v_pairs], device=self.device, dtype=torch.long)
            vel_sel = vel[:, a_idx]
            if eids is None:
                self.qd[:, v_cols] = vel_sel
            else:
                self.qd[eids[:, None], v_cols[None, :]] = vel_sel
        self.sync_fk()

    def apply_domain_rand(
        self,
        env_mask: torch.Tensor | Sequence[bool],
        *,
        mass_scale: torch.Tensor | Sequence[float] | float | None = None,
        mu_scale: torch.Tensor | Sequence[float] | float | None = None,
        kp_scale: torch.Tensor | Sequence[float] | float | None = None,
        kd_scale: torch.Tensor | Sequence[float] | float | None = None,
        joint_kp_scale: torch.Tensor | Sequence[float] | float | None = None,
        joint_kd_scale: torch.Tensor | Sequence[float] | float | None = None,
        beam_stiffness_scale: torch.Tensor | Sequence[float] | float | None = None,
        **_ignored_compat_kwargs: Any,
    ) -> None:
        """Apply per-environment domain randomization in-place on GPU with zero CPU-GPU sync."""
        dev, dt_t, B = self.device, self.dtype, self.batch
        mask = torch.as_tensor(env_mask, device=dev, dtype=torch.bool).reshape(-1)
        if mask.shape != (B,):
            raise ValueError(f'env_mask shape {tuple(mask.shape)} != {(B,)}')

        eff_kp = joint_kp_scale if joint_kp_scale is not None else kp_scale
        eff_kd = joint_kd_scale if joint_kd_scale is not None else kd_scale

        for dst, val in (
            (self.st_dr_mass_scale, mass_scale),
            (self.st_dr_mu_scale, mu_scale),
            (self.st_dr_kp_scale, eff_kp),
            (self.st_dr_kd_scale, eff_kd),
            (self.st_dr_beam_scale, beam_stiffness_scale),
        ):
            if val is None:
                continue
            if isinstance(val, (int, float)):
                v_b = torch.full((B,), float(val), device=dev, dtype=dt_t)
                dst[:B].copy_(torch.where(mask, v_b, dst[:B]))
            else:
                t = torch.as_tensor(val, device=dev, dtype=dt_t).reshape(-1)
                if t.numel() == 1:
                    dst[:B].copy_(torch.where(mask, t.expand(B), dst[:B]))
                elif t.numel() == B:
                    dst[:B].copy_(torch.where(mask, t, dst[:B]))
                else:
                    dst[:B].masked_scatter_(mask, t)

    def eval_diagnostics(self, rhs: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Run diagnostic NVRTC kernel returning exact GPU FK, RNEA, CRBA ``M(q)``, and sparse LTDL solve."""
        B, S, nv = self.batch, self.soa_stride, self.n_v
        dev, dt_t = self.device, self.dtype
        out_x_soa = torch.empty((self.P, 7, B), device=dev, dtype=dt_t)
        out_v_soa = torch.empty((self.P, 6, B), device=dev, dtype=dt_t)
        out_c = torch.empty((B, nv), device=dev, dtype=dt_t)
        out_M = torch.empty((B, nv, nv), device=dev, dtype=dt_t)
        ws_ic = torch.empty((self._n_internal_bodies * 10, B), device=dev, dtype=dt_t)

        if rhs is not None:
            rhs_t = torch.as_tensor(rhs, device=dev, dtype=dt_t)
            if rhs_t.ndim == 1:
                rhs_t = rhs_t[None].expand(B, -1)
            rhs_t = rhs_t.contiguous()
            out_sol = torch.empty((B, nv), device=dev, dtype=dt_t)
        else:
            rhs_t = None
            out_sol = None

        blocks = (B + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int(S),
            _ptr(self.st_q_soa),
            _ptr(self.st_qd_soa),
            _ptr(self.st_dr_mass_scale),
            _ptr(rhs_t),
            _ptr(ws_ic),
            _ptr(out_x_soa),
            _ptr(out_v_soa),
            _ptr(out_c),
            _ptr(out_M),
            _ptr(out_sol),
        ]
        self._mod.launch('featherstone_diagnostics_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        res: dict[str, torch.Tensor] = {
            'x': out_x_soa.permute(2, 0, 1).contiguous(),
            'v': out_v_soa.permute(2, 0, 1).contiguous(),
            'c_bias': out_c,
            'M': out_M,
        }
        if out_sol is not None:
            res['solve'] = out_sol
        return res

    def _launch_step_chunks(self, n_steps: int) -> None:
        c_scalar = ctypes.c_double if self.dtype == torch.float64 else ctypes.c_float
        B, S, chunk = self.batch, self.soa_stride, self._ws_chunk
        for env_off in range(0, B, chunk):
            wsB = min(chunk, B - env_off)
            blocks = (wsB + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            args = [
                ctypes.c_int(B),
                ctypes.c_int(S),
                ctypes.c_int(env_off),
                ctypes.c_int(wsB),
                ctypes.c_int(n_steps),
                c_scalar(self.dt),
                c_scalar(self._baked_dt),
                *self._step_static_ptrs,
            ]
            self._mod.launch('featherstone_step_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def step(self, targets: torch.Tensor | None = None, steps: int = 1) -> None:
        """Advance all ``B`` environments by ``steps`` substeps in one fused NVRTC kernel launch."""
        if targets is not None and self.n_act > 0:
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

        cg_key = (self._const_uid, n_steps, self.dt)
        graph = self._cuda_graphs.get(cg_key)
        if graph is None:
            mutable = [
                self.st_q_soa,
                self.st_qd_soa,
                self.st_x_soa,
                self.st_v_soa,
                self._jpos_soa,
                self._jvel_soa,
                self.st_joint_torque_soa,
                self._all_jtrq_soa,
                self.st_foot_f_soa,
                self.st_body_f_soa,
                self._body_col_f_soa,
                self._site_norm_soa,
                self._failed_mask_u8,
                self._failed_any_u8,
            ]
            if self.warm_start_factor > 0.0:
                mutable.extend([self._warm_key, self._warm_lam])
            saved = [t.clone() for t in mutable]
            try:
                warmup_stream = torch.cuda.Stream(device=self.device)
                warmup_stream.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(warmup_stream):
                    for _ in range(2):
                        self._launch_step_chunks(n_steps)
                torch.cuda.current_stream(device=self.device).wait_stream(warmup_stream)

                for t, s in zip(mutable, saved):
                    t.copy_(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._launch_step_chunks(n_steps)
                for t, s in zip(mutable, saved):
                    t.copy_(s)
            except Exception:
                for t, s in zip(mutable, saved):
                    t.copy_(s)
                raise
            if len(self._cuda_graphs) >= 8:
                self._cuda_graphs.pop(next(iter(self._cuda_graphs)))
            self._cuda_graphs[cg_key] = graph

        graph.replay()

    def close(self) -> None:
        """Release cached CUDA Graphs."""
        self._cuda_graphs.clear()
