"""Unified Coupled NVRTC ``sm_120`` GPU Multi-Body, Mesh-Collision, Constraints & Beams Kernel.

Compiles an arbitrary multi-robot + free-rigid-object + ``ComposableSDFWorld`` + ``GpuTriangleBVH``
+ bilateral equality constraint + self-collision + hybrid-beam scene into ONE topology-specialized
CUDA C++ module via ``serpworm.physics.rom_nvrtc.NvrtcModule`` (zero ``nvcc``).

Key invariants:
  * 1 CUDA thread = 1 parallel environment, SoA coalesced workspace, zero host sync.
  * Strict NVRTC ``sm_120`` compliance: ZERO capturing ``[&]`` lambdas (POD structs + ``__device__``
    functions only), ZERO raw ``data_ptr()`` caches (SHA-256 source hash + monotonic UIDs).
  * Joint Coupled Delassus PGS solving in ONE unified loop:
      - Bilateral equality constraints (``weld``, ``connect``, ``mimic``, ``distance``) via exact
        dense Cholesky block updates + nonlinear mass-metric Gauss-Newton post-stabilization,
      - Articulated robot links vs ``GpuTriangleBVH`` triangle meshes, ``ComposableSDFWorld``,
        self-collision pairs, AND dynamic free rigid objects with exact Newton's 3rd law coupled
        Delassus blocks ``J_r M_r^-1 J_r^T + J_obj M_obj^-1 J_obj^T``,
      - Dynamic free rigid objects vs each other (Box-Box SAT 4-pt manifolds / GJK-EPA convex
        hulls / analytic round shapes), vs ``GpuTriangleBVH``, AND vs ``ComposableSDFWorld``,
      - Unilateral joint limits.
  * Strict per-env ``failed_mask`` NaN/Inf isolation (zero cross-env contamination).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.collision.narrowphase_gpu import COLLISION_DEVICE_CUH, _MeshTables, _ShapeTables, _sdf_samples
from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CollisionShape,
    CompoundShape,
    SphereShape,
)
from flexgraph.featherstone.constraints import EQ_KINDS, EqualityConstraintSpec
from flexgraph.featherstone.tree import (
    ArticulationTree,
    FeatherstoneRefSolver,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_SPHERICAL,
    _quat_conj_np,
    _quat_mul_np,
    _quat_rotate_np,
    resolve_frictionloss_for_tree,
)
from flexgraph.gpu_nvrtc import _SdfCodegen, _load_common_cuh, _pack_sparse26
from flexgraph.sdf_world import ComposableSDFWorld
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'RobotSlice',
    'CompiledRobotCollider',
    'CompiledEq',
    'CompiledFreeObject',
    'CompiledUnifiedScene',
    'compile_unified_scene',
    'compile_unified_module',
    'is_unified_kernel_available',
]

_NVRTC_OPTS: tuple[str, ...] = ('--std=c++17',)


def is_unified_kernel_available() -> bool:
    """Return True when CUDA + bundled NVRTC runtime are available."""
    return bool(is_nvrtc_available())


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


def _quat_xyzw_to_mat_np(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _min_rot_z_to_np(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    d = v / n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.dot(z, d))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    ax = np.cross(z, d)
    s = float(np.linalg.norm(ax))
    ax = ax / s
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


# ---------------------------------------------------------------------------
# Compiled Scene IR Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class RobotSlice:
    name: str
    robot_idx: int
    body_start: int
    body_count: int
    graph_body_start: int
    q_start: int
    q_count: int
    v_start: int
    v_count: int
    act_start: int
    act_count: int
    foot_start: int
    foot_count: int
    col_start: int
    col_count: int
    eq_start: int
    eq_count: int
    eq_row_start: int
    eq_row_count: int
    beam_start: int
    beam_count: int
    body_names: list[str]
    graph_body_names: list[str]
    act_names: list[str]
    joint_names: list[str]
    tree: ArticulationTree
    use_external_actuator: bool
    tendon_start: int = 0
    tendon_count: int = 0
    tendon_names: list[str] = field(default_factory=list)


@dataclass
class CompiledRobotCollider:
    body_id: int  # global tree body id
    foot_id: int  # global foot id (-1 if not foot)
    shape_id: int  # index into unified shape tables
    shape: CollisionShape
    local_pos: tuple[float, float, float]
    local_R: tuple[float, ...]  # 9-element row-major 3x3
    p_a: tuple[float, float, float]
    p_b: tuple[float, float, float]
    radius: float
    length: float
    box_half: tuple[float, float, float]
    kind: int  # 0=sphere, 1=capsule, 2=box
    bound_rad: float
    mu: float
    restitution: float
    name: str
    torsional_mu: float = 0.0
    rolling_mu: float = 0.0


@dataclass
class CompiledEq:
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


@dataclass
class CompiledFreeObject:
    name: str
    obj_idx: int
    shape_id: int
    shape: CollisionShape
    mass: float
    inv_mass: float
    inertia: np.ndarray  # (3, 3)
    inv_inertia: np.ndarray  # (3, 3)
    init_x: tuple[float, float, float, float, float, float, float]  # px,py,pz,qx,qy,qz,qw
    init_v: tuple[float, float, float, float, float, float]  # vx,vy,vz,wx,wy,wz
    mu: float
    restitution: float
    fixed: bool
    bound_rad: float
    lin_damp: float
    ang_damp: float
    half_extents: tuple[float, float, float] = (0.1, 0.1, 0.1)
    rmin: float = 0.05
    torsional_mu: float = 0.0
    rolling_mu: float = 0.0


@dataclass
class CompiledUnifiedScene:
    robots: list[RobotSlice]
    n_bodies: int
    n_q: int
    n_v: int
    n_act: int
    n_feet: int
    n_beams: int
    n_beam_int: int
    parent: list[int]
    joint_type: list[int]
    q_offset: list[int]
    v_offset: list[int]
    n_v_body: list[int]
    tree_to_graph: list[int]
    graph_to_tree: list[int]
    act_idx_of_body: list[int]
    use_internal_pd: list[int]
    has_limits: list[int]
    q_idx_of_act: list[int]
    v_idx_of_act: list[int]
    body_of_act: list[int]
    X_T_pos: list[tuple[float, float, float]]
    X_T_quat: list[tuple[float, float, float, float]]
    anchor_b: list[tuple[float, float, float]]
    axis_local: list[tuple[float, float, float]]
    com: list[tuple[float, float, float]]
    mass: list[float]
    I_body: list[tuple[float, ...]]
    I10: list[float]
    kp: list[float]
    kd: list[float]
    tau_max: list[float]
    omega_max: list[float]
    q_min: list[float]
    q_max: list[float]
    armature: list[float]
    q_default: list[float]
    act_default: list[float]
    ltdl_row_ptr: list[int]
    ltdl_col_idx: list[int]
    ltdl_lut: list[int]
    nnz_ltdl: int
    rcols: list[CompiledRobotCollider]
    self_pairs: list[tuple[int, int]]
    eqs: list[CompiledEq]
    n_eq_rows: int
    objects: list[CompiledFreeObject]
    all_shapes: list[CollisionShape]
    beams: list[tuple[int, int, Any]]  # (body_offset, int_offset, BeamCouplingSpec)
    gravity: tuple[float, float, float]
    sdf_world: ComposableSDFWorld | None
    bvhs: list[tuple[Any, float, float]]  # (GpuTriangleBVH, mu, restitution)
    body_fixed_graph: list[bool] = field(default_factory=list)
    body_mass_graph: list[float] = field(default_factory=list)
    body_com_spec_graph: list[tuple[float, float, float]] = field(default_factory=list)
    frictionloss: list[float] = field(default_factory=list)
    scene_condim: int = 3
    n_tendons: int = 0
    ten_meta_i: list[int] = field(default_factory=list)
    ten_wp_body: list[int] = field(default_factory=list)
    ten_wp_loc: list[float] = field(default_factory=list)
    ten_wp_wrap: list[float] = field(default_factory=list)
    ten_static_f: list[float] = field(default_factory=list)
    ten_names: list[str] = field(default_factory=list)
    enable_beam_contact: bool = True
    enable_beam_self_contact: bool = False
    beam_contact_k: float = 4000.0
    beam_contact_c: float = 20.0
    beam_contact_mu: float = 0.5
    beam_int_owner: list[int] = field(default_factory=list)
    beam_int_radii: list[float] = field(default_factory=list)
    body_anc_start: list[int] = field(default_factory=list)
    body_anc_cnt: list[int] = field(default_factory=list)
    body_anc_dofs: list[int] = field(default_factory=list)
    body_comp_start: list[int] = field(default_factory=list)
    body_comp_cnt: list[int] = field(default_factory=list)
    body_comp_dofs: list[int] = field(default_factory=list)
    dof_body: list[int] = field(default_factory=list)


_TENDON_MODE_MAP: dict[str, int] = {'crank': 0, 'legacy_wrap': 1, 'capstan': 2, 'linear': 3}


# ---------------------------------------------------------------------------
# Scene Compiler (Multi-Robot Forest + Colliders + Equalities + Free Objects)
# ---------------------------------------------------------------------------
def _apply_root_pose(
    tree: ArticulationTree,
    root_pose: Sequence[float] | None,
) -> tuple[list[float], list[tuple[float, float, float]], list[tuple[float, float, float, float]]]:
    q_def = list(tree.q_default)
    xt_pos = list(tree.X_T_pos)
    xt_quat = list(tree.X_T_quat)
    if root_pose is None:
        return q_def, xt_pos, xt_quat
    rp = [float(v) for v in root_pose]
    if len(rp) == 3:
        pos = (rp[0], rp[1], rp[2])
        quat: tuple[float, float, float, float] | None = None
    elif len(rp) == 7:
        pos = (rp[0], rp[1], rp[2])
        qn = math.sqrt(rp[3] ** 2 + rp[4] ** 2 + rp[5] ** 2 + rp[6] ** 2)
        if qn < 1e-12:
            quat = (0.0, 0.0, 0.0, 1.0)
        else:
            quat = (rp[3] / qn, rp[4] / qn, rp[5] / qn, rp[6] / qn)
    else:
        raise ValueError(f'root_pose must have length 3 or 7, got {len(rp)}')

    # Apply to primary root (and shift additional floating/fixed roots consistently by delta)
    first_root = next((b for b in range(tree.n_bodies) if tree.parent[b] < 0), -1)
    if first_root < 0:
        return q_def, xt_pos, xt_quat
    if tree.joint_type[first_root] == JOINT_FREE:
        qo0 = tree.q_offset[first_root]
        delta = (pos[0] - q_def[qo0], pos[1] - q_def[qo0 + 1], pos[2] - q_def[qo0 + 2])
    else:
        p0 = xt_pos[first_root]
        delta = (pos[0] - p0[0], pos[1] - p0[1], pos[2] - p0[2])

    for b in range(tree.n_bodies):
        if tree.parent[b] >= 0:
            continue
        if tree.joint_type[b] == JOINT_FREE:
            qo = tree.q_offset[b]
            q_def[qo + 0] += delta[0]
            q_def[qo + 1] += delta[1]
            q_def[qo + 2] += delta[2]
            if quat is not None and b == first_root:
                q_def[qo + 3 : qo + 7] = list(quat)
        else:
            p0 = xt_pos[b]
            xt_pos[b] = (p0[0] + delta[0], p0[1] + delta[1], p0[2] + delta[2])
            if quat is not None and b == first_root:
                xt_quat[b] = quat
    return q_def, xt_pos, xt_quat


def _compute_body_sparsity_tables(
    nb_raw: int,
    nv_raw: int,
    parent: Sequence[int],
    v_offset: Sequence[int],
    n_v_body: Sequence[int],
    ltdl_row_ptr: Sequence[int],
    ltdl_col_idx: Sequence[int],
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int], list[int]]:
    """Precompute per-body sorted kinematic ancestor DoFs and M^-1 connected-component DoFs."""
    body_anc_start: list[int] = []
    body_anc_cnt: list[int] = []
    body_anc_dofs: list[int] = []
    for b in range(nb_raw):
        anc: list[int] = []
        cur = b
        while cur >= 0:
            vo = int(v_offset[cur])
            nvb = int(n_v_body[cur])
            for k in range(vo, vo + nvb):
                anc.append(k)
            cur = int(parent[cur])
        anc.sort()
        body_anc_start.append(len(body_anc_dofs))
        body_anc_cnt.append(len(anc))
        body_anc_dofs.extend(anc)

    dsu = list(range(nv_raw))

    def _find(x: int) -> int:
        while dsu[x] != x:
            dsu[x] = dsu[dsu[x]]
            x = dsu[x]
        return x

    for k in range(nv_raw):
        rk = _find(k)
        for idx in range(int(ltdl_row_ptr[k]), int(ltdl_row_ptr[k + 1])):
            ri = _find(int(ltdl_col_idx[idx]))
            if rk != ri:
                dsu[ri] = rk

    comp_groups: dict[int, list[int]] = {}
    for k in range(nv_raw):
        comp_groups.setdefault(_find(k), []).append(k)

    body_comp_start: list[int] = []
    body_comp_cnt: list[int] = []
    body_comp_dofs: list[int] = []
    for b in range(nb_raw):
        st_a = body_anc_start[b]
        cn_a = body_anc_cnt[b]
        roots = {_find(body_anc_dofs[st_a + m]) for m in range(cn_a)}
        comp = sorted(d for r in roots for d in comp_groups[r])
        body_comp_start.append(len(body_comp_dofs))
        body_comp_cnt.append(len(comp))
        body_comp_dofs.extend(comp)

    dof_body = [0] * nv_raw
    for b in range(nb_raw):
        vo = int(v_offset[b])
        for k in range(vo, vo + int(n_v_body[b])):
            dof_body[k] = b

    return (
        body_anc_start,
        body_anc_cnt,
        body_anc_dofs,
        body_comp_start,
        body_comp_cnt,
        body_comp_dofs,
        dof_body,
    )


def _tree_distance(parent: Sequence[int], a: int, b: int) -> int:
    anc_a: dict[int, int] = {}
    cur, d = a, 0
    while cur >= 0:
        anc_a[cur] = d
        cur = parent[cur]
        d += 1
    cur, d = b, 0
    while cur >= 0:
        if cur in anc_a:
            return d + anc_a[cur]
        cur = parent[cur]
        d += 1
    return 999


def compile_unified_scene(
    robot_entries: Sequence[Any],
    object_specs: Sequence[Any],
    *,
    sdf_world: ComposableSDFWorld | None,
    bvhs: Sequence[tuple[Any, float, float]],
    gravity: tuple[float, float, float],
    default_condim: int = 3,
    default_torsional_mu: float = 0.005,
    default_rolling_mu: float = 0.0005,
    enable_beam_contact: bool = True,
    enable_beam_self_contact: bool | None = None,
    beam_contact_k: float = 4000.0,
    beam_contact_c: float = 20.0,
    beam_contact_mu: float = 0.5,
) -> CompiledUnifiedScene:
    """Merge arbitrary articulated robots, equalities, colliders, self-pairs & free objects."""
    robots: list[RobotSlice] = []
    parent: list[int] = []
    joint_type: list[int] = []
    q_offset: list[int] = []
    v_offset: list[int] = []
    n_v_body: list[int] = []
    tree_to_graph: list[int] = []
    graph_to_tree: list[int] = []
    act_idx_of_body: list[int] = []
    use_internal_pd: list[int] = []
    has_limits: list[int] = []
    q_idx_of_act: list[int] = []
    v_idx_of_act: list[int] = []
    body_of_act: list[int] = []
    X_T_pos: list[tuple[float, float, float]] = []
    X_T_quat: list[tuple[float, float, float, float]] = []
    anchor_b: list[tuple[float, float, float]] = []
    axis_local: list[tuple[float, float, float]] = []
    com: list[tuple[float, float, float]] = []
    mass: list[float] = []
    I_body: list[tuple[float, ...]] = []
    I10: list[float] = []
    kp: list[float] = []
    kd: list[float] = []
    tau_max: list[float] = []
    omega_max: list[float] = []
    q_min: list[float] = []
    q_max: list[float] = []
    armature: list[float] = []
    frictionloss_all: list[float] = []
    q_default: list[float] = []
    scene_condim = int(default_condim)
    act_default: list[float] = []
    rcols: list[CompiledRobotCollider] = []
    self_pairs: list[tuple[int, int]] = []
    eqs: list[CompiledEq] = []
    all_shapes: list[CollisionShape] = []
    beams: list[tuple[int, int, Any]] = []
    body_fixed_graph: list[bool] = []
    body_mass_graph: list[float] = []
    body_com_spec_graph: list[tuple[float, float, float]] = []
    ten_meta_i: list[int] = []
    ten_wp_body: list[int] = []
    ten_wp_loc: list[float] = []
    ten_wp_wrap: list[float] = []
    ten_static_f: list[float] = []
    ten_names: list[str] = []
    beam_int_owner: list[int] = []
    beam_int_radii: list[float] = []
    ten_grp_cursor = 0
    any_spec_sc = False

    nb_off = 0
    gb_off = 0
    nq_off = 0
    nv_off = 0
    nact_off = 0
    nfoot_off = 0
    eq_row_cursor = 0
    int_node_off = 0

    # Per-DoF lower-triangular adjacency for unified sparse L^T D L
    ltdl_adj_lower: list[set[int]] = []

    for r_idx, entry in enumerate(robot_entries):
        tree: ArticulationTree = entry._compiled_tree
        graph = tree.source_graph
        nb_r, nq_r, nv_r, nact_r = tree.n_bodies, tree.n_q, tree.n_v, tree.n_act
        q_def_r, xt_pos_r, xt_quat_r = _apply_root_pose(tree, entry.root_pose)
        use_ext_act = entry.actuator_cfg is not None

        # Reflected actuator armature N^2 * J_rotor (optional)
        arm_r = list(tree.armature)
        if use_ext_act and entry.add_actuator_armature and nact_r > 0:
            cfg = entry.actuator_cfg
            g_ratio = np.broadcast_to(np.asarray(cfg.gear_ratio, dtype=np.float64), (nact_r,))
            j_rot = np.broadcast_to(np.asarray(cfg.j_rotor, dtype=np.float64), (nact_r,))
            j_ref = g_ratio * g_ratio * j_rot
            for a_i in range(nact_r):
                vi = tree.v_idx_of_act[a_i]
                if 0 <= vi < nv_r:
                    arm_r[vi] = max(arm_r[vi], float(j_ref[a_i]))

        # Reserve L^T D L sets
        for _ in range(nv_r):
            ltdl_adj_lower.append(set())
        for k_l, i_l in tree.ltdl_pairs:
            ltdl_adj_lower[nv_off + k_l].add(nv_off + i_l)

        # Bodies
        for b in range(nb_r):
            parent.append(-1 if tree.parent[b] < 0 else nb_off + tree.parent[b])
            joint_type.append(tree.joint_type[b])
            q_offset.append(nq_off + tree.q_offset[b])
            v_offset.append(nv_off + tree.v_offset[b])
            n_v_body.append(tree.n_v_body[b])
            tree_to_graph.append(gb_off + tree.tree_to_graph_body[b])
            aid = tree.act_idx_of_body[b]
            act_idx_of_body.append(-1 if aid < 0 else nact_off + aid)
            # When using external BrushlessActuatorModel, disable internal PD on actuated joints
            use_internal_pd.append(0 if (use_ext_act and aid >= 0) else 1)
            has_limits.append(1 if tree.has_limits[b] else 0)
            X_T_pos.append(xt_pos_r[b])
            X_T_quat.append(xt_quat_r[b])
            anchor_b.append(tree.anchor_b[b])
            axis_local.append(tree.axis_local[b])
            com.append(tree.com[b])
            mass.append(tree.mass[b])
            I_body.append(tree.I_body[b])
            I10.extend(_pack_rb10(tree.mass[b], tree.com[b], tree.I_body[b]))
            kp.append(0.0 if (use_ext_act and aid >= 0) else tree.kp[b])
            # For BLDC-actuated joints, Stribeck + viscous damping is modeled inside BrushlessActuatorModel
            kd.append(0.0 if (use_ext_act and aid >= 0) else tree.kd[b])
            tau_max.append(tree.tau_max[b])
            omega_max.append(tree.omega_max[b])
            q_min.append(tree.q_min[b])
            q_max.append(tree.q_max[b])

        for gb in range(nb_r):
            tb_local = tree.graph_to_tree_body[gb]
            graph_to_tree.append(nb_off + tb_local)
            is_fixed_b = (tree.parent[tb_local] < 0) and (tree.joint_type[tb_local] == JOINT_FIXED)
            body_fixed_graph.append(is_fixed_b)
            body_mass_graph.append(float(tree.mass[tb_local]))
            if graph is not None and gb < len(graph.bodies):
                body_com_spec_graph.append(tuple(float(v) for v in graph.bodies[gb].com_local))
            else:
                ab_l = tree.anchor_b[tb_local]
                cm_l = tree.com[tb_local]
                body_com_spec_graph.append((cm_l[0] + ab_l[0], cm_l[1] + ab_l[1], cm_l[2] + ab_l[2]))

        for a in range(nact_r):
            q_idx_of_act.append(-1 if tree.q_idx_of_act[a] < 0 else nq_off + tree.q_idx_of_act[a])
            v_idx_of_act.append(-1 if tree.v_idx_of_act[a] < 0 else nv_off + tree.v_idx_of_act[a])
            body_of_act.append(-1 if tree.body_of_act[a] < 0 else nb_off + tree.body_of_act[a])

        armature.extend(arm_r)
        fl_r = resolve_frictionloss_for_tree(tree, getattr(entry, 'frictionloss', None))
        frictionloss_all.extend(fl_r)
        q_default.extend(q_def_r)
        act_default.extend(tree.act_default)
        r_cd = getattr(entry, 'condim', None)
        if r_cd is not None:
            scene_condim = max(scene_condim, int(r_cd))
        r_tmu = float(default_torsional_mu if getattr(entry, 'torsional_mu', None) is None else entry.torsional_mu)
        r_rmu = float(default_rolling_mu if getattr(entry, 'rolling_mu', None) is None else entry.rolling_mu)

        # Reference FP64 FK on this robot (for equality compilation & default-pose self-collision filter)
        ref = FeatherstoneRefSolver(tree, device='cpu', dtype=torch.float64)
        # Update ref tree defaults/X_T to reflect root_pose
        fk_res = ref.fk(torch.tensor(q_def_r, dtype=torch.float64))
        p_w_r = [p.numpy() for p in fk_res['p_w']]
        R_w_r = [R.numpy() for R in fk_res['R_w']]
        q_w_r = [q.numpy() for q in fk_res['q_w']]
        # If root_pose shifted a fixed root, adjust ref FK poses accordingly
        if entry.root_pose is not None:
            for b in range(nb_r):
                if tree.parent[b] < 0 and tree.joint_type[b] == JOINT_FIXED:
                    # Recompute exact FK with shifted X_T
                    p_w_r_new: list[np.ndarray] = []
                    R_w_r_new: list[np.ndarray] = []
                    q_w_r_new: list[np.ndarray] = []
                    for bb in range(nb_r):
                        jt_b = tree.joint_type[bb]
                        par_b = tree.parent[bb]
                        if jt_b == JOINT_FREE:
                            qo = tree.q_offset[bb]
                            pw_b = np.array(q_def_r[qo : qo + 3], dtype=np.float64)
                            qw_b = np.array(q_def_r[qo + 3 : qo + 7], dtype=np.float64)
                            qw_b = qw_b / max(float(np.linalg.norm(qw_b)), 1e-15)
                        elif par_b < 0:
                            pw_b = np.array(xt_pos_r[bb], dtype=np.float64)
                            qw_b = np.array(xt_quat_r[bb], dtype=np.float64)
                            qw_b = qw_b / max(float(np.linalg.norm(qw_b)), 1e-15)
                        else:
                            qt = np.array(xt_quat_r[bb], dtype=np.float64)
                            rr = np.array(xt_pos_r[bb], dtype=np.float64)
                            qrel = qt.copy()
                            if jt_b == JOINT_REVOLUTE:
                                ang = q_def_r[tree.q_offset[bb]]
                                sh, ch = math.sin(0.5 * ang), math.cos(0.5 * ang)
                                ax = np.array(tree.axis_local[bb], dtype=np.float64)
                                qrel = _quat_mul_np(qt, np.array([ax[0] * sh, ax[1] * sh, ax[2] * sh, ch]))
                                qrel = qrel / max(float(np.linalg.norm(qrel)), 1e-15)
                            elif jt_b == JOINT_PRISMATIC:
                                ax = np.array(tree.axis_local[bb], dtype=np.float64)
                                rr = rr + q_def_r[tree.q_offset[bb]] * _quat_rotate_np(qt, ax)
                            elif jt_b == JOINT_SPHERICAL:
                                qo_b = tree.q_offset[bb]
                                qj_b = np.array(q_def_r[qo_b : qo_b + 4], dtype=np.float64)
                                qj_b = qj_b / max(float(np.linalg.norm(qj_b)), 1e-15)
                                qrel = _quat_mul_np(qt, qj_b)
                                qrel = qrel / max(float(np.linalg.norm(qrel)), 1e-15)
                            pw_b = p_w_r_new[par_b] + R_w_r_new[par_b] @ rr
                            qw_b = _quat_mul_np(q_w_r_new[par_b], qrel)
                            qw_b = qw_b / max(float(np.linalg.norm(qw_b)), 1e-15)
                        p_w_r_new.append(pw_b)
                        q_w_r_new.append(qw_b)
                        R_w_r_new.append(_quat_xyzw_to_mat_np(qw_b))
                    p_w_r, R_w_r, q_w_r = p_w_r_new, R_w_r_new, q_w_r_new
                    break

        # Extract robot colliders (upgrading exact Box MeshColliderSpecs like Franka finger pads!)
        box_mc_lookup: dict[tuple[int, str], Any] = {}
        if entry.use_box_colliders and graph is not None:
            for mc in getattr(graph, 'mesh_colliders', ()):
                if str(mc.geom_type).lower() == 'box' and len(mc.dims) >= 3:
                    tb_mc = tree.graph_to_tree_body[int(mc.body_id)]
                    base_nm = mc.name[:-3] if mc.name.endswith('_mc') else mc.name
                    box_mc_lookup[(tb_mc, base_nm)] = mc
                    box_mc_lookup[(tb_mc, mc.name)] = mc

        foot_rank = {cid: nfoot_off + fi for fi, cid in enumerate(tree.foot_collider_ids)}
        col_start_r = len(rcols)
        for cid, c in enumerate(tree.colliders):
            tb_local = int(c.body_id)
            tb_global = nb_off + tb_local
            fi_global = foot_rank.get(cid, -1)
            ab_l = np.asarray(tree.anchor_b[tb_local], dtype=np.float64)
            mc_match = box_mc_lookup.get((tb_local, c.name))
            if mc_match is not None:
                hx, hy, hz = float(mc_match.dims[0]), float(mc_match.dims[1]), float(mc_match.dims[2])
                sh: CollisionShape = BoxShape((hx, hy, hz))
                c_pos = np.asarray(mc_match.local_pose_7d[:3], dtype=np.float64) - ab_l
                c_q = np.asarray(mc_match.local_pose_7d[3:7], dtype=np.float64)
                c_R = _quat_xyzw_to_mat_np(c_q)
                sh_id = len(all_shapes)
                all_shapes.append(sh)
                rcols.append(
                    CompiledRobotCollider(
                        body_id=tb_global,
                        foot_id=fi_global,
                        shape_id=sh_id,
                        shape=sh,
                        local_pos=(float(c_pos[0]), float(c_pos[1]), float(c_pos[2])),
                        local_R=tuple(float(v) for v in c_R.reshape(9)),
                        p_a=c.p_a,
                        p_b=c.p_b,
                        radius=float(min(hx, hy, hz)),
                        length=float(c.length),
                        box_half=(hx, hy, hz),
                        kind=2,
                        bound_rad=float(sh.bounding_radius),
                        mu=float(c.mu),
                        restitution=float(c.restitution),
                        name=c.name,
                        torsional_mu=r_tmu,
                        rolling_mu=r_rmu,
                    )
                )
            elif c.is_sphere:
                sh = SphereShape(float(c.radius_m))
                sh_id = len(all_shapes)
                all_shapes.append(sh)
                rcols.append(
                    CompiledRobotCollider(
                        body_id=tb_global,
                        foot_id=fi_global,
                        shape_id=sh_id,
                        shape=sh,
                        local_pos=tuple(float(v) for v in c.p_a),
                        local_R=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                        p_a=tuple(float(v) for v in c.p_a),
                        p_b=tuple(float(v) for v in c.p_a),
                        radius=float(c.radius_m),
                        length=0.0,
                        box_half=(0.0, 0.0, 0.0),
                        kind=0,
                        bound_rad=float(c.radius_m),
                        mu=float(c.mu),
                        restitution=float(c.restitution),
                        name=c.name,
                        torsional_mu=r_tmu,
                        rolling_mu=r_rmu,
                    )
                )
            else:
                pa_np = np.asarray(c.p_a, dtype=np.float64)
                pb_np = np.asarray(c.p_b, dtype=np.float64)
                mid = 0.5 * (pa_np + pb_np)
                half_h = 0.5 * float(np.linalg.norm(pb_np - pa_np))
                R_cap = _min_rot_z_to_np(pb_np - pa_np)
                sh = CapsuleShape(float(c.radius_m), half_h)
                sh_id = len(all_shapes)
                all_shapes.append(sh)
                rcols.append(
                    CompiledRobotCollider(
                        body_id=tb_global,
                        foot_id=fi_global,
                        shape_id=sh_id,
                        shape=sh,
                        local_pos=(float(mid[0]), float(mid[1]), float(mid[2])),
                        local_R=tuple(float(v) for v in R_cap.reshape(9)),
                        p_a=tuple(float(v) for v in c.p_a),
                        p_b=tuple(float(v) for v in c.p_b),
                        radius=float(c.radius_m),
                        length=float(2.0 * half_h),
                        box_half=(0.0, 0.0, 0.0),
                        kind=1,
                        bound_rad=float(c.radius_m + half_h),
                        mu=float(c.mu),
                        restitution=float(c.restitution),
                        name=c.name,
                        torsional_mu=r_tmu,
                        rolling_mu=r_rmu,
                    )
                )
        col_count_r = len(rcols) - col_start_r

        # Self-collision pairs for this robot (+ MuJoCo <contact><exclude> filtering)
        g_bnames = [b.name for b in graph.bodies] if graph is not None else list(tree.body_names)

        def _resolve_local_tb(ref_b: int | str) -> int:
            if isinstance(ref_b, str):
                if ref_b in tree.body_names:
                    return tree.body_names.index(ref_b)
                if ref_b in g_bnames:
                    return int(tree.graph_to_tree_body[g_bnames.index(ref_b)])
                raise KeyError(f'Unknown self_collision body {ref_b!r}')
            idx_b = int(ref_b)
            if 0 <= idx_b < nb_r:
                return int(tree.graph_to_tree_body[idx_b])
            raise IndexError(f'self_collision body index {idx_b} out of range [0, {nb_r})')

        excluded_tb_pairs: set[tuple[int, int]] = set()
        for ba_ex, bb_ex in (getattr(entry, 'contact_excludes', None) or ()):
            try:
                tba_ex = _resolve_local_tb(ba_ex)
                tbb_ex = _resolve_local_tb(bb_ex)
            except (KeyError, IndexError):
                continue
            excluded_tb_pairs.add((min(tba_ex, tbb_ex), max(tba_ex, tbb_ex)))

        sc_spec = entry.self_collision
        if sc_spec is True:
            # Auto-generate all non-adjacent link collider pairs (tree dist >= 2) separated in default pose
            for i_c in range(col_start_r, col_start_r + col_count_r):
                ca = rcols[i_c]
                tba = ca.body_id - nb_off
                pa_w = p_w_r[tba] + R_w_r[tba] @ np.asarray(ca.local_pos, dtype=np.float64)
                for j_c in range(i_c + 1, col_start_r + col_count_r):
                    cb = rcols[j_c]
                    tbb = cb.body_id - nb_off
                    if tba == tbb or _tree_distance(tree.parent, tba, tbb) < 2:
                        continue
                    if (min(tba, tbb), max(tba, tbb)) in excluded_tb_pairs:
                        continue
                    pb_w = p_w_r[tbb] + R_w_r[tbb] @ np.asarray(cb.local_pos, dtype=np.float64)
                    # Skip pairs already deeply intersecting at default pose
                    if float(np.linalg.norm(pa_w - pb_w)) < 0.8 * (ca.radius + cb.radius):
                        continue
                    self_pairs.append((i_c, j_c))
        elif sc_spec:
            cols_by_tb: dict[int, list[int]] = {}
            for ic in range(col_start_r, col_start_r + col_count_r):
                cols_by_tb.setdefault(rcols[ic].body_id - nb_off, []).append(ic)

            seen_sp: set[tuple[int, int]] = set()
            for ba_ref, bb_ref in sc_spec:
                tba = _resolve_local_tb(ba_ref)
                tbb = _resolve_local_tb(bb_ref)
                if tba == tbb or (min(tba, tbb), max(tba, tbb)) in excluded_tb_pairs:
                    continue
                for ic in cols_by_tb.get(tba, ()):
                    for jc in cols_by_tb.get(tbb, ()):
                        key = (min(ic, jc), max(ic, jc))
                        if key not in seen_sp:
                            seen_sp.add(key)
                            self_pairs.append(key)

        # Bilateral equalities for this robot
        eq_start_r = len(eqs)
        eq_row_start_r = eq_row_cursor
        g_bnames_r = [b.name for b in graph.bodies] if graph is not None else list(tree.body_names)

        def _eq_body_tb(ref_b: int | str | None) -> int:
            if ref_b is None:
                return -1
            if isinstance(ref_b, str):
                if ref_b in g_bnames_r:
                    return int(tree.graph_to_tree_body[g_bnames_r.index(ref_b)])
                if ref_b in tree.body_names:
                    return tree.body_names.index(ref_b)
                raise KeyError(f'Unknown equality body {ref_b!r}')
            gb_i = int(ref_b)
            if gb_i < 0:
                return -1
            return int(tree.graph_to_tree_body[gb_i])

        def _eq_joint_tb(ref_j: int | str | None) -> int:
            if ref_j is None:
                raise ValueError('mimic constraints require joint_a and joint_b')
            if isinstance(ref_j, str):
                for tb_i, jn in enumerate(tree.joint_names):
                    if jn == ref_j:
                        return tb_i
                raise KeyError(f'Unknown equality joint {ref_j!r}')
            jid = int(ref_j)
            for tb_i, j in enumerate(tree.joint_idx_of_body):
                if j == jid:
                    return tb_i
            raise KeyError(f'Unknown equality joint index {jid}')

        def _wpt(tb_l: int, anc_sim: np.ndarray) -> np.ndarray:
            return anc_sim.copy() if tb_l < 0 else p_w_r[tb_l] + R_w_r[tb_l] @ anc_sim

        for i_eq, s in enumerate(entry._resolved_equalities):
            kind = EQ_KINDS[s.kind]
            nr = s.n_rows
            if s.kind == 'mimic':
                ta_l = _eq_joint_tb(s.joint_a)
                tb_l = _eq_joint_tb(s.joint_b)
                if tree.n_v_body[ta_l] != 1 or tree.n_v_body[tb_l] != 1:
                    raise ValueError('mimic constraints require 1-DoF revolute/prismatic joints')
                eqs.append(
                    CompiledEq(
                        kind, -1, -1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                        nq_off + tree.q_offset[ta_l], nq_off + tree.q_offset[tb_l],
                        nv_off + tree.v_offset[ta_l], nv_off + tree.v_offset[tb_l],
                        float(s.multiplier), float(s.offset), 0.0, float(s.erp), float(s.cfm),
                        eq_row_cursor, nr, s.name or f'r{r_idx}_eq{i_eq}_mimic',
                    )
                )
                eq_row_cursor += nr
                continue
            ta_l = _eq_body_tb(s.body_a)
            tb_l = _eq_body_tb(s.body_b)
            if ta_l < 0 and tb_l < 0:
                raise ValueError(f'equality {i_eq} connects world to world')
            anc_a = np.asarray(s.anchor_a, dtype=np.float64)
            if ta_l >= 0:
                anc_a = anc_a - np.asarray(tree.anchor_b[ta_l], dtype=np.float64)
            pa_w = _wpt(ta_l, anc_a)
            if s.anchor_b is None:
                if s.kind == 'distance':
                    raise ValueError('distance constraints require an explicit anchor_b')
                anc_b = pa_w.copy() if tb_l < 0 else R_w_r[tb_l].T @ (pa_w - p_w_r[tb_l])
            else:
                anc_b = np.asarray(s.anchor_b, dtype=np.float64)
                if tb_l >= 0:
                    anc_b = anc_b - np.asarray(tree.anchor_b[tb_l], dtype=np.float64)
            pb_w = _wpt(tb_l, anc_b)
            qa = q_w_r[ta_l] if ta_l >= 0 else np.array([0.0, 0.0, 0.0, 1.0])
            qb = q_w_r[tb_l] if tb_l >= 0 else np.array([0.0, 0.0, 0.0, 1.0])
            if s.rel_quat is not None:
                qrel = np.asarray(s.rel_quat, dtype=np.float64)
                qrel = qrel / max(float(np.linalg.norm(qrel)), 1e-15)
            else:
                qrel = _quat_mul_np(_quat_conj_np(qa), qb)
            dist = float(s.distance)
            if s.kind == 'distance' and dist <= 0.0:
                dist = float(np.linalg.norm(pb_w - pa_w))
            eqs.append(
                CompiledEq(
                    kind,
                    -1 if ta_l < 0 else nb_off + ta_l,
                    -1 if tb_l < 0 else nb_off + tb_l,
                    tuple(float(v) for v in anc_a),
                    tuple(float(v) for v in anc_b),
                    tuple(float(v) for v in qrel),
                    0, 0, 0, 0,
                    float(s.multiplier), float(s.offset), dist, float(s.erp), float(s.cfm),
                    eq_row_cursor, nr, s.name or f'r{r_idx}_eq{i_eq}_{s.kind}',
                )
            )
            eq_row_cursor += nr

        # Hybrid flexible beams
        beam_start_r = len(beams)
        for bmc in tree.beams:
            beam_idx_glob = len(beams)
            beams.append((nb_off, int_node_off, bmc))
            if bool(getattr(bmc, 'enable_self_contact', False)):
                any_spec_sc = True
            m_int_b = int(bmc.n_elem) if int(bmc.body_b) < 0 else (int(bmc.n_elem) - 1)
            for _ in range(max(m_int_b, 0)):
                beam_int_owner.append(beam_idx_glob)
                beam_int_radii.append(float(bmc.contact_node_radius_m))
        int_node_off += tree.n_beam_int_nodes

        # Multi-waypoint tendons
        ten_start_r = len(ten_names)
        act_grp_map: dict[int, int] = {}
        for tdnc in getattr(tree, 'tendons', ()):
            aid_loc = int(tdnc.actuator_idx)
            global_aid = -1 if aid_loc < 0 else (nact_off + aid_loc)
            if global_aid >= 0:
                if global_aid not in act_grp_map:
                    act_grp_map[global_aid] = ten_grp_cursor
                    ten_grp_cursor += 1
                grp_id = act_grp_map[global_aid]
            else:
                grp_id = ten_grp_cursor
                ten_grp_cursor += 1
            wp_start = len(ten_wp_body)
            wp_count = len(tdnc.waypoint_bodies)
            wraps_t = tdnc.wrap_angles
            for wi, (wb_loc, wloc) in enumerate(zip(tdnc.waypoint_bodies, tdnc.waypoint_locals)):
                ten_wp_body.append(nb_off + int(wb_loc))
                ten_wp_loc.extend([float(wloc[0]), float(wloc[1]), float(wloc[2])])
                w_ang = float(wraps_t[wi]) if (wraps_t is not None and wi < len(wraps_t)) else 0.0
                ten_wp_wrap.append(w_ang)
            mcode = _TENDON_MODE_MAP.get(str(tdnc.drive_mode).lower().strip(), 3)
            ten_meta_i.extend([wp_start, wp_count, global_aid, mcode, grp_id])
            ten_static_f.extend([
                float(tdnc.rest_length_m),
                float(tdnc.slack_m),
                float(tdnc.stiffness_n_m),
                float(tdnc.damping_ns_m),
                float(tdnc.capstan_mu),
                float(tdnc.max_tension_n),
                float(tdnc.servo_rate),
                float(tdnc.deadband_rad),
                float(tdnc.torque_limit_nm),
                float(tdnc.horn_radius_m),
                float(tdnc.guide_dist_m),
                float(tdnc.min_cmd),
                float(tdnc.max_cmd),
                float(tdnc.default_cmd),
            ])
            ten_names.append(tdnc.name)

        robots.append(
            RobotSlice(
                name=entry.name or tree.name or f'robot_{r_idx}',
                robot_idx=r_idx,
                body_start=nb_off,
                body_count=nb_r,
                graph_body_start=gb_off,
                q_start=nq_off,
                q_count=nq_r,
                v_start=nv_off,
                v_count=nv_r,
                act_start=nact_off,
                act_count=nact_r,
                foot_start=nfoot_off,
                foot_count=tree.n_feet,
                col_start=col_start_r,
                col_count=col_count_r,
                eq_start=eq_start_r,
                eq_count=len(eqs) - eq_start_r,
                eq_row_start=eq_row_start_r,
                eq_row_count=eq_row_cursor - eq_row_start_r,
                beam_start=beam_start_r,
                beam_count=len(beams) - beam_start_r,
                body_names=list(tree.body_names),
                graph_body_names=g_bnames_r,
                act_names=list(tree.act_names),
                joint_names=list(tree.joint_names),
                tree=tree,
                use_external_actuator=use_ext_act,
                tendon_start=ten_start_r,
                tendon_count=len(ten_names) - ten_start_r,
                tendon_names=ten_names[ten_start_r:],
            )
        )

        nb_off += nb_r
        gb_off += nb_r
        nq_off += nq_r
        nv_off += nv_r
        nact_off += nact_r
        nfoot_off += tree.n_feet

    # Build unified CSR sparse L^T D L tables
    nv_tot = nv_off
    ltdl_row_ptr = [0]
    ltdl_col_idx: list[int] = []
    ltdl_lut = [-1] * max(nv_tot * nv_tot, 1)
    for k in range(nv_tot):
        cols = sorted(ltdl_adj_lower[k])
        for i in cols:
            idx = len(ltdl_col_idx)
            ltdl_col_idx.append(i)
            ltdl_lut[k * nv_tot + i] = idx
            ltdl_lut[i * nv_tot + k] = idx
        ltdl_row_ptr.append(len(ltdl_col_idx))

    (
        body_anc_start,
        body_anc_cnt,
        body_anc_dofs,
        body_comp_start,
        body_comp_cnt,
        body_comp_dofs,
        dof_body,
    ) = _compute_body_sparsity_tables(
        nb_off, nv_tot, parent, v_offset, n_v_body, ltdl_row_ptr, ltdl_col_idx
    )

    # Free rigid objects
    compiled_objs: list[CompiledFreeObject] = []
    for o_i, spec in enumerate(object_specs):
        sh_id = len(all_shapes)
        all_shapes.append(spec.shape)
        lo_a, hi_a = spec.shape.local_aabb()
        half_ext = (
            max(abs(float(lo_a[0])), abs(float(hi_a[0])), 1e-4),
            max(abs(float(lo_a[1])), abs(float(hi_a[1])), 1e-4),
            max(abs(float(lo_a[2])), abs(float(hi_a[2])), 1e-4),
        )
        rmin_v = (
            max(float(spec.shape.min_child_radius), 1e-4)
            if isinstance(spec.shape, CompoundShape)
            else max(min(half_ext), 1e-4)
        )
        o_cd = getattr(spec, 'condim', None)
        if o_cd is not None:
            scene_condim = max(scene_condim, int(o_cd))
        o_tmu = float(default_torsional_mu if getattr(spec, 'torsional_mu', None) is None else spec.torsional_mu)
        o_rmu = float(default_rolling_mu if getattr(spec, 'rolling_mu', None) is None else spec.rolling_mu)
        compiled_objs.append(
            CompiledFreeObject(
                name=spec.name or f'obj_{o_i}',
                obj_idx=o_i,
                shape_id=sh_id,
                shape=spec.shape,
                mass=float(spec.mass),
                inv_mass=float(spec.inverse_mass),
                inertia=spec.inertia_mat3.copy(),
                inv_inertia=spec.inverse_inertia.copy(),
                init_x=tuple(float(v) for v in spec.pose),  # type: ignore[arg-type]
                init_v=(*tuple(float(v) for v in spec.linear_velocity), *tuple(float(v) for v in spec.angular_velocity)),
                mu=float(spec.mu),
                restitution=float(spec.restitution),
                fixed=bool(spec.fixed),
                bound_rad=float(spec.shape.bounding_radius),
                lin_damp=float(spec.linear_damping),
                ang_damp=float(spec.angular_damping),
                half_extents=half_ext,
                rmin=rmin_v,
                torsional_mu=o_tmu,
                rolling_mu=o_rmu,
            )
        )

    return CompiledUnifiedScene(
        robots=robots,
        n_bodies=nb_off,
        n_q=nq_off,
        n_v=nv_off,
        n_act=nact_off,
        n_feet=nfoot_off,
        n_beams=len(beams),
        n_beam_int=int_node_off,
        parent=parent,
        joint_type=joint_type,
        q_offset=q_offset,
        v_offset=v_offset,
        n_v_body=n_v_body,
        tree_to_graph=tree_to_graph,
        graph_to_tree=graph_to_tree,
        act_idx_of_body=act_idx_of_body,
        use_internal_pd=use_internal_pd,
        has_limits=has_limits,
        q_idx_of_act=q_idx_of_act,
        v_idx_of_act=v_idx_of_act,
        body_of_act=body_of_act,
        X_T_pos=X_T_pos,
        X_T_quat=X_T_quat,
        anchor_b=anchor_b,
        axis_local=axis_local,
        com=com,
        mass=mass,
        I_body=I_body,
        I10=I10,
        kp=kp,
        kd=kd,
        tau_max=tau_max,
        omega_max=omega_max,
        q_min=q_min,
        q_max=q_max,
        armature=armature,
        q_default=q_default,
        act_default=act_default,
        ltdl_row_ptr=ltdl_row_ptr,
        ltdl_col_idx=ltdl_col_idx,
        ltdl_lut=ltdl_lut,
        nnz_ltdl=len(ltdl_col_idx),
        rcols=rcols,
        self_pairs=self_pairs,
        eqs=eqs,
        n_eq_rows=eq_row_cursor,
        objects=compiled_objs,
        all_shapes=all_shapes,
        beams=beams,
        gravity=tuple(float(g) for g in gravity),
        sdf_world=sdf_world,
        bvhs=list(bvhs),
        body_fixed_graph=body_fixed_graph,
        body_mass_graph=body_mass_graph,
        body_com_spec_graph=body_com_spec_graph,
        frictionloss=frictionloss_all,
        scene_condim=scene_condim,
        n_tendons=len(ten_names),
        ten_meta_i=ten_meta_i,
        ten_wp_body=ten_wp_body,
        ten_wp_loc=ten_wp_loc,
        ten_wp_wrap=ten_wp_wrap,
        ten_static_f=ten_static_f,
        ten_names=ten_names,
        enable_beam_contact=bool(enable_beam_contact),
        enable_beam_self_contact=(bool(any_spec_sc) if enable_beam_self_contact is None else bool(enable_beam_self_contact)),
        beam_contact_k=float(beam_contact_k),
        beam_contact_c=float(beam_contact_c),
        beam_contact_mu=float(beam_contact_mu),
        beam_int_owner=beam_int_owner,
        beam_int_radii=beam_int_radii,
        body_anc_start=body_anc_start,
        body_anc_cnt=body_anc_cnt,
        body_anc_dofs=body_anc_dofs,
        body_comp_start=body_comp_start,
        body_comp_cnt=body_comp_cnt,
        body_comp_dofs=body_comp_dofs,
        dof_body=dof_body,
    )


# ---------------------------------------------------------------------------
# CUDA Kernel Source Template (POD structs + __device__ functions, ZERO lambdas)
# ---------------------------------------------------------------------------
_UNIFIED_KERNEL_BODY = r"""
// ===========================================================================
// Unified Coupled World Stepper Device Primitives (Zero Capturing Lambdas)
// ===========================================================================
struct UfWs {
    real_t* p;
    int s;
};
#define UWA(w, off) ((w).p[(size_t)(off) * (size_t)(w).s])

#define UK_R   0
#define UK_P   9
#define UK_QW  12
#define UK_E   16
#define UK_RR  25
#define UK_V   28
#define UK_STRIDE 34

#define UKO(b, f) (UF_OFF_KIN + (b) * UK_STRIDE + (f))
#define UAO(b, f) (UF_OFF_ACC + (b) * 12 + (f))
#define UIO(b, f) (UF_OFF_IC  + (b) * 10 + (f))
#define UJO(r, k) (UF_OFF_JR  + (r) * UF_NV + (k))
#define UZO(r, k) (UF_OFF_ZR  + (r) * UF_NV + (k))
#define UEAO(i, j) (UF_OFF_EQA + (i) * UF_MEQ + (j))
#define UEVO(f, k) (UF_OFF_EQV + (f) * UF_MEQ + (k))
#define UCO(c, f) (UF_OFF_CON + (c) * UF_CON_STRIDE + (f))
#define ULO(l, f) (UF_OFF_LIM + (l) * 6 + (f))
#define UFRO(f, k) (UF_OFF_FRIC + (f) * 4 + (k))

// Contact record fields (51 reals per contact)
#define UC_EA_TYPE 0
#define UC_EA_ID   1
#define UC_EB_TYPE 2
#define UC_EB_ID   3
#define UC_RSLOT   4
#define UC_FOOT    5
#define UC_P       6
#define UC_N       9
#define UC_T1      12
#define UC_T2      15
#define UC_RA      18
#define UC_RB      21
#define UC_W       24
#define UC_PEN     30
#define UC_MU      31
#define UC_BIAS    32
#define UC_LAM     33
#define UC_KEY     36
#define UC_TMU     37
#define UC_RMU     38
#define UC_WANG    39
#define UC_LAMANG  43
#define UC_LAMP    46
#define UC_PLOCB   47
#define UC_R       50

#define ENT_STATIC 0
#define ENT_ROBOT  1
#define ENT_OBJ    2

// Equality workspace fields
#define UEV_BIAS 0
#define UEV_LAM  1
#define UEV_C    2
#define UEV_TMP  3

struct UfObjState {
    real_t p[UF_NOBJ * 3];
    real_t q[UF_NOBJ * 4];
    real_t v[UF_NOBJ * 3];
    real_t w[UF_NOBJ * 3];
    real_t R[UF_NOBJ * 9];
    real_t Iw[UF_NOBJ * 9];
    real_t v_pre[UF_NOBJ * 3];
    real_t w_pre[UF_NOBJ * 3];
#if UF_SPLIT_IMPULSE
    real_t vp[UF_NOBJ * 3];
    real_t wp[UF_NOBJ * 3];
#endif
    real_t aabb_lo[UF_NOBJ * 3];
    real_t aabb_hi[UF_NOBJ * 3];
    int sap_ord[UF_NOBJ];
    int had_con[UF_NOBJ];
#if UF_SLEEP_ENABLED
    real_t sleep_t[UF_NOBJ];
    real_t eff_sleep_t[UF_NOBJ];
    uint8_t asleep[UF_NOBJ];
#endif
};

// Contiguous POD structs eliminate sm_120 NVRTC local-memory stack-slot aliasing!
struct UfDynState {
    real_t D[UF_NV];
    real_t L[UF_NNZ_L];
    real_t qdc[UF_NV];
#if UF_SPLIT_IMPULSE
    real_t qdp[UF_NV];
#endif
    real_t cbias[UF_NV];
    real_t rhs[UF_NV];
    real_t dv[UF_NV];
    real_t mu[UF_MEQ];
    real_t tsat[UF_NB];
    int unsat[UF_NB];
#if UF_WARM_ENABLED
    uint8_t cache_used[UF_MAX_C];
#endif
};

struct UfStepState {
    real_t q[UF_NQ];
    real_t qd[UF_NV];
    real_t tgt[UF_NACT];
    real_t jtrq[UF_NACT];
    real_t bf[UF_NB * 3];
    real_t ff[UF_NFEET * 3];
    real_t of[UF_NOBJ * 3];
    real_t ten_state[UF_NTEN];
    real_t ten_tgt[UF_NTEN];
    real_t ten_tens[UF_NTEN];
};

struct UfQPair {
    real_t q[UF_NQ];
    real_t qd[UF_NV];
};

struct UfBvhCtx {
    const long long* nodes;
    const long long* tris;
    const float* aabb;
    const float* mu;
    const float* rest;
};

__device__ __forceinline__ void uf_ld(const UfWs& w, int off, int n, real_t* out) {
    for (int i = 0; i < n; ++i) out[i] = UWA(w, off + i);
}
__device__ __forceinline__ void uf_st(const UfWs& w, int off, int n, const real_t* in) {
    for (int i = 0; i < n; ++i) UWA(w, off + i) = in[i];
}

__device__ __forceinline__ void uf_mat3_mul_vec(const real_t M[9], const real_t v[3], real_t o[3]) {
    real_t x = M[0]*v[0] + M[1]*v[1] + M[2]*v[2];
    real_t y = M[3]*v[0] + M[4]*v[1] + M[5]*v[2];
    real_t z = M[6]*v[0] + M[7]*v[1] + M[8]*v[2];
    o[0] = x; o[1] = y; o[2] = z;
}
__device__ __forceinline__ void uf_mat3T_mul_vec(const real_t M[9], const real_t v[3], real_t o[3]) {
    real_t x = M[0]*v[0] + M[3]*v[1] + M[6]*v[2];
    real_t y = M[1]*v[0] + M[4]*v[1] + M[7]*v[2];
    real_t z = M[2]*v[0] + M[5]*v[1] + M[8]*v[2];
    o[0] = x; o[1] = y; o[2] = z;
}
__device__ __forceinline__ void uf_mat3_mul(const real_t A[9], const real_t B[9], real_t C[9]) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        real_t a0 = A[r*3+0], a1 = A[r*3+1], a2 = A[r*3+2];
        C[r*3+0] = a0*B[0] + a1*B[3] + a2*B[6];
        C[r*3+1] = a0*B[1] + a1*B[4] + a2*B[7];
        C[r*3+2] = a0*B[2] + a1*B[5] + a2*B[8];
    }
}
__device__ __forceinline__ void uf_mat3_rot_sym(const real_t R_m[9], const real_t I_loc[9], real_t I_w[9]) {
    real_t RI[9];
    uf_mat3_mul(R_m, I_loc, RI);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            I_w[r*3+c] = RI[r*3+0]*R_m[c*3+0] + RI[r*3+1]*R_m[c*3+1] + RI[r*3+2]*R_m[c*3+2];
        }
    }
}

__device__ __forceinline__ void uf_tangents(const real_t n[3], real_t t1[3], real_t t2[3]) {
    real_t u[3] = {
        (r_abs(n[0]) < R(0.9)) ? R(1.0) : R(0.0),
        (r_abs(n[0]) < R(0.9)) ? R(0.0) : R(1.0),
        R(0.0)
    };
    real_t d = dot3(u, n);
    real_t raw[3] = {u[0] - d * n[0], u[1] - d * n[1], u[2] - d * n[2]};
    unit3(raw, t1);
    cross3(n, t1, t2);
}

#if UF_NEED_NARROWPHASE
__device__ __forceinline__ Pose uf_pose_from_Rp(const real_t R_m[9], const real_t p[3]) {
    Pose T;
    T.p = mk3((float)p[0], (float)p[1], (float)p[2]);
    #pragma unroll
    for (int k = 0; k < 9; ++k) T.R.m[k] = (float)R_m[k];
    return T;
}

__device__ __forceinline__ Pose uf_col_world_pose(
    const real_t Rb[9], const real_t pb[3], const real_t Rl[9], const real_t pl[3]
) {
    real_t off[3], Rw[9];
    uf_mat3_mul_vec(Rb, pl, off);
    uf_mat3_mul(Rb, Rl, Rw);
    real_t pw[3] = {pb[0] + off[0], pb[1] + off[1], pb[2] + off[2]};
    return uf_pose_from_Rp(Rw, pw);
}
#else
struct HullTabs {
    int _unused;
};
__device__ __forceinline__ HullTabs make_hull_tabs(
    const int*, const float*, const float*, const int*, const int*,
    const int*, const float*, const int*, const float*
) {
    HullTabs H;
    H._unused = 0;
    return H;
}
#endif

// ===========================================================================
// Articulated Forest Plucker Featherstone Primitives
// ===========================================================================
#if UF_NB_RAW > 0
__device__ __forceinline__ void uf_xm(const real_t E[9], const real_t r[3], const real_t vp[6], real_t o[6]) {
    real_t wxr[3];
    cross3(vp, r, wxr);
    real_t u[3] = {vp[3] + wxr[0], vp[4] + wxr[1], vp[5] + wxr[2]};
    real_t w0[3], u0[3];
    uf_mat3_mul_vec(E, vp, w0);
    uf_mat3_mul_vec(E, u, u0);
    o[0] = w0[0]; o[1] = w0[1]; o[2] = w0[2];
    o[3] = u0[0]; o[4] = u0[1]; o[5] = u0[2];
}

__device__ __forceinline__ void uf_xf(const real_t E[9], const real_t r[3], const real_t fi[6], real_t o[6]) {
    real_t lin_p[3], tau_r[3], rxf[3];
    uf_mat3T_mul_vec(E, fi + 3, lin_p);
    uf_mat3T_mul_vec(E, fi, tau_r);
    cross3(r, lin_p, rxf);
    o[0] = tau_r[0] + rxf[0]; o[1] = tau_r[1] + rxf[1]; o[2] = tau_r[2] + rxf[2];
    o[3] = lin_p[0]; o[4] = lin_p[1]; o[5] = lin_p[2];
}

__device__ __forceinline__ void uf_crm(const real_t v1[6], const real_t v2[6], real_t o[6]) {
    real_t c0[3], c1[3], c2[3];
    cross3(v1, v2, c0);
    cross3(v1, v2 + 3, c1);
    cross3(v1 + 3, v2, c2);
    o[0] = c0[0]; o[1] = c0[1]; o[2] = c0[2];
    o[3] = c1[0] + c2[0]; o[4] = c1[1] + c2[1]; o[5] = c1[2] + c2[2];
}

__device__ __forceinline__ void uf_crf(const real_t v[6], const real_t f[6], real_t o[6]) {
    real_t c0[3], c1[3], c2[3];
    cross3(v, f, c0);
    cross3(v + 3, f + 3, c1);
    cross3(v, f + 3, c2);
    o[0] = c0[0] + c1[0]; o[1] = c0[1] + c1[1]; o[2] = c0[2] + c1[2];
    o[3] = c2[0]; o[4] = c2[1]; o[5] = c2[2];
}

__device__ __forceinline__ void uf_rb_mul(const real_t s[10], const real_t v[6], real_t o[6]) {
    real_t w0 = v[0], w1 = v[1], w2 = v[2], v0 = v[3], v1 = v[4], v2 = v[5];
    real_t hx = s[6], hy = s[7], hz = s[8], m = s[9];
    o[0] = s[0]*w0 + s[1]*w1 + s[3]*w2 + (hy*v2 - hz*v1);
    o[1] = s[1]*w0 + s[2]*w1 + s[4]*w2 + (hz*v0 - hx*v2);
    o[2] = s[3]*w0 + s[4]*w1 + s[5]*w2 + (hx*v1 - hy*v0);
    o[3] = m*v0 + (w1*hz - w2*hy);
    o[4] = m*v1 + (w2*hx - w0*hz);
    o[5] = m*v2 + (w0*hy - w1*hx);
}

__device__ __forceinline__ void uf_rb_xform_acc(const real_t E[9], const real_t r[3], const real_t I10[10], real_t d[10]) {
    real_t a00 = I10[0], a10 = I10[1], a11 = I10[2], a20 = I10[3], a21 = I10[4], a22 = I10[5];
    real_t h[3] = {I10[6], I10[7], I10[8]};
    real_t m = I10[9];
    real_t hp[3];
    uf_mat3T_mul_vec(E, h, hp);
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

__device__ __forceinline__ void uf_S(int b, real_t S[6]) {
    real_t ax = UF_AXIS[3*b], ay = UF_AXIS[3*b+1], az = UF_AXIS[3*b+2];
    if (UF_JTYPE[b] == UF_J_PRIS) {
        S[0] = R(0.0); S[1] = R(0.0); S[2] = R(0.0); S[3] = ax; S[4] = ay; S[5] = az;
    } else {
        S[0] = ax; S[1] = ay; S[2] = az; S[3] = R(0.0); S[4] = R(0.0); S[5] = R(0.0);
    }
}

__device__ __forceinline__ real_t uf_dot6(const real_t a[6], const real_t b[6]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3] + a[4]*b[4] + a[5]*b[5];
}

__device__ __noinline__ void uf_fk(UfWs w, const real_t* q, const real_t* qd) {
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int jt = UF_JTYPE[b];
        int par = UF_PARENT[b];
        int qo = UF_QOFF[b];
        int vo = UF_VOFF[b];
        real_t pw[3], qw[4], E[9], rr[3], vb[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) vb[k] = R(0.0);
        if (jt == UF_J_FREE) {
            pw[0] = q[qo]; pw[1] = q[qo+1]; pw[2] = q[qo+2];
            real_t qq[4] = {q[qo+3], q[qo+4], q[qo+5], q[qo+6]};
            unit4(qq, qw);
            #pragma unroll
            for (int k = 0; k < 9; ++k) E[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rr[0] = R(0.0); rr[1] = R(0.0); rr[2] = R(0.0);
            if (qd != nullptr) { for (int k = 0; k < 6; ++k) vb[k] = qd[vo + k]; }
        } else if (par < 0) {
            pw[0] = UF_XT_POS[3*b]; pw[1] = UF_XT_POS[3*b+1]; pw[2] = UF_XT_POS[3*b+2];
            qw[0] = UF_XT_QUAT[4*b]; qw[1] = UF_XT_QUAT[4*b+1]; qw[2] = UF_XT_QUAT[4*b+2]; qw[3] = UF_XT_QUAT[4*b+3];
            #pragma unroll
            for (int k = 0; k < 9; ++k) E[k] = (k % 4 == 0) ? R(1.0) : R(0.0);
            rr[0] = R(0.0); rr[1] = R(0.0); rr[2] = R(0.0);
        } else {
            real_t qt[4] = {UF_XT_QUAT[4*b], UF_XT_QUAT[4*b+1], UF_XT_QUAT[4*b+2], UF_XT_QUAT[4*b+3]};
            real_t qrel[4] = {qt[0], qt[1], qt[2], qt[3]};
            rr[0] = UF_XT_POS[3*b]; rr[1] = UF_XT_POS[3*b+1]; rr[2] = UF_XT_POS[3*b+2];
            real_t vj[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
            if (jt == UF_J_REV) {
                real_t hang = R(0.5) * q[qo];
                real_t sh = r_sin(hang), ch = r_cos(hang);
                real_t qj[4] = {UF_AXIS[3*b] * sh, UF_AXIS[3*b+1] * sh, UF_AXIS[3*b+2] * sh, ch};
                real_t tq[4];
                qmul(qt, qj, tq);
                unit4(tq, qrel);
                if (qd != nullptr) {
                    real_t S[6];
                    uf_S(b, S);
                    for (int k = 0; k < 6; ++k) vj[k] = S[k] * qd[vo];
                }
            } else if (jt == UF_J_PRIS) {
                real_t axl[3] = {UF_AXIS[3*b], UF_AXIS[3*b+1], UF_AXIS[3*b+2]};
                real_t axp[3];
                qrot(qt, axl, axp);
                rr[0] += q[qo] * axp[0]; rr[1] += q[qo] * axp[1]; rr[2] += q[qo] * axp[2];
                if (qd != nullptr) {
                    real_t S[6];
                    uf_S(b, S);
                    for (int k = 0; k < 6; ++k) vj[k] = S[k] * qd[vo];
                }
#if UF_HAS_SPHERICAL
            } else if (jt == UF_J_SPH) {
                real_t q_raw[4] = {q[qo+0], q[qo+1], q[qo+2], q[qo+3]};
                real_t qj[4], tq[4];
                unit4(q_raw, qj);
                qmul(qt, qj, tq);
                unit4(tq, qrel);
                if (qd != nullptr) {
                    vj[0] = qd[vo+0]; vj[1] = qd[vo+1]; vj[2] = qd[vo+2];
                }
#endif
            }
            real_t Rrel[9];
            qto_mat(qrel, Rrel);
            E[0] = Rrel[0]; E[1] = Rrel[3]; E[2] = Rrel[6];
            E[3] = Rrel[1]; E[4] = Rrel[4]; E[5] = Rrel[7];
            E[6] = Rrel[2]; E[7] = Rrel[5]; E[8] = Rrel[8];
            real_t Rp[9], pp[3], qp[4], vp[6];
            uf_ld(w, UKO(par, UK_R), 9, Rp);
            uf_ld(w, UKO(par, UK_P), 3, pp);
            uf_ld(w, UKO(par, UK_QW), 4, qp);
            uf_ld(w, UKO(par, UK_V), 6, vp);
            real_t Rr[3];
            uf_mat3_mul_vec(Rp, rr, Rr);
            pw[0] = pp[0] + Rr[0]; pw[1] = pp[1] + Rr[1]; pw[2] = pp[2] + Rr[2];
            real_t tq2[4];
            qmul(qp, qrel, tq2);
            unit4(tq2, qw);
            if (qd != nullptr) {
                real_t xv[6];
                uf_xm(E, rr, vp, xv);
                for (int k = 0; k < 6; ++k) vb[k] = xv[k] + vj[k];
            }
        }
        real_t Rw[9];
        qto_mat(qw, Rw);
        uf_st(w, UKO(b, UK_R), 9, Rw);
        uf_st(w, UKO(b, UK_P), 3, pw);
        uf_st(w, UKO(b, UK_QW), 4, qw);
        uf_st(w, UKO(b, UK_E), 9, E);
        uf_st(w, UKO(b, UK_RR), 3, rr);
        uf_st(w, UKO(b, UK_V), 6, vb);
    }
}

__device__ __noinline__ void uf_rnea(UfWs w, const real_t* qd, real_t* out) {
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int par = UF_PARENT[b];
        int jt = UF_JTYPE[b];
        real_t Rw[9], vb[6], a[6];
        uf_ld(w, UKO(b, UK_R), 9, Rw);
        uf_ld(w, UKO(b, UK_V), 6, vb);
        if (par < 0) {
            real_t g[3] = {UF_GRAV[0], UF_GRAV[1], UF_GRAV[2]};
            real_t gb[3];
            uf_mat3T_mul_vec(Rw, g, gb);
            a[0] = R(0.0); a[1] = R(0.0); a[2] = R(0.0);
            a[3] = -gb[0]; a[4] = -gb[1]; a[5] = -gb[2];
        } else {
            real_t E[9], rr[3], ap[6];
            uf_ld(w, UKO(b, UK_E), 9, E);
            uf_ld(w, UKO(b, UK_RR), 3, rr);
            uf_ld(w, UAO(par, 0), 6, ap);
            uf_xm(E, rr, ap, a);
            if (jt == UF_J_REV || jt == UF_J_PRIS) {
                real_t S[6], Sq[6], cr[6];
                uf_S(b, S);
                real_t qdv = qd[UF_VOFF[b]];
                for (int k = 0; k < 6; ++k) Sq[k] = S[k] * qdv;
                uf_crm(vb, Sq, cr);
                for (int k = 0; k < 6; ++k) a[k] += cr[k];
#if UF_HAS_SPHERICAL
            } else if (jt == UF_J_SPH) {
                int vo_b = UF_VOFF[b];
                real_t Sq[6] = {qd[vo_b+0], qd[vo_b+1], qd[vo_b+2], R(0.0), R(0.0), R(0.0)};
                real_t cr[6];
                uf_crm(vb, Sq, cr);
                for (int k = 0; k < 6; ++k) a[k] += cr[k];
#endif
            }
        }
        real_t I10[10];
        for (int k = 0; k < 10; ++k) I10[k] = UF_I10[10*b + k];
        real_t Ia[6], Iv[6], cr2[6], f[6];
        uf_rb_mul(I10, a, Ia);
        uf_rb_mul(I10, vb, Iv);
        uf_crf(vb, Iv, cr2);
        for (int k = 0; k < 6; ++k) f[k] = Ia[k] + cr2[k];
        uf_st(w, UAO(b, 0), 6, a);
        uf_st(w, UAO(b, 6), 6, f);
    }
    for (int k = 0; k < UF_NV_RAW; ++k) out[k] = R(0.0);
    for (int b = UF_NB_RAW - 1; b >= 0; --b) {
        int jt = UF_JTYPE[b];
        int vo = UF_VOFF[b];
        real_t f[6];
        uf_ld(w, UAO(b, 6), 6, f);
        if (jt == UF_J_FREE) {
            for (int k = 0; k < 6; ++k) out[vo + k] = f[k];
        } else if (jt == UF_J_REV || jt == UF_J_PRIS) {
            real_t S[6];
            uf_S(b, S);
            out[vo] = uf_dot6(S, f);
#if UF_HAS_SPHERICAL
        } else if (jt == UF_J_SPH) {
            out[vo + 0] = f[0];
            out[vo + 1] = f[1];
            out[vo + 2] = f[2];
#endif
        }
        int par = UF_PARENT[b];
        if (par >= 0) {
            real_t E[9], rr[3], fp[6], xf[6];
            uf_ld(w, UKO(b, UK_E), 9, E);
            uf_ld(w, UKO(b, UK_RR), 3, rr);
            uf_xf(E, rr, f, xf);
            uf_ld(w, UAO(par, 6), 6, fp);
            for (int k = 0; k < 6; ++k) fp[k] += xf[k];
            uf_st(w, UAO(par, 6), 6, fp);
        }
    }
}

__device__ __noinline__ void uf_crba_sparse(UfWs w, real_t D_vec[UF_NV], real_t L_vals[UF_NNZ_L]) {
    for (int k = 0; k < UF_NV_RAW; ++k) D_vec[k] = R(0.0);
    for (int k = 0; k < UF_NNZ_L_RAW; ++k) L_vals[k] = R(0.0);
    for (int b = 0; b < UF_NB_RAW; ++b) {
        for (int k = 0; k < 10; ++k) UWA(w, UIO(b, k)) = UF_I10[10*b + k];
    }
    for (int b = UF_NB_RAW - 1; b >= 0; --b) {
        int par = UF_PARENT[b];
        if (par < 0) continue;
        real_t E[9], rr[3], Ib[10], Ip[10];
        uf_ld(w, UKO(b, UK_E), 9, E);
        uf_ld(w, UKO(b, UK_RR), 3, rr);
        uf_ld(w, UIO(b, 0), 10, Ib);
        uf_ld(w, UIO(par, 0), 10, Ip);
        uf_rb_xform_acc(E, rr, Ib, Ip);
        uf_st(w, UIO(par, 0), 10, Ip);
    }
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int nvb = UF_NVB[b];
        if (nvb == 0) continue;
        int vo = UF_VOFF[b];
        real_t Ic[10];
        uf_ld(w, UIO(b, 0), 10, Ic);
        if (nvb == 6) {
            real_t hx = Ic[6], hy = Ic[7], hz = Ic[8], mm = Ic[9];
            D_vec[vo + 0] = Ic[0];
            D_vec[vo + 1] = Ic[2];
            D_vec[vo + 2] = Ic[5];
            D_vec[vo + 3] = mm;
            D_vec[vo + 4] = mm;
            D_vec[vo + 5] = mm;
            const int pr[9] = {1, 2, 2, 3, 3, 4, 4, 5, 5};
            const int pc[9] = {0, 0, 1, 1, 2, 0, 2, 0, 1};
            const real_t pv[9] = {Ic[1], Ic[3], Ic[4], hz, -hy, -hz, hx, hy, -hx};
            #pragma unroll
            for (int pi = 0; pi < 9; ++pi) {
                int idx = UF_LTDL_LUT[(vo + pr[pi]) * UF_NV + (vo + pc[pi])];
                if (idx >= 0) L_vals[idx] = pv[pi];
            }
        } else if (nvb == 1) {
            real_t S[6], F[6];
            uf_S(b, S);
            uf_rb_mul(Ic, S, F);
            D_vec[vo] = uf_dot6(S, F);
            int j = b;
            while (UF_PARENT[j] >= 0) {
                real_t E[9], rr[3], Fn[6];
                uf_ld(w, UKO(j, UK_E), 9, E);
                uf_ld(w, UKO(j, UK_RR), 3, rr);
                uf_xf(E, rr, F, Fn);
                for (int k = 0; k < 6; ++k) F[k] = Fn[k];
                j = UF_PARENT[j];
                int nvj = UF_NVB[j];
                int vj = UF_VOFF[j];
                if (nvj == 1) {
                    real_t Sj[6];
                    uf_S(j, Sj);
                    real_t val = uf_dot6(Sj, F);
                    int idx = UF_LTDL_LUT[vo * UF_NV + vj];
                    if (idx >= 0) L_vals[idx] = val;
#if UF_HAS_SPHERICAL
                } else if (nvj == 3) {
                    for (int k = 0; k < 3; ++k) {
                        int idx = UF_LTDL_LUT[vo * UF_NV + (vj + k)];
                        if (idx >= 0) L_vals[idx] = F[k];
                    }
#endif
                } else if (nvj == 6) {
                    for (int k = 0; k < 6; ++k) {
                        int idx = UF_LTDL_LUT[vo * UF_NV + (vj + k)];
                        if (idx >= 0) L_vals[idx] = F[k];
                    }
                }
            }
#if UF_HAS_SPHERICAL
        } else if (nvb == 3) {
            D_vec[vo + 0] = Ic[0];
            D_vec[vo + 1] = Ic[2];
            D_vec[vo + 2] = Ic[5];
            const int spr[3] = {1, 2, 2};
            const int spc[3] = {0, 0, 1};
            const real_t spv[3] = {Ic[1], Ic[3], Ic[4]};
            for (int pi = 0; pi < 3; ++pi) {
                int idx = UF_LTDL_LUT[(vo + spr[pi]) * UF_NV + (vo + spc[pi])];
                if (idx >= 0) L_vals[idx] = spv[pi];
            }
            for (int dc = 0; dc < 3; ++dc) {
                real_t F[6];
                F[0] = (dc == 0) ? Ic[0] : ((dc == 1) ? Ic[1] : Ic[3]);
                F[1] = (dc == 0) ? Ic[1] : ((dc == 1) ? Ic[2] : Ic[4]);
                F[2] = (dc == 0) ? Ic[3] : ((dc == 1) ? Ic[4] : Ic[5]);
                F[3] = (dc == 1) ? Ic[8] : ((dc == 2) ? -Ic[7] : R(0.0));
                F[4] = (dc == 0) ? -Ic[8] : ((dc == 2) ? Ic[6] : R(0.0));
                F[5] = (dc == 0) ? Ic[7] : ((dc == 1) ? -Ic[6] : R(0.0));
                int j = b;
                while (UF_PARENT[j] >= 0) {
                    real_t E[9], rr[3], Fn[6];
                    uf_ld(w, UKO(j, UK_E), 9, E);
                    uf_ld(w, UKO(j, UK_RR), 3, rr);
                    uf_xf(E, rr, F, Fn);
                    for (int k = 0; k < 6; ++k) F[k] = Fn[k];
                    j = UF_PARENT[j];
                    int nvj = UF_NVB[j];
                    int vj = UF_VOFF[j];
                    if (nvj == 1) {
                        real_t Sj[6];
                        uf_S(j, Sj);
                        int idx = UF_LTDL_LUT[(vo + dc) * UF_NV + vj];
                        if (idx >= 0) L_vals[idx] = uf_dot6(Sj, F);
                    } else if (nvj == 3) {
                        for (int k = 0; k < 3; ++k) {
                            int idx = UF_LTDL_LUT[(vo + dc) * UF_NV + (vj + k)];
                            if (idx >= 0) L_vals[idx] = F[k];
                        }
                    } else if (nvj == 6) {
                        for (int k = 0; k < 6; ++k) {
                            int idx = UF_LTDL_LUT[(vo + dc) * UF_NV + (vj + k)];
                            if (idx >= 0) L_vals[idx] = F[k];
                        }
                    }
                }
            }
#endif
        }
    }
}

__device__ __forceinline__ bool uf_ltdl_factor(real_t L_vals[UF_NNZ_L], real_t D_vec[UF_NV]) {
    for (int k = UF_NV_RAW - 1; k >= 0; --k) {
        real_t dk = D_vec[k];
        if (!(dk > EPS_PIVOT) || !r_isfinite(dk)) return false;
        real_t inv_dk = R(1.0) / dk;
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx_i = rs; idx_i < re; ++idx_i) {
            int i = UF_LTDL_COL_IDX[idx_i];
            real_t l_ki = L_vals[idx_i];
            real_t a = l_ki * inv_dk;
            D_vec[i] -= a * l_ki;
            for (int idx_j = rs; idx_j < idx_i; ++idx_j) {
                int j = UF_LTDL_COL_IDX[idx_j];
                int dst = UF_LTDL_LUT[i * UF_NV + j];
                if (dst >= 0) L_vals[dst] -= a * L_vals[idx_j];
            }
        }
        for (int idx_i = rs; idx_i < re; ++idx_i) L_vals[idx_i] *= inv_dk;
    }
    return true;
}

__device__ __forceinline__ void uf_ltdl_solve_inplace(
    const real_t* L_vals, const real_t* D_vec, real_t* x
) {
    for (int k = UF_NV_RAW - 1; k >= 0; --k) {
        real_t xk = x[k];
        if (xk == R(0.0)) continue;
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) x[UF_LTDL_COL_IDX[idx]] -= L_vals[idx] * xk;
    }
    for (int k = 0; k < UF_NV_RAW; ++k) x[k] /= D_vec[k];
    for (int k = 0; k < UF_NV_RAW; ++k) {
        real_t acc = x[k];
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) acc -= L_vals[idx] * x[UF_LTDL_COL_IDX[idx]];
        x[k] = acc;
    }
}

__device__ __forceinline__ void uf_ltdl_solve(
    const real_t* L_vals, const real_t* D_vec, const real_t* rhs, real_t* x
) {
    for (int k = 0; k < UF_NV_RAW; ++k) x[k] = rhs[k];
    uf_ltdl_solve_inplace(L_vals, D_vec, x);
}

__device__ __forceinline__ real_t uf_row_dot(UfWs w, int r, const real_t* v) {
    real_t s = R(0.0);
    for (int k = 0; k < UF_NV_RAW; ++k) s += UWA(w, UJO(r, k)) * v[k];
    return s;
}
__device__ __forceinline__ void uf_zero_row(UfWs w, int r) {
    for (int k = 0; k < UF_NV_RAW; ++k) UWA(w, UJO(r, k)) = R(0.0);
}
__device__ __noinline__ void uf_make_z(UfWs w, int r, const real_t* L_vals, const real_t* D_vec) {
    real_t x[UF_NV];
    for (int k = 0; k < UF_NV_RAW; ++k) x[k] = UWA(w, UJO(r, k));
    uf_ltdl_solve_inplace(L_vals, D_vec, x);
    for (int k = 0; k < UF_NV_RAW; ++k) UWA(w, UZO(r, k)) = x[k];
}

#if UF_NV_RAW > 0
__device__ __forceinline__ real_t uf_row_dot_sparse(UfWs w, int r, const real_t* v, int b_idx) {
    const int as = UF_BODY_ANC_START[b_idx];
    const int an = UF_BODY_ANC_CNT[b_idx];
    real_t s = R(0.0);
    for (int m = 0; m < an; ++m) {
        int k = UF_BODY_ANC_DOFS[as + m];
        s += UWA(w, UJO(r, k)) * v[k];
    }
    return s;
}
__device__ __forceinline__ void uf_zero_row_sparse(UfWs w, int r, int b_idx) {
    const int as = UF_BODY_ANC_START[b_idx];
    const int an = UF_BODY_ANC_CNT[b_idx];
    for (int m = 0; m < an; ++m) {
        UWA(w, UJO(r, UF_BODY_ANC_DOFS[as + m])) = R(0.0);
    }
}
__device__ __forceinline__ void uf_add_row_scaled_sparse(
    UfWs w, int r, real_t scale, real_t* qdc, int b_idx
) {
    const int cn = UF_BODY_COMP_CNT[b_idx];
    if (cn == UF_NV_RAW) {
        for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += scale * UWA(w, UZO(r, k));
    } else {
        const int cs = UF_BODY_COMP_START[b_idx];
        for (int m = 0; m < cn; ++m) {
            int k = UF_BODY_COMP_DOFS[cs + m];
            qdc[k] += scale * UWA(w, UZO(r, k));
        }
    }
}
__device__ __forceinline__ void uf_add_row2_scaled_sparse(
    UfWs w, int r1, int r2, real_t s1, real_t s2, real_t* qdc, int b_idx
) {
    const int cn = UF_BODY_COMP_CNT[b_idx];
    if (cn == UF_NV_RAW) {
        for (int k = 0; k < UF_NV_RAW; ++k) {
            qdc[k] += s1 * UWA(w, UZO(r1, k)) + s2 * UWA(w, UZO(r2, k));
        }
    } else {
        const int cs = UF_BODY_COMP_START[b_idx];
        for (int m = 0; m < cn; ++m) {
            int k = UF_BODY_COMP_DOFS[cs + m];
            qdc[k] += s1 * UWA(w, UZO(r1, k)) + s2 * UWA(w, UZO(r2, k));
        }
    }
}
__device__ __forceinline__ void uf_add_row3_scaled_sparse(
    UfWs w, int r1, int r2, int r3, real_t s1, real_t s2, real_t s3, real_t* qdc, int b_idx
) {
    const int cn = UF_BODY_COMP_CNT[b_idx];
    if (cn == UF_NV_RAW) {
        for (int k = 0; k < UF_NV_RAW; ++k) {
            qdc[k] += s1 * UWA(w, UZO(r1, k)) + s2 * UWA(w, UZO(r2, k)) + s3 * UWA(w, UZO(r3, k));
        }
    } else {
        const int cs = UF_BODY_COMP_START[b_idx];
        for (int m = 0; m < cn; ++m) {
            int k = UF_BODY_COMP_DOFS[cs + m];
            qdc[k] += s1 * UWA(w, UZO(r1, k)) + s2 * UWA(w, UZO(r2, k)) + s3 * UWA(w, UZO(r3, k));
        }
    }
}
__device__ __noinline__ void uf_make_z_sparse(
    UfWs w, int r, int b_idx, const real_t* L_vals, const real_t* D_vec
) {
    const int cn = UF_BODY_COMP_CNT[b_idx];
    if (cn <= 0) return;
    const int as = UF_BODY_ANC_START[b_idx];
    const int an = UF_BODY_ANC_CNT[b_idx];
    real_t x[UF_NV];
    if (cn == UF_NV_RAW) {
        for (int k = 0; k < UF_NV_RAW; ++k) x[k] = R(0.0);
        for (int m = 0; m < an; ++m) {
            int k = UF_BODY_ANC_DOFS[as + m];
            x[k] = UWA(w, UJO(r, k));
        }
        uf_ltdl_solve_inplace(L_vals, D_vec, x);
        for (int k = 0; k < UF_NV_RAW; ++k) UWA(w, UZO(r, k)) = x[k];
    } else {
        const int cs = UF_BODY_COMP_START[b_idx];
        for (int m = 0; m < cn; ++m) x[UF_BODY_COMP_DOFS[cs + m]] = R(0.0);
        for (int m = 0; m < an; ++m) {
            int k = UF_BODY_ANC_DOFS[as + m];
            x[k] = UWA(w, UJO(r, k));
        }
        for (int m = cn - 1; m >= 0; --m) {
            int k = UF_BODY_COMP_DOFS[cs + m];
            real_t xk = x[k];
            if (xk == R(0.0)) continue;
            int rs = UF_LTDL_ROW_PTR[k];
            int re = UF_LTDL_ROW_PTR[k + 1];
            for (int idx = rs; idx < re; ++idx) x[UF_LTDL_COL_IDX[idx]] -= L_vals[idx] * xk;
        }
        for (int m = 0; m < cn; ++m) {
            int k = UF_BODY_COMP_DOFS[cs + m];
            x[k] /= D_vec[k];
        }
        for (int m = 0; m < cn; ++m) {
            int k = UF_BODY_COMP_DOFS[cs + m];
            real_t acc = x[k];
            int rs = UF_LTDL_ROW_PTR[k];
            int re = UF_LTDL_ROW_PTR[k + 1];
            for (int idx = rs; idx < re; ++idx) acc -= L_vals[idx] * x[UF_LTDL_COL_IDX[idx]];
            x[k] = acc;
            UWA(w, UZO(r, k)) = acc;
        }
    }
}
__device__ __forceinline__ void uf_accum_contact_delassus_col(
    UfWs w, int r0, int k, const real_t* qd_pre, const real_t* qdc_free,
    real_t W6[6], real_t Wang[4], real_t& vn_pre, real_t& vn_free
) {
    real_t j0 = UWA(w, UJO(r0 + 0, k));
    real_t j1 = UWA(w, UJO(r0 + 1, k));
    real_t j2 = UWA(w, UJO(r0 + 2, k));
    real_t z0 = UWA(w, UZO(r0 + 0, k));
    real_t z1 = UWA(w, UZO(r0 + 1, k));
    real_t z2 = UWA(w, UZO(r0 + 2, k));
    W6[0] += j0 * z0;
    W6[1] += j0 * z1;
    W6[2] += j0 * z2;
    W6[3] += j1 * z1;
    W6[4] += j1 * z2;
    W6[5] += j2 * z2;
    vn_pre  += j0 * qd_pre[k];
    vn_free += j0 * qdc_free[k];
#if UF_CONDIM >= 4
    Wang[0] += UWA(w, UJO(r0 + 3, k)) * UWA(w, UZO(r0 + 3, k));
#endif
#if UF_CONDIM >= 6
    real_t j4 = UWA(w, UJO(r0 + 4, k));
    real_t j5 = UWA(w, UJO(r0 + 5, k));
    real_t z4 = UWA(w, UZO(r0 + 4, k));
    real_t z5 = UWA(w, UZO(r0 + 5, k));
    Wang[1] += j4 * z4;
    Wang[2] += j4 * z5;
    Wang[3] += j5 * z5;
#endif
}
#endif

__device__ __noinline__ void uf_walk_row(UfWs w, int tb, const real_t W_in[6], real_t sgn, int r) {
    real_t W[6];
    for (int k = 0; k < 6; ++k) W[k] = W_in[k];
    int j = tb;
    while (j >= 0) {
        int nvj = UF_NVB[j];
        int vo = UF_VOFF[j];
        if (nvj == 6) {
            for (int k = 0; k < 6; ++k) UWA(w, UJO(r, vo + k)) += sgn * W[k];
        } else if (nvj == 1) {
            real_t S[6];
            uf_S(j, S);
            UWA(w, UJO(r, vo)) += sgn * uf_dot6(S, W);
#if UF_HAS_SPHERICAL
        } else if (nvj == 3) {
            for (int k = 0; k < 3; ++k) UWA(w, UJO(r, vo + k)) += sgn * W[k];
#endif
        }
        int par = UF_PARENT[j];
        if (par < 0) break;
        real_t E[9], rr[3], Wn[6];
        uf_ld(w, UKO(j, UK_E), 9, E);
        uf_ld(w, UKO(j, UK_RR), 3, rr);
        uf_xf(E, rr, W, Wn);
        for (int k = 0; k < 6; ++k) W[k] = Wn[k];
        j = par;
    }
}

__device__ __forceinline__ void uf_point_row(UfWs w, int tb, const real_t p_w[3], const real_t d[3], real_t sgn, int r) {
    if (tb < 0) return;
    real_t Rb[9], pb[3];
    uf_ld(w, UKO(tb, UK_R), 9, Rb);
    uf_ld(w, UKO(tb, UK_P), 3, pb);
    real_t dp[3] = {p_w[0] - pb[0], p_w[1] - pb[1], p_w[2] - pb[2]};
    real_t arm[3], fb[3], tb3[3];
    uf_mat3T_mul_vec(Rb, dp, arm);
    uf_mat3T_mul_vec(Rb, d, fb);
    cross3(arm, fb, tb3);
    real_t W[6] = {tb3[0], tb3[1], tb3[2], fb[0], fb[1], fb[2]};
    uf_walk_row(w, tb, W, sgn, r);
}

__device__ __forceinline__ void uf_ang_row(UfWs w, int tb, const real_t d[3], real_t sgn, int r) {
    if (tb < 0) return;
    real_t Rb[9], db[3];
    uf_ld(w, UKO(tb, UK_R), 9, Rb);
    uf_mat3T_mul_vec(Rb, d, db);
    real_t W[6] = {db[0], db[1], db[2], R(0.0), R(0.0), R(0.0)};
    uf_walk_row(w, tb, W, sgn, r);
}

__device__ __forceinline__ void uf_anchor_world(UfWs w, int tb, const real_t* anc, real_t out[3]) {
    if (tb < 0) { out[0] = anc[0]; out[1] = anc[1]; out[2] = anc[2]; return; }
    real_t Rb[9], pb[3], ra[3];
    uf_ld(w, UKO(tb, UK_R), 9, Rb);
    uf_ld(w, UKO(tb, UK_P), 3, pb);
    uf_mat3_mul_vec(Rb, anc, ra);
    out[0] = pb[0] + ra[0]; out[1] = pb[1] + ra[1]; out[2] = pb[2] + ra[2];
}

__device__ __forceinline__ void uf_integrate_robot(real_t* q, const real_t* v, real_t h) {
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int jt = UF_JTYPE[b];
        int qo = UF_QOFF[b];
        int vo = UF_VOFF[b];
        if (jt == UF_J_FREE) {
            real_t qq[4] = {q[qo+3], q[qo+4], q[qo+5], q[qo+6]};
            real_t qn[4];
            unit4(qq, qn);
            real_t Rm[9];
            qto_mat(qn, Rm);
            real_t wb[3] = {v[vo], v[vo+1], v[vo+2]};
            real_t vl[3] = {v[vo+3], v[vo+4], v[vo+5]};
            real_t vw[3], ww[3];
            uf_mat3_mul_vec(Rm, vl, vw);
            uf_mat3_mul_vec(Rm, wb, ww);
            q[qo] += h * vw[0]; q[qo+1] += h * vw[1]; q[qo+2] += h * vw[2];
            real_t qo4[4];
            qexp_step(qn, ww, h, qo4);
            q[qo+3] = qo4[0]; q[qo+4] = qo4[1]; q[qo+5] = qo4[2]; q[qo+6] = qo4[3];
        } else if (jt == UF_J_REV || jt == UF_J_PRIS) {
            q[qo] += h * v[vo];
#if UF_HAS_SPHERICAL
        } else if (jt == UF_J_SPH) {
            real_t q_raw[4] = {q[qo+0], q[qo+1], q[qo+2], q[qo+3]};
            real_t qn[4], wb[3] = {v[vo+0], v[vo+1], v[vo+2]}, wp[3], qo4[4];
            unit4(q_raw, qn);
            qrot(qn, wb, wp);
            qexp_step(qn, wp, h, qo4);
            q[qo+0] = qo4[0]; q[qo+1] = qo4[1]; q[qo+2] = qo4[2]; q[qo+3] = qo4[3];
#endif
        }
    }
}
#endif

// ===========================================================================
// Multi-Waypoint Tendons & Capstan Friction (Implicit Stiffness + Damping)
// ===========================================================================
#if UF_HAS_TENDONS && UF_NV_RAW > 0
__device__ __noinline__ void uf_point_walk_add(
    UfWs w, int tb, const real_t loc_b[3], const real_t f_w[3], real_t sgn, real_t* out
) {
    if (tb < 0) return;
    real_t Rb[9];
    uf_ld(w, UKO(tb, UK_R), 9, Rb);
    real_t fb[3], tb3[3];
    uf_mat3T_mul_vec(Rb, f_w, fb);
    cross3(loc_b, fb, tb3);
    real_t W[6] = {tb3[0], tb3[1], tb3[2], fb[0], fb[1], fb[2]};
    int j = tb;
    while (j >= 0) {
        int nvj = UF_NVB[j];
        int vo = UF_VOFF[j];
        if (nvj == 6) {
            for (int k = 0; k < 6; ++k) out[vo + k] += sgn * W[k];
        } else if (nvj == 1) {
            real_t S[6];
            uf_S(j, S);
            out[vo] += sgn * uf_dot6(S, W);
#if UF_HAS_SPHERICAL
        } else if (nvj == 3) {
            for (int k = 0; k < 3; ++k) out[vo + k] += sgn * W[k];
#endif
        }
        int par = UF_PARENT[j];
        if (par < 0) break;
        real_t E[9], rr[3], Wn[6];
        uf_ld(w, UKO(j, UK_E), 9, E);
        uf_ld(w, UKO(j, UK_RR), 3, rr);
        uf_xf(E, rr, W, Wn);
        for (int k = 0; k < 6; ++k) W[k] = Wn[k];
        j = par;
    }
}

__device__ __forceinline__ void uf_add_rank1_ltdl(
    real_t alpha, const real_t* g, real_t D_vec[UF_NV], real_t L_vals[UF_NNZ_L]
) {
    if (alpha <= R(0.0)) return;
    for (int k = 0; k < UF_NV_RAW; ++k) {
        real_t gk = g[k];
        if (gk == R(0.0)) continue;
        D_vec[k] += alpha * gk * gk;
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {
            int i = UF_LTDL_COL_IDX[idx];
            real_t gi = g[i];
            if (gi != R(0.0)) L_vals[idx] += alpha * gk * gi;
        }
    }
}

__device__ __forceinline__ void uf_ten_lever_and_takeup(
    int dmode, real_t sv, real_t r, real_t gd, real_t& lever, real_t& takeup
) {
    if (dmode == 0 || dmode == 1) {
        real_t r_eff = r_max(r, R(1e-6));
        real_t gd_eff = r_max(gd, r_eff + R(1e-6));
        real_t chord = r_sqrt(r_max(gd_eff * gd_eff + r_eff * r_eff - R(2.0) * gd_eff * r_eff * r_cos(sv), R(1e-18)));
        real_t alpha_w = r_atan2(r_sqrt(r_max(gd_eff * gd_eff - r_eff * r_eff, R(0.0))), r_eff);
        if (dmode == 0) {
            lever = r_min(r_eff * gd_eff * r_abs(r_sin(sv)) / chord, r_eff);
            takeup = chord - (gd_eff - r_eff);
        } else {
            lever = (sv <= alpha_w) ? (r_eff * gd_eff * r_sin(sv) / chord) : r_eff;
            real_t base = (sv <= alpha_w) ? chord : (r_sqrt(r_max(gd_eff * gd_eff - r_eff * r_eff, R(0.0))) + r_eff * (sv - alpha_w));
            takeup = base - (gd_eff - r_eff);
        }
    } else if (dmode == 2) {
        lever = r_max(r, R(1e-6));
        takeup = r * sv;
    } else {
        lever = (r > R(0.0)) ? r : R(0.01);
        takeup = sv;
    }
}

__device__ __noinline__ void uf_tendons_step(
    UfWs w, real_t h, const real_t* ten_tgt,
    real_t* ten_state, real_t* ten_tens,
    real_t D_vec[UF_NV], real_t L_vals[UF_NNZ_L], real_t rhs[UF_NV]
) {
    bool grp_done[UF_NTEN];
    real_t grp_sv_vel[UF_NTEN];
    real_t grp_takeup[UF_NTEN];
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        grp_done[t] = false;
        grp_sv_vel[t] = R(0.0);
        grp_takeup[t] = R(0.0);
    }

    // 1. Advance servo spool / actuator state per actuator group
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        int grp_id = UF_TEN_META_I[t * 5 + 4];
        if (grp_id < 0 || grp_id >= UF_NTEN_RAW || grp_done[grp_id]) continue;
        grp_done[grp_id] = true;

        int dmode = UF_TEN_META_I[t * 5 + 3];
        const real_t* tf = UF_TEN_STATIC_F + t * 14;
        real_t c_mu = r_max(tf[4], R(0.0));
        real_t spd_lim = r_max(tf[6], R(0.0));
        real_t db = r_max(tf[7], R(0.0));
        real_t tlim = r_max(tf[8], R(0.0));
        real_t r_horn = tf[9];
        real_t gd = tf[10];
        real_t min_cmd = tf[11];
        real_t max_cmd = tf[12];

        real_t ten_sum = R(0.0);
        for (int t2 = t; t2 < UF_NTEN_RAW; ++t2) {
            if (UF_TEN_META_I[t2 * 5 + 4] == grp_id) ten_sum += ten_tens[t2];
        }
        real_t sv = ten_state[t];
        real_t tgt_c = ten_tgt[t];
        real_t lever = R(0.0), takeup_cur = R(0.0);
        uf_ten_lever_and_takeup(dmode, sv, r_horn, gd, lever, takeup_cur);
        real_t load = ten_sum * lever;
        if (c_mu > R(0.0)) load *= r_exp(c_mu * R(0.25));

        real_t s_max = spd_lim * h;
        real_t raw_err = tgt_c - sv;
        real_t eff_err = r_sign(raw_err) * r_max(r_abs(raw_err) - db, R(0.0));
        real_t inc = r_clamp(eff_err, -s_max, s_max);
        if (inc > R(0.0) && tlim > R(0.0)) {
            inc *= r_clamp(R(1.0) - load / r_max(tlim, R(1e-9)), R(0.0), R(1.0));
        }
        real_t sv_new = sv + inc;
        if (max_cmd > min_cmd) sv_new = r_clamp(sv_new, min_cmd, max_cmd);
        real_t sv_vel = (sv_new - sv) / r_max(h, EPS_SAFE);
        real_t lever_n = R(0.0), takeup_new = R(0.0);
        uf_ten_lever_and_takeup(dmode, sv_new, r_horn, gd, lever_n, takeup_new);

        grp_sv_vel[grp_id] = sv_vel;
        grp_takeup[grp_id] = takeup_new;
        for (int t2 = t; t2 < UF_NTEN_RAW; ++t2) {
            if (UF_TEN_META_I[t2 * 5 + 4] == grp_id) ten_state[t2] = sv_new;
        }
    }

    // 2. Walk waypoints, evaluate Capstan wrap friction, scatter wrenches & implicit J^T K_ten J
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        int wp_s = UF_TEN_META_I[t * 5 + 0];
        int wp_n = UF_TEN_META_I[t * 5 + 1];
        int grp_id = UF_TEN_META_I[t * 5 + 4];
        if (wp_n < 2) { ten_tens[t] = R(0.0); continue; }
        int n_seg = wp_n - 1;
        const real_t* tf = UF_TEN_STATIC_F + t * 14;
        real_t rest_l = tf[0];
        real_t slack = tf[1];
        real_t k_ten = r_max(tf[2], R(0.0));
        real_t c_ten = r_max(tf[3], R(0.0));
        real_t c_mu = r_max(tf[4], R(0.0));
        real_t max_ten = r_max(tf[5], R(0.0));

        real_t takeup = (grp_id >= 0 && grp_id < UF_NTEN_RAW) ? grp_takeup[grp_id] : R(0.0);
        real_t sv_vel = (grp_id >= 0 && grp_id < UF_NTEN_RAW) ? grp_sv_vel[grp_id] : R(0.0);
        real_t rest_eff = (rest_l + slack) - takeup;

        real_t total_len = R(0.0), total_spd = R(0.0);
        real_t prev_p[3], prev_v[3];
        real_t seg_d[UF_MAX_TEN_SEG * 3];
        real_t seg_theta[UF_MAX_TEN_WP];
        for (int wi = 0; wi < wp_n; ++wi) {
            int bi = UF_TEN_WP_BODY[wp_s + wi];
            real_t loc[3] = {
                UF_TEN_WP_LOC[(wp_s + wi) * 3 + 0],
                UF_TEN_WP_LOC[(wp_s + wi) * 3 + 1],
                UF_TEN_WP_LOC[(wp_s + wi) * 3 + 2]
            };
            real_t Rb[9], pb[3], vb[6];
            uf_ld(w, UKO(bi, UK_R), 9, Rb);
            uf_ld(w, UKO(bi, UK_P), 3, pb);
            uf_ld(w, UKO(bi, UK_V), 6, vb);
            real_t arm[3], ww[3], vlin[3], wxr[3];
            uf_mat3_mul_vec(Rb, loc, arm);
            uf_mat3_mul_vec(Rb, vb, ww);
            uf_mat3_mul_vec(Rb, vb + 3, vlin);
            cross3(ww, arm, wxr);
            real_t cur_p[3] = {pb[0] + arm[0], pb[1] + arm[1], pb[2] + arm[2]};
            real_t cur_v[3] = {vlin[0] + wxr[0], vlin[1] + wxr[1], vlin[2] + wxr[2]};
            if (wi > 0) {
                int sk = wi - 1;
                real_t dl[3] = {cur_p[0] - prev_p[0], cur_p[1] - prev_p[1], cur_p[2] - prev_p[2]};
                real_t sl = norm3(dl);
                real_t inv = R(1.0) / r_max(sl, EPS_NORM);
                real_t dh[3] = {dl[0] * inv, dl[1] * inv, dl[2] * inv};
                seg_d[sk * 3 + 0] = dh[0]; seg_d[sk * 3 + 1] = dh[1]; seg_d[sk * 3 + 2] = dh[2];
                real_t dv[3] = {cur_v[0] - prev_v[0], cur_v[1] - prev_v[1], cur_v[2] - prev_v[2]};
                total_len += sl;
                total_spd += dot3(dv, dh);
                if (sk > 0) {
                    real_t w_exp = UF_TEN_WP_WRAP[wp_s + wi - 1];
                    if (w_exp > R(0.0)) {
                        seg_theta[sk] = w_exp;
                    } else {
                        const real_t* dp = seg_d + (sk - 1) * 3;
                        real_t cr[3];
                        cross3(dp, dh, cr);
                        real_t c_ang = r_clamp(dot3(dp, dh), R(-1.0), R(1.0));
                        seg_theta[sk] = r_atan2(norm3(cr), c_ang);
                    }
                } else {
                    seg_theta[0] = R(0.0);
                }
            }
            prev_p[0] = cur_p[0]; prev_p[1] = cur_p[1]; prev_p[2] = cur_p[2];
            prev_v[0] = cur_v[0]; prev_v[1] = cur_v[1]; prev_v[2] = cur_v[2];
        }

        real_t ext = total_len - rest_eff;
        if (ext <= R(0.0)) {
            ten_tens[t] = R(0.0);
            continue;
        }

        real_t alpha[UF_MAX_TEN_SEG];
        if (n_seg == 1) {
            real_t w_exp0 = UF_TEN_WP_WRAP[wp_s];
            if (w_exp0 > R(0.0)) {
                real_t s_dir = r_tanh((sv_vel - total_spd) / R(0.02));
                alpha[0] = (s_dir >= R(0.0)) ? r_exp(-c_mu * w_exp0 * s_dir) : R(1.0);
            } else {
                real_t pull_frac = r_tanh(r_max(sv_vel, R(0.0)) / R(0.35));
                alpha[0] = r_exp(-c_mu * pull_frac);
            }
        } else {
            real_t s_dir = r_tanh((sv_vel - total_spd) / R(0.02));
            alpha[0] = R(1.0);
            real_t max_a = R(1.0);
            for (int sk = 1; sk < n_seg; ++sk) {
                alpha[sk] = alpha[sk - 1] * r_exp(-c_mu * seg_theta[sk] * s_dir);
                if (alpha[sk] > max_a) max_a = alpha[sk];
            }
            if (max_a > R(1.0)) {
                real_t inv_m = R(1.0) / max_a;
                for (int sk = 0; sk < n_seg; ++sk) alpha[sk] *= inv_m;
            }
        }

        real_t c_eff = (n_seg == 1) ? (c_ten + R(12.0) * c_mu) : (c_ten + R(2.0) * c_mu);
        real_t ten_el = k_ten * ext;
        bool sat_ten = (max_ten > R(0.0)) && (ten_el >= max_ten);
        real_t ten_base = sat_ten ? max_ten : ten_el;
        real_t alpha_sum = R(0.0);
        for (int sk = 0; sk < n_seg; ++sk) alpha_sum += alpha[sk];
        real_t avg_a = alpha_sum / (real_t)n_seg;
        real_t ten_rep = r_max((ten_el + c_eff * total_spd) * avg_a, R(0.0));
        if (max_ten > R(0.0)) ten_rep = r_min(ten_rep, max_ten);
        ten_tens[t] = ten_rep;

        real_t g_f[UF_NV];
        for (int k = 0; k < UF_NV_RAW; ++k) g_f[k] = R(0.0);
        for (int sk = 0; sk < n_seg; ++sk) {
            real_t ak = alpha[sk];
            int bi_a = UF_TEN_WP_BODY[wp_s + sk];
            int bi_b = UF_TEN_WP_BODY[wp_s + sk + 1];
            real_t loc_a[3] = {
                UF_TEN_WP_LOC[(wp_s + sk) * 3 + 0],
                UF_TEN_WP_LOC[(wp_s + sk) * 3 + 1],
                UF_TEN_WP_LOC[(wp_s + sk) * 3 + 2]
            };
            real_t loc_b[3] = {
                UF_TEN_WP_LOC[(wp_s + sk + 1) * 3 + 0],
                UF_TEN_WP_LOC[(wp_s + sk + 1) * 3 + 1],
                UF_TEN_WP_LOC[(wp_s + sk + 1) * 3 + 2]
            };
            const real_t* dk = seg_d + sk * 3;
            uf_point_walk_add(w, bi_b, loc_b, dk,  ak, g_f);
            uf_point_walk_add(w, bi_a, loc_a, dk, -ak, g_f);
        }
        for (int k = 0; k < UF_NV_RAW; ++k) rhs[k] -= h * ten_base * g_f[k];
        real_t w_imp = sat_ten ? (h * c_eff) : (h * (h * k_ten + c_eff));
        uf_add_rank1_ltdl(w_imp, g_f, D_vec, L_vals);
    }
}
#endif // UF_HAS_TENDONS && UF_NV_RAW > 0

// ===========================================================================
// Hybrid Flexible Beam Support (Exact 6x6 Block-Thomas Schur Projection)
// ===========================================================================
#if UF_HAS_BEAMS
__device__ __noinline__ void uf_body_world_jacobian(UfWs w, int tb, real_t J6[6 * UF_NV]) {
    for (int k = 0; k < 6 * UF_NV_RAW; ++k) J6[k] = R(0.0);
    real_t Rb[9];
    uf_ld(w, UKO(tb, UK_R), 9, Rb);
    real_t W[6][6];
    for (int r = 0; r < 3; ++r) {
        W[r][0] = R(0.0); W[r][1] = R(0.0); W[r][2] = R(0.0);
        W[r][3] = Rb[r*3+0]; W[r][4] = Rb[r*3+1]; W[r][5] = Rb[r*3+2];
        W[3+r][0] = Rb[r*3+0]; W[3+r][1] = Rb[r*3+1]; W[3+r][2] = Rb[r*3+2];
        W[3+r][3] = R(0.0); W[3+r][4] = R(0.0); W[3+r][5] = R(0.0);
    }
    int j = tb;
    while (j >= 0) {
        int nvj = UF_NVB[j];
        int vo = UF_VOFF[j];
        if (nvj == 6) {
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 6; ++c) J6[r * UF_NV + (vo + c)] = W[r][c];
        } else if (nvj == 1) {
            real_t S[6];
            uf_S(j, S);
            for (int r = 0; r < 6; ++r) J6[r * UF_NV + vo] = uf_dot6(S, W[r]);
#if UF_HAS_SPHERICAL
        } else if (nvj == 3) {
            for (int r = 0; r < 6; ++r)
                for (int c = 0; c < 3; ++c) J6[r * UF_NV + (vo + c)] = W[r][c];
#endif
        }
        int par = UF_PARENT[j];
        if (par < 0) break;
        real_t E[9], rr[3];
        uf_ld(w, UKO(j, UK_E), 9, E);
        uf_ld(w, UKO(j, UK_RR), 3, rr);
        for (int r = 0; r < 6; ++r) {
            real_t Wn[6];
            uf_xf(E, rr, W[r], Wn);
            for (int c = 0; c < 6; ++c) W[r][c] = Wn[c];
        }
        j = par;
    }
}

__device__ __noinline__ void uf_project_beam_sym(
    const real_t J[6 * UF_NV], const real_t A6[36], const real_t r6[6],
    real_t D_vec[UF_NV], real_t L_vals[UF_NNZ_L], real_t rhs[UF_NV]
) {
    for (int k = 0; k < UF_NV_RAW; ++k) {
        real_t acc = R(0.0);
        for (int r = 0; r < 6; ++r) acc += J[r * UF_NV + k] * r6[r];
        rhs[k] += acc;
    }
    real_t AJ[6 * UF_NV];
    for (int k = 0; k < UF_NV_RAW; ++k) {
        for (int r = 0; r < 6; ++r) {
            real_t s = R(0.0);
            for (int m = 0; m < 6; ++m) s += A6[r * 6 + m] * J[m * UF_NV + k];
            AJ[r * UF_NV + k] = s;
        }
    }
    for (int k = 0; k < UF_NV_RAW; ++k) {
        real_t dval = R(0.0);
        for (int r = 0; r < 6; ++r) dval += J[r * UF_NV + k] * AJ[r * UF_NV + k];
        D_vec[k] += dval;
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {
            int i = UF_LTDL_COL_IDX[idx];
            real_t v = R(0.0);
            for (int r = 0; r < 6; ++r) v += J[r * UF_NV + k] * AJ[r * UF_NV + i];
            L_vals[idx] += v;
        }
    }
}

__device__ __noinline__ void uf_project_beam_cross(
    const real_t Ja[6 * UF_NV], const real_t Jb[6 * UF_NV], const real_t Aab[36],
    real_t D_vec[UF_NV], real_t L_vals[UF_NNZ_L]
) {
    real_t AB_Jb[6 * UF_NV];
    for (int k = 0; k < UF_NV_RAW; ++k) {
        for (int r = 0; r < 6; ++r) {
            real_t s = R(0.0);
            for (int m = 0; m < 6; ++m) s += Aab[r * 6 + m] * Jb[m * UF_NV + k];
            AB_Jb[r * UF_NV + k] = s;
        }
    }
    for (int k = 0; k < UF_NV_RAW; ++k) {
        real_t dval = R(0.0);
        for (int r = 0; r < 6; ++r) dval += Ja[r * UF_NV + k] * AB_Jb[r * UF_NV + k];
        D_vec[k] += R(2.0) * dval;
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {
            int i = UF_LTDL_COL_IDX[idx];
            real_t v1 = R(0.0), v2 = R(0.0);
            for (int r = 0; r < 6; ++r) {
                v1 += Ja[r * UF_NV + k] * AB_Jb[r * UF_NV + i];
                v2 += Ja[r * UF_NV + i] * AB_Jb[r * UF_NV + k];
            }
            L_vals[idx] += v1 + v2;
        }
    }
}

__device__ __forceinline__ void uf_get_beam_node_xv(
    UfWs w, int k_loc, int tb_a, int tb_b, int E_n, int int_off, bool is_cant,
    int e, const real_t* __restrict__ beam_x_all, const real_t* __restrict__ beam_v_all,
    real_t x_out[7], real_t v_out[6]
) {
    if (k_loc == 0 || (!is_cant && k_loc == E_n)) {
        int tb = (k_loc == 0) ? tb_a : tb_b;
        real_t Rb[9], pb[3], qb[4], vb[6];
        uf_ld(w, UKO(tb, UK_R), 9, Rb);
        uf_ld(w, UKO(tb, UK_P), 3, pb);
        uf_ld(w, UKO(tb, UK_QW), 4, qb);
        uf_ld(w, UKO(tb, UK_V), 6, vb);
        x_out[0] = pb[0]; x_out[1] = pb[1]; x_out[2] = pb[2];
        x_out[3] = qb[0]; x_out[4] = qb[1]; x_out[5] = qb[2]; x_out[6] = qb[3];
        uf_mat3_mul_vec(Rb, vb + 3, v_out);
        uf_mat3_mul_vec(Rb, vb, v_out + 3);
    } else {
        int idx = int_off + (k_loc - 1);
        const real_t* bx = beam_x_all + ((size_t)e * UF_NINT_ALLOC + idx) * 7;
        const real_t* bv = beam_v_all + ((size_t)e * UF_NINT_ALLOC + idx) * 6;
        for (int c = 0; c < 7; ++c) x_out[c] = bx[c];
        for (int c = 0; c < 6; ++c) v_out[c] = bv[c];
    }
}
#endif

// ===========================================================================
// Bilateral Equality Constraints (weld / connect / mimic / distance)
// ===========================================================================
#if UF_MEQ_RAW > 0
__device__ __noinline__ void uf_eq_eval(UfWs w, const real_t* q, int with_j) {
    for (int c = 0; c < UF_NEQ; ++c) {
        int kind = UF_EQ_KIND[c];
        int r0 = UF_EQ_ROW0[c];
        int nr = UF_EQ_NROWS[c];
        int ta = UF_EQ_BA[c];
        int tb = UF_EQ_BB[c];
        if (with_j) { for (int r = 0; r < nr; ++r) uf_zero_row(w, r0 + r); }
        if (kind == 2) {
            real_t Cv = q[UF_EQ_QB[c]] - UF_EQ_MULT[c] * q[UF_EQ_QA[c]] - UF_EQ_OFF[c];
            UWA(w, UEVO(UEV_C, r0)) = Cv;
            if (with_j) {
                UWA(w, UJO(r0, UF_EQ_VB[c])) += R(1.0);
                UWA(w, UJO(r0, UF_EQ_VA[c])) -= UF_EQ_MULT[c];
            }
            continue;
        }
        real_t aa[3] = {UF_EQ_ANC_A[3*c], UF_EQ_ANC_A[3*c+1], UF_EQ_ANC_A[3*c+2]};
        real_t ab[3] = {UF_EQ_ANC_B[3*c], UF_EQ_ANC_B[3*c+1], UF_EQ_ANC_B[3*c+2]};
        real_t pa[3], pb[3];
        uf_anchor_world(w, ta, aa, pa);
        uf_anchor_world(w, tb, ab, pb);
        real_t dpos[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
        if (kind == 3) {
            real_t L = norm3(dpos);
            real_t n[3];
            if (L > EPS_SAFE) { n[0] = dpos[0] / L; n[1] = dpos[1] / L; n[2] = dpos[2] / L; }
            else { n[0] = R(1.0); n[1] = R(0.0); n[2] = R(0.0); }
            UWA(w, UEVO(UEV_C, r0)) = L - UF_EQ_DIST[c];
            if (with_j) {
                uf_point_row(w, tb, pb, n, R(1.0), r0);
                uf_point_row(w, ta, pa, n, R(-1.0), r0);
            }
            continue;
        }
        for (int d = 0; d < 3; ++d) {
            UWA(w, UEVO(UEV_C, r0 + d)) = dpos[d];
            if (with_j) {
                real_t ed[3] = {R(0.0), R(0.0), R(0.0)};
                ed[d] = R(1.0);
                uf_point_row(w, tb, pb, ed, R(1.0), r0 + d);
                uf_point_row(w, ta, pa, ed, R(-1.0), r0 + d);
            }
        }
        if (kind == 0) {
            real_t qa[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            real_t qb[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
            if (ta >= 0) uf_ld(w, UKO(ta, UK_QW), 4, qa);
            if (tb >= 0) uf_ld(w, UKO(tb, UK_QW), 4, qb);
            real_t qrel[4] = {UF_EQ_QREL[4*c], UF_EQ_QREL[4*c+1], UF_EQ_QREL[4*c+2], UF_EQ_QREL[4*c+3]};
            real_t tgt[4], tgt_c[4], qerr[4], ev[3];
            qmul(qa, qrel, tgt);
            qconj(tgt, tgt_c);
            qmul(qb, tgt_c, qerr);
            qlog(qerr, ev);
            for (int d = 0; d < 3; ++d) {
                UWA(w, UEVO(UEV_C, r0 + 3 + d)) = ev[d];
                if (with_j) {
                    real_t ed[3] = {R(0.0), R(0.0), R(0.0)};
                    ed[d] = R(1.0);
                    uf_ang_row(w, tb, ed, R(1.0), r0 + 3 + d);
                    uf_ang_row(w, ta, ed, R(-1.0), r0 + 3 + d);
                }
            }
        }
    }
}

__device__ __noinline__ void uf_eq_factor(UfWs w, const real_t L_vals[UF_NNZ_L], const real_t D_vec[UF_NV]) {
    for (int r = 0; r < UF_MEQ; ++r) uf_make_z(w, r, L_vals, D_vec);
    real_t maxd = R(0.0);
    for (int i = 0; i < UF_MEQ; ++i) {
        for (int j = 0; j <= i; ++j) {
            real_t s = R(0.0);
            for (int k = 0; k < UF_NV_RAW; ++k) s += UWA(w, UJO(i, k)) * UWA(w, UZO(j, k));
            UWA(w, UEAO(i, j)) = s;
        }
        maxd = r_max(maxd, UWA(w, UEAO(i, i)));
    }
    for (int i = 0; i < UF_MEQ; ++i) UWA(w, UEAO(i, i)) += UF_EQ_ROW_CFM[i] * UWA(w, UEAO(i, i));
    real_t tol = r_max(UF_PIV_REL * maxd, R(1e-30));
    for (int j = 0; j < UF_MEQ; ++j) {
        real_t s = UWA(w, UEAO(j, j));
        for (int k = 0; k < j; ++k) s -= UWA(w, UEAO(j, k)) * UWA(w, UEAO(j, k));
        if (s <= tol) {
            UWA(w, UEAO(j, j)) = R(0.0);
            for (int i = j + 1; i < UF_MEQ; ++i) UWA(w, UEAO(i, j)) = R(0.0);
            continue;
        }
        real_t ljj = r_sqrt(s);
        UWA(w, UEAO(j, j)) = ljj;
        real_t inv = R(1.0) / ljj;
        for (int i = j + 1; i < UF_MEQ; ++i) {
            real_t t = UWA(w, UEAO(i, j));
            for (int k = 0; k < j; ++k) t -= UWA(w, UEAO(i, k)) * UWA(w, UEAO(j, k));
            UWA(w, UEAO(i, j)) = t * inv;
        }
    }
}

__device__ __forceinline__ void uf_eq_chol_solve(UfWs w, real_t* x) {
    for (int j = 0; j < UF_MEQ; ++j) {
        real_t ljj = UWA(w, UEAO(j, j));
        if (ljj == R(0.0)) { x[j] = R(0.0); continue; }
        real_t s = x[j];
        for (int k = 0; k < j; ++k) s -= UWA(w, UEAO(j, k)) * x[k];
        x[j] = s / ljj;
    }
    for (int j = UF_MEQ - 1; j >= 0; --j) {
        real_t ljj = UWA(w, UEAO(j, j));
        if (ljj == R(0.0)) { x[j] = R(0.0); continue; }
        real_t s = x[j];
        for (int k = j + 1; k < UF_MEQ; ++k) s -= UWA(w, UEAO(k, j)) * x[k];
        x[j] = s / ljj;
    }
}

__device__ __forceinline__ void uf_eq_block(UfWs w, real_t* qdc) {
    real_t r[UF_MEQ];
    for (int k = 0; k < UF_MEQ; ++k) r[k] = UWA(w, UEVO(UEV_BIAS, k)) - uf_row_dot(w, k, qdc);
    uf_eq_chol_solve(w, r);
    for (int k = 0; k < UF_MEQ; ++k) {
        real_t dl = r[k];
        if (dl == R(0.0)) continue;
        UWA(w, UEVO(UEV_LAM, k)) += dl;
        for (int i = 0; i < UF_NV_RAW; ++i) qdc[i] += dl * UWA(w, UZO(k, i));
    }
}

__device__ __forceinline__ void uf_eq_project_vel(UfWs w, real_t* qdp) {
    real_t r[UF_MEQ];
    for (int k = 0; k < UF_MEQ; ++k) r[k] = -uf_row_dot(w, k, qdp);
    uf_eq_chol_solve(w, r);
    for (int k = 0; k < UF_MEQ; ++k) {
        real_t dl = r[k];
        if (dl == R(0.0)) continue;
        for (int i = 0; i < UF_NV_RAW; ++i) qdp[i] += dl * UWA(w, UZO(k, i));
    }
}
#endif

// ===========================================================================
// Coupled Contact Builder (Static / Robot / Free-Object Exact Delassus)
// ===========================================================================
__device__ __forceinline__ int uf_pack_key(int ea_t, int ea_i, int eb_t, int eb_i, int sub_tag) {
    return ((ea_t & 3) << 22)
         | (((ea_i + 1) & 0x1FF) << 13)
         | ((eb_t & 3) << 11)
         | (((eb_i + 1) & 0x1FF) << 2)
         | (sub_tag & 3);
}

#if UF_HAS_MESH || UF_NOBJ_RAW > 0
__device__ __forceinline__ bool uf_aabb_overlap(
    const real_t lo_a[3], const real_t hi_a[3],
    const real_t lo_b[3], const real_t hi_b[3]
) {
    return !(hi_a[0] < lo_b[0] || lo_a[0] > hi_b[0] ||
             hi_a[1] < lo_b[1] || lo_a[1] > hi_b[1] ||
             hi_a[2] < lo_b[2] || lo_a[2] > hi_b[2]);
}
#endif

#if UF_NOBJ_RAW > 0
__device__ __forceinline__ void uf_compute_obj_aabb(
    int o, real_t h, real_t margin, bool swept, UfObjState& ost
) {
    const real_t* Rm = ost.R + o * 9;
    const real_t* po = ost.p + o * 3;
    real_t hx = UF_OBJ_HALF[3 * o + 0];
    real_t hy = UF_OBJ_HALF[3 * o + 1];
    real_t hz = UF_OBJ_HALF[3 * o + 2];
    real_t ex = r_abs(Rm[0]) * hx + r_abs(Rm[1]) * hy + r_abs(Rm[2]) * hz + margin;
    real_t ey = r_abs(Rm[3]) * hx + r_abs(Rm[4]) * hy + r_abs(Rm[5]) * hz + margin;
    real_t ez = r_abs(Rm[6]) * hx + r_abs(Rm[7]) * hy + r_abs(Rm[8]) * hz + margin;
    real_t lo0 = po[0] - ex, hi0 = po[0] + ex;
    real_t lo1 = po[1] - ey, hi1 = po[1] + ey;
    real_t lo2 = po[2] - ez, hi2 = po[2] + ez;
#if UF_CCD_ENABLED
    if (swept && UF_OBJ_INV_M[o] > R(0.0)) {
        real_t dx = h * ost.v[o * 3 + 0];
        real_t dy = h * ost.v[o * 3 + 1];
        real_t dz = h * ost.v[o * 3 + 2];
        if (dx < R(0.0)) lo0 += dx; else hi0 += dx;
        if (dy < R(0.0)) lo1 += dy; else hi1 += dy;
        if (dz < R(0.0)) lo2 += dz; else hi2 += dz;
    }
#endif
    ost.aabb_lo[o * 3 + 0] = lo0; ost.aabb_hi[o * 3 + 0] = hi0;
    ost.aabb_lo[o * 3 + 1] = lo1; ost.aabb_hi[o * 3 + 1] = hi1;
    ost.aabb_lo[o * 3 + 2] = lo2; ost.aabb_hi[o * 3 + 2] = hi2;
}

__device__ __forceinline__ void uf_obj_delassus_add(
    int obj_id, const real_t r_arm[3], const real_t d0[3], const real_t d1[3], const real_t d2[3],
    const UfObjState& ost, real_t W6[6]
) {
    real_t im = UF_OBJ_INV_M[obj_id];
    if (im <= R(0.0)) return;
    const real_t* Iw = ost.Iw + obj_id * 9;
    real_t c0[3], c1[3], c2[3], Ic0[3], Ic1[3], Ic2[3];
    cross3(r_arm, d0, c0);
    cross3(r_arm, d1, c1);
    cross3(r_arm, d2, c2);
    uf_mat3_mul_vec(Iw, c0, Ic0);
    uf_mat3_mul_vec(Iw, c1, Ic1);
    uf_mat3_mul_vec(Iw, c2, Ic2);
    W6[0] += im + dot3(c0, Ic0);
    W6[1] += dot3(c0, Ic1);
    W6[2] += dot3(c0, Ic2);
    W6[3] += im + dot3(c1, Ic1);
    W6[4] += dot3(c1, Ic2);
    W6[5] += im + dot3(c2, Ic2);
}

#if UF_CONDIM >= 4
__device__ __forceinline__ void uf_obj_ang_delassus_add(
    int obj_id, const real_t n[3], const real_t t1[3], const real_t t2[3],
    const UfObjState& ost, real_t Wang[4]
) {
    real_t im = UF_OBJ_INV_M[obj_id];
    if (im <= R(0.0)) return;
    const real_t* Iw = ost.Iw + obj_id * 9;
    real_t Iwn[3];
    uf_mat3_mul_vec(Iw, n, Iwn);
    Wang[0] += dot3(n, Iwn);
#if UF_CONDIM >= 6
    real_t Iwt1[3], Iwt2[3];
    uf_mat3_mul_vec(Iw, t1, Iwt1);
    uf_mat3_mul_vec(Iw, t2, Iwt2);
    Wang[1] += dot3(t1, Iwt1);
    Wang[2] += dot3(t1, Iwt2);
    Wang[3] += dot3(t2, Iwt2);
#endif
}

__device__ __forceinline__ void uf_obj_apply_ang_impulse(
    int obj_id, const real_t L_imp[3], real_t sgn, UfObjState& ost
) {
    real_t im = UF_OBJ_INV_M[obj_id];
    if (im <= R(0.0)) return;
    real_t Ls[3] = {sgn * L_imp[0], sgn * L_imp[1], sgn * L_imp[2]};
    real_t dw[3];
    uf_mat3_mul_vec(ost.Iw + obj_id * 9, Ls, dw);
    ost.w[obj_id * 3 + 0] += dw[0];
    ost.w[obj_id * 3 + 1] += dw[1];
    ost.w[obj_id * 3 + 2] += dw[2];
}
#endif

__device__ __forceinline__ void uf_obj_apply_impulse(
    int obj_id, const real_t r_arm[3], const real_t P[3], real_t sgn, UfObjState& ost
) {
    real_t im = UF_OBJ_INV_M[obj_id];
    if (im <= R(0.0)) return;
    real_t Ps[3] = {sgn * P[0], sgn * P[1], sgn * P[2]};
    ost.v[obj_id * 3 + 0] += im * Ps[0];
    ost.v[obj_id * 3 + 1] += im * Ps[1];
    ost.v[obj_id * 3 + 2] += im * Ps[2];
    real_t rxP[3], dw[3];
    cross3(r_arm, Ps, rxP);
    uf_mat3_mul_vec(ost.Iw + obj_id * 9, rxP, dw);
    ost.w[obj_id * 3 + 0] += dw[0];
    ost.w[obj_id * 3 + 1] += dw[1];
    ost.w[obj_id * 3 + 2] += dw[2];
}

#if UF_SPLIT_IMPULSE
__device__ __forceinline__ void uf_obj_apply_pseudo_impulse(
    int obj_id, const real_t r_arm[3], const real_t P[3], real_t sgn, UfObjState& ost
) {
    real_t im = UF_OBJ_INV_M[obj_id];
    if (im <= R(0.0)) return;
    real_t Ps[3] = {sgn * P[0], sgn * P[1], sgn * P[2]};
    ost.vp[obj_id * 3 + 0] += im * Ps[0];
    ost.vp[obj_id * 3 + 1] += im * Ps[1];
    ost.vp[obj_id * 3 + 2] += im * Ps[2];
    real_t rxP[3], dw[3];
    cross3(r_arm, Ps, rxP);
    uf_mat3_mul_vec(ost.Iw + obj_id * 9, rxP, dw);
    ost.wp[obj_id * 3 + 0] += dw[0];
    ost.wp[obj_id * 3 + 1] += dw[1];
    ost.wp[obj_id * 3 + 2] += dw[2];
}
#endif
#endif // UF_NOBJ_RAW > 0

__device__ __forceinline__ real_t uf_mat_mu(const real_t* mat_mu, int mid) {
    int m = mid < 0 ? 0 : (mid >= UF_NMATS ? UF_NMATS - 1 : mid);
    return mat_mu[m];
}

__device__ __noinline__ void uf_add_contact(
    UfWs w, int* nc, int* nrc,
    int ea_type, int ea_id, int eb_type, int eb_id, int foot_id, int pair_key,
    const real_t p[3], const real_t n_in[3], real_t pen,
    real_t mu, real_t tmu, real_t rmu, real_t rest,
    real_t h, real_t inv_h,
    const real_t* qd_pre, const real_t* qdc_free, const real_t* L_vals, const real_t* D_vec,
    UfObjState& ost
) {
    real_t n[3];
    unit3(n_in, n);
    if (!r_isfinite(p[0]) || !r_isfinite(p[1]) || !r_isfinite(p[2]) || !r_isfinite(pen) || !r_isfinite(n[0])) return;
    // Skip static-static
    if (ea_type == ENT_STATIC && eb_type == ENT_OBJ && UF_OBJ_INV_M[eb_id] <= R(0.0)) return;
    if (ea_type == ENT_OBJ && eb_type == ENT_OBJ && UF_OBJ_INV_M[ea_id] <= R(0.0) && UF_OBJ_INV_M[eb_id] <= R(0.0)) return;

    const bool has_robot = (ea_type == ENT_ROBOT) || (eb_type == ENT_ROBOT);
    int slot = *nc;
    int rslot = -1;

    if (slot >= UF_MAX_C) {
        real_t key_new = (foot_id >= 0 ? R(1e6) : R(0.0)) + ((ea_type == ENT_ROBOT && eb_type == ENT_OBJ) ? R(5e5) : R(0.0)) + pen;
        int worst = -1;
        real_t worst_key = key_new;
        for (int c = 0; c < UF_MAX_C; ++c) {
            int rs_c = (int)UWA(w, UCO(c, UC_RSLOT));
            if (has_robot && rs_c < 0 && (*nrc >= UF_MAX_RC)) continue;
            real_t kc = (UWA(w, UCO(c, UC_FOOT)) >= R(0.0) ? R(1e6) : R(0.0))
                      + (((int)UWA(w, UCO(c, UC_EA_TYPE)) == ENT_ROBOT && (int)UWA(w, UCO(c, UC_EB_TYPE)) == ENT_OBJ) ? R(5e5) : R(0.0))
                      + UWA(w, UCO(c, UC_PEN));
            if (kc < worst_key) { worst_key = kc; worst = c; }
        }
        if (worst < 0) return;
        slot = worst;
        int prev_rs = (int)UWA(w, UCO(slot, UC_RSLOT));
        if (has_robot) {
            if (prev_rs >= 0) rslot = prev_rs;
            else if (*nrc < UF_MAX_RC) { rslot = *nrc; *nrc = rslot + 1; }
            else return;
        }
    } else {
        if (has_robot) {
            if (*nrc >= UF_MAX_RC) {
                real_t key_new = (foot_id >= 0 ? R(1e6) : R(0.0)) + ((ea_type == ENT_ROBOT && eb_type == ENT_OBJ) ? R(5e5) : R(0.0)) + pen;
                int worst = -1;
                real_t worst_key = key_new;
                for (int c = 0; c < *nc; ++c) {
                    if ((int)UWA(w, UCO(c, UC_RSLOT)) < 0) continue;
                    real_t kc = (UWA(w, UCO(c, UC_FOOT)) >= R(0.0) ? R(1e6) : R(0.0))
                              + (((int)UWA(w, UCO(c, UC_EA_TYPE)) == ENT_ROBOT && (int)UWA(w, UCO(c, UC_EB_TYPE)) == ENT_OBJ) ? R(5e5) : R(0.0))
                              + UWA(w, UCO(c, UC_PEN));
                    if (kc < worst_key) { worst_key = kc; worst = c; }
                }
                if (worst < 0) return;
                slot = worst;
                rslot = (int)UWA(w, UCO(slot, UC_RSLOT));
            } else {
                rslot = *nrc;
                *nrc = rslot + 1;
                *nc = slot + 1;
            }
        } else {
            *nc = slot + 1;
        }
    }

    real_t t1[3], t2[3];
    uf_tangents(n, t1, t2);
    real_t W6[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t Wang[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t vn_pre = R(0.0);
    real_t vn_free = R(0.0);

#if UF_NV_RAW > 0
    if (has_robot && rslot >= 0) {
        int r0 = UF_MEQ + UF_CONDIM * rslot;
        const bool single_rob = (ea_type == ENT_ROBOT) != (eb_type == ENT_ROBOT);
        const int rob_b = (eb_type == ENT_ROBOT) ? eb_id : ea_id;
        if (single_rob) {
            for (int dr = 0; dr < UF_CONDIM; ++dr) uf_zero_row_sparse(w, r0 + dr, rob_b);
        } else {
            for (int dr = 0; dr < UF_CONDIM; ++dr) uf_zero_row(w, r0 + dr);
        }
        if (eb_type == ENT_ROBOT) {
            uf_point_row(w, eb_id, p, n, R(1.0), r0 + 0);
            uf_point_row(w, eb_id, p, t1, R(1.0), r0 + 1);
            uf_point_row(w, eb_id, p, t2, R(1.0), r0 + 2);
#if UF_CONDIM >= 4
            uf_ang_row(w, eb_id, n, R(1.0), r0 + 3);
#endif
#if UF_CONDIM >= 6
            uf_ang_row(w, eb_id, t1, R(1.0), r0 + 4);
            uf_ang_row(w, eb_id, t2, R(1.0), r0 + 5);
#endif
        }
        if (ea_type == ENT_ROBOT) {
            uf_point_row(w, ea_id, p, n, R(-1.0), r0 + 0);
            uf_point_row(w, ea_id, p, t1, R(-1.0), r0 + 1);
            uf_point_row(w, ea_id, p, t2, R(-1.0), r0 + 2);
#if UF_CONDIM >= 4
            uf_ang_row(w, ea_id, n, R(-1.0), r0 + 3);
#endif
#if UF_CONDIM >= 6
            uf_ang_row(w, ea_id, t1, R(-1.0), r0 + 4);
            uf_ang_row(w, ea_id, t2, R(-1.0), r0 + 5);
#endif
        }
        if (single_rob) {
            for (int dr = 0; dr < UF_CONDIM; ++dr) uf_make_z_sparse(w, r0 + dr, rob_b, L_vals, D_vec);
            const int as = UF_BODY_ANC_START[rob_b];
            const int an = UF_BODY_ANC_CNT[rob_b];
            for (int m = 0; m < an; ++m) {
                uf_accum_contact_delassus_col(
                    w, r0, UF_BODY_ANC_DOFS[as + m], qd_pre, qdc_free, W6, Wang, vn_pre, vn_free
                );
            }
        } else {
            for (int dr = 0; dr < UF_CONDIM; ++dr) uf_make_z(w, r0 + dr, L_vals, D_vec);
            for (int k = 0; k < UF_NV_RAW; ++k) {
                uf_accum_contact_delassus_col(w, r0, k, qd_pre, qdc_free, W6, Wang, vn_pre, vn_free);
            }
        }
    }
#endif

    real_t rA[3] = {R(0.0), R(0.0), R(0.0)};
    real_t rB[3] = {R(0.0), R(0.0), R(0.0)};
    real_t plocB[3] = {p[0], p[1], p[2]};
#if UF_NB_RAW > 0
    if (eb_type == ENT_ROBOT) {
        real_t Rb[9], pb[3];
        uf_ld(w, UKO(eb_id, UK_R), 9, Rb);
        uf_ld(w, UKO(eb_id, UK_P), 3, pb);
        real_t dp[3] = {p[0] - pb[0], p[1] - pb[1], p[2] - pb[2]};
        uf_mat3T_mul_vec(Rb, dp, plocB);
    }
#endif
#if UF_NOBJ_RAW > 0
    if (eb_type == ENT_OBJ) {
        ost.had_con[eb_id] = 1;
        rB[0] = p[0] - ost.p[eb_id * 3 + 0];
        rB[1] = p[1] - ost.p[eb_id * 3 + 1];
        rB[2] = p[2] - ost.p[eb_id * 3 + 2];
        uf_mat3T_mul_vec(ost.R + eb_id * 9, rB, plocB);
        uf_obj_delassus_add(eb_id, rB, n, t1, t2, ost, W6);
#if UF_CONDIM >= 4
        uf_obj_ang_delassus_add(eb_id, n, t1, t2, ost, Wang);
#endif
        real_t wxr_p[3], wxr_f[3];
        cross3(ost.w_pre + eb_id * 3, rB, wxr_p);
        cross3(ost.w     + eb_id * 3, rB, wxr_f);
        real_t vbp[3] = {ost.v_pre[eb_id*3+0] + wxr_p[0], ost.v_pre[eb_id*3+1] + wxr_p[1], ost.v_pre[eb_id*3+2] + wxr_p[2]};
        real_t vbf[3] = {ost.v[eb_id*3+0]     + wxr_f[0], ost.v[eb_id*3+1]     + wxr_f[1], ost.v[eb_id*3+2]     + wxr_f[2]};
        vn_pre  += dot3(vbp, n);
        vn_free += dot3(vbf, n);
    }
    if (ea_type == ENT_OBJ) {
        ost.had_con[ea_id] = 1;
        rA[0] = p[0] - ost.p[ea_id * 3 + 0];
        rA[1] = p[1] - ost.p[ea_id * 3 + 1];
        rA[2] = p[2] - ost.p[ea_id * 3 + 2];
        uf_obj_delassus_add(ea_id, rA, n, t1, t2, ost, W6);
#if UF_CONDIM >= 4
        uf_obj_ang_delassus_add(ea_id, n, t1, t2, ost, Wang);
#endif
        real_t wxr_p[3], wxr_f[3];
        cross3(ost.w_pre + ea_id * 3, rA, wxr_p);
        cross3(ost.w     + ea_id * 3, rA, wxr_f);
        real_t vap[3] = {ost.v_pre[ea_id*3+0] + wxr_p[0], ost.v_pre[ea_id*3+1] + wxr_p[1], ost.v_pre[ea_id*3+2] + wxr_p[2]};
        real_t vaf[3] = {ost.v[ea_id*3+0]     + wxr_f[0], ost.v[ea_id*3+1]     + wxr_f[1], ost.v[ea_id*3+2]     + wxr_f[2]};
        vn_pre  -= dot3(vap, n);
        vn_free -= dot3(vaf, n);
    }
#endif

    real_t vn_imp = vn_pre;
    if (pen < R(0.0) && vn_free < R(-1e-6)) {
        real_t alpha = r_clamp((-pen) / (-vn_free * h), R(0.0), R(1.0));
        vn_imp = vn_pre + alpha * (vn_free - vn_pre);
    }
    real_t v_rest = (rest > R(0.0) && vn_imp < R(-0.15) && (pen >= R(0.0) || pen >= vn_free * h))
                    ? (-rest * vn_imp) : R(0.0);
    real_t r_reg = UF_CFM;
#if UF_USE_SOLREF
    real_t bias;
    if (pen >= R(0.0)) {
        real_t d_min = UF_SOLIMP_DMIN, d_max = UF_SOLIMP_DMAX;
        real_t x_imp = (UF_SOLIMP_WIDTH > R(1e-9)) ? r_clamp(pen / UF_SOLIMP_WIDTH, R(0.0), R(1.0)) : R(1.0);
        real_t p_imp = UF_SOLIMP_POW;
        real_t m_imp = r_clamp(UF_SOLIMP_MID, R(1e-4), R(1.0) - R(1e-4));
        real_t y_imp;
        if (r_abs(p_imp - R(1.0)) < R(1e-6)) {
            y_imp = x_imp;
        } else if (x_imp <= m_imp) {
            y_imp = r_pow(x_imp, p_imp) / r_max(r_pow(m_imp, p_imp - R(1.0)), R(1e-12));
        } else {
            y_imp = R(1.0) - r_pow(R(1.0) - x_imp, p_imp) / r_max(r_pow(R(1.0) - m_imp, p_imp - R(1.0)), R(1e-12));
        }
        real_t d_val = r_clamp(d_min + y_imp * (d_max - d_min), R(1e-4), R(1.0) - R(1e-4));
        real_t k_imp = R(0.0), b_imp = R(0.0);
        if (UF_SOLREF_0 > R(0.0) && UF_SOLREF_1 > R(0.0)) {
            b_imp = R(2.0) / (d_max * UF_SOLREF_0);
            k_imp = R(1.0) / (d_max * d_max * UF_SOLREF_0 * UF_SOLREF_0 * UF_SOLREF_1 * UF_SOLREF_1);
        } else {
            k_imp = (UF_SOLREF_0 < R(0.0)) ? (-UF_SOLREF_0 / (d_max * d_max)) : R(0.0);
            b_imp = (UF_SOLREF_1 < R(0.0)) ? (-UF_SOLREF_1 / d_max) : R(0.0);
        }
        r_reg = ((R(1.0) - d_val) / d_val) * r_max(W6[0], R(1e-9)) + UF_CFM;
#if UF_SPLIT_IMPULSE && !UF_USE_SOLREF
        bias = v_rest;
#else
        real_t v_sd = (vn_pre + h * k_imp * pen) / (R(1.0) + h * b_imp + h * h * k_imp);
        bias = r_min(v_sd, UF_MAX_BAUM);
        if (v_rest > R(0.0)) bias = r_max(bias, v_rest);
#endif
    } else {
        bias = (v_rest > R(0.0)) ? v_rest : (pen * inv_h);
    }
#elif UF_SPLIT_IMPULSE
    real_t bias = (pen >= R(0.0)) ? v_rest : ((v_rest > R(0.0)) ? v_rest : (pen * inv_h));
#else
    real_t bias = (pen > R(0.0))
                  ? r_max(r_min(UF_ERP * pen * inv_h, UF_MAX_BAUM), v_rest)
                  : ((v_rest > R(0.0)) ? v_rest : (pen * inv_h));
#endif

    UWA(w, UCO(slot, UC_EA_TYPE)) = (real_t)ea_type;
    UWA(w, UCO(slot, UC_EA_ID))   = (real_t)ea_id;
    UWA(w, UCO(slot, UC_EB_TYPE)) = (real_t)eb_type;
    UWA(w, UCO(slot, UC_EB_ID))   = (real_t)eb_id;
    UWA(w, UCO(slot, UC_RSLOT))   = (real_t)rslot;
    UWA(w, UCO(slot, UC_FOOT))    = (real_t)foot_id;
    for (int k = 0; k < 3; ++k) {
        UWA(w, UCO(slot, UC_P     + k)) = p[k];
        UWA(w, UCO(slot, UC_N     + k)) = n[k];
        UWA(w, UCO(slot, UC_T1    + k)) = t1[k];
        UWA(w, UCO(slot, UC_T2    + k)) = t2[k];
        UWA(w, UCO(slot, UC_RA    + k)) = rA[k];
        UWA(w, UCO(slot, UC_RB    + k)) = rB[k];
        UWA(w, UCO(slot, UC_PLOCB + k)) = plocB[k];
    }
    for (int k = 0; k < 6; ++k) UWA(w, UCO(slot, UC_W + k)) = W6[k];
    UWA(w, UCO(slot, UC_PEN))  = pen;
    UWA(w, UCO(slot, UC_MU))   = mu;
    UWA(w, UCO(slot, UC_BIAS)) = bias;
    UWA(w, UCO(slot, UC_LAM + 0)) = R(0.0);
    UWA(w, UCO(slot, UC_LAM + 1)) = R(0.0);
    UWA(w, UCO(slot, UC_LAM + 2)) = R(0.0);
    UWA(w, UCO(slot, UC_KEY))  = (real_t)pair_key;
    UWA(w, UCO(slot, UC_TMU))  = tmu;
    UWA(w, UCO(slot, UC_RMU))  = rmu;
    for (int k = 0; k < 4; ++k) UWA(w, UCO(slot, UC_WANG + k)) = Wang[k];
    UWA(w, UCO(slot, UC_LAMANG + 0)) = R(0.0);
    UWA(w, UCO(slot, UC_LAMANG + 1)) = R(0.0);
    UWA(w, UCO(slot, UC_LAMANG + 2)) = R(0.0);
    UWA(w, UCO(slot, UC_LAMP)) = R(0.0);
    UWA(w, UCO(slot, UC_R))    = r_reg;
}

// ===========================================================================
// CompoundShape Exact Child-by-Child ComposableSDFWorld Evaluator
// ===========================================================================
#if UF_HAS_SDF && UF_NOBJ_RAW > 0
__device__ __noinline__ void uf_compound_sdf_eval(
    const Shape& SB, const Pose& TB, const HullTabs& H,
    const real_t* sdf_buf, real_t margin, CandBuf& C, int& mat_hit
) {
    if (H.si == nullptr || H.sf == nullptr || H.comp_sid == nullptr || H.comp_xf == nullptr) return;
    for (int ic = 0; ic < SB.aux; ++ic) {
        const int cid = SB.hull + ic;
        const Pose Tc = comp_child_pose(TB, H, cid);
        const real_t brad_c = (real_t)H.comp_xf[cid * 16 + 3];
        SdfHit hcc = sdf_world_query((real_t)Tc.p.x, (real_t)Tc.p.y, (real_t)Tc.p.z, sdf_buf);
        if (hcc.phi > brad_c + margin) continue;
        const Shape Sc = load_shape(H.si, H.sf, H.comp_sid[cid]);
        if (Sc.type == SH_SPHERE) {
            const real_t rs = (real_t)Sc.r;
            const real_t pen = rs - hcc.phi;
            if (pen >= -margin) {
                mat_hit = hcc.mat_id;
                const real_t off_s = rs - R(0.5) * pen;
                cand_push_compound(
                    C,
                    mk3((float)((real_t)Tc.p.x - off_s * hcc.normal[0]),
                        (float)((real_t)Tc.p.y - off_s * hcc.normal[1]),
                        (float)((real_t)Tc.p.z - off_s * hcc.normal[2])),
                    mk3((float)hcc.normal[0], (float)hcc.normal[1], (float)hcc.normal[2]),
                    (float)pen
                );
            }
        } else if (Sc.type == SH_CAPSULE) {
            const V3 ax = col_m3(Tc.R, 2);
            const real_t rs = (real_t)Sc.r;
            for (int ep = 0; ep < 2; ++ep) {
                const V3 xw = mad3(Tc.p, ax, (ep == 0) ? -Sc.hz : Sc.hz);
                SdfHit hs = sdf_world_query((real_t)xw.x, (real_t)xw.y, (real_t)xw.z, sdf_buf);
                const real_t pen = rs - hs.phi;
                if (pen >= -margin) {
                    mat_hit = hs.mat_id;
                    const real_t off_s = rs - R(0.5) * pen;
                    cand_push_compound(
                        C,
                        mk3((float)((real_t)xw.x - off_s * hs.normal[0]),
                            (float)((real_t)xw.y - off_s * hs.normal[1]),
                            (float)((real_t)xw.z - off_s * hs.normal[2])),
                        mk3((float)hs.normal[0], (float)hs.normal[1], (float)hs.normal[2]),
                        (float)pen
                    );
                }
            }
        } else {
            const int nv = shape_nverts(Sc, H);
            for (int vi = 0; vi < nv; ++vi) {
                const V3 xw = xf_pt(Tc, shape_vert_local(Sc, H, vi));
                SdfHit hs = sdf_world_query((real_t)xw.x, (real_t)xw.y, (real_t)xw.z, sdf_buf);
                const real_t pen = -hs.phi;
                if (pen >= -margin) {
                    mat_hit = hs.mat_id;
                    const real_t off_s = -R(0.5) * pen;
                    cand_push_compound(
                        C,
                        mk3((float)((real_t)xw.x - off_s * hs.normal[0]),
                            (float)((real_t)xw.y - off_s * hs.normal[1]),
                            (float)((real_t)xw.z - off_s * hs.normal[2])),
                        mk3((float)hs.normal[0], (float)hs.normal[1], (float)hs.normal[2]),
                        (float)pen
                    );
                }
            }
        }
    }
}
#endif

// ===========================================================================
// Unified Contact Detection (SDF + BVH + Self-Collision + Robot-Obj + Obj-Obj + SAP + CCD)
// ===========================================================================
__device__ __noinline__ void uf_detect_all_contacts(
    UfWs w, int* nc, int* nrc, real_t h, real_t inv_h,
    const real_t* qd_pre, const real_t* qdc_free, const real_t* L_vals, const real_t* D_vec,
    UfObjState& ost,
    const real_t* sdf_buf, const real_t* mat_mu,
    const int* si, const float* sf, const HullTabs& H,
    const UfBvhCtx& bvh
) {
    *nc = 0;
    *nrc = 0;
    const real_t margin = UF_SPEC_MARGIN;
    const float margin_f = (float)UF_SPEC_MARGIN;

#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) ost.had_con[o] = 0;
#endif

    // 1. Robot links vs ComposableSDFWorld
#if UF_HAS_SDF && UF_NRCOL > 0
    for (int cid = 0; cid < UF_NRCOL; ++cid) {
        int b = UF_RCOL_BODY[cid];
        int fi = UF_RCOL_FOOT[cid];
        int kind = UF_RCOL_KIND[cid];
        real_t mu0 = UF_RCOL_MU[cid];
        real_t tmu = r_sqrt(UF_RCOL_TMU[cid] * UF_ENV_TMU);
        real_t rmu = r_sqrt(UF_RCOL_RMU[cid] * UF_ENV_RMU);
        real_t rest = UF_RCOL_REST[cid];
        int pkey = uf_pack_key(ENT_STATIC, -1, ENT_ROBOT, b, 0);
        real_t Rb[9], pb[3];
        uf_ld(w, UKO(b, UK_R), 9, Rb);
        uf_ld(w, UKO(b, UK_P), 3, pb);
        if (kind == 0) {
            real_t la[3] = {UF_RCOL_PA[3*cid], UF_RCOL_PA[3*cid+1], UF_RCOL_PA[3*cid+2]};
            real_t t3[3];
            uf_mat3_mul_vec(Rb, la, t3);
            real_t pw[3] = {pb[0] + t3[0], pb[1] + t3[1], pb[2] + t3[2]};
            real_t rc = UF_RCOL_RAD[cid];
            SdfHit hh = sdf_world_query(pw[0], pw[1], pw[2], sdf_buf);
            real_t gap = hh.phi - rc;
            if (gap < margin) {
                real_t pc[3] = {pw[0] - rc * hh.normal[0], pw[1] - rc * hh.normal[1], pw[2] - rc * hh.normal[2]};
                uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_ROBOT, b, fi, pkey, pc, hh.normal, -gap,
                               mu0 * uf_mat_mu(mat_mu, hh.mat_id), tmu, rmu, rest,
                               h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
            }
        } else if (kind == 1) {
            real_t la[3] = {UF_RCOL_PA[3*cid], UF_RCOL_PA[3*cid+1], UF_RCOL_PA[3*cid+2]};
            real_t lb[3] = {UF_RCOL_PB[3*cid], UF_RCOL_PB[3*cid+1], UF_RCOL_PB[3*cid+2]};
            real_t t3[3];
            uf_mat3_mul_vec(Rb, la, t3);
            real_t pa_w[3] = {pb[0] + t3[0], pb[1] + t3[1], pb[2] + t3[2]};
            uf_mat3_mul_vec(Rb, lb, t3);
            real_t pb_w[3] = {pb[0] + t3[0], pb[1] + t3[1], pb[2] + t3[2]};
            real_t mid[3] = {R(0.5)*(pa_w[0]+pb_w[0]), R(0.5)*(pa_w[1]+pb_w[1]), R(0.5)*(pa_w[2]+pb_w[2])};
            real_t rc = UF_RCOL_RAD[cid];
            real_t seg = UF_RCOL_LEN[cid];
            SdfHit hm = sdf_world_query(mid[0], mid[1], mid[2], sdf_buf);
            if (hm.phi > rc + R(0.55) * seg + margin) continue;
            SdfHit ha = sdf_world_query(pa_w[0], pa_w[1], pa_w[2], sdf_buf);
            SdfHit hb = sdf_world_query(pb_w[0], pb_w[1], pb_w[2], sdf_buf);
            if (ha.phi - rc < margin) {
                real_t pc[3] = {pa_w[0] - rc * ha.normal[0], pa_w[1] - rc * ha.normal[1], pa_w[2] - rc * ha.normal[2]};
                uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_ROBOT, b, fi, pkey, pc, ha.normal, rc - ha.phi,
                               mu0 * uf_mat_mu(mat_mu, ha.mat_id), tmu, rmu, rest,
                               h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
            }
            if (hb.phi - rc < margin) {
                real_t pc[3] = {pb_w[0] - rc * hb.normal[0], pb_w[1] - rc * hb.normal[1], pb_w[2] - rc * hb.normal[2]};
                uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_ROBOT, b, fi, pkey, pc, hb.normal, rc - hb.phi,
                               mu0 * uf_mat_mu(mat_mu, hb.mat_id), tmu, rmu, rest,
                               h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
            }
            real_t p25[3] = {R(0.75)*pa_w[0]+R(0.25)*pb_w[0], R(0.75)*pa_w[1]+R(0.25)*pb_w[1], R(0.75)*pa_w[2]+R(0.25)*pb_w[2]};
            real_t p75[3] = {R(0.25)*pa_w[0]+R(0.75)*pb_w[0], R(0.25)*pa_w[1]+R(0.75)*pb_w[1], R(0.25)*pa_w[2]+R(0.75)*pb_w[2]};
            SdfHit h25 = sdf_world_query(p25[0], p25[1], p25[2], sdf_buf);
            SdfHit h75 = sdf_world_query(p75[0], p75[1], p75[2], sdf_buf);
            real_t u_s[5] = {R(0.0), R(0.25), R(0.5), R(0.75), R(1.0)};
            real_t p_s[5] = {ha.phi, h25.phi, hm.phi, h75.phi, hb.phi};
            int i_min = 2;
            for (int k = 0; k < 5; ++k) { if (p_s[k] < p_s[i_min]) i_min = k; }
            int i_int = (h25.phi < hm.phi && h25.phi <= h75.phi) ? 1 : ((h75.phi < hm.phi && h75.phi < h25.phi) ? 3 : 2);
            SdfHit best = (i_int == 1) ? h25 : ((i_int == 3) ? h75 : hm);
            real_t best_u = u_s[i_int];
            real_t best_pt[3] = {
                (R(1.0) - best_u) * pa_w[0] + best_u * pb_w[0],
                (R(1.0) - best_u) * pa_w[1] + best_u * pb_w[1],
                (R(1.0) - best_u) * pa_w[2] + best_u * pb_w[2]
            };

            bool is_affine = (dot3(ha.normal, hb.normal) > R(0.9999))
                          && (dot3(h25.normal, ha.normal) > R(0.9999))
                          && (dot3(hm.normal, ha.normal) > R(0.9999))
                          && (dot3(h75.normal, ha.normal) > R(0.9999))
                          && (r_abs(hm.phi - R(0.5)*(ha.phi + hb.phi)) < R(1e-6))
                          && (r_abs(h25.phi - R(0.75)*ha.phi - R(0.25)*hb.phi) < R(1e-6))
                          && (r_abs(h75.phi - R(0.25)*ha.phi - R(0.75)*hb.phi) < R(1e-6));
            if (!is_affine) {
                const real_t phi_g = R(0.6180339887498949);
                real_t u_lo = (i_min == 0) ? R(0.0) : u_s[i_min - 1];
                real_t u_hi = (i_min == 4) ? R(1.0) : u_s[i_min + 1];
                if (i_min >= 1 && i_min <= 3) {
                    real_t u_mid = u_s[i_min];
                    real_t f_mid = p_s[i_min];
                    real_t c0 = u_hi - phi_g * (u_hi - u_lo);
                    real_t d0 = u_lo + phi_g * (u_hi - u_lo);
                    real_t pc0[3] = {(R(1.0)-c0)*pa_w[0]+c0*pb_w[0], (R(1.0)-c0)*pa_w[1]+c0*pb_w[1], (R(1.0)-c0)*pa_w[2]+c0*pb_w[2]};
                    real_t pd0[3] = {(R(1.0)-d0)*pa_w[0]+d0*pb_w[0], (R(1.0)-d0)*pa_w[1]+d0*pb_w[1], (R(1.0)-d0)*pa_w[2]+d0*pb_w[2]};
                    SdfHit hc0 = sdf_world_query(pc0[0], pc0[1], pc0[2], sdf_buf);
                    SdfHit hd0 = sdf_world_query(pd0[0], pd0[1], pd0[2], sdf_buf);
                    if (hc0.phi < best.phi) { best = hc0; best_u = c0; best_pt[0] = pc0[0]; best_pt[1] = pc0[1]; best_pt[2] = pc0[2]; }
                    if (hd0.phi < best.phi) { best = hd0; best_u = d0; best_pt[0] = pd0[0]; best_pt[1] = pd0[1]; best_pt[2] = pd0[2]; }
                    if (hc0.phi < f_mid && hc0.phi <= hd0.phi) { u_hi = u_mid; }
                    else if (hd0.phi < f_mid && hd0.phi < hc0.phi) { u_lo = u_mid; }
                    else { u_lo = c0; u_hi = d0; }
                }
                real_t c = u_hi - phi_g * (u_hi - u_lo);
                real_t d = u_lo + phi_g * (u_hi - u_lo);
                real_t pc_gs[3] = {(R(1.0)-c)*pa_w[0]+c*pb_w[0], (R(1.0)-c)*pa_w[1]+c*pb_w[1], (R(1.0)-c)*pa_w[2]+c*pb_w[2]};
                real_t pd_gs[3] = {(R(1.0)-d)*pa_w[0]+d*pb_w[0], (R(1.0)-d)*pa_w[1]+d*pb_w[1], (R(1.0)-d)*pa_w[2]+d*pb_w[2]};
                SdfHit hc = sdf_world_query(pc_gs[0], pc_gs[1], pc_gs[2], sdf_buf);
                SdfHit hd = sdf_world_query(pd_gs[0], pd_gs[1], pd_gs[2], sdf_buf);
                if (hc.phi < best.phi) { best = hc; best_u = c; best_pt[0] = pc_gs[0]; best_pt[1] = pc_gs[1]; best_pt[2] = pc_gs[2]; }
                if (hd.phi < best.phi) { best = hd; best_u = d; best_pt[0] = pd_gs[0]; best_pt[1] = pd_gs[1]; best_pt[2] = pd_gs[2]; }
                for (int gi = 0; gi < 4; ++gi) {
                    if (hc.phi < hd.phi) {
                        u_hi = d; d = c; hd = hc;
                        c = u_hi - phi_g * (u_hi - u_lo);
                        real_t pt[3] = {(R(1.0)-c)*pa_w[0]+c*pb_w[0], (R(1.0)-c)*pa_w[1]+c*pb_w[1], (R(1.0)-c)*pa_w[2]+c*pb_w[2]};
                        hc = sdf_world_query(pt[0], pt[1], pt[2], sdf_buf);
                        if (hc.phi < best.phi) { best = hc; best_u = c; best_pt[0] = pt[0]; best_pt[1] = pt[1]; best_pt[2] = pt[2]; }
                    } else {
                        u_lo = c; c = d; hc = hd;
                        d = u_lo + phi_g * (u_hi - u_lo);
                        real_t pt[3] = {(R(1.0)-d)*pa_w[0]+d*pb_w[0], (R(1.0)-d)*pa_w[1]+d*pb_w[1], (R(1.0)-d)*pa_w[2]+d*pb_w[2]};
                        hd = sdf_world_query(pt[0], pt[1], pt[2], sdf_buf);
                        if (hd.phi < best.phi) { best = hd; best_u = d; best_pt[0] = pt[0]; best_pt[1] = pt[1]; best_pt[2] = pt[2]; }
                    }
                }
            }
            if (best.phi - rc < margin && best_u > R(1e-3) && best_u < R(1.0) - R(1e-3)) {
                real_t end_min = r_min(ha.phi, hb.phi);
                real_t nda = dot3(best.normal, ha.normal);
                real_t ndb = dot3(best.normal, hb.normal);
                if ((best.phi < end_min - R(1e-4)) || (nda < R(0.995) && ndb < R(0.995))) {
                    real_t pc[3] = {best_pt[0] - rc*best.normal[0], best_pt[1] - rc*best.normal[1], best_pt[2] - rc*best.normal[2]};
                    uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_ROBOT, b, fi, pkey, pc, best.normal, rc - best.phi,
                                   mu0 * uf_mat_mu(mat_mu, best.mat_id), tmu, rmu, rest,
                                   h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                }
            }
        }
#if UF_HAS_BOX_RCOL
        else {
            real_t lp[3] = {UF_RCOL_LPOS[3*cid], UF_RCOL_LPOS[3*cid+1], UF_RCOL_LPOS[3*cid+2]};
            real_t Rl[9];
            for (int k = 0; k < 9; ++k) Rl[k] = UF_RCOL_LR[9*cid + k];
            real_t off[3], Rw[9];
            uf_mat3_mul_vec(Rb, lp, off);
            real_t cw[3] = {pb[0] + off[0], pb[1] + off[1], pb[2] + off[2]};
            SdfHit hc = sdf_world_query(cw[0], cw[1], cw[2], sdf_buf);
            if (hc.phi > UF_RCOL_BRAD[cid] + margin) continue;
            uf_mat3_mul(Rb, Rl, Rw);
            real_t hx = UF_RCOL_BHALF[3*cid], hy = UF_RCOL_BHALF[3*cid+1], hz = UF_RCOL_BHALF[3*cid+2];
            CandBuf C; C.cnt = 0;
            int mat_first = hc.mat_id;
            for (int ci = 0; ci < 8; ++ci) {
                real_t loc[3] = {(ci & 1) ? hx : -hx, (ci & 2) ? hy : -hy, (ci & 4) ? hz : -hz};
                real_t rw[3];
                uf_mat3_mul_vec(Rw, loc, rw);
                real_t vw[3] = {cw[0] + rw[0], cw[1] + rw[1], cw[2] + rw[2]};
                SdfHit hv = sdf_world_query(vw[0], vw[1], vw[2], sdf_buf);
                if (hv.phi < margin) {
                    mat_first = hv.mat_id;
                    cand_push(C, mk3((float)vw[0], (float)vw[1], (float)vw[2]),
                              mk3((float)hv.normal[0], (float)hv.normal[1], (float)hv.normal[2]),
                              (float)(-hv.phi), 1);
                }
            }
            if (C.cnt > 0) {
                Manifold M;
                cand_finalize(C, M);
                real_t mue = mu0 * uf_mat_mu(mat_mu, mat_first);
                for (int k = 0; k < M.count; ++k) {
                    real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
                    real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                    uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_ROBOT, b, fi, pkey, pc, nm, (real_t)M.pen[k],
                                   mue, tmu, rmu, rest, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                }
            }
        }
#endif
    }
#endif

    // 2. Robot links vs GpuTriangleBVH meshes
#if UF_NBVH > 0 && UF_NRCOL > 0
    for (int cid = 0; cid < UF_NRCOL; ++cid) {
        int b = UF_RCOL_BODY[cid];
        int fi = UF_RCOL_FOOT[cid];
        real_t Rb[9], pb[3];
        uf_ld(w, UKO(b, UK_R), 9, Rb);
        uf_ld(w, UKO(b, UK_P), 3, pb);
        real_t lp[3] = {UF_RCOL_LPOS[3*cid], UF_RCOL_LPOS[3*cid+1], UF_RCOL_LPOS[3*cid+2]};
        real_t Rl[9];
        for (int k = 0; k < 9; ++k) Rl[k] = UF_RCOL_LR[9*cid + k];
        Pose T = uf_col_world_pose(Rb, pb, Rl, lp);
        float brad = (float)UF_RCOL_BRAD[cid] + margin_f;
        Shape SA = load_shape(si, sf, UF_RCOL_SHID[cid]);
        real_t mu0 = UF_RCOL_MU[cid];
        real_t tmu = r_sqrt(UF_RCOL_TMU[cid] * UF_ENV_TMU);
        real_t rmu = r_sqrt(UF_RCOL_RMU[cid] * UF_ENV_RMU);
        real_t rest0 = UF_RCOL_REST[cid];
        for (int m = 0; m < UF_NBVH; ++m) {
            const float* bb = bvh.aabb + m * 6;
            if (T.p.x + brad < bb[0] || T.p.x - brad > bb[3] ||
                T.p.y + brad < bb[1] || T.p.y - brad > bb[4] ||
                T.p.z + brad < bb[2] || T.p.z - brad > bb[5]) continue;
            Manifold M;
            mesh_collide_shape(SA, H, T, (const int4*)bvh.nodes[m], (const int4*)bvh.tris[m], margin_f, M);
            if (M.count <= 0) continue;
            real_t mue = r_sqrt(mu0 * (real_t)bvh.mu[m]);
            real_t rste = r_max(rest0, (real_t)bvh.rest[m]);
            int pkey = uf_pack_key(ENT_STATIC, -1, ENT_ROBOT, b, 1 + (m & 1));
            for (int k = 0; k < M.count; ++k) {
                real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
                real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_ROBOT, b, fi, pkey, pc, nm, (real_t)M.pen[k],
                               mue, tmu, rmu, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
            }
        }
    }
#endif

    // 3. Robot Self-Collision Pairs
#if UF_NSELF > 0
    for (int sp = 0; sp < UF_NSELF; ++sp) {
        int ca = UF_SELF_A[sp];
        int cb = UF_SELF_B[sp];
        int ba = UF_RCOL_BODY[ca];
        int bb = UF_RCOL_BODY[cb];
        real_t Rba[9], pba[3], Rbb[9], pbb[3];
        uf_ld(w, UKO(ba, UK_R), 9, Rba); uf_ld(w, UKO(ba, UK_P), 3, pba);
        uf_ld(w, UKO(bb, UK_R), 9, Rbb); uf_ld(w, UKO(bb, UK_P), 3, pbb);
        real_t lpa[3] = {UF_RCOL_LPOS[3*ca], UF_RCOL_LPOS[3*ca+1], UF_RCOL_LPOS[3*ca+2]};
        real_t lpb[3] = {UF_RCOL_LPOS[3*cb], UF_RCOL_LPOS[3*cb+1], UF_RCOL_LPOS[3*cb+2]};
        real_t Rla[9], Rlb[9];
        for (int k = 0; k < 9; ++k) { Rla[k] = UF_RCOL_LR[9*ca + k]; Rlb[k] = UF_RCOL_LR[9*cb + k]; }
        Pose TA = uf_col_world_pose(Rba, pba, Rla, lpa);
        Pose TB = uf_col_world_pose(Rbb, pbb, Rlb, lpb);
        float rsum = (float)(UF_RCOL_BRAD[ca] + UF_RCOL_BRAD[cb]) + margin_f;
        if (len2_3(sub3(TB.p, TA.p)) > rsum * rsum) continue;
        Shape SA = load_shape(si, sf, UF_RCOL_SHID[ca]);
        Shape SB = load_shape(si, sf, UF_RCOL_SHID[cb]);
        Manifold M;
        collide_shape(SA, TA, SB, TB, H, margin_f, 0, M);
        if (M.count <= 0) continue;
        real_t mue = r_sqrt(UF_RCOL_MU[ca] * UF_RCOL_MU[cb]);
        real_t tmu = r_sqrt(UF_RCOL_TMU[ca] * UF_RCOL_TMU[cb]);
        real_t rmu = r_sqrt(UF_RCOL_RMU[ca] * UF_RCOL_RMU[cb]);
        real_t rste = r_max(UF_RCOL_REST[ca], UF_RCOL_REST[cb]);
        int pkey = uf_pack_key(ENT_ROBOT, ba, ENT_ROBOT, bb, 2);
        for (int k = 0; k < M.count; ++k) {
            real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
            real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
            uf_add_contact(w, nc, nrc, ENT_ROBOT, ba, ENT_ROBOT, bb, -1, pkey, pc, nm, (real_t)M.pen[k],
                           mue, tmu, rmu, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
        }
    }
#endif

    // 4. Robot Colliders vs Dynamic/Static Free Rigid Objects (AABB culled + Exact Coupled Delassus!)
#if UF_NRCOL > 0 && UF_NOBJ_RAW > 0
    for (int cid = 0; cid < UF_NRCOL; ++cid) {
        int b = UF_RCOL_BODY[cid];
        real_t Rb[9], pb[3];
        uf_ld(w, UKO(b, UK_R), 9, Rb);
        uf_ld(w, UKO(b, UK_P), 3, pb);
        real_t lp[3] = {UF_RCOL_LPOS[3*cid], UF_RCOL_LPOS[3*cid+1], UF_RCOL_LPOS[3*cid+2]};
        real_t Rl[9];
        for (int k = 0; k < 9; ++k) Rl[k] = UF_RCOL_LR[9*cid + k];
        Pose TA = uf_col_world_pose(Rb, pb, Rl, lp);
        real_t rad_a = UF_RCOL_BRAD[cid] + margin;
        real_t rlo[3] = {(real_t)TA.p.x - rad_a, (real_t)TA.p.y - rad_a, (real_t)TA.p.z - rad_a};
        real_t rhi[3] = {(real_t)TA.p.x + rad_a, (real_t)TA.p.y + rad_a, (real_t)TA.p.z + rad_a};
        Shape SA = load_shape(si, sf, UF_RCOL_SHID[cid]);
        real_t mua = UF_RCOL_MU[cid];
        real_t tmua = UF_RCOL_TMU[cid];
        real_t rmua = UF_RCOL_RMU[cid];
        real_t rsta = UF_RCOL_REST[cid];
        for (int o = 0; o < UF_NOBJ_RAW; ++o) {
            if (!uf_aabb_overlap(rlo, rhi, ost.aabb_lo + o * 3, ost.aabb_hi + o * 3)) continue;
            Pose TB = uf_pose_from_Rp(ost.R + o * 9, ost.p + o * 3);
            float rsum = (float)UF_RCOL_BRAD[cid] + (float)UF_OBJ_BRAD[o] + margin_f;
            if (len2_3(sub3(TB.p, TA.p)) > rsum * rsum) continue;
            Shape SB = load_shape(si, sf, UF_OBJ_SHID[o]);
            Manifold M;
            collide_shape(SA, TA, SB, TB, H, margin_f, 0, M);
            if (M.count <= 0) continue;
            real_t mue = r_sqrt(mua * UF_OBJ_MU[o]);
            real_t tmu = r_sqrt(tmua * UF_OBJ_TMU[o]);
            real_t rmu = r_sqrt(rmua * UF_OBJ_RMU[o]);
            real_t rste = r_max(rsta, UF_OBJ_REST[o]);
            int pkey = uf_pack_key(ENT_ROBOT, b, ENT_OBJ, o, 2);
            for (int k = 0; k < M.count; ++k) {
                real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
                real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                uf_add_contact(w, nc, nrc, ENT_ROBOT, b, ENT_OBJ, o, -1, pkey, pc, nm, (real_t)M.pen[k],
                               mue, tmu, rmu, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
            }
        }
    }
#endif

    // 5. Free Rigid Objects vs SDF & GpuTriangleBVH (with Island Sleep skip + Swept TOI CCD)
#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        if (UF_OBJ_INV_M[o] <= R(0.0)) continue;
#if UF_SLEEP_ENABLED
        if (ost.asleep[o]) continue;
#endif
        Pose TB = uf_pose_from_Rp(ost.R + o * 9, ost.p + o * 3);
        Shape SB = load_shape(si, sf, UF_OBJ_SHID[o]);
        real_t muo = UF_OBJ_MU[o];
        real_t tmuo = r_sqrt(UF_OBJ_TMU[o] * UF_ENV_TMU);
        real_t rmuo = r_sqrt(UF_OBJ_RMU[o] * UF_ENV_RMU);
        real_t rsto = UF_OBJ_REST[o];
        real_t disp_o = h * norm3(ost.v + o * 3);

#if UF_HAS_SDF
        {
            SdfHit hc = sdf_world_query(ost.p[o*3+0], ost.p[o*3+1], ost.p[o*3+2], sdf_buf);
            bool emitted_sdf = false;
            if (hc.phi <= UF_OBJ_BRAD[o] + margin) {
                CandBuf C; C.cnt = 0;
                int mat_hit = hc.mat_id;
                if (SB.type == SH_COMPOUND) {
                    uf_compound_sdf_eval(SB, TB, H, sdf_buf, margin, C, mat_hit);
                } else {
                    for (int ks = 0; ks < UF_OBJ_SDF_K; ++ks) {
                        int base = (o * UF_OBJ_SDF_K + ks) * 4;
                        real_t rs = UF_OBJ_SDF_PTS[base + 3];
                        if (rs < R(0.0)) continue;
                        real_t loc[3] = {UF_OBJ_SDF_PTS[base], UF_OBJ_SDF_PTS[base+1], UF_OBJ_SDF_PTS[base+2]};
                        real_t rw[3];
                        uf_mat3_mul_vec(ost.R + o * 9, loc, rw);
                        real_t xw[3] = {ost.p[o*3+0] + rw[0], ost.p[o*3+1] + rw[1], ost.p[o*3+2] + rw[2]};
                        SdfHit hs = sdf_world_query(xw[0], xw[1], xw[2], sdf_buf);
                        real_t pen = rs - hs.phi;
                        if (pen >= -margin) {
                            mat_hit = hs.mat_id;
                            real_t off_s = rs - R(0.5) * pen;
                            V3 pc = mk3((float)(xw[0] - off_s * hs.normal[0]),
                                        (float)(xw[1] - off_s * hs.normal[1]),
                                        (float)(xw[2] - off_s * hs.normal[2]));
                            V3 nm = mk3((float)hs.normal[0], (float)hs.normal[1], (float)hs.normal[2]);
                            cand_push(C, pc, nm, (float)pen, 1);
                        }
                    }
                }
                if (C.cnt > 0) {
                    emitted_sdf = true;
                    Manifold M;
                    if (SB.type == SH_COMPOUND) cand_finalize_compound(C, M);
                    else cand_finalize(C, M);
                    real_t mue = r_sqrt(muo * UF_ENV_MU * uf_mat_mu(mat_mu, mat_hit));
                    real_t rste = r_max(rsto, UF_ENV_REST);
                    int pkey = uf_pack_key(ENT_STATIC, -1, ENT_OBJ, o, 0);
                    for (int k = 0; k < M.count; ++k) {
                        real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
                        real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                        uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_OBJ, o, -1, pkey, pc, nm, (real_t)M.pen[k],
                                       mue, tmuo, rmuo, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                    }
                }
            }
#if UF_CCD_ENABLED
            if (!emitted_sdf && disp_o > R(0.5) * UF_OBJ_RMIN[o] && hc.phi <= UF_OBJ_BRAD[o] + disp_o + margin) {
                real_t step_sz = r_max(R(0.45) * UF_OBJ_RMIN[o], R(2e-3));
                int n_sub = (int)(disp_o / step_sz) + 1;
                if (n_sub < 2) n_sub = 2;
                if (n_sub > 64) n_sub = 64;
                real_t t_lo = R(0.0), t_hi = R(1.0);
                bool hit = false;
                Manifold M_best; M_best.count = 0;
                int mat_best = hc.mat_id;
                for (int s = 1; s <= n_sub; ++s) {
                    real_t ts = (real_t)s / (real_t)n_sub;
                    real_t dp[3] = {ts * h * ost.v[o*3+0], ts * h * ost.v[o*3+1], ts * h * ost.v[o*3+2]};
                    real_t pc_s[3] = {ost.p[o*3+0] + dp[0], ost.p[o*3+1] + dp[1], ost.p[o*3+2] + dp[2]};
                    SdfHit hsc = sdf_world_query(pc_s[0], pc_s[1], pc_s[2], sdf_buf);
                    if (hsc.phi > UF_OBJ_BRAD[o] + margin) continue;
                    CandBuf Cs; Cs.cnt = 0;
                    int mh = hsc.mat_id;
                    if (SB.type == SH_COMPOUND) {
                        Pose TBs = TB;
                        TBs.p = mk3((float)pc_s[0], (float)pc_s[1], (float)pc_s[2]);
                        uf_compound_sdf_eval(SB, TBs, H, sdf_buf, R(0.0), Cs, mh);
                    } else {
                        for (int ks = 0; ks < UF_OBJ_SDF_K; ++ks) {
                            int base = (o * UF_OBJ_SDF_K + ks) * 4;
                            real_t rs = UF_OBJ_SDF_PTS[base + 3];
                            if (rs < R(0.0)) continue;
                            real_t loc[3] = {UF_OBJ_SDF_PTS[base], UF_OBJ_SDF_PTS[base+1], UF_OBJ_SDF_PTS[base+2]};
                            real_t rw[3];
                            uf_mat3_mul_vec(ost.R + o * 9, loc, rw);
                            real_t xw[3] = {pc_s[0] + rw[0], pc_s[1] + rw[1], pc_s[2] + rw[2]};
                            SdfHit hs = sdf_world_query(xw[0], xw[1], xw[2], sdf_buf);
                            real_t pen = rs - hs.phi;
                            if (pen >= R(0.0)) {
                                mh = hs.mat_id;
                                real_t off_s = rs - R(0.5) * pen;
                                cand_push(Cs, mk3((float)(xw[0] - off_s*hs.normal[0]), (float)(xw[1] - off_s*hs.normal[1]), (float)(xw[2] - off_s*hs.normal[2])),
                                          mk3((float)hs.normal[0], (float)hs.normal[1], (float)hs.normal[2]), (float)pen, 1);
                            }
                        }
                    }
                    if (Cs.cnt > 0) {
                        hit = true;
                        t_lo = (real_t)(s - 1) / (real_t)n_sub;
                        t_hi = ts;
                        if (SB.type == SH_COMPOUND) cand_finalize_compound(Cs, M_best);
                        else cand_finalize(Cs, M_best);
                        mat_best = mh;
                        break;
                    }
                }
                if (hit) {
                    for (int bi = 0; bi < 5; ++bi) {
                        real_t tm = R(0.5) * (t_lo + t_hi);
                        real_t dp[3] = {tm * h * ost.v[o*3+0], tm * h * ost.v[o*3+1], tm * h * ost.v[o*3+2]};
                        real_t pc_s[3] = {ost.p[o*3+0] + dp[0], ost.p[o*3+1] + dp[1], ost.p[o*3+2] + dp[2]};
                        CandBuf Cs; Cs.cnt = 0;
                        int mh = mat_best;
                        if (SB.type == SH_COMPOUND) {
                            Pose TBs = TB;
                            TBs.p = mk3((float)pc_s[0], (float)pc_s[1], (float)pc_s[2]);
                            uf_compound_sdf_eval(SB, TBs, H, sdf_buf, R(0.0), Cs, mh);
                        } else {
                            for (int ks = 0; ks < UF_OBJ_SDF_K; ++ks) {
                                int base = (o * UF_OBJ_SDF_K + ks) * 4;
                                real_t rs = UF_OBJ_SDF_PTS[base + 3];
                                if (rs < R(0.0)) continue;
                                real_t loc[3] = {UF_OBJ_SDF_PTS[base], UF_OBJ_SDF_PTS[base+1], UF_OBJ_SDF_PTS[base+2]};
                                real_t rw[3];
                                uf_mat3_mul_vec(ost.R + o * 9, loc, rw);
                                real_t xw[3] = {pc_s[0] + rw[0], pc_s[1] + rw[1], pc_s[2] + rw[2]};
                                SdfHit hs = sdf_world_query(xw[0], xw[1], xw[2], sdf_buf);
                                real_t pen = rs - hs.phi;
                                if (pen >= R(0.0)) {
                                    mh = hs.mat_id;
                                    real_t off_s = rs - R(0.5) * pen;
                                    cand_push(Cs, mk3((float)(xw[0] - off_s*hs.normal[0]), (float)(xw[1] - off_s*hs.normal[1]), (float)(xw[2] - off_s*hs.normal[2])),
                                              mk3((float)hs.normal[0], (float)hs.normal[1], (float)hs.normal[2]), (float)pen, 1);
                                }
                            }
                        }
                        if (Cs.cnt > 0) {
                            t_hi = tm;
                            if (SB.type == SH_COMPOUND) cand_finalize_compound(Cs, M_best);
                            else cand_finalize(Cs, M_best);
                            mat_best = mh;
                        } else {
                            t_lo = tm;
                        }
                    }
                    real_t mue = r_sqrt(muo * UF_ENV_MU * uf_mat_mu(mat_mu, mat_best));
                    real_t rste = r_max(rsto, UF_ENV_REST);
                    int pkey = uf_pack_key(ENT_STATIC, -1, ENT_OBJ, o, 3);
                    real_t dt_hit = t_hi * h;
                    for (int k = 0; k < M_best.count; ++k) {
                        real_t nm[3] = {(real_t)M_best.n[k].x, (real_t)M_best.n[k].y, (real_t)M_best.n[k].z};
                        real_t vn_dir = dot3(ost.v + o * 3, nm);
                        if (vn_dir >= R(-1e-4)) continue;
                        real_t pen0 = dt_hit * vn_dir + (real_t)M_best.pen[k];
                        real_t pc[3] = {
                            (real_t)M_best.p[k].x - dt_hit * ost.v[o*3+0],
                            (real_t)M_best.p[k].y - dt_hit * ost.v[o*3+1],
                            (real_t)M_best.p[k].z - dt_hit * ost.v[o*3+2]
                        };
                        uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_OBJ, o, -1, pkey, pc, nm, pen0,
                                       mue, tmuo, rmuo, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                    }
                }
            }
#endif
        }
#endif

#if UF_NBVH > 0
        for (int m = 0; m < UF_NBVH; ++m) {
            const float* bb = bvh.aabb + m * 6;
            real_t blo[3] = {(real_t)bb[0], (real_t)bb[1], (real_t)bb[2]};
            real_t bhi[3] = {(real_t)bb[3], (real_t)bb[4], (real_t)bb[5]};
            if (!uf_aabb_overlap(ost.aabb_lo + o * 3, ost.aabb_hi + o * 3, blo, bhi)) continue;
            Manifold M;
            mesh_collide_shape(SB, H, TB, (const int4*)bvh.nodes[m], (const int4*)bvh.tris[m], margin_f, M);
            real_t mue = r_sqrt(muo * (real_t)bvh.mu[m]);
            real_t rste = r_max(rsto, (real_t)bvh.rest[m]);
            if (M.count > 0) {
                int pkey = uf_pack_key(ENT_STATIC, -1, ENT_OBJ, o, 1 + (m & 1));
                for (int k = 0; k < M.count; ++k) {
                    real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
                    real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                    uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_OBJ, o, -1, pkey, pc, nm, (real_t)M.pen[k],
                                   mue, tmuo, rmuo, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                }
            }
#if UF_CCD_ENABLED
            else if (disp_o > R(0.5) * UF_OBJ_RMIN[o]) {
                real_t step_sz = r_max(R(0.45) * UF_OBJ_RMIN[o], R(2e-3));
                int n_sub = (int)(disp_o / step_sz) + 1;
                if (n_sub < 2) n_sub = 2;
                if (n_sub > 64) n_sub = 64;
                real_t t_lo = R(0.0), t_hi = R(1.0);
                bool hit = false;
                Manifold M_best; M_best.count = 0;
                for (int s = 1; s <= n_sub; ++s) {
                    real_t ts = (real_t)s / (real_t)n_sub;
                    Pose TBs = TB;
                    TBs.p.x += (float)(ts * h * ost.v[o*3+0]);
                    TBs.p.y += (float)(ts * h * ost.v[o*3+1]);
                    TBs.p.z += (float)(ts * h * ost.v[o*3+2]);
                    Manifold Ms;
                    mesh_collide_shape(SB, H, TBs, (const int4*)bvh.nodes[m], (const int4*)bvh.tris[m], 0.0f, Ms);
                    if (Ms.count > 0) {
                        hit = true;
                        t_lo = (real_t)(s - 1) / (real_t)n_sub;
                        t_hi = ts;
                        M_best = Ms;
                        break;
                    }
                }
                if (hit) {
                    for (int bi = 0; bi < 5; ++bi) {
                        real_t tm = R(0.5) * (t_lo + t_hi);
                        Pose TBs = TB;
                        TBs.p.x += (float)(tm * h * ost.v[o*3+0]);
                        TBs.p.y += (float)(tm * h * ost.v[o*3+1]);
                        TBs.p.z += (float)(tm * h * ost.v[o*3+2]);
                        Manifold Ms;
                        mesh_collide_shape(SB, H, TBs, (const int4*)bvh.nodes[m], (const int4*)bvh.tris[m], 0.0f, Ms);
                        if (Ms.count > 0) { t_hi = tm; M_best = Ms; }
                        else { t_lo = tm; }
                    }
                    int pkey = uf_pack_key(ENT_STATIC, -1, ENT_OBJ, o, 3);
                    real_t dt_hit = t_hi * h;
                    for (int k = 0; k < M_best.count; ++k) {
                        real_t nm[3] = {(real_t)M_best.n[k].x, (real_t)M_best.n[k].y, (real_t)M_best.n[k].z};
                        real_t vn_dir = dot3(ost.v + o * 3, nm);
                        if (vn_dir >= R(-1e-4)) continue;
                        real_t pen0 = dt_hit * vn_dir + (real_t)M_best.pen[k];
                        real_t pc[3] = {
                            (real_t)M_best.p[k].x - dt_hit * ost.v[o*3+0],
                            (real_t)M_best.p[k].y - dt_hit * ost.v[o*3+1],
                            (real_t)M_best.p[k].z - dt_hit * ost.v[o*3+2]
                        };
                        uf_add_contact(w, nc, nrc, ENT_STATIC, -1, ENT_OBJ, o, -1, pkey, pc, nm, pen0,
                                       mue, tmuo, rmuo, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                    }
                }
            }
#endif
        }
#endif
    }
#endif

    // 6. Free Rigid Objects vs Free Rigid Objects (X-axis SAP + Tight AABB + Sleep Skip + Swept CCD)
#if UF_NOBJ_RAW > 1
    for (int i = 0; i < UF_NOBJ_RAW; ++i) ost.sap_ord[i] = i;
#if UF_NOBJ_RAW > 8
    for (int i = 1; i < UF_NOBJ_RAW; ++i) {
        int key_o = ost.sap_ord[i];
        real_t key_x = ost.aabb_lo[key_o * 3 + 0];
        int j = i - 1;
        while (j >= 0 && ost.aabb_lo[ost.sap_ord[j] * 3 + 0] > key_x) {
            ost.sap_ord[j + 1] = ost.sap_ord[j];
            --j;
        }
        ost.sap_ord[j + 1] = key_o;
    }
#endif
    for (int ia = 0; ia < UF_NOBJ_RAW; ++ia) {
        int oa_raw = ost.sap_ord[ia];
        real_t hi_x_a = ost.aabb_hi[oa_raw * 3 + 0];
        for (int ib = ia + 1; ib < UF_NOBJ_RAW; ++ib) {
            int ob_raw = ost.sap_ord[ib];
#if UF_NOBJ_RAW > 8
            if (ost.aabb_lo[ob_raw * 3 + 0] > hi_x_a) break;
#endif
            int oa = (oa_raw < ob_raw) ? oa_raw : ob_raw;
            int ob = (oa_raw < ob_raw) ? ob_raw : oa_raw;
            if (UF_OBJ_INV_M[oa] <= R(0.0) && UF_OBJ_INV_M[ob] <= R(0.0)) continue;
#if UF_SLEEP_ENABLED
            bool sa = (UF_OBJ_INV_M[oa] <= R(0.0)) || (ost.asleep[oa] != 0);
            bool sb = (UF_OBJ_INV_M[ob] <= R(0.0)) || (ost.asleep[ob] != 0);
            if (sa && sb) continue;
#endif
            if (!uf_aabb_overlap(ost.aabb_lo + oa * 3, ost.aabb_hi + oa * 3,
                                 ost.aabb_lo + ob * 3, ost.aabb_hi + ob * 3)) continue;
            Pose TA = uf_pose_from_Rp(ost.R + oa * 9, ost.p + oa * 3);
            Pose TB = uf_pose_from_Rp(ost.R + ob * 9, ost.p + ob * 3);
            Shape SA = load_shape(si, sf, UF_OBJ_SHID[oa]);
            Shape SB = load_shape(si, sf, UF_OBJ_SHID[ob]);
            Manifold M;
            M.count = 0;
            float rsum = (float)(UF_OBJ_BRAD[oa] + UF_OBJ_BRAD[ob]) + margin_f;
            if (len2_3(sub3(TB.p, TA.p)) <= rsum * rsum) {
                collide_shape(SA, TA, SB, TB, H, margin_f, 0, M);
            }
            real_t mue = r_sqrt(UF_OBJ_MU[oa] * UF_OBJ_MU[ob]);
            real_t tmu = r_sqrt(UF_OBJ_TMU[oa] * UF_OBJ_TMU[ob]);
            real_t rmu = r_sqrt(UF_OBJ_RMU[oa] * UF_OBJ_RMU[ob]);
            real_t rste = r_max(UF_OBJ_REST[oa], UF_OBJ_REST[ob]);
            if (M.count > 0) {
                int pkey = uf_pack_key(ENT_OBJ, oa, ENT_OBJ, ob, 2);
                for (int k = 0; k < M.count; ++k) {
                    real_t pc[3] = {(real_t)M.p[k].x, (real_t)M.p[k].y, (real_t)M.p[k].z};
                    real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                    uf_add_contact(w, nc, nrc, ENT_OBJ, oa, ENT_OBJ, ob, -1, pkey, pc, nm, (real_t)M.pen[k],
                                   mue, tmu, rmu, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                }
            }
#if UF_CCD_ENABLED
            else {
                real_t dv[3] = {
                    ost.v[ob*3+0] - ost.v[oa*3+0],
                    ost.v[ob*3+1] - ost.v[oa*3+1],
                    ost.v[ob*3+2] - ost.v[oa*3+2]
                };
                real_t disp = h * norm3(dv);
                real_t rmin_p = r_min(UF_OBJ_RMIN[oa], UF_OBJ_RMIN[ob]);
                if (disp > R(0.5) * rmin_p) {
                    real_t step_sz = r_max(R(0.45) * (UF_OBJ_RMIN[oa] + UF_OBJ_RMIN[ob]), R(2e-3));
                    int n_sub = (int)(disp / step_sz) + 1;
                    if (n_sub < 2) n_sub = 2;
                    if (n_sub > 64) n_sub = 64;
                    real_t t_lo = R(0.0), t_hi = R(1.0);
                    bool hit = false;
                    Manifold M_best; M_best.count = 0;
                    for (int s = 1; s <= n_sub; ++s) {
                        real_t ts = (real_t)s / (real_t)n_sub;
                        Pose TAs = TA, TBs = TB;
                        TAs.p.x += (float)(ts * h * ost.v[oa*3+0]);
                        TAs.p.y += (float)(ts * h * ost.v[oa*3+1]);
                        TAs.p.z += (float)(ts * h * ost.v[oa*3+2]);
                        TBs.p.x += (float)(ts * h * ost.v[ob*3+0]);
                        TBs.p.y += (float)(ts * h * ost.v[ob*3+1]);
                        TBs.p.z += (float)(ts * h * ost.v[ob*3+2]);
                        if (len2_3(sub3(TBs.p, TAs.p)) > rsum * rsum) continue;
                        Manifold Ms;
                        collide_shape(SA, TAs, SB, TBs, H, 0.0f, 0, Ms);
                        if (Ms.count > 0) {
                            hit = true;
                            t_lo = (real_t)(s - 1) / (real_t)n_sub;
                            t_hi = ts;
                            M_best = Ms;
                            break;
                        }
                    }
                    if (hit) {
                        for (int bi = 0; bi < 5; ++bi) {
                            real_t tm = R(0.5) * (t_lo + t_hi);
                            Pose TAs = TA, TBs = TB;
                            TAs.p.x += (float)(tm * h * ost.v[oa*3+0]);
                            TAs.p.y += (float)(tm * h * ost.v[oa*3+1]);
                            TAs.p.z += (float)(tm * h * ost.v[oa*3+2]);
                            TBs.p.x += (float)(tm * h * ost.v[ob*3+0]);
                            TBs.p.y += (float)(tm * h * ost.v[ob*3+1]);
                            TBs.p.z += (float)(tm * h * ost.v[ob*3+2]);
                            Manifold Ms;
                            collide_shape(SA, TAs, SB, TBs, H, 0.0f, 0, Ms);
                            if (Ms.count > 0) { t_hi = tm; M_best = Ms; }
                            else { t_lo = tm; }
                        }
                        int pkey = uf_pack_key(ENT_OBJ, oa, ENT_OBJ, ob, 3);
                        real_t dt_hit = t_hi * h;
                        real_t va_w = (UF_OBJ_INV_M[oa] > R(0.0) && UF_OBJ_INV_M[ob] > R(0.0)) ? R(0.5)
                                    : ((UF_OBJ_INV_M[oa] > R(0.0)) ? R(1.0) : R(0.0));
                        real_t vb_w = R(1.0) - va_w;
                        for (int k = 0; k < M_best.count; ++k) {
                            real_t nm[3] = {(real_t)M_best.n[k].x, (real_t)M_best.n[k].y, (real_t)M_best.n[k].z};
                            real_t vn_dir = dot3(dv, nm);
                            if (vn_dir >= R(-1e-4)) continue;
                            real_t pen0 = dt_hit * vn_dir + (real_t)M_best.pen[k];
                            real_t pc[3] = {
                                (real_t)M_best.p[k].x - dt_hit * (va_w * ost.v[oa*3+0] + vb_w * ost.v[ob*3+0]),
                                (real_t)M_best.p[k].y - dt_hit * (va_w * ost.v[oa*3+1] + vb_w * ost.v[ob*3+1]),
                                (real_t)M_best.p[k].z - dt_hit * (va_w * ost.v[oa*3+2] + vb_w * ost.v[ob*3+2])
                            };
                            uf_add_contact(w, nc, nrc, ENT_OBJ, oa, ENT_OBJ, ob, -1, pkey, pc, nm, pen0,
                                           mue, tmu, rmu, rste, h, inv_h, qd_pre, qdc_free, L_vals, D_vec, ost);
                        }
                    }
                }
            }
#endif
        }
    }
#endif
}

// ===========================================================================
// Modular PGS, Persistent Warm-Start & Split-Impulse Passes (__noinline__
// prevents sm_120 255-register spill ceiling & increases SM occupancy!)
// ===========================================================================
#if UF_WARM_ENABLED
__device__ __noinline__ void uf_warm_start_load(
    UfWs w, int e, int nc, UfDynState& ds, UfObjState& ost,
    const int* con_cache_cnt, const int* con_cache_key, const real_t* con_cache_data
) {
    if (con_cache_cnt == nullptr || nc <= 0) return;
    int prev_nc = con_cache_cnt[e];
    if (prev_nc > UF_MAX_C) prev_nc = UF_MAX_C;
    if (prev_nc <= 0) return;
    real_t* qdc = ds.qdc;
    const int* ckeys = con_cache_key + (size_t)e * UF_MAX_C;
    const real_t* cdata = con_cache_data + (size_t)e * UF_MAX_C * UF_CACHE_STRIDE;
    for (int j = 0; j < prev_nc; ++j) ds.cache_used[j] = 0;
    const real_t match_r2 = R(0.025) * R(0.025);
    for (int c = 0; c < nc; ++c) {
        real_t pen_c = UWA(w, UCO(c, UC_PEN));
        real_t bias_c = UWA(w, UCO(c, UC_BIAS));
        if (pen_c < R(-5e-4) || bias_c > R(0.05)) continue;
        int key_c = (int)UWA(w, UCO(c, UC_KEY));
        real_t pb_c[3] = {
            UWA(w, UCO(c, UC_PLOCB + 0)),
            UWA(w, UCO(c, UC_PLOCB + 1)),
            UWA(w, UCO(c, UC_PLOCB + 2))
        };
        int best_j = -1;
        real_t best_d2 = match_r2;
        for (int j = 0; j < prev_nc; ++j) {
            if (ds.cache_used[j]) continue;
            if (ckeys[j] != key_c) continue;
            const real_t* cd_j = cdata + j * UF_CACHE_STRIDE;
            real_t dx = pb_c[0] - cd_j[0];
            real_t dy = pb_c[1] - cd_j[1];
            real_t dz = pb_c[2] - cd_j[2];
            real_t d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < best_d2) { best_d2 = d2; best_j = j; }
        }
        if (best_j < 0) continue;
        ds.cache_used[best_j] = 1;
        const real_t* cd = cdata + best_j * UF_CACHE_STRIDE;
        real_t n[3]  = {UWA(w, UCO(c, UC_N)),  UWA(w, UCO(c, UC_N+1)),  UWA(w, UCO(c, UC_N+2))};
        real_t t1[3] = {UWA(w, UCO(c, UC_T1)), UWA(w, UCO(c, UC_T1+1)), UWA(w, UCO(c, UC_T1+2))};
        real_t t2[3] = {UWA(w, UCO(c, UC_T2)), UWA(w, UCO(c, UC_T2+1)), UWA(w, UCO(c, UC_T2+2))};
        real_t Pw[3] = {cd[3] * UF_WARM_FACTOR, cd[4] * UF_WARM_FACTOR, cd[5] * UF_WARM_FACTOR};
        real_t ln = r_max(dot3(Pw, n), R(0.0));
        if (ln <= R(0.0)) continue;
        real_t l1 = dot3(Pw, t1);
        real_t l2 = dot3(Pw, t2);
        real_t cap = UWA(w, UCO(c, UC_MU)) * ln;
        real_t rt = r_hypot(l1, l2);
        if (rt > cap && rt > EPS_NORM) { real_t sc = cap / rt; l1 *= sc; l2 *= sc; }
        UWA(w, UCO(c, UC_LAM + 0)) = ln;
        UWA(w, UCO(c, UC_LAM + 1)) = l1;
        UWA(w, UCO(c, UC_LAM + 2)) = l2;

        int ea_t = (int)UWA(w, UCO(c, UC_EA_TYPE));
        int ea_i = (int)UWA(w, UCO(c, UC_EA_ID));
        int eb_t = (int)UWA(w, UCO(c, UC_EB_TYPE));
        int eb_i = (int)UWA(w, UCO(c, UC_EB_ID));
        int rs   = (int)UWA(w, UCO(c, UC_RSLOT));
        real_t rA[3] = {UWA(w, UCO(c, UC_RA)), UWA(w, UCO(c, UC_RA+1)), UWA(w, UCO(c, UC_RA+2))};
        real_t rB[3] = {UWA(w, UCO(c, UC_RB)), UWA(w, UCO(c, UC_RB+1)), UWA(w, UCO(c, UC_RB+2))};

#if UF_NV_RAW > 0
        const bool single_rob = (ea_t == ENT_ROBOT) != (eb_t == ENT_ROBOT);
        const int rob_b = (eb_t == ENT_ROBOT) ? eb_i : ea_i;
        if (rs >= 0) {
            int r0 = UF_MEQ + UF_CONDIM * rs;
            if (single_rob) {
                uf_add_row3_scaled_sparse(w, r0 + 0, r0 + 1, r0 + 2, ln, l1, l2, qdc, rob_b);
            } else {
                for (int k = 0; k < UF_NV_RAW; ++k) {
                    qdc[k] += ln * UWA(w, UZO(r0 + 0, k))
                            + l1 * UWA(w, UZO(r0 + 1, k))
                            + l2 * UWA(w, UZO(r0 + 2, k));
                }
            }
        }
#endif
#if UF_NOBJ_RAW > 0
        if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
            real_t P_app[3] = {
                ln * n[0] + l1 * t1[0] + l2 * t2[0],
                ln * n[1] + l1 * t1[1] + l2 * t2[1],
                ln * n[2] + l1 * t1[2] + l2 * t2[2]
            };
            if (eb_t == ENT_OBJ) uf_obj_apply_impulse(eb_i, rB, P_app, R(1.0), ost);
            if (ea_t == ENT_OBJ) uf_obj_apply_impulse(ea_i, rA, P_app, R(-1.0), ost);
        }
#endif
#if UF_CONDIM >= 4
        real_t Lw[3] = {cd[6] * UF_WARM_FACTOR, cd[7] * UF_WARM_FACTOR, cd[8] * UF_WARM_FACTOR};
        real_t cap_s = UWA(w, UCO(c, UC_TMU)) * ln;
        real_t ls = r_clamp(dot3(Lw, n), -cap_s, cap_s);
        UWA(w, UCO(c, UC_LAMANG + 0)) = ls;
        real_t lr1 = R(0.0), lr2 = R(0.0);
#if UF_CONDIM >= 6
        real_t cap_r = UWA(w, UCO(c, UC_RMU)) * ln;
        lr1 = dot3(Lw, t1);
        lr2 = dot3(Lw, t2);
        real_t rrn = r_hypot(lr1, lr2);
        if (rrn > cap_r && rrn > EPS_NORM) { real_t sc = cap_r / rrn; lr1 *= sc; lr2 *= sc; }
        UWA(w, UCO(c, UC_LAMANG + 1)) = lr1;
        UWA(w, UCO(c, UC_LAMANG + 2)) = lr2;
#endif
#if UF_NV_RAW > 0
        if (rs >= 0) {
            int r0 = UF_MEQ + UF_CONDIM * rs;
            if (ls != R(0.0)) {
                if (single_rob) uf_add_row_scaled_sparse(w, r0 + 3, ls, qdc, rob_b);
                else for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += ls * UWA(w, UZO(r0 + 3, k));
            }
#if UF_CONDIM >= 6
            if (lr1 != R(0.0) || lr2 != R(0.0)) {
                if (single_rob) uf_add_row2_scaled_sparse(w, r0 + 4, r0 + 5, lr1, lr2, qdc, rob_b);
                else {
                    for (int k = 0; k < UF_NV_RAW; ++k) {
                        qdc[k] += lr1 * UWA(w, UZO(r0 + 4, k)) + lr2 * UWA(w, UZO(r0 + 5, k));
                    }
                }
            }
#endif
        }
#endif
#if UF_NOBJ_RAW > 0
        if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
            real_t L_app[3] = {
                ls * n[0] + lr1 * t1[0] + lr2 * t2[0],
                ls * n[1] + lr1 * t1[1] + lr2 * t2[1],
                ls * n[2] + lr1 * t1[2] + lr2 * t2[2]
            };
            if (L_app[0] != R(0.0) || L_app[1] != R(0.0) || L_app[2] != R(0.0)) {
                if (eb_t == ENT_OBJ) uf_obj_apply_ang_impulse(eb_i, L_app, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_ang_impulse(ea_i, L_app, R(-1.0), ost);
            }
        }
#endif
#endif // UF_CONDIM >= 4
    }
}

__device__ __noinline__ void uf_warm_start_store(
    UfWs w, int e, int nc,
    int* con_cache_cnt, int* con_cache_key, real_t* con_cache_data
) {
    if (con_cache_cnt == nullptr) return;
    int wcnt = 0;
    int* ckeys = con_cache_key + (size_t)e * UF_MAX_C;
    real_t* cdata = con_cache_data + (size_t)e * UF_MAX_C * UF_CACHE_STRIDE;
    for (int c = 0; c < nc; ++c) {
        real_t ln = UWA(w, UCO(c, UC_LAM + 0));
        if (ln <= R(0.0)) continue;
        real_t l1 = UWA(w, UCO(c, UC_LAM + 1));
        real_t l2 = UWA(w, UCO(c, UC_LAM + 2));
        real_t n[3]  = {UWA(w, UCO(c, UC_N)),  UWA(w, UCO(c, UC_N+1)),  UWA(w, UCO(c, UC_N+2))};
        real_t t1[3] = {UWA(w, UCO(c, UC_T1)), UWA(w, UCO(c, UC_T1+1)), UWA(w, UCO(c, UC_T1+2))};
        real_t t2[3] = {UWA(w, UCO(c, UC_T2)), UWA(w, UCO(c, UC_T2+1)), UWA(w, UCO(c, UC_T2+2))};
        ckeys[wcnt] = (int)UWA(w, UCO(c, UC_KEY));
        real_t* dst = cdata + wcnt * UF_CACHE_STRIDE;
        dst[0] = UWA(w, UCO(c, UC_PLOCB + 0));
        dst[1] = UWA(w, UCO(c, UC_PLOCB + 1));
        dst[2] = UWA(w, UCO(c, UC_PLOCB + 2));
        dst[3] = ln * n[0] + l1 * t1[0] + l2 * t2[0];
        dst[4] = ln * n[1] + l1 * t1[1] + l2 * t2[1];
        dst[5] = ln * n[2] + l1 * t1[2] + l2 * t2[2];
#if UF_CONDIM >= 4
        real_t ls = UWA(w, UCO(c, UC_LAMANG + 0));
        real_t lr1 = (UF_CONDIM >= 6) ? UWA(w, UCO(c, UC_LAMANG + 1)) : R(0.0);
        real_t lr2 = (UF_CONDIM >= 6) ? UWA(w, UCO(c, UC_LAMANG + 2)) : R(0.0);
        dst[6] = ls * n[0] + lr1 * t1[0] + lr2 * t2[0];
        dst[7] = ls * n[1] + lr1 * t1[1] + lr2 * t2[1];
        dst[8] = ls * n[2] + lr1 * t1[2] + lr2 * t2[2];
#else
        dst[6] = R(0.0); dst[7] = R(0.0); dst[8] = R(0.0);
#endif
        wcnt += 1;
    }
    con_cache_cnt[e] = wcnt;
}
#endif // UF_WARM_ENABLED

__device__ __forceinline__ void uf_solve_2x2_cone(
    real_t w11, real_t w12, real_t w22,
    real_t v1, real_t v2,
    real_t l1_old, real_t l2_old, real_t cap,
    real_t& l1_new, real_t& l2_new
) {
    real_t det = w11 * w22 - w12 * w12;
    real_t tr = w11 + w22;
    real_t dl1, dl2;
    if (det > r_max(R(1e-12) * tr * tr, EPS_PIVOT)) {
        real_t inv_det = R(1.0) / det;
        dl1 = -(w22 * v1 - w12 * v2) * inv_det;
        dl2 = -(-w12 * v1 + w11 * v2) * inv_det;
    } else {
        real_t half_tr = R(0.5) * tr;
        real_t half_df = R(0.5) * (w11 - w22);
        real_t w_max = r_max(half_tr + r_hypot(half_df, w12), EPS_PIVOT);
        dl1 = -v1 / w_max;
        dl2 = -v2 / w_max;
    }
    real_t a1 = l1_old + dl1;
    real_t a2 = l2_old + dl2;
    real_t rt = r_hypot(a1, a2);
    if (rt > cap && rt > EPS_NORM) {
        real_t sc = cap / rt;
        l1_new = a1 * sc;
        l2_new = a2 * sc;
    } else {
        l1_new = a1;
        l2_new = a2;
    }
}

__device__ __forceinline__ int uf_build_manifolds(
    UfWs w, int nc, int m_start[UF_MAX_C], int m_len[UF_MAX_C]
) {
    int n_man = 0;
    int c = 0;
    while (c < nc) {
        m_start[n_man] = c;
        int len = 1;
#if UF_NOBJ_RAW > 0
        int rs0 = (int)UWA(w, UCO(c, UC_RSLOT));
        if (rs0 < 0) {
            int ea_t0 = (int)UWA(w, UCO(c, UC_EA_TYPE));
            int ea_i0 = (int)UWA(w, UCO(c, UC_EA_ID));
            int eb_t0 = (int)UWA(w, UCO(c, UC_EB_TYPE));
            int eb_i0 = (int)UWA(w, UCO(c, UC_EB_ID));
            real_t n0[3] = {UWA(w, UCO(c, UC_N)), UWA(w, UCO(c, UC_N+1)), UWA(w, UCO(c, UC_N+2))};
            while (len < 4 && (c + len) < nc) {
                int c2 = c + len;
                if ((int)UWA(w, UCO(c2, UC_RSLOT)) >= 0) break;
                if ((int)UWA(w, UCO(c2, UC_EA_TYPE)) != ea_t0 ||
                    (int)UWA(w, UCO(c2, UC_EA_ID))   != ea_i0 ||
                    (int)UWA(w, UCO(c2, UC_EB_TYPE)) != eb_t0 ||
                    (int)UWA(w, UCO(c2, UC_EB_ID))   != eb_i0) break;
                real_t n2[3] = {UWA(w, UCO(c2, UC_N)), UWA(w, UCO(c2, UC_N+1)), UWA(w, UCO(c2, UC_N+2))};
                if (dot3(n0, n2) <= R(0.999)) break;
                len += 1;
            }
        }
#endif
        m_len[n_man] = len;
        n_man += 1;
        c += len;
    }
    return n_man;
}

#if UF_NOBJ_RAW > 0
__device__ __forceinline__ bool uf_chol_solve_4(
    const real_t A[16], const real_t b[4], real_t x[4], int n
) {
    real_t L[16];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) L[i * 4 + j] = R(0.0);
        for (int j = 0; j <= i; ++j) {
            real_t s = A[i * 4 + j];
            for (int k = 0; k < j; ++k) s -= L[i * 4 + k] * L[j * 4 + k];
            if (i == j) {
                if (!(s > EPS_PIVOT) || !r_isfinite(s)) return false;
                L[i * 4 + i] = r_sqrt(s);
            } else {
                L[i * 4 + j] = s / L[j * 4 + j];
            }
        }
    }
    real_t y[4];
    for (int i = 0; i < n; ++i) {
        real_t s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * 4 + k] * y[k];
        y[i] = s / L[i * 4 + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        real_t s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * 4 + i] * x[k];
        x[i] = s / L[i * 4 + i];
    }
    return true;
}

__device__ __noinline__ void uf_solve_obj_manifold_normal_block(
    UfWs w, int c0, int m, int lam_field, const real_t bias_v[4],
    real_t eps_reg, bool pseudo, UfObjState& ost
) {
    int ea_t = (int)UWA(w, UCO(c0, UC_EA_TYPE));
    int ea_i = (int)UWA(w, UCO(c0, UC_EA_ID));
    int eb_t = (int)UWA(w, UCO(c0, UC_EB_TYPE));
    int eb_i = (int)UWA(w, UCO(c0, UC_EB_ID));
    bool dyn_a = (ea_t == ENT_OBJ) && (UF_OBJ_INV_M[ea_i] > R(0.0));
    bool dyn_b = (eb_t == ENT_OBJ) && (UF_OBJ_INV_M[eb_i] > R(0.0));
    if (!dyn_a && !dyn_b) return;

    real_t n[4][3], rA[4][3], rB[4][3];
    real_t rxnA[4][3], IwrxnA[4][3], rxnB[4][3], IwrxnB[4][3];
    real_t lam_old[4], res[4];
    for (int i = 0; i < m; ++i) {
        int c = c0 + i;
        n[i][0]  = UWA(w, UCO(c, UC_N));     n[i][1]  = UWA(w, UCO(c, UC_N + 1));  n[i][2]  = UWA(w, UCO(c, UC_N + 2));
        rA[i][0] = UWA(w, UCO(c, UC_RA));    rA[i][1] = UWA(w, UCO(c, UC_RA + 1)); rA[i][2] = UWA(w, UCO(c, UC_RA + 2));
        rB[i][0] = UWA(w, UCO(c, UC_RB));    rB[i][1] = UWA(w, UCO(c, UC_RB + 1)); rB[i][2] = UWA(w, UCO(c, UC_RB + 2));
        lam_old[i] = UWA(w, UCO(c, lam_field));

        real_t vn = R(0.0);
        if (dyn_b) {
            cross3(rB[i], n[i], rxnB[i]);
            uf_mat3_mul_vec(ost.Iw + eb_i * 9, rxnB[i], IwrxnB[i]);
            real_t wxr[3];
#if UF_SPLIT_IMPULSE
            const real_t* vb_ptr = pseudo ? (ost.vp + eb_i * 3) : (ost.v + eb_i * 3);
            const real_t* wb_ptr = pseudo ? (ost.wp + eb_i * 3) : (ost.w + eb_i * 3);
#else
            const real_t* vb_ptr = ost.v + eb_i * 3;
            const real_t* wb_ptr = ost.w + eb_i * 3;
#endif
            cross3(wb_ptr, rB[i], wxr);
            real_t vb[3] = {vb_ptr[0] + wxr[0], vb_ptr[1] + wxr[1], vb_ptr[2] + wxr[2]};
            vn += dot3(vb, n[i]);
        }
        if (dyn_a) {
            cross3(rA[i], n[i], rxnA[i]);
            uf_mat3_mul_vec(ost.Iw + ea_i * 9, rxnA[i], IwrxnA[i]);
            real_t wxr[3];
#if UF_SPLIT_IMPULSE
            const real_t* va_ptr = pseudo ? (ost.vp + ea_i * 3) : (ost.v + ea_i * 3);
            const real_t* wa_ptr = pseudo ? (ost.wp + ea_i * 3) : (ost.w + ea_i * 3);
#else
            const real_t* va_ptr = ost.v + ea_i * 3;
            const real_t* wa_ptr = ost.w + ea_i * 3;
#endif
            cross3(wa_ptr, rA[i], wxr);
            real_t va[3] = {va_ptr[0] + wxr[0], va_ptr[1] + wxr[1], va_ptr[2] + wxr[2]};
            vn -= dot3(va, n[i]);
        }
        res[i] = bias_v[i] - vn;
    }

    real_t A[16];
    real_t im_b = dyn_b ? UF_OBJ_INV_M[eb_i] : R(0.0);
    real_t im_a = dyn_a ? UF_OBJ_INV_M[ea_i] : R(0.0);
    real_t tr_sum = R(0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            real_t nd = dot3(n[i], n[j]);
            real_t val = R(0.0);
            if (dyn_b) val += im_b * nd + dot3(rxnB[i], IwrxnB[j]);
            if (dyn_a) val += im_a * nd + dot3(rxnA[i], IwrxnA[j]);
            A[i * 4 + j] = val;
            A[j * 4 + i] = val;
        }
        tr_sum += A[i * 4 + i];
    }
    real_t rho = r_max(eps_reg, R(1e-4) * (tr_sum / (real_t)m));
#if UF_USE_SOLREF
    for (int i = 0; i < m; ++i) {
        real_t r_diag = r_max(UWA(w, UCO(c0 + i, UC_R)), rho);
        A[i * 4 + i] += r_diag;
        if (!pseudo) res[i] -= r_diag * lam_old[i];
    }
#else
    for (int i = 0; i < m; ++i) A[i * 4 + i] += rho;
#endif

    bool active[4] = {true, true, true, true};
    real_t dlam[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    for (int pass = 0; pass < 8; ++pass) {
        int idx_map[4];
        int k_act = 0;
        for (int i = 0; i < m; ++i) {
            if (active[i]) idx_map[k_act++] = i;
            else dlam[i] = -lam_old[i];
        }
        if (k_act > 0) {
            real_t A_red[16], b_red[4], x_red[4];
            for (int r = 0; r < k_act; ++r) {
                int ir = idx_map[r];
                real_t br = res[ir];
                for (int j = 0; j < m; ++j) {
                    if (!active[j]) br -= A[ir * 4 + j] * (-lam_old[j]);
                }
                b_red[r] = br;
                for (int c = 0; c < k_act; ++c) {
                    A_red[r * 4 + c] = A[ir * 4 + idx_map[c]];
                }
            }
            if (!uf_chol_solve_4(A_red, b_red, x_red, k_act)) return;
            for (int r = 0; r < k_act; ++r) dlam[idx_map[r]] = x_red[r];
        }

        int bad_primal = -1;
        real_t min_lam = R(-1e-12);
        for (int i = 0; i < m; ++i) {
            if (!active[i]) continue;
            real_t lnew = lam_old[i] + dlam[i];
            if (lnew < min_lam) {
                min_lam = lnew;
                bad_primal = i;
            }
        }
        if (bad_primal >= 0) {
            active[bad_primal] = false;
            continue;
        }

        int bad_dual = -1;
        real_t min_grad = R(-1e-12);
        for (int i = 0; i < m; ++i) {
            if (active[i]) continue;
            real_t g = -res[i];
            for (int j = 0; j < m; ++j) g += A[i * 4 + j] * dlam[j];
            if (g < min_grad) {
                min_grad = g;
                bad_dual = i;
            }
        }
        if (bad_dual >= 0) {
            active[bad_dual] = true;
            continue;
        }
        break;
    }

    real_t P_tot[3] = {R(0.0), R(0.0), R(0.0)};
    real_t TB_tot[3] = {R(0.0), R(0.0), R(0.0)};
    real_t TA_tot[3] = {R(0.0), R(0.0), R(0.0)};
    for (int i = 0; i < m; ++i) {
        real_t ln_i = r_max(lam_old[i] + dlam[i], R(0.0));
        real_t dl = ln_i - lam_old[i];
        UWA(w, UCO(c0 + i, lam_field)) = ln_i;
        if (dl == R(0.0)) continue;
        P_tot[0] += dl * n[i][0]; P_tot[1] += dl * n[i][1]; P_tot[2] += dl * n[i][2];
        if (dyn_b) {
            TB_tot[0] += dl * rxnB[i][0]; TB_tot[1] += dl * rxnB[i][1]; TB_tot[2] += dl * rxnB[i][2];
        }
        if (dyn_a) {
            TA_tot[0] += dl * rxnA[i][0]; TA_tot[1] += dl * rxnA[i][1]; TA_tot[2] += dl * rxnA[i][2];
        }
    }
    if (dyn_b) {
        real_t dwb[3];
        uf_mat3_mul_vec(ost.Iw + eb_i * 9, TB_tot, dwb);
#if UF_SPLIT_IMPULSE
        if (pseudo) {
            ost.vp[eb_i * 3 + 0] += im_b * P_tot[0]; ost.vp[eb_i * 3 + 1] += im_b * P_tot[1]; ost.vp[eb_i * 3 + 2] += im_b * P_tot[2];
            ost.wp[eb_i * 3 + 0] += dwb[0];          ost.wp[eb_i * 3 + 1] += dwb[1];          ost.wp[eb_i * 3 + 2] += dwb[2];
        } else
#endif
        {
            ost.v[eb_i * 3 + 0] += im_b * P_tot[0]; ost.v[eb_i * 3 + 1] += im_b * P_tot[1]; ost.v[eb_i * 3 + 2] += im_b * P_tot[2];
            ost.w[eb_i * 3 + 0] += dwb[0];          ost.w[eb_i * 3 + 1] += dwb[1];          ost.w[eb_i * 3 + 2] += dwb[2];
        }
    }
    if (dyn_a) {
        real_t dwa[3];
        uf_mat3_mul_vec(ost.Iw + ea_i * 9, TA_tot, dwa);
#if UF_SPLIT_IMPULSE
        if (pseudo) {
            ost.vp[ea_i * 3 + 0] -= im_a * P_tot[0]; ost.vp[ea_i * 3 + 1] -= im_a * P_tot[1]; ost.vp[ea_i * 3 + 2] -= im_a * P_tot[2];
            ost.wp[ea_i * 3 + 0] -= dwa[0];          ost.wp[ea_i * 3 + 1] -= dwa[1];          ost.wp[ea_i * 3 + 2] -= dwa[2];
        } else
#endif
        {
            ost.v[ea_i * 3 + 0] -= im_a * P_tot[0]; ost.v[ea_i * 3 + 1] -= im_a * P_tot[1]; ost.v[ea_i * 3 + 2] -= im_a * P_tot[2];
            ost.w[ea_i * 3 + 0] -= dwa[0];          ost.w[ea_i * 3 + 1] -= dwa[1];          ost.w[ea_i * 3 + 2] -= dwa[2];
        }
    }
}

__device__ __noinline__ void uf_solve_obj_manifold_friction_patch(
    UfWs w, int c0, int m, real_t eps_reg, UfObjState& ost
) {
    int ea_t = (int)UWA(w, UCO(c0, UC_EA_TYPE));
    int ea_i = (int)UWA(w, UCO(c0, UC_EA_ID));
    int eb_t = (int)UWA(w, UCO(c0, UC_EB_TYPE));
    int eb_i = (int)UWA(w, UCO(c0, UC_EB_ID));
    bool dyn_a = (ea_t == ENT_OBJ) && (UF_OBJ_INV_M[ea_i] > R(0.0));
    bool dyn_b = (eb_t == ENT_OBJ) && (UF_OBJ_INV_M[eb_i] > R(0.0));
    if (!dyn_a && !dyn_b) return;

    real_t p[4][3], rA[4][3], rB[4][3], t1[4][3], t2[4][3];
    real_t ln[4], mu_i[4], P_old[4][3];
    real_t L_N = R(0.0);
    for (int i = 0; i < m; ++i) {
        int c = c0 + i;
        for (int k = 0; k < 3; ++k) {
            p[i][k]  = UWA(w, UCO(c, UC_P  + k));
            rA[i][k] = UWA(w, UCO(c, UC_RA + k));
            rB[i][k] = UWA(w, UCO(c, UC_RB + k));
            t1[i][k] = UWA(w, UCO(c, UC_T1 + k));
            t2[i][k] = UWA(w, UCO(c, UC_T2 + k));
        }
        ln[i] = r_max(UWA(w, UCO(c, UC_LAM + 0)), R(0.0));
        mu_i[i] = UWA(w, UCO(c, UC_MU));
        L_N += ln[i];
        real_t l1_o = UWA(w, UCO(c, UC_LAM + 1));
        real_t l2_o = UWA(w, UCO(c, UC_LAM + 2));
        for (int k = 0; k < 3; ++k) {
            P_old[i][k] = l1_o * t1[i][k] + l2_o * t2[i][k];
        }
    }

    real_t im_b = dyn_b ? UF_OBJ_INV_M[eb_i] : R(0.0);
    real_t im_a = dyn_a ? UF_OBJ_INV_M[ea_i] : R(0.0);

    if (L_N <= EPS_NORM) {
        real_t P_tot[3] = {R(0.0), R(0.0), R(0.0)};
        real_t TB_tot[3] = {R(0.0), R(0.0), R(0.0)};
        real_t TA_tot[3] = {R(0.0), R(0.0), R(0.0)};
        for (int i = 0; i < m; ++i) {
            UWA(w, UCO(c0 + i, UC_LAM + 1)) = R(0.0);
            UWA(w, UCO(c0 + i, UC_LAM + 2)) = R(0.0);
            real_t dP[3] = {-P_old[i][0], -P_old[i][1], -P_old[i][2]};
            for (int k = 0; k < 3; ++k) P_tot[k] += dP[k];
            if (dyn_b) {
                real_t cb[3]; cross3(rB[i], dP, cb);
                for (int k = 0; k < 3; ++k) TB_tot[k] += cb[k];
            }
            if (dyn_a) {
                real_t ca[3]; cross3(rA[i], dP, ca);
                for (int k = 0; k < 3; ++k) TA_tot[k] += ca[k];
            }
        }
        if (dyn_b) {
            real_t dwb[3]; uf_mat3_mul_vec(ost.Iw + eb_i * 9, TB_tot, dwb);
            for (int k = 0; k < 3; ++k) { ost.v[eb_i * 3 + k] += im_b * P_tot[k]; ost.w[eb_i * 3 + k] += dwb[k]; }
        }
        if (dyn_a) {
            real_t dwa[3]; uf_mat3_mul_vec(ost.Iw + ea_i * 9, TA_tot, dwa);
            for (int k = 0; k < 3; ++k) { ost.v[ea_i * 3 + k] -= im_a * P_tot[k]; ost.w[ea_i * 3 + k] -= dwa[k]; }
        }
        return;
    }

    real_t n0[3] = {UWA(w, UCO(c0, UC_N)), UWA(w, UCO(c0, UC_N + 1)), UWA(w, UCO(c0, UC_N + 2))};
    real_t t1_0[3] = {t1[0][0], t1[0][1], t1[0][2]};
    real_t t2_0[3] = {t2[0][0], t2[0][1], t2[0][2]};

    real_t wt[4];
    real_t mu_eff = R(0.0);
    real_t p_cop[3] = {R(0.0), R(0.0), R(0.0)};
    real_t rB_cop[3] = {R(0.0), R(0.0), R(0.0)};
    real_t rA_cop[3] = {R(0.0), R(0.0), R(0.0)};
    real_t inv_LN = R(1.0) / L_N;
    for (int i = 0; i < m; ++i) {
        wt[i] = ln[i] * inv_LN;
        mu_eff += wt[i] * mu_i[i];
        for (int k = 0; k < 3; ++k) {
            p_cop[k]  += wt[i] * p[i][k];
            rB_cop[k] += wt[i] * rB[i][k];
            rA_cop[k] += wt[i] * rA[i][k];
        }
    }

    real_t d[4][3], u[4][3];
    real_t R_patch = R(0.0), I_patch = R(0.0);
    real_t P_sum[3] = {R(0.0), R(0.0), R(0.0)};
    real_t L_tw_old = R(0.0);
    for (int i = 0; i < m; ++i) {
        real_t dp[3] = {p[i][0] - p_cop[0], p[i][1] - p_cop[1], p[i][2] - p_cop[2]};
        real_t dn = dot3(dp, n0);
        for (int k = 0; k < 3; ++k) d[i][k] = dp[k] - dn * n0[k];
        cross3(n0, d[i], u[i]);
        real_t d_n2 = dot3(d[i], d[i]);
        R_patch += wt[i] * r_sqrt(d_n2);
        I_patch += wt[i] * d_n2;
        for (int k = 0; k < 3; ++k) P_sum[k] += P_old[i][k];
        real_t cr[3];
        cross3(d[i], P_old[i], cr);
        L_tw_old += dot3(cr, n0);
    }

    real_t Lt1_old = dot3(P_sum, t1_0);
    real_t Lt2_old = dot3(P_sum, t2_0);

    real_t vt1 = R(0.0), vt2 = R(0.0);
    if (dyn_b) {
        real_t wxr[3]; cross3(ost.w + eb_i * 3, rB_cop, wxr);
        real_t vb[3] = {ost.v[eb_i * 3 + 0] + wxr[0], ost.v[eb_i * 3 + 1] + wxr[1], ost.v[eb_i * 3 + 2] + wxr[2]};
        vt1 += dot3(vb, t1_0); vt2 += dot3(vb, t2_0);
    }
    if (dyn_a) {
        real_t wxr[3]; cross3(ost.w + ea_i * 3, rA_cop, wxr);
        real_t va[3] = {ost.v[ea_i * 3 + 0] + wxr[0], ost.v[ea_i * 3 + 1] + wxr[1], ost.v[ea_i * 3 + 2] + wxr[2]};
        vt1 -= dot3(va, t1_0); vt2 -= dot3(va, t2_0);
    }

    real_t W6[6] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    if (dyn_b) uf_obj_delassus_add(eb_i, rB_cop, n0, t1_0, t2_0, ost, W6);
    if (dyn_a) uf_obj_delassus_add(ea_i, rA_cop, n0, t1_0, t2_0, ost, W6);
    real_t w11 = W6[3] + eps_reg;
    real_t w12 = W6[4];
    real_t w22 = W6[5] + eps_reg;

    real_t cap_lin = mu_eff * L_N;
    real_t Lt1_new = R(0.0), Lt2_new = R(0.0);
    if (cap_lin > EPS_NORM) {
        uf_solve_2x2_cone(w11, w12, w22, vt1, vt2, Lt1_old, Lt2_old, cap_lin, Lt1_new, Lt2_new);
    }

    real_t dPt_lin[3] = {
        (Lt1_new - Lt1_old) * t1_0[0] + (Lt2_new - Lt2_old) * t2_0[0],
        (Lt1_new - Lt1_old) * t1_0[1] + (Lt2_new - Lt2_old) * t2_0[1],
        (Lt1_new - Lt1_old) * t1_0[2] + (Lt2_new - Lt2_old) * t2_0[2],
    };
    real_t w_rel_n = R(0.0);
    if (dyn_b) {
        real_t rxp[3], dwb[3];
        cross3(rB_cop, dPt_lin, rxp);
        uf_mat3_mul_vec(ost.Iw + eb_i * 9, rxp, dwb);
        real_t wb_upd[3] = {ost.w[eb_i * 3 + 0] + dwb[0], ost.w[eb_i * 3 + 1] + dwb[1], ost.w[eb_i * 3 + 2] + dwb[2]};
        w_rel_n += dot3(wb_upd, n0);
    }
    if (dyn_a) {
        real_t neg_dP[3] = {-dPt_lin[0], -dPt_lin[1], -dPt_lin[2]};
        real_t rxp[3], dwa[3];
        cross3(rA_cop, neg_dP, rxp);
        uf_mat3_mul_vec(ost.Iw + ea_i * 9, rxp, dwa);
        real_t wa_upd[3] = {ost.w[ea_i * 3 + 0] + dwa[0], ost.w[ea_i * 3 + 1] + dwa[1], ost.w[ea_i * 3 + 2] + dwa[2]};
        w_rel_n -= dot3(wa_upd, n0);
    }

    real_t cap_tw = R_patch * r_max(cap_lin - r_hypot(Lt1_new, Lt2_new), R(0.0));
    real_t L_tw_new = R(0.0);
    if (I_patch > R(1e-10) && cap_tw > EPS_NORM) {
        real_t w_tw = eps_reg;
        if (dyn_b) {
            real_t Iwn[3]; uf_mat3_mul_vec(ost.Iw + eb_i * 9, n0, Iwn);
            w_tw += dot3(n0, Iwn);
        }
        if (dyn_a) {
            real_t Iwn[3]; uf_mat3_mul_vec(ost.Iw + ea_i * 9, n0, Iwn);
            w_tw += dot3(n0, Iwn);
        }
        L_tw_new = r_clamp(L_tw_old - w_rel_n / r_max(w_tw, EPS_PIVOT), -cap_tw, cap_tw);
    }

    real_t P_tot[3] = {R(0.0), R(0.0), R(0.0)};
    real_t TB_tot[3] = {R(0.0), R(0.0), R(0.0)};
    real_t TA_tot[3] = {R(0.0), R(0.0), R(0.0)};
    for (int i = 0; i < m; ++i) {
        real_t tw_fac = (I_patch > R(1e-10)) ? (wt[i] * L_tw_new / I_patch) : R(0.0);
        real_t P_new[3];
        for (int k = 0; k < 3; ++k) {
            P_new[k] = wt[i] * (Lt1_new * t1_0[k] + Lt2_new * t2_0[k]) + tw_fac * u[i][k];
        }
        UWA(w, UCO(c0 + i, UC_LAM + 1)) = dot3(P_new, t1[i]);
        UWA(w, UCO(c0 + i, UC_LAM + 2)) = dot3(P_new, t2[i]);
        real_t dP[3] = {P_new[0] - P_old[i][0], P_new[1] - P_old[i][1], P_new[2] - P_old[i][2]};
        if (dP[0] == R(0.0) && dP[1] == R(0.0) && dP[2] == R(0.0)) continue;
        for (int k = 0; k < 3; ++k) P_tot[k] += dP[k];
        if (dyn_b) {
            real_t cb[3]; cross3(rB[i], dP, cb);
            for (int k = 0; k < 3; ++k) TB_tot[k] += cb[k];
        }
        if (dyn_a) {
            real_t ca[3]; cross3(rA[i], dP, ca);
            for (int k = 0; k < 3; ++k) TA_tot[k] += ca[k];
        }
    }
    if (dyn_b) {
        real_t dwb[3]; uf_mat3_mul_vec(ost.Iw + eb_i * 9, TB_tot, dwb);
        ost.v[eb_i * 3 + 0] += im_b * P_tot[0]; ost.v[eb_i * 3 + 1] += im_b * P_tot[1]; ost.v[eb_i * 3 + 2] += im_b * P_tot[2];
        ost.w[eb_i * 3 + 0] += dwb[0];          ost.w[eb_i * 3 + 1] += dwb[1];          ost.w[eb_i * 3 + 2] += dwb[2];
    }
    if (dyn_a) {
        real_t dwa[3]; uf_mat3_mul_vec(ost.Iw + ea_i * 9, TA_tot, dwa);
        ost.v[ea_i * 3 + 0] -= im_a * P_tot[0]; ost.v[ea_i * 3 + 1] -= im_a * P_tot[1]; ost.v[ea_i * 3 + 2] -= im_a * P_tot[2];
        ost.w[ea_i * 3 + 0] -= dwa[0];          ost.w[ea_i * 3 + 1] -= dwa[1];          ost.w[ea_i * 3 + 2] -= dwa[2];
    }
}
#endif

__device__ __noinline__ real_t uf_solve_point_friction_step(
    UfWs w, int c, bool do_lin, real_t eps_reg, real_t* qdc, UfObjState& ost
) {
    int ea_t = (int)UWA(w, UCO(c, UC_EA_TYPE));
    int ea_i = (int)UWA(w, UCO(c, UC_EA_ID));
    int eb_t = (int)UWA(w, UCO(c, UC_EB_TYPE));
    int eb_i = (int)UWA(w, UCO(c, UC_EB_ID));
    int rs   = (int)UWA(w, UCO(c, UC_RSLOT));
    real_t n[3]  = {UWA(w, UCO(c, UC_N)),  UWA(w, UCO(c, UC_N+1)),  UWA(w, UCO(c, UC_N+2))};
    real_t t1[3] = {UWA(w, UCO(c, UC_T1)), UWA(w, UCO(c, UC_T1+1)), UWA(w, UCO(c, UC_T1+2))};
    real_t t2[3] = {UWA(w, UCO(c, UC_T2)), UWA(w, UCO(c, UC_T2+1)), UWA(w, UCO(c, UC_T2+2))};
    real_t rA[3] = {UWA(w, UCO(c, UC_RA)), UWA(w, UCO(c, UC_RA+1)), UWA(w, UCO(c, UC_RA+2))};
    real_t rB[3] = {UWA(w, UCO(c, UC_RB)), UWA(w, UCO(c, UC_RB+1)), UWA(w, UCO(c, UC_RB+2))};
    real_t ln_new = UWA(w, UCO(c, UC_LAM));
#if UF_NV_RAW > 0
    int r0 = UF_MEQ + UF_CONDIM * rs;
    const bool single_rob = (ea_t == ENT_ROBOT) != (eb_t == ENT_ROBOT);
    const int rob_b = (eb_t == ENT_ROBOT) ? eb_i : ea_i;
#endif
    real_t max_d = R(0.0);

#if UF_ELLIPTIC_CONE && UF_CONDIM >= 4
    real_t mu_v = UWA(w, UCO(c, UC_MU));
    real_t tmu_v = UWA(w, UCO(c, UC_TMU));
    real_t l1_old = UWA(w, UCO(c, UC_LAM + 1));
    real_t l2_old = UWA(w, UCO(c, UC_LAM + 2));
    real_t t1n = l1_old, t2n = l2_old;
    real_t ls_old = UWA(w, UCO(c, UC_LAMANG + 0));
    real_t ls_new = R(0.0);
#if UF_CONDIM >= 6
    real_t rmu_v = UWA(w, UCO(c, UC_RMU));
    real_t lr1_old = UWA(w, UCO(c, UC_LAMANG + 1));
    real_t lr2_old = UWA(w, UCO(c, UC_LAMANG + 2));
    real_t lr1_new = R(0.0), lr2_new = R(0.0);
#endif
    if (ln_new > EPS_NORM) {
        if (do_lin) {
            t1n = R(0.0); t2n = R(0.0);
            if (mu_v > EPS_NORM) {
                real_t vt1 = R(0.0), vt2 = R(0.0);
#if UF_NV_RAW > 0
                if (rs >= 0) {
                    if (single_rob) {
                        vt1 += uf_row_dot_sparse(w, r0 + 1, qdc, rob_b);
                        vt2 += uf_row_dot_sparse(w, r0 + 2, qdc, rob_b);
                    } else {
                        vt1 += uf_row_dot(w, r0 + 1, qdc);
                        vt2 += uf_row_dot(w, r0 + 2, qdc);
                    }
                }
#endif
#if UF_NOBJ_RAW > 0
                if (eb_t == ENT_OBJ) {
                    real_t wxr[3]; cross3(ost.w + eb_i * 3, rB, wxr);
                    real_t vb[3] = {ost.v[eb_i*3+0] + wxr[0], ost.v[eb_i*3+1] + wxr[1], ost.v[eb_i*3+2] + wxr[2]};
                    vt1 += dot3(vb, t1); vt2 += dot3(vb, t2);
                }
                if (ea_t == ENT_OBJ) {
                    real_t wxr[3]; cross3(ost.w + ea_i * 3, rA, wxr);
                    real_t va[3] = {ost.v[ea_i*3+0] + wxr[0], ost.v[ea_i*3+1] + wxr[1], ost.v[ea_i*3+2] + wxr[2]};
                    vt1 -= dot3(va, t1); vt2 -= dot3(va, t2);
                }
#endif
                real_t w11 = UWA(w, UCO(c, UC_W + 3)) + eps_reg;
                real_t w12 = UWA(w, UCO(c, UC_W + 4));
                real_t w22 = UWA(w, UCO(c, UC_W + 5)) + eps_reg;
                uf_solve_2x2_cone(w11, w12, w22, vt1, vt2, l1_old, l2_old, R(1e30), t1n, t2n);
            }
        }
        if (tmu_v > EPS_NORM) {
            real_t ws_rel = R(0.0);
#if UF_NV_RAW > 0
            if (rs >= 0) ws_rel += single_rob ? uf_row_dot_sparse(w, r0 + 3, qdc, rob_b) : uf_row_dot(w, r0 + 3, qdc);
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ) ws_rel += dot3(ost.w + eb_i * 3, n);
            if (ea_t == ENT_OBJ) ws_rel -= dot3(ost.w + ea_i * 3, n);
#endif
            real_t wss = r_max(UWA(w, UCO(c, UC_WANG + 0)) + eps_reg, EPS_PIVOT);
            ls_new = ls_old - ws_rel / wss;
        }
#if UF_CONDIM >= 6
        if (rmu_v > EPS_NORM) {
            real_t wr1 = R(0.0), wr2 = R(0.0);
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) {
                    wr1 += uf_row_dot_sparse(w, r0 + 4, qdc, rob_b);
                    wr2 += uf_row_dot_sparse(w, r0 + 5, qdc, rob_b);
                } else {
                    wr1 += uf_row_dot(w, r0 + 4, qdc);
                    wr2 += uf_row_dot(w, r0 + 5, qdc);
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ) { wr1 += dot3(ost.w + eb_i * 3, t1); wr2 += dot3(ost.w + eb_i * 3, t2); }
            if (ea_t == ENT_OBJ) { wr1 -= dot3(ost.w + ea_i * 3, t1); wr2 -= dot3(ost.w + ea_i * 3, t2); }
#endif
            real_t w11 = UWA(w, UCO(c, UC_WANG + 1)) + eps_reg;
            real_t w12 = UWA(w, UCO(c, UC_WANG + 2));
            real_t w22 = UWA(w, UCO(c, UC_WANG + 3)) + eps_reg;
            uf_solve_2x2_cone(w11, w12, w22, wr1, wr2, lr1_old, lr2_old, R(1e30), lr1_new, lr2_new);
        }
#endif
        if (do_lin) {
            real_t q2 = R(0.0);
            if (mu_v > EPS_NORM)  q2 += (t1n * t1n + t2n * t2n) / (mu_v * mu_v);
            if (tmu_v > EPS_NORM) q2 += (ls_new * ls_new) / (tmu_v * tmu_v);
#if UF_CONDIM >= 6
            if (rmu_v > EPS_NORM) q2 += (lr1_new * lr1_new + lr2_new * lr2_new) / (rmu_v * rmu_v);
#endif
            real_t q_ell = r_sqrt(q2);
            if (q_ell > ln_new && q_ell > EPS_NORM) {
                real_t sc = ln_new / q_ell;
                t1n *= sc; t2n *= sc; ls_new *= sc;
#if UF_CONDIM >= 6
                lr1_new *= sc; lr2_new *= sc;
#endif
            }
        } else {
            real_t tan_used = (mu_v > EPS_NORM) ? ((t1n * t1n + t2n * t2n) / (mu_v * mu_v)) : R(0.0);
            real_t rem_ln = r_sqrt(r_max(ln_new * ln_new - tan_used, R(0.0)));
            real_t qa2 = R(0.0);
            if (tmu_v > EPS_NORM) qa2 += (ls_new * ls_new) / (tmu_v * tmu_v);
#if UF_CONDIM >= 6
            if (rmu_v > EPS_NORM) qa2 += (lr1_new * lr1_new + lr2_new * lr2_new) / (rmu_v * rmu_v);
#endif
            real_t qa_ell = r_sqrt(qa2);
            if (qa_ell > rem_ln && qa_ell > EPS_NORM) {
                real_t sc = rem_ln / qa_ell;
                ls_new *= sc;
#if UF_CONDIM >= 6
                lr1_new *= sc; lr2_new *= sc;
#endif
            } else if (rem_ln <= EPS_NORM) {
                ls_new = R(0.0);
#if UF_CONDIM >= 6
                lr1_new = R(0.0); lr2_new = R(0.0);
#endif
            }
        }
    } else if (do_lin) {
        t1n = R(0.0); t2n = R(0.0);
    }
    if (do_lin) {
        real_t dt1 = t1n - l1_old, dt2 = t2n - l2_old;
        if (dt1 != R(0.0) || dt2 != R(0.0)) {
            max_d = r_max(max_d, r_max(r_abs(dt1), r_abs(dt2)));
            UWA(w, UCO(c, UC_LAM + 1)) = t1n;
            UWA(w, UCO(c, UC_LAM + 2)) = t2n;
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) uf_add_row2_scaled_sparse(w, r0 + 1, r0 + 2, dt1, dt2, qdc, rob_b);
                else {
                    for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += dt1 * UWA(w, UZO(r0 + 1, k)) + dt2 * UWA(w, UZO(r0 + 2, k));
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                real_t Pt[3] = {dt1 * t1[0] + dt2 * t2[0], dt1 * t1[1] + dt2 * t2[1], dt1 * t1[2] + dt2 * t2[2]};
                if (eb_t == ENT_OBJ) uf_obj_apply_impulse(eb_i, rB, Pt, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_impulse(ea_i, rA, Pt, R(-1.0), ost);
            }
#endif
        }
    }
    {
        real_t dls = ls_new - ls_old;
        if (dls != R(0.0)) {
            max_d = r_max(max_d, r_abs(dls));
            UWA(w, UCO(c, UC_LAMANG + 0)) = ls_new;
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) uf_add_row_scaled_sparse(w, r0 + 3, dls, qdc, rob_b);
                else { for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += dls * UWA(w, UZO(r0 + 3, k)); }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                real_t Ls[3] = {dls * n[0], dls * n[1], dls * n[2]};
                if (eb_t == ENT_OBJ) uf_obj_apply_ang_impulse(eb_i, Ls, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_ang_impulse(ea_i, Ls, R(-1.0), ost);
            }
#endif
        }
    }
#if UF_CONDIM >= 6
    {
        real_t dr1 = lr1_new - lr1_old, dr2 = lr2_new - lr2_old;
        if (dr1 != R(0.0) || dr2 != R(0.0)) {
            max_d = r_max(max_d, r_max(r_abs(dr1), r_abs(dr2)));
            UWA(w, UCO(c, UC_LAMANG + 1)) = lr1_new;
            UWA(w, UCO(c, UC_LAMANG + 2)) = lr2_new;
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) uf_add_row2_scaled_sparse(w, r0 + 4, r0 + 5, dr1, dr2, qdc, rob_b);
                else {
                    for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += dr1 * UWA(w, UZO(r0 + 4, k)) + dr2 * UWA(w, UZO(r0 + 5, k));
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                real_t Lr[3] = {dr1 * t1[0] + dr2 * t2[0], dr1 * t1[1] + dr2 * t2[1], dr1 * t1[2] + dr2 * t2[2]};
                if (eb_t == ENT_OBJ) uf_obj_apply_ang_impulse(eb_i, Lr, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_ang_impulse(ea_i, Lr, R(-1.0), ost);
            }
#endif
        }
    }
#endif
#else // Standard per-channel friction cone
    if (do_lin) {
        real_t cap = UWA(w, UCO(c, UC_MU)) * ln_new;
        real_t l1 = UWA(w, UCO(c, UC_LAM + 1));
        real_t l2 = UWA(w, UCO(c, UC_LAM + 2));
        real_t t1n = R(0.0), t2n = R(0.0);
        if (cap > EPS_NORM) {
            real_t vt1 = R(0.0), vt2 = R(0.0);
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) {
                    vt1 += uf_row_dot_sparse(w, r0 + 1, qdc, rob_b);
                    vt2 += uf_row_dot_sparse(w, r0 + 2, qdc, rob_b);
                } else {
                    vt1 += uf_row_dot(w, r0 + 1, qdc);
                    vt2 += uf_row_dot(w, r0 + 2, qdc);
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ) {
                real_t wxr[3]; cross3(ost.w + eb_i * 3, rB, wxr);
                real_t vb[3] = {ost.v[eb_i*3+0] + wxr[0], ost.v[eb_i*3+1] + wxr[1], ost.v[eb_i*3+2] + wxr[2]};
                vt1 += dot3(vb, t1); vt2 += dot3(vb, t2);
            }
            if (ea_t == ENT_OBJ) {
                real_t wxr[3]; cross3(ost.w + ea_i * 3, rA, wxr);
                real_t va[3] = {ost.v[ea_i*3+0] + wxr[0], ost.v[ea_i*3+1] + wxr[1], ost.v[ea_i*3+2] + wxr[2]};
                vt1 -= dot3(va, t1); vt2 -= dot3(va, t2);
            }
#endif
            real_t w11 = UWA(w, UCO(c, UC_W + 3)) + eps_reg;
            real_t w12 = UWA(w, UCO(c, UC_W + 4));
            real_t w22 = UWA(w, UCO(c, UC_W + 5)) + eps_reg;
            uf_solve_2x2_cone(w11, w12, w22, vt1, vt2, l1, l2, cap, t1n, t2n);
        }
        real_t dt1 = t1n - l1, dt2 = t2n - l2;
        if (dt1 != R(0.0) || dt2 != R(0.0)) {
            max_d = r_max(max_d, r_max(r_abs(dt1), r_abs(dt2)));
            UWA(w, UCO(c, UC_LAM + 1)) = t1n;
            UWA(w, UCO(c, UC_LAM + 2)) = t2n;
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) {
                    uf_add_row2_scaled_sparse(w, r0 + 1, r0 + 2, dt1, dt2, qdc, rob_b);
                } else {
                    for (int k = 0; k < UF_NV_RAW; ++k) {
                        qdc[k] += dt1 * UWA(w, UZO(r0 + 1, k)) + dt2 * UWA(w, UZO(r0 + 2, k));
                    }
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                real_t Pt[3] = {dt1 * t1[0] + dt2 * t2[0], dt1 * t1[1] + dt2 * t2[1], dt1 * t1[2] + dt2 * t2[2]};
                if (eb_t == ENT_OBJ) uf_obj_apply_impulse(eb_i, rB, Pt, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_impulse(ea_i, rA, Pt, R(-1.0), ost);
            }
#endif
        }
    }

#if UF_CONDIM >= 4
    {
        real_t cap_s = UWA(w, UCO(c, UC_TMU)) * ln_new;
        real_t ls_old = UWA(w, UCO(c, UC_LAMANG + 0));
        real_t ls_new = R(0.0);
        if (cap_s > EPS_NORM) {
            real_t ws_rel = R(0.0);
#if UF_NV_RAW > 0
            if (rs >= 0) ws_rel += single_rob ? uf_row_dot_sparse(w, r0 + 3, qdc, rob_b) : uf_row_dot(w, r0 + 3, qdc);
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ) ws_rel += dot3(ost.w + eb_i * 3, n);
            if (ea_t == ENT_OBJ) ws_rel -= dot3(ost.w + ea_i * 3, n);
#endif
            real_t wss = r_max(UWA(w, UCO(c, UC_WANG + 0)) + eps_reg, EPS_PIVOT);
            ls_new = r_clamp(ls_old - ws_rel / wss, -cap_s, cap_s);
        }
        real_t dls = ls_new - ls_old;
        if (dls != R(0.0)) {
            max_d = r_max(max_d, r_abs(dls));
            UWA(w, UCO(c, UC_LAMANG + 0)) = ls_new;
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) {
                    uf_add_row_scaled_sparse(w, r0 + 3, dls, qdc, rob_b);
                } else {
                    for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += dls * UWA(w, UZO(r0 + 3, k));
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                real_t Ls[3] = {dls * n[0], dls * n[1], dls * n[2]};
                if (eb_t == ENT_OBJ) uf_obj_apply_ang_impulse(eb_i, Ls, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_ang_impulse(ea_i, Ls, R(-1.0), ost);
            }
#endif
        }
    }
#endif

#if UF_CONDIM >= 6
    {
        real_t cap_r = UWA(w, UCO(c, UC_RMU)) * ln_new;
        real_t lr1_old = UWA(w, UCO(c, UC_LAMANG + 1));
        real_t lr2_old = UWA(w, UCO(c, UC_LAMANG + 2));
        real_t lr1_new = R(0.0), lr2_new = R(0.0);
        if (cap_r > EPS_NORM) {
            real_t wr1 = R(0.0), wr2 = R(0.0);
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) {
                    wr1 += uf_row_dot_sparse(w, r0 + 4, qdc, rob_b);
                    wr2 += uf_row_dot_sparse(w, r0 + 5, qdc, rob_b);
                } else {
                    wr1 += uf_row_dot(w, r0 + 4, qdc);
                    wr2 += uf_row_dot(w, r0 + 5, qdc);
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ) { wr1 += dot3(ost.w + eb_i * 3, t1); wr2 += dot3(ost.w + eb_i * 3, t2); }
            if (ea_t == ENT_OBJ) { wr1 -= dot3(ost.w + ea_i * 3, t1); wr2 -= dot3(ost.w + ea_i * 3, t2); }
#endif
            real_t w11 = UWA(w, UCO(c, UC_WANG + 1)) + eps_reg;
            real_t w12 = UWA(w, UCO(c, UC_WANG + 2));
            real_t w22 = UWA(w, UCO(c, UC_WANG + 3)) + eps_reg;
            uf_solve_2x2_cone(w11, w12, w22, wr1, wr2, lr1_old, lr2_old, cap_r, lr1_new, lr2_new);
        }
        real_t dr1 = lr1_new - lr1_old, dr2 = lr2_new - lr2_old;
        if (dr1 != R(0.0) || dr2 != R(0.0)) {
            max_d = r_max(max_d, r_max(r_abs(dr1), r_abs(dr2)));
            UWA(w, UCO(c, UC_LAMANG + 1)) = lr1_new;
            UWA(w, UCO(c, UC_LAMANG + 2)) = lr2_new;
#if UF_NV_RAW > 0
            if (rs >= 0) {
                if (single_rob) {
                    uf_add_row2_scaled_sparse(w, r0 + 4, r0 + 5, dr1, dr2, qdc, rob_b);
                } else {
                    for (int k = 0; k < UF_NV_RAW; ++k) {
                        qdc[k] += dr1 * UWA(w, UZO(r0 + 4, k)) + dr2 * UWA(w, UZO(r0 + 5, k));
                    }
                }
            }
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                real_t Lr[3] = {dr1 * t1[0] + dr2 * t2[0], dr1 * t1[1] + dr2 * t2[1], dr1 * t1[2] + dr2 * t2[2]};
                if (eb_t == ENT_OBJ) uf_obj_apply_ang_impulse(eb_i, Lr, R(1.0), ost);
                if (ea_t == ENT_OBJ) uf_obj_apply_ang_impulse(ea_i, Lr, R(-1.0), ost);
            }
#endif
        }
    }
#endif
#endif // UF_ELLIPTIC_CONE
    return max_d;
}

__device__ __noinline__ void uf_pgs_solve(
    UfWs w, int nc, int nl, int nf, UfDynState& ds, UfObjState& ost
) {
    real_t* qdc = ds.qdc;
    const real_t eps_reg = UF_CFM;
    int m_start[UF_MAX_C], m_len[UF_MAX_C];
    int n_man = uf_build_manifolds(w, nc, m_start, m_len);
    for (int it = 0; it < UF_PGS_ITERS; ++it) {
#if UF_MEQ_RAW > 0
        uf_eq_block(w, qdc);
#endif
        for (int mi = 0; mi < n_man; ++mi) {
            int mb = (it & 1) ? (n_man - 1 - mi) : mi;
            int c0 = m_start[mb];
            int m = m_len[mb];
#if UF_NOBJ_RAW > 0
            if (m >= 2) {
                real_t bias_v[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
                for (int li = 0; li < m; ++li) bias_v[li] = UWA(w, UCO(c0 + li, UC_BIAS));
                uf_solve_obj_manifold_normal_block(w, c0, m, UC_LAM, bias_v, eps_reg, false, ost);
                uf_solve_obj_manifold_friction_patch(w, c0, m, eps_reg, ost);
            } else
#endif
            {
                int c = c0;
                int ea_t = (int)UWA(w, UCO(c, UC_EA_TYPE));
                int ea_i = (int)UWA(w, UCO(c, UC_EA_ID));
                int eb_t = (int)UWA(w, UCO(c, UC_EB_TYPE));
                int eb_i = (int)UWA(w, UCO(c, UC_EB_ID));
                int rs   = (int)UWA(w, UCO(c, UC_RSLOT));
                real_t n[3]  = {UWA(w, UCO(c, UC_N)),  UWA(w, UCO(c, UC_N+1)),  UWA(w, UCO(c, UC_N+2))};
                real_t rA[3] = {UWA(w, UCO(c, UC_RA)), UWA(w, UCO(c, UC_RA+1)), UWA(w, UCO(c, UC_RA+2))};
                real_t rB[3] = {UWA(w, UCO(c, UC_RB)), UWA(w, UCO(c, UC_RB+1)), UWA(w, UCO(c, UC_RB+2))};

                real_t vn = R(0.0);
#if UF_NV_RAW > 0
                int r0 = UF_MEQ + UF_CONDIM * rs;
                const bool single_rob = (ea_t == ENT_ROBOT) != (eb_t == ENT_ROBOT);
                const int rob_b = (eb_t == ENT_ROBOT) ? eb_i : ea_i;
                if (rs >= 0) vn += single_rob ? uf_row_dot_sparse(w, r0, qdc, rob_b) : uf_row_dot(w, r0, qdc);
#endif
#if UF_NOBJ_RAW > 0
                if (eb_t == ENT_OBJ) {
                    real_t wxr[3]; cross3(ost.w + eb_i * 3, rB, wxr);
                    real_t vb[3] = {ost.v[eb_i*3+0] + wxr[0], ost.v[eb_i*3+1] + wxr[1], ost.v[eb_i*3+2] + wxr[2]};
                    vn += dot3(vb, n);
                }
                if (ea_t == ENT_OBJ) {
                    real_t wxr[3]; cross3(ost.w + ea_i * 3, rA, wxr);
                    real_t va[3] = {ost.v[ea_i*3+0] + wxr[0], ost.v[ea_i*3+1] + wxr[1], ost.v[ea_i*3+2] + wxr[2]};
                    vn -= dot3(va, n);
                }
#endif
                real_t lam_n = UWA(w, UCO(c, UC_LAM));
                real_t r_c = UWA(w, UCO(c, UC_R));
                real_t w00 = UWA(w, UCO(c, UC_W + 0)) + r_c;
#if UF_USE_SOLREF
                real_t ln_new = r_max(lam_n + (UWA(w, UCO(c, UC_BIAS)) - vn - r_c * lam_n) / w00, R(0.0));
#else
                real_t ln_new = r_max(lam_n + (UWA(w, UCO(c, UC_BIAS)) - vn) / w00, R(0.0));
#endif
                real_t dn = ln_new - lam_n;
                if (dn != R(0.0)) {
                    UWA(w, UCO(c, UC_LAM)) = ln_new;
#if UF_NV_RAW > 0
                    if (rs >= 0) {
                        if (single_rob) {
                            uf_add_row_scaled_sparse(w, r0, dn, qdc, rob_b);
                        } else {
                            for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += dn * UWA(w, UZO(r0, k));
                        }
                    }
#endif
#if UF_NOBJ_RAW > 0
                    if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                        real_t Pn[3] = {dn * n[0], dn * n[1], dn * n[2]};
                        if (eb_t == ENT_OBJ) uf_obj_apply_impulse(eb_i, rB, Pn, R(1.0), ost);
                        if (ea_t == ENT_OBJ) uf_obj_apply_impulse(ea_i, rA, Pn, R(-1.0), ost);
                    }
#endif
                }
            }

            for (int li = 0; li < m; ++li) {
                int c = (m >= 2 && (it & 1)) ? (c0 + m - 1 - li) : (c0 + li);
                (void)uf_solve_point_friction_step(w, c, (m < 2), eps_reg, qdc, ost);
            }
        }
#if UF_NLIM_RAW > 0 && UF_NV_RAW > 0
        for (int l = 0; l < nl; ++l) {
            int rl = UF_MEQ + UF_CONDIM * UF_MAX_RC + l;
            int dof = (int)UWA(w, ULO(l, 0));
            int b_lim = (int)UWA(w, ULO(l, 5));
            real_t sgn = UWA(w, ULO(l, 1));
            real_t vl = (dof >= 0) ? (sgn * qdc[dof]) : uf_row_dot_sparse(w, rl, qdc, b_lim);
            real_t lam = UWA(w, ULO(l, 4));
            real_t ln = r_max(lam + (UWA(w, ULO(l, 2)) - vl) / (UWA(w, ULO(l, 3)) + eps_reg), R(0.0));
            real_t dl = ln - lam;
            if (dl != R(0.0)) {
                UWA(w, ULO(l, 4)) = ln;
                uf_add_row_scaled_sparse(w, rl, dl, qdc, b_lim);
            }
        }
#endif
#if UF_NFRIC_RAW > 0 && UF_NV_RAW > 0
        for (int f = 0; f < nf; ++f) {
            int dof = (int)UWA(w, UFRO(f, 0));
            real_t cap_f = UWA(w, UFRO(f, 1));
            real_t wff = UWA(w, UFRO(f, 2)) + eps_reg;
            real_t lam = UWA(w, UFRO(f, 3));
            real_t ln = r_clamp(lam - qdc[dof] / wff, -cap_f, cap_f);
            real_t df = ln - lam;
            if (df != R(0.0)) {
                UWA(w, UFRO(f, 3)) = ln;
                int rf = UF_MEQ + UF_CONDIM * UF_MAX_RC + UF_NLIM_ALLOC + f;
                uf_add_row_scaled_sparse(w, rf, df, qdc, UF_DOF_BODY[dof]);
            }
        }
#endif
    }
#if UF_MEQ_RAW > 0
    uf_eq_block(w, qdc);
#endif
}

#if UF_NOSLIP_ITERS > 0
__device__ __noinline__ void uf_noslip_solve(
    UfWs w, int nc, int nl, int nf, UfDynState& ds, UfObjState& ost
) {
    real_t* qdc = ds.qdc;
    const real_t eps_reg = UF_CFM;
    int m_start[UF_MAX_C], m_len[UF_MAX_C];
    int n_man = uf_build_manifolds(w, nc, m_start, m_len);
    for (int it = 0; it < UF_NOSLIP_ITERS; ++it) {
        real_t max_d = R(0.0);
        for (int mi = 0; mi < n_man; ++mi) {
            int mb = (it & 1) ? (n_man - 1 - mi) : mi;
            int c0 = m_start[mb];
            int m = m_len[mb];
#if UF_NOBJ_RAW > 0
            if (m >= 2) {
                real_t o1[4], o2[4];
                for (int li = 0; li < m; ++li) {
                    o1[li] = UWA(w, UCO(c0 + li, UC_LAM + 1));
                    o2[li] = UWA(w, UCO(c0 + li, UC_LAM + 2));
                }
                uf_solve_obj_manifold_friction_patch(w, c0, m, R(0.0), ost);
                for (int li = 0; li < m; ++li) {
                    max_d = r_max(max_d, r_abs(UWA(w, UCO(c0 + li, UC_LAM + 1)) - o1[li]));
                    max_d = r_max(max_d, r_abs(UWA(w, UCO(c0 + li, UC_LAM + 2)) - o2[li]));
                }
            }
#endif
            for (int li = 0; li < m; ++li) {
                int c = (m >= 2 && (it & 1)) ? (c0 + m - 1 - li) : (c0 + li);
                real_t dm = uf_solve_point_friction_step(w, c, (m < 2), R(0.0), qdc, ost);
                max_d = r_max(max_d, dm);
            }
            // Re-project normal complementarity (lam_n >= 0) so post-noslip velocities do not penetrate
#if UF_NOBJ_RAW > 0
            if (m >= 2) {
                real_t on[4], bias_v[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
                for (int li = 0; li < m; ++li) {
                    on[li] = UWA(w, UCO(c0 + li, UC_LAM));
                    bias_v[li] = UWA(w, UCO(c0 + li, UC_BIAS));
                }
                uf_solve_obj_manifold_normal_block(w, c0, m, UC_LAM, bias_v, eps_reg, false, ost);
                for (int li = 0; li < m; ++li) {
                    max_d = r_max(max_d, r_abs(UWA(w, UCO(c0 + li, UC_LAM)) - on[li]));
                }
            } else
#endif
            {
                int c = c0;
                int ea_t = (int)UWA(w, UCO(c, UC_EA_TYPE));
                int ea_i = (int)UWA(w, UCO(c, UC_EA_ID));
                int eb_t = (int)UWA(w, UCO(c, UC_EB_TYPE));
                int eb_i = (int)UWA(w, UCO(c, UC_EB_ID));
                int rs   = (int)UWA(w, UCO(c, UC_RSLOT));
                real_t n[3]  = {UWA(w, UCO(c, UC_N)),  UWA(w, UCO(c, UC_N+1)),  UWA(w, UCO(c, UC_N+2))};
                real_t rA[3] = {UWA(w, UCO(c, UC_RA)), UWA(w, UCO(c, UC_RA+1)), UWA(w, UCO(c, UC_RA+2))};
                real_t rB[3] = {UWA(w, UCO(c, UC_RB)), UWA(w, UCO(c, UC_RB+1)), UWA(w, UCO(c, UC_RB+2))};

                real_t vn = R(0.0);
#if UF_NV_RAW > 0
                int r0 = UF_MEQ + UF_CONDIM * rs;
                const bool single_rob = (ea_t == ENT_ROBOT) != (eb_t == ENT_ROBOT);
                const int rob_b = (eb_t == ENT_ROBOT) ? eb_i : ea_i;
                if (rs >= 0) vn += single_rob ? uf_row_dot_sparse(w, r0, qdc, rob_b) : uf_row_dot(w, r0, qdc);
#endif
#if UF_NOBJ_RAW > 0
                if (eb_t == ENT_OBJ) {
                    real_t wxr[3]; cross3(ost.w + eb_i * 3, rB, wxr);
                    real_t vb[3] = {ost.v[eb_i*3+0] + wxr[0], ost.v[eb_i*3+1] + wxr[1], ost.v[eb_i*3+2] + wxr[2]};
                    vn += dot3(vb, n);
                }
                if (ea_t == ENT_OBJ) {
                    real_t wxr[3]; cross3(ost.w + ea_i * 3, rA, wxr);
                    real_t va[3] = {ost.v[ea_i*3+0] + wxr[0], ost.v[ea_i*3+1] + wxr[1], ost.v[ea_i*3+2] + wxr[2]};
                    vn -= dot3(va, n);
                }
#endif
                real_t lam_n = UWA(w, UCO(c, UC_LAM));
                real_t r_c = UWA(w, UCO(c, UC_R));
                real_t w00 = UWA(w, UCO(c, UC_W + 0)) + r_c;
#if UF_USE_SOLREF
                real_t ln_new = r_max(lam_n + (UWA(w, UCO(c, UC_BIAS)) - vn - r_c * lam_n) / w00, R(0.0));
#else
                real_t ln_new = r_max(lam_n + (UWA(w, UCO(c, UC_BIAS)) - vn) / w00, R(0.0));
#endif
                real_t dn = ln_new - lam_n;
                if (dn != R(0.0)) {
                    max_d = r_max(max_d, r_abs(dn));
                    UWA(w, UCO(c, UC_LAM)) = ln_new;
#if UF_NV_RAW > 0
                    if (rs >= 0) {
                        if (single_rob) {
                            uf_add_row_scaled_sparse(w, r0, dn, qdc, rob_b);
                        } else {
                            for (int k = 0; k < UF_NV_RAW; ++k) qdc[k] += dn * UWA(w, UZO(r0, k));
                        }
                    }
#endif
#if UF_NOBJ_RAW > 0
                    if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                        real_t Pn[3] = {dn * n[0], dn * n[1], dn * n[2]};
                        if (eb_t == ENT_OBJ) uf_obj_apply_impulse(eb_i, rB, Pn, R(1.0), ost);
                        if (ea_t == ENT_OBJ) uf_obj_apply_impulse(ea_i, rA, Pn, R(-1.0), ost);
                    }
#endif
                }
            }
        }
#if UF_NLIM_RAW > 0 && UF_NV_RAW > 0
        for (int l = 0; l < nl; ++l) {
            int rl = UF_MEQ + UF_CONDIM * UF_MAX_RC + l;
            int dof = (int)UWA(w, ULO(l, 0));
            int b_lim = (int)UWA(w, ULO(l, 5));
            real_t sgn = UWA(w, ULO(l, 1));
            real_t vl = (dof >= 0) ? (sgn * qdc[dof]) : uf_row_dot_sparse(w, rl, qdc, b_lim);
            real_t lam = UWA(w, ULO(l, 4));
            real_t ln = r_max(lam + (UWA(w, ULO(l, 2)) - vl) / (UWA(w, ULO(l, 3)) + eps_reg), R(0.0));
            real_t dl = ln - lam;
            if (dl != R(0.0)) {
                max_d = r_max(max_d, r_abs(dl));
                UWA(w, ULO(l, 4)) = ln;
                uf_add_row_scaled_sparse(w, rl, dl, qdc, b_lim);
            }
        }
#endif
#if UF_NFRIC_RAW > 0 && UF_NV_RAW > 0
        for (int f = 0; f < nf; ++f) {
            int dof = (int)UWA(w, UFRO(f, 0));
            real_t cap_f = UWA(w, UFRO(f, 1));
            real_t wff = r_max(UWA(w, UFRO(f, 2)), EPS_PIVOT);
            real_t lam = UWA(w, UFRO(f, 3));
            real_t ln = r_clamp(lam - qdc[dof] / wff, -cap_f, cap_f);
            real_t df = ln - lam;
            if (df != R(0.0)) {
                max_d = r_max(max_d, r_abs(df));
                UWA(w, UFRO(f, 3)) = ln;
                int rf = UF_MEQ + UF_CONDIM * UF_MAX_RC + UF_NLIM_ALLOC + f;
                uf_add_row_scaled_sparse(w, rf, df, qdc, UF_DOF_BODY[dof]);
            }
        }
#endif
#if UF_MEQ_RAW > 0
        uf_eq_block(w, qdc);
#endif
        if (max_d < UF_NOSLIP_TOL) break;
    }
#if UF_MEQ_RAW > 0
    uf_eq_block(w, qdc);
#endif
}
#endif

#if UF_SPLIT_IMPULSE
__device__ __noinline__ void uf_split_impulse_solve(
    UfWs w, int nc, real_t inv_h, UfDynState& ds, UfObjState& ost
) {
#if UF_NV_RAW > 0
    for (int k = 0; k < UF_NV_RAW; ++k) ds.qdp[k] = R(0.0);
#endif
#if UF_NOBJ_RAW > 0
    for (int k = 0; k < UF_NOBJ_RAW * 3; ++k) { ost.vp[k] = R(0.0); ost.wp[k] = R(0.0); }
#endif
    bool any_pen = false;
    for (int c = 0; c < nc; ++c) {
        UWA(w, UCO(c, UC_LAMP)) = R(0.0);
        if (UWA(w, UCO(c, UC_PEN)) > R(1e-7)) any_pen = true;
    }
    if (!any_pen || !(UF_ERP > R(0.0))) return;

    const real_t eps_reg = UF_CFM;
    const real_t erp_s = r_clamp(R(2.0) * UF_ERP, UF_ERP, R(0.5));
    const real_t max_sv = r_max(UF_MAX_BAUM, R(10.0));
    int m_start[UF_MAX_C], m_len[UF_MAX_C];
    int n_man = uf_build_manifolds(w, nc, m_start, m_len);
    for (int it = 0; it < UF_SPLIT_ITERS; ++it) {
#if UF_MEQ_RAW > 0
        uf_eq_project_vel(w, ds.qdp);
#endif
        for (int mi = 0; mi < n_man; ++mi) {
            int mb = (it & 1) ? (n_man - 1 - mi) : mi;
            int c0 = m_start[mb];
            int m = m_len[mb];
#if UF_NOBJ_RAW > 0
            if (m >= 2) {
                bool man_pen = false;
                real_t bias_p[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
                for (int li = 0; li < m; ++li) {
                    real_t pen = UWA(w, UCO(c0 + li, UC_PEN));
                    if (pen > R(1e-7)) {
                        man_pen = true;
                        bias_p[li] = r_min(erp_s * pen * inv_h, max_sv);
                    } else {
                        bias_p[li] = r_min(pen * inv_h, R(0.0));
                    }
                }
                if (man_pen) {
                    uf_solve_obj_manifold_normal_block(w, c0, m, UC_LAMP, bias_p, eps_reg, true, ost);
                }
                continue;
            }
#endif
            int c = c0;
            real_t pen = UWA(w, UCO(c, UC_PEN));
            if (pen <= R(1e-7)) continue;
            real_t bias_p = r_min(erp_s * pen * inv_h, max_sv);
            int ea_t = (int)UWA(w, UCO(c, UC_EA_TYPE));
            int ea_i = (int)UWA(w, UCO(c, UC_EA_ID));
            int eb_t = (int)UWA(w, UCO(c, UC_EB_TYPE));
            int eb_i = (int)UWA(w, UCO(c, UC_EB_ID));
            int rs   = (int)UWA(w, UCO(c, UC_RSLOT));
            real_t n[3]  = {UWA(w, UCO(c, UC_N)),  UWA(w, UCO(c, UC_N+1)),  UWA(w, UCO(c, UC_N+2))};
            real_t rA[3] = {UWA(w, UCO(c, UC_RA)), UWA(w, UCO(c, UC_RA+1)), UWA(w, UCO(c, UC_RA+2))};
            real_t rB[3] = {UWA(w, UCO(c, UC_RB)), UWA(w, UCO(c, UC_RB+1)), UWA(w, UCO(c, UC_RB+2))};
            real_t vnp = R(0.0);
#if UF_NV_RAW > 0
            int r0 = UF_MEQ + UF_CONDIM * rs;
            const bool single_rob = (ea_t == ENT_ROBOT) != (eb_t == ENT_ROBOT);
            const int rob_b = (eb_t == ENT_ROBOT) ? eb_i : ea_i;
            if (rs >= 0) vnp += single_rob ? uf_row_dot_sparse(w, r0, ds.qdp, rob_b) : uf_row_dot(w, r0, ds.qdp);
#endif
#if UF_NOBJ_RAW > 0
            if (eb_t == ENT_OBJ) {
                real_t wxr[3]; cross3(ost.wp + eb_i * 3, rB, wxr);
                real_t vb[3] = {ost.vp[eb_i*3+0] + wxr[0], ost.vp[eb_i*3+1] + wxr[1], ost.vp[eb_i*3+2] + wxr[2]};
                vnp += dot3(vb, n);
            }
            if (ea_t == ENT_OBJ) {
                real_t wxr[3]; cross3(ost.wp + ea_i * 3, rA, wxr);
                real_t va[3] = {ost.vp[ea_i*3+0] + wxr[0], ost.vp[ea_i*3+1] + wxr[1], ost.vp[ea_i*3+2] + wxr[2]};
                vnp -= dot3(va, n);
            }
#endif
            real_t lamp_old = UWA(w, UCO(c, UC_LAMP));
            real_t w00 = UWA(w, UCO(c, UC_W + 0)) + UWA(w, UCO(c, UC_R));
            real_t lamp_new = r_max(lamp_old + (bias_p - vnp) / w00, R(0.0));
            real_t dp = lamp_new - lamp_old;
            if (dp != R(0.0)) {
                UWA(w, UCO(c, UC_LAMP)) = lamp_new;
#if UF_NV_RAW > 0
                if (rs >= 0) {
                    if (single_rob) {
                        uf_add_row_scaled_sparse(w, r0, dp, ds.qdp, rob_b);
                    } else {
                        for (int k = 0; k < UF_NV_RAW; ++k) ds.qdp[k] += dp * UWA(w, UZO(r0, k));
                    }
                }
#endif
#if UF_NOBJ_RAW > 0
                if (eb_t == ENT_OBJ || ea_t == ENT_OBJ) {
                    real_t Pp[3] = {dp * n[0], dp * n[1], dp * n[2]};
                    if (eb_t == ENT_OBJ) uf_obj_apply_pseudo_impulse(eb_i, rB, Pp, R(1.0), ost);
                    if (ea_t == ENT_OBJ) uf_obj_apply_pseudo_impulse(ea_i, rA, Pp, R(-1.0), ost);
                }
#endif
            }
        }
    }
#if UF_MEQ_RAW > 0
    uf_eq_project_vel(w, ds.qdp);
#endif
}
#endif // UF_SPLIT_IMPULSE

// ===========================================================================
// Flexible Beam Interior Node Monolithic Contact (SDF / BVH / Obj / Self-C2)
// ===========================================================================
#if UF_HAS_BEAMS && (UF_ENABLE_BEAM_CONTACT || UF_ENABLE_BEAM_SELF_CONTACT)
__device__ __forceinline__ void uf_beam_node_contact_accum(
    const real_t xw[3], const real_t vw[3], real_t r_node, real_t pen,
    const real_t n_in[3], int obj_id,
    real_t k_c, real_t c_c, real_t mu_c, real_t h,
    UfObjState& ost, real_t D_cur[36], real_t r_cur[6]
) {
    if (pen <= R(0.0) || k_c <= R(0.0)) return;
    real_t n[3];
    unit3(n_in, n);

    real_t v_obs[3] = {R(0.0), R(0.0), R(0.0)};
    real_t r_o[3] = {R(0.0), R(0.0), R(0.0)};
    real_t w_obs_n = R(0.0);
    bool dyn_obj = false;
#if UF_NOBJ_RAW > 0
    if (obj_id >= 0 && UF_OBJ_INV_M[obj_id] > R(0.0)) {
        dyn_obj = true;
        real_t off_s = r_node - R(0.5) * pen;
        real_t cp[3] = {xw[0] - off_s * n[0], xw[1] - off_s * n[1], xw[2] - off_s * n[2]};
        r_o[0] = cp[0] - ost.p[obj_id * 3 + 0];
        r_o[1] = cp[1] - ost.p[obj_id * 3 + 1];
        r_o[2] = cp[2] - ost.p[obj_id * 3 + 2];
        real_t wxr[3];
        cross3(ost.w + obj_id * 3, r_o, wxr);
        v_obs[0] = ost.v[obj_id * 3 + 0] + wxr[0];
        v_obs[1] = ost.v[obj_id * 3 + 1] + wxr[1];
        v_obs[2] = ost.v[obj_id * 3 + 2] + wxr[2];
        real_t rxn[3], Irxn[3];
        cross3(r_o, n, rxn);
        uf_mat3_mul_vec(ost.Iw + obj_id * 9, rxn, Irxn);
        w_obs_n = UF_OBJ_INV_M[obj_id] + dot3(rxn, Irxn);
    }
#endif

    real_t v_rel[3] = {vw[0] - v_obs[0], vw[1] - v_obs[1], vw[2] - v_obs[2]};
    real_t vn_rel = dot3(v_rel, n);
    real_t fn_raw = k_c * pen - c_c * vn_rel;
    if (fn_raw <= R(0.0)) return;

    real_t imp_scale = dyn_obj ? (R(1.0) / (R(1.0) + h * (h * k_c + c_c) * w_obs_n)) : R(1.0);
    real_t fn = fn_raw * imp_scale;
    real_t c_eff = c_c * imp_scale;

    real_t vt_rel[3] = {v_rel[0] - vn_rel * n[0], v_rel[1] - vn_rel * n[1], v_rel[2] - vn_rel * n[2]};
    real_t vtn = norm3(vt_rel);
    const real_t vreg = R(0.015);
    real_t th = r_tanh(vtn / vreg);
    real_t inv_vt = (vtn > EPS_SAFE) ? (th / vtn) : (R(1.0) / vreg);

    real_t scale_t = R(1.0);
    real_t ft_mag = mu_c * fn;
    if (dyn_obj && ft_mag > R(0.0)) {
        real_t t_dir[3] = {vt_rel[0] * inv_vt, vt_rel[1] * inv_vt, vt_rel[2] * inv_vt};
        real_t tlen = norm3(t_dir);
        real_t w_obs_t = UF_OBJ_INV_M[obj_id];
        if (tlen > EPS_SAFE) {
            real_t tu[3] = {t_dir[0] / tlen, t_dir[1] / tlen, t_dir[2] / tlen};
            real_t rxt[3], Irxt[3];
            cross3(r_o, tu, rxt);
            uf_mat3_mul_vec(ost.Iw + obj_id * 9, rxt, Irxt);
            w_obs_t += dot3(rxt, Irxt);
        }
        scale_t = R(1.0) / (R(1.0) + h * (ft_mag / vreg) * w_obs_t);
    }
    real_t f_c[3] = {
        fn * n[0] - (ft_mag * scale_t * inv_vt) * vt_rel[0],
        fn * n[1] - (ft_mag * scale_t * inv_vt) * vt_rel[1],
        fn * n[2] - (ft_mag * scale_t * inv_vt) * vt_rel[2]
    };

#if UF_NOBJ_RAW > 0
    if (dyn_obj) {
        real_t imp_o[3] = {-h * f_c[0], -h * f_c[1], -h * f_c[2]};
        uf_obj_apply_impulse(obj_id, r_o, imp_o, R(1.0), ost);
#if UF_SLEEP_ENABLED
        ost.asleep[obj_id] = 0;
        ost.sleep_t[obj_id] = R(0.0);
#endif
    }
#endif

    // Implicit contact tangent & damping shift into beam node translational 3x3 block
    real_t cte = (ft_mag / vreg) * r_max(R(1.0) - th * th, R(0.0)) * scale_t;
    real_t vn_b = dot3(vw, n);
    real_t vt_b[3] = {vw[0] - vn_b * n[0], vw[1] - vn_b * n[1], vw[2] - vn_b * n[2]};
    for (int c = 0; c < 3; ++c) {
        r_cur[c] += h * (f_c[c] + c_eff * vn_b * n[c] + cte * vt_b[c]);
    }
    real_t wni = h * (h * k_c * imp_scale + c_eff);
    real_t wti = h * cte;
    for (int rr = 0; rr < 3; ++rr) {
        for (int cc = 0; cc < 3; ++cc) {
            real_t nn = n[rr] * n[cc];
            real_t id = (rr == cc) ? R(1.0) : R(0.0);
            D_cur[rr * 6 + cc] += wni * nn + wti * (id - nn);
        }
    }
}

__device__ __noinline__ void uf_beam_node_contacts(
    int e, int beam_s, int int_off, int ii, bool node_col_enabled,
    const real_t x_node[7], const real_t v_node[6],
    real_t r_node, real_t k_c, real_t c_c, real_t mu_c, real_t h,
    const real_t* sdf_buf, const real_t* mat_mu,
    const int* si, const float* sf, const HullTabs& H, const UfBvhCtx& bvh,
    const real_t* __restrict__ beam_x_all,
    UfObjState& ost, real_t D_cur[36], real_t r_cur[6]
) {
    const real_t xw[3] = {x_node[0], x_node[1], x_node[2]};
    const real_t vw[3] = {v_node[0], v_node[1], v_node[2]};

#if UF_ENABLE_BEAM_CONTACT
    if (node_col_enabled && r_node > R(0.0) && k_c > R(0.0)) {
#if UF_HAS_SDF
        {
            SdfHit hs = sdf_world_query(xw[0], xw[1], xw[2], sdf_buf);
            real_t pen = r_node - hs.phi;
            if (pen > R(0.0)) {
                real_t mu_e = mu_c * uf_mat_mu(mat_mu, hs.mat_id);
                uf_beam_node_contact_accum(xw, vw, r_node, pen, hs.normal, -1, k_c, c_c, mu_e, h, ost, D_cur, r_cur);
            }
        }
#endif
#if UF_NBVH > 0 || UF_NOBJ_RAW > 0
        Shape S_node;
        S_node.type = SH_SPHERE; S_node.hull = -1; S_node.aux = 0;
        S_node.r = (float)r_node; S_node.hx = 0.0f; S_node.hy = 0.0f; S_node.hz = 0.0f;
        Pose T_node;
        T_node.p = mk3((float)xw[0], (float)xw[1], (float)xw[2]);
        T_node.R.m[0] = 1.0f; T_node.R.m[1] = 0.0f; T_node.R.m[2] = 0.0f;
        T_node.R.m[3] = 0.0f; T_node.R.m[4] = 1.0f; T_node.R.m[5] = 0.0f;
        T_node.R.m[6] = 0.0f; T_node.R.m[7] = 0.0f; T_node.R.m[8] = 1.0f;
        real_t nlo[3] = {xw[0] - r_node, xw[1] - r_node, xw[2] - r_node};
        real_t nhi[3] = {xw[0] + r_node, xw[1] + r_node, xw[2] + r_node};
#if UF_NBVH > 0
        for (int m = 0; m < UF_NBVH; ++m) {
            const float* bb = bvh.aabb + m * 6;
            real_t blo[3] = {(real_t)bb[0], (real_t)bb[1], (real_t)bb[2]};
            real_t bhi[3] = {(real_t)bb[3], (real_t)bb[4], (real_t)bb[5]};
            if (!uf_aabb_overlap(nlo, nhi, blo, bhi)) continue;
            Manifold M;
            mesh_collide_shape(S_node, H, T_node, (const int4*)bvh.nodes[m], (const int4*)bvh.tris[m], 0.0f, M);
            if (M.count <= 0) continue;
            real_t inv_mc = R(1.0) / (real_t)M.count;
            real_t mu_e = r_sqrt(r_max(mu_c * (real_t)bvh.mu[m], R(0.0)));
            for (int k = 0; k < M.count; ++k) {
                real_t pen = (real_t)M.pen[k];
                if (pen <= R(0.0)) continue;
                real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                uf_beam_node_contact_accum(xw, vw, r_node, pen, nm, -1, k_c * inv_mc, c_c * inv_mc, mu_e, h, ost, D_cur, r_cur);
            }
        }
#endif
#if UF_NOBJ_RAW > 0
        for (int o = 0; o < UF_NOBJ_RAW; ++o) {
            if (!uf_aabb_overlap(nlo, nhi, ost.aabb_lo + o * 3, ost.aabb_hi + o * 3)) continue;
            Pose TB = uf_pose_from_Rp(ost.R + o * 9, ost.p + o * 3);
            float rsum = (float)r_node + (float)UF_OBJ_BRAD[o];
            if (len2_3(sub3(T_node.p, TB.p)) > rsum * rsum) continue;
            Shape SB = load_shape(si, sf, UF_OBJ_SHID[o]);
            Manifold M;
            collide_shape(SB, TB, S_node, T_node, H, 0.0f, 0, M);
            if (M.count <= 0) continue;
            real_t inv_mc = R(1.0) / (real_t)M.count;
            real_t mu_e = r_sqrt(r_max(mu_c * UF_OBJ_MU[o], R(0.0)));
            for (int k = 0; k < M.count; ++k) {
                real_t pen = (real_t)M.pen[k];
                if (pen <= R(0.0)) continue;
                real_t nm[3] = {(real_t)M.n[k].x, (real_t)M.n[k].y, (real_t)M.n[k].z};
                uf_beam_node_contact_accum(xw, vw, r_node, pen, nm, o, k_c * inv_mc, c_c * inv_mc, mu_e, h, ost, D_cur, r_cur);
            }
        }
#endif
#endif // UF_NBVH > 0 || UF_NOBJ_RAW > 0
    }
#endif // UF_ENABLE_BEAM_CONTACT

#if UF_ENABLE_BEAM_SELF_CONTACT && (UF_NBEAMS > 1) && (UF_NINT >= 2)
    {
        real_t k_sc = (k_c > R(0.0)) ? k_c : UF_BEAM_SC_K;
        const real_t delta = R(0.002);
        const real_t k1 = R(15.0) / delta;
        for (int j = 0; j < UF_NINT; ++j) {
            if (UF_BEAM_INT_OWNER[j] == beam_s) continue;
            const real_t* xj = beam_x_all + ((size_t)e * UF_NINT_ALLOC + j) * 7;
            real_t two_h = r_node + UF_BEAM_INT_RADII[j];
            real_t cutoff = two_h + delta;
            real_t dx = xw[0] - xj[0];
            real_t dy = xw[1] - xj[1];
            real_t dz = xw[2] - xj[2];
            real_t d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= cutoff * cutoff) continue;
            real_t d = r_max(r_sqrt(d2), R(1e-9));
            real_t inv_d = R(1.0) / d;
            real_t n[3] = {dx * inv_d, dy * inv_d, dz * inv_d};
            real_t inner = r_max(two_h - delta, R(1e-6));
            real_t gap = two_h - d;
            real_t f_mag, k_rad;
            if (d <= inner) {
                f_mag = k_sc * gap;
                k_rad = k_sc;
            } else {
                real_t z = r_clamp(k1 * gap, R(-40.0), R(40.0));
                real_t softp = ((z > R(20.0)) ? z : r_log1p(r_exp(z))) / k1;
                real_t sig = R(1.0) / (R(1.0) + r_exp(-z));
                f_mag = k_sc * softp * sig;
                k_rad = k_sc * (sig * sig + k1 * softp * sig * (R(1.0) - sig));
            }
            for (int c = 0; c < 3; ++c) r_cur[c] += h * f_mag * n[c];
            real_t hkr = h * h * k_rad;
            for (int rr = 0; rr < 3; ++rr) {
                for (int cc = 0; cc < 3; ++cc) D_cur[rr * 6 + cc] += hkr * n[rr] * n[cc];
            }
        }
    }
#endif
}
#endif // UF_HAS_BEAMS && (UF_ENABLE_BEAM_CONTACT || UF_ENABLE_BEAM_SELF_CONTACT)

// ===========================================================================
// One Complete Coupled Multi-Body Substep
// ===========================================================================
__device__ __noinline__ bool uf_substep(
    UfWs w, int e,
    real_t* q, real_t* qd, const real_t* tgt, const real_t* tau_ext, const real_t* body_wrench,
    UfObjState& ost, const real_t* obj_wrench,
    real_t h, real_t baked_dt,
    const real_t* sdf_buf, const real_t* mat_mu,
    const int* si, const float* sf, const HullTabs& H, const UfBvhCtx& bvh,
    const int* beam_meta_i, const real_t* beam_static_f, const real_t* elem_static_f,
    real_t* beam_x_all, real_t* beam_v_all,
    real_t* ten_state, const real_t* ten_tgt, real_t* ten_tens,
    int* con_cache_cnt, int* con_cache_key, real_t* con_cache_data,
    real_t* body_f, real_t* foot_f, real_t* obj_f, real_t* jtrq,
    int* n_contacts_out, real_t* max_pen_out
) {
    const real_t inv_h = R(1.0) / h;

    // Input finiteness guard
#if UF_NQ_RAW > 0
    for (int k = 0; k < UF_NQ_RAW; ++k) if (!r_isfinite(q[k])) return false;
#endif
#if UF_NV_RAW > 0
    for (int k = 0; k < UF_NV_RAW; ++k) if (!r_isfinite(qd[k])) return false;
#endif
#if UF_HAS_TENDONS
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        if (!r_isfinite(ten_state[t]) || !r_isfinite(ten_tgt[t])) return false;
    }
#endif
#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        for (int k = 0; k < 3; ++k) {
            if (!r_isfinite(ost.p[o*3+k]) || !r_isfinite(ost.v[o*3+k]) || !r_isfinite(ost.w[o*3+k])) return false;
        }
        for (int k = 0; k < 4; ++k) if (!r_isfinite(ost.q[o*4+k])) return false;
    }
#endif

    // ---- 1. Articulated Forest FK & Free Object Pre-Dynamics Setup ----
    UfDynState ds;
    real_t* D_vec = ds.D;
    real_t* L_vals = ds.L;
    real_t* qdc = ds.qdc;
#if UF_NB_RAW > 0
    int* unsat = ds.unsat;
    real_t* tsat = ds.tsat;
    for (int b = 0; b < UF_NB_RAW; ++b) { unsat[b] = 0; tsat[b] = R(0.0); }
    uf_fk(w, q, qd);
#endif

    // Free Rigid Objects World Rotations, Inverse Inertias, Sleep Wake & Tight AABBs
    // (Computed before Tendon/Beam contact stage so beams exert exact two-way reactions on objects!)
#if UF_NOBJ_RAW > 0
    int n_awake_dyn = 0;
    bool any_asleep = false;
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        real_t qn[4];
        unit4(ost.q + o * 4, qn);
        for (int k = 0; k < 4; ++k) ost.q[o*4+k] = qn[k];
        qto_mat(qn, ost.R + o * 9);
        for (int k = 0; k < 3; ++k) {
            ost.v_pre[o*3+k] = ost.v[o*3+k];
            ost.w_pre[o*3+k] = ost.w[o*3+k];
        }
        real_t im = UF_OBJ_INV_M[o];
        if (im > R(0.0)) {
            uf_mat3_rot_sym(ost.R + o * 9, UF_OBJ_INV_I + o * 9, ost.Iw + o * 9);
#if UF_SLEEP_ENABLED
            if (ost.asleep[o]) {
                bool wake = false;
                if (obj_wrench != nullptr) {
                    const real_t* wr = obj_wrench + o * 6;
                    for (int k = 0; k < 6; ++k) if (wr[k] != R(0.0)) { wake = true; break; }
                }
                if (!wake) {
                    if (norm3(ost.v + o * 3) > UF_SLEEP_LIN || norm3(ost.w + o * 3) > UF_SLEEP_ANG) wake = true;
                }
                if (wake) {
                    ost.asleep[o] = 0;
                    ost.sleep_t[o] = R(0.0);
                } else {
                    for (int k = 0; k < 3; ++k) {
                        ost.v[o*3+k] = R(0.0); ost.w[o*3+k] = R(0.0);
                        ost.v_pre[o*3+k] = R(0.0); ost.w_pre[o*3+k] = R(0.0);
                    }
                    any_asleep = true;
                    uf_compute_obj_aabb(o, h, UF_SPEC_MARGIN, false, ost);
                    continue;
                }
            }
#endif
            n_awake_dyn += 1;
            ost.v[o*3+0] += h * UF_GRAV[0];
            ost.v[o*3+1] += h * UF_GRAV[1];
            ost.v[o*3+2] += h * UF_GRAV[2];
            if (obj_wrench != nullptr) {
                const real_t* wr = obj_wrench + o * 6;
                ost.v[o*3+0] += h * im * wr[0];
                ost.v[o*3+1] += h * im * wr[1];
                ost.v[o*3+2] += h * im * wr[2];
                real_t dw[3];
                uf_mat3_mul_vec(ost.Iw + o * 9, wr + 3, dw);
                ost.w[o*3+0] += h * dw[0];
                ost.w[o*3+1] += h * dw[1];
                ost.w[o*3+2] += h * dw[2];
            }
            uf_compute_obj_aabb(o, h, UF_SPEC_MARGIN, true, ost);
        } else {
            for (int k = 0; k < 9; ++k) ost.Iw[o*9+k] = R(0.0);
            for (int k = 0; k < 3; ++k) {
                ost.v[o*3+k] = R(0.0); ost.w[o*3+k] = R(0.0);
                ost.v_pre[o*3+k] = R(0.0); ost.w_pre[o*3+k] = R(0.0);
            }
            uf_compute_obj_aabb(o, h, UF_SPEC_MARGIN, false, ost);
        }
    }

#if UF_SLEEP_ENABLED
    if (any_asleep) {
        // Wake sleeping objects overlapped by any robot collider
#if UF_NRCOL > 0
        for (int cid = 0; cid < UF_NRCOL; ++cid) {
            int b = UF_RCOL_BODY[cid];
            real_t Rb[9], pb[3];
            uf_ld(w, UKO(b, UK_R), 9, Rb);
            uf_ld(w, UKO(b, UK_P), 3, pb);
            real_t lp[3] = {UF_RCOL_LPOS[3*cid], UF_RCOL_LPOS[3*cid+1], UF_RCOL_LPOS[3*cid+2]};
            real_t off[3];
            uf_mat3_mul_vec(Rb, lp, off);
            real_t rad_a = UF_RCOL_BRAD[cid] + UF_SPEC_MARGIN;
            real_t rlo[3] = {pb[0] + off[0] - rad_a, pb[1] + off[1] - rad_a, pb[2] + off[2] - rad_a};
            real_t rhi[3] = {pb[0] + off[0] + rad_a, pb[1] + off[1] + rad_a, pb[2] + off[2] + rad_a};
            for (int o = 0; o < UF_NOBJ_RAW; ++o) {
                if (UF_OBJ_INV_M[o] <= R(0.0) || !ost.asleep[o]) continue;
                if (uf_aabb_overlap(rlo, rhi, ost.aabb_lo + o * 3, ost.aabb_hi + o * 3)) {
                    ost.asleep[o] = 0;
                    ost.sleep_t[o] = R(0.0);
                    n_awake_dyn += 1;
                    ost.v[o*3+0] += h * UF_GRAV[0];
                    ost.v[o*3+1] += h * UF_GRAV[1];
                    ost.v[o*3+2] += h * UF_GRAV[2];
                    uf_compute_obj_aabb(o, h, UF_SPEC_MARGIN, true, ost);
                }
            }
        }
#endif
        // Wake sleeping objects overlapped by any flexible beam interior node
#if UF_HAS_BEAMS && UF_ENABLE_BEAM_CONTACT && UF_NINT > 0
        for (int s = 0; s < UF_NBEAMS; ++s) {
            const int* bm = beam_meta_i + s * 7;
            if (bm[6] == 0) continue;
            int tb_b = bm[1], E_n = bm[2], int_off = bm[4];
            int m_int = (tb_b < 0) ? E_n : (E_n - 1);
            real_t rad_a = beam_static_f[s * 20 + 16] + UF_SPEC_MARGIN;
            for (int ii = 0; ii < m_int; ++ii) {
                const real_t* bx = beam_x_all + ((size_t)e * UF_NINT_ALLOC + int_off + ii) * 7;
                real_t blo[3] = {bx[0] - rad_a, bx[1] - rad_a, bx[2] - rad_a};
                real_t bhi[3] = {bx[0] + rad_a, bx[1] + rad_a, bx[2] + rad_a};
                for (int o = 0; o < UF_NOBJ_RAW; ++o) {
                    if (UF_OBJ_INV_M[o] <= R(0.0) || !ost.asleep[o]) continue;
                    if (uf_aabb_overlap(blo, bhi, ost.aabb_lo + o * 3, ost.aabb_hi + o * 3)) {
                        ost.asleep[o] = 0;
                        ost.sleep_t[o] = R(0.0);
                        n_awake_dyn += 1;
                        ost.v[o*3+0] += h * UF_GRAV[0];
                        ost.v[o*3+1] += h * UF_GRAV[1];
                        ost.v[o*3+2] += h * UF_GRAV[2];
                        uf_compute_obj_aabb(o, h, UF_SPEC_MARGIN, true, ost);
                    }
                }
            }
        }
#endif
        // Transitive island wake propagation across overlapping dynamic objects
        if (n_awake_dyn > 0) {
            for (int pass = 0; pass < UF_NOBJ_RAW; ++pass) {
                bool any_woke = false;
                for (int oa = 0; oa < UF_NOBJ_RAW; ++oa) {
                    if (UF_OBJ_INV_M[oa] <= R(0.0) || ost.asleep[oa]) continue;
                    for (int ob = 0; ob < UF_NOBJ_RAW; ++ob) {
                        if (UF_OBJ_INV_M[ob] <= R(0.0) || !ost.asleep[ob]) continue;
                        if (uf_aabb_overlap(ost.aabb_lo + oa * 3, ost.aabb_hi + oa * 3,
                                            ost.aabb_lo + ob * 3, ost.aabb_hi + ob * 3)) {
                            ost.asleep[ob] = 0;
                            ost.sleep_t[ob] = R(0.0);
                            n_awake_dyn += 1;
                            ost.v[ob*3+0] += h * UF_GRAV[0];
                            ost.v[ob*3+1] += h * UF_GRAV[1];
                            ost.v[ob*3+2] += h * UF_GRAV[2];
                            uf_compute_obj_aabb(ob, h, UF_SPEC_MARGIN, true, ost);
                            any_woke = true;
                        }
                    }
                }
                if (!any_woke) break;
            }
        }
    }
#if UF_NB_RAW == 0
    if (n_awake_dyn == 0) {
        for (int k = 0; k < 3 * UF_NOBJ_RAW; ++k) obj_f[k] = R(0.0);
        *n_contacts_out = 0;
        *max_pen_out = R(0.0);
        return true;
    }
#endif
#endif // UF_SLEEP_ENABLED
#endif // UF_NOBJ_RAW > 0

#if UF_NV_RAW > 0
    real_t* cbias = ds.cbias;
    real_t* rhs = ds.rhs;
    uf_rnea(w, qd, cbias);
    uf_crba_sparse(w, D_vec, L_vals);

    for (int k = 0; k < UF_NV_RAW; ++k) D_vec[k] += UF_ARMATURE[k];
    for (int k = 0; k < UF_NV_RAW; ++k) {
        rhs[k] = D_vec[k] * qd[k] - h * cbias[k] + h * (tau_ext != nullptr ? tau_ext[k] : R(0.0));
    }
    for (int k = 0; k < UF_NV_RAW; ++k) {
        int rs = UF_LTDL_ROW_PTR[k];
        int re = UF_LTDL_ROW_PTR[k + 1];
        for (int idx = rs; idx < re; ++idx) {
            int i = UF_LTDL_COL_IDX[idx];
            real_t mki = L_vals[idx];
            rhs[k] += mki * qd[i];
            rhs[i] += mki * qd[k];
        }
    }

    // External world wrenches about robot body COM (graph body order)
    if (body_wrench != nullptr) {
        for (int b = 0; b < UF_NB_RAW; ++b) {
            int gb = UF_T2G[b];
            real_t fw[3] = {body_wrench[6*gb], body_wrench[6*gb+1], body_wrench[6*gb+2]};
            real_t tw[3] = {body_wrench[6*gb+3], body_wrench[6*gb+4], body_wrench[6*gb+5]};
            if (fw[0] == R(0.0) && fw[1] == R(0.0) && fw[2] == R(0.0) &&
                tw[0] == R(0.0) && tw[1] == R(0.0) && tw[2] == R(0.0)) continue;
            real_t Rb[9];
            uf_ld(w, UKO(b, UK_R), 9, Rb);
            real_t fb[3], tbb[3], cxf[3];
            uf_mat3T_mul_vec(Rb, fw, fb);
            uf_mat3T_mul_vec(Rb, tw, tbb);
            real_t com[3] = {UF_COM[3*b], UF_COM[3*b+1], UF_COM[3*b+2]};
            cross3(com, fb, cxf);
            real_t W[6] = {tbb[0] + cxf[0], tbb[1] + cxf[1], tbb[2] + cxf[2], fb[0], fb[1], fb[2]};
            int j = b;
            while (j >= 0) {
                int nvj = UF_NVB[j];
                int vo = UF_VOFF[j];
                if (nvj == 6) {
                    for (int k = 0; k < 6; ++k) rhs[vo + k] += h * W[k];
                } else if (nvj == 1) {
                    real_t S[6];
                    uf_S(j, S);
                    rhs[vo] += h * uf_dot6(S, W);
#if UF_HAS_SPHERICAL
                } else if (nvj == 3) {
                    for (int k = 0; k < 3; ++k) rhs[vo + k] += h * W[k];
#endif
                }
                int par = UF_PARENT[j];
                if (par < 0) break;
                real_t E[9], rr[3], Wn[6];
                uf_ld(w, UKO(j, UK_E), 9, E);
                uf_ld(w, UKO(j, UK_RR), 3, rr);
                uf_xf(E, rr, W, Wn);
                for (int k = 0; k < 6; ++k) W[k] = Wn[k];
                j = par;
            }
        }
    }

    // Implicit joint PD + speed-derated torque saturation (skipped on BLDC-driven joints!)
    for (int b = 0; b < UF_NB_RAW; ++b) {
        unsat[b] = 0;
        tsat[b] = R(0.0);
#if UF_HAS_SPHERICAL
        if (UF_JTYPE[b] == UF_J_SPH) {
            int vo = UF_VOFF[b];
            int qo = UF_QOFF[b];
            real_t kd = UF_KD[b];
            real_t kp = UF_KP[b];
            real_t d_add = h * kd + h * h * kp;
            D_vec[vo + 0] += d_add;
            D_vec[vo + 1] += d_add;
            D_vec[vo + 2] += d_add;
            if (kp > R(0.0)) {
                real_t q_raw[4] = {q[qo+0], q[qo+1], q[qo+2], q[qo+3]};
                real_t qr_raw[4] = {UF_Q_DEFAULT[qo+0], UF_Q_DEFAULT[qo+1], UF_Q_DEFAULT[qo+2], UF_Q_DEFAULT[qo+3]};
                real_t qc[4], qr[4], qci[4], qe[4];
                unit4(q_raw, qc);
                unit4(qr_raw, qr);
                qconj(qc, qci);
                qmul(qci, qr, qe);
                if (qe[3] < R(0.0)) { qe[0] = -qe[0]; qe[1] = -qe[1]; qe[2] = -qe[2]; qe[3] = -qe[3]; }
                real_t vn = norm3(qe);
                if (vn > R(1e-12)) {
                    real_t sc = R(2.0) * r_atan2(vn, qe[3]) / vn;
                    rhs[vo + 0] += h * kp * qe[0] * sc;
                    rhs[vo + 1] += h * kp * qe[1] * sc;
                    rhs[vo + 2] += h * kp * qe[2] * sc;
                }
            }
            continue;
        }
#endif
        if (UF_NVB[b] != 1) continue;
        int vo = UF_VOFF[b];
        int qo = UF_QOFF[b];
        int aid = UF_ACT_OF_BODY[b];
        real_t kd = UF_KD[b];
        if (aid >= 0 && UF_USE_INT_PD[b] != 0) {
            real_t kp = UF_KP[b];
            real_t tg = tgt[aid];
            real_t qk = q[qo];
            real_t qdk = qd[vo];
            real_t tau_pred = kp * (tg - qk) - kd * qdk;
            real_t tlim = UF_TAU_MAX[b];
            real_t wlim = UF_OMEGA_MAX[b];
            real_t tcap = tlim;
            if (wlim > R(0.0) && tau_pred * qdk > R(0.0)) {
                tcap = tlim * r_clamp(R(1.0) - r_abs(qdk) / wlim, R(0.0), R(1.0));
            }
            if (r_abs(tau_pred) <= tcap) {
                unsat[b] = 1;
                D_vec[vo] += h * kd + h * h * kp;
                rhs[vo] += h * kp * (tg - qk);
            } else {
                real_t ts = r_clamp(tau_pred, -tcap, tcap);
                tsat[b] = ts;
                D_vec[vo] += h * kd;
                rhs[vo] += h * (ts + kd * qdk);
            }
        } else {
            D_vec[vo] += h * kd;
        }
    }

    // Multi-waypoint Tendons + Capstan Friction
#if UF_HAS_TENDONS
    uf_tendons_step(w, h, ten_tgt, ten_state, ten_tens, D_vec, L_vals, rhs);
#endif
#else
    D_vec[0] = R(1.0); L_vals[0] = R(0.0); qdc[0] = R(0.0);
#endif // UF_NV_RAW > 0

    // Optional Hybrid Flexible Beam 6x6 Block-Thomas Schur Projection + Monolithic Interior Node Contact
#if UF_HAS_BEAMS
    for (int s = 0; s < UF_NBEAMS; ++s) {
        const int* bm = beam_meta_i + s * 7;
        int tb_a = bm[0], tb_b = bm[1], E_n = bm[2], elem_off = bm[3], int_off = bm[4], z_off = bm[5];
        bool node_col_en = (bm[6] != 0);
        bool is_cant = (tb_b < 0);
        const real_t* ca = beam_static_f + s * 20;
        const real_t* cb = ca + 7;
        real_t bm_ra = ca[14], bm_rb = ca[15];
        real_t bm_rnode = ca[16], bm_kc = ca[17], bm_cc = ca[18], bm_mu = ca[19];

        real_t x0[7], x1[7], v0[6], v1[6];
        uf_get_beam_node_xv(w, 0, tb_a, tb_b, E_n, int_off, is_cant, e, beam_x_all, beam_v_all, x0, v0);
        uf_get_beam_node_xv(w, 1, tb_a, tb_b, E_n, int_off, is_cant, e, beam_x_all, beam_v_all, x1, v1);
        const real_t* ef0 = elem_static_f + elem_off * 91;
        real_t r0_e[6], r1_e[6], A00[36], A01[36], A11[36];
        beam_elem_eval_26(
            x0, x1, v0, v1, UF_GRAV, ca, true, cb, (!is_cant && E_n == 1),
            ef0[0], ef0 + 1, ef0 + 13, ef0 + 39, ef0 + 65, h, baked_dt,
            R(1.0), bm_ra, bm_rb, r0_e, r1_e, A00, A01, A11
        );
        real_t endA_aa[36], endA_ab[36], endA_bb[36], endr_a[6], endr_b[6];
        if (!is_cant && E_n == 1) {
            for (int k = 0; k < 36; ++k) { endA_aa[k] = A00[k]; endA_ab[k] = A01[k]; endA_bb[k] = A11[k]; }
            for (int c = 0; c < 6; ++c) { endr_a[c] = r0_e[c]; endr_b[c] = r1_e[c]; }
        } else {
            int m_int = is_cant ? E_n : (E_n - 1);
            real_t C_a[36], D_cur[36], r_cur[6];
            for (int k = 0; k < 36; ++k) { endA_aa[k] = A00[k]; C_a[k] = A01[k]; D_cur[k] = A11[k]; endA_ab[k] = R(0.0); endA_bb[k] = R(0.0); }
            for (int c = 0; c < 6; ++c) { endr_a[c] = r0_e[c]; r_cur[c] = r1_e[c]; endr_b[c] = R(0.0); }
            for (int ii = 0; ii < m_int; ++ii) {
                bool has_next = (!is_cant) || (ii < E_n - 1);
                real_t xa[7], va[6];
                uf_get_beam_node_xv(w, ii + 1, tb_a, tb_b, E_n, int_off, is_cant, e, beam_x_all, beam_v_all, xa, va);
                real_t r1_next[6], U_i[36], A11_next[36];
                if (has_next) {
                    real_t xb[7], vb[6];
                    uf_get_beam_node_xv(w, ii + 2, tb_a, tb_b, E_n, int_off, is_cant, e, beam_x_all, beam_v_all, xb, vb);
                    const real_t* efn = elem_static_f + (elem_off + ii + 1) * 91;
                    real_t r0_next[6], A00_next[36];
                    beam_elem_eval_26(
                        xa, xb, va, vb, UF_GRAV, ca, false, cb, (!is_cant && ii == m_int - 1),
                        efn[0], efn + 1, efn + 13, efn + 39, efn + 65, h, baked_dt,
                        R(1.0), bm_ra, bm_rb, r0_next, r1_next, A00_next, U_i, A11_next
                    );
                    for (int c = 0; c < 6; ++c) r_cur[c] += r0_next[c];
                    for (int k = 0; k < 36; ++k) D_cur[k] += A00_next[k];
                    if (!is_cant && ii == m_int - 1) for (int c = 0; c < 6; ++c) endr_b[c] += r1_next[c];
                }
#if UF_ENABLE_BEAM_CONTACT || UF_ENABLE_BEAM_SELF_CONTACT
                uf_beam_node_contacts(
                    e, s, int_off, ii, node_col_en,
                    xa, va, bm_rnode, bm_kc, bm_cc, bm_mu, h,
                    sdf_buf, mat_mu, si, sf, H, bvh, beam_x_all,
                    ost, D_cur, r_cur
                );
#endif
                real_t L6[21];
                if (!chol6_factor(D_cur, L6)) return false;
                real_t p_i[6], Q_a[36], Q_u[36];
                chol6_solve_vec(L6, r_cur, p_i);
                chol6_solve_mat6_trans(L6, C_a, Q_a);
                if (has_next) chol6_solve_mat6(L6, U_i, Q_u);
                else for (int k = 0; k < 36; ++k) Q_u[k] = R(0.0);

                int zbase = UF_OFF_BEAMZ + (z_off + ii) * 78;
                for (int c = 0; c < 6; ++c) UWA(w, zbase + c) = p_i[c];
                for (int k = 0; k < 36; ++k) UWA(w, zbase + 6 + k) = Q_a[k];
                if (has_next) for (int k = 0; k < 36; ++k) UWA(w, zbase + 42 + k) = Q_u[k];

                for (int r = 0; r < 6; ++r) {
                    real_t acc = R(0.0);
                    for (int c = 0; c < 6; ++c) acc += C_a[r * 6 + c] * p_i[c];
                    endr_a[r] -= acc;
                    for (int c = 0; c < 6; ++c) {
                        real_t s6 = R(0.0);
                        for (int m = 0; m < 6; ++m) s6 += C_a[r * 6 + m] * Q_a[m * 6 + c];
                        endA_aa[r * 6 + c] -= s6;
                    }
                }
                if (ii < m_int - 1) {
                    real_t C_next[36], UtQu[36];
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) {
                            real_t sc = R(0.0), su = R(0.0);
                            for (int m = 0; m < 6; ++m) { sc += C_a[r*6+m]*Q_u[m*6+c]; su += U_i[m*6+r]*Q_u[m*6+c]; }
                            C_next[r*6+c] = -sc; UtQu[r*6+c] = su;
                        }
                    }
                    for (int k = 0; k < 36; ++k) { C_a[k] = C_next[k]; D_cur[k] = A11_next[k] - UtQu[k]; }
                    for (int r = 0; r < 6; ++r) {
                        real_t acc = R(0.0);
                        for (int c = 0; c < 6; ++c) acc += U_i[c*6+r] * p_i[c];
                        r_cur[r] = r1_next[r] - acc;
                    }
                } else if (!is_cant) {
                    for (int r = 0; r < 6; ++r) {
                        real_t acc = R(0.0);
                        for (int c = 0; c < 6; ++c) acc += U_i[c*6+r] * p_i[c];
                        endr_b[r] -= acc;
                        for (int c = 0; c < 6; ++c) {
                            real_t sc = R(0.0), su = R(0.0);
                            for (int m = 0; m < 6; ++m) { sc += C_a[r*6+m]*Q_u[m*6+c]; su += U_i[m*6+r]*Q_u[m*6+c]; }
                            endA_ab[r*6+c] = -sc; endA_bb[r*6+c] = A11_next[r*6+c] - su;
                        }
                    }
                }
            }
        }
#if UF_NV_RAW > 0
        for (int r = 0; r < 6; ++r) {
            for (int c = r + 1; c < 6; ++c) {
                real_t va = R(0.5) * (endA_aa[r*6+c] + endA_aa[c*6+r]);
                endA_aa[r*6+c] = va; endA_aa[c*6+r] = va;
                real_t vb = R(0.5) * (endA_bb[r*6+c] + endA_bb[c*6+r]);
                endA_bb[r*6+c] = vb; endA_bb[c*6+r] = vb;
            }
        }
        real_t Ja[6 * UF_NV];
        uf_body_world_jacobian(w, tb_a, Ja);
        uf_project_beam_sym(Ja, endA_aa, endr_a, D_vec, L_vals, rhs);
        if (!is_cant) {
            real_t Jb[6 * UF_NV];
            uf_body_world_jacobian(w, tb_b, Jb);
            uf_project_beam_sym(Jb, endA_bb, endr_b, D_vec, L_vals, rhs);
            uf_project_beam_cross(Ja, Jb, endA_ab, D_vec, L_vals);
        }
#endif
    }
#endif // UF_HAS_BEAMS

#if UF_NV_RAW > 0
    if (!uf_ltdl_factor(L_vals, D_vec)) return false;
    uf_ltdl_solve(L_vals, D_vec, rhs, qdc);
#endif

    // ---- 3. Unified Contact Detection across ALL 6 Channels ----
    int nc = 0, nrc = 0;
    uf_detect_all_contacts(w, &nc, &nrc, h, inv_h, qd, qdc, L_vals, D_vec, ost, sdf_buf, mat_mu, si, sf, H, bvh);
    *n_contacts_out = nc;

    // ---- 4. Active Unilateral Joint Limits & Dry Friction (frictionloss) ----
    int nl = 0;
#if UF_NLIM_RAW > 0 && UF_NV_RAW > 0
    for (int b = 0; b < UF_NB_RAW; ++b) {
        if (UF_HAS_LIM[b] == 0) continue;
        int qo = UF_QOFF[b];
        int vo = UF_VOFF[b];
        if (UF_NVB[b] == 1) {
            real_t qk = q[qo];
            real_t qpred = qk + h * qdc[vo];
            real_t sgn = R(0.0), vt = R(0.0);
            if (qk < UF_QMIN[b] || qpred < UF_QMIN[b]) {
                real_t pen = UF_QMIN[b] - qk;
                vt = (pen > R(0.0)) ? (UF_ERP * pen * inv_h) : (pen * inv_h);
                sgn = R(1.0);
            } else if (qk > UF_QMAX[b] || qpred > UF_QMAX[b]) {
                real_t pen = qk - UF_QMAX[b];
                vt = (pen > R(0.0)) ? (UF_ERP * pen * inv_h) : (pen * inv_h);
                sgn = R(-1.0);
            } else {
                continue;
            }
            int rl = UF_MEQ + UF_CONDIM * UF_MAX_RC + nl;
            uf_zero_row_sparse(w, rl, b);
            UWA(w, UJO(rl, vo)) = sgn;
            uf_make_z_sparse(w, rl, b, L_vals, D_vec);
            UWA(w, ULO(nl, 0)) = (real_t)vo;
            UWA(w, ULO(nl, 1)) = sgn;
            UWA(w, ULO(nl, 2)) = r_min(vt, UF_MAX_BAUM);
            UWA(w, ULO(nl, 3)) = sgn * UWA(w, UZO(rl, vo));
            UWA(w, ULO(nl, 4)) = R(0.0);
            UWA(w, ULO(nl, 5)) = (real_t)b;
            nl += 1;
#if UF_HAS_SPHERICAL
        } else if (UF_JTYPE[b] == UF_J_SPH && UF_QMAX[b] < R(1e8)) {
            real_t q_raw[4] = {q[qo+0], q[qo+1], q[qo+2], q[qo+3]};
            real_t qr_raw[4] = {UF_Q_DEFAULT[qo+0], UF_Q_DEFAULT[qo+1], UF_Q_DEFAULT[qo+2], UF_Q_DEFAULT[qo+3]};
            real_t qc[4], qr[4], qri[4], qrel[4];
            unit4(q_raw, qc);
            unit4(qr_raw, qr);
            qconj(qr, qri);
            qmul(qri, qc, qrel);
            if (qrel[3] < R(0.0)) { qrel[0] = -qrel[0]; qrel[1] = -qrel[1]; qrel[2] = -qrel[2]; qrel[3] = -qrel[3]; }
            real_t vn = norm3(qrel);
            if (vn > R(1e-8)) {
                real_t theta = R(2.0) * r_atan2(vn, qrel[3]);
                real_t u[3] = {qrel[0] / vn, qrel[1] / vn, qrel[2] / vn};
                real_t theta_pred = theta + h * (u[0]*qdc[vo+0] + u[1]*qdc[vo+1] + u[2]*qdc[vo+2]);
                if (theta > UF_QMAX[b] || theta_pred > UF_QMAX[b]) {
                    real_t pen = theta - UF_QMAX[b];
                    real_t vt = (pen > R(0.0)) ? (UF_ERP * pen * inv_h) : (pen * inv_h);
                    int rl = UF_MEQ + UF_CONDIM * UF_MAX_RC + nl;
                    uf_zero_row_sparse(w, rl, b);
                    UWA(w, UJO(rl, vo + 0)) = -u[0];
                    UWA(w, UJO(rl, vo + 1)) = -u[1];
                    UWA(w, UJO(rl, vo + 2)) = -u[2];
                    uf_make_z_sparse(w, rl, b, L_vals, D_vec);
                    UWA(w, ULO(nl, 0)) = R(-1.0);
                    UWA(w, ULO(nl, 1)) = R(0.0);
                    UWA(w, ULO(nl, 2)) = r_min(vt, UF_MAX_BAUM);
                    UWA(w, ULO(nl, 3)) = (
                        -u[0] * UWA(w, UZO(rl, vo + 0))
                        - u[1] * UWA(w, UZO(rl, vo + 1))
                        - u[2] * UWA(w, UZO(rl, vo + 2))
                    );
                    UWA(w, ULO(nl, 4)) = R(0.0);
                    UWA(w, ULO(nl, 5)) = (real_t)b;
                    nl += 1;
                }
            }
#endif
        }
    }
#endif

    int nf = 0;
#if UF_NFRIC_RAW > 0 && UF_NV_RAW > 0
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int nvb = UF_NVB[b];
        if (nvb != 1 && nvb != 3) continue;
        int vo = UF_VOFF[b];
        for (int d = 0; d < nvb; ++d) {
            int vdof = vo + d;
            real_t fl = UF_FRICLOSS[vdof];
            if (fl <= R(0.0)) continue;
            int rf = UF_MEQ + UF_CONDIM * UF_MAX_RC + UF_NLIM_ALLOC + nf;
            uf_zero_row_sparse(w, rf, b);
            UWA(w, UJO(rf, vdof)) = R(1.0);
            uf_make_z_sparse(w, rf, b, L_vals, D_vec);
            UWA(w, UFRO(nf, 0)) = (real_t)vdof;
            UWA(w, UFRO(nf, 1)) = h * fl;
            UWA(w, UFRO(nf, 2)) = UWA(w, UZO(rf, vdof));
            UWA(w, UFRO(nf, 3)) = R(0.0);
            nf += 1;
        }
    }
#endif

    // ---- 5. Bilateral Equality Constraints Setup ----
#if UF_MEQ_RAW > 0
    uf_eq_eval(w, q, 1);
    uf_eq_factor(w, L_vals, D_vec);
    for (int c = 0; c < UF_NEQ; ++c) {
        int r0 = UF_EQ_ROW0[c];
        for (int r = 0; r < UF_EQ_NROWS[c]; ++r) {
            UWA(w, UEVO(UEV_BIAS, r0 + r)) = -UF_EQ_ERP[c] * UWA(w, UEVO(UEV_C, r0 + r)) * inv_h;
            UWA(w, UEVO(UEV_LAM, r0 + r)) = R(0.0);
        }
    }
#endif

    // ---- 5b. Persistent Contact Warm-Starting ----
#if UF_WARM_ENABLED
    uf_warm_start_load(w, e, nc, ds, ost, con_cache_cnt, con_cache_key, con_cache_data);
#endif

    // ---- 6. Joint Coupled Delassus Symmetric Projected Gauss-Seidel Loop ----
    uf_pgs_solve(w, nc, nl, nf, ds, ost);

    // ---- 6a. MuJoCo-style Post-PGS Zero-Regularization Noslip Friction Pass ----
#if UF_NOSLIP_ITERS > 0
    uf_noslip_solve(w, nc, nl, nf, ds, ost);
#endif

    // ---- 6b. Write Back Persistent Contact Warm-Start Cache ----
#if UF_WARM_ENABLED
    uf_warm_start_store(w, e, nc, con_cache_cnt, con_cache_key, con_cache_data);
#endif

    // ---- 7. Physical Velocity Commit + Split-Impulse Pseudo-Velocity PGS + Integration ----
#if UF_NV_RAW > 0
    for (int k = 0; k < UF_NV_RAW; ++k) if (!r_isfinite(qdc[k])) return false;
    for (int k = 0; k < UF_NV_RAW; ++k) qd[k] = qdc[k];
#endif
#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        if (UF_OBJ_INV_M[o] <= R(0.0)) continue;
        for (int k = 0; k < 3; ++k) {
            if (!r_isfinite(ost.v[o*3+k]) || !r_isfinite(ost.w[o*3+k])) return false;
        }
    }
#endif

#if UF_SPLIT_IMPULSE && !UF_USE_SOLREF
    uf_split_impulse_solve(w, nc, inv_h, ds, ost);
#endif

#if UF_NV_RAW > 0
#if UF_SPLIT_IMPULSE && !UF_USE_SOLREF
    for (int k = 0; k < UF_NV_RAW; ++k) ds.dv[k] = qd[k] + ds.qdp[k];
    uf_integrate_robot(q, ds.dv, h);
#else
    uf_integrate_robot(q, qd, h);
#endif
    for (int k = 0; k < UF_NQ_RAW; ++k) if (!r_isfinite(q[k])) return false;
#endif

#if UF_MEQ_RAW > 0
    for (int it = 0; it < UF_PROJ_ITERS; ++it) {
        uf_fk(w, q, nullptr);
        uf_eq_eval(w, q, 1);
        real_t cmax = R(0.0);
        for (int k = 0; k < UF_MEQ; ++k) cmax = r_max(cmax, r_abs(UWA(w, UEVO(UEV_C, k))));
        if (cmax < UF_PROJ_TOL) break;
        uf_eq_factor(w, L_vals, D_vec);
        real_t* mu = ds.mu;
        for (int k = 0; k < UF_MEQ; ++k) mu[k] = -UWA(w, UEVO(UEV_C, k));
        uf_eq_chol_solve(w, mu);
        real_t* dv = ds.dv;
        for (int i = 0; i < UF_NV_RAW; ++i) dv[i] = R(0.0);
        for (int k = 0; k < UF_MEQ; ++k) {
            if (mu[k] == R(0.0)) continue;
            for (int i = 0; i < UF_NV_RAW; ++i) dv[i] += mu[k] * UWA(w, UZO(k, i));
        }
        uf_integrate_robot(q, dv, R(1.0));
    }
    for (int k = 0; k < UF_NQ_RAW; ++k) if (!r_isfinite(q[k])) return false;
#endif

#if UF_HAS_BEAMS && UF_NINT > 0
    for (int s = 0; s < UF_NBEAMS; ++s) {
        const int* bm = beam_meta_i + s * 7;
        int tb_a = bm[0], tb_b = bm[1], E_n = bm[2], int_off = bm[4], z_off = bm[5];
        bool is_cant = (tb_b < 0);
        int m_int = is_cant ? E_n : (E_n - 1);
        if (m_int <= 0) continue;
        real_t va[6], v_next[6];
        for (int r = 0; r < 6; ++r) { va[r] = R(0.0); v_next[r] = R(0.0); }
#if UF_NV_RAW > 0
        real_t Ja[6 * UF_NV];
        uf_body_world_jacobian(w, tb_a, Ja);
        for (int r = 0; r < 6; ++r) {
            real_t acc = R(0.0);
            for (int k = 0; k < UF_NV_RAW; ++k) acc += Ja[r * UF_NV + k] * qdc[k];
            va[r] = acc;
        }
        if (!is_cant) {
            real_t Jb[6 * UF_NV];
            uf_body_world_jacobian(w, tb_b, Jb);
            for (int r = 0; r < 6; ++r) {
                real_t acc = R(0.0);
                for (int k = 0; k < UF_NV_RAW; ++k) acc += Jb[r * UF_NV + k] * qdc[k];
                v_next[r] = acc;
            }
        }
#endif
        for (int ii = m_int - 1; ii >= 0; --ii) {
            int zbase = UF_OFF_BEAMZ + (z_off + ii) * 78;
            bool has_next = (!is_cant) || (ii < m_int - 1);
            real_t vi[6];
            for (int r = 0; r < 6; ++r) {
                real_t val = UWA(w, zbase + r);
                for (int c = 0; c < 6; ++c) val -= UWA(w, zbase + 6 + r * 6 + c) * va[c];
                if (has_next) for (int c = 0; c < 6; ++c) val -= UWA(w, zbase + 42 + r * 6 + c) * v_next[c];
                if (!r_isfinite(val)) return false;
                vi[r] = val;
            }
            int idx = int_off + ii;
            real_t* bx = beam_x_all + ((size_t)e * UF_NINT_ALLOC + idx) * 7;
            real_t* bv = beam_v_all + ((size_t)e * UF_NINT_ALLOC + idx) * 6;
            for (int c = 0; c < 6; ++c) { bv[c] = vi[c]; v_next[c] = vi[c]; }
            bx[0] += h * vi[0]; bx[1] += h * vi[1]; bx[2] += h * vi[2];
            real_t q_old[4] = {bx[3], bx[4], bx[5], bx[6]};
            real_t q_upd[4];
            qexp_step(q_old, vi + 3, h, q_upd);
            bx[3] = q_upd[0]; bx[4] = q_upd[1]; bx[5] = q_upd[2]; bx[6] = q_upd[3];
        }
    }
#endif

#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        if (UF_OBJ_INV_M[o] <= R(0.0)) continue;
#if UF_SLEEP_ENABLED
        if (ost.asleep[o]) continue;
#endif
#if UF_SPLIT_IMPULSE && !UF_USE_SOLREF
        real_t v_int[3] = {ost.v[o*3+0] + ost.vp[o*3+0], ost.v[o*3+1] + ost.vp[o*3+1], ost.v[o*3+2] + ost.vp[o*3+2]};
        real_t w_int[3] = {ost.w[o*3+0] + ost.wp[o*3+0], ost.w[o*3+1] + ost.wp[o*3+1], ost.w[o*3+2] + ost.wp[o*3+2]};
#else
        real_t v_int[3] = {ost.v[o*3+0], ost.v[o*3+1], ost.v[o*3+2]};
        real_t w_int[3] = {ost.w[o*3+0], ost.w[o*3+1], ost.w[o*3+2]};
#endif
        ost.p[o*3+0] += h * v_int[0];
        ost.p[o*3+1] += h * v_int[1];
        ost.p[o*3+2] += h * v_int[2];
        real_t q_new[4];
        qexp_step(ost.q + o * 4, w_int, h, q_new);
        for (int k = 0; k < 4; ++k) ost.q[o*4+k] = q_new[k];
        real_t ld = UF_OBJ_LDAMP[o];
        real_t ad = UF_OBJ_ADAMP[o];
        if (ld > R(0.0)) {
            real_t s = R(1.0) / (R(1.0) + h * ld);
            ost.v[o*3+0] *= s; ost.v[o*3+1] *= s; ost.v[o*3+2] *= s;
        }
        if (ad > R(0.0)) {
            real_t s = R(1.0) / (R(1.0) + h * ad);
            ost.w[o*3+0] *= s; ost.w[o*3+1] *= s; ost.w[o*3+2] *= s;
        }
        for (int k = 0; k < 3; ++k) if (!r_isfinite(ost.p[o*3+k])) return false;
    }

    // Island-Synchronized Sleep Timer Update
#if UF_SLEEP_ENABLED
    {
        bool any_ready = false;
        for (int o = 0; o < UF_NOBJ_RAW; ++o) {
            if (UF_OBJ_INV_M[o] <= R(0.0) || ost.asleep[o]) {
                ost.eff_sleep_t[o] = R(0.0);
                continue;
            }
            real_t lspd = norm3(ost.v + o * 3);
            real_t aspd = norm3(ost.w + o * 3);
            if (ost.had_con[o] && lspd < UF_SLEEP_LIN && aspd < UF_SLEEP_ANG) {
                ost.sleep_t[o] += h;
            } else {
                ost.sleep_t[o] = R(0.0);
            }
            ost.eff_sleep_t[o] = ost.sleep_t[o];
            if (ost.sleep_t[o] >= UF_SLEEP_TIME) any_ready = true;
        }
        if (any_ready) {
            // Recompute non-swept tight AABBs for current island connectivity
            for (int o = 0; o < UF_NOBJ_RAW; ++o) {
                if (UF_OBJ_INV_M[o] <= R(0.0) || ost.asleep[o]) continue;
                qto_mat(ost.q + o * 4, ost.R + o * 9);
                uf_compute_obj_aabb(o, h, UF_SPEC_MARGIN, false, ost);
            }
            // Synchronize island minimum sleep time so touching clusters sleep atomically!
            for (int pass = 0; pass < UF_NOBJ_RAW; ++pass) {
                bool changed = false;
                for (int oa = 0; oa < UF_NOBJ_RAW; ++oa) {
                    if (UF_OBJ_INV_M[oa] <= R(0.0) || ost.asleep[oa]) continue;
                    for (int ob = oa + 1; ob < UF_NOBJ_RAW; ++ob) {
                        if (UF_OBJ_INV_M[ob] <= R(0.0) || ost.asleep[ob]) continue;
                        if (!uf_aabb_overlap(ost.aabb_lo + oa * 3, ost.aabb_hi + oa * 3,
                                             ost.aabb_lo + ob * 3, ost.aabb_hi + ob * 3)) continue;
                        real_t m = r_min(ost.eff_sleep_t[oa], ost.eff_sleep_t[ob]);
                        if (m < ost.eff_sleep_t[oa]) { ost.eff_sleep_t[oa] = m; changed = true; }
                        if (m < ost.eff_sleep_t[ob]) { ost.eff_sleep_t[ob] = m; changed = true; }
                    }
                }
                if (!changed) break;
            }
            for (int o = 0; o < UF_NOBJ_RAW; ++o) {
                if (UF_OBJ_INV_M[o] <= R(0.0) || ost.asleep[o]) continue;
                if (ost.eff_sleep_t[o] >= UF_SLEEP_TIME) {
                    ost.asleep[o] = 1;
                    ost.v[o*3+0] = R(0.0); ost.v[o*3+1] = R(0.0); ost.v[o*3+2] = R(0.0);
                    ost.w[o*3+0] = R(0.0); ost.w[o*3+1] = R(0.0); ost.w[o*3+2] = R(0.0);
                }
            }
        }
    }
#endif
#endif // UF_NOBJ_RAW > 0

    // ---- 8. Telemetry (Contact Forces, Joint Torques, Max Penetration) ----
#if UF_NB_RAW > 0
    for (int k = 0; k < 3 * UF_NB_RAW; ++k) body_f[k] = R(0.0);
#endif
#if UF_NFEET_RAW > 0
    for (int k = 0; k < 3 * UF_NFEET_RAW; ++k) foot_f[k] = R(0.0);
#endif
#if UF_NOBJ_RAW > 0
    for (int k = 0; k < 3 * UF_NOBJ_RAW; ++k) obj_f[k] = R(0.0);
#endif
    real_t mpen = R(0.0);
    for (int c = 0; c < nc; ++c) {
        real_t pen = UWA(w, UCO(c, UC_PEN));
        if (pen > mpen) mpen = pen;
        real_t l0 = UWA(w, UCO(c, UC_LAM + 0));
        real_t l1 = UWA(w, UCO(c, UC_LAM + 1));
        real_t l2 = UWA(w, UCO(c, UC_LAM + 2));
        real_t fw[3];
        for (int k = 0; k < 3; ++k) {
            fw[k] = inv_h * (l0 * UWA(w, UCO(c, UC_N + k)) + l1 * UWA(w, UCO(c, UC_T1 + k)) + l2 * UWA(w, UCO(c, UC_T2 + k)));
        }
        int ea_t = (int)UWA(w, UCO(c, UC_EA_TYPE));
        int ea_i = (int)UWA(w, UCO(c, UC_EA_ID));
        int eb_t = (int)UWA(w, UCO(c, UC_EB_TYPE));
        int eb_i = (int)UWA(w, UCO(c, UC_EB_ID));
        int fi   = (int)UWA(w, UCO(c, UC_FOOT));
#if UF_NB_RAW > 0
        if (eb_t == ENT_ROBOT) {
            int gb = UF_T2G[eb_i];
            for (int k = 0; k < 3; ++k) body_f[3*gb + k] += fw[k];
        }
        if (ea_t == ENT_ROBOT) {
            int gb = UF_T2G[ea_i];
            for (int k = 0; k < 3; ++k) body_f[3*gb + k] -= fw[k];
        }
#endif
#if UF_NFEET_RAW > 0
        if (fi >= 0) {
            for (int k = 0; k < 3; ++k) foot_f[3*fi + k] += fw[k];
        }
#endif
#if UF_NOBJ_RAW > 0
        if (eb_t == ENT_OBJ) {
            for (int k = 0; k < 3; ++k) obj_f[3*eb_i + k] += fw[k];
        }
        if (ea_t == ENT_OBJ) {
            for (int k = 0; k < 3; ++k) obj_f[3*ea_i + k] -= fw[k];
        }
#endif
    }
    *max_pen_out = mpen;

#if UF_NB_RAW > 0 && UF_NACT_RAW > 0
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int aid = UF_ACT_OF_BODY[b];
        if (aid < 0 || UF_NVB[b] != 1) continue;
        if (UF_USE_INT_PD[b] != 0) {
            real_t ta;
            if (unsat[b]) {
                ta = r_clamp(UF_KP[b] * (tgt[aid] - q[UF_QOFF[b]]) - UF_KD[b] * qd[UF_VOFF[b]], -UF_TAU_MAX[b], UF_TAU_MAX[b]);
            } else {
                ta = tsat[b];
            }
            jtrq[aid] = ta;
        } else {
            jtrq[aid] = (tau_ext != nullptr) ? tau_ext[UF_VOFF[b]] : R(0.0);
        }
    }
#endif
    return true;
}

// ===========================================================================
// Robot Output Writer (World Poses/Twists, Joint Pos/Vel, Equality Residuals)
// ===========================================================================
#if UF_NB_RAW > 0
__device__ __noinline__ void uf_write_robot_outputs(
    UfWs w, const real_t* q, const real_t* qd,
    real_t* x_out, real_t* v_out, real_t* jpos, real_t* jvel, real_t* eqC
) {
    uf_fk(w, q, qd);
    for (int b = 0; b < UF_NB_RAW; ++b) {
        int gb = UF_T2G[b];
        real_t Rb[9], pb[3], qw[4], vb[6];
        uf_ld(w, UKO(b, UK_R), 9, Rb);
        uf_ld(w, UKO(b, UK_P), 3, pb);
        uf_ld(w, UKO(b, UK_QW), 4, qw);
        uf_ld(w, UKO(b, UK_V), 6, vb);
        real_t ab[3] = {UF_ANCHOR_B[3*b], UF_ANCHOR_B[3*b+1], UF_ANCHOR_B[3*b+2]};
        real_t abw[3], ww[3], vl[3], wxa[3];
        uf_mat3_mul_vec(Rb, ab, abw);
        uf_mat3_mul_vec(Rb, vb, ww);
        uf_mat3_mul_vec(Rb, vb + 3, vl);
        cross3(ww, abw, wxa);
        for (int k = 0; k < 3; ++k) {
            x_out[7 * gb + k] = pb[k] - abw[k];
            v_out[6 * gb + k] = vl[k] - wxa[k];
            v_out[6 * gb + 3 + k] = ww[k];
        }
        for (int k = 0; k < 4; ++k) x_out[7 * gb + 3 + k] = qw[k];
    }
    for (int a = 0; a < UF_NACT_RAW; ++a) {
        int qi = UF_Q_OF_ACT[a];
        int vi = UF_V_OF_ACT[a];
        jpos[a] = (qi >= 0) ? q[qi] : R(0.0);
        jvel[a] = (vi >= 0) ? qd[vi] : R(0.0);
    }
#if UF_MEQ_RAW > 0
    uf_eq_eval(w, q, 0);
    for (int k = 0; k < UF_MEQ; ++k) eqC[k] = UWA(w, UEVO(UEV_C, k));
#endif
}
#endif

// ===========================================================================
// Global Entrypoints: Step, FK Sync, Selective/Full Reset
// ===========================================================================
extern "C" __global__ __launch_bounds__(64, 6) void uf_step_kernel(
    int B, int env_offset, int wsB, int n_steps, real_t h, real_t baked_dt,
    int use_tau, int use_body_wrench, int use_obj_wrench,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ mat_mu,
    const int* __restrict__ si, const float* __restrict__ sf,
    const int* __restrict__ hm, const float* __restrict__ hv, const float* __restrict__ hp,
    const int* __restrict__ hf, const int* __restrict__ hfi,
    const int* __restrict__ csid, const float* __restrict__ cxf,
    const long long* __restrict__ bvh_nodes, const long long* __restrict__ bvh_tris,
    const float* __restrict__ bvh_aabb, const float* __restrict__ bvh_mu, const float* __restrict__ bvh_rest,
    const int* __restrict__ beam_meta_i, const real_t* __restrict__ beam_static_f, const real_t* __restrict__ elem_static_f,
    real_t* __restrict__ beam_x_all, real_t* __restrict__ beam_v_all,
    real_t* __restrict__ ten_state_all, const real_t* __restrict__ ten_tgt_all, real_t* __restrict__ ten_tens_all,
    real_t* __restrict__ q_all, real_t* __restrict__ qd_all,
    const real_t* __restrict__ tgt_all,
    const real_t* __restrict__ tau_all,
    const real_t* __restrict__ body_wrench_all,
    real_t* __restrict__ obj_x_all, real_t* __restrict__ obj_v_all,
    const real_t* __restrict__ obj_wrench_all,
    real_t* __restrict__ x_out, real_t* __restrict__ v_out,
    real_t* __restrict__ jpos_out, real_t* __restrict__ jvel_out, real_t* __restrict__ jtrq_out,
    real_t* __restrict__ body_f_out, real_t* __restrict__ foot_f_out, real_t* __restrict__ obj_f_out,
    real_t* __restrict__ eqC_out, real_t* __restrict__ eqF_out,
    int* __restrict__ nc_out, real_t* __restrict__ max_pen_out,
    uint8_t* __restrict__ failed_mask,
    int* __restrict__ con_cache_cnt,
    int* __restrict__ con_cache_key,
    real_t* __restrict__ con_cache_data,
    real_t* __restrict__ obj_sleep_t,
    uint8_t* __restrict__ obj_asleep,
    real_t* __restrict__ ws
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= wsB) return;
    int e = env_offset + tid;
    if (e >= B) return;
    if (failed_mask[e] != 0) return;

    UfWs w;
    w.p = ws + tid;
    w.s = wsB;

    const HullTabs H = make_hull_tabs(hm, hv, hp, hf, hfi, si, sf, csid, cxf);
    UfBvhCtx bvh;
    bvh.nodes = bvh_nodes; bvh.tris = bvh_tris; bvh.aabb = bvh_aabb; bvh.mu = bvh_mu; bvh.rest = bvh_rest;

    UfStepState st;
    real_t* q = st.q;
    real_t* qd = st.qd;
    real_t* tgt = st.tgt;
    real_t* jtrq = st.jtrq;
    real_t* bf_loc = st.bf;
    real_t* ff_loc = st.ff;
    real_t* of_loc = st.of;
    for (int k = 0; k < UF_NQ_RAW; ++k) q[k] = q_all[(size_t)e * UF_NQ_RAW + k];
    for (int k = UF_NQ_RAW; k < UF_NQ; ++k) q[k] = R(0.0);
    for (int k = 0; k < UF_NV_RAW; ++k) qd[k] = qd_all[(size_t)e * UF_NV_RAW + k];
    for (int k = UF_NV_RAW; k < UF_NV; ++k) qd[k] = R(0.0);
    for (int k = 0; k < UF_NACT_RAW; ++k) { tgt[k] = tgt_all[(size_t)e * UF_NACT_RAW + k]; jtrq[k] = R(0.0); }
#if UF_HAS_TENDONS
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        st.ten_state[t] = (ten_state_all != nullptr) ? ten_state_all[(size_t)e * UF_NTEN_RAW + t] : UF_TEN_STATIC_F[t * 14 + 13];
        st.ten_tgt[t]   = (ten_tgt_all   != nullptr) ? ten_tgt_all[(size_t)e * UF_NTEN_RAW + t]   : UF_TEN_STATIC_F[t * 14 + 13];
        st.ten_tens[t]  = (ten_tens_all  != nullptr) ? ten_tens_all[(size_t)e * UF_NTEN_RAW + t]  : R(0.0);
    }
#endif

    UfObjState ost;
#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        const real_t* ox = obj_x_all + ((size_t)e * UF_NOBJ_RAW + o) * 7;
        const real_t* ov = obj_v_all + ((size_t)e * UF_NOBJ_RAW + o) * 6;
        ost.p[o*3+0] = ox[0]; ost.p[o*3+1] = ox[1]; ost.p[o*3+2] = ox[2];
        ost.q[o*4+0] = ox[3]; ost.q[o*4+1] = ox[4]; ost.q[o*4+2] = ox[5]; ost.q[o*4+3] = ox[6];
        ost.v[o*3+0] = ov[0]; ost.v[o*3+1] = ov[1]; ost.v[o*3+2] = ov[2];
        ost.w[o*3+0] = ov[3]; ost.w[o*3+1] = ov[4]; ost.w[o*3+2] = ov[5];
#if UF_SLEEP_ENABLED
        ost.sleep_t[o] = (obj_sleep_t != nullptr) ? obj_sleep_t[(size_t)e * UF_NOBJ + o] : R(0.0);
        ost.asleep[o]  = (obj_asleep != nullptr) ? obj_asleep[(size_t)e * UF_NOBJ + o] : 0;
#endif
    }
#endif

    const real_t* tau_e = (use_tau && UF_NV_RAW > 0) ? (tau_all + (size_t)e * UF_NV_RAW) : nullptr;
    const real_t* bwr_e = (use_body_wrench && UF_NB_RAW > 0) ? (body_wrench_all + (size_t)e * UF_NB_RAW * 6) : nullptr;
    const real_t* owr_e = (use_obj_wrench && UF_NOBJ_RAW > 0) ? (obj_wrench_all + (size_t)e * UF_NOBJ_RAW * 6) : nullptr;

    for (int k = 0; k < UF_NB * 3; ++k) bf_loc[k] = R(0.0);
    for (int k = 0; k < UF_NFEET * 3; ++k) ff_loc[k] = R(0.0);
    for (int k = 0; k < UF_NOBJ * 3; ++k) of_loc[k] = R(0.0);

    int nc = 0;
    real_t mpen = R(0.0);
    for (int s = 0; s < n_steps; ++s) {
        if (!uf_substep(
                w, e, q, qd, tgt, tau_e, bwr_e, ost, owr_e, h, baked_dt,
                sdf_buf, mat_mu, si, sf, H, bvh,
                beam_meta_i, beam_static_f, elem_static_f, beam_x_all, beam_v_all,
                st.ten_state, st.ten_tgt, st.ten_tens,
                con_cache_cnt, con_cache_key, con_cache_data,
                bf_loc, ff_loc, of_loc, jtrq, &nc, &mpen)) {
            failed_mask[e] = 1;
            return;
        }
    }

    // Commit verified finite state & telemetry
#if UF_HAS_TENDONS
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        if (ten_state_all != nullptr) ten_state_all[(size_t)e * UF_NTEN_RAW + t] = st.ten_state[t];
        if (ten_tens_all  != nullptr) ten_tens_all[(size_t)e * UF_NTEN_RAW + t]  = st.ten_tens[t];
    }
#endif
#if UF_NQ_RAW > 0
    for (int k = 0; k < UF_NQ_RAW; ++k) q_all[(size_t)e * UF_NQ_RAW + k] = q[k];
#endif
#if UF_NV_RAW > 0
    for (int k = 0; k < UF_NV_RAW; ++k) qd_all[(size_t)e * UF_NV_RAW + k] = qd[k];
#endif
#if UF_NACT_RAW > 0
    for (int k = 0; k < UF_NACT_RAW; ++k) jtrq_out[(size_t)e * UF_NACT + k] = jtrq[k];
#endif
#if UF_NB_RAW > 0
    real_t* bf_dst = body_f_out + (size_t)e * UF_NB_RAW * 3;
    for (int k = 0; k < UF_NB_RAW * 3; ++k) bf_dst[k] = bf_loc[k];
#endif
#if UF_NFEET_RAW > 0
    real_t* ff_dst = foot_f_out + (size_t)e * UF_NFEET_RAW * 3;
    for (int k = 0; k < UF_NFEET_RAW * 3; ++k) ff_dst[k] = ff_loc[k];
#endif
#if UF_NOBJ_RAW > 0
    real_t* of_dst = obj_f_out + (size_t)e * UF_NOBJ_RAW * 3;
    for (int k = 0; k < UF_NOBJ_RAW * 3; ++k) of_dst[k] = of_loc[k];
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        real_t* ox = obj_x_all + ((size_t)e * UF_NOBJ_RAW + o) * 7;
        real_t* ov = obj_v_all + ((size_t)e * UF_NOBJ_RAW + o) * 6;
        ox[0] = ost.p[o*3+0]; ox[1] = ost.p[o*3+1]; ox[2] = ost.p[o*3+2];
        ox[3] = ost.q[o*4+0]; ox[4] = ost.q[o*4+1]; ox[5] = ost.q[o*4+2]; ox[6] = ost.q[o*4+3];
        ov[0] = ost.v[o*3+0]; ov[1] = ost.v[o*3+1]; ov[2] = ost.v[o*3+2];
        ov[3] = ost.w[o*3+0]; ov[4] = ost.w[o*3+1]; ov[5] = ost.w[o*3+2];
#if UF_SLEEP_ENABLED
        if (obj_sleep_t != nullptr) obj_sleep_t[(size_t)e * UF_NOBJ + o] = ost.sleep_t[o];
        if (obj_asleep  != nullptr) obj_asleep[(size_t)e * UF_NOBJ + o]  = ost.asleep[o];
#endif
    }
#endif
    nc_out[e] = nc;
    max_pen_out[e] = mpen;
#if UF_MEQ_RAW > 0
    for (int k = 0; k < UF_MEQ; ++k) eqF_out[(size_t)e * UF_MEQ + k] = UWA(w, UEVO(UEV_LAM, k)) / h;
#endif
#if UF_NB_RAW > 0
    uf_write_robot_outputs(
        w, q, qd,
        x_out + (size_t)e * UF_NB_RAW * 7, v_out + (size_t)e * UF_NB_RAW * 6,
        jpos_out + (size_t)e * UF_NACT, jvel_out + (size_t)e * UF_NACT,
        eqC_out + (size_t)e * UF_MEQ
    );
#endif
}

extern "C" __global__ void uf_fk_kernel(
    int B, int env_offset, int wsB,
    const real_t* __restrict__ q_all,
    const real_t* __restrict__ qd_all,
    real_t* __restrict__ x_out,
    real_t* __restrict__ v_out,
    real_t* __restrict__ jpos_out,
    real_t* __restrict__ jvel_out,
    real_t* __restrict__ eqC_out,
    real_t* __restrict__ ws
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= wsB) return;
    int e = env_offset + tid;
    if (e >= B) return;
#if UF_NB_RAW > 0
    UfWs w;
    w.p = ws + tid;
    w.s = wsB;
    UfQPair qp;
    real_t* q = qp.q;
    real_t* qd = qp.qd;
    for (int k = 0; k < UF_NQ_RAW; ++k) q[k] = q_all[(size_t)e * UF_NQ_RAW + k];
    for (int k = UF_NQ_RAW; k < UF_NQ; ++k) q[k] = R(0.0);
    for (int k = 0; k < UF_NV_RAW; ++k) qd[k] = qd_all[(size_t)e * UF_NV_RAW + k];
    for (int k = UF_NV_RAW; k < UF_NV; ++k) qd[k] = R(0.0);
    uf_write_robot_outputs(
        w, q, qd,
        x_out + (size_t)e * UF_NB_RAW * 7, v_out + (size_t)e * UF_NB_RAW * 6,
        jpos_out + (size_t)e * UF_NACT, jvel_out + (size_t)e * UF_NACT,
        eqC_out + (size_t)e * UF_MEQ
    );
#endif
}

extern "C" __global__ void uf_reset_kernel(
    int B, int env_offset, int wsB,
    const uint8_t* __restrict__ mask,
    const real_t* __restrict__ beam_rest_int,
    real_t* __restrict__ beam_x_all, real_t* __restrict__ beam_v_all,
    real_t* __restrict__ ten_state_all, real_t* __restrict__ ten_tgt_all, real_t* __restrict__ ten_tens_all,
    real_t* __restrict__ q_all, real_t* __restrict__ qd_all,
    real_t* __restrict__ tgt_all,
    real_t* __restrict__ obj_x_all, real_t* __restrict__ obj_v_all,
    real_t* __restrict__ x_out, real_t* __restrict__ v_out,
    real_t* __restrict__ jpos_out, real_t* __restrict__ jvel_out, real_t* __restrict__ jtrq_out,
    real_t* __restrict__ body_f_out, real_t* __restrict__ foot_f_out, real_t* __restrict__ obj_f_out,
    real_t* __restrict__ eqC_out, real_t* __restrict__ eqF_out,
    int* __restrict__ nc_out, real_t* __restrict__ max_pen_out,
    uint8_t* __restrict__ failed_mask,
    int* __restrict__ con_cache_cnt,
    real_t* __restrict__ obj_sleep_t,
    uint8_t* __restrict__ obj_asleep,
    real_t* __restrict__ ws
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= wsB) return;
    int e = env_offset + tid;
    if (e >= B) return;
    if (mask != nullptr && mask[e] == 0) return;

    UfWs w;
    w.p = ws + tid;
    w.s = wsB;

    UfQPair qp;
    real_t* q = qp.q;
    real_t* qd = qp.qd;
    for (int k = 0; k < UF_NQ_RAW; ++k) { q[k] = UF_Q_DEFAULT[k]; q_all[(size_t)e * UF_NQ_RAW + k] = q[k]; }
    for (int k = UF_NQ_RAW; k < UF_NQ; ++k) q[k] = R(0.0);
    for (int k = 0; k < UF_NV_RAW; ++k) { qd[k] = R(0.0); qd_all[(size_t)e * UF_NV_RAW + k] = R(0.0); }
    for (int k = UF_NV_RAW; k < UF_NV; ++k) qd[k] = R(0.0);
#if UF_NACT_RAW > 0
    for (int a = 0; a < UF_NACT_RAW; ++a) {
        tgt_all[(size_t)e * UF_NACT_RAW + a] = UF_ACT_DEFAULT[a];
        jtrq_out[(size_t)e * UF_NACT + a] = R(0.0);
    }
#endif
#if UF_NB_RAW > 0
    for (int k = 0; k < UF_NB_RAW * 3; ++k) body_f_out[(size_t)e * UF_NB_RAW * 3 + k] = R(0.0);
#endif
#if UF_NFEET_RAW > 0
    for (int k = 0; k < UF_NFEET_RAW * 3; ++k) foot_f_out[(size_t)e * UF_NFEET_RAW * 3 + k] = R(0.0);
#endif
#if UF_MEQ_RAW > 0
    for (int k = 0; k < UF_MEQ; ++k) eqF_out[(size_t)e * UF_MEQ + k] = R(0.0);
#endif
#if UF_NOBJ_RAW > 0
    for (int o = 0; o < UF_NOBJ_RAW; ++o) {
        real_t* ox = obj_x_all + ((size_t)e * UF_NOBJ_RAW + o) * 7;
        real_t* ov = obj_v_all + ((size_t)e * UF_NOBJ_RAW + o) * 6;
        for (int k = 0; k < 7; ++k) ox[k] = UF_OBJ_INIT_X[o * 7 + k];
        for (int k = 0; k < 6; ++k) ov[k] = UF_OBJ_INIT_V[o * 6 + k];
        for (int k = 0; k < 3; ++k) obj_f_out[((size_t)e * UF_NOBJ_RAW + o) * 3 + k] = R(0.0);
        if (obj_sleep_t != nullptr) obj_sleep_t[(size_t)e * UF_NOBJ + o] = R(0.0);
        if (obj_asleep  != nullptr) obj_asleep[(size_t)e * UF_NOBJ + o]  = 0;
    }
#endif
#if UF_HAS_BEAMS && UF_NINT > 0
    for (int ii = 0; ii < UF_NINT; ++ii) {
        real_t* bx = beam_x_all + ((size_t)e * UF_NINT_ALLOC + ii) * 7;
        real_t* bv = beam_v_all + ((size_t)e * UF_NINT_ALLOC + ii) * 6;
        for (int c = 0; c < 7; ++c) bx[c] = beam_rest_int[ii * 7 + c];
        for (int c = 0; c < 6; ++c) bv[c] = R(0.0);
    }
#endif
#if UF_HAS_TENDONS
    for (int t = 0; t < UF_NTEN_RAW; ++t) {
        real_t dcmd = UF_TEN_STATIC_F[t * 14 + 13];
        if (ten_state_all != nullptr) ten_state_all[(size_t)e * UF_NTEN_RAW + t] = dcmd;
        if (ten_tgt_all   != nullptr) ten_tgt_all[(size_t)e * UF_NTEN_RAW + t]   = dcmd;
        if (ten_tens_all  != nullptr) ten_tens_all[(size_t)e * UF_NTEN_RAW + t]  = R(0.0);
    }
#endif
    if (con_cache_cnt != nullptr) con_cache_cnt[e] = 0;
    nc_out[e] = 0;
    max_pen_out[e] = R(0.0);
    failed_mask[e] = 0;
#if UF_NB_RAW > 0
    uf_write_robot_outputs(
        w, q, qd,
        x_out + (size_t)e * UF_NB_RAW * 7, v_out + (size_t)e * UF_NB_RAW * 6,
        jpos_out + (size_t)e * UF_NACT, jvel_out + (size_t)e * UF_NACT,
        eqC_out + (size_t)e * UF_MEQ
    );
#endif
}
"""


# ---------------------------------------------------------------------------
# CUDA Source Codegen & Module Compilation
# ---------------------------------------------------------------------------
def _generate_unified_source(
    scene: CompiledUnifiedScene,
    *,
    use_fp64: bool,
    sdf_code: str,
    has_sdf: bool,
    n_mats: int,
    max_contacts: int,
    max_robot_contacts: int,
    pgs_iters: int,
    proj_iters: int,
    erp: float,
    cfm: float,
    margin: float,
    max_baum: float,
    env_mu: float,
    env_rest: float,
    env_torsional_mu: float,
    env_rolling_mu: float,
    condim: int,
    warm_start_factor: float,
    split_impulse: bool,
    split_impulse_iters: int,
    ccd_enabled: bool,
    sleep_enabled: bool,
    sleep_lin_thresh: float,
    sleep_ang_thresh: float,
    sleep_time_thresh: float,
    obj_sdf_k: int,
    obj_sdf_pts_flat: Sequence[float],
    n_beam_z: int,
    enable_beam_contact: bool | None = None,
    enable_beam_self_contact: bool | None = None,
    beam_contact_k: float | None = None,
    noslip_iters: int = 0,
    noslip_tol: float = 1e-6,
    solref: tuple[float, float] | None = None,
    solimp: tuple[float, float, float, float, float] | None = None,
    coupled_elliptic_cone: bool = False,
) -> tuple[str, dict[str, int]]:
    nb_raw = scene.n_bodies
    nq_raw = scene.n_q
    nv_raw = scene.n_v
    nact_raw = scene.n_act
    nfeet_raw = scene.n_feet
    nobj_raw = len(scene.objects)
    nrcol = len(scene.rcols)
    nself = len(scene.self_pairs)
    nbvh = len(scene.bvhs)
    has_mesh = nbvh > 0
    has_self_col = nself > 0
    has_box_rcol = any(c.kind == 2 for c in scene.rcols)
    has_compound = any(isinstance(sh, CompoundShape) for sh in scene.all_shapes)
    need_narrowphase = has_mesh or (nobj_raw > 0) or has_self_col or has_box_rcol or has_compound
    meq_raw = scene.n_eq_rows
    nlim_raw = sum(1 for b in range(nb_raw) if scene.has_limits[b] and scene.n_v_body[b] in (1, 3))
    fl_list = scene.frictionloss if len(scene.frictionloss) == nv_raw else [0.0] * nv_raw
    nfric_raw = sum(
        1 for b in range(nb_raw) if scene.n_v_body[b] in (1, 3) for d in range(scene.n_v_body[b]) if fl_list[scene.v_offset[b] + d] > 0.0
    )
    cd = int(condim)

    nb = max(nb_raw, 1)
    nq = max(nq_raw, 1)
    nv = max(nv_raw, 1)
    nact = max(nact_raw, 1)
    nfeet = max(nfeet_raw, 1)
    nobj = max(nobj_raw, 1)
    meq = max(meq_raw, 1)
    nnz_l = max(scene.nnz_ltdl, 1)
    max_c = max(int(max_contacts), 1)
    max_rc = max(int(max_robot_contacts), 1) if nb_raw > 0 else 1
    nlim_alloc = max(nlim_raw, 1)
    nfric_alloc = max(nfric_raw, 1)
    max_r_rows = meq + cd * max_rc + nlim_alloc + nfric_alloc
    con_stride = 51
    has_beams = 1 if scene.n_beams > 0 else 0
    nten_raw = int(scene.n_tendons)
    nten = max(nten_raw, 1)
    ten_wp_b_arr = list(scene.ten_wp_body) if (nten_raw > 0 and scene.ten_wp_body) else [0, 0]
    nten_wp = max(len(ten_wp_b_arr), 1)
    ten_wp_l_arr = list(scene.ten_wp_loc) if (nten_raw > 0 and scene.ten_wp_loc) else [0.0] * (nten_wp * 3)
    ten_wp_w_arr = list(scene.ten_wp_wrap) if (nten_raw > 0 and scene.ten_wp_wrap) else [0.0] * nten_wp
    ten_meta_arr = list(scene.ten_meta_i) if (nten_raw > 0 and scene.ten_meta_i) else [0, 0, -1, 3, 0]
    ten_sf_arr = list(scene.ten_static_f) if (nten_raw > 0 and scene.ten_static_f) else [0.0] * 14
    max_ten_wp = max((int(scene.ten_meta_i[t * 5 + 1]) for t in range(nten_raw)), default=2)
    max_ten_wp = max(max_ten_wp, 2)
    max_ten_seg = max(max_ten_wp - 1, 1)
    eff_beam_con = (
        bool(scene.enable_beam_contact)
        if enable_beam_contact is None
        else (bool(enable_beam_contact) and bool(scene.enable_beam_contact))
    )
    eff_beam_sc = (
        bool(scene.enable_beam_self_contact)
        if enable_beam_self_contact is None
        else bool(enable_beam_self_contact)
    )
    eff_bm_sc_k = float(scene.beam_contact_k if beam_contact_k is None else beam_contact_k)
    nint_alloc = max(scene.n_beam_int, 1)
    bm_owner_arr = (
        list(scene.beam_int_owner)
        if (scene.n_beam_int > 0 and len(scene.beam_int_owner) == scene.n_beam_int)
        else [0] * nint_alloc
    )
    bm_radii_arr = (
        list(scene.beam_int_radii)
        if (scene.n_beam_int > 0 and len(scene.beam_int_radii) == scene.n_beam_int)
        else [0.0] * nint_alloc
    )

    off: dict[str, int] = {}
    cur = 0
    for key, size in (
        ('KIN', nb * 34 if nb_raw > 0 else 1),
        ('ACC', nb * 12 if nb_raw > 0 else 1),
        ('IC', nb * 10 if nb_raw > 0 else 1),
        ('JR', max_r_rows * nv if nv_raw > 0 else 1),
        ('ZR', max_r_rows * nv if nv_raw > 0 else 1),
        ('EQA', meq * meq if meq_raw > 0 else 1),
        ('EQV', 4 * meq if meq_raw > 0 else 1),
        ('CON', max_c * con_stride),
        ('LIM', nlim_alloc * 6 if nlim_raw > 0 else 1),
        ('FRIC', nfric_alloc * 4 if nfric_raw > 0 else 1),
        ('BEAMZ', max(n_beam_z, 1) * 78 if has_beams else 1),
    ):
        off[key] = cur
        cur += size
    off['TOTAL'] = cur

    fp = use_fp64
    piv_rel = 1e-9 if fp else 2e-5
    proj_tol = 1e-13 if fp else 2e-7

    eqs = scene.eqs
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

    # Robot table defaults when nb_raw == 0
    p_arr = scene.parent or [-1]
    jt_arr = scene.joint_type or [JOINT_FIXED]
    qo_arr = scene.q_offset or [0]
    vo_arr = scene.v_offset or [0]
    nvb_arr = scene.n_v_body or [0]
    t2g_arr = scene.tree_to_graph or [0]
    aob_arr = scene.act_idx_of_body or [-1]
    upd_arr = scene.use_internal_pd or [0]
    hlim_arr = scene.has_limits or [0]
    qoa_arr = scene.q_idx_of_act or [-1]
    voa_arr = scene.v_idx_of_act or [-1]
    xt_p = [v for p in scene.X_T_pos for v in p] or [0.0, 0.0, 0.0]
    xt_q = [v for q in scene.X_T_quat for v in q] or [0.0, 0.0, 0.0, 1.0]
    ab_f = [v for a in scene.anchor_b for v in a] or [0.0, 0.0, 0.0]
    ax_f = [v for a in scene.axis_local for v in a] or [0.0, 0.0, 1.0]
    cm_f = [v for c in scene.com for v in c] or [0.0, 0.0, 0.0]
    i10_f = scene.I10 or [0.0] * 10
    kp_f = scene.kp or [0.0]
    kd_f = scene.kd or [0.0]
    tmax_f = scene.tau_max or [0.0]
    wmax_f = scene.omega_max or [0.0]
    qmin_f = scene.q_min or [0.0]
    qmax_f = scene.q_max or [0.0]
    arm_f = scene.armature or [0.0]
    fl_f = fl_list or [0.0]
    qdef_f = scene.q_default or [0.0]
    adef_f = scene.act_default or [0.0]
    rp_arr = scene.ltdl_row_ptr if nv_raw > 0 else [0, 0]
    ci_arr = scene.ltdl_col_idx or [0]
    lut_arr = scene.ltdl_lut if nv_raw > 0 else [-1]

    # Object tables
    objs = scene.objects
    obj_shid = [o.shape_id for o in objs] or [0]
    obj_im = [o.inv_mass for o in objs] or [0.0]
    obj_ii = [float(v) for o in objs for v in o.inv_inertia.reshape(9)] or [0.0] * 9
    obj_br = [o.bound_rad for o in objs] or [0.0]
    obj_half = [float(v) for o in objs for v in o.half_extents] or [0.1, 0.1, 0.1]
    obj_rmin = [o.rmin for o in objs] or [0.05]
    obj_mu = [o.mu for o in objs] or [0.6]
    obj_tmu = [o.torsional_mu for o in objs] or [0.0]
    obj_rmu = [o.rolling_mu for o in objs] or [0.0]
    obj_rs = [o.restitution for o in objs] or [0.0]
    obj_ld = [o.lin_damp for o in objs] or [0.0]
    obj_ad = [o.ang_damp for o in objs] or [0.0]
    obj_ix = [v for o in objs for v in o.init_x] or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    obj_iv = [v for o in objs for v in o.init_v] or [0.0] * 6

    hdr = f"""
#define FG_USE_FP64 {1 if fp else 0}
#define UF_NB {nb}
#define UF_NB_RAW {nb_raw}
#define UF_NQ {nq}
#define UF_NQ_RAW {nq_raw}
#define UF_NV {nv}
#define UF_NV_RAW {nv_raw}
#define UF_NACT {nact}
#define UF_NACT_RAW {nact_raw}
#define UF_NFEET {nfeet}
#define UF_NFEET_RAW {nfeet_raw}
#define UF_NOBJ {nobj}
#define UF_NOBJ_RAW {nobj_raw}
#define UF_NRCOL {nrcol}
#define UF_NSELF {nself}
#define UF_NBVH {nbvh}
#define UF_HAS_MESH {1 if has_mesh else 0}
#define UF_HAS_BOX_RCOL {1 if has_box_rcol else 0}
#define UF_NEED_NARROWPHASE {1 if need_narrowphase else 0}
#define UF_HAS_SDF {1 if has_sdf else 0}
#define UF_NMATS {max(n_mats, 1)}
#define UF_MAX_C {max_c}
#define UF_MAX_RC {max_rc}
#define UF_NEQ {len(eqs)}
#define UF_MEQ {meq}
#define UF_MEQ_RAW {meq_raw}
#define UF_NLIM_RAW {nlim_raw}
#define UF_NLIM_ALLOC {nlim_alloc}
#define UF_NFRIC_RAW {nfric_raw}
#define UF_NFRIC_ALLOC {nfric_alloc}
#define UF_CONDIM {cd}
#define UF_SPLIT_IMPULSE {1 if (split_impulse and solref is None) else 0}
#define UF_SPLIT_ITERS {max(int(split_impulse_iters), 1)}
#define UF_CCD_ENABLED {1 if ccd_enabled else 0}
#define UF_SLEEP_ENABLED {1 if sleep_enabled else 0}
#define UF_WARM_ENABLED {1 if float(warm_start_factor) > 0.0 else 0}
#define UF_NNZ_L {nnz_l}
#define UF_NNZ_L_RAW {scene.nnz_ltdl}
#define UF_NBEAMS {scene.n_beams}
#define UF_NINT {scene.n_beam_int}
#define UF_NINT_ALLOC {max(scene.n_beam_int, 1)}
#define UF_HAS_BEAMS {has_beams}
#define UF_ENABLE_BEAM_CONTACT {1 if eff_beam_con else 0}
#define UF_ENABLE_BEAM_SELF_CONTACT {1 if eff_beam_sc else 0}
#define UF_BEAM_SC_K R({eff_bm_sc_k!r})
#define UF_NTEN_RAW {nten_raw}
#define UF_NTEN {nten}
#define UF_HAS_TENDONS {1 if nten_raw > 0 else 0}
#define UF_NTEN_WP {nten_wp}
#define UF_MAX_TEN_WP {max_ten_wp}
#define UF_MAX_TEN_SEG {max_ten_seg}
#define UF_OBJ_SDF_K {max(obj_sdf_k, 1)}
#define UF_PGS_ITERS {int(pgs_iters)}
#define UF_PROJ_ITERS {int(proj_iters)}
#define UF_CON_STRIDE {con_stride}
#define UF_CACHE_STRIDE 9
#define UF_J_FREE {JOINT_FREE}
#define UF_J_FIXED {JOINT_FIXED}
#define UF_J_REV {JOINT_REVOLUTE}
#define UF_J_PRIS {JOINT_PRISMATIC}
#define UF_J_SPH {JOINT_SPHERICAL}
#define UF_HAS_SPHERICAL {1 if any(jt == JOINT_SPHERICAL for jt in scene.joint_type) else 0}
#define UF_OFF_KIN {off['KIN']}
#define UF_OFF_ACC {off['ACC']}
#define UF_OFF_IC {off['IC']}
#define UF_OFF_JR {off['JR']}
#define UF_OFF_ZR {off['ZR']}
#define UF_OFF_EQA {off['EQA']}
#define UF_OFF_EQV {off['EQV']}
#define UF_OFF_CON {off['CON']}
#define UF_OFF_LIM {off['LIM']}
#define UF_OFF_FRIC {off['FRIC']}
#define UF_OFF_BEAMZ {off['BEAMZ']}
""" + _load_common_cuh() + ("\n" + COLLISION_DEVICE_CUH if need_narrowphase else "\n") + f"""

#define UF_ERP R({float(erp)!r})
#define UF_CFM R({float(cfm)!r})
#define UF_SPEC_MARGIN R({float(margin)!r})
#define UF_MAX_BAUM R({float(max_baum)!r})
#define UF_ENV_MU R({float(env_mu)!r})
#define UF_ENV_REST R({float(env_rest)!r})
#define UF_ENV_TMU R({float(env_torsional_mu)!r})
#define UF_ENV_RMU R({float(env_rolling_mu)!r})
#define UF_WARM_FACTOR R({float(warm_start_factor)!r})
#define UF_SLEEP_LIN R({float(sleep_lin_thresh)!r})
#define UF_SLEEP_ANG R({float(sleep_ang_thresh)!r})
#define UF_SLEEP_TIME R({float(sleep_time_thresh)!r})
#define UF_PIV_REL R({piv_rel!r})
#define UF_PROJ_TOL R({proj_tol!r})
#define UF_NOSLIP_ITERS {max(int(noslip_iters), 0)}
#define UF_NOSLIP_TOL R({float(noslip_tol)!r})
#define UF_USE_SOLREF {1 if solref is not None else 0}
#define UF_SOLREF_0 R({float(solref[0]) if solref is not None else 0.02!r})
#define UF_SOLREF_1 R({float(solref[1]) if solref is not None else 1.0!r})
#define UF_SOLIMP_DMIN R({float(solimp[0]) if solimp is not None else 0.9!r})
#define UF_SOLIMP_DMAX R({float(solimp[1]) if solimp is not None else 0.95!r})
#define UF_SOLIMP_WIDTH R({float(solimp[2]) if solimp is not None else 0.001!r})
#define UF_SOLIMP_MID R({float(solimp[3]) if solimp is not None else 0.5!r})
#define UF_SOLIMP_POW R({float(solimp[4]) if solimp is not None else 2.0!r})
#define UF_ELLIPTIC_CONE {1 if coupled_elliptic_cone else 0}

{sdf_code}

__device__ static const real_t UF_GRAV[3] = {{{_fr(scene.gravity, fp)}}};
__device__ static const int UF_PARENT[UF_NB] = {{{_fi(p_arr)}}};
__device__ static const int UF_JTYPE[UF_NB] = {{{_fi(jt_arr)}}};
__device__ static const int UF_QOFF[UF_NB] = {{{_fi(qo_arr)}}};
__device__ static const int UF_VOFF[UF_NB] = {{{_fi(vo_arr)}}};
__device__ static const int UF_NVB[UF_NB] = {{{_fi(nvb_arr)}}};
__device__ static const int UF_T2G[UF_NB] = {{{_fi(t2g_arr)}}};
__device__ static const int UF_ACT_OF_BODY[UF_NB] = {{{_fi(aob_arr)}}};
__device__ static const int UF_USE_INT_PD[UF_NB] = {{{_fi(upd_arr)}}};
__device__ static const int UF_HAS_LIM[UF_NB] = {{{_fi(hlim_arr)}}};
__device__ static const int UF_Q_OF_ACT[UF_NACT] = {{{_fi(qoa_arr)}}};
__device__ static const int UF_V_OF_ACT[UF_NACT] = {{{_fi(voa_arr)}}};
__device__ static const real_t UF_XT_POS[UF_NB * 3] = {{{_fr(xt_p, fp)}}};
__device__ static const real_t UF_XT_QUAT[UF_NB * 4] = {{{_fr(xt_q, fp)}}};
__device__ static const real_t UF_ANCHOR_B[UF_NB * 3] = {{{_fr(ab_f, fp)}}};
__device__ static const real_t UF_AXIS[UF_NB * 3] = {{{_fr(ax_f, fp)}}};
__device__ static const real_t UF_COM[UF_NB * 3] = {{{_fr(cm_f, fp)}}};
__device__ static const real_t UF_I10[UF_NB * 10] = {{{_fr(i10_f, fp)}}};
__device__ static const real_t UF_KP[UF_NB] = {{{_fr(kp_f, fp)}}};
__device__ static const real_t UF_KD[UF_NB] = {{{_fr(kd_f, fp)}}};
__device__ static const real_t UF_TAU_MAX[UF_NB] = {{{_fr(tmax_f, fp)}}};
__device__ static const real_t UF_OMEGA_MAX[UF_NB] = {{{_fr(wmax_f, fp)}}};
__device__ static const real_t UF_QMIN[UF_NB] = {{{_fr(qmin_f, fp)}}};
__device__ static const real_t UF_QMAX[UF_NB] = {{{_fr(qmax_f, fp)}}};
__device__ static const real_t UF_ARMATURE[UF_NV] = {{{_fr(arm_f, fp)}}};
__device__ static const real_t UF_FRICLOSS[UF_NV] = {{{_fr(fl_f, fp)}}};
__device__ static const real_t UF_Q_DEFAULT[UF_NQ] = {{{_fr(qdef_f, fp)}}};
__device__ static const real_t UF_ACT_DEFAULT[UF_NACT] = {{{_fr(adef_f, fp)}}};
__device__ static const int UF_LTDL_ROW_PTR[UF_NV + 1] = {{{_fi(rp_arr)}}};
__device__ static const int UF_LTDL_COL_IDX[UF_NNZ_L] = {{{_fi(ci_arr)}}};
__device__ static const int16_t UF_LTDL_LUT[UF_NV * UF_NV] = {{{_fi(lut_arr)}}};

__device__ static const int UF_OBJ_SHID[UF_NOBJ] = {{{_fi(obj_shid)}}};
__device__ static const real_t UF_OBJ_INV_M[UF_NOBJ] = {{{_fr(obj_im, fp)}}};
__device__ static const real_t UF_OBJ_INV_I[UF_NOBJ * 9] = {{{_fr(obj_ii, fp)}}};
__device__ static const real_t UF_OBJ_BRAD[UF_NOBJ] = {{{_fr(obj_br, fp)}}};
__device__ static const real_t UF_OBJ_HALF[UF_NOBJ * 3] = {{{_fr(obj_half, fp)}}};
__device__ static const real_t UF_OBJ_RMIN[UF_NOBJ] = {{{_fr(obj_rmin, fp)}}};
__device__ static const real_t UF_OBJ_MU[UF_NOBJ] = {{{_fr(obj_mu, fp)}}};
__device__ static const real_t UF_OBJ_TMU[UF_NOBJ] = {{{_fr(obj_tmu, fp)}}};
__device__ static const real_t UF_OBJ_RMU[UF_NOBJ] = {{{_fr(obj_rmu, fp)}}};
__device__ static const real_t UF_OBJ_REST[UF_NOBJ] = {{{_fr(obj_rs, fp)}}};
__device__ static const real_t UF_OBJ_LDAMP[UF_NOBJ] = {{{_fr(obj_ld, fp)}}};
__device__ static const real_t UF_OBJ_ADAMP[UF_NOBJ] = {{{_fr(obj_ad, fp)}}};
__device__ static const real_t UF_OBJ_INIT_X[UF_NOBJ * 7] = {{{_fr(obj_ix, fp)}}};
__device__ static const real_t UF_OBJ_INIT_V[UF_NOBJ * 6] = {{{_fr(obj_iv, fp)}}};
__device__ static const real_t UF_OBJ_SDF_PTS[UF_NOBJ * UF_OBJ_SDF_K * 4] = {{{_fr(obj_sdf_pts_flat or [-1.0]*4, fp)}}};

__device__ static const int UF_EQ_KIND[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('kind'))}}};
__device__ static const int UF_EQ_BA[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('tb_a', -1))}}};
__device__ static const int UF_EQ_BB[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('tb_b', -1))}}};
__device__ static const int UF_EQ_QA[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('qa'))}}};
__device__ static const int UF_EQ_QB[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('qb'))}}};
__device__ static const int UF_EQ_VA[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('va'))}}};
__device__ static const int UF_EQ_VB[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('vb'))}}};
__device__ static const int UF_EQ_ROW0[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('row0'))}}};
__device__ static const int UF_EQ_NROWS[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fi(eqa('n_rows'))}}};
__device__ static const real_t UF_EQ_MULT[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fr(eqa('mult', 0.0), fp)}}};
__device__ static const real_t UF_EQ_OFF[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fr(eqa('off', 0.0), fp)}}};
__device__ static const real_t UF_EQ_DIST[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fr(eqa('dist', 0.0), fp)}}};
__device__ static const real_t UF_EQ_ERP[UF_NEQ > 0 ? UF_NEQ : 1] = {{{_fr(eqa('erp', 0.0), fp)}}};
__device__ static const real_t UF_EQ_ANC_A[(UF_NEQ > 0 ? UF_NEQ : 1) * 3] = {{{_fr(anc_a, fp)}}};
__device__ static const real_t UF_EQ_ANC_B[(UF_NEQ > 0 ? UF_NEQ : 1) * 3] = {{{_fr(anc_b, fp)}}};
__device__ static const real_t UF_EQ_QREL[(UF_NEQ > 0 ? UF_NEQ : 1) * 4] = {{{_fr(qrel, fp)}}};
__device__ static const real_t UF_EQ_ROW_CFM[UF_MEQ] = {{{_fr(row_cfm, fp)}}};

__device__ static const int UF_TEN_META_I[UF_NTEN * 5] = {{{_fi(ten_meta_arr)}}};
__device__ static const int UF_TEN_WP_BODY[UF_NTEN_WP] = {{{_fi(ten_wp_b_arr)}}};
__device__ static const real_t UF_TEN_WP_LOC[UF_NTEN_WP * 3] = {{{_fr(ten_wp_l_arr, fp)}}};
__device__ static const real_t UF_TEN_WP_WRAP[UF_NTEN_WP] = {{{_fr(ten_wp_w_arr, fp)}}};
__device__ static const real_t UF_TEN_STATIC_F[UF_NTEN * 14] = {{{_fr(ten_sf_arr, fp)}}};
__device__ static const int UF_BEAM_INT_OWNER[UF_NINT_ALLOC] = {{{_fi(bm_owner_arr)}}};
__device__ static const real_t UF_BEAM_INT_RADII[UF_NINT_ALLOC] = {{{_fr(bm_radii_arr, fp)}}};
"""

    if nv_raw > 0:
        if len(scene.body_anc_start) == nb_raw and len(scene.body_comp_start) == nb_raw and len(scene.dof_body) == nv_raw:
            anc_st = scene.body_anc_start
            anc_cn = scene.body_anc_cnt
            anc_df = scene.body_anc_dofs
            cmp_st = scene.body_comp_start
            cmp_cn = scene.body_comp_cnt
            cmp_df = scene.body_comp_dofs
            dof_b = scene.dof_body
        else:
            anc_st, anc_cn, anc_df, cmp_st, cmp_cn, cmp_df, dof_b = _compute_body_sparsity_tables(
                nb_raw, nv_raw, p_arr, vo_arr, nvb_arr, rp_arr, ci_arr
            )
        hdr += f"""
__device__ static const int UF_BODY_ANC_START[UF_NB] = {{{_fi(anc_st)}}};
__device__ static const int UF_BODY_ANC_CNT[UF_NB] = {{{_fi(anc_cn)}}};
__device__ static const int UF_BODY_ANC_DOFS[{max(len(anc_df), 1)}] = {{{_fi(anc_df or [0])}}};
__device__ static const int UF_BODY_COMP_START[UF_NB] = {{{_fi(cmp_st)}}};
__device__ static const int UF_BODY_COMP_CNT[UF_NB] = {{{_fi(cmp_cn)}}};
__device__ static const int UF_BODY_COMP_DOFS[{max(len(cmp_df), 1)}] = {{{_fi(cmp_df or [0])}}};
__device__ static const int UF_DOF_BODY[UF_NV] = {{{_fi(dof_b)}}};
"""

    if nrcol > 0:
        cols = scene.rcols
        hdr += f"""
__device__ static const int UF_RCOL_BODY[UF_NRCOL] = {{{_fi([c.body_id for c in cols])}}};
__device__ static const int UF_RCOL_FOOT[UF_NRCOL] = {{{_fi([c.foot_id for c in cols])}}};
__device__ static const int UF_RCOL_SHID[UF_NRCOL] = {{{_fi([c.shape_id for c in cols])}}};
__device__ static const int UF_RCOL_KIND[UF_NRCOL] = {{{_fi([c.kind for c in cols])}}};
__device__ static const real_t UF_RCOL_LPOS[UF_NRCOL * 3] = {{{_fr([v for c in cols for v in c.local_pos], fp)}}};
__device__ static const real_t UF_RCOL_LR[UF_NRCOL * 9] = {{{_fr([v for c in cols for v in c.local_R], fp)}}};
__device__ static const real_t UF_RCOL_PA[UF_NRCOL * 3] = {{{_fr([v for c in cols for v in c.p_a], fp)}}};
__device__ static const real_t UF_RCOL_PB[UF_NRCOL * 3] = {{{_fr([v for c in cols for v in c.p_b], fp)}}};
__device__ static const real_t UF_RCOL_BHALF[UF_NRCOL * 3] = {{{_fr([v for c in cols for v in c.box_half], fp)}}};
__device__ static const real_t UF_RCOL_RAD[UF_NRCOL] = {{{_fr([c.radius for c in cols], fp)}}};
__device__ static const real_t UF_RCOL_LEN[UF_NRCOL] = {{{_fr([c.length for c in cols], fp)}}};
__device__ static const real_t UF_RCOL_BRAD[UF_NRCOL] = {{{_fr([c.bound_rad for c in cols], fp)}}};
__device__ static const real_t UF_RCOL_MU[UF_NRCOL] = {{{_fr([c.mu for c in cols], fp)}}};
__device__ static const real_t UF_RCOL_TMU[UF_NRCOL] = {{{_fr([c.torsional_mu for c in cols], fp)}}};
__device__ static const real_t UF_RCOL_RMU[UF_NRCOL] = {{{_fr([c.rolling_mu for c in cols], fp)}}};
__device__ static const real_t UF_RCOL_REST[UF_NRCOL] = {{{_fr([c.restitution for c in cols], fp)}}};
"""
    if nself > 0:
        hdr += f"""
__device__ static const int UF_SELF_A[UF_NSELF] = {{{_fi([p[0] for p in scene.self_pairs])}}};
__device__ static const int UF_SELF_B[UF_NSELF] = {{{_fi([p[1] for p in scene.self_pairs])}}};
"""
    return hdr + _UNIFIED_KERNEL_BODY, off


def _pack_beams(
    scene: CompiledUnifiedScene,
    dt: float,
    device: torch.device,
    dtype: torch.dtype,
    *,
    enable_beam_contact: bool | None = None,
    beam_contact_k: float | None = None,
    beam_contact_c: float | None = None,
    beam_contact_mu: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack hybrid beam static metadata and rest poses for NVRTC."""
    if not scene.beams:
        z_i = torch.zeros((1,), device=device, dtype=torch.int32)
        z_f = torch.zeros((1,), device=device, dtype=dtype)
        return z_i, z_f, z_f, z_f, 0
    eff_con = (
        bool(scene.enable_beam_contact)
        if enable_beam_contact is None
        else (bool(enable_beam_contact) and bool(scene.enable_beam_contact))
    )
    kc_def = float(scene.beam_contact_k if beam_contact_k is None else beam_contact_k)
    cc_def = float(scene.beam_contact_c if beam_contact_c is None else beam_contact_c)
    mu_def = float(scene.beam_contact_mu if beam_contact_mu is None else beam_contact_mu)
    meta_i: list[int] = []
    beam_f: list[float] = []
    elem_f: list[float] = []
    rest_int: list[float] = []
    elem_off = 0
    z_off = 0
    for nb_off, int_off_base, bmc in scene.beams:
        tb_a = nb_off + int(bmc.body_a)
        tb_b = -1 if int(bmc.body_b) < 0 else (nb_off + int(bmc.body_b))
        is_cant = tb_b < 0
        E_n = int(bmc.n_elem)
        int_off = int_off_base + int(bmc.int_node_start)
        m_int = E_n if is_cant else (E_n - 1)
        node_col_en = 1 if (eff_con and bool(bmc.enable_node_contact)) else 0
        meta_i.extend([tb_a, tb_b, E_n, elem_off, int_off, z_off, node_col_en])
        kc_b = getattr(bmc, 'contact_k', None)
        cc_b = getattr(bmc, 'contact_c', None)
        mu_b = getattr(bmc, 'contact_mu', None)
        kc_v = float(kc_def if kc_b is None else kc_b)
        cc_v = float(cc_def if cc_b is None else cc_b)
        mu_v = float(mu_def if mu_b is None else mu_b)
        beam_f.extend([
            *bmc.clamp_a_7d,
            *bmc.clamp_b_7d,
            float(bmc.rayleigh_alpha),
            float(bmc.rayleigh_beta),
            float(bmc.contact_node_radius_m),
            kc_v,
            cc_v,
            mu_v,
        ])
        cM = 1.0 + dt * float(bmc.rayleigh_alpha)
        cK = dt * float(bmc.rayleigh_beta) + dt * dt
        for ei in range(E_n):
            Ke = torch.from_numpy(bmc.K_e[ei])
            Me = torch.from_numpy(bmc.M_e[ei])
            Ae = cM * Me + cK * Ke
            elem_f.append(float(bmc.element_lengths_m[ei]))
            elem_f.extend(float(v) for v in bmc.u_rest[ei].tolist())
            elem_f.extend(_pack_sparse26(Ke))
            elem_f.extend(_pack_sparse26(Me))
            elem_f.extend(_pack_sparse26(Ae))
        # Interior node rest poses
        for k_i in range(1, m_int + 1):
            rest_int.extend(float(v) for v in bmc.node_poses_7d[k_i])
        elem_off += E_n
        z_off += max(m_int, 0)
    return (
        torch.tensor(meta_i, device=device, dtype=torch.int32).contiguous(),
        torch.tensor(beam_f, device=device, dtype=dtype).contiguous(),
        torch.tensor(elem_f, device=device, dtype=dtype).contiguous(),
        torch.tensor(rest_int or [0.0] * 7, device=device, dtype=dtype).contiguous(),
        z_off,
    )


@dataclass
class CompiledUnifiedModule:
    mod: NvrtcModule
    topology_hash: str
    ws_reals: int
    sdf_buf: torch.Tensor
    mat_mu: torch.Tensor
    shape_tabs: _ShapeTables
    mesh_tabs: _MeshTables
    bvh_mu: torch.Tensor
    bvh_rest: torch.Tensor
    beam_meta_i: torch.Tensor
    beam_static_f: torch.Tensor
    elem_static_f: torch.Tensor
    beam_rest_int: torch.Tensor


def compile_unified_module(
    scene: CompiledUnifiedScene,
    *,
    dt: float,
    device: torch.device,
    dtype: torch.dtype,
    max_contacts: int,
    max_robot_contacts: int,
    pgs_iters: int,
    proj_iters: int,
    erp: float,
    cfm: float,
    speculative_margin: float,
    max_baumgarte_vel: float,
    env_mu: float,
    env_rest: float,
    env_torsional_mu: float = 0.005,
    env_rolling_mu: float = 0.0005,
    condim: int = 3,
    warm_start_factor: float = 0.8,
    split_impulse: bool = True,
    split_impulse_iters: int = 16,
    ccd_enabled: bool = True,
    sleep_enabled: bool = False,
    sleep_lin_thresh: float = 0.05,
    sleep_ang_thresh: float = 0.10,
    sleep_time_thresh: float = 0.35,
    enable_beam_contact: bool = True,
    enable_beam_self_contact: bool | None = None,
    beam_contact_k: float = 4000.0,
    beam_contact_c: float = 20.0,
    beam_contact_mu: float = 0.5,
    noslip_iters: int = 0,
    noslip_tol: float = 1e-6,
    solref: tuple[float, float] | None = None,
    solimp: tuple[float, float, float, float, float] | None = None,
    coupled_elliptic_cone: bool = False,
    fast_math: bool = False,
) -> CompiledUnifiedModule:
    """Emit CUDA source for ``scene`` and compile/load via SHA-256 cached ``NvrtcModule``."""
    use_fp64 = dtype == torch.float64
    use_fast_math = bool(fast_math) and (not use_fp64)
    nvrtc_opts = _NVRTC_OPTS + (('--use_fast_math',) if use_fast_math else ())
    has_sdf = (scene.sdf_world is not None) and bool(scene.sdf_world.primitives)
    if has_sdf:
        assert scene.sdf_world is not None
        sdf_code, sdf_vals = _SdfCodegen().emit(scene.sdf_world)
        mats = scene.sdf_world.materials
        mu_vals = [float(m.mu_scale) for m in mats] if mats else [1.0]
    else:
        sdf_code = (
            '__device__ __noinline__ SdfHit sdf_world_query('
            'real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) { return sdf_empty(px, py, pz); }\n'
        )
        sdf_vals = [0.0]
        mu_vals = [1.0]

    sdf_buf = torch.tensor(sdf_vals if sdf_vals else [0.0], device=device, dtype=dtype).contiguous()
    mat_mu = torch.tensor(mu_vals, device=device, dtype=dtype).contiguous()
    shape_tabs = _ShapeTables(scene.all_shapes, device)
    mesh_tabs = _MeshTables([b[0] for b in scene.bvhs], device)
    bvh_mu = torch.tensor([float(b[1]) for b in scene.bvhs] or [float(env_mu)], device=device, dtype=torch.float32).contiguous()
    bvh_rest = torch.tensor([float(b[2]) for b in scene.bvhs] or [float(env_rest)], device=device, dtype=torch.float32).contiguous()

    # Precompute per-object SDF probe points (up to 16 probes/object)
    obj_sdf_k = 16
    obj_sdf_flat: list[float] = []
    if scene.objects:
        for obj in scene.objects:
            pts = _sdf_samples(obj.shape, obj_sdf_k)
            padded = np.full((obj_sdf_k, 4), -1.0, dtype=np.float64)
            padded[: pts.shape[0]] = pts
            obj_sdf_flat.extend(padded.reshape(-1).tolist())
    else:
        obj_sdf_flat = [-1.0] * (obj_sdf_k * 4)

    kc_arg = beam_contact_k if beam_contact_k != 4000.0 else scene.beam_contact_k
    cc_arg = beam_contact_c if beam_contact_c != 20.0 else scene.beam_contact_c
    mu_arg = beam_contact_mu if beam_contact_mu != 0.5 else scene.beam_contact_mu
    beam_meta_i, beam_static_f, elem_static_f, beam_rest_int, n_beam_z = _pack_beams(
        scene,
        dt,
        device,
        dtype,
        enable_beam_contact=enable_beam_contact,
        beam_contact_k=kc_arg,
        beam_contact_c=cc_arg,
        beam_contact_mu=mu_arg,
    )

    src, off = _generate_unified_source(
        scene,
        use_fp64=use_fp64,
        sdf_code=sdf_code,
        has_sdf=has_sdf,
        n_mats=len(mu_vals),
        max_contacts=max_contacts,
        max_robot_contacts=max_robot_contacts,
        pgs_iters=pgs_iters,
        proj_iters=proj_iters,
        erp=erp,
        cfm=cfm,
        margin=speculative_margin,
        max_baum=max_baumgarte_vel,
        env_mu=env_mu,
        env_rest=env_rest,
        env_torsional_mu=env_torsional_mu,
        env_rolling_mu=env_rolling_mu,
        condim=condim,
        warm_start_factor=warm_start_factor,
        split_impulse=split_impulse,
        split_impulse_iters=split_impulse_iters,
        ccd_enabled=ccd_enabled,
        sleep_enabled=sleep_enabled,
        sleep_lin_thresh=sleep_lin_thresh,
        sleep_ang_thresh=sleep_ang_thresh,
        sleep_time_thresh=sleep_time_thresh,
        obj_sdf_k=obj_sdf_k,
        obj_sdf_pts_flat=obj_sdf_flat,
        n_beam_z=n_beam_z,
        enable_beam_contact=enable_beam_contact,
        enable_beam_self_contact=enable_beam_self_contact,
        beam_contact_k=kc_arg,
        noslip_iters=noslip_iters,
        noslip_tol=noslip_tol,
        solref=solref,
        solimp=solimp,
        coupled_elliptic_cone=coupled_elliptic_cone,
    )
    hash_src = src if not use_fast_math else (src + '\n// fast_math=1')
    digest = hashlib.sha256(hash_src.encode('utf-8')).hexdigest()[:14]
    name = f'fg_unified_v2_{"fp64" if use_fp64 else "fp32"}_{digest}'
    with torch.cuda.device(device):
        # Strictly content-hashed cache inside NvrtcModule.get_cached (never data_ptr!)
        mod = NvrtcModule.get_cached(src, name, extra_opts=nvrtc_opts, use_cache=True)
        mod.func('uf_step_kernel')
        mod.func('uf_fk_kernel')
        mod.func('uf_reset_kernel')

    return CompiledUnifiedModule(
        mod=mod,
        topology_hash=digest,
        ws_reals=int(off['TOTAL']),
        sdf_buf=sdf_buf,
        mat_mu=mat_mu,
        shape_tabs=shape_tabs,
        mesh_tabs=mesh_tabs,
        bvh_mu=bvh_mu,
        bvh_rest=bvh_rest,
        beam_meta_i=beam_meta_i,
        beam_static_f=beam_static_f,
        elem_static_f=elem_static_f,
        beam_rest_int=beam_rest_int,
    )
