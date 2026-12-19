"""Spanning-Tree Articulation Compiler, Standard Rigid Archetypes (Go2, Humanoid), and FP64 Reference Solver.

Compiles any eligible ``RigidFlexGraph`` (single/multi floating-base or fixed-base trees, plus optional
cross-tree flexible beams for hybrid rigid-flexible coupling) into a compact ``ArticulationTree`` with
exact zero-fill branching sparse L^T D L factorization metadata, capsule/sphere colliders, and a bit-exact
FP64 PyTorch ``FeatherstoneRefSolver`` serving as the ground-truth oracle for GPU NVRTC & adjoint engines.

Spatial Vector Convention (Featherstone 2008, body-frame Plucker):
  * Motion vector in body frame b:   v_b = [omega_b(3), v_lin_b(3)]
  * Force wrench in body frame b:    f_b = [tau_b(3),   f_lin_b(3)]
  * Free-joint generalized q (7):    [px_w, py_w, pz_w, qx, qy, qz, qw]   (xyzw quaternion)
  * Free-joint generalized qd (6):   [wx_b, wy_b, wz_b, vx_b, vy_b, vz_b] (body-frame Plucker)
  * 1-DoF joint generalized q/qd:    [theta] / [theta_dot]  (revolute) or [d] / [d_dot] (prismatic)
  * World pose output x (7):         [px_w, py_w, pz_w, qx, qy, qz, qw]   (FlexGraph convention)
  * World velocity output v (6):     [vx_w, vy_w, vz_w, wx_w, wy_w, wz_w] (FlexGraph convention)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.graph import (
    ActuatorMeta,
    BeamEdgeSpec,
    ContactSiteSpec,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
    SymmetryGroupSpec,
)
from flexgraph.math3d import (
    beam_local_matrices,
    compute_section_properties,
    midpoint_frame,
    quat_conj,
    quat_exp_step,
    quat_log,
    quat_mul,
    quat_rotate,
    quat_to_mat,
    skew,
    unit,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.solver import _apply_timoshenko_shear

__all__ = [
    'JOINT_FREE',
    'JOINT_FIXED',
    'JOINT_REVOLUTE',
    'JOINT_PRISMATIC',
    'JOINT_SPHERICAL',
    'CapsuleColliderSpec',
    'BeamCouplingSpec',
    'TendonCouplingSpec',
    'ArticulationTree',
    'is_featherstone_compatible',
    'resolve_frictionloss_for_tree',
    'compile_articulation_tree',
    'build_go2_rigid_quadruped_graph',
    'build_rigid_humanoid_graph',
    'FeatherstoneRefSolver',
]

JOINT_FREE: int = 0
JOINT_FIXED: int = 1
JOINT_REVOLUTE: int = 2
JOINT_PRISMATIC: int = 3
JOINT_SPHERICAL: int = 4

_SUPPORTED_KINEMATIC_JOINTS = frozenset({'revolute', 'connector_revolute', 'prismatic', 'weld', 'spherical', 'ball'})
_NEXT_TREE_UID = itertools.count(1)


# ---------------------------------------------------------------------------
# Dataclass Schema
# ---------------------------------------------------------------------------
@dataclass
class CapsuleColliderSpec:
    """Body-attached capsule (or sphere when ``p_a == p_b``) collider in tree-body local frame."""

    body_id: int
    p_a: tuple[float, float, float]
    p_b: tuple[float, float, float]
    radius_m: float
    mu: float = 0.8
    restitution: float = 0.0
    is_foot: bool = False
    name: str = ''
    site_idx: int = -1  # optional index into source RigidFlexGraph.contact_sites

    @property
    def length(self) -> float:
        dx = self.p_b[0] - self.p_a[0]
        dy = self.p_b[1] - self.p_a[1]
        dz = self.p_b[2] - self.p_a[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @property
    def is_sphere(self) -> bool:
        return self.length < 1e-9


@dataclass
class BeamCouplingSpec:
    """Cross-tree or cantilever flexible beam specification attached to tree bodies."""

    beam_idx: int
    name: str
    body_a: int  # tree body index
    body_b: int  # tree body index (-1 for free cantilever)
    clamp_a_7d: tuple[float, float, float, float, float, float, float]
    clamp_b_7d: tuple[float, float, float, float, float, float, float]
    n_elem: int
    node_poses_7d: list[tuple[float, float, float, float, float, float, float]]
    element_lengths_m: list[float]
    rayleigh_alpha: float
    rayleigh_beta: float
    prestress_frac: float
    enable_node_contact: bool
    contact_node_radius_m: float
    int_node_start: int  # start index in [0 .. n_beam_int_nodes)
    graph_int_node_start: int  # start index in [n_bodies .. D)
    K_e: np.ndarray  # (n_elem, 12, 12) FP64 local stiffness
    M_e: np.ndarray  # (n_elem, 12, 12) FP64 local consistent mass
    u_rest: np.ndarray  # (n_elem, 12) FP64 corotational rest strain
    enable_self_contact: bool = False
    contact_k: float | None = None
    contact_c: float | None = None
    contact_mu: float | None = None


@dataclass
class TendonCouplingSpec:
    """Multi-waypoint tendon/cable actuator specification attached to tree bodies."""

    tendon_idx: int
    name: str
    waypoint_bodies: list[int]  # tree body indices
    waypoint_locals: list[tuple[float, float, float]]  # local xyz in simulation frame F_b
    actuator_idx: int  # tree actuator index (-1 if passive)
    drive_mode: str = 'crank'  # 'crank' | 'legacy_wrap' | 'capstan' | 'linear'
    rest_length_m: float = 0.101
    horn_radius_m: float = 0.025
    guide_dist_m: float = 0.036
    slack_m: float = 0.0
    stiffness_n_m: float = 8000.0
    damping_ns_m: float = 2.5
    capstan_mu: float = 0.0
    max_tension_n: float = 0.0  # 0.0 = unlimited
    servo_rate: float = 6.0
    deadband_rad: float = 0.0
    torque_limit_nm: float = 2.45
    min_cmd: float = 0.0
    max_cmd: float = math.pi
    default_cmd: float = 0.0
    wrap_angles: tuple[float, ...] | None = None

    @property
    def mode(self) -> str:
        return self.drive_mode

    @property
    def damping_n_s_m(self) -> float:
        return self.damping_ns_m

    @property
    def capstan_mu_theta(self) -> float:
        return self.capstan_mu

    @property
    def waypoints(self) -> list[tuple[int, tuple[float, float, float]]]:
        return list(zip(self.waypoint_bodies, self.waypoint_locals))


@dataclass
class ArticulationTree:
    """Compiled spanning-tree kinematic, inertial, sparsity, collider, and hybrid-beam IR."""

    name: str
    n_bodies: int
    n_q: int
    n_v: int
    n_act: int
    n_roots: int
    n_feet: int
    n_colliders: int
    n_beams: int
    body_names: list[str]
    tree_to_graph_body: list[int]
    graph_to_tree_body: list[int]
    parent: list[int]
    subtree_root: list[int]
    joint_type: list[int]
    joint_names: list[str]
    q_offset: list[int]
    v_offset: list[int]
    n_q_body: list[int]
    n_v_body: list[int]
    X_T_pos: list[tuple[float, float, float]]
    X_T_quat: list[tuple[float, float, float, float]]  # xyzw, joint -> parent rotation
    anchor_b: list[tuple[float, float, float]]  # child spec origin offset in simulation frame
    axis_local: list[tuple[float, float, float]]  # unit axis in joint/child frame
    mass: list[float]
    com: list[tuple[float, float, float]]
    I_body: list[tuple[float, ...]]  # 9-element row-major 3x3 inertia about COM in body frame
    rayleigh_alpha: list[float]
    armature: list[float]  # length n_v
    act_idx_of_body: list[int]
    body_of_act: list[int]
    q_idx_of_act: list[int]
    v_idx_of_act: list[int]
    joint_idx_of_body: list[int]
    kp: list[float]
    kd: list[float]
    tau_max: list[float]
    omega_max: list[float]
    has_limits: list[bool]
    q_min: list[float]
    q_max: list[float]
    q_default: list[float]
    act_default: list[float]
    act_names: list[str]
    dof_parent: list[int]
    ancestor_masks: list[int]
    ltdl_row_ptr: list[int]
    ltdl_col_idx: list[int]
    ltdl_pairs: list[tuple[int, int]]
    ltdl_entry_map: dict[tuple[int, int], int]
    body_ancestors: list[list[int]]
    colliders: list[CapsuleColliderSpec]
    foot_collider_ids: list[int]
    foot_names: list[str]
    beams: list[BeamCouplingSpec]
    n_beam_int_nodes: int
    n_graph_nodes: int
    gravity: tuple[float, float, float]
    tree_uid: int = field(default_factory=lambda: next(_NEXT_TREE_UID))
    source_graph: RigidFlexGraph | None = None
    frictionloss: list[float] = field(default_factory=list)
    tendons: list[TendonCouplingSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.frictionloss and self.n_v > 0:
            self.frictionloss = [0.0] * self.n_v

    @property
    def dof_offset(self) -> list[int]:
        """Alias for ``v_offset`` (DoF start index per body)."""
        return self.v_offset

    @property
    def has_beams(self) -> bool:
        return self.n_beams > 0

    @property
    def n_tendons(self) -> int:
        return len(self.tendons)

    @property
    def has_tendons(self) -> bool:
        return len(self.tendons) > 0

    @property
    def has_frictionloss(self) -> bool:
        return any(float(v) > 0.0 for v in self.frictionloss)

    @property
    def nnz_ltdl(self) -> int:
        return len(self.ltdl_pairs)


# ---------------------------------------------------------------------------
# Small FP64 Quaternion & Spatial Helpers (NumPy for compilation)
# ---------------------------------------------------------------------------
def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - (ax * bx + ay * by + az * bz),
        ],
        dtype=np.float64,
    )


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[:3]
    qw = float(q[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _quat_from_axis_angle_np(axis: Sequence[float], angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ax = ax / n
    half = 0.5 * float(angle)
    s = math.sin(half)
    c = math.cos(half)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float64)


def _quat_log_np(q: np.ndarray) -> np.ndarray:
    q = q.copy()
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        return np.zeros(3, dtype=np.float64)
    return v * (2.0 * math.atan2(n, float(q[3])) / n)


# ---------------------------------------------------------------------------
# Eligibility Check & Spanning-Tree Compiler
# ---------------------------------------------------------------------------
def is_featherstone_compatible(
    graph: RigidFlexGraph,
    *,
    allow_tendons: bool = False,
) -> tuple[bool, str]:
    """Check whether ``graph`` compiles cleanly into a generalized-coordinate ``ArticulationTree``."""
    if not graph.bodies:
        return False, 'graph has no rigid bodies'
    if (not allow_tendons) and graph.tendons:
        return False, 'tendon-driven graphs require maximal-coordinate solver'
    if getattr(graph, 'rom_groups', None):
        return False, 'condensed ROM groups require maximal-coordinate solver'

    n_b = len(graph.bodies)
    parent_seen: set[int] = set()
    adj: list[list[int]] = [[] for _ in range(n_b)]
    for jt in graph.joints:
        if jt.joint_type not in _SUPPORTED_KINEMATIC_JOINTS:
            return False, f'unsupported joint type {jt.joint_type!r} for Featherstone tree'
        ba, bb = int(jt.body_a), int(jt.body_b)
        if ba < 0 or ba >= n_b or bb < 0 or bb >= n_b or ba == bb:
            return False, f'invalid joint endpoints ({ba}, {bb}) on joint {jt.name!r}'
        if bb in parent_seen:
            return False, f'closed loop or multiple parents on body {graph.bodies[bb].name!r}'
        parent_seen.add(bb)
        adj[ba].append(bb)

    # Check acyclicity (every node visited in topological sort from roots)
    roots = [i for i in range(n_b) if i not in parent_seen]
    if not roots:
        return False, 'kinematic joint graph has no root (pure cycle)'
    visited: set[int] = set()
    q_bfs = deque(roots)
    while q_bfs:
        u = q_bfs.popleft()
        if u in visited:
            return False, 'kinematic joint graph contains a cycle'
        visited.add(u)
        for v in adj[u]:
            q_bfs.append(v)
    if len(visited) != n_b:
        return False, 'kinematic joint graph contains a disconnected cycle'
    return True, 'ok'


def resolve_frictionloss_for_tree(
    tree: ArticulationTree,
    frictionloss: float | Sequence[float] | dict[str, float] | None,
) -> list[float]:
    """Resolve scalar, per-DoF, per-1DoF-joint, or named ``frictionloss`` to a length-``n_v`` list."""
    base = list(tree.frictionloss) if len(tree.frictionloss) == tree.n_v else [0.0] * tree.n_v
    if frictionloss is None:
        return base
    if isinstance(frictionloss, (int, float)):
        val = max(float(frictionloss), 0.0)
        out = [0.0] * tree.n_v
        for b in range(tree.n_bodies):
            if tree.n_v_body[b] in (1, 3):
                vo = tree.v_offset[b]
                for d in range(tree.n_v_body[b]):
                    out[vo + d] = val
        return out
    if isinstance(frictionloss, dict):
        out = list(base)
        for b in range(tree.n_bodies):
            if tree.n_v_body[b] not in (1, 3):
                continue
            vo = tree.v_offset[b]
            jname = tree.joint_names[b]
            aid = tree.act_idx_of_body[b]
            aname = tree.act_names[aid] if 0 <= aid < len(tree.act_names) else ''
            val_d: float | None = None
            if jname in frictionloss:
                val_d = max(float(frictionloss[jname]), 0.0)
            elif aname and aname in frictionloss:
                val_d = max(float(frictionloss[aname]), 0.0)
            if val_d is not None:
                for d in range(tree.n_v_body[b]):
                    out[vo + d] = val_d
        return out
    seq = [max(float(v), 0.0) for v in frictionloss]
    if len(seq) == tree.n_v:
        return seq
    one_dof_bodies = [b for b in range(tree.n_bodies) if tree.n_v_body[b] == 1]
    if len(seq) == len(one_dof_bodies):
        out = [0.0] * tree.n_v
        for b, v in zip(one_dof_bodies, seq):
            out[tree.v_offset[b]] = v
        return out
    if len(seq) == tree.n_act and tree.n_act > 0:
        out = list(base)
        for a, v in enumerate(seq):
            vi = tree.v_idx_of_act[a]
            if 0 <= vi < tree.n_v:
                out[vi] = v
        return out
    raise ValueError(
        f'frictionloss length {len(seq)} does not match n_v={tree.n_v}, '
        f'n_1dof={len(one_dof_bodies)}, or n_act={tree.n_act}'
    )


def compile_articulation_tree(
    graph: RigidFlexGraph,
    *,
    frictionloss: float | Sequence[float] | dict[str, float] | None = None,
    allow_tendons: bool = True,
) -> ArticulationTree:
    """Compile any eligible ``RigidFlexGraph`` into a zero-fill branching ``ArticulationTree``."""
    ok, reason = is_featherstone_compatible(graph, allow_tendons=allow_tendons)
    if not ok:
        raise ValueError(f'Graph {graph.name!r} is not Featherstone-compatible: {reason}')

    n_b = len(graph.bodies)
    incoming_joint: dict[int, int] = {}
    children_of: list[list[tuple[int, int]]] = [[] for _ in range(n_b)]
    for jid, jt in enumerate(graph.joints):
        ba, bb = int(jt.body_a), int(jt.body_b)
        incoming_joint[bb] = jid
        children_of[ba].append((bb, jid))

    roots_orig = [i for i in range(n_b) if i not in incoming_joint]

    # Order tree bodies: all roots first (optimal zero-fill for beam-coupled multi-roots),
    # then DFS each root's subtree in declaration order (identity order for single-root trees!).
    tree_to_graph: list[int] = []
    if len(roots_orig) == 1:
        def _dfs_single(u: int) -> None:
            tree_to_graph.append(u)
            for v, _ in children_of[u]:
                _dfs_single(v)
        _dfs_single(roots_orig[0])
    else:
        tree_to_graph.extend(roots_orig)

        def _dfs_children(u: int) -> None:
            for v, _ in children_of[u]:
                tree_to_graph.append(v)
                _dfs_children(v)

        for r_orig in roots_orig:
            _dfs_children(r_orig)

    graph_to_tree = [0] * n_b
    for tb, gb in enumerate(tree_to_graph):
        graph_to_tree[gb] = tb

    # Per-body kinematic & inertial arrays
    body_names: list[str] = []
    parent: list[int] = []
    subtree_root: list[int] = []
    joint_type: list[int] = []
    joint_names: list[str] = []
    q_offset: list[int] = []
    v_offset: list[int] = []
    n_q_body: list[int] = []
    n_v_body: list[int] = []
    X_T_pos: list[tuple[float, float, float]] = []
    X_T_quat: list[tuple[float, float, float, float]] = []
    anchor_b_list: list[tuple[float, float, float]] = []
    axis_local: list[tuple[float, float, float]] = []
    mass_list: list[float] = []
    com_list: list[tuple[float, float, float]] = []
    I_body_list: list[tuple[float, ...]] = []
    ra_list: list[float] = []
    act_idx_of_body: list[int] = []
    joint_idx_of_body: list[int] = []
    kp_list: list[float] = []
    kd_list: list[float] = []
    tau_max_list: list[float] = []
    omega_max_list: list[float] = []
    has_limits_list: list[bool] = []
    q_min_list: list[float] = []
    q_max_list: list[float] = []

    default_jpos_meta: dict[str, float] = dict(graph.metadata.get('default_joint_pos', {}))
    default_armature_meta: dict[str, float] = dict(graph.metadata.get('joint_armature', {}))
    default_armature_scalar = float(graph.metadata.get('default_armature', 0.0))
    default_fricloss_meta: dict[str, float] = dict(graph.metadata.get('joint_frictionloss', {}))
    default_fricloss_scalar = float(graph.metadata.get('default_frictionloss', 0.0))

    # First pass: determine anchor_b for each tree body so child anchors & colliders shift consistently
    raw_anchor_b: list[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in range(n_b)]
    for tb, gb in enumerate(tree_to_graph):
        if gb in incoming_joint:
            jt = graph.joints[incoming_joint[gb]]
            raw_anchor_b[tb] = np.asarray(getattr(jt, 'anchor_b', (0.0, 0.0, 0.0)), dtype=np.float64)

    q_cursor = 0
    v_cursor = 0
    q_default: list[float] = []
    armature: list[float] = []
    fricloss_list: list[float] = []

    for tb, gb in enumerate(tree_to_graph):
        bd = graph.bodies[gb]
        body_names.append(bd.name)
        ab_vec = raw_anchor_b[tb]
        anchor_b_list.append((float(ab_vec[0]), float(ab_vec[1]), float(ab_vec[2])))

        m_kg = max(float(bd.mass_kg), 1e-6)
        mass_list.append(m_kg)
        # Shift COM into simulation frame F_b (origin shifted by +ab_vec relative to spec frame)
        com_spec = np.asarray(getattr(bd, 'com_local', (0.0, 0.0, 0.0)), dtype=np.float64)
        com_sim = com_spec - ab_vec
        com_list.append((float(com_sim[0]), float(com_sim[1]), float(com_sim[2])))

        imat3 = getattr(bd, 'inertia_mat3', None)
        if imat3 is not None and len(imat3) == 9:
            I_b = tuple(float(v) for v in imat3)
        else:
            ix, iy, iz = bd.inertia_diag
            I_b = (float(ix), 0.0, 0.0, 0.0, float(iy), 0.0, 0.0, 0.0, float(iz))
        I_body_list.append(I_b)
        ra_list.append(float(getattr(bd, 'rayleigh_alpha', 0.05)))

        if gb not in incoming_joint:
            # Root body: free or fixed
            parent.append(-1)
            subtree_root.append(tb)
            joint_idx_of_body.append(-1)
            act_idx_of_body.append(-1)
            kp_list.append(0.0)
            kd_list.append(0.0)
            tau_max_list.append(0.0)
            omega_max_list.append(0.0)
            has_limits_list.append(False)
            q_min_list.append(0.0)
            q_max_list.append(0.0)
            axis_local.append((0.0, 0.0, 1.0))

            rp = bd.rest_pose_7d
            rq = np.asarray(rp[3:7], dtype=np.float64)
            rq = rq / max(float(np.linalg.norm(rq)), 1e-15)
            rp_pos = (float(rp[0]), float(rp[1]), float(rp[2]))
            rq_tup = (float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3]))

            q_offset.append(q_cursor)
            v_offset.append(v_cursor)
            if bd.fixed:
                joint_type.append(JOINT_FIXED)
                joint_names.append(f'{bd.name}_fixed_root')
                n_q_body.append(0)
                n_v_body.append(0)
                X_T_pos.append(rp_pos)
                X_T_quat.append(rq_tup)
            else:
                joint_type.append(JOINT_FREE)
                joint_names.append(f'{bd.name}_free')
                n_q_body.append(7)
                n_v_body.append(6)
                X_T_pos.append((0.0, 0.0, 0.0))
                X_T_quat.append((0.0, 0.0, 0.0, 1.0))
                q_default.extend([*rp_pos, *rq_tup])
                armature.extend([0.0] * 6)
                fricloss_list.extend([0.0] * 6)
                q_cursor += 7
                v_cursor += 6
        else:
            jid = incoming_joint[gb]
            jt = graph.joints[jid]
            p_tb = graph_to_tree[int(jt.body_a)]
            parent.append(p_tb)
            subtree_root.append(subtree_root[p_tb])
            joint_idx_of_body.append(jid)
            joint_names.append(jt.name)

            # Parent simulation frame F_p is offset by +raw_anchor_b[p_tb] relative to parent spec frame
            anc_a = np.asarray(jt.anchor_a, dtype=np.float64) - raw_anchor_b[p_tb]
            rel_q = np.asarray(getattr(jt, 'rel_pose_quat', (0.0, 0.0, 0.0, 1.0)), dtype=np.float64)
            rel_q = rel_q / max(float(np.linalg.norm(rel_q)), 1e-15)
            X_T_pos.append((float(anc_a[0]), float(anc_a[1]), float(anc_a[2])))
            X_T_quat.append((float(rel_q[0]), float(rel_q[1]), float(rel_q[2]), float(rel_q[3])))

            # Convert parent-frame axis_local into joint/child frame via R_T^T
            ax_parent = np.asarray(jt.axis_local, dtype=np.float64)
            ax_n = float(np.linalg.norm(ax_parent))
            ax_parent = ax_parent / ax_n if ax_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            ax_child = _quat_rotate_np(_quat_conj_np(rel_q), ax_parent)
            ax_cn = float(np.linalg.norm(ax_child))
            ax_child = ax_child / ax_cn if ax_cn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            axis_local.append((float(ax_child[0]), float(ax_child[1]), float(ax_child[2])))

            q_offset.append(q_cursor)
            v_offset.append(v_cursor)

            if jt.joint_type == 'weld':
                joint_type.append(JOINT_FIXED)
                n_q_body.append(0)
                n_v_body.append(0)
                act_idx_of_body.append(-1)
                kp_list.append(0.0)
                kd_list.append(0.0)
                tau_max_list.append(0.0)
                omega_max_list.append(0.0)
                has_limits_list.append(False)
                q_min_list.append(0.0)
                q_max_list.append(0.0)
            elif jt.joint_type in ('spherical', 'ball'):
                joint_type.append(JOINT_SPHERICAL)
                n_q_body.append(4)
                n_v_body.append(3)
                act_idx_of_body.append(-1)
                kp_list.append(float(jt.kp))
                kd_list.append(float(jt.kd))
                tau_max_list.append(float(jt.tau_max))
                omega_max_list.append(float(jt.omega_max))
                if jt.limits is not None:
                    has_limits_list.append(True)
                    q_min_list.append(0.0)
                    q_max_list.append(max(abs(float(jt.limits[0])), abs(float(jt.limits[1]))))
                else:
                    has_limits_list.append(False)
                    q_min_list.append(0.0)
                    q_max_list.append(1e9)
                default_ball_meta = graph.metadata.get('default_ball_quat', {})
                if jt.name in default_ball_meta:
                    q0_b = np.asarray(default_ball_meta[jt.name], dtype=np.float64)
                    nq_b = float(np.linalg.norm(q0_b))
                    q0_b = (q0_b / nq_b) if nq_b > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                else:
                    p_bd = graph.bodies[int(jt.body_a)]
                    qa_r = np.asarray(p_bd.rest_pose_7d[3:7], dtype=np.float64)
                    qb_r = np.asarray(bd.rest_pose_7d[3:7], dtype=np.float64)
                    q_zero = _quat_mul_np(qa_r, rel_q)
                    q0_b = _quat_mul_np(_quat_conj_np(q_zero), qb_r)
                    nq_b = float(np.linalg.norm(q0_b))
                    q0_b = (q0_b / nq_b) if nq_b > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                if q0_b[3] < 0.0:
                    q0_b = -q0_b
                q_default.extend([float(q0_b[0]), float(q0_b[1]), float(q0_b[2]), float(q0_b[3])])
                arm_v = float(default_armature_meta.get(jt.name, default_armature_scalar))
                armature.extend([max(arm_v, 0.0)] * 3)
                fl_v = float(default_fricloss_meta.get(jt.name, default_fricloss_scalar))
                fricloss_list.extend([max(fl_v, 0.0)] * 3)
                q_cursor += 4
                v_cursor += 3
            else:
                jcode = JOINT_PRISMATIC if jt.joint_type == 'prismatic' else JOINT_REVOLUTE
                joint_type.append(jcode)
                n_q_body.append(1)
                n_v_body.append(1)
                aid = int(jt.actuator_idx)
                act_idx_of_body.append(aid)
                kp_list.append(float(jt.kp) if aid >= 0 else 0.0)
                kd_list.append(float(jt.kd))
                tau_max_list.append(float(jt.tau_max))
                omega_max_list.append(float(jt.omega_max))
                if jt.limits is not None:
                    has_limits_list.append(True)
                    q_min_list.append(float(jt.limits[0]))
                    q_max_list.append(float(jt.limits[1]))
                else:
                    has_limits_list.append(False)
                    q_min_list.append(-1e9)
                    q_max_list.append(+1e9)

                # Determine default joint coordinate from metadata or rest poses
                aname = graph.actuators[aid].name if 0 <= aid < len(graph.actuators) else ''
                if jt.name in default_jpos_meta:
                    q0_val = float(default_jpos_meta[jt.name])
                elif aname and aname in default_jpos_meta:
                    q0_val = float(default_jpos_meta[aname])
                else:
                    # Infer from rest_pose_7d relative to parent
                    p_bd = graph.bodies[int(jt.body_a)]
                    pa_r = np.asarray(p_bd.rest_pose_7d[:3], dtype=np.float64)
                    qa_r = np.asarray(p_bd.rest_pose_7d[3:7], dtype=np.float64)
                    pb_r = np.asarray(bd.rest_pose_7d[:3], dtype=np.float64)
                    qb_r = np.asarray(bd.rest_pose_7d[3:7], dtype=np.float64)
                    if jcode == JOINT_REVOLUTE:
                        q_zero = _quat_mul_np(qa_r, rel_q)
                        q_diff = _quat_mul_np(_quat_conj_np(q_zero), qb_r)
                        q0_val = float(np.dot(_quat_log_np(q_diff), ax_child))
                        if abs(q0_val) < 1e-10:
                            q0_val = 0.0
                    else:
                        p_zero = pa_r + _quat_rotate_np(qa_r, np.asarray(jt.anchor_a, dtype=np.float64))
                        p_j = pb_r + _quat_rotate_np(qb_r, ab_vec)
                        ax_w = _quat_rotate_np(qa_r, ax_parent)
                        q0_val = float(np.dot(p_j - p_zero, ax_w))
                        if abs(q0_val) < 1e-10:
                            q0_val = 0.0
                q_default.append(q0_val)
                arm_v = float(
                    default_armature_meta.get(
                        jt.name, default_armature_meta.get(aname, default_armature_scalar)
                    )
                )
                armature.append(max(arm_v, 0.0))
                fl_v = float(
                    default_fricloss_meta.get(
                        jt.name, default_fricloss_meta.get(aname, default_fricloss_scalar)
                    )
                )
                fricloss_list.append(max(fl_v, 0.0))
                q_cursor += 1
                v_cursor += 1

    n_q = q_cursor
    n_v = v_cursor

    # Actuator mappings
    n_act = len(graph.actuators)
    body_of_act = [-1] * n_act
    q_idx_of_act = [-1] * n_act
    v_idx_of_act = [-1] * n_act
    act_default = [0.0] * n_act
    act_names = [a.name for a in graph.actuators]
    for tb in range(n_b):
        aid = act_idx_of_body[tb]
        if 0 <= aid < n_act:
            body_of_act[aid] = tb
            q_idx_of_act[aid] = q_offset[tb]
            v_idx_of_act[aid] = v_offset[tb]
            act_default[aid] = q_default[q_offset[tb]]

    # Precompute ancestor chains per body (body -> parent -> ... -> root)
    body_ancestors: list[list[int]] = []
    for tb in range(n_b):
        chain: list[int] = []
        cur = tb
        while cur >= 0:
            chain.append(cur)
            cur = parent[cur]
        body_ancestors.append(chain)

    # Compile hybrid flexible beams (if any)
    beams_compiled: list[BeamCouplingSpec] = []
    int_cursor = 0
    graph_node_cursor = n_b
    for bid, bm in enumerate(graph.beams):
        tb_a = graph_to_tree[int(bm.body_a)]
        tb_b = graph_to_tree[int(bm.body_b)] if int(bm.body_b) >= 0 else -1
        is_cant = tb_b < 0
        n_e = int(bm.n_elem)
        n_int_b = n_e if is_cant else (n_e - 1)

        # Adjust clamp local offsets into simulation frames F_a, F_b
        ca = list(bm.clamp_a_7d)
        ca[0] -= float(raw_anchor_b[tb_a][0])
        ca[1] -= float(raw_anchor_b[tb_a][1])
        ca[2] -= float(raw_anchor_b[tb_a][2])
        cb = list(bm.clamp_b_7d)
        if not is_cant:
            cb[0] -= float(raw_anchor_b[tb_b][0])
            cb[1] -= float(raw_anchor_b[tb_b][1])
            cb[2] -= float(raw_anchor_b[tb_b][2])

        lens = torch.tensor(bm.element_lengths_m, dtype=torch.float64)
        A_v, Iy_v, Iz_v, J_v = compute_section_properties(
            bm.section_type,
            bm.width_m,
            bm.thickness_m,
            bm.radius_m,
            bm.area_m2,
            bm.iy_m4,
            bm.iz_m4,
            bm.j_m4,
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
                K_e,
                lens,
                torch.full((n_e,), bm.youngs_modulus_pa, dtype=torch.float64),
                torch.full((n_e,), bm.poisson_ratio, dtype=torch.float64),
                torch.full((n_e,), A_v, dtype=torch.float64),
                torch.full((n_e,), Iy_v, dtype=torch.float64),
                torch.full((n_e,), Iz_v, dtype=torch.float64),
                float(getattr(bm, 'shear_ky', 5.0 / 6.0)),
                float(getattr(bm, 'shear_kz', 5.0 / 6.0)),
            )

        # Exact rest strains matching FlexGraphGpuSolver
        ca_t = torch.tensor(bm.clamp_a_7d, dtype=torch.float64)
        cb_t = torch.tensor(bm.clamp_b_7d, dtype=torch.float64)
        ba_rest = torch.tensor(graph.bodies[int(bm.body_a)].rest_pose_7d, dtype=torch.float64)
        bb_rest = (
            torch.tensor(graph.bodies[int(bm.body_b)].rest_pose_7d, dtype=torch.float64)
            if not is_cant
            else None
        )
        node_poses_t = [torch.tensor(p, dtype=torch.float64) for p in bm.node_poses_7d]
        u_rest_list: list[np.ndarray] = []
        pf = float(bm.prestress_frac)
        for ei in range(n_e):
            x0 = ba_rest if ei == 0 else node_poses_t[ei]
            x1 = bb_rest if (not is_cant and ei == n_e - 1) else node_poses_t[ei + 1]
            q0 = quat_mul(x0[3:], ca_t[3:]) if ei == 0 else x0[3:]
            q1 = quat_mul(x1[3:], cb_t[3:]) if (not is_cant and ei == n_e - 1) else x1[3:]
            o0 = quat_rotate(x0[3:], ca_t[:3]) if ei == 0 else torch.zeros(3, dtype=torch.float64)
            o1 = quat_rotate(x1[3:], cb_t[:3]) if (not is_cant and ei == n_e - 1) else torch.zeros(3, dtype=torch.float64)
            p_pair = torch.stack((x0[:3] + o0, x1[:3] + o1), dim=0)
            q_pair = torch.stack((q0, q1), dim=0)
            center, r_m = midpoint_frame(p_pair, q_pair, lens[ei])
            inv_r = quat_conj(r_m)
            u_r = torch.cat(
                (
                    quat_rotate(inv_r, p_pair[0] - center),
                    quat_log(quat_mul(inv_r, q0)),
                    quat_rotate(inv_r, p_pair[1] - center),
                    quat_log(quat_mul(inv_r, q1)),
                ),
                dim=-1,
            )
            if pf > 0.0:
                flat = torch.zeros(12, dtype=torch.float64)
                flat[0] = -0.5 * float(lens[ei].item())
                flat[6] = +0.5 * float(lens[ei].item())
                u_r = (1.0 - pf) * u_r + pf * flat
            u_rest_list.append(u_r.numpy())

        beams_compiled.append(
            BeamCouplingSpec(
                beam_idx=bid,
                name=bm.name,
                body_a=tb_a,
                body_b=tb_b,
                clamp_a_7d=tuple(float(v) for v in ca),
                clamp_b_7d=tuple(float(v) for v in cb),
                n_elem=n_e,
                node_poses_7d=[tuple(float(v) for v in p) for p in bm.node_poses_7d],
                element_lengths_m=[float(L) for L in bm.element_lengths_m],
                rayleigh_alpha=float(bm.rayleigh_alpha),
                rayleigh_beta=float(bm.rayleigh_beta),
                prestress_frac=pf,
                enable_node_contact=bool(bm.enable_node_contact),
                contact_node_radius_m=float(bm.contact_node_radius_m),
                int_node_start=int_cursor,
                graph_int_node_start=graph_node_cursor,
                K_e=K_e.numpy().copy(),
                M_e=M_e.numpy().copy(),
                u_rest=np.stack(u_rest_list, axis=0),
                enable_self_contact=bool(getattr(bm, 'enable_self_contact', False)),
                contact_k=getattr(bm, 'contact_k', None),
                contact_c=getattr(bm, 'contact_c', None),
                contact_mu=getattr(bm, 'contact_mu', None),
            )
        )
        int_cursor += n_int_b
        graph_node_cursor += n_int_b

    # Compile multi-waypoint tendons (if any)
    tendons_compiled: list[TendonCouplingSpec] = []
    for tid, tdn in enumerate(getattr(graph, 'tendons', ()) or ()):
        wps_raw = list(getattr(tdn, 'waypoints', ()))
        if len(wps_raw) < 2:
            raise ValueError(f'Tendon {tdn.name!r} must have at least 2 waypoints, got {len(wps_raw)}')
        wp_bodies: list[int] = []
        wp_locals: list[tuple[float, float, float]] = []
        for gb_wp, l_xyz in wps_raw:
            gb_i = int(gb_wp)
            if gb_i < 0 or gb_i >= n_b:
                raise ValueError(f'Invalid waypoint body index {gb_i} on tendon {tdn.name!r}')
            tb_wp = graph_to_tree[gb_i]
            ab_wp = raw_anchor_b[tb_wp]
            wp_bodies.append(tb_wp)
            wp_locals.append(
                (
                    float(l_xyz[0]) - float(ab_wp[0]),
                    float(l_xyz[1]) - float(ab_wp[1]),
                    float(l_xyz[2]) - float(ab_wp[2]),
                )
            )
        aid = int(getattr(tdn, 'actuator_idx', -1))
        act_meta = graph.actuators[aid] if (0 <= aid < n_act) else None
        drive_mode = str(getattr(tdn, 'drive_mode', getattr(tdn, 'mode', 'crank')))
        damping = float(getattr(tdn, 'damping_ns_m', getattr(tdn, 'damping_n_s_m', 2.5)))
        capstan_mu = float(getattr(tdn, 'capstan_mu', getattr(tdn, 'capstan_mu_theta', 0.0)))
        servo_rate = float(getattr(tdn, 'servo_rate', getattr(tdn, 'speed_limit_rad_s', 6.0)))
        max_tension = float(getattr(tdn, 'max_tension_n', 0.0))
        angle_lim = getattr(tdn, 'angle_limits', None)
        min_cmd = float(
            getattr(
                tdn,
                'min_cmd',
                act_meta.min_cmd if act_meta is not None else (angle_lim[0] if angle_lim is not None else 0.0),
            )
        )
        max_cmd = float(
            getattr(
                tdn,
                'max_cmd',
                act_meta.max_cmd if act_meta is not None else (angle_lim[1] if angle_lim is not None else math.pi),
            )
        )
        aname_t = act_meta.name if act_meta is not None else ''
        default_cmd = float(
            getattr(
                tdn,
                'default_cmd',
                default_jpos_meta.get(tdn.name, default_jpos_meta.get(aname_t, 0.0)),
            )
        )
        if 0 <= aid < n_act:
            act_default[aid] = default_cmd
        raw_wraps = getattr(tdn, 'wrap_angles', None)
        wraps = tuple(float(v) for v in raw_wraps) if raw_wraps is not None else None
        tendons_compiled.append(
            TendonCouplingSpec(
                tendon_idx=tid,
                name=str(getattr(tdn, 'name', f'tendon_{tid}')),
                waypoint_bodies=wp_bodies,
                waypoint_locals=wp_locals,
                actuator_idx=aid,
                drive_mode=drive_mode,
                rest_length_m=float(getattr(tdn, 'rest_length_m', 0.101)),
                horn_radius_m=float(getattr(tdn, 'horn_radius_m', 0.025)),
                guide_dist_m=float(getattr(tdn, 'guide_dist_m', 0.036)),
                slack_m=float(getattr(tdn, 'slack_m', 0.0)),
                stiffness_n_m=float(getattr(tdn, 'stiffness_n_m', 8000.0)),
                damping_ns_m=damping,
                capstan_mu=capstan_mu,
                max_tension_n=max_tension,
                servo_rate=servo_rate,
                deadband_rad=float(getattr(tdn, 'deadband_rad', 0.0)),
                torque_limit_nm=float(getattr(tdn, 'torque_limit_nm', 2.45)),
                min_cmd=min_cmd,
                max_cmd=max_cmd,
                default_cmd=default_cmd,
                wrap_angles=wraps,
            )
        )

    # Exact symbolic sparsity for bottom-up L^T D L factorization
    dof_parent = [-1] * n_v
    for tb in range(n_b):
        if n_v_body[tb] == 0:
            continue
        p_tb = parent[tb]
        p_dof = -1
        cur = p_tb
        while cur >= 0:
            if n_v_body[cur] > 0:
                p_dof = v_offset[cur] + n_v_body[cur] - 1
                break
            cur = parent[cur]
        v0 = v_offset[tb]
        if n_v_body[tb] > 1:
            dof_parent[v0] = p_dof
            for d in range(1, n_v_body[tb]):
                dof_parent[v0 + d] = v0 + d - 1
        else:
            dof_parent[v0] = p_dof

    adj_lower: list[set[int]] = [set() for _ in range(n_v)]
    for tb in range(n_b):
        if n_v_body[tb] == 0:
            continue
        chain_dofs: list[int] = []
        for anc_b in body_ancestors[tb]:
            v0 = v_offset[anc_b]
            for d in range(n_v_body[anc_b]):
                chain_dofs.append(v0 + d)
        for d1 in chain_dofs:
            for d2 in chain_dofs:
                if d2 < d1:
                    adj_lower[d1].add(d2)

    for bmc in beams_compiled:
        coupled: set[int] = set()
        for end_tb in (bmc.body_a, bmc.body_b):
            if end_tb < 0:
                continue
            for anc_b in body_ancestors[end_tb]:
                v0 = v_offset[anc_b]
                for d in range(n_v_body[anc_b]):
                    coupled.add(v0 + d)
        for d1 in coupled:
            for d2 in coupled:
                if d2 < d1:
                    adj_lower[d1].add(d2)

    for tdnc in tendons_compiled:
        coupled_t: set[int] = set()
        for wb in tdnc.waypoint_bodies:
            for anc_b in body_ancestors[wb]:
                v0 = v_offset[anc_b]
                for d in range(n_v_body[anc_b]):
                    coupled_t.add(v0 + d)
        for d1 in coupled_t:
            for d2 in coupled_t:
                if d2 < d1:
                    adj_lower[d1].add(d2)

    # Bottom-up symbolic elimination (k = n_v - 1 down to 0) -> zero fill-in for trees!
    for k in range(n_v - 1, -1, -1):
        nbrs = sorted(adj_lower[k])
        for idx_i, i in enumerate(nbrs):
            for j in nbrs[:idx_i]:
                adj_lower[i].add(j)

    ltdl_row_ptr = [0]
    ltdl_col_idx: list[int] = []
    ltdl_pairs: list[tuple[int, int]] = []
    ltdl_entry_map: dict[tuple[int, int], int] = {}
    ancestor_masks = [0] * n_v
    for k in range(n_v):
        cols = sorted(adj_lower[k])
        mask = 0
        for i in cols:
            ltdl_entry_map[(k, i)] = len(ltdl_pairs)
            ltdl_pairs.append((k, i))
            ltdl_col_idx.append(i)
            mask |= 1 << i
        ancestor_masks[k] = mask
        ltdl_row_ptr.append(len(ltdl_col_idx))

    # Extract CapsuleColliderSpecs
    colliders = _extract_colliders(graph, graph_to_tree, raw_anchor_b)
    foot_collider_ids = [idx for idx, c in enumerate(colliders) if c.is_foot]
    foot_names = [colliders[idx].name for idx in foot_collider_ids]

    tree_out = ArticulationTree(
        name=graph.name,
        n_bodies=n_b,
        n_q=n_q,
        n_v=n_v,
        n_act=n_act,
        n_roots=len(roots_orig),
        n_feet=len(foot_collider_ids),
        n_colliders=len(colliders),
        n_beams=len(beams_compiled),
        body_names=body_names,
        tree_to_graph_body=tree_to_graph,
        graph_to_tree_body=graph_to_tree,
        parent=parent,
        subtree_root=subtree_root,
        joint_type=joint_type,
        joint_names=joint_names,
        q_offset=q_offset,
        v_offset=v_offset,
        n_q_body=n_q_body,
        n_v_body=n_v_body,
        X_T_pos=X_T_pos,
        X_T_quat=X_T_quat,
        anchor_b=anchor_b_list,
        axis_local=axis_local,
        mass=mass_list,
        com=com_list,
        I_body=I_body_list,
        rayleigh_alpha=ra_list,
        armature=armature,
        act_idx_of_body=act_idx_of_body,
        body_of_act=body_of_act,
        q_idx_of_act=q_idx_of_act,
        v_idx_of_act=v_idx_of_act,
        joint_idx_of_body=joint_idx_of_body,
        kp=kp_list,
        kd=kd_list,
        tau_max=tau_max_list,
        omega_max=omega_max_list,
        has_limits=has_limits_list,
        q_min=q_min_list,
        q_max=q_max_list,
        q_default=q_default,
        act_default=act_default,
        act_names=act_names,
        dof_parent=dof_parent,
        ancestor_masks=ancestor_masks,
        ltdl_row_ptr=ltdl_row_ptr,
        ltdl_col_idx=ltdl_col_idx,
        ltdl_pairs=ltdl_pairs,
        ltdl_entry_map=ltdl_entry_map,
        body_ancestors=body_ancestors,
        colliders=colliders,
        foot_collider_ids=foot_collider_ids,
        foot_names=foot_names,
        beams=beams_compiled,
        n_beam_int_nodes=int_cursor,
        n_graph_nodes=n_b + int_cursor,
        gravity=tuple(float(g) for g in graph.gravity),
        source_graph=graph,
        frictionloss=fricloss_list,
        tendons=tendons_compiled,
    )
    if frictionloss is not None:
        tree_out.frictionloss = resolve_frictionloss_for_tree(tree_out, frictionloss)
    return tree_out


def _extract_colliders(
    graph: RigidFlexGraph,
    graph_to_tree: list[int],
    raw_anchor_b: list[np.ndarray],
) -> list[CapsuleColliderSpec]:
    """Extract capsule/sphere colliders from metadata, mesh_colliders, contact_sites, or body radii."""
    colliders: list[CapsuleColliderSpec] = []

    # Build lookup from (graph_body, name) -> contact_site index for ContactSensor alignment
    site_by_name: dict[str, int] = {s.name: idx for idx, s in enumerate(graph.contact_sites)}
    sites_by_body: dict[int, list[int]] = {}
    for idx, s in enumerate(graph.contact_sites):
        if getattr(s, 'attachment_kind', 'rigid_body') == 'rigid_body':
            sites_by_body.setdefault(int(s.owner_body), []).append(idx)

    # 1. Explicit capsule_colliders metadata (Go2, Humanoid, custom graphs)
    meta_caps = graph.metadata.get('capsule_colliders')
    if meta_caps:
        used_sites: set[int] = set()
        for idx, item in enumerate(meta_caps):
            if isinstance(item, CapsuleColliderSpec):
                gb = int(item.body_id)
                tb = graph_to_tree[gb]
                ab = raw_anchor_b[tb]
                p_a = (item.p_a[0] - float(ab[0]), item.p_a[1] - float(ab[1]), item.p_a[2] - float(ab[2]))
                p_b = (item.p_b[0] - float(ab[0]), item.p_b[1] - float(ab[1]), item.p_b[2] - float(ab[2]))
                sidx = item.site_idx
                if sidx < 0 and item.name in site_by_name:
                    sidx = site_by_name[item.name]
                if sidx >= 0:
                    used_sites.add(sidx)
                colliders.append(
                    CapsuleColliderSpec(
                        body_id=tb,
                        p_a=p_a,
                        p_b=p_b,
                        radius_m=float(item.radius_m),
                        mu=float(item.mu),
                        restitution=float(item.restitution),
                        is_foot=bool(item.is_foot),
                        name=item.name or f'col_{idx}',
                        site_idx=sidx,
                    )
                )
            elif isinstance(item, dict):
                gb = int(item['body_id'])
                tb = graph_to_tree[gb]
                ab = raw_anchor_b[tb]
                pa_raw = item['p_a']
                pb_raw = item.get('p_b', pa_raw)
                p_a = (float(pa_raw[0]) - float(ab[0]), float(pa_raw[1]) - float(ab[1]), float(pa_raw[2]) - float(ab[2]))
                p_b = (float(pb_raw[0]) - float(ab[0]), float(pb_raw[1]) - float(ab[1]), float(pb_raw[2]) - float(ab[2]))
                cname = str(item.get('name', f'col_{idx}'))
                sidx = int(item.get('site_idx', -1))
                if sidx < 0 and cname in site_by_name:
                    sidx = site_by_name[cname]
                if sidx >= 0:
                    used_sites.add(sidx)
                colliders.append(
                    CapsuleColliderSpec(
                        body_id=tb,
                        p_a=p_a,
                        p_b=p_b,
                        radius_m=float(item['radius_m']),
                        mu=float(item.get('mu', 0.8)),
                        restitution=float(item.get('restitution', 0.0)),
                        is_foot=bool(item.get('is_foot', False)),
                        name=cname,
                        site_idx=sidx,
                    )
                )
        return colliders

    # 2. Extract from mesh_colliders (URDF/MJCF capsules/boxes) + contact_sites (spheres / feet / pads)
    covered_urdf_site_prefixes: set[str] = set()
    for mc in getattr(graph, 'mesh_colliders', ()):
        gb = int(mc.body_id)
        if gb < 0 or gb >= len(graph.bodies) or graph.bodies[gb].fixed:
            continue
        tb = graph_to_tree[gb]
        ab = raw_anchor_b[tb]
        c_xyz = np.asarray(mc.local_pose_7d[:3], dtype=np.float64) - ab
        c_q = np.asarray(mc.local_pose_7d[3:7], dtype=np.float64)
        c_q = c_q / max(float(np.linalg.norm(c_q)), 1e-15)
        gk = str(mc.geom_type).lower()
        mu_val = 0.8
        site_match = -1
        # Match URDF naming convention `{body}_mc_{k}` <-> `{body}_col_{k}_0`
        if '_mc_' in mc.name:
            prefix = mc.name.replace('_mc_', '_col_')
            covered_urdf_site_prefixes.add(prefix)
            if f'{prefix}_0' in site_by_name:
                site_match = site_by_name[f'{prefix}_0']
                mu_val = float(graph.contact_sites[site_match].mu_fwd)
            elif prefix in site_by_name:
                site_match = site_by_name[prefix]
                mu_val = float(graph.contact_sites[site_match].mu_fwd)
        if gk in ('capsule', 'cylinder') and len(mc.dims) >= 2:
            r_c, half_l = float(mc.dims[0]), float(mc.dims[1])
            off = _quat_rotate_np(c_q, np.array([0.0, 0.0, half_l], dtype=np.float64))
            pa = c_xyz - off
            pb = c_xyz + off
            colliders.append(
                CapsuleColliderSpec(
                    body_id=tb,
                    p_a=(float(pa[0]), float(pa[1]), float(pa[2])),
                    p_b=(float(pb[0]), float(pb[1]), float(pb[2])),
                    radius_m=r_c,
                    mu=mu_val,
                    restitution=0.0,
                    is_foot=('foot' in mc.name.lower() or 'foot' in graph.bodies[gb].name.lower()),
                    name=mc.name,
                    site_idx=site_match,
                )
            )
        elif gk == 'box' and len(mc.dims) >= 3:
            hx, hy, hz = float(mc.dims[0]), float(mc.dims[1]), float(mc.dims[2])
            r_c = min(hx, hy, hz)
            # Capsule spanning longest axis
            if hx >= hy and hx >= hz:
                axis_v = np.array([max(hx - r_c, 0.0), 0.0, 0.0], dtype=np.float64)
            elif hy >= hx and hy >= hz:
                axis_v = np.array([0.0, max(hy - r_c, 0.0), 0.0], dtype=np.float64)
            else:
                axis_v = np.array([0.0, 0.0, max(hz - r_c, 0.0)], dtype=np.float64)
            off = _quat_rotate_np(c_q, axis_v)
            pa = c_xyz - off
            pb = c_xyz + off
            colliders.append(
                CapsuleColliderSpec(
                    body_id=tb,
                    p_a=(float(pa[0]), float(pa[1]), float(pa[2])),
                    p_b=(float(pb[0]), float(pb[1]), float(pb[2])),
                    radius_m=r_c,
                    mu=mu_val,
                    restitution=0.0,
                    is_foot=('foot' in mc.name.lower() or 'foot' in graph.bodies[gb].name.lower()),
                    name=mc.name,
                    site_idx=site_match,
                )
            )

    for sid, site in enumerate(graph.contact_sites):
        if getattr(site, 'attachment_kind', 'rigid_body') != 'rigid_body':
            continue
        if any(site.name == pfx or site.name.startswith(f'{pfx}_') for pfx in covered_urdf_site_prefixes):
            continue
        gb = int(site.owner_body)
        if gb < 0 or gb >= len(graph.bodies):
            continue
        tb = graph_to_tree[gb]
        ab = raw_anchor_b[tb]
        lp = (
            float(site.local_pos[0]) - float(ab[0]),
            float(site.local_pos[1]) - float(ab[1]),
            float(site.local_pos[2]) - float(ab[2]),
        )
        is_ft = ('foot' in site.name.lower()) or ('toe' in site.name.lower()) or ('heel' in site.name.lower())
        colliders.append(
            CapsuleColliderSpec(
                body_id=tb,
                p_a=lp,
                p_b=lp,
                radius_m=max(float(site.radius_m), 1e-4),
                mu=float(site.mu_fwd),
                restitution=0.0,
                is_foot=is_ft,
                name=site.name,
                site_idx=sid,
            )
        )

    # 3. Fallback if graph declared neither capsule_colliders, mesh_colliders, nor contact_sites
    if not colliders:
        for gb, bd in enumerate(graph.bodies):
            if bd.fixed or bd.collision_radius_m <= 0.0:
                continue
            tb = graph_to_tree[gb]
            ab = raw_anchor_b[tb]
            lp = (-float(ab[0]), -float(ab[1]), -float(ab[2]))
            colliders.append(
                CapsuleColliderSpec(
                    body_id=tb,
                    p_a=lp,
                    p_b=lp,
                    radius_m=float(bd.collision_radius_m),
                    mu=0.8,
                    restitution=0.0,
                    is_foot=('foot' in bd.name.lower()),
                    name=f'{bd.name}_sphere',
                    site_idx=-1,
                )
            )

    return colliders


# ---------------------------------------------------------------------------
# Standard Rigid Archetype 1: Unitree Go2-Class 12-DoF Pure Rigid Quadruped
# ---------------------------------------------------------------------------
def build_go2_rigid_quadruped_graph(
    *,
    kp: float = 25.0,
    kd: float = 0.5,
    foot_mu: float = 1.0,
    foot_radius_m: float = 0.022,
    hip_default: float = 0.0,
    thigh_default: float = 0.80,
    calf_default: float = -1.50,
    z_clearance_m: float = 0.0,
) -> RigidFlexGraph:
    """Build authentic Unitree Go2-class 12-DoF pure rigid quadruped (13 bodies, 0 beams, n_q=19, n_v=18).

    Physical dimensions & masses:
      * Total mass: 14.856 kg (~15.0 kg): torso 6.92 kg, 4x hip 0.68 kg, 4x thigh 1.15 kg, 4x calf 0.154 kg
      * Wheelbase: 0.3868 m (x = +-0.1934 m), hip track: 0.093 m (y = +-0.0465 m)
      * Abduction offset: +-0.0955 m -> foot track y = +-0.142 m
      * Thigh length: 0.213 m, calf length: 0.213 m, rubber sphere feet r = 0.022 m, mu = 1.0
      * Default bent-knee standing posture: hip_abd=0, thigh=+0.80 rad, calf=-1.50 rad -> z_torso ~= 0.3333 m
      * Torque limits: hip/thigh = 23.7 N*m, calf = 35.5 N*m; exact Z2 bilateral symmetry
    """
    half_wb = 0.1934
    half_hip_y = 0.0465
    abd_off_y = 0.0955
    L_thigh = 0.213
    L_calf = 0.213
    r_foot = float(foot_radius_m)

    # Exact standing torso height so all 4 sphere feet touch z = 0 cleanly at default bent-knee pose
    z_knee_rel = -L_thigh * math.cos(thigh_default)
    z_foot_rel = z_knee_rel - L_calf * math.cos(thigh_default + calf_default)
    z_torso = -z_foot_rel + r_foot + float(z_clearance_m)

    bodies: list[RigidBodySpec] = []
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    contact_sites: list[ContactSiteSpec] = []
    capsule_colliders: list[dict[str, Any]] = []
    default_joint_pos: dict[str, float] = {}

    # Body 0: Torso
    torso_pos = np.array([0.0, 0.0, z_torso], dtype=np.float64)
    torso_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    bodies.append(
        RigidBodySpec(
            name='torso',
            mass_kg=6.92,
            inertia_diag=(0.0244, 0.0981, 0.1077),
            rest_pose_7d=(0.0, 0.0, z_torso, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.055,
            com_local=(0.0, 0.0, 0.0),
            rayleigh_alpha=0.01,
            tags=('base', 'torso'),
        )
    )
    capsule_colliders.append(
        {
            'body_id': 0,
            'p_a': (-0.15, 0.0, 0.0),
            'p_b': (+0.15, 0.0, 0.0),
            'radius_m': 0.055,
            'mu': 0.6,
            'restitution': 0.0,
            'is_foot': False,
            'name': 'torso_capsule',
        }
    )

    legs = (
        ('FL', +1.0, +1.0, 0.25),
        ('FR', +1.0, -1.0, 0.25),
        ('RL', -1.0, +1.0, 0.75),
        ('RR', -1.0, -1.0, 0.75),
    )

    for leg_lbl, x_sgn, y_sgn, seg_norm in legs:
        # 1. Hip (abduction around +X)
        hip_anc = np.array([x_sgn * half_wb, y_sgn * half_hip_y, 0.0], dtype=np.float64)
        q_hip = _quat_from_axis_angle_np((1.0, 0.0, 0.0), hip_default)
        p_hip_w = torso_pos + hip_anc
        q_hip_w = _quat_mul_np(torso_q, q_hip)

        hip_id = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'{leg_lbl}_hip',
                mass_kg=0.68,
                inertia_diag=(0.00048, 0.00088, 0.00048),
                rest_pose_7d=(*p_hip_w.tolist(), *q_hip_w.tolist()),
                fixed=False,
                collision_radius_m=0.04,
                com_local=(0.0, y_sgn * 0.02, 0.0),
                rayleigh_alpha=0.01,
                tags=('hip', leg_lbl),
            )
        )
        hip_act = len(actuators)
        hip_jname = f'{leg_lbl}_hip_joint'
        default_joint_pos[hip_jname] = float(hip_default)
        actuators.append(
            ActuatorMeta(
                name=hip_jname,
                act_type='joint',
                segment_norm=seg_norm,
                side=y_sgn,
                min_cmd=-1.0472,
                max_cmd=+1.0472,
                anchor_local=tuple(hip_anc.tolist()),
                axis_local=(1.0, 0.0, 0.0),
                body_id=0,
                dof_role='revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=hip_jname,
                body_a=0,
                body_b=hip_id,
                joint_type='connector_revolute',
                anchor_a=tuple(hip_anc.tolist()),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(1.0, 0.0, 0.0),
                actuator_idx=hip_act,
                kp=float(kp),
                kd=float(kd),
                k_pos=25000.0,
                c_pos=35.0,
                k_align=60.0,
                c_align=0.5,
                tau_max=23.7,
                omega_max=30.0,
                limits=(-1.0472, +1.0472),
                implicit_coupling=True,
            )
        )

        # 2. Thigh (pitch around +Y)
        thigh_anc = np.array([0.0, y_sgn * abd_off_y, 0.0], dtype=np.float64)
        q_thigh = _quat_from_axis_angle_np((0.0, 1.0, 0.0), thigh_default)
        p_thigh_w = p_hip_w + _quat_rotate_np(q_hip_w, thigh_anc)
        q_thigh_w = _quat_mul_np(q_hip_w, q_thigh)

        thigh_id = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'{leg_lbl}_thigh',
                mass_kg=1.15,
                inertia_diag=(0.0058, 0.0058, 0.0012),
                rest_pose_7d=(*p_thigh_w.tolist(), *q_thigh_w.tolist()),
                fixed=False,
                collision_radius_m=0.024,
                com_local=(0.0, 0.0, -0.08),
                rayleigh_alpha=0.01,
                tags=('thigh', leg_lbl),
            )
        )
        thigh_act = len(actuators)
        thigh_jname = f'{leg_lbl}_thigh_joint'
        default_joint_pos[thigh_jname] = float(thigh_default)
        actuators.append(
            ActuatorMeta(
                name=thigh_jname,
                act_type='joint',
                segment_norm=seg_norm,
                side=y_sgn,
                min_cmd=-1.57,
                max_cmd=+3.49,
                anchor_local=tuple(thigh_anc.tolist()),
                axis_local=(0.0, 1.0, 0.0),
                body_id=hip_id,
                dof_role='revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=thigh_jname,
                body_a=hip_id,
                body_b=thigh_id,
                joint_type='connector_revolute',
                anchor_a=tuple(thigh_anc.tolist()),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0),
                actuator_idx=thigh_act,
                kp=float(kp),
                kd=float(kd),
                k_pos=25000.0,
                c_pos=35.0,
                k_align=60.0,
                c_align=0.5,
                tau_max=23.7,
                omega_max=30.0,
                limits=(-1.57, +3.49),
                implicit_coupling=True,
            )
        )
        capsule_colliders.append(
            {
                'body_id': thigh_id,
                'p_a': (0.0, 0.0, -0.02),
                'p_b': (0.0, 0.0, -0.19),
                'radius_m': 0.024,
                'mu': 0.6,
                'restitution': 0.0,
                'is_foot': False,
                'name': f'{leg_lbl}_thigh_capsule',
            }
        )

        # 3. Calf (knee pitch around +Y)
        calf_anc = np.array([0.0, 0.0, -L_thigh], dtype=np.float64)
        q_calf = _quat_from_axis_angle_np((0.0, 1.0, 0.0), calf_default)
        p_calf_w = p_thigh_w + _quat_rotate_np(q_thigh_w, calf_anc)
        q_calf_w = _quat_mul_np(q_thigh_w, q_calf)

        calf_id = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'{leg_lbl}_calf',
                mass_kg=0.154,
                inertia_diag=(0.0011, 0.0011, 0.00012),
                rest_pose_7d=(*p_calf_w.tolist(), *q_calf_w.tolist()),
                fixed=False,
                collision_radius_m=r_foot,
                com_local=(0.0, 0.0, -0.1065),
                rayleigh_alpha=0.01,
                tags=('calf', 'foot_owner', leg_lbl),
            )
        )
        calf_act = len(actuators)
        calf_jname = f'{leg_lbl}_calf_joint'
        default_joint_pos[calf_jname] = float(calf_default)
        actuators.append(
            ActuatorMeta(
                name=calf_jname,
                act_type='joint',
                segment_norm=seg_norm,
                side=y_sgn,
                min_cmd=-2.7227,
                max_cmd=-0.8377,
                anchor_local=tuple(calf_anc.tolist()),
                axis_local=(0.0, 1.0, 0.0),
                body_id=thigh_id,
                dof_role='revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=calf_jname,
                body_a=thigh_id,
                body_b=calf_id,
                joint_type='connector_revolute',
                anchor_a=tuple(calf_anc.tolist()),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0),
                actuator_idx=calf_act,
                kp=float(kp),
                kd=float(kd),
                k_pos=25000.0,
                c_pos=35.0,
                k_align=60.0,
                c_align=0.5,
                tau_max=35.5,
                omega_max=20.0,
                limits=(-2.7227, -0.8377),
                implicit_coupling=True,
            )
        )
        # Calf shin capsule (stops above foot sphere so flat-floor foot contact is clean, yet catches stairs)
        capsule_colliders.append(
            {
                'body_id': calf_id,
                'p_a': (0.0, 0.0, -0.02),
                'p_b': (0.0, 0.0, -0.175),
                'radius_m': 0.015,
                'mu': 0.6,
                'restitution': 0.0,
                'is_foot': False,
                'name': f'{leg_lbl}_calf_capsule',
            }
        )
        # Rubber sphere foot
        foot_name = f'{leg_lbl}_foot'
        site_id = len(contact_sites)
        contact_sites.append(
            ContactSiteSpec(
                name=foot_name,
                owner_body=calf_id,
                local_pos=(0.0, 0.0, -L_calf),
                contact_mode='isotropic_pad',
                radius_m=r_foot,
                patch_radius_m=r_foot,
                mu_fwd=float(foot_mu),
                mu_rev=float(foot_mu),
                mu_lat=float(foot_mu),
                static_mu_ratio=1.0,
                pivot_mu=0.5,
                fwd_local=(1.0, 0.0, 0.0),
            )
        )
        capsule_colliders.append(
            {
                'body_id': calf_id,
                'p_a': (0.0, 0.0, -L_calf),
                'p_b': (0.0, 0.0, -L_calf),
                'radius_m': r_foot,
                'mu': float(foot_mu),
                'restitution': 0.0,
                'is_foot': True,
                'name': foot_name,
                'site_idx': site_id,
            }
        )

    # Exact Z2 bilateral L-R symmetry: FL<->FR, RL<->RR; hip abduction flips sign, thigh/calf preserve sign
    id_p = list(range(12))
    ref_p = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    id_s = [1.0] * 12
    ref_s = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]
    sym = SymmetryGroupSpec(
        name='Z2_bilateral_go2_rigid',
        act_perms=[id_p, ref_p],
        act_signs=[id_s, ref_s],
        est_perms=[list(range(7)), list(range(7))],
        est_signs=[[1.0] * 7, [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]],
        glob_rot_mats=[
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        ],
        glob_signs=[[1.0] * 9, [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]],
    )

    return RigidFlexGraph(
        name='go2_rigid_quadruped',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=sym,
        gravity=(0.0, 0.0, -9.81),
        metadata={
            'archetype': 'go2_rigid_quadruped',
            'default_joint_pos': default_joint_pos,
            'default_root_height_m': z_torso,
            'capsule_colliders': capsule_colliders,
            'wheelbase_m': 2.0 * half_wb,
            'foot_track_m': 2.0 * (half_hip_y + abd_off_y),
            'thigh_length_m': L_thigh,
            'calf_length_m': L_calf,
            'foot_radius_m': r_foot,
        },
    )


# ---------------------------------------------------------------------------
# Standard Rigid Archetype 2: 12-DoF / 18-DoF Bipedal Rigid Humanoid
# ---------------------------------------------------------------------------
def build_rigid_humanoid_graph(
    *,
    include_arms: bool = False,
    foot_mu: float = 1.0,
    z_clearance_m: float = 0.0,
) -> RigidFlexGraph:
    """Build standard 12-DoF (or 18-DoF with waist + arms) bipedal rigid humanoid with Z2 symmetry.

    Tree layout (default 12-DoF, ``n_v = 18, n_q = 19``):
      * ``pelvis`` (floating base) + ``torso`` (welded, or waist yaw/pitch when ``include_arms=True``)
      * 2 legs (``L``, ``R``) x 6-DoF: ``hip_yaw (Z)``, ``hip_roll (X)``, ``hip_pitch (Y)``,
        ``knee_pitch (Y)``, ``ankle_pitch (Y)``, ``ankle_roll (X)``
      * Dual foot pads (heel + toe sphere contacts) per foot + torso/pelvis/thigh/shin capsules.
      * When ``include_arms=True``: adds ``waist_yaw``, ``waist_pitch``, and 2x (``shoulder_pitch``, ``elbow_pitch``)
        -> 18 actuated DoFs, ``n_v = 24, n_q = 25``.
    """
    L_thigh = 0.36
    L_shin = 0.36
    z_foot_pad = -0.04
    r_foot = 0.025
    hip_pitch_def = -0.20
    knee_pitch_def = +0.40
    ankle_pitch_def = -0.20
    # Pelvis height so heel/toe pads touch z = 0 cleanly at default pose
    z_pelvis = (
        L_thigh * math.cos(hip_pitch_def)
        + L_shin * math.cos(hip_pitch_def + knee_pitch_def)
        - z_foot_pad
        + r_foot
        + float(z_clearance_m)
    )

    bodies: list[RigidBodySpec] = []
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    contact_sites: list[ContactSiteSpec] = []
    capsule_colliders: list[dict[str, Any]] = []
    default_joint_pos: dict[str, float] = {}

    pelvis_pos = np.array([0.0, 0.0, z_pelvis], dtype=np.float64)
    pelvis_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    bodies.append(
        RigidBodySpec(
            name='pelvis',
            mass_kg=6.2,
            inertia_diag=(0.035, 0.030, 0.042),
            rest_pose_7d=(0.0, 0.0, z_pelvis, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.07,
            com_local=(0.0, 0.0, 0.0),
            rayleigh_alpha=0.01,
            tags=('base', 'pelvis'),
        )
    )
    capsule_colliders.append(
        {
            'body_id': 0,
            'p_a': (0.0, -0.08, 0.0),
            'p_b': (0.0, +0.08, 0.0),
            'radius_m': 0.065,
            'mu': 0.6,
            'restitution': 0.0,
            'is_foot': False,
            'name': 'pelvis_capsule',
        }
    )

    # Torso (welded to pelvis for 12-DoF, or waist_yaw + waist_pitch for 18-DoF)
    if include_arms:
        waist_anc = np.array([0.0, 0.0, 0.10], dtype=np.float64)
        waist_yaw_id = len(bodies)
        bodies.append(
            RigidBodySpec(
                name='waist_yaw_link',
                mass_kg=1.0,
                inertia_diag=(0.004, 0.004, 0.004),
                rest_pose_7d=(0.0, 0.0, z_pelvis + 0.10, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.05,
                rayleigh_alpha=0.01,
            )
        )
        wy_act = len(actuators)
        default_joint_pos['waist_yaw_joint'] = 0.0
        actuators.append(
            ActuatorMeta(
                name='waist_yaw_joint', act_type='joint', segment_norm=0.1, side=0.0,
                min_cmd=-1.0, max_cmd=+1.0, anchor_local=tuple(waist_anc.tolist()),
                axis_local=(0.0, 0.0, 1.0), body_id=0, dof_role='revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name='waist_yaw_joint', body_a=0, body_b=waist_yaw_id,
                joint_type='connector_revolute', anchor_a=tuple(waist_anc.tolist()),
                axis_local=(0.0, 0.0, 1.0), actuator_idx=wy_act,
                kp=80.0, kd=2.5, tau_max=60.0, omega_max=15.0, limits=(-1.0, 1.0), implicit_coupling=True,
            )
        )
        torso_id = len(bodies)
        torso_pos = np.array([0.0, 0.0, z_pelvis + 0.18], dtype=np.float64)
        bodies.append(
            RigidBodySpec(
                name='torso',
                mass_kg=12.5,
                inertia_diag=(0.18, 0.15, 0.11),
                rest_pose_7d=(*torso_pos.tolist(), 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.10,
                com_local=(0.0, 0.0, 0.12),
                rayleigh_alpha=0.01,
                tags=('torso',),
            )
        )
        wp_act = len(actuators)
        default_joint_pos['waist_pitch_joint'] = 0.0
        actuators.append(
            ActuatorMeta(
                name='waist_pitch_joint', act_type='joint', segment_norm=0.15, side=0.0,
                min_cmd=-0.6, max_cmd=+0.8, anchor_local=(0.0, 0.0, 0.08),
                axis_local=(0.0, 1.0, 0.0), body_id=waist_yaw_id, dof_role='revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name='waist_pitch_joint', body_a=waist_yaw_id, body_b=torso_id,
                joint_type='connector_revolute', anchor_a=(0.0, 0.0, 0.08),
                axis_local=(0.0, 1.0, 0.0), actuator_idx=wp_act,
                kp=100.0, kd=3.0, tau_max=80.0, omega_max=15.0, limits=(-0.6, 0.8), implicit_coupling=True,
            )
        )
    else:
        torso_id = len(bodies)
        torso_pos = np.array([0.0, 0.0, z_pelvis + 0.18], dtype=np.float64)
        bodies.append(
            RigidBodySpec(
                name='torso',
                mass_kg=13.5,
                inertia_diag=(0.20, 0.16, 0.12),
                rest_pose_7d=(*torso_pos.tolist(), 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.10,
                com_local=(0.0, 0.0, 0.12),
                rayleigh_alpha=0.01,
                tags=('torso',),
            )
        )
        joints.append(
            JointEdgeSpec(
                name='pelvis_to_torso_weld',
                body_a=0,
                body_b=torso_id,
                joint_type='weld',
                anchor_a=(0.0, 0.0, 0.18),
                anchor_b=(0.0, 0.0, 0.0),
                implicit_coupling=True,
            )
        )

    capsule_colliders.append(
        {
            'body_id': torso_id,
            'p_a': (0.0, 0.0, 0.0),
            'p_b': (0.0, 0.0, 0.24),
            'radius_m': 0.10,
            'mu': 0.6,
            'restitution': 0.0,
            'is_foot': False,
            'name': 'torso_capsule',
        }
    )

    if include_arms:
        for side_lbl, y_sgn in (('L', +1.0), ('R', -1.0)):
            sh_anc = np.array([0.0, y_sgn * 0.18, 0.22], dtype=np.float64)
            uarm_id = len(bodies)
            p_uarm = torso_pos + sh_anc
            bodies.append(
                RigidBodySpec(
                    name=f'{side_lbl}_upper_arm',
                    mass_kg=1.4,
                    inertia_diag=(0.008, 0.008, 0.002),
                    rest_pose_7d=(*p_uarm.tolist(), 0.0, 0.0, 0.0, 1.0),
                    fixed=False,
                    collision_radius_m=0.035,
                    com_local=(0.0, 0.0, -0.12),
                    rayleigh_alpha=0.01,
                )
            )
            sh_act = len(actuators)
            sh_jname = f'{side_lbl}_shoulder_pitch_joint'
            default_joint_pos[sh_jname] = 0.0
            actuators.append(
                ActuatorMeta(
                    name=sh_jname, act_type='joint', segment_norm=0.2, side=y_sgn,
                    min_cmd=-2.0, max_cmd=+2.0, anchor_local=tuple(sh_anc.tolist()),
                    axis_local=(0.0, 1.0, 0.0), body_id=torso_id, dof_role='revolute',
                )
            )
            joints.append(
                JointEdgeSpec(
                    name=sh_jname, body_a=torso_id, body_b=uarm_id,
                    joint_type='connector_revolute', anchor_a=tuple(sh_anc.tolist()),
                    axis_local=(0.0, 1.0, 0.0), actuator_idx=sh_act,
                    kp=35.0, kd=1.0, tau_max=30.0, omega_max=20.0, limits=(-2.0, 2.0), implicit_coupling=True,
                )
            )
            farm_id = len(bodies)
            p_farm = p_uarm + np.array([0.0, 0.0, -0.26], dtype=np.float64)
            bodies.append(
                RigidBodySpec(
                    name=f'{side_lbl}_forearm',
                    mass_kg=0.9,
                    inertia_diag=(0.004, 0.004, 0.001),
                    rest_pose_7d=(*p_farm.tolist(), 0.0, 0.0, 0.0, 1.0),
                    fixed=False,
                    collision_radius_m=0.03,
                    com_local=(0.0, 0.0, -0.11),
                    rayleigh_alpha=0.01,
                )
            )
            el_act = len(actuators)
            el_jname = f'{side_lbl}_elbow_pitch_joint'
            default_joint_pos[el_jname] = -0.30
            actuators.append(
                ActuatorMeta(
                    name=el_jname, act_type='joint', segment_norm=0.3, side=y_sgn,
                    min_cmd=-2.2, max_cmd=+0.1, anchor_local=(0.0, 0.0, -0.26),
                    axis_local=(0.0, 1.0, 0.0), body_id=uarm_id, dof_role='revolute',
                )
            )
            joints.append(
                JointEdgeSpec(
                    name=el_jname, body_a=uarm_id, body_b=farm_id,
                    joint_type='connector_revolute', anchor_a=(0.0, 0.0, -0.26),
                    axis_local=(0.0, 1.0, 0.0), actuator_idx=el_act,
                    kp=25.0, kd=0.8, tau_max=25.0, omega_max=20.0, limits=(-2.2, 0.1), implicit_coupling=True,
                )
            )

    # 2 Legs x 6-DoF
    leg_act_start = len(actuators)
    for side_lbl, y_sgn in (('L', +1.0), ('R', -1.0)):
        chain_specs = (
            # (suffix, anchor_in_parent, axis, mass, idiag, com, q_def, lim, kp, kd, tmax)
            ('hip_yaw', (0.0, y_sgn * 0.10, 0.0), (0.0, 0.0, 1.0), 0.75, (0.0015, 0.0015, 0.0015), (0.0, 0.0, 0.0), 0.0, (-0.7, 0.7), 60.0, 2.0, 50.0),
            ('hip_roll', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.85, (0.0020, 0.0020, 0.0018), (0.0, 0.0, 0.0), 0.0, (-0.5, 0.5), 80.0, 2.5, 65.0),
            ('thigh', (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 3.10, (0.032, 0.032, 0.006), (0.0, 0.0, -0.16), hip_pitch_def, (-1.6, 1.2), 100.0, 3.0, 90.0),
            ('shin', (0.0, 0.0, -L_thigh), (0.0, 1.0, 0.0), 1.85, (0.018, 0.018, 0.003), (0.0, 0.0, -0.17), knee_pitch_def, (-0.05, 2.2), 100.0, 3.0, 90.0),
            ('ankle_pitch', (0.0, 0.0, -L_shin), (0.0, 1.0, 0.0), 0.30, (0.0005, 0.0005, 0.0004), (0.0, 0.0, 0.0), ankle_pitch_def, (-0.8, 0.8), 40.0, 1.5, 40.0),
            ('foot', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.75, (0.0015, 0.0035, 0.0035), (0.02, 0.0, -0.02), 0.0, (-0.4, 0.4), 30.0, 1.2, 30.0),
        )
        prev_id = 0
        prev_p = pelvis_pos.copy()
        prev_q = pelvis_q.copy()
        for step_k, (suf, anc, ax, m_k, id_k, com_k, q_def, lim, kp_k, kd_k, tm_k) in enumerate(chain_specs):
            anc_np = np.asarray(anc, dtype=np.float64)
            cur_p = prev_p + _quat_rotate_np(prev_q, anc_np)
            cur_q = _quat_mul_np(prev_q, _quat_from_axis_angle_np(ax, q_def))
            bid = len(bodies)
            bodies.append(
                RigidBodySpec(
                    name=f'{side_lbl}_{suf}',
                    mass_kg=m_k,
                    inertia_diag=id_k,
                    rest_pose_7d=(*cur_p.tolist(), *cur_q.tolist()),
                    fixed=False,
                    collision_radius_m=0.035 if suf in ('thigh', 'shin') else 0.025,
                    com_local=com_k,
                    rayleigh_alpha=0.01,
                    tags=(suf, side_lbl),
                )
            )
            aid = len(actuators)
            jname = f'{side_lbl}_{suf}_joint'
            default_joint_pos[jname] = float(q_def)
            actuators.append(
                ActuatorMeta(
                    name=jname,
                    act_type='joint',
                    segment_norm=0.4 + 0.1 * step_k,
                    side=y_sgn,
                    min_cmd=lim[0],
                    max_cmd=lim[1],
                    anchor_local=anc,
                    axis_local=ax,
                    body_id=prev_id,
                    dof_role='revolute',
                )
            )
            joints.append(
                JointEdgeSpec(
                    name=jname,
                    body_a=prev_id,
                    body_b=bid,
                    joint_type='connector_revolute',
                    anchor_a=anc,
                    anchor_b=(0.0, 0.0, 0.0),
                    axis_local=ax,
                    actuator_idx=aid,
                    kp=kp_k,
                    kd=kd_k,
                    k_pos=30000.0,
                    c_pos=40.0,
                    k_align=80.0,
                    c_align=0.8,
                    tau_max=tm_k,
                    omega_max=20.0,
                    limits=lim,
                    implicit_coupling=True,
                )
            )
            if suf == 'thigh':
                capsule_colliders.append(
                    {
                        'body_id': bid,
                        'p_a': (0.0, 0.0, -0.04),
                        'p_b': (0.0, 0.0, -(L_thigh - 0.04)),
                        'radius_m': 0.052,
                        'mu': 0.6,
                        'restitution': 0.0,
                        'is_foot': False,
                        'name': f'{side_lbl}_thigh_capsule',
                    }
                )
            elif suf == 'shin':
                capsule_colliders.append(
                    {
                        'body_id': bid,
                        'p_a': (0.0, 0.0, -0.04),
                        'p_b': (0.0, 0.0, -(L_shin - 0.05)),
                        'radius_m': 0.040,
                        'mu': 0.6,
                        'restitution': 0.0,
                        'is_foot': False,
                        'name': f'{side_lbl}_shin_capsule',
                    }
                )
            elif suf == 'foot':
                # Dual foot pads (heel + toe) for real bipedal support polygon
                for pad_lbl, x_pad in (('heel', -0.055), ('toe', +0.105)):
                    pname = f'{side_lbl}_foot_{pad_lbl}'
                    sid = len(contact_sites)
                    contact_sites.append(
                        ContactSiteSpec(
                            name=pname,
                            owner_body=bid,
                            local_pos=(x_pad, 0.0, z_foot_pad),
                            contact_mode='isotropic_pad',
                            radius_m=r_foot,
                            patch_radius_m=r_foot,
                            mu_fwd=float(foot_mu),
                            mu_rev=float(foot_mu),
                            mu_lat=float(foot_mu),
                            static_mu_ratio=1.0,
                            pivot_mu=0.5,
                        )
                    )
                    capsule_colliders.append(
                        {
                            'body_id': bid,
                            'p_a': (x_pad, 0.0, z_foot_pad),
                            'p_b': (x_pad, 0.0, z_foot_pad),
                            'radius_m': r_foot,
                            'mu': float(foot_mu),
                            'restitution': 0.0,
                            'is_foot': True,
                            'name': pname,
                            'site_idx': sid,
                        }
                    )
            prev_id = bid
            prev_p = cur_p
            prev_q = cur_q

    # Exact Z2 bilateral symmetry
    n_a = len(actuators)
    id_p = list(range(n_a))
    id_s = [1.0] * n_a
    if include_arms:
        # 0:waist_yaw(-1), 1:waist_pitch(+1), 2:L_sh, 3:L_el, 4:R_sh, 5:R_el, 6..11:L_leg, 12..17:R_leg
        ref_p = [0, 1, 4, 5, 2, 3, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11]
        ref_s = [
            -1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            -1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
            -1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
        ]
    else:
        assert leg_act_start == 0
        ref_p = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
        ref_s = [
            -1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
            -1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
        ]
    sym = SymmetryGroupSpec(
        name=f'Z2_bilateral_humanoid_{n_a}dof',
        act_perms=[id_p, ref_p],
        act_signs=[id_s, ref_s],
        est_perms=[list(range(7)), list(range(7))],
        est_signs=[[1.0] * 7, [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]],
        glob_rot_mats=[
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        ],
        glob_signs=[[1.0] * 9, [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]],
    )

    return RigidFlexGraph(
        name='rigid_humanoid' if not include_arms else 'rigid_humanoid_18dof',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        symmetry=sym,
        gravity=(0.0, 0.0, -9.81),
        metadata={
            'archetype': 'rigid_humanoid',
            'include_arms': bool(include_arms),
            'default_joint_pos': default_joint_pos,
            'default_root_height_m': z_pelvis,
            'capsule_colliders': capsule_colliders,
        },
    )


# ---------------------------------------------------------------------------
# Exact FP64 PyTorch Reference Featherstone + Delassus PGS + Beam Schur Solver
# ---------------------------------------------------------------------------
def _plucker_motion_xform(E: torch.Tensor, r: torch.Tensor, v_p: torch.Tensor) -> torch.Tensor:
    """Apply Plucker motion transform {^i X_p} v_p where E = {^i R_p}, r = {^p r_{p->i}}."""
    w_p = v_p[:3]
    u_p = v_p[3:]
    w_i = E @ w_p
    u_i = E @ (u_p + torch.linalg.cross(w_p, r))
    return torch.cat((w_i, u_i), dim=0)


def _plucker_force_xform(E: torch.Tensor, r: torch.Tensor, f_i: torch.Tensor) -> torch.Tensor:
    """Apply Plucker force transform {^p X_i^*} f_i = ({^i X_p})^T f_i."""
    tau_i = f_i[:3]
    lin_i = f_i[3:]
    lin_p = E.T @ lin_i
    tau_p = E.T @ tau_i + torch.linalg.cross(r, lin_p)
    return torch.cat((tau_p, lin_p), dim=0)


def _spatial_cross_motion(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Spatial motion cross product v1 x v2 in [omega; v] convention."""
    w1, u1 = v1[:3], v1[3:]
    w2, u2 = v2[:3], v2[3:]
    return torch.cat((torch.linalg.cross(w1, w2), torch.linalg.cross(w1, u2) + torch.linalg.cross(u1, w2)), dim=0)


def _spatial_cross_force(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Spatial force cross product v x* f in [omega; v] / [tau; f] convention."""
    w, u = v[:3], v[3:]
    tau, lin = f[:3], f[3:]
    return torch.cat((torch.linalg.cross(w, tau) + torch.linalg.cross(u, lin), torch.linalg.cross(w, lin)), dim=0)


def _plucker_inertia_xform(E: torch.Tensor, r: torch.Tensor, I_i: torch.Tensor) -> torch.Tensor:
    """Compute {^p X_i^*} I_i {^i X_p} exactly."""
    A = E.T @ I_i[:3, :3] @ E
    B = E.T @ I_i[:3, 3:] @ E
    C = E.T @ I_i[3:, 3:] @ E
    Sr = skew(r)
    B_new = B + Sr @ C
    A_new = A + Sr @ B.T - B_new @ Sr
    out = torch.empty((6, 6), dtype=I_i.dtype, device=I_i.device)
    out[:3, :3] = 0.5 * (A_new + A_new.T)
    out[:3, 3:] = B_new
    out[3:, :3] = B_new.T
    out[3:, 3:] = 0.5 * (C + C.T)
    return out


def _contact_tangent_basis(n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic orthonormal tangent basis (t1, t2) matching GPU kernel exactly."""
    u = (
        torch.tensor([1.0, 0.0, 0.0], dtype=n.dtype, device=n.device)
        if abs(float(n[0].item())) < 0.9
        else torch.tensor([0.0, 1.0, 0.0], dtype=n.dtype, device=n.device)
    )
    t1 = u - torch.dot(u, n) * n
    t1 = t1 / torch.linalg.vector_norm(t1).clamp_min(1e-15)
    t2 = torch.linalg.cross(n, t1)
    return t1, t2


class FeatherstoneRefSolver:
    """Exact FP64 PyTorch Reference Solver for Generalized-Coordinate Hybrid Featherstone + Delassus PGS.

    Implements the exact mathematical specification mirrored by ``FeatherstoneGpuSolver``:
      * FK, RNEA (Coriolis + gravity), CRBA (composite rigid-body mass matrix M(q))
      * Zero-fill branching sparse L^T D L factorization & solve
      * Implicit joint PD + speed-derated torque saturation + unilateral PGS joint limits
      * Deterministic Capsule-SDF & Sphere-SDF contact detection over any ``ComposableSDFWorld``
      * Primal-velocity-cached Delassus PGS with exact isotropic 2D Coulomb friction cone & Baumgarte ERP
      * Hybrid flexible-beam Block-Thomas Schur projection ``J^T K_beam_schur J`` + interior back-substitution
    """

    def __init__(
        self,
        graph_or_tree: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        *,
        dt: float = 0.005,
        pgs_iters: int = 8,
        erp: float = 0.25,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_contacts: int = 24,
        max_baumgarte_vel: float = 2.0,
        condim: int = 3,
        torsional_mu: float = 0.0,
        rolling_mu: float = 0.0,
        split_impulse: bool = False,
        frictionloss: float | Sequence[float] | dict[str, float] | None = None,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if condim not in (3, 4, 6):
            raise ValueError(f'condim must be 3, 4, or 6, got {condim}')
        if isinstance(graph_or_tree, ArticulationTree):
            self.tree = graph_or_tree
            self.graph = graph_or_tree.source_graph
        else:
            self.graph = graph_or_tree
            self.tree = compile_articulation_tree(graph_or_tree)

        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.dt = float(dt)
        self.pgs_iters = int(pgs_iters)
        self.erp = float(erp)
        self.cfm = float(cfm)
        self.speculative_margin = float(speculative_margin)
        self.max_contacts = int(max_contacts)
        self.max_baumgarte_vel = float(max_baumgarte_vel)
        self.condim = int(condim)
        self.torsional_mu = max(float(torsional_mu), 0.0)
        self.rolling_mu = max(float(rolling_mu), 0.0)
        self.split_impulse = bool(split_impulse)
        self.frictionloss = resolve_frictionloss_for_tree(self.tree, frictionloss)
        self.device = torch.device(device)
        self.dtype = dtype

        grav = self.world.gravity_m_s2 if self.world is not None else self.tree.gravity
        if grav == (0.0, 0.0, -9.81) and self.tree.gravity != (0.0, 0.0, -9.81):
            grav = self.tree.gravity
        self._grav = torch.tensor(grav, dtype=dtype, device=self.device)

        # Prebuild static body spatial inertia 6x6 matrices in [omega; v] body frame
        self._I_spatial: list[torch.Tensor] = []
        eye3 = torch.eye(3, dtype=dtype, device=self.device)
        for b in range(self.tree.n_bodies):
            m = float(self.tree.mass[b])
            c = torch.tensor(self.tree.com[b], dtype=dtype, device=self.device)
            Ic = torch.tensor(self.tree.I_body[b], dtype=dtype, device=self.device).reshape(3, 3)
            Sc = skew(c)
            I0 = Ic + m * ((c * c).sum() * eye3 - torch.outer(c, c))
            Isp = torch.zeros((6, 6), dtype=dtype, device=self.device)
            Isp[:3, :3] = I0
            Isp[:3, 3:] = m * Sc
            Isp[3:, :3] = -m * Sc
            Isp[3:, 3:] = m * eye3
            self._I_spatial.append(Isp)

        self._X_T_pos = [torch.tensor(p, dtype=dtype, device=self.device) for p in self.tree.X_T_pos]
        self._X_T_quat = [torch.tensor(q, dtype=dtype, device=self.device) for q in self.tree.X_T_quat]
        self._anchor_b = [torch.tensor(a, dtype=dtype, device=self.device) for a in self.tree.anchor_b]
        self._axis = [torch.tensor(a, dtype=dtype, device=self.device) for a in self.tree.axis_local]
        self._S_vec: list[torch.Tensor | None] = []
        for b in range(self.tree.n_bodies):
            jt = self.tree.joint_type[b]
            if jt == JOINT_REVOLUTE:
                self._S_vec.append(torch.cat((self._axis[b], torch.zeros(3, dtype=dtype, device=self.device))))
            elif jt == JOINT_PRISMATIC:
                self._S_vec.append(torch.cat((torch.zeros(3, dtype=dtype, device=self.device), self._axis[b])))
            else:
                self._S_vec.append(None)

        # Prebuild hybrid beam FP64 tensors
        self._beam_data: list[dict[str, Any]] = []
        for bm in self.tree.beams:
            self._beam_data.append(
                {
                    'spec': bm,
                    'ca': torch.tensor(bm.clamp_a_7d, dtype=dtype, device=self.device),
                    'cb': torch.tensor(bm.clamp_b_7d, dtype=dtype, device=self.device),
                    'lens': torch.tensor(bm.element_lengths_m, dtype=dtype, device=self.device),
                    'K_e': torch.tensor(bm.K_e, dtype=dtype, device=self.device),
                    'M_e': torch.tensor(bm.M_e, dtype=dtype, device=self.device),
                    'u_rest': torch.tensor(bm.u_rest, dtype=dtype, device=self.device),
                    'rest_int': torch.tensor(
                        bm.node_poses_7d[1 : bm.n_elem] if bm.body_b >= 0 else bm.node_poses_7d[1:],
                        dtype=dtype,
                        device=self.device,
                    ),
                }
            )

        # Mutable single-env state (batch=1 convenience API)
        self.q = torch.tensor(self.tree.q_default, dtype=dtype, device=self.device)
        self.qd = torch.zeros(self.tree.n_v, dtype=dtype, device=self.device)
        self.act_target = torch.tensor(self.tree.act_default, dtype=dtype, device=self.device)
        self.beam_x = self._init_beam_x()
        self.beam_v = torch.zeros((self.tree.n_beam_int_nodes, 6), dtype=dtype, device=self.device)
        self.mass_scale: float = 1.0
        self.mu_scale: float = 1.0
        self.kp_scale: float = 1.0
        self.kd_scale: float = 1.0
        self.beam_stiff_scale: float = 1.0

        self.x = torch.zeros((self.tree.n_graph_nodes, 7), dtype=dtype, device=self.device)
        self.v = torch.zeros((self.tree.n_graph_nodes, 6), dtype=dtype, device=self.device)
        self.joint_pos = torch.zeros(self.tree.n_act, dtype=dtype, device=self.device)
        self.joint_vel = torch.zeros(self.tree.n_act, dtype=dtype, device=self.device)
        self.joint_torque = torch.zeros(self.tree.n_act, dtype=dtype, device=self.device)
        self.foot_contact_forces = torch.zeros((self.tree.n_feet, 3), dtype=dtype, device=self.device)
        self.body_contact_forces = torch.zeros((self.tree.n_bodies, 3), dtype=dtype, device=self.device)
        self.reset()

    def _init_beam_x(self) -> torch.Tensor:
        if self.tree.n_beam_int_nodes == 0:
            return torch.zeros((0, 7), dtype=self.dtype, device=self.device)
        return torch.cat([bd['rest_int'] for bd in self._beam_data], dim=0).clone()

    def reset(self) -> None:
        self.q = torch.tensor(self.tree.q_default, dtype=self.dtype, device=self.device)
        self.qd = torch.zeros(self.tree.n_v, dtype=self.dtype, device=self.device)
        self.act_target = torch.tensor(self.tree.act_default, dtype=self.dtype, device=self.device)
        self.beam_x = self._init_beam_x()
        self.beam_v = torch.zeros((self.tree.n_beam_int_nodes, 6), dtype=self.dtype, device=self.device)
        self.joint_torque.zero_()
        self.foot_contact_forces.zero_()
        self.body_contact_forces.zero_()
        self._refresh_outputs()

    def _refresh_outputs(self) -> None:
        fk = self.fk(self.q, self.qd)
        self.x[: self.tree.n_bodies] = fk['x_graph']
        self.v[: self.tree.n_bodies] = fk['v_graph']
        if self.tree.n_beam_int_nodes > 0:
            self.x[self.tree.n_bodies :] = self.beam_x
            self.v[self.tree.n_bodies :] = self.beam_v
        for a in range(self.tree.n_act):
            qi = self.tree.q_idx_of_act[a]
            vi = self.tree.v_idx_of_act[a]
            self.joint_pos[a] = self.q[qi] if qi >= 0 else 0.0
            self.joint_vel[a] = self.qd[vi] if vi >= 0 else 0.0

    # ------------------------------------------------------------------
    # Core Featherstone Algorithms: FK, RNEA, CRBA, Sparse L^T D L
    # ------------------------------------------------------------------
    def fk(self, q: torch.Tensor, qd: torch.Tensor | None = None) -> dict[str, Any]:
        """Exact Forward Kinematics returning per-body world poses, Plucker transforms, and body/world twists."""
        tree = self.tree
        nb = tree.n_bodies
        qd_eff = qd if qd is not None else torch.zeros(tree.n_v, dtype=q.dtype, device=q.device)

        p_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        q_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        R_w: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        E_rel: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        r_rel: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        v_b: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        x_graph = torch.zeros((nb, 7), dtype=q.dtype, device=q.device)
        v_graph = torch.zeros((nb, 6), dtype=q.dtype, device=q.device)
        eye3 = torch.eye(3, dtype=q.dtype, device=q.device)
        z3 = torch.zeros(3, dtype=q.dtype, device=q.device)

        for b in range(nb):
            jt = tree.joint_type[b]
            par = tree.parent[b]
            qo = tree.q_offset[b]
            vo = tree.v_offset[b]
            if jt == JOINT_FREE:
                pb = q[qo : qo + 3]
                qb = unit(q[qo + 3 : qo + 7])
                Rb = quat_to_mat(qb)
                vb = qd_eff[vo : vo + 6]
                E_rel[b] = eye3
                r_rel[b] = z3
            elif par < 0:
                # Fixed root
                pb = self._X_T_pos[b]
                qb = self._X_T_quat[b]
                Rb = quat_to_mat(qb)
                vb = torch.zeros(6, dtype=q.dtype, device=q.device)
                E_rel[b] = eye3
                r_rel[b] = z3
            else:
                q_t = self._X_T_quat[b]
                r_t = self._X_T_pos[b]
                if jt == JOINT_FIXED:
                    q_rel = q_t
                    r_p = r_t
                    vb_joint = torch.zeros(6, dtype=q.dtype, device=q.device)
                elif jt == JOINT_REVOLUTE:
                    ang = q[qo]
                    ax = self._axis[b]
                    half = 0.5 * ang
                    q_j = torch.cat((ax * torch.sin(half), torch.cos(half).unsqueeze(0)))
                    q_rel = unit(quat_mul(q_t, q_j))
                    r_p = r_t
                    vb_joint = self._S_vec[b] * qd_eff[vo]  # type: ignore[operator]
                elif jt == JOINT_SPHERICAL:
                    q_j = unit(q[qo : qo + 4])
                    q_rel = unit(quat_mul(q_t, q_j))
                    r_p = r_t
                    vb_joint = torch.cat((qd_eff[vo : vo + 3], torch.zeros(3, dtype=q.dtype, device=q.device)))
                else:  # JOINT_PRISMATIC
                    disp = q[qo]
                    q_rel = q_t
                    ax_in_p = quat_rotate(q_t, self._axis[b])
                    r_p = r_t + disp * ax_in_p
                    vb_joint = self._S_vec[b] * qd_eff[vo]  # type: ignore[operator]

                R_rel = quat_to_mat(q_rel)  # maps body b -> parent p
                E_b = R_rel.T  # maps parent p -> body b
                pb = p_w[par] + R_w[par] @ r_p
                qb = unit(quat_mul(q_w[par], q_rel))
                Rb = quat_to_mat(qb)
                vb = _plucker_motion_xform(E_b, r_p, v_b[par]) + vb_joint
                E_rel[b] = E_b
                r_rel[b] = r_p

            p_w[b] = pb
            q_w[b] = qb
            R_w[b] = Rb
            v_b[b] = vb

            # Convert simulation-frame pose/velocity back to original graph body frame
            gb = tree.tree_to_graph_body[b]
            ab_w = Rb @ self._anchor_b[b]
            p_spec = pb - ab_w
            w_w = Rb @ vb[:3]
            v_lin_w = Rb @ vb[3:] - torch.linalg.cross(w_w, ab_w)
            x_graph[gb, :3] = p_spec
            x_graph[gb, 3:7] = qb
            v_graph[gb, :3] = v_lin_w
            v_graph[gb, 3:6] = w_w

        return {
            'p_w': p_w,
            'q_w': q_w,
            'R_w': R_w,
            'E_rel': E_rel,
            'r_rel': r_rel,
            'v_b': v_b,
            'x_graph': x_graph,
            'v_graph': v_graph,
        }

    def rnea(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        qdd: torch.Tensor | None = None,
        *,
        mass_scale: float = 1.0,
        fk: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Exact Recursive Newton-Euler Algorithm returning generalized force ``tau = M qdd + C(q, qd)``."""
        tree = self.tree
        nb = tree.n_bodies
        fk_d = fk if fk is not None else self.fk(q, qd)
        R_w, E_rel, r_rel, v_b = fk_d['R_w'], fk_d['E_rel'], fk_d['r_rel'], fk_d['v_b']
        qdd_eff = qdd if qdd is not None else torch.zeros(tree.n_v, dtype=q.dtype, device=q.device)

        a_b: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        f_b: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
        z3 = torch.zeros(3, dtype=q.dtype, device=q.device)

        for b in range(nb):
            jt = tree.joint_type[b]
            par = tree.parent[b]
            vo = tree.v_offset[b]
            if par < 0:
                a_grav = torch.cat((z3, -(R_w[b].T @ self._grav)))
                if jt == JOINT_FREE:
                    a_b[b] = a_grav + qdd_eff[vo : vo + 6]
                else:
                    a_b[b] = a_grav
            else:
                a_p = _plucker_motion_xform(E_rel[b], r_rel[b], a_b[par])
                if jt in (JOINT_REVOLUTE, JOINT_PRISMATIC):
                    S_b = self._S_vec[b]
                    assert S_b is not None
                    a_b[b] = a_p + S_b * qdd_eff[vo] + _spatial_cross_motion(v_b[b], S_b * qd[vo])
                elif jt == JOINT_SPHERICAL:
                    s_qd = torch.cat((qd[vo : vo + 3], z3))
                    s_qdd = torch.cat((qdd_eff[vo : vo + 3], z3))
                    a_b[b] = a_p + s_qdd + _spatial_cross_motion(v_b[b], s_qd)
                else:
                    a_b[b] = a_p
            I_m = self._I_spatial[b] * float(mass_scale)
            Iv = I_m @ v_b[b]
            f_b[b] = I_m @ a_b[b] + _spatial_cross_force(v_b[b], Iv)

        tau = torch.zeros(tree.n_v, dtype=q.dtype, device=q.device)
        for b in range(nb - 1, -1, -1):
            jt = tree.joint_type[b]
            vo = tree.v_offset[b]
            if jt == JOINT_FREE:
                tau[vo : vo + 6] = f_b[b]
            elif jt == JOINT_SPHERICAL:
                tau[vo : vo + 3] = f_b[b][:3]
            elif jt in (JOINT_REVOLUTE, JOINT_PRISMATIC):
                S_b = self._S_vec[b]
                assert S_b is not None
                tau[vo] = torch.dot(S_b, f_b[b])
            par = tree.parent[b]
            if par >= 0:
                f_b[par] = f_b[par] + _plucker_force_xform(E_rel[b], r_rel[b], f_b[b])
        return tau

    def crba(
        self,
        q: torch.Tensor,
        *,
        mass_scale: float = 1.0,
        fk: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Exact Composite Rigid Body Algorithm returning symmetric generalized inertia matrix ``M(q)``."""
        tree = self.tree
        nb = tree.n_bodies
        fk_d = fk if fk is not None else self.fk(q)
        E_rel, r_rel = fk_d['E_rel'], fk_d['r_rel']

        Ic = [self._I_spatial[b] * float(mass_scale) for b in range(nb)]
        for b in range(nb - 1, -1, -1):
            par = tree.parent[b]
            if par >= 0:
                Ic[par] = Ic[par] + _plucker_inertia_xform(E_rel[b], r_rel[b], Ic[b])

        M = torch.zeros((tree.n_v, tree.n_v), dtype=q.dtype, device=q.device)
        for b in range(nb):
            nv_b = tree.n_v_body[b]
            if nv_b == 0:
                continue
            vo = tree.v_offset[b]
            if nv_b == 6:
                M[vo : vo + 6, vo : vo + 6] = Ic[b]
            elif nv_b == 3:
                M[vo : vo + 3, vo : vo + 3] = Ic[b][:3, :3]
                for d_col in range(3):
                    F = Ic[b][:, d_col]
                    j = b
                    while tree.parent[j] >= 0:
                        F = _plucker_force_xform(E_rel[j], r_rel[j], F)
                        j = tree.parent[j]
                        nv_j = tree.n_v_body[j]
                        vj = tree.v_offset[j]
                        if nv_j == 1:
                            S_j = self._S_vec[j]
                            assert S_j is not None
                            val = torch.dot(S_j, F)
                            M[vo + d_col, vj] = val
                            M[vj, vo + d_col] = val
                        elif nv_j == 3:
                            M[vo + d_col, vj : vj + 3] = F[:3]
                            M[vj : vj + 3, vo + d_col] = F[:3]
                        elif nv_j == 6:
                            M[vo + d_col, vj : vj + 6] = F
                            M[vj : vj + 6, vo + d_col] = F
            else:
                S_b = self._S_vec[b]
                assert S_b is not None
                F = Ic[b] @ S_b
                M[vo, vo] = torch.dot(S_b, F)
                j = b
                while tree.parent[j] >= 0:
                    F = _plucker_force_xform(E_rel[j], r_rel[j], F)
                    j = tree.parent[j]
                    nv_j = tree.n_v_body[j]
                    if nv_j == 1:
                        vj = tree.v_offset[j]
                        S_j = self._S_vec[j]
                        assert S_j is not None
                        val = torch.dot(S_j, F)
                        M[vo, vj] = val
                        M[vj, vo] = val
                    elif nv_j == 3:
                        vj = tree.v_offset[j]
                        M[vo, vj : vj + 3] = F[:3]
                        M[vj : vj + 3, vo] = F[:3]
                    elif nv_j == 6:
                        vj = tree.v_offset[j]
                        M[vo, vj : vj + 6] = F
                        M[vj : vj + 6, vo] = F
        return 0.5 * (M + M.T)

    def ltdl_factor(self, M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-fill branching sparse bottom-up ``M = L^T D L`` factorization."""
        tree = self.tree
        nv = tree.n_v
        row_ptr = tree.ltdl_row_ptr
        col_idx = tree.ltdl_col_idx
        emap = tree.ltdl_entry_map

        D_vec = torch.diagonal(M).clone()
        L_vals = torch.zeros(len(col_idx), dtype=M.dtype, device=M.device)
        for idx, (k, i) in enumerate(tree.ltdl_pairs):
            L_vals[idx] = M[k, i]

        for k in range(nv - 1, -1, -1):
            dk = D_vec[k]
            if float(dk.item()) <= 1e-24:
                raise RuntimeError(f'Singular pivot D[{k}]={float(dk.item()):.3e} in sparse LTDL')
            rs, re = row_ptr[k], row_ptr[k + 1]
            # Read original L[k, i] before scaling
            orig_row = L_vals[rs:re].clone()
            for p_i in range(re - rs):
                i = col_idx[rs + p_i]
                l_ki_orig = orig_row[p_i]
                a = l_ki_orig / dk
                L_vals[rs + p_i] = a
                D_vec[i] = D_vec[i] - a * l_ki_orig
                for p_j in range(p_i):
                    j = col_idx[rs + p_j]
                    L_vals[emap[(i, j)]] = L_vals[emap[(i, j)]] - a * orig_row[p_j]
        return L_vals, D_vec

    def ltdl_solve(self, L_vals: torch.Tensor, D_vec: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        """Solve ``L^T D L x = rhs`` using zero-fill sparse factors."""
        tree = self.tree
        nv = tree.n_v
        row_ptr = tree.ltdl_row_ptr
        col_idx = tree.ltdl_col_idx

        x = rhs.clone()
        # 1. Solve L^T y = rhs (backward: k = nv-1 .. 0)
        for k in range(nv - 1, -1, -1):
            xk = x[k]
            for idx in range(row_ptr[k], row_ptr[k + 1]):
                x[col_idx[idx]] = x[col_idx[idx]] - L_vals[idx] * xk
        # 2. Divide by D
        x = x / D_vec
        # 3. Solve L z = y (forward: k = 0 .. nv-1)
        for k in range(nv):
            acc = x[k]
            for idx in range(row_ptr[k], row_ptr[k + 1]):
                acc = acc - L_vals[idx] * x[col_idx[idx]]
            x[k] = acc
        return x

    # ------------------------------------------------------------------
    # World Geometric Jacobian & Contact Jacobian
    # ------------------------------------------------------------------
    def _body_world_jacobian(self, body_id: int, fk: dict[str, Any]) -> torch.Tensor:
        """Compute 6 x n_v world-frame geometric Jacobian [v_lin_w; omega_w] of simulation frame F_b."""
        tree = self.tree
        R_w, E_rel, r_rel = fk['R_w'], fk['E_rel'], fk['r_rel']
        J = torch.zeros((6, tree.n_v), dtype=R_w[0].dtype, device=R_w[0].device)
        Rb = R_w[body_id]
        # Each of the 6 world wrench basis vectors e_alpha = [f_w; tau_w] on body_id
        # maps to body-frame Plucker wrench [tau_b; f_b] = [R_b^T tau_w; R_b^T f_w]
        W_cur = torch.zeros((6, 6), dtype=Rb.dtype, device=Rb.device)
        # Rows 0..2: linear velocity v_lin_w -> unit force f_w = e_k -> Plucker [0; R_b^T e_k]
        W_cur[3:6, 0:3] = Rb.T
        # Rows 3..5: angular velocity omega_w -> unit torque tau_w = e_k -> Plucker [R_b^T e_k; 0]
        W_cur[0:3, 3:6] = Rb.T

        j = body_id
        while True:
            nv_j = tree.n_v_body[j]
            vo = tree.v_offset[j]
            if nv_j == 6:
                J[:, vo : vo + 6] = W_cur.T
            elif nv_j == 3:
                J[:, vo : vo + 3] = W_cur[:3, :].T
            elif nv_j == 1:
                S_j = self._S_vec[j]
                assert S_j is not None
                J[:, vo] = W_cur.T @ S_j
            par = tree.parent[j]
            if par < 0:
                break
            W_next = torch.empty_like(W_cur)
            for col in range(6):
                W_next[:, col] = _plucker_force_xform(E_rel[j], r_rel[j], W_cur[:, col])
            W_cur = W_next
            j = par
        return J

    def _point_contact_jacobian(
        self,
        body_id: int,
        p_contact_w: torch.Tensor,
        dirs_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        fk: dict[str, Any],
    ) -> torch.Tensor:
        """Compute 3 x n_v contact velocity Jacobian along (n, t1, t2) via ancestor wrench walk."""
        tree = self.tree
        p_w, R_w, E_rel, r_rel = fk['p_w'], fk['R_w'], fk['E_rel'], fk['r_rel']
        Rb = R_w[body_id]
        r_arm_b = Rb.T @ (p_contact_w - p_w[body_id])

        W = torch.empty((6, 3), dtype=Rb.dtype, device=Rb.device)
        for d in range(3):
            f_b = Rb.T @ dirs_w[d]
            tau_b = torch.linalg.cross(r_arm_b, f_b)
            W[:3, d] = tau_b
            W[3:, d] = f_b

        Jc = torch.zeros((3, tree.n_v), dtype=Rb.dtype, device=Rb.device)
        j = body_id
        while True:
            nv_j = tree.n_v_body[j]
            vo = tree.v_offset[j]
            if nv_j == 6:
                Jc[:, vo : vo + 6] = W.T
            elif nv_j == 3:
                Jc[:, vo : vo + 3] = W[:3, :].T
            elif nv_j == 1:
                S_j = self._S_vec[j]
                assert S_j is not None
                Jc[:, vo] = W.T @ S_j
            par = tree.parent[j]
            if par < 0:
                break
            W_next = torch.empty_like(W)
            for d in range(3):
                W_next[:, d] = _plucker_force_xform(E_rel[j], r_rel[j], W[:, d])
            W = W_next
            j = par
        return Jc

    def _ang_contact_jacobian(
        self,
        body_id: int,
        dirs_w: Sequence[torch.Tensor],
        fk: dict[str, Any],
    ) -> torch.Tensor:
        """Compute K x n_v pure angular velocity Jacobian along world axes ``dirs_w``."""
        tree = self.tree
        R_w, E_rel, r_rel = fk['R_w'], fk['E_rel'], fk['r_rel']
        Rb = R_w[body_id]
        K = len(dirs_w)
        W = torch.zeros((6, K), dtype=Rb.dtype, device=Rb.device)
        for d in range(K):
            W[:3, d] = Rb.T @ dirs_w[d]
        Ja = torch.zeros((K, tree.n_v), dtype=Rb.dtype, device=Rb.device)
        j = body_id
        while True:
            nv_j = tree.n_v_body[j]
            vo = tree.v_offset[j]
            if nv_j == 6:
                Ja[:, vo : vo + 6] = W.T
            elif nv_j == 3:
                Ja[:, vo : vo + 3] = W[:3, :].T
            elif nv_j == 1:
                S_j = self._S_vec[j]
                assert S_j is not None
                Ja[:, vo] = W.T @ S_j
            par = tree.parent[j]
            if par < 0:
                break
            W_next = torch.empty_like(W)
            for d in range(K):
                W_next[:, d] = _plucker_force_xform(E_rel[j], r_rel[j], W[:, d])
            W = W_next
            j = par
        return Ja

    # ------------------------------------------------------------------
    # Capsule-SDF & Sphere-SDF Contact Detection (Exact GPU Parity)
    # ------------------------------------------------------------------
    def _eval_sdf_point(self, pt_w: torch.Tensor) -> tuple[float, torch.Tensor, float]:
        q = self.world.query(pt_w.reshape(1, 1, 3))
        phi = float(q.phi[0, 0].item())
        n = q.normal[0, 0]
        mid = int(q.mat_id[0, 0].item())
        mats = self.world.materials
        mu_mat = float(mats[min(max(mid, 0), len(mats) - 1)].mu_scale) if mats else 1.0
        return phi, n, mu_mat

    def detect_contacts(
        self,
        fk: dict[str, Any],
        *,
        mu_scale: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Deterministic Capsule-SDF & Sphere-SDF contact detection matching GPU kernel bit-for-bit."""
        tree = self.tree
        p_w, R_w = fk['p_w'], fk['R_w']
        margin = self.speculative_margin
        contacts: list[dict[str, Any]] = []

        foot_rank_map = {cid: fi for fi, cid in enumerate(tree.foot_collider_ids)}

        for cid, col in enumerate(tree.colliders):
            b = col.body_id
            r_c = float(col.radius_m)
            pa_loc = torch.tensor(col.p_a, dtype=self.dtype, device=self.device)
            pb_loc = torch.tensor(col.p_b, dtype=self.dtype, device=self.device)
            pa_w = p_w[b] + R_w[b] @ pa_loc
            fi = foot_rank_map.get(cid, -1)

            if col.is_sphere:
                phi, n, mu_mat = self._eval_sdf_point(pa_w)
                gap = phi - r_c
                if gap < margin:
                    p_con = pa_w - r_c * n
                    contacts.append(
                        {
                            'cid': cid,
                            'body_id': b,
                            'foot_idx': fi,
                            'site_idx': col.site_idx,
                            'p_w': p_con,
                            'n_w': n,
                            'pen': -gap,
                            'mu': float(col.mu) * mu_mat * float(mu_scale),
                            'restitution': float(col.restitution),
                        }
                    )
            else:
                pb_w = p_w[b] + R_w[b] @ pb_loc
                mid_w = 0.5 * (pa_w + pb_w)
                seg_len = col.length
                # 1-Lipschitz bounding-sphere early-out (matches GPU kernel!)
                phi_m, n_m, mu_m = self._eval_sdf_point(mid_w)
                if phi_m > r_c + 0.55 * seg_len + margin:
                    continue

                # Check endpoints u=0 and u=1
                phi_a, n_a, mu_a = self._eval_sdf_point(pa_w)
                phi_b, n_b, mu_b = self._eval_sdf_point(pb_w)
                if phi_a - r_c < margin:
                    contacts.append(
                        {
                            'cid': cid,
                            'body_id': b,
                            'foot_idx': fi,
                            'site_idx': col.site_idx,
                            'p_w': pa_w - r_c * n_a,
                            'n_w': n_a,
                            'pen': r_c - phi_a,
                            'mu': float(col.mu) * mu_a * float(mu_scale),
                            'restitution': float(col.restitution),
                        }
                    )
                if phi_b - r_c < margin:
                    contacts.append(
                        {
                            'cid': cid,
                            'body_id': b,
                            'foot_idx': fi,
                            'site_idx': col.site_idx,
                            'p_w': pb_w - r_c * n_b,
                            'n_w': n_b,
                            'pen': r_c - phi_b,
                            'mu': float(col.mu) * mu_b * float(mu_scale),
                            'restitution': float(col.restitution),
                        }
                    )

                # Deterministic interior check (catches stair risers/nosings hitting middle of capsule!)
                best_phi = phi_m
                best_n = n_m
                best_mu = mu_m
                best_pt = mid_w
                for u_s in (0.25, 0.75):
                    pt_s = (1.0 - u_s) * pa_w + u_s * pb_w
                    phi_s, n_s, mu_s = self._eval_sdf_point(pt_s)
                    if phi_s < best_phi:
                        best_phi, best_n, best_mu, best_pt = phi_s, n_s, mu_s, pt_s
                if best_phi - r_c < margin:
                    # Emit interior point if deeper than endpoints (e.g. stair edge) or distinct normal
                    end_min = min(phi_a, phi_b)
                    n_dot_a = float(torch.dot(best_n, n_a).item())
                    n_dot_b = float(torch.dot(best_n, n_b).item())
                    if (best_phi < end_min - 1e-4) or (n_dot_a < 0.995 and n_dot_b < 0.995):
                        contacts.append(
                            {
                                'cid': cid,
                                'body_id': b,
                                'foot_idx': fi,
                                'site_idx': col.site_idx,
                                'p_w': best_pt - r_c * best_n,
                                'n_w': best_n,
                                'pen': r_c - best_phi,
                                'mu': float(col.mu) * best_mu * float(mu_scale),
                                'restitution': float(col.restitution),
                            }
                        )

        if len(contacts) > self.max_contacts:
            # Keep feet first, then deepest penetrations
            contacts.sort(key=lambda c: (0 if c['foot_idx'] >= 0 else 1, -c['pen']))
            contacts = contacts[: self.max_contacts]
        return contacts

    # ------------------------------------------------------------------
    # Hybrid Flexible-Beam Block-Thomas Schur Elimination (Exact FlexGraph Parity)
    # ------------------------------------------------------------------
    def _eval_beam_element(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        v0: torch.Tensor,
        v1: torch.Tensor,
        ca: torch.Tensor,
        has_ca: bool,
        cb: torch.Tensor,
        has_cb: bool,
        L: torch.Tensor,
        u_rest: torch.Tensor,
        K12: torch.Tensor,
        M12: torch.Tensor,
        h: float,
        e_scale: float,
        ra: float,
        rb: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if has_ca:
            q0_c = quat_mul(x0[3:], ca[3:])
            o0 = quat_rotate(x0[3:], ca[:3])
        else:
            q0_c = x0[3:]
            o0 = torch.zeros(3, dtype=x0.dtype, device=x0.device)
        if has_cb:
            q1_c = quat_mul(x1[3:], cb[3:])
            o1 = quat_rotate(x1[3:], cb[:3])
        else:
            q1_c = x1[3:]
            o1 = torch.zeros(3, dtype=x1.dtype, device=x1.device)

        p0 = x0[:3] + o0
        p1 = x1[:3] + o1
        center, r_mid = midpoint_frame(torch.stack((p0, p1), dim=0), torch.stack((q0_c, q1_c), dim=0), L)
        inv_r = quat_conj(r_mid)
        Rm = quat_to_mat(r_mid)

        u = torch.cat(
            (
                quat_rotate(inv_r, p0 - center),
                quat_log(quat_mul(inv_r, q0_c)),
                quat_rotate(inv_r, p1 - center),
                quat_log(quat_mul(inv_r, q1_c)),
            ),
            dim=0,
        )
        du = u - u_rest

        # Build exact 12x12 transform T mapping world [v0; w0; v1; w1] -> local element frame
        eye3 = torch.eye(3, dtype=x0.dtype, device=x0.device)
        T = torch.zeros((12, 12), dtype=x0.dtype, device=x0.device)
        T[0:3, 0:3] = Rm.T
        if has_ca:
            T[0:3, 3:6] = -Rm.T @ skew(o0)
        T[3:6, 3:6] = Rm.T
        T[6:9, 6:9] = Rm.T
        if has_cb:
            T[6:9, 9:12] = -Rm.T @ skew(o1)
        T[9:12, 9:12] = Rm.T

        vg = torch.cat(
            (v0[:3] + h * self._grav, v0[3:], v1[:3] + h * self._grav, v1[3:]),
            dim=0,
        )
        v_loc = T @ vg
        f_loc = M12 @ v_loc - h * float(e_scale) * (K12 @ du)
        rhs12 = T.T @ f_loc

        cM = 1.0 + h * ra
        cK = (h * rb + h * h) * float(e_scale)
        A_loc = cM * M12 + cK * K12
        A_w = T.T @ A_loc @ T
        return rhs12[:6], rhs12[6:], A_w[:6, :6], A_w[:6, 6:], A_w[6:, 6:]

    def _beam_schur_forward(
        self,
        fk: dict[str, Any],
        beam_x: torch.Tensor,
        beam_v: torch.Tensor,
        h: float,
        e_scale: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Exact 6x6 Block-Thomas Schur elimination across all beams in world [v_lin_w; omega_w] frame."""
        tree = self.tree
        x_w = fk['x_graph']
        v_w = fk['v_graph']
        contribs: list[dict[str, Any]] = []
        caches: list[dict[str, Any]] = []

        for bd in self._beam_data:
            bm: BeamCouplingSpec = bd['spec']
            tb_a, tb_b = bm.body_a, bm.body_b
            is_cant = tb_b < 0
            gb_a = tree.tree_to_graph_body[tb_a]
            gb_b = tree.tree_to_graph_body[tb_b] if not is_cant else -1
            n_e = bm.n_elem
            m_int = n_e if is_cant else (n_e - 1)

            # Collect node states in simulation frame F_a/F_b (ca/cb already shifted to F_a/F_b)
            # Note: simulation frame F_a origin is p_w[tb_a], orientation q_w[tb_a], world twist [R v_b; R w_b]
            xa_sim = torch.cat((fk['p_w'][tb_a], fk['q_w'][tb_a]))
            va_sim = torch.cat((fk['R_w'][tb_a] @ fk['v_b'][tb_a][3:], fk['R_w'][tb_a] @ fk['v_b'][tb_a][:3]))
            if not is_cant:
                xb_sim = torch.cat((fk['p_w'][tb_b], fk['q_w'][tb_b]))
                vb_sim = torch.cat((fk['R_w'][tb_b] @ fk['v_b'][tb_b][3:], fk['R_w'][tb_b] @ fk['v_b'][tb_b][:3]))
            else:
                xb_sim = None
                vb_sim = None

            def _node_xv(k_loc: int) -> tuple[torch.Tensor, torch.Tensor]:
                if k_loc == 0:
                    return xa_sim, va_sim
                if (not is_cant) and k_loc == n_e:
                    assert xb_sim is not None and vb_sim is not None
                    return xb_sim, vb_sim
                idx_i = bm.int_node_start + (k_loc - 1)
                return beam_x[idx_i], beam_v[idx_i]

            x0, v0 = _node_xv(0)
            x1, v1 = _node_xv(1)
            r0, r1, A00, A01, A11 = self._eval_beam_element(
                x0, x1, v0, v1,
                bd['ca'], True, bd['cb'], (not is_cant and n_e == 1),
                bd['lens'][0], bd['u_rest'][0], bd['K_e'][0], bd['M_e'][0],
                h, e_scale, bm.rayleigh_alpha, bm.rayleigh_beta,
            )

            if not is_cant and n_e == 1:
                contribs.append(
                    {'tb_a': tb_a, 'tb_b': tb_b, 'r_a': r0, 'r_b': r1, 'A_aa': A00, 'A_ab': A01, 'A_bb': A11}
                )
                caches.append({'spec': bm, 'steps': []})
                continue

            endA_aa = A00.clone()
            C_a = A01.clone()
            D_cur = A11.clone()
            endr_a = r0.clone()
            r_cur = r1.clone()
            endA_ab = torch.zeros((6, 6), dtype=self.dtype, device=self.device)
            endA_bb = torch.zeros((6, 6), dtype=self.dtype, device=self.device)
            endr_b = torch.zeros(6, dtype=self.dtype, device=self.device)
            step_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

            for ii in range(m_int):
                has_next = (not is_cant) or (ii < n_e - 1)
                U_i = None
                A11_n = None
                r1_n = None
                if has_next:
                    xa_e, va_e = _node_xv(ii + 1)
                    xb_e, vb_e = _node_xv(ii + 2)
                    r0_n, r1_n, A00_n, U_i, A11_n = self._eval_beam_element(
                        xa_e, xb_e, va_e, vb_e,
                        bd['ca'], False, bd['cb'], (not is_cant and ii == m_int - 1),
                        bd['lens'][ii + 1], bd['u_rest'][ii + 1], bd['K_e'][ii + 1], bd['M_e'][ii + 1],
                        h, e_scale, bm.rayleigh_alpha, bm.rayleigh_beta,
                    )
                    r_cur = r_cur + r0_n
                    D_cur = D_cur + A00_n
                    if not is_cant and ii == m_int - 1:
                        endr_b = endr_b + r1_n

                D_sym = 0.5 * (D_cur + D_cur.T)
                L6 = torch.linalg.cholesky(D_sym)
                p_i = torch.cholesky_solve(r_cur[:, None], L6).squeeze(-1)
                Q_a = torch.cholesky_solve(C_a.T, L6)
                Q_u = torch.cholesky_solve(U_i, L6) if has_next and U_i is not None else None
                step_cache.append((p_i, Q_a, Q_u))

                endA_aa = endA_aa - C_a @ Q_a
                endr_a = endr_a - C_a @ p_i

                if ii < m_int - 1:
                    assert Q_u is not None and U_i is not None and A11_n is not None and r1_n is not None
                    C_a = -(C_a @ Q_u)
                    D_cur = A11_n - U_i.T @ Q_u
                    r_cur = r1_n - U_i.T @ p_i
                elif not is_cant:
                    assert Q_u is not None and U_i is not None and A11_n is not None
                    endA_ab = -(C_a @ Q_u)
                    endA_bb = A11_n - U_i.T @ Q_u
                    endr_b = endr_b - U_i.T @ p_i

            contribs.append(
                {
                    'tb_a': tb_a,
                    'tb_b': tb_b,
                    'r_a': endr_a,
                    'r_b': endr_b,
                    'A_aa': 0.5 * (endA_aa + endA_aa.T),
                    'A_ab': endA_ab,
                    'A_bb': 0.5 * (endA_bb + endA_bb.T),
                }
            )
            caches.append({'spec': bm, 'steps': step_cache})
        return contribs, caches

    def _beam_schur_backsub(
        self,
        caches: list[dict[str, Any]],
        J_bodies: dict[int, torch.Tensor],
        qd_new: torch.Tensor,
        beam_x: torch.Tensor,
        beam_v: torch.Tensor,
        h: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bx = beam_x.clone()
        bv = beam_v.clone()
        for entry in caches:
            bm: BeamCouplingSpec = entry['spec']
            steps = entry['steps']
            if not steps:
                continue
            is_cant = bm.body_b < 0
            va = J_bodies[bm.body_a] @ qd_new
            v_next = torch.zeros(6, dtype=self.dtype, device=self.device) if is_cant else (J_bodies[bm.body_b] @ qd_new)
            m_int = len(steps)
            for ii in range(m_int - 1, -1, -1):
                p_i, Q_a, Q_u = steps[ii]
                vi = p_i - Q_a @ va
                if Q_u is not None:
                    vi = vi - Q_u @ v_next
                idx_i = bm.int_node_start + ii
                bv[idx_i] = vi
                bx[idx_i, :3] = bx[idx_i, :3] + h * vi[:3]
                bx[idx_i, 3:7] = quat_exp_step(bx[idx_i, 3:7], vi[3:], h)
                v_next = vi
        return bx, bv

    # ------------------------------------------------------------------
    # Full Single Substep (Exact Reference for GPU Parity)
    # ------------------------------------------------------------------
    def step_single(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        q_tgt: torch.Tensor,
        *,
        dt: float | None = None,
        mass_scale: float = 1.0,
        mu_scale: float = 1.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        beam_stiff_scale: float = 1.0,
        beam_x: torch.Tensor | None = None,
        beam_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one complete generalized-coordinate substep matching ``FeatherstoneGpuSolver``."""
        tree = self.tree
        h = float(self.dt if dt is None else dt)
        nv = tree.n_v

        fk = self.fk(q, qd)
        c_bias = self.rnea(q, qd, mass_scale=mass_scale, fk=fk)
        M = self.crba(q, mass_scale=mass_scale, fk=fk)

        # Effective mass matrix + velocity-level RHS: M_eff @ qd^+ = rhs_q + J_c^T lambda
        M_eff = M.clone()
        for k in range(nv):
            if tree.armature[k] > 0.0:
                M_eff[k, k] = M_eff[k, k] + tree.armature[k]
        rhs_q = M_eff @ qd - h * c_bias

        # Implicit joint PD + speed-derated torque saturation
        j_mode_unsat = [False] * tree.n_bodies
        j_tau_sat = [0.0] * tree.n_bodies
        j_kp_eff = [0.0] * tree.n_bodies
        j_kd_eff = [0.0] * tree.n_bodies

        for b in range(tree.n_bodies):
            if tree.n_v_body[b] != 1:
                continue
            vo = tree.v_offset[b]
            qo = tree.q_offset[b]
            aid = tree.act_idx_of_body[b]
            kp = tree.kp[b] * float(kp_scale) if aid >= 0 else 0.0
            kd = tree.kd[b] * float(kd_scale)
            j_kp_eff[b] = kp
            j_kd_eff[b] = kd
            tgt = float(q_tgt[aid].item()) if aid >= 0 else 0.0
            q_k = float(q[qo].item())
            qd_k = float(qd[vo].item())
            if aid >= 0:
                tau_pred = kp * (tgt - q_k) - kd * qd_k
                tlim = tree.tau_max[b]
                wlim = tree.omega_max[b]
                tcap = tlim
                if wlim > 0.0 and tau_pred * qd_k > 0.0:
                    tcap = tlim * max(0.0, min(1.0, 1.0 - abs(qd_k) / wlim))
                if abs(tau_pred) <= tcap:
                    j_mode_unsat[b] = True
                    M_eff[vo, vo] = M_eff[vo, vo] + h * kd + h * h * kp
                    rhs_q[vo] = rhs_q[vo] + h * kp * (tgt - q_k)
                else:
                    tau_sat = max(-tcap, min(tcap, tau_pred))
                    j_tau_sat[b] = tau_sat
                    M_eff[vo, vo] = M_eff[vo, vo] + h * kd
                    rhs_q[vo] = rhs_q[vo] + h * (tau_sat + kd * qd_k)
            else:
                M_eff[vo, vo] = M_eff[vo, vo] + h * kd

        for b in range(tree.n_bodies):
            if tree.joint_type[b] != JOINT_SPHERICAL:
                continue
            vo = tree.v_offset[b]
            qo = tree.q_offset[b]
            kd = tree.kd[b] * float(kd_scale)
            kp = tree.kp[b] * float(kp_scale)
            for c in range(3):
                M_eff[vo + c, vo + c] = M_eff[vo + c, vo + c] + h * kd + h * h * kp
            if kp > 0.0:
                q_cur = unit(q[qo : qo + 4])
                q_ref = torch.tensor(tree.q_default[qo : qo + 4], dtype=q.dtype, device=q.device)
                q_err = quat_mul(quat_conj(q_cur), q_ref)
                if float(q_err[3].item()) < 0.0:
                    q_err = -q_err
                err_vec = quat_log(q_err)
                rhs_q[vo : vo + 3] = rhs_q[vo : vo + 3] + h * kp * err_vec

        # Hybrid flexible-beam Schur projection J^T K_schur J
        beam_caches: list[dict[str, Any]] = []
        J_beam_bodies: dict[int, torch.Tensor] = {}
        if tree.has_beams:
            bx_in = beam_x if beam_x is not None else self._init_beam_x()
            bv_in = beam_v if beam_v is not None else torch.zeros((tree.n_beam_int_nodes, 6), dtype=self.dtype, device=self.device)
            contribs, beam_caches = self._beam_schur_forward(fk, bx_in, bv_in, h, beam_stiff_scale)
            for c_bm in contribs:
                tb_a, tb_b = c_bm['tb_a'], c_bm['tb_b']
                if tb_a not in J_beam_bodies:
                    J_beam_bodies[tb_a] = self._body_world_jacobian(tb_a, fk)
                Ja = J_beam_bodies[tb_a]
                M_eff = M_eff + Ja.T @ c_bm['A_aa'] @ Ja
                rhs_q = rhs_q + Ja.T @ c_bm['r_a']
                if tb_b >= 0:
                    if tb_b not in J_beam_bodies:
                        J_beam_bodies[tb_b] = self._body_world_jacobian(tb_b, fk)
                    Jb = J_beam_bodies[tb_b]
                    M_eff = M_eff + Jb.T @ c_bm['A_bb'] @ Jb
                    cross_ab = Ja.T @ c_bm['A_ab'] @ Jb
                    M_eff = M_eff + cross_ab + cross_ab.T
                    rhs_q = rhs_q + Jb.T @ c_bm['r_b']
            M_eff = 0.5 * (M_eff + M_eff.T)
        else:
            bx_in = None
            bv_in = None

        # Branching sparse L^T D L factorization + unconstrained free velocity solve
        L_vals, D_vec = self.ltdl_factor(M_eff)
        qd_free = self.ltdl_solve(L_vals, D_vec, rhs_q)

        # Detect contacts & active unilateral joint limits
        contacts = self.detect_contacts(fk, mu_scale=mu_scale)
        n_c = len(contacts)

        lim_rows: list[tuple[torch.Tensor, float]] = []  # (J_row, v_target)
        for b in range(tree.n_bodies):
            if not tree.has_limits[b]:
                continue
            qo = tree.q_offset[b]
            vo = tree.v_offset[b]
            if tree.n_v_body[b] == 1:
                q_k = float(q[qo].item())
                q_pred = q_k + h * float(qd_free[vo].item())
                if q_k < tree.q_min[b] or q_pred < tree.q_min[b]:
                    pen = tree.q_min[b] - q_k
                    v_tgt = (self.erp * pen / h) if pen > 0.0 else (pen / h)
                    row = torch.zeros(nv, dtype=self.dtype, device=self.device)
                    row[vo] = 1.0
                    lim_rows.append((row, min(v_tgt, self.max_baumgarte_vel)))
                elif q_k > tree.q_max[b] or q_pred > tree.q_max[b]:
                    pen = q_k - tree.q_max[b]
                    v_tgt = (self.erp * pen / h) if pen > 0.0 else (pen / h)
                    row = torch.zeros(nv, dtype=self.dtype, device=self.device)
                    row[vo] = -1.0
                    lim_rows.append((row, min(v_tgt, self.max_baumgarte_vel)))
            elif tree.joint_type[b] == JOINT_SPHERICAL and tree.q_max[b] < 1e8:
                q_cur = unit(q[qo : qo + 4])
                q_ref = torch.tensor(tree.q_default[qo : qo + 4], dtype=q.dtype, device=q.device)
                q_rel = quat_mul(quat_conj(q_ref), q_cur)
                if float(q_rel[3].item()) < 0.0:
                    q_rel = -q_rel
                vec = q_rel[:3]
                vn = float(torch.linalg.vector_norm(vec).item())
                if vn > 1e-8:
                    theta = 2.0 * math.atan2(vn, float(q_rel[3].item()))
                    u = vec / vn
                    theta_pred = theta + h * float(torch.dot(u, qd_free[vo : vo + 3]).item())
                    if theta > tree.q_max[b] or theta_pred > tree.q_max[b]:
                        pen = theta - tree.q_max[b]
                        v_tgt = (self.erp * pen / h) if pen > 0.0 else (pen / h)
                        row = torch.zeros(nv, dtype=self.dtype, device=self.device)
                        row[vo : vo + 3] = -u
                        lim_rows.append((row, min(v_tgt, self.max_baumgarte_vel)))

        # Build Delassus columns Z = M_eff^-1 J^T and diagonal blocks W_cc
        qd_cur = qd_free.clone()
        cd = self.condim
        con_J: list[torch.Tensor] = []
        con_Z: list[torch.Tensor] = []
        con_W: list[torch.Tensor] = []
        con_bias: list[float] = []
        con_pen: list[float] = []
        con_dirs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        con_lam = [torch.zeros(cd, dtype=self.dtype, device=self.device) for _ in range(n_c)]

        for ci, con in enumerate(contacts):
            n_w = con['n_w']
            t1_w, t2_w = _contact_tangent_basis(n_w)
            dirs = (n_w, t1_w, t2_w)
            con_dirs.append(dirs)
            Jc_lin = self._point_contact_jacobian(con['body_id'], con['p_w'], dirs, fk)
            if cd == 4:
                Ja = self._ang_contact_jacobian(con['body_id'], (n_w,), fk)
                Jc = torch.cat((Jc_lin, Ja), dim=0)
            elif cd == 6:
                Ja = self._ang_contact_jacobian(con['body_id'], (n_w, t1_w, t2_w), fk)
                Jc = torch.cat((Jc_lin, Ja), dim=0)
            else:
                Jc = Jc_lin
            Zc = torch.stack(
                tuple(self.ltdl_solve(L_vals, D_vec, Jc[r]) for r in range(cd)),
                dim=1,
            )  # (n_v, cd)
            Wc = Jc @ Zc  # (cd, cd)
            pen = float(con['pen'])
            vn_pre = float(torch.dot(Jc[0], qd).item())
            if self.split_impulse:
                v_rest = (-con['restitution'] * vn_pre) if (con['restitution'] > 0.0 and vn_pre < -0.05 and pen > vn_pre * h) else 0.0
                bias = max(0.0, v_rest) if pen >= 0.0 else max(pen / h, v_rest)
            else:
                v_rest = (-con['restitution'] * vn_pre) if (con['restitution'] > 0.0 and vn_pre < -0.5) else 0.0
                if pen > 0.0:
                    bias = max(min(self.erp * pen / h, self.max_baumgarte_vel), v_rest)
                else:
                    bias = pen / h  # speculative: stops cleanly at gap=0
            con_J.append(Jc)
            con_Z.append(Zc)
            con_W.append(Wc)
            con_bias.append(bias)
            con_pen.append(pen)

        lim_Z: list[torch.Tensor] = []
        lim_W: list[float] = []
        lim_lam = [0.0] * len(lim_rows)
        for row_l, _ in lim_rows:
            z_l = self.ltdl_solve(L_vals, D_vec, row_l)
            lim_Z.append(z_l)
            lim_W.append(float(torch.dot(row_l, z_l).item()))

        # Joint dry Coulomb friction (frictionloss) rows
        fl_rows: list[tuple[int, float, torch.Tensor, float]] = []
        for b in range(tree.n_bodies):
            if tree.n_v_body[b] not in (1, 3):
                continue
            vo = tree.v_offset[b]
            for d in range(tree.n_v_body[b]):
                dof_i = vo + d
                fl_v = float(self.frictionloss[dof_i]) if dof_i < len(self.frictionloss) else 0.0
                if fl_v > 0.0:
                    e_row = torch.zeros(nv, dtype=self.dtype, device=self.device)
                    e_row[dof_i] = 1.0
                    z_f = self.ltdl_solve(L_vals, D_vec, e_row)
                    fl_rows.append((dof_i, h * fl_v, z_f, float(z_f[dof_i].item())))
        fl_lam = [0.0] * len(fl_rows)

        # Primal-velocity-cached Delassus PGS iterations
        eps_reg = self.cfm
        for _ in range(self.pgs_iters):
            # 1. Contacts (normal + 2D tangent + optional 4D torsional + 6D rolling friction)
            for ci in range(n_c):
                Jc = con_J[ci]
                Zc = con_Z[ci]
                Wc = con_W[ci]
                lam = con_lam[ci]

                # Normal impulse update
                vn = float(torch.dot(Jc[0], qd_cur).item())
                w_nn = float(Wc[0, 0].item()) + eps_reg
                dlam_n = (con_bias[ci] - vn) / w_nn
                lam_n_new = max(float(lam[0].item()) + dlam_n, 0.0)
                delta_n = lam_n_new - float(lam[0].item())
                if delta_n != 0.0:
                    lam[0] = lam_n_new
                    qd_cur = qd_cur + delta_n * Zc[:, 0]

                # Coupled 2x2 tangential impulse update + exact Coulomb cone projection
                mu_c = float(contacts[ci]['mu'])
                cap = mu_c * lam_n_new
                if cap > 1e-15:
                    vt1 = float(torch.dot(Jc[1], qd_cur).item())
                    vt2 = float(torch.dot(Jc[2], qd_cur).item())
                    w11 = float(Wc[1, 1].item()) + eps_reg
                    w12 = float(Wc[1, 2].item())
                    w22 = float(Wc[2, 2].item()) + eps_reg
                    det = max(w11 * w22 - w12 * w12, 1e-24)
                    dlam_t1 = (-w22 * vt1 + w12 * vt2) / det
                    dlam_t2 = (w12 * vt1 - w11 * vt2) / det
                    t1_try = float(lam[1].item()) + dlam_t1
                    t2_try = float(lam[2].item()) + dlam_t2
                    r_t = math.hypot(t1_try, t2_try)
                    if r_t > cap:
                        sc = cap / r_t
                        t1_new, t2_new = t1_try * sc, t2_try * sc
                    else:
                        t1_new, t2_new = t1_try, t2_try
                else:
                    t1_new, t2_new = 0.0, 0.0
                dt1 = t1_new - float(lam[1].item())
                dt2 = t2_new - float(lam[2].item())
                if dt1 != 0.0 or dt2 != 0.0:
                    lam[1] = t1_new
                    lam[2] = t2_new
                    qd_cur = qd_cur + dt1 * Zc[:, 1] + dt2 * Zc[:, 2]

                # 4D Torsional spin friction about normal: |lam_spin| <= torsional_mu * lam_n
                if cd >= 4:
                    cap_s = self.torsional_mu * lam_n_new
                    if cap_s > 1e-15:
                        ws = float(torch.dot(Jc[3], qd_cur).item())
                        w_ss = float(Wc[3, 3].item()) + eps_reg
                        ls_try = float(lam[3].item()) - ws / w_ss
                        ls_new = max(-cap_s, min(cap_s, ls_try))
                    else:
                        ls_new = 0.0
                    dls = ls_new - float(lam[3].item())
                    if dls != 0.0:
                        lam[3] = ls_new
                        qd_cur = qd_cur + dls * Zc[:, 3]

                # 6D Rolling friction about t1, t2: ||lam_roll|| <= rolling_mu * lam_n
                if cd >= 6:
                    cap_r = self.rolling_mu * lam_n_new
                    if cap_r > 1e-15:
                        wr1 = float(torch.dot(Jc[4], qd_cur).item())
                        wr2 = float(torch.dot(Jc[5], qd_cur).item())
                        w44 = float(Wc[4, 4].item()) + eps_reg
                        w45 = float(Wc[4, 5].item())
                        w55 = float(Wc[5, 5].item()) + eps_reg
                        det_r = max(w44 * w55 - w45 * w45, 1e-24)
                        r1_try = float(lam[4].item()) + (-w55 * wr1 + w45 * wr2) / det_r
                        r2_try = float(lam[5].item()) + (w45 * wr1 - w44 * wr2) / det_r
                        rr = math.hypot(r1_try, r2_try)
                        if rr > cap_r:
                            sc_r = cap_r / rr
                            r1_new, r2_new = r1_try * sc_r, r2_try * sc_r
                        else:
                            r1_new, r2_new = r1_try, r2_try
                    else:
                        r1_new, r2_new = 0.0, 0.0
                    dr1 = r1_new - float(lam[4].item())
                    dr2 = r2_new - float(lam[5].item())
                    if dr1 != 0.0 or dr2 != 0.0:
                        lam[4] = r1_new
                        lam[5] = r2_new
                        qd_cur = qd_cur + dr1 * Zc[:, 4] + dr2 * Zc[:, 5]

            # 2. Unilateral joint limits
            for li, (row_l, v_tgt) in enumerate(lim_rows):
                v_l = float(torch.dot(row_l, qd_cur).item())
                dlam = (v_tgt - v_l) / (lim_W[li] + eps_reg)
                lam_new = max(lim_lam[li] + dlam, 0.0)
                dl = lam_new - lim_lam[li]
                if dl != 0.0:
                    lim_lam[li] = lam_new
                    qd_cur = qd_cur + dl * lim_Z[li]

            # 3. Box-bounded dry joint Coulomb friction (frictionloss)
            for fi, (dof_i, cap_f, z_f, w_ff) in enumerate(fl_rows):
                vf = float(qd_cur[dof_i].item())
                lf_new = max(-cap_f, min(cap_f, fl_lam[fi] - vf / (w_ff + eps_reg)))
                dlf = lf_new - fl_lam[fi]
                if dlf != 0.0:
                    fl_lam[fi] = lf_new
                    qd_cur = qd_cur + dlf * z_f

        qd_new = qd_cur
        qd_int = qd_new

        # Optional Split-Impulse position-correction pseudo-velocity pass (zero bounce!)
        if self.split_impulse and any(p > 0.0 for p in con_pen):
            qd_p = torch.zeros_like(qd_new)
            lam_p = [0.0] * n_c
            for _ in range(min(self.pgs_iters, 16)):
                for ci in range(n_c):
                    pen = con_pen[ci]
                    if pen <= 0.0:
                        continue
                    bias_p = min(self.erp * pen / h, self.max_baumgarte_vel)
                    vn_p = float(torch.dot(con_J[ci][0], qd_p).item())
                    w_nn = float(con_W[ci][0, 0].item()) + eps_reg
                    lp_new = max(lam_p[ci] + (bias_p - vn_p) / w_nn, 0.0)
                    dlp = lp_new - lam_p[ci]
                    if dlp != 0.0:
                        lam_p[ci] = lp_new
                        qd_p = qd_p + dlp * con_Z[ci][:, 0]
            qd_int = qd_new + qd_p

        # Semi-implicit Euler integration of generalized coordinates q
        q_new = q.clone()
        for b in range(tree.n_bodies):
            jt = tree.joint_type[b]
            qo = tree.q_offset[b]
            vo = tree.v_offset[b]
            if jt == JOINT_FREE:
                p_old = q[qo : qo + 3]
                q_old = unit(q[qo + 3 : qo + 7])
                R_old = quat_to_mat(q_old)
                w_b = qd_int[vo : vo + 3]
                v_lin_b = qd_int[vo + 3 : vo + 6]
                q_new[qo : qo + 3] = p_old + h * (R_old @ v_lin_b)
                q_new[qo + 3 : qo + 7] = quat_exp_step(q_old, R_old @ w_b, h)
            elif jt == JOINT_SPHERICAL:
                q_j_old = unit(q[qo : qo + 4])
                w_j = qd_int[vo : vo + 3]
                q_new[qo : qo + 4] = quat_exp_step(q_j_old, quat_rotate(q_j_old, w_j), h)
            elif jt in (JOINT_REVOLUTE, JOINT_PRISMATIC):
                q_new[qo] = q[qo] + h * qd_int[vo]

        # Beam interior node back-substitution & integration
        if tree.has_beams and bx_in is not None and bv_in is not None:
            bx_out, bv_out = self._beam_schur_backsub(beam_caches, J_beam_bodies, qd_new, bx_in, bv_in, h)
        else:
            bx_out, bv_out = bx_in, bv_in

        # Contact force & joint torque telemetry
        foot_f = torch.zeros((tree.n_feet, 3), dtype=self.dtype, device=self.device)
        body_f = torch.zeros((tree.n_bodies, 3), dtype=self.dtype, device=self.device)
        inv_h = 1.0 / h
        for ci, con in enumerate(contacts):
            lam = con_lam[ci]
            n_w, t1_w, t2_w = con_dirs[ci]
            f_w = inv_h * (lam[0] * n_w + lam[1] * t1_w + lam[2] * t2_w)
            gb = tree.tree_to_graph_body[con['body_id']]
            body_f[gb] = body_f[gb] + f_w
            if con['foot_idx'] >= 0:
                foot_f[con['foot_idx']] = foot_f[con['foot_idx']] + f_w

        j_torq = torch.zeros(tree.n_act, dtype=self.dtype, device=self.device)
        for b in range(tree.n_bodies):
            aid = tree.act_idx_of_body[b]
            if aid < 0:
                continue
            qo = tree.q_offset[b]
            vo = tree.v_offset[b]
            if j_mode_unsat[b]:
                tau_a = j_kp_eff[b] * (float(q_tgt[aid].item()) - float(q_new[qo].item())) - j_kd_eff[b] * float(qd_new[vo].item())
                tlim = tree.tau_max[b]
                tau_a = max(-tlim, min(tlim, tau_a))
            else:
                tau_a = j_tau_sat[b]
            j_torq[aid] = tau_a

        info = {
            'M': M,
            'M_eff': M_eff,
            'c_bias': c_bias,
            'qd_free': qd_free,
            'contacts': contacts,
            'foot_contact_forces': foot_f,
            'body_contact_forces': body_f,
            'joint_torque': j_torq,
            'beam_x': bx_out,
            'beam_v': bv_out,
        }
        return q_new, qd_new, info

    def step(self, targets: torch.Tensor | None = None, steps: int = 1) -> None:
        """Advance stateful single-env reference solver by ``steps`` substeps."""
        if targets is not None and self.tree.n_act > 0:
            t = torch.as_tensor(targets, dtype=self.dtype, device=self.device).reshape(-1)
            self.act_target.copy_(t)
        for _ in range(int(steps)):
            self.q, self.qd, info = self.step_single(
                self.q,
                self.qd,
                self.act_target,
                dt=self.dt,
                mass_scale=self.mass_scale,
                mu_scale=self.mu_scale,
                kp_scale=self.kp_scale,
                kd_scale=self.kd_scale,
                beam_stiff_scale=self.beam_stiff_scale,
                beam_x=self.beam_x,
                beam_v=self.beam_v,
            )
            if info['beam_x'] is not None:
                self.beam_x = info['beam_x']
                self.beam_v = info['beam_v']
            self.foot_contact_forces = info['foot_contact_forces']
            self.body_contact_forces = info['body_contact_forces']
            self.joint_torque = info['joint_torque']
        self._refresh_outputs()
