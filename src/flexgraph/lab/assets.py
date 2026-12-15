"""IsaacLab-compatible Articulation, RigidObject, and Continuum DeformableObject assets on FlexGraph."""
from __future__ import annotations

import copy
import re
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
)
from flexgraph.math3d import quat_conj, quat_mul, quat_rotate, unit
from flexgraph.trainer import build_archetype
from flexgraph.lab.utils import (
    configclass,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
)

__all__ = [
    'ActuatorCfg',
    'Articulation',
    'ArticulationCfg',
    'ArticulationData',
    'AssetBaseCfg',
    'DeformableObject',
    'DeformableObjectCfg',
    'DeformableObjectData',
    'InitStateCfg',
    'RigidObject',
    'RigidObjectCfg',
    'RigidObjectData',
]


def _match_regex_names(
    names: Sequence[str],
    patterns: str | Sequence[str],
    *,
    preserve_order: bool = False,
) -> tuple[list[int], list[str]]:
    """Match ``patterns`` (regex or exact names) against ``names`` -> ``(indices, matched_names)``."""
    pats = [patterns] if isinstance(patterns, str) else list(patterns)
    compiled = [re.compile(f'^(?:{p})$') for p in pats]
    indices: list[int] = []
    matched: list[str] = []
    seen: set[int] = set()
    if preserve_order:
        for rgx in compiled:
            for idx, nm in enumerate(names):
                if idx not in seen and rgx.match(nm):
                    seen.add(idx)
                    indices.append(idx)
                    matched.append(nm)
    else:
        for idx, nm in enumerate(names):
            if any(rgx.match(nm) for rgx in compiled):
                indices.append(idx)
                matched.append(nm)
    return indices, matched


def _strip_prim_pattern(expr: str) -> str:
    """Extract leaf regex from an IsaacLab prim path like ``'{ENV_REGEX_NS}/Robot/foot_.*'``."""
    if '/' in expr:
        return expr.rsplit('/', 1)[-1]
    return expr


def _resolve_env_indices(
    env_ids: Sequence[int] | torch.Tensor | None,
    num_envs: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Normalize ``env_ids`` into a 1D LongTensor on ``device`` (or ``None`` for all envs)."""
    if env_ids is None:
        return None
    if isinstance(env_ids, torch.Tensor):
        if env_ids.dtype == torch.bool:
            return torch.where(env_ids.to(device=device).reshape(-1))[0]
        return env_ids.to(device=device, dtype=torch.long).reshape(-1)
    t = torch.as_tensor(list(env_ids), device=device)
    if t.dtype == torch.bool:
        return torch.where(t.reshape(-1))[0]
    return t.long().reshape(-1)


def _normalize_quat_input(q: torch.Tensor, quat_order: str) -> torch.Tensor:
    """Convert input quaternion tensor ``(..., 4)`` into FlexGraph native ``(x, y, z, w)``."""
    order = str(quat_order).lower().strip()
    if order == 'wxyz':
        return unit(quat_wxyz_to_xyzw(q))
    if order == 'xyzw':
        return unit(q)
    raise ValueError(f"quat_order must be 'wxyz' or 'xyzw', got {quat_order!r}")


@configclass
class InitStateCfg:
    """Initial root and joint state configuration.

    Note: ``rot`` follows IsaacLab's ``(w, x, y, z)`` quaternion convention.
    """

    pos: tuple[float, float, float] | None = None
    rot: tuple[float, float, float, float] | None = None  # (w, x, y, z)
    lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_pos: dict[str, float] = {}
    joint_vel: dict[str, float] = {}
    pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@configclass
class ActuatorCfg:
    """Optional override specification for articulation joint/tendon actuators."""

    joint_names_expr: tuple[str, ...] | list[str] = ('.*',)
    stiffness: float | dict[str, float] | None = None
    damping: float | dict[str, float] | None = None
    effort_limit: float | None = None
    velocity_limit: float | None = None


@configclass
class AssetBaseCfg:
    """Base asset configuration."""

    prim_path: str = '{ENV_REGEX_NS}/Asset'
    init_state: InitStateCfg = InitStateCfg()


@configclass
class ArticulationCfg(AssetBaseCfg):
    """Configuration for a rigid-flexible ``Articulation`` built from archetype, graph, URDF, or MJCF."""

    prim_path: str = '{ENV_REGEX_NS}/Robot'
    archetype: str | None = None
    graph: RigidFlexGraph | None = None
    urdf_path: str | None = None
    mjcf_path: str | None = None
    elements_per_beam: int | None = None
    dynamic_object: bool = False
    actuators: dict[str, ActuatorCfg] = {}
    soft_joint_pos_limit_factor: float = 1.0
    root_body_name: str | None = None

    def build_graph(self) -> RigidFlexGraph:
        """Construct a fresh ``RigidFlexGraph`` applying actuator and ``init_state`` overrides."""
        if self.graph is not None:
            graph = copy.deepcopy(self.graph)
        elif self.archetype is not None:
            graph, _ = build_archetype(
                self.archetype,
                elements_per_beam=self.elements_per_beam,
                dynamic_object=self.dynamic_object,
            )
        elif self.urdf_path is not None:
            graph = RigidFlexGraph.from_urdf(self.urdf_path)
        elif self.mjcf_path is not None:
            graph = RigidFlexGraph.from_mjcf(self.mjcf_path)
        else:
            raise ValueError(
                'ArticulationCfg requires one of `archetype`, `graph`, `urdf_path`, or `mjcf_path`.'
            )

        # Apply optional actuator stiffness/damping/limit overrides
        for act_cfg in self.actuators.values():
            _, _ = _apply_actuator_overrides(graph, act_cfg)

        # Apply optional spatial offsets / initial root pose shifts to rest configuration
        off = np.asarray(self.init_state.pos_offset, dtype=np.float64)
        if np.any(np.abs(off) > 0.0):
            _translate_graph(graph, off)

        if self.init_state.pos is not None or self.init_state.rot is not None:
            r_idx = _select_root_body_idx(graph, self.root_body_name)
            r_pose = graph.bodies[r_idx].rest_pose_7d
            r_pos = np.asarray(r_pose[:3], dtype=np.float64)
            r_q_xyzw = torch.tensor(r_pose[3:7], dtype=torch.float64)
            tgt_pos = np.asarray(self.init_state.pos, dtype=np.float64) if self.init_state.pos is not None else r_pos
            if self.init_state.rot is not None:
                tgt_q_xyzw = _normalize_quat_input(
                    torch.tensor(self.init_state.rot, dtype=torch.float64), 'wxyz'
                )
            else:
                tgt_q_xyzw = r_q_xyzw
            q_delta = quat_mul(tgt_q_xyzw, quat_conj(r_q_xyzw))
            _rigid_transform_graph(graph, pivot=r_pos, delta_pos=tgt_pos - r_pos, delta_quat_xyzw=q_delta)

        return graph


def _select_root_body_idx(graph: RigidFlexGraph, root_body_name: str | None = None) -> int:
    if root_body_name is not None:
        for i, b in enumerate(graph.bodies):
            if b.name == root_body_name:
                return i
    for i, b in enumerate(graph.bodies):
        if not b.fixed:
            return i
    return 0


def _apply_actuator_overrides(graph: RigidFlexGraph, act_cfg: ActuatorCfg) -> tuple[int, int]:
    act_names = [a.name for a in graph.actuators]
    matched_ids, _ = _match_regex_names(act_names, act_cfg.joint_names_expr)
    matched_set = set(matched_ids)
    j_cnt = 0
    t_cnt = 0

    def _pick_val(spec: float | dict[str, float] | None, name: str) -> float | None:
        if spec is None:
            return None
        if isinstance(spec, (int, float)):
            return float(spec)
        for pat, v in spec.items():
            if re.match(f'^(?:{pat})$', name):
                return float(v)
        return None

    for jt in graph.joints:
        if jt.actuator_idx in matched_set or any(
            re.match(f'^(?:{p})$', jt.name) for p in (
                [act_cfg.joint_names_expr]
                if isinstance(act_cfg.joint_names_expr, str)
                else act_cfg.joint_names_expr
            )
        ):
            aname = graph.actuators[jt.actuator_idx].name if 0 <= jt.actuator_idx < len(graph.actuators) else jt.name
            kp_v = _pick_val(act_cfg.stiffness, aname)
            kd_v = _pick_val(act_cfg.damping, aname)
            if kp_v is not None:
                jt.kp = kp_v
            if kd_v is not None:
                jt.kd = kd_v
            if act_cfg.effort_limit is not None:
                jt.tau_max = float(act_cfg.effort_limit)
            if act_cfg.velocity_limit is not None:
                jt.omega_max = float(act_cfg.velocity_limit)
            j_cnt += 1

    for ten in graph.tendons:
        if ten.actuator_idx in matched_set:
            aname = graph.actuators[ten.actuator_idx].name if 0 <= ten.actuator_idx < len(graph.actuators) else ten.name
            kp_v = _pick_val(act_cfg.stiffness, aname)
            kd_v = _pick_val(act_cfg.damping, aname)
            if kp_v is not None:
                ten.stiffness_n_m = kp_v
            if kd_v is not None:
                ten.damping_ns_m = kd_v
            if act_cfg.effort_limit is not None:
                ten.torque_limit_nm = float(act_cfg.effort_limit)
            if act_cfg.velocity_limit is not None:
                ten.speed_limit_rad_s = float(act_cfg.velocity_limit)
            t_cnt += 1
    return j_cnt, t_cnt


def _translate_graph(graph: RigidFlexGraph, delta: np.ndarray) -> None:
    dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
    for b in graph.bodies:
        p = b.rest_pose_7d
        b.rest_pose_7d = (p[0] + dx, p[1] + dy, p[2] + dz, p[3], p[4], p[5], p[6])
    for bm in graph.beams:
        bm.node_poses_7d = [
            (p[0] + dx, p[1] + dy, p[2] + dz, p[3], p[4], p[5], p[6])
            for p in bm.node_poses_7d
        ]


def _rigid_transform_graph(
    graph: RigidFlexGraph,
    *,
    pivot: np.ndarray,
    delta_pos: np.ndarray,
    delta_quat_xyzw: torch.Tensor,
) -> None:
    piv_t = torch.tensor(pivot, dtype=torch.float64)
    dp_t = torch.tensor(delta_pos, dtype=torch.float64)

    def _xform(pose: tuple[float, ...]) -> tuple[float, float, float, float, float, float, float]:
        p = torch.tensor(pose[:3], dtype=torch.float64)
        q = torch.tensor(pose[3:7], dtype=torch.float64)
        p_new = piv_t + dp_t + quat_rotate(delta_quat_xyzw, p - piv_t)
        q_new = unit(quat_mul(delta_quat_xyzw, q))
        return tuple(float(v) for v in (*p_new.tolist(), *q_new.tolist()))

    for b in graph.bodies:
        b.rest_pose_7d = _xform(b.rest_pose_7d)
    for bm in graph.beams:
        bm.node_poses_7d = [_xform(p) for p in bm.node_poses_7d]


class ArticulationData:
    """State container for ``Articulation`` exposing IsaacLab + FlexGraph continuum views.

    Quaternion convention:
      * IsaacLab standard properties (``root_quat_w``, ``body_quat_w``, ``beam_node_quat_w``,
        ``root_state_w[:, 3:7]``, ``default_root_state[:, 3:7]``) use ``(w, x, y, z)``.
      * FlexGraph native properties (``root_quat_xyzw``, ``body_quat_xyzw``,
        ``beam_node_quat_xyzw``) expose raw ``(x, y, z, w)`` tensors matching
        ``flexgraph.math3d`` and ``solver.x``.
    """

    def __init__(self, asset: 'Articulation') -> None:
        self._asset = asset
        self._sim = asset.sim
        self._root_idx = asset.root_body_idx
        self._P = asset.num_bodies
        self._D = asset.sim.D
        self._n_int = max(self._D - self._P, 0)
        self._n_joints = asset.num_joints

        dev = self._sim.device
        dt = self._sim.dtype
        B = self._sim.num_envs

        self._g_unit_w = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dt).expand(B, 3).contiguous()
        self.default_joint_pos = torch.zeros((B, self._n_joints), device=dev, dtype=dt)
        self.default_joint_vel = torch.zeros((B, self._n_joints), device=dev, dtype=dt)

        # Rest root state in IsaacLab 13D layout [pos(3), quat_wxyz(4), lin_vel(3), ang_vel(3)]
        rest_r = self._sim.rest[:, self._root_idx, :]
        rest_lin = torch.tensor(asset.cfg.init_state.lin_vel, device=dev, dtype=dt)[None].expand(B, 3)
        rest_ang = torch.tensor(asset.cfg.init_state.ang_vel, device=dev, dtype=dt)[None].expand(B, 3)
        self.default_root_state = torch.cat(
            (rest_r[:, :3], quat_xyzw_to_wxyz(rest_r[:, 3:7]), rest_lin, rest_ang), dim=-1
        ).contiguous()

        limits = torch.zeros((self._n_joints, 2), device=dev, dtype=dt)
        for j, act in enumerate(asset.graph.actuators):
            lo, hi = float(act.min_cmd), float(act.max_cmd)
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * float(asset.cfg.soft_joint_pos_limit_factor)
            limits[j, 0] = mid - half
            limits[j, 1] = mid + half
        self.soft_joint_pos_limits = limits[None].expand(B, -1, -1).contiguous()
        self.joint_limits = self.soft_joint_pos_limits

        self._joint_vel = torch.zeros((B, self._n_joints), device=dev, dtype=dt)
        self._applied_torque = torch.zeros((B, self._n_joints), device=dev, dtype=dt)

    # ---- Root kinematic views ----
    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._sim.x[:, self._root_idx, :3]

    @property
    def root_quat_xyzw(self) -> torch.Tensor:
        return self._sim.x[:, self._root_idx, 3:7]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return quat_xyzw_to_wxyz(self._sim.x[:, self._root_idx, 3:7])

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, self._root_idx, :3]

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, self._root_idx, 3:6]

    @property
    def root_lin_vel_b(self) -> torch.Tensor:
        return quat_rotate(quat_conj(self.root_quat_xyzw), self.root_lin_vel_w)

    @property
    def root_ang_vel_b(self) -> torch.Tensor:
        return quat_rotate(quat_conj(self.root_quat_xyzw), self.root_ang_vel_w)

    @property
    def projected_gravity_b(self) -> torch.Tensor:
        return quat_rotate(quat_conj(self.root_quat_xyzw), self._g_unit_w)

    @property
    def root_state_w(self) -> torch.Tensor:
        return torch.cat(
            (self.root_pos_w, self.root_quat_w, self.root_lin_vel_w, self.root_ang_vel_w), dim=-1
        )

    # ---- Rigid body views ----
    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._sim.x[:, :self._P, :3]

    @property
    def body_quat_xyzw(self) -> torch.Tensor:
        return self._sim.x[:, :self._P, 3:7]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return quat_xyzw_to_wxyz(self._sim.x[:, :self._P, 3:7])

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, :self._P, :3]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, :self._P, 3:6]

    @property
    def body_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, :self._P, :6]

    @property
    def body_state_w(self) -> torch.Tensor:
        return torch.cat(
            (self.body_pos_w, self.body_quat_w, self.body_lin_vel_w, self.body_ang_vel_w), dim=-1
        )

    # ---- Joint & actuator views ----
    @property
    def joint_pos(self) -> torch.Tensor:
        return self._sim.act_state

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._joint_vel

    @property
    def joint_pos_target(self) -> torch.Tensor:
        if self._asset._pending_act_target is not None:
            return self._asset._pending_act_target
        return self._sim.act_target

    @property
    def applied_torque(self) -> torch.Tensor:
        return self._applied_torque

    # ---- FlexGraph continuum & tendon extensions ----
    @property
    def beam_node_pos_w(self) -> torch.Tensor:
        if self._n_int == 0:
            return torch.zeros((self._sim.num_envs, 0, 3), device=self._sim.device, dtype=self._sim.dtype)
        return self._sim.x[:, self._P:, :3]

    @property
    def beam_node_quat_xyzw(self) -> torch.Tensor:
        if self._n_int == 0:
            return torch.zeros((self._sim.num_envs, 0, 4), device=self._sim.device, dtype=self._sim.dtype)
        return self._sim.x[:, self._P:, 3:7]

    @property
    def beam_node_quat_w(self) -> torch.Tensor:
        if self._n_int == 0:
            return torch.zeros((self._sim.num_envs, 0, 4), device=self._sim.device, dtype=self._sim.dtype)
        return quat_xyzw_to_wxyz(self._sim.x[:, self._P:, 3:7])

    @property
    def beam_node_vel_w(self) -> torch.Tensor:
        if self._n_int == 0:
            return torch.zeros((self._sim.num_envs, 0, 6), device=self._sim.device, dtype=self._sim.dtype)
        return self._sim.v[:, self._P:, :6]

    @property
    def tendon_tensions(self) -> torch.Tensor:
        return self._sim.tendon_tensions

    @property
    def actuator_state(self) -> torch.Tensor:
        return self._sim.act_state

    @property
    def actuator_targets(self) -> torch.Tensor:
        return self.joint_pos_target

    @property
    def joint_torques_raw(self) -> torch.Tensor:
        return self._sim.joint_torques

    @property
    def self_contact_energy(self) -> torch.Tensor:
        return self._sim.last_self_contact_energy


class Articulation:
    """High-level IsaacLab ``Articulation`` asset backed by a FlexGraph solver."""

    def __init__(self, cfg: ArticulationCfg, sim: Any, graph: RigidFlexGraph | None = None) -> None:
        self.cfg = cfg
        self.sim = sim
        self.graph: RigidFlexGraph = graph if graph is not None else sim.graph
        self.device: torch.device = sim.device
        self.dtype: torch.dtype = sim.dtype
        self.num_envs: int = sim.num_envs
        self.num_bodies: int = len(self.graph.bodies)
        self.num_joints: int = len(self.graph.actuators)
        self.num_actuators: int = len(self.graph.actuators)
        self.num_tendons: int = len(self.graph.tendons)
        self.num_beams: int = len(self.graph.beams)

        self.body_names: list[str] = [b.name for b in self.graph.bodies]
        self.actuator_names: list[str] = [a.name for a in self.graph.actuators]
        self.joint_names: list[str] = list(self.actuator_names)
        self.tendon_names: list[str] = [t.name for t in self.graph.tendons]
        self.contact_site_names: list[str] = [s.name for s in self.graph.contact_sites]
        self.root_body_idx: int = _select_root_body_idx(self.graph, cfg.root_body_name)
        self.has_fixed_base: bool = any(b.fixed for b in self.graph.bodies)

        # Precompute actuator -> joint/tendon topology mappings for analytical vel & torque views
        self._act_to_joint: dict[int, int] = {}
        for jid, jt in enumerate(self.graph.joints):
            if jt.actuator_idx >= 0:
                self._act_to_joint[int(jt.actuator_idx)] = jid
        self._act_to_tendons: dict[int, list[int]] = {}
        for tid, ten in enumerate(self.graph.tendons):
            self._act_to_tendons.setdefault(int(ten.actuator_idx), []).append(tid)

        # Vectorized joint velocity metadata for joint-driven actuators
        j_act_ids: list[int] = []
        j_ba: list[int] = []
        j_bb: list[int] = []
        j_ax: list[tuple[float, float, float]] = []
        j_is_pris: list[bool] = []
        for aid, jid in sorted(self._act_to_joint.items()):
            jt = self.graph.joints[jid]
            ax = np.asarray(jt.axis_local, dtype=np.float64)
            ax_n = float(np.linalg.norm(ax))
            if ax_n > 1e-12:
                ax = ax / ax_n
            j_act_ids.append(aid)
            j_ba.append(int(jt.body_a))
            j_bb.append(int(jt.body_b))
            j_ax.append((float(ax[0]), float(ax[1]), float(ax[2])))
            j_is_pris.append(jt.joint_type == 'prismatic')

        self._jvel_act_ids = torch.tensor(j_act_ids, device=self.device, dtype=torch.long)
        self._jvel_ba = torch.tensor(j_ba, device=self.device, dtype=torch.long)
        self._jvel_bb = torch.tensor(j_bb, device=self.device, dtype=torch.long)
        self._jvel_ax = (
            torch.tensor(j_ax, device=self.device, dtype=self.dtype)
            if j_ax
            else torch.zeros((0, 3), device=self.device, dtype=self.dtype)
        )
        self._jvel_pris = torch.tensor(j_is_pris, device=self.device, dtype=torch.bool)
        self._free_node_mask = torch.tensor(
            [not b.fixed for b in self.graph.bodies] + [True] * max(self.sim.D - self.num_bodies, 0),
            device=self.device,
            dtype=torch.bool,
        )

        self.data = ArticulationData(self)

        # Populate default_joint_pos from InitStateCfg regex dict
        if cfg.init_state.joint_pos and self.num_joints > 0:
            for pat, val in cfg.init_state.joint_pos.items():
                jids, _ = self.find_joints(pat)
                if jids:
                    self.data.default_joint_pos[:, jids] = float(val)
            self.data.default_joint_pos.clamp_(
                self.data.soft_joint_pos_limits[..., 0],
                self.data.soft_joint_pos_limits[..., 1],
            )
        if cfg.init_state.joint_vel and self.num_joints > 0:
            for pat, val in cfg.init_state.joint_vel.items():
                jids, _ = self.find_joints(pat)
                if jids:
                    self.data.default_joint_vel[:, jids] = float(val)

        self._pending_act_target: torch.Tensor | None = self.data.default_joint_pos.clone()
        self._prev_joint_pos: torch.Tensor = self.sim.act_state.clone()
        self.update(0.0)

    # ---- Entity query helpers ----
    def find_bodies(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        return _match_regex_names(self.body_names, name_keys, preserve_order=preserve_order)

    def find_joints(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        return _match_regex_names(self.joint_names, name_keys, preserve_order=preserve_order)

    def find_actuators(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        return _match_regex_names(self.actuator_names, name_keys, preserve_order=preserve_order)

    def find_tendons(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        return _match_regex_names(self.tendon_names, name_keys, preserve_order=preserve_order)

    def find_contact_sites(
        self, name_keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return _match_regex_names(self.contact_site_names, name_keys, preserve_order=preserve_order)

    # ---- Target writers ----
    def _ensure_pending_target(self) -> torch.Tensor:
        if self._pending_act_target is None:
            if self.sim.is_differentiable:
                return self.sim.act_target
            self._pending_act_target = self.sim.act_target.clone()
        return self._pending_act_target

    def set_joint_position_target(
        self,
        target: torch.Tensor,
        joint_ids: Sequence[int] | torch.Tensor | slice | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set desired joint/actuator position targets (supports autograd when differentiable)."""
        if self.num_joints == 0:
            return
        tgt = torch.as_tensor(target, device=self.device, dtype=self.dtype)
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        cur = self._ensure_pending_target()

        is_full_joints = joint_ids is None or (isinstance(joint_ids, slice) and joint_ids == slice(None))
        if is_full_joints and eids is None:
            if tgt.ndim == 1:
                tgt = tgt[None].expand(self.num_envs, -1)
            self._pending_act_target = tgt
            return

        if self.sim.is_differentiable:
            # Functional scatter so autograd edges on ``tgt`` are preserved.
            out = cur.clone() if not cur.requires_grad else cur + 0.0
            if eids is None:
                if tgt.ndim == 1:
                    tgt = tgt[None].expand(self.num_envs, -1)
                jidx = torch.as_tensor(joint_ids, device=self.device, dtype=torch.long) if not isinstance(joint_ids, slice) else torch.arange(self.num_joints, device=self.device)[joint_ids]
                cols = [out[:, k] for k in range(self.num_joints)]
                for pos_i, jid in enumerate(jidx.tolist()):
                    cols[jid] = tgt[:, pos_i]
                self._pending_act_target = torch.stack(cols, dim=-1)
            else:
                if is_full_joints:
                    mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
                    mask[eids] = True
                    full_t = torch.zeros_like(out)
                    full_t = full_t.index_copy(0, eids, tgt)
                    self._pending_act_target = torch.where(mask[:, None], full_t, out)
                else:
                    out = out.clone()
                    out[eids[:, None], torch.as_tensor(joint_ids, device=self.device, dtype=torch.long)[None, :]] = tgt
                    self._pending_act_target = out
            return

        if eids is None:
            if tgt.ndim == 1:
                tgt = tgt[None].expand(self.num_envs, -1)
            cur[:, joint_ids] = tgt
        elif is_full_joints:
            cur[eids, :] = tgt
        else:
            jidx = (
                torch.arange(self.num_joints, device=self.device)[joint_ids]
                if isinstance(joint_ids, slice)
                else torch.as_tensor(joint_ids, device=self.device, dtype=torch.long)
            )
            cur[eids[:, None], jidx[None, :]] = tgt

    def set_actuator_target(
        self,
        target: torch.Tensor,
        actuator_ids: Sequence[int] | torch.Tensor | slice | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        self.set_joint_position_target(target, joint_ids=actuator_ids, env_ids=env_ids)

    def set_tendon_target(
        self,
        target: torch.Tensor,
        tendon_ids: Sequence[int] | torch.Tensor | slice | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Set target positions for tendon actuators (accepting actuator IDs or tendon edge IDs)."""
        if tendon_ids is None:
            act_ids = [
                i for i, a in enumerate(self.graph.actuators) if a.act_type == 'tendon'
            ]
        elif isinstance(tendon_ids, slice):
            act_ids = list(range(self.num_actuators))[tendon_ids]
        else:
            raw_ids = (
                tendon_ids.tolist() if isinstance(tendon_ids, torch.Tensor) else list(tendon_ids)
            )
            # If all indices refer to tendon actuators already, use directly; otherwise map tendon -> actuator_idx
            tendon_act_set = {i for i, a in enumerate(self.graph.actuators) if a.act_type == 'tendon'}
            if raw_ids and all(int(i) in tendon_act_set for i in raw_ids):
                act_ids = [int(i) for i in raw_ids]
            else:
                seen: set[int] = set()
                act_ids = []
                for tid in raw_ids:
                    aid = int(self.graph.tendons[int(tid)].actuator_idx)
                    if aid not in seen:
                        seen.add(aid)
                        act_ids.append(aid)
        if act_ids:
            self.set_joint_position_target(target, joint_ids=act_ids, env_ids=env_ids)

    # ---- Sim state writers (safe for SoA permuted views!) ----
    def write_root_pose_to_sim(
        self,
        root_pose: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        quat_order: str = 'wxyz',
        root_only: bool = False,
    ) -> None:
        """Write root pose ``[B_sub, 7]`` to sim; rigidly transforms free articulated nodes by default."""
        rp = torch.as_tensor(root_pose, device=self.device, dtype=self.dtype)
        if rp.ndim == 1:
            rp = rp[None]
        pos_new = rp[:, :3]
        q_new = _normalize_quat_input(rp[:, 3:7], quat_order)
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)

        x_cur = self.sim.x
        if eids is None:
            cur_r_pos = x_cur[:, self.root_body_idx, :3]
            cur_r_q = x_cur[:, self.root_body_idx, 3:7]
        else:
            cur_r_pos = x_cur[eids, self.root_body_idx, :3]
            cur_r_q = x_cur[eids, self.root_body_idx, 3:7]

        if root_only or self.sim.D == 1 or self.has_fixed_base:
            if eids is None:
                if self.sim.is_differentiable:
                    assert self.sim.diff_state is not None
                    x_upd = x_cur.clone()
                    x_upd[:, self.root_body_idx, :3] = pos_new
                    x_upd[:, self.root_body_idx, 3:7] = q_new
                    self.sim.diff_state = self.sim.diff_state.__class__(
                        x=x_upd,
                        v=self.sim.diff_state.v,
                        act_state=self.sim.diff_state.act_state,
                        ten_tens=self.sim.diff_state.ten_tens,
                        rut=self.sim.diff_state.rut,
                        mem=self.sim.diff_state.mem,
                        spin=self.sim.diff_state.spin,
                        angle=self.sim.diff_state.angle,
                        play=self.sim.diff_state.play,
                    )
                else:
                    x_cur[:, self.root_body_idx, :3] = pos_new
                    x_cur[:, self.root_body_idx, 3:7] = q_new
            else:
                if self.sim.is_differentiable:
                    assert self.sim.diff_state is not None
                    x_upd = x_cur.clone()
                    x_upd[eids, self.root_body_idx, :3] = pos_new
                    x_upd[eids, self.root_body_idx, 3:7] = q_new
                    self.sim.diff_state = self.sim.diff_state.__class__(
                        x=x_upd,
                        v=self.sim.diff_state.v,
                        act_state=self.sim.diff_state.act_state,
                        ten_tens=self.sim.diff_state.ten_tens,
                        rut=self.sim.diff_state.rut,
                        mem=self.sim.diff_state.mem,
                        spin=self.sim.diff_state.spin,
                        angle=self.sim.diff_state.angle,
                        play=self.sim.diff_state.play,
                    )
                else:
                    # Single-bracket __setitem__ directly updates FlexGraphGpuSolver._x_soa!
                    x_cur[eids, self.root_body_idx, :3] = pos_new
                    x_cur[eids, self.root_body_idx, 3:7] = q_new
            return

        # Rigidly transform all D nodes around cur_r_pos so flexible beams & joints stay stress-free
        q_delta = quat_mul(q_new, quat_conj(cur_r_q))
        D = self.sim.D
        if eids is None:
            sub_x = x_cur
            sub_pos = sub_x[:, :, :3] - cur_r_pos[:, None, :]
            qd_exp = q_delta[:, None, :].expand(-1, D, 4)
            new_all_pos = pos_new[:, None, :] + quat_rotate(qd_exp, sub_pos)
            new_all_q = unit(quat_mul(qd_exp, sub_x[:, :, 3:7]))
            if self.sim.is_differentiable:
                assert self.sim.diff_state is not None
                self.sim.diff_state = self.sim.diff_state.__class__(
                    x=torch.cat((new_all_pos, new_all_q), dim=-1),
                    v=self.sim.diff_state.v,
                    act_state=self.sim.diff_state.act_state,
                    ten_tens=self.sim.diff_state.ten_tens,
                    rut=self.sim.diff_state.rut,
                    mem=self.sim.diff_state.mem,
                    spin=self.sim.diff_state.spin,
                    angle=self.sim.diff_state.angle,
                    play=self.sim.diff_state.play,
                )
            else:
                x_cur[:, :D, :3] = new_all_pos
                x_cur[:, :D, 3:7] = new_all_q
        else:
            sub_x = x_cur[eids]
            sub_pos = sub_x[:, :, :3] - cur_r_pos[:, None, :]
            qd_exp = q_delta[:, None, :].expand(-1, D, 4)
            new_all_pos = pos_new[:, None, :] + quat_rotate(qd_exp, sub_pos)
            new_all_q = unit(quat_mul(qd_exp, sub_x[:, :, 3:7]))
            if self.sim.is_differentiable:
                assert self.sim.diff_state is not None
                x_upd = x_cur.clone()
                x_upd[eids, :D, :3] = new_all_pos
                x_upd[eids, :D, 3:7] = new_all_q
                self.sim.diff_state = self.sim.diff_state.__class__(
                    x=x_upd,
                    v=self.sim.diff_state.v,
                    act_state=self.sim.diff_state.act_state,
                    ten_tens=self.sim.diff_state.ten_tens,
                    rut=self.sim.diff_state.rut,
                    mem=self.sim.diff_state.mem,
                    spin=self.sim.diff_state.spin,
                    angle=self.sim.diff_state.angle,
                    play=self.sim.diff_state.play,
                )
            else:
                x_cur[eids, :D, :3] = new_all_pos
                x_cur[eids, :D, 3:7] = new_all_q

    def write_root_velocity_to_sim(
        self,
        root_velocity: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        root_only: bool = False,
    ) -> None:
        """Write root 6D twist ``[B_sub, 6]`` ``(vx, vy, vz, wx, wy, wz)`` to sim safely."""
        rv = torch.as_tensor(root_velocity, device=self.device, dtype=self.dtype)
        if rv.ndim == 1:
            rv = rv[None]
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        v_cur = self.sim.v
        D = self.sim.D

        if root_only or D == 1 or self.has_fixed_base:
            if eids is None:
                if self.sim.is_differentiable:
                    assert self.sim.diff_state is not None
                    v_upd = v_cur.clone()
                    v_upd[:, self.root_body_idx, :6] = rv
                    self.sim.diff_state = self.sim.diff_state.__class__(
                        x=self.sim.diff_state.x,
                        v=v_upd,
                        act_state=self.sim.diff_state.act_state,
                        ten_tens=self.sim.diff_state.ten_tens,
                        rut=self.sim.diff_state.rut,
                        mem=self.sim.diff_state.mem,
                        spin=self.sim.diff_state.spin,
                        angle=self.sim.diff_state.angle,
                        play=self.sim.diff_state.play,
                    )
                else:
                    v_cur[:, self.root_body_idx, :6] = rv
            else:
                if self.sim.is_differentiable:
                    assert self.sim.diff_state is not None
                    v_upd = v_cur.clone()
                    v_upd[eids, self.root_body_idx, :6] = rv
                    self.sim.diff_state = self.sim.diff_state.__class__(
                        x=self.sim.diff_state.x,
                        v=v_upd,
                        act_state=self.sim.diff_state.act_state,
                        ten_tens=self.sim.diff_state.ten_tens,
                        rut=self.sim.diff_state.rut,
                        mem=self.sim.diff_state.mem,
                        spin=self.sim.diff_state.spin,
                        angle=self.sim.diff_state.angle,
                        play=self.sim.diff_state.play,
                    )
                else:
                    v_cur[eids, self.root_body_idx, :6] = rv
            return

        # Rigid body twist field across all free nodes: v_i = v_root + w_root x (x_i - x_root)
        x_cur = self.sim.x
        if eids is None:
            r_pos = x_cur[:, self.root_body_idx, :3]
            lever = x_cur[:, :D, :3] - r_pos[:, None, :]
            w_exp = rv[:, None, 3:6].expand(-1, D, 3)
            v_lin = rv[:, None, :3] + torch.linalg.cross(w_exp, lever, dim=-1)
            v_all = torch.cat((v_lin, w_exp), dim=-1)
            if self.sim.is_differentiable:
                assert self.sim.diff_state is not None
                self.sim.diff_state = self.sim.diff_state.__class__(
                    x=self.sim.diff_state.x,
                    v=v_all,
                    act_state=self.sim.diff_state.act_state,
                    ten_tens=self.sim.diff_state.ten_tens,
                    rut=self.sim.diff_state.rut,
                    mem=self.sim.diff_state.mem,
                    spin=self.sim.diff_state.spin,
                    angle=self.sim.diff_state.angle,
                    play=self.sim.diff_state.play,
                )
            else:
                v_cur[:, :D, :6] = v_all
        else:
            r_pos = x_cur[eids, self.root_body_idx, :3]
            lever = x_cur[eids, :D, :3] - r_pos[:, None, :]
            w_exp = rv[:, None, 3:6].expand(-1, D, 3)
            v_lin = rv[:, None, :3] + torch.linalg.cross(w_exp, lever, dim=-1)
            v_all = torch.cat((v_lin, w_exp), dim=-1)
            if self.sim.is_differentiable:
                assert self.sim.diff_state is not None
                v_upd = v_cur.clone()
                v_upd[eids, :D, :6] = v_all
                self.sim.diff_state = self.sim.diff_state.__class__(
                    x=self.sim.diff_state.x,
                    v=v_upd,
                    act_state=self.sim.diff_state.act_state,
                    ten_tens=self.sim.diff_state.ten_tens,
                    rut=self.sim.diff_state.rut,
                    mem=self.sim.diff_state.mem,
                    spin=self.sim.diff_state.spin,
                    angle=self.sim.diff_state.angle,
                    play=self.sim.diff_state.play,
                )
            else:
                # Single contiguous slice update for SoA view
                v_cur[eids, :D, :6] = v_all

    def write_root_state_to_sim(
        self,
        root_state: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        quat_order: str = 'wxyz',
        root_only: bool = False,
    ) -> None:
        """Write 13D root state ``[pos(3), quat(4), lin_vel(3), ang_vel(3)]`` to simulation."""
        rs = torch.as_tensor(root_state, device=self.device, dtype=self.dtype)
        if rs.ndim == 1:
            rs = rs[None]
        self.write_root_pose_to_sim(rs[:, :7], env_ids=env_ids, quat_order=quat_order, root_only=root_only)
        self.write_root_velocity_to_sim(rs[:, 7:13], env_ids=env_ids, root_only=root_only)

    def write_joint_state_to_sim(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor | None = None,
        joint_ids: Sequence[int] | torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Write joint/actuator state and targets into solver buffers."""
        if self.num_joints == 0:
            return
        pos = torch.as_tensor(position, device=self.device, dtype=self.dtype)
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        cur_s = self.sim.act_state
        if self.sim.is_differentiable:
            assert self.sim.diff_state is not None
            s_upd = cur_s.clone()
            if eids is None and joint_ids is None:
                s_upd = pos if pos.ndim == 2 else pos[None].expand(self.num_envs, -1)
            elif eids is None:
                jidx = torch.as_tensor(joint_ids, device=self.device, dtype=torch.long)
                s_upd[:, jidx] = pos
            elif joint_ids is None:
                s_upd[eids, :] = pos
            else:
                jidx = torch.as_tensor(joint_ids, device=self.device, dtype=torch.long)
                s_upd[eids[:, None], jidx[None, :]] = pos
            self.sim.diff_state = self.sim.diff_state.__class__(
                x=self.sim.diff_state.x,
                v=self.sim.diff_state.v,
                act_state=s_upd,
                ten_tens=self.sim.diff_state.ten_tens,
                rut=self.sim.diff_state.rut,
                mem=self.sim.diff_state.mem,
                spin=self.sim.diff_state.spin,
                angle=self.sim.diff_state.angle,
                play=self.sim.diff_state.play,
            )
        else:
            if eids is None and joint_ids is None:
                cur_s.copy_(pos if pos.ndim == 2 else pos[None].expand(self.num_envs, -1))
            elif eids is None:
                cur_s[:, joint_ids] = pos
            elif joint_ids is None:
                cur_s[eids, :] = pos
            else:
                jidx = torch.as_tensor(joint_ids, device=self.device, dtype=torch.long)
                cur_s[eids[:, None], jidx[None, :]] = pos

        self.set_joint_position_target(pos, joint_ids=joint_ids, env_ids=env_ids)
        if velocity is not None:
            vel = torch.as_tensor(velocity, device=self.device, dtype=self.dtype)
            if eids is None and joint_ids is None:
                self.data._joint_vel.copy_(vel if vel.ndim == 2 else vel[None].expand(self.num_envs, -1))
            elif eids is None:
                self.data._joint_vel[:, joint_ids] = vel
            elif joint_ids is None:
                self.data._joint_vel[eids, :] = vel
            else:
                jidx = torch.as_tensor(joint_ids, device=self.device, dtype=torch.long)
                self.data._joint_vel[eids[:, None], jidx[None, :]] = vel
        self._prev_joint_pos = self.sim.act_state.clone()

    def write_data_to_sim(self) -> None:
        """Flush buffered actuator targets to the underlying physics solver."""
        if self.num_joints == 0 or self._pending_act_target is None:
            return
        if self.sim.is_differentiable:
            # Preserve autograd reference without detaching or in-place copy_
            self.sim._diff_act_target = self._pending_act_target
        else:
            self.sim.act_target.copy_(self._pending_act_target)

    def update(self, dt: float) -> None:
        """Refresh derived joint velocities and torque telemetry from solver state."""
        q_now = self.sim.act_state
        if self.num_joints == 0:
            return

        if dt > 0.0:
            qd_fd = (q_now - self._prev_joint_pos) / float(dt)
        else:
            qd_fd = torch.zeros_like(q_now)

        # Compute exact analytical relative twist velocity for joint actuators
        if self._jvel_act_ids.numel() > 0:
            qa = self.sim.x[:, self._jvel_ba, 3:7]
            ax_w = quat_rotate(qa, self._jvel_ax[None].expand(self.num_envs, -1, -1))
            v_lin_rel = self.sim.v[:, self._jvel_bb, :3] - self.sim.v[:, self._jvel_ba, :3]
            v_ang_rel = self.sim.v[:, self._jvel_bb, 3:6] - self.sim.v[:, self._jvel_ba, 3:6]
            pris_rate = (v_lin_rel * ax_w).sum(dim=-1)
            rev_rate = (v_ang_rel * ax_w).sum(dim=-1)
            exact_rate = torch.where(self._jvel_pris[None, :], pris_rate, rev_rate)
            if self.sim.is_differentiable:
                cols = [qd_fd[:, k] for k in range(self.num_joints)]
                for pos_i, aid in enumerate(self._jvel_act_ids.tolist()):
                    cols[aid] = exact_rate[:, pos_i]
                self.data._joint_vel = torch.stack(cols, dim=-1)
            else:
                qd_fd[:, self._jvel_act_ids] = exact_rate
                self.data._joint_vel = qd_fd
        else:
            self.data._joint_vel = qd_fd

        self._prev_joint_pos = q_now if self.sim.is_differentiable else q_now.clone()

        # Map joint torques & tendon tensions into per-actuator applied_torque
        j_torq = self.sim.joint_torques
        t_tens = self.sim.tendon_tensions
        cols_tau: list[torch.Tensor] = []
        zeros_b = torch.zeros((self.num_envs,), device=self.device, dtype=self.dtype)
        for aid in range(self.num_joints):
            if aid in self._act_to_joint and j_torq.shape[1] > self._act_to_joint[aid]:
                cols_tau.append(j_torq[:, self._act_to_joint[aid]])
            elif aid in self._act_to_tendons and t_tens.numel() > 0:
                tids = self._act_to_tendons[aid]
                cols_tau.append(t_tens[:, tids].sum(dim=-1))
            else:
                cols_tau.append(zeros_b)
        self.data._applied_torque = torch.stack(cols_tau, dim=-1) if cols_tau else zeros_b[:, None].expand(-1, 0)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Reset cached joint targets/velocities for ``env_ids`` (or all environments)."""
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            if self.num_joints > 0:
                self._pending_act_target = self.data.default_joint_pos.clone()
                self.data._joint_vel.zero_()
                self._prev_joint_pos = self.sim.act_state.clone()
                self.write_data_to_sim()
            return

        if eids.numel() == 0:
            return
        if self.num_joints > 0:
            if self._pending_act_target is None:
                self._pending_act_target = self.sim.act_target.clone()
            if self.sim.is_differentiable:
                mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
                mask[eids] = True
                self._pending_act_target = torch.where(
                    mask[:, None], self.data.default_joint_pos, self._pending_act_target
                )
                self.data._joint_vel = torch.where(
                    mask[:, None], torch.zeros_like(self.data._joint_vel), self.data._joint_vel
                )
                self._prev_joint_pos = torch.where(
                    mask[:, None], self.sim.act_state, self._prev_joint_pos
                )
            else:
                self._pending_act_target[eids] = self.data.default_joint_pos[eids]
                self.data._joint_vel[eids] = 0.0
                self._prev_joint_pos[eids] = self.sim.act_state[eids]
            self.write_data_to_sim()


# ---------------------------------------------------------------------------
# RigidObjectCfg / RigidObjectData / RigidObject
# ---------------------------------------------------------------------------
@configclass
class RigidObjectCfg(AssetBaseCfg):
    """Configuration for a rigid dynamic object inside the FlexGraph scene."""

    prim_path: str = '{ENV_REGEX_NS}/Object'
    body_name: str = 'grasp_object'
    radius_m: float | None = None
    mass_kg: float | None = None
    collision_mu: float = 0.90
    spawn_if_missing: bool = False


class RigidObjectData:
    """State container for a rigid body inside the simulation graph (``quat_w`` in ``wxyz``)."""

    def __init__(self, asset: 'RigidObject') -> None:
        self._asset = asset
        self._sim = asset.sim
        self._bid = asset.body_idx
        dev, dt = self._sim.device, self._sim.dtype
        B = self._sim.num_envs
        self._g_unit_w = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dt).expand(B, 3).contiguous()
        rest_r = self._sim.rest[:, self._bid, :]
        rest_lin = torch.tensor(asset.cfg.init_state.lin_vel, device=dev, dtype=dt)[None].expand(B, 3)
        rest_ang = torch.tensor(asset.cfg.init_state.ang_vel, device=dev, dtype=dt)[None].expand(B, 3)
        self.default_root_state = torch.cat(
            (rest_r[:, :3], quat_xyzw_to_wxyz(rest_r[:, 3:7]), rest_lin, rest_ang), dim=-1
        ).contiguous()

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._sim.x[:, self._bid, :3]

    @property
    def root_quat_xyzw(self) -> torch.Tensor:
        return self._sim.x[:, self._bid, 3:7]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return quat_xyzw_to_wxyz(self._sim.x[:, self._bid, 3:7])

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, self._bid, :3]

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        return self._sim.v[:, self._bid, 3:6]

    @property
    def root_lin_vel_b(self) -> torch.Tensor:
        return quat_rotate(quat_conj(self.root_quat_xyzw), self.root_lin_vel_w)

    @property
    def root_ang_vel_b(self) -> torch.Tensor:
        return quat_rotate(quat_conj(self.root_quat_xyzw), self.root_ang_vel_w)

    @property
    def projected_gravity_b(self) -> torch.Tensor:
        return quat_rotate(quat_conj(self.root_quat_xyzw), self._g_unit_w)

    @property
    def root_state_w(self) -> torch.Tensor:
        return torch.cat(
            (self.root_pos_w, self.root_quat_w, self.root_lin_vel_w, self.root_ang_vel_w), dim=-1
        )


class RigidObject:
    """IsaacLab-style ``RigidObject`` wrapping a single body inside the coupled ``RigidFlexGraph``."""

    def __init__(self, cfg: RigidObjectCfg, sim: Any, body_idx: int) -> None:
        self.cfg = cfg
        self.sim = sim
        self.body_idx = int(body_idx)
        self.device = sim.device
        self.dtype = sim.dtype
        self.num_envs = sim.num_envs
        self.body_names = [sim.graph.bodies[self.body_idx].name]
        self.data = RigidObjectData(self)

    def write_root_pose_to_sim(
        self,
        root_pose: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        quat_order: str = 'wxyz',
    ) -> None:
        rp = torch.as_tensor(root_pose, device=self.device, dtype=self.dtype)
        if rp.ndim == 1:
            rp = rp[None]
        pos_new = rp[:, :3]
        q_new = _normalize_quat_input(rp[:, 3:7], quat_order)
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if self.sim.is_differentiable:
            assert self.sim.diff_state is not None
            x_upd = self.sim.diff_state.x.clone()
            if eids is None:
                x_upd[:, self.body_idx, :3] = pos_new
                x_upd[:, self.body_idx, 3:7] = q_new
            else:
                x_upd[eids, self.body_idx, :3] = pos_new
                x_upd[eids, self.body_idx, 3:7] = q_new
            self.sim.diff_state = self.sim.diff_state.__class__(
                x=x_upd,
                v=self.sim.diff_state.v,
                act_state=self.sim.diff_state.act_state,
                ten_tens=self.sim.diff_state.ten_tens,
                rut=self.sim.diff_state.rut,
                mem=self.sim.diff_state.mem,
                spin=self.sim.diff_state.spin,
                angle=self.sim.diff_state.angle,
                play=self.sim.diff_state.play,
            )
            return

        if eids is None:
            self.sim.x[:, self.body_idx, :3] = pos_new
            self.sim.x[:, self.body_idx, 3:7] = q_new
        else:
            self.sim.x[eids, self.body_idx, :3] = pos_new
            self.sim.x[eids, self.body_idx, 3:7] = q_new

    def write_root_velocity_to_sim(
        self,
        root_velocity: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        rv = torch.as_tensor(root_velocity, device=self.device, dtype=self.dtype)
        if rv.ndim == 1:
            rv = rv[None]
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if self.sim.is_differentiable:
            assert self.sim.diff_state is not None
            v_upd = self.sim.diff_state.v.clone()
            if eids is None:
                v_upd[:, self.body_idx, :6] = rv
            else:
                v_upd[eids, self.body_idx, :6] = rv
            self.sim.diff_state = self.sim.diff_state.__class__(
                x=self.sim.diff_state.x,
                v=v_upd,
                act_state=self.sim.diff_state.act_state,
                ten_tens=self.sim.diff_state.ten_tens,
                rut=self.sim.diff_state.rut,
                mem=self.sim.diff_state.mem,
                spin=self.sim.diff_state.spin,
                angle=self.sim.diff_state.angle,
                play=self.sim.diff_state.play,
            )
            return

        if eids is None:
            self.sim.v[:, self.body_idx, :6] = rv
        else:
            self.sim.v[eids, self.body_idx, :6] = rv

    def write_root_state_to_sim(
        self,
        root_state: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        quat_order: str = 'wxyz',
    ) -> None:
        rs = torch.as_tensor(root_state, device=self.device, dtype=self.dtype)
        if rs.ndim == 1:
            rs = rs[None]
        self.write_root_pose_to_sim(rs[:, :7], env_ids=env_ids, quat_order=quat_order)
        self.write_root_velocity_to_sim(rs[:, 7:13], env_ids=env_ids)

    def write_data_to_sim(self) -> None:
        return None

    def update(self, dt: float) -> None:
        return None

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        return None


# ---------------------------------------------------------------------------
# DeformableObjectCfg / DeformableObjectData / DeformableObject
# ---------------------------------------------------------------------------
@configclass
class DeformableObjectCfg(AssetBaseCfg):
    """Configuration for continuum GPU solvers (FEM/cloth/MPM/DEM) or graph flexible beam nodes."""

    prim_path: str = '{ENV_REGEX_NS}/Deformable'
    solver_type: str = 'tet_fem'  # 'tet_fem' | 'cloth' | 'mpm_soil' | 'granular_dem' | 'beam_nodes'
    beam_indices: tuple[int, ...] | list[int] | None = None

    # Optional explicit geometry
    verts: torch.Tensor | None = None
    elements: torch.Tensor | None = None
    init_pos: torch.Tensor | None = None

    # Default procedural geometry dimensions
    box_divs: tuple[int, int, int] = (3, 3, 3)
    box_size: float | tuple[float, float, float] = (0.06, 0.06, 0.06)
    center: tuple[float, float, float] = (0.0, 0.0, 0.06)
    cloth_divs: tuple[int, int] = (8, 8)
    cloth_size: float | tuple[float, float] = (0.3, 0.3)
    granular_dims: tuple[int, int, int] = (6, 6, 6)
    particle_radius: float = 0.008

    # Material / solver parameters
    youngs_modulus: float = 5e4
    poisson_ratio: float = 0.35
    density: float = 1100.0
    substeps: int = 8
    pin_indices: Sequence[int] | torch.Tensor | None = None
    couple_with_robot: bool = True
    solver_kwargs: dict[str, Any] = {}


class DeformableObjectData:
    """Nodal state views for ``DeformableObject``."""

    def __init__(self, asset: 'DeformableObject') -> None:
        self._asset = asset
        self.default_nodal_pos_w: torch.Tensor = asset._rest_nodal_pos.clone()

    @property
    def nodal_pos_w(self) -> torch.Tensor:
        return self._asset._read_nodal_pos()

    @property
    def nodal_vel_w(self) -> torch.Tensor:
        return self._asset._read_nodal_vel()

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self.nodal_pos_w.mean(dim=1)

    @property
    def root_vel_w(self) -> torch.Tensor:
        return self.nodal_vel_w.mean(dim=1)


class DeformableObject:
    """Wraps either a ``flexgraph.continuum`` GPU solver or articulated flexible beam nodes."""

    def __init__(self, cfg: DeformableObjectCfg, sim: Any) -> None:
        self.cfg = cfg
        self.sim = sim
        self.device = sim.device
        self.dtype = sim.dtype
        self.num_envs = sim.num_envs
        self.solver_type = str(cfg.solver_type).lower().strip()
        self.continuum_solver: Any = None
        self._beam_node_ids: torch.Tensor | None = None

        if self.solver_type == 'beam_nodes':
            if sim.graph is None or sim.solver is None:
                raise RuntimeError("solver_type='beam_nodes' requires an initialized graph solver")
            P = sim.P
            # Map each beam to its global interior node indices matching GraphSchurSolver / FlexGraphGpuSolver
            cursor = P
            per_beam_nodes: list[list[int]] = []
            for bm in sim.graph.beams:
                n_e = int(bm.n_elem)
                n_int = n_e if bm.body_b < 0 else max(0, n_e - 1)
                per_beam_nodes.append(list(range(cursor, cursor + n_int)))
                cursor += n_int
            selected = list(range(len(sim.graph.beams))) if cfg.beam_indices is None else [int(i) for i in cfg.beam_indices]
            nids = [nid for bid in selected if 0 <= bid < len(per_beam_nodes) for nid in per_beam_nodes[bid]]
            self._beam_node_ids = torch.tensor(nids, device=self.device, dtype=torch.long)
            self._rest_nodal_pos = (
                sim.rest[:, self._beam_node_ids, :3].clone()
                if self._beam_node_ids.numel() > 0
                else torch.zeros((self.num_envs, 0, 3), device=self.device, dtype=self.dtype)
            )
            self.num_nodes = int(self._beam_node_ids.numel())
            self.data = DeformableObjectData(self)
            return

        from flexgraph.continuum import (
            ClothShellGpuSolver,
            GranularDemGpuSolver,
            MlsMpmSoilGpuSolver,
            SoftTetGpuSolver,
            make_cloth_grid,
            make_granular_column,
            make_tet_box,
        )

        extra = dict(cfg.solver_kwargs)
        off = torch.tensor(cfg.init_state.pos_offset, dtype=torch.float64)
        extra.setdefault('batch', self.num_envs)
        extra.setdefault('dt', sim.dt)
        extra.setdefault('substeps', int(cfg.substeps))
        extra.setdefault('device', self.device)
        extra.setdefault('dtype', self.dtype)

        if self.solver_type == 'tet_fem':
            if cfg.verts is not None and cfg.elements is not None:
                verts, tets = cfg.verts, cfg.elements
            else:
                verts, tets = make_tet_box(*cfg.box_divs, size=cfg.box_size, center=cfg.center, dtype=torch.float64)
            verts = verts.to(dtype=torch.float64) + off[None]
            extra.setdefault('youngs_modulus', float(cfg.youngs_modulus))
            extra.setdefault('poisson_ratio', float(cfg.poisson_ratio))
            extra.setdefault('density', float(cfg.density))
            self.continuum_solver = SoftTetGpuSolver(verts, tets, world=sim.world, **extra)
            if cfg.pin_indices is not None:
                pm = torch.zeros((self.continuum_solver.V,), device=self.device, dtype=torch.bool)
                pm[torch.as_tensor(cfg.pin_indices, device=self.device, dtype=torch.long)] = True
                self.continuum_solver.set_pins(pm)
            self._rest_nodal_pos = self.continuum_solver.rest_verts[None].expand(self.num_envs, -1, -1).clone()
        elif self.solver_type == 'cloth':
            if cfg.verts is not None and cfg.elements is not None:
                verts, tris = cfg.verts, cfg.elements
            else:
                verts, tris = make_cloth_grid(
                    *cfg.cloth_divs,
                    size=cfg.cloth_size,
                    z=float(cfg.center[2]),
                    center=(float(cfg.center[0]), float(cfg.center[1])),
                    dtype=torch.float64,
                )
            verts = verts.to(dtype=torch.float64) + off[None]
            self.continuum_solver = ClothShellGpuSolver(verts, tris, world=sim.world, **extra)
            if cfg.pin_indices is not None:
                pm = torch.zeros((self.continuum_solver.V,), device=self.device, dtype=torch.bool)
                pm[torch.as_tensor(cfg.pin_indices, device=self.device, dtype=torch.long)] = True
                self.continuum_solver.set_pins(pm)
            self._rest_nodal_pos = self.continuum_solver.rest_verts[None].expand(self.num_envs, -1, -1).clone()
        elif self.solver_type == 'granular_dem':
            if cfg.init_pos is not None:
                pts = cfg.init_pos
            else:
                pts = make_granular_column(
                    *cfg.granular_dims,
                    radius=float(cfg.particle_radius),
                    center=(float(cfg.center[0]), float(cfg.center[1])),
                    z_base=max(0.0, float(cfg.center[2]) - 0.5 * float(cfg.granular_dims[2]) * float(cfg.particle_radius) * 2.0),
                    dtype=torch.float32,
                )
            pts = pts.to(dtype=torch.float64) + off
            extra.setdefault('radii', float(cfg.particle_radius))
            extra.setdefault('density', float(cfg.density))
            self.continuum_solver = GranularDemGpuSolver(pts, world=sim.world, **extra)
            self._rest_nodal_pos = self.continuum_solver._init_pos.clone()
        elif self.solver_type == 'mpm_soil':
            if cfg.init_pos is not None:
                pts = cfg.init_pos
            else:
                pts = make_granular_column(
                    *cfg.granular_dims,
                    radius=float(cfg.particle_radius),
                    center=(float(cfg.center[0]), float(cfg.center[1])),
                    z_base=max(0.0, float(cfg.center[2]) - 0.5 * float(cfg.granular_dims[2]) * float(cfg.particle_radius) * 2.0),
                    dtype=torch.float32,
                )
            pts = pts.to(dtype=torch.float64) + off
            extra.setdefault('youngs_modulus', float(cfg.youngs_modulus))
            extra.setdefault('poisson_ratio', float(cfg.poisson_ratio))
            extra.setdefault('density', float(cfg.density))
            self.continuum_solver = MlsMpmSoilGpuSolver(pts, world=sim.world, **extra)
            self._rest_nodal_pos = self.continuum_solver._init_pos.clone()
        else:
            raise ValueError(
                f"Unknown DeformableObjectCfg.solver_type {self.solver_type!r}; expected one of "
                "('tet_fem', 'cloth', 'mpm_soil', 'granular_dem', 'beam_nodes')"
            )

        self.num_nodes = int(self._rest_nodal_pos.shape[1])
        self.data = DeformableObjectData(self)

    def _read_nodal_pos(self) -> torch.Tensor:
        if self.solver_type == 'beam_nodes':
            assert self._beam_node_ids is not None
            if self._beam_node_ids.numel() == 0:
                return torch.zeros((self.num_envs, 0, 3), device=self.device, dtype=self.dtype)
            return self.sim.x[:, self._beam_node_ids, :3]
        return self.continuum_solver.x

    def _read_nodal_vel(self) -> torch.Tensor:
        if self.solver_type == 'beam_nodes':
            assert self._beam_node_ids is not None
            if self._beam_node_ids.numel() == 0:
                return torch.zeros((self.num_envs, 0, 3), device=self.device, dtype=self.dtype)
            return self.sim.v[:, self._beam_node_ids, :3]
        return self.continuum_solver.v

    def write_nodal_state_to_sim(
        self,
        nodal_pos: torch.Tensor,
        nodal_vel: torch.Tensor | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        pos = torch.as_tensor(nodal_pos, device=self.device, dtype=self.dtype)
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if self.solver_type == 'beam_nodes':
            assert self._beam_node_ids is not None and self._beam_node_ids.numel() > 0
            if eids is None:
                self.sim.x[:, self._beam_node_ids, :3] = pos
                if nodal_vel is not None:
                    self.sim.v[:, self._beam_node_ids, :3] = torch.as_tensor(
                        nodal_vel, device=self.device, dtype=self.dtype
                    )
            else:
                self.sim.x[eids[:, None], self._beam_node_ids[None, :], :3] = pos
                if nodal_vel is not None:
                    self.sim.v[eids[:, None], self._beam_node_ids[None, :], :3] = torch.as_tensor(
                        nodal_vel, device=self.device, dtype=self.dtype
                    )
            return

        if eids is None:
            self.continuum_solver.x.copy_(pos if pos.ndim == 3 else pos[None].expand(self.num_envs, -1, -1))
            if nodal_vel is not None:
                v_t = torch.as_tensor(nodal_vel, device=self.device, dtype=self.dtype)
                self.continuum_solver.v.copy_(v_t if v_t.ndim == 3 else v_t[None].expand(self.num_envs, -1, -1))
        else:
            self.continuum_solver.x[eids] = pos
            if nodal_vel is not None:
                self.continuum_solver.v[eids] = torch.as_tensor(nodal_vel, device=self.device, dtype=self.dtype)

    def write_data_to_sim(self) -> None:
        return None

    def update(self, dt: float) -> None:
        return None

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if self.solver_type == 'beam_nodes':
            return
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            self.continuum_solver.reset()
        elif eids.numel() > 0:
            self.continuum_solver.x[eids] = self._rest_nodal_pos[eids]
            self.continuum_solver.v[eids] = 0.0
            if hasattr(self.continuum_solver, 'omega'):
                self.continuum_solver.omega[eids] = 0.0
            if hasattr(self.continuum_solver, 'C'):
                self.continuum_solver.C[eids] = 0.0
            if hasattr(self.continuum_solver, 'F'):
                eye9 = torch.eye(3, device=self.device, dtype=self.dtype).reshape(1, 1, 9)
                self.continuum_solver.F[eids] = eye9
