"""Unified Isaac-Lab-Parity Task Registry & Flagship GPU RL Benchmarks.

Provides a standard ``list_tasks()`` / ``get_task_spec()`` / ``get_task_cfg()`` / ``make_task()``
registry covering both existing FlexGraph showcase tasks and three Phase-7 flagship tasks built
on ``UnifiedGpuWorld`` (``condim=4`` torsional friction, ``GpuTriangleBVH``, ``GpuHeightScanner``):

* ``FlexGraph-Allegro-Cube-v0`` — 16-DoF Allegro Hand in-hand dynamic cube reorientation
* ``FlexGraph-Go2-RoughTerrain-v0`` — Unitree Go2 5-stage automatic multi-terrain curriculum
  (flat -> slopes -> rough boulders -> stairs -> narrow bridge) on pure ``GpuTriangleBVH``
* ``FlexGraph-Franka-Stack2-v0`` — Franka Panda tabletop 2-cube manipulation & stacking

All flagship environments implement BOTH the zero-sync ``FastGpuPPO`` protocol
(``step_inplace``, persistent ``obs_buf``/``critic_obs_buf``/``rew_buf``/``term_buf``/``trunc_buf``)
AND the standard vectorized ``step(actions) -> (obs_dict, rew, term, trunc, extras)`` API for
``GymnasiumVecEnvWrapper``, ``RslRlVecEnvWrapper``, and ``UnitreeRslRlCompatWrapper``.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import math
from typing import Any, Callable

import numpy as np
import torch

from flexgraph.assets_zoo.robots import load_zoo_robot
from flexgraph.collision.shapes import BoxShape
from flexgraph.engine import RigidObjectSpec, UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.featherstone import build_go2_rigid_quadruped_graph, compile_articulation_tree
from flexgraph.lab.fast_ppo import SymmetrySpec, build_go2_symmetry_spec
from flexgraph.math3d import quat_conj, quat_mul, quat_rotate
from flexgraph.sensors.bvh import GpuTriangleBVH
from flexgraph.sensors.raycaster import GpuHeightScanner

__all__ = [
    'AllegroInHandCubeCfg',
    'AllegroInHandCubeEnv',
    'FrankaStack2Cfg',
    'FrankaStack2Env',
    'Go2RoughTerrainCfg',
    'Go2RoughTerrainEnv',
    'RoughTerrainArenaCfg',
    'TASK_REGISTRY',
    'TaskSpec',
    'build_rough_terrain_arena_mesh',
    'get_task_cfg',
    'get_task_spec',
    'list_tasks',
    'make_task',
    'rough_terrain_height_at_xy_torch',
]

# ============================================================================
# Shared Quaternion / Math Helpers (xyzw convention)
# ============================================================================

def _quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)


def _quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return _quat_normalize(torch.stack((qx, qy, qz, qw), dim=-1))


def _quat_geodesic_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) geodesic angular distance in ``[0, pi]`` between unit xyzw quats."""
    q_err = quat_mul(q1, quat_conj(q2))
    v_norm = torch.linalg.vector_norm(q_err[:, :3], dim=-1).clamp(0.0, 1.0 - 1e-6)
    return 2.0 * torch.asin(v_norm)


# ============================================================================
# Task 1: Allegro Hand 16-DoF In-Hand Cube Reorientation (FlexGraph-Allegro-Cube-v0)
# ============================================================================

# Palm-up curled cradle pose verified zero-interpenetration on central palm pad (z_top = 0.132)
ALLEGRO_CRADLE_Q: tuple[float, ...] = (
    0.05, 0.85, 0.90, 0.70,   # index  (abd, mcp, pip, dip)
    0.00, 0.85, 0.90, 0.70,   # middle
   -0.05, 0.85, 0.90, 0.70,   # ring
    1.25, 0.70, 0.85, 0.70,   # thumb
)
_ALLEGRO_TIP_BODIES = ('link_3.0', 'link_7.0', 'link_11.0', 'link_15.0')
_ALLEGRO_TIP_LOCAL = (0.0, 0.0, 0.0267)
# Central palm support pad: x in [-0.004, +0.046], y in [-0.030, +0.030], z in [0.114, 0.132] (zero overlap w/ finger links!)
_ALLEGRO_PALM_PAD_POS = (0.021, 0.0, 0.123)
_ALLEGRO_PALM_PAD_HALF = (0.025, 0.030, 0.009)  # top surface z = 0.132
_ALLEGRO_CUBE_HALF = (0.035, 0.035, 0.035)      # 7.0 cm IsaacLab-standard Allegro cube (z in [0.132, 0.202])
_ALLEGRO_CUBE_REST = (0.012, 0.0, 0.168)        # bottom at z = 0.133 (1 mm above palm pad, dead center of 4 fingertips!)


@dataclass
class AllegroInHandCubeCfg:
    """Configuration for ``FlexGraph-Allegro-Cube-v0``."""

    num_envs: int = 256
    dt: float = 0.004
    decimation: int = 5
    episode_length_s: float = 8.0
    pgs_iters: int = 20
    condim: int = 4
    torsional_mu: float = 0.025
    warm_start_factor: float = 0.8
    split_impulse: bool = True
    cube_mass_kg: float = 0.095
    cube_mu: float = 1.2
    kp: float = 4.0
    kd: float = 0.15
    tau_max: float = 0.95
    action_scale: float = 0.55
    clip_actions: float = 1.0
    goal_tol_rad: float = 0.28
    goal_pitch_roll_max: float = 0.35
    randomize_reset: bool = True
    obs_noise: bool = True
    device: str = 'cuda'
    seed: int = 42


class AllegroInHandCubeEnv:
    """16-DoF Allegro Hand dynamic in-hand cube reorientation in ``UnifiedGpuWorld`` (``condim=4``)."""

    def __init__(self, cfg: AllegroInHandCubeCfg | None = None, **kwargs: Any) -> None:
        base_cfg = cfg if cfg is not None else AllegroInHandCubeCfg()
        if kwargs:
            valid = {k: v for k, v in kwargs.items() if hasattr(base_cfg, k)}
            base_cfg = replace(base_cfg, **valid)
        self.cfg = base_cfg

        if not (torch.cuda.is_available() and is_unified_engine_available()):
            raise RuntimeError('AllegroInHandCubeEnv requires CUDA GPU + UnifiedGpuWorld')

        self.num_envs = int(self.cfg.num_envs)
        self.dt = float(self.cfg.dt)
        self.decimation = int(self.cfg.decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(self.cfg.episode_length_s) / self.step_dt)))
        self.max_episode_length = self.max_episode_len
        self.action_scale = float(self.cfg.action_scale)
        self.clip_actions = float(self.cfg.clip_actions)
        self.goal_tol_rad = float(self.cfg.goal_tol_rad)
        self.randomize_reset = bool(self.cfg.randomize_reset)
        self.obs_noise = bool(self.cfg.obs_noise)
        self.device = torch.device(self.cfg.device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        torch.manual_seed(int(self.cfg.seed))

        # Palm-up Allegro Hand (rotate -90 deg around Y -> half-angle -pi/4 so local +X palm face points along +Z)
        bundle = load_zoo_robot('allegro_hand')
        graph = deepcopy(bundle.graph)
        s_y, c_y = math.sin(-0.25 * math.pi), math.cos(-0.25 * math.pi)
        graph.bodies[0].rest_pose_7d = (0.0, 0.0, 0.12, 0.0, s_y, 0.0, c_y)
        for j in graph.joints:
            j.kp = float(self.cfg.kp)
            j.kd = float(self.cfg.kd)
            j.tau_max = float(self.cfg.tau_max)
        self.graph = graph
        self.tree = compile_articulation_tree(self.graph)

        self.palm_pad_spec = RigidObjectSpec(
            shape=BoxShape(_ALLEGRO_PALM_PAD_HALF),
            fixed=True,
            pose=(*_ALLEGRO_PALM_PAD_POS, 0.0, 0.0, 0.0, 1.0),
            mu=0.85,
            condim=int(self.cfg.condim),
            torsional_mu=float(self.cfg.torsional_mu),
            name='palm_pad',
        )
        self.cube_spec = RigidObjectSpec(
            shape=BoxShape(_ALLEGRO_CUBE_HALF),
            mass=float(self.cfg.cube_mass_kg),
            pose=(*_ALLEGRO_CUBE_REST, 0.0, 0.0, 0.0, 1.0),
            mu=float(self.cfg.cube_mu),
            condim=int(self.cfg.condim),
            torsional_mu=float(self.cfg.torsional_mu),
            name='inhand_cube',
        )

        self.world: UnifiedGpuWorld = (
            WorldBuilder()
            .add_robot(self.graph, condim=int(self.cfg.condim), torsional_mu=float(self.cfg.torsional_mu))
            .add_rigid_object(self.palm_pad_spec)
            .add_rigid_object(self.cube_spec)
            .set_sdf_world(None)
            .build(
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=torch.float32,
                pgs_iters=int(self.cfg.pgs_iters),
                erp=0.25,
                condim=int(self.cfg.condim),
                torsional_mu=float(self.cfg.torsional_mu),
                warm_start_factor=float(self.cfg.warm_start_factor),
                split_impulse=bool(self.cfg.split_impulse),
                use_cuda_graph=False,
            )
        )

        self.tip_bids = tuple(self.world.body_index(n) for n in _ALLEGRO_TIP_BODIES)
        self.cube_oid = self.world.object_index('inhand_cube')

        self.action_dim = 16
        # Actor obs (81D): q_rel(16) + qd*0.2(16) + p_cube_rel(3) + q_cube(4) + q_goal(4)
        #                  + q_err(4) + v_cube(3) + w_cube*0.2(3) + tip_rel_cube(12) + last_act(16)
        self.obs_dim = 81
        # Critic priv (+12D): tip_f(4) + cube_f(3) + rot_err(1) + dist_xy(1) + in_cradle(1) + n_touch(1) + goals(1)
        self.critic_obs_dim = 93
        self.observation_space = (self.obs_dim,)
        self.action_space = (self.action_dim,)

        B, dev = self.num_envs, self.device
        self.q_cradle = torch.tensor(ALLEGRO_CRADLE_Q, device=dev, dtype=torch.float32)
        self._q_lo = torch.tensor(
            [float(self.tree.q_min[self.tree.body_of_act[a]]) for a in range(16)],
            device=dev,
            dtype=torch.float32,
        )
        self._q_hi = torch.tensor(
            [float(self.tree.q_max[self.tree.body_of_act[a]]) for a in range(16)],
            device=dev,
            dtype=torch.float32,
        )
        self._palm_center = torch.tensor(_ALLEGRO_CUBE_REST, device=dev, dtype=torch.float32)
        self._tip_local = torch.tensor(_ALLEGRO_TIP_LOCAL, device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._tip_bid_t = torch.tensor(list(self.tip_bids), device=dev, dtype=torch.long)

        self.goal_quat_buf = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        self.goal_quat_buf[:, 3] = 1.0
        self.prev_rot_err_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.rot_err_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.goals_reached_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.drop_count_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.last_action_buf = torch.zeros((B, 16), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, 16), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._act_target_buf = torch.zeros((B, 16), device=dev, dtype=torch.float32)

        self.obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.final_obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self._last_tips_touching = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.reset()

    @property
    def unwrapped(self) -> 'AllegroInHandCubeEnv':
        return self

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.episode_len_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.episode_len_buf = value

    def _tip_world_positions(self) -> torch.Tensor:
        """Return ``[B, 4, 3]`` world positions of all 4 fingertip pad centers."""
        pts = []
        for bid in self.tip_bids:
            p = self.world.x[:, bid, :3] + quat_rotate(self.world.x[:, bid, 3:7], self._tip_local)
            pts.append(p)
        return torch.stack(pts, dim=1)

    def _sample_goal_quats(self, mask: torch.Tensor, *, fixed_yaw: float | None = None) -> None:
        B, dev = self.num_envs, self.device
        if fixed_yaw is not None:
            r = torch.zeros((B,), device=dev)
            p = torch.zeros((B,), device=dev)
            y = torch.full((B,), float(fixed_yaw), device=dev)
        else:
            pr_max = float(self.cfg.goal_pitch_roll_max)
            # Sample a target yaw offset in [0.75, 2.6] rad (left or right) + mild pitch/roll
            cur_q = _quat_normalize(self.world.obj_x[:, self.cube_oid, 3:7])
            sign = torch.where(torch.rand((B,), device=dev) < 0.5, -1.0, 1.0)
            dyaw = sign * torch.empty((B,), device=dev).uniform_(0.75, 2.50)
            r = torch.empty((B,), device=dev).uniform_(-pr_max, pr_max)
            p = torch.empty((B,), device=dev).uniform_(-pr_max, pr_max)
            dq = _quat_from_euler_xyz(r, p, dyaw)
            cand = _quat_normalize(quat_mul(dq, cur_q))
            self.goal_quat_buf.copy_(torch.where(mask[:, None], cand, self.goal_quat_buf))
            return
        cand = _quat_from_euler_xyz(r, p, y)
        self.goal_quat_buf.copy_(torch.where(mask[:, None], cand, self.goal_quat_buf))

    def _apply_masked_reset(
        self,
        mask: torch.Tensor,
        *,
        randomize: bool,
        fixed_goal_yaw: float | None = None,
    ) -> None:
        B, dev = self.num_envs, self.device
        self.world.reset_envs(mask)

        q_new = self.q_cradle[None, :].expand(B, 16).clone()
        qd_new = torch.zeros((B, 16), device=dev, dtype=torch.float32)
        cube_pose = torch.zeros((B, 7), device=dev, dtype=torch.float32)
        cube_pose[:, :3] = self._palm_center[None, :]
        cube_pose[:, 6] = 1.0

        if randomize:
            q_new = (q_new + torch.empty((B, 16), device=dev).uniform_(-0.04, 0.04)).clamp(self._q_lo, self._q_hi)
            cube_pose[:, 0] += torch.empty((B,), device=dev).uniform_(-0.005, 0.005)
            cube_pose[:, 1] += torch.empty((B,), device=dev).uniform_(-0.005, 0.005)
            yaw0 = torch.empty((B,), device=dev).uniform_(-math.pi, math.pi)
            zero = torch.zeros((B,), device=dev)
            cube_pose[:, 3:7] = _quat_from_euler_xyz(zero, zero, yaw0)

        self.world.q.copy_(torch.where(mask[:, None], q_new, self.world.q))
        self.world.qd.copy_(torch.where(mask[:, None], qd_new, self.world.qd))
        self.world.act_target.copy_(torch.where(mask[:, None], q_new, self.world.act_target))
        self.world.obj_x[:, self.cube_oid, :].copy_(
            torch.where(mask[:, None], cube_pose, self.world.obj_x[:, self.cube_oid, :])
        )
        self.world.obj_v[:, self.cube_oid, :].masked_fill_(mask[:, None], 0.0)
        self.world.sync_fk()

        self._sample_goal_quats(mask, fixed_yaw=fixed_goal_yaw)
        q_c = _quat_normalize(self.world.obj_x[:, self.cube_oid, 3:7])
        err0 = _quat_geodesic_angle(self.goal_quat_buf, q_c)
        self.rot_err_buf.copy_(torch.where(mask, err0, self.rot_err_buf))
        self.prev_rot_err_buf.copy_(torch.where(mask, err0, self.prev_rot_err_buf))

        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)
        self.goals_reached_buf.masked_fill_(mask, 0)

    def _write_obs_inplace(self, *, add_noise: bool) -> None:
        q = self.world.q
        qd = self.world.qd
        p_cube = self.world.obj_x[:, self.cube_oid, :3]
        q_cube = _quat_normalize(self.world.obj_x[:, self.cube_oid, 3:7])
        v_cube = self.world.obj_v[:, self.cube_oid, :3]
        w_cube = self.world.obj_v[:, self.cube_oid, 3:6]

        q_err = quat_mul(self.goal_quat_buf, quat_conj(q_cube))
        # Canonicalize hemisphere qw >= 0 so policy sees smooth sign
        q_err = torch.where(q_err[:, 3:4] < 0.0, -q_err, q_err)
        p_cube_rel = p_cube - self._palm_center[None, :]
        tip_pts = self._tip_world_positions()  # [B, 4, 3]
        tip_rel = (tip_pts - p_cube[:, None, :]).reshape(self.num_envs, 12)

        clean_obs = torch.cat(
            (
                q - self.q_cradle[None, :],
                qd * 0.2,
                p_cube_rel * 10.0,
                q_cube,
                self.goal_quat_buf,
                q_err,
                v_cube * 2.0,
                w_cube * 0.2,
                tip_rel * 10.0,
                self.last_action_buf,
            ),
            dim=-1,
        )
        if add_noise and self.obs_noise:
            noise = torch.zeros_like(clean_obs)
            noise[:, 0:16].normal_(0.0, 0.008)
            noise[:, 16:32].normal_(0.0, 0.02)
            noise[:, 32:35].normal_(0.0, 0.015)
            actor_obs = clean_obs + noise
        else:
            actor_obs = clean_obs

        tip_f = torch.linalg.vector_norm(
            self.world.body_contact_forces.index_select(1, self._tip_bid_t), dim=-1
        )  # [B, 4]
        cube_f = self.world.obj_contact_forces[:, self.cube_oid, :]
        dist_xy = torch.linalg.vector_norm(p_cube_rel[:, :2], dim=-1)
        in_cradle = ((p_cube[:, 2] > 0.112) & (dist_xy < 0.06)).float()
        n_touch = (tip_f > 0.05).float().sum(dim=-1)
        self._last_tips_touching.copy_(n_touch)

        priv = torch.cat(
            (
                (tip_f * 0.5).clamp_max(5.0),
                (cube_f * 0.5).clamp(-5.0, 5.0),
                self.rot_err_buf[:, None],
                dist_xy[:, None] * 10.0,
                in_cradle[:, None],
                n_touch[:, None] * 0.25,
                self.goals_reached_buf.float()[:, None] * 0.2,
            ),
            dim=-1,
        )
        self.obs_buf.copy_(actor_obs)
        self.critic_obs_buf.copy_(torch.cat((clean_obs, priv), dim=-1))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        randomize_pose: bool | None = None,
        fixed_goal_yaw: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seed is not None:
            torch.manual_seed(int(seed))
        rand = self.randomize_reset if randomize_pose is None else bool(randomize_pose)
        all_true = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self._apply_masked_reset(all_true, randomize=rand, fixed_goal_yaw=fixed_goal_yaw)
        self.rew_buf.zero_()
        self.term_buf.zero_()
        self.trunc_buf.zero_()
        self.drop_count_buf.zero_()
        self._write_obs_inplace(add_noise=False)
        return self.obs_buf, self.critic_obs_buf

    def action_to_targets(self, actions: torch.Tensor) -> torch.Tensor:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        return (self.q_cradle[None, :] + self.action_scale * act).clamp(self._q_lo, self._q_hi)

    @torch.no_grad()
    def step_inplace(self, actions: torch.Tensor) -> None:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        self.prev_action_buf.copy_(self.last_action_buf)
        self.last_action_buf.copy_(act)
        self._act_target_buf.copy_(self.action_to_targets(act))

        self.prev_rot_err_buf.copy_(self.rot_err_buf)
        self.world.step(targets=self._act_target_buf, steps=self.decimation)

        q = self.world.q
        qd = self.world.qd
        p_cube = self.world.obj_x[:, self.cube_oid, :3]
        q_cube = _quat_normalize(self.world.obj_x[:, self.cube_oid, 3:7])
        v_cube = self.world.obj_v[:, self.cube_oid, :3]

        rot_err = _quat_geodesic_angle(self.goal_quat_buf, q_cube)
        self.rot_err_buf.copy_(rot_err)

        p_rel = p_cube - self._palm_center[None, :]
        dist_xy = torch.linalg.vector_norm(p_rel[:, :2], dim=-1)
        tip_pts = self._tip_world_positions()  # [B, 4, 3]
        tip_dist = torch.linalg.vector_norm(tip_pts - p_cube[:, None, :], dim=-1)  # [B, 4]
        tip_f = torch.linalg.vector_norm(
            self.world.body_contact_forces.index_select(1, self._tip_bid_t), dim=-1
        )

        # Dense orientation tracking + potential-based progress + cradle containment + active contact
        r_rot = 3.2 / (rot_err + 0.15)
        r_prog = 24.0 * (self.prev_rot_err_buf - rot_err).clamp(-0.40, 0.40)
        r_center = 3.2 * torch.exp(-dist_xy.square() / 0.0008) - 16.0 * (dist_xy - 0.020).clamp_min(0.0)
        r_tip_prox = 1.4 * torch.exp(-((tip_dist - 0.045).square() / 0.0008)).mean(dim=-1)
        r_contact = 0.5 * (tip_f > 0.05).float().sum(dim=-1).clamp_max(3.5)
        r_reg = (
            -0.020 * (self.last_action_buf - self.prev_action_buf).square().sum(dim=-1)
            - 0.005 * qd.square().sum(dim=-1)
            - 0.035 * (q - self.q_cradle[None, :]).square().sum(dim=-1)
            - 0.35 * v_cube.square().sum(dim=-1).clamp_max(2.0)
        )

        # Automatic goal resampling when cube reaches target orientation cleanly
        goal_hit = (rot_err < self.goal_tol_rad) & (dist_xy < 0.050) & (p_cube[:, 2] > 0.130)
        self.goals_reached_buf.add_(goal_hit.to(torch.int32))
        r_goal = torch.where(goal_hit, torch.full_like(r_rot, 7.0), torch.zeros_like(r_rot))

        all_fin = torch.isfinite(q).all(dim=-1) & torch.isfinite(p_cube).all(dim=-1)
        dropped = (p_cube[:, 2] < 0.115) | (dist_xy > 0.095) | (p_cube[:, 2] > 0.30)
        self.episode_len_buf.add_(1)
        terminated = self.world.failed_mask.bool() | (~all_fin) | dropped
        truncated = (~terminated) & (self.episode_len_buf >= self.max_episode_len)
        self.drop_count_buf.add_(dropped.to(torch.int32))

        r_alive = torch.where(terminated, torch.zeros_like(r_rot), torch.full_like(r_rot, 1.0))
        rew = self.step_dt * (r_rot + r_center + r_tip_prox + r_contact + r_reg + r_alive) + r_prog + r_goal
        rew = torch.where(terminated, rew - 25.0, rew)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(terminated)
        self.trunc_buf.copy_(truncated)

        # Write pre-reset observation into final_obs_buf for Gymnasium VectorEnv callers
        self._write_obs_inplace(add_noise=False)
        self.final_obs_buf.copy_(self.obs_buf)

        # Resample goals for envs that hit target without terminating
        resample_goal = goal_hit & (~terminated) & (~truncated)
        self._sample_goal_quats(resample_goal)
        new_err = _quat_geodesic_angle(self.goal_quat_buf, q_cube)
        self.rot_err_buf.copy_(torch.where(resample_goal, new_err, self.rot_err_buf))

        done = terminated | truncated
        self._apply_masked_reset(done, randomize=self.randomize_reset)
        self._write_obs_inplace(add_noise=True)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_inplace(actions)
        return (
            {'policy': self.obs_buf, 'critic': self.critic_obs_buf},
            self.rew_buf,
            self.term_buf,
            self.trunc_buf,
            {'final_obs_tensor': self.final_obs_buf, 'log': self.get_log_metrics()},
        )

    def get_log_metrics(self) -> dict[str, float]:
        return {
            'allegro/rot_err_rad': float(self.rot_err_buf.mean().item()),
            'allegro/goals_reached_mean': float(self.goals_reached_buf.float().mean().item()),
            'allegro/tips_touching_mean': float(self._last_tips_touching.mean().item()),
            'allegro/cube_z_mean': float(self.world.obj_x[:, self.cube_oid, 2].mean().item()),
        }

    def close(self) -> None:
        pass


# ============================================================================
# Task 2: Go2 5-Stage Automatic Rough-Terrain Curriculum (FlexGraph-Go2-RoughTerrain-v0)
# ============================================================================

_GO2_L_CALF = 0.213
_GO2_CALF_BODY_IDS = (3, 6, 9, 12)
_GO2_NONFOOT_BODY_IDS = (0, 1, 2, 4, 5, 7, 8, 10, 11)
TERRAIN_STAGE_NAMES: tuple[str, ...] = (
    'flat',
    'slopes',
    'rough_boulders',
    'stairs',
    'narrow_bridge',
)


@dataclass(frozen=True)
class RoughTerrainArenaCfg:
    """5-lane watertight pure-triangle-mesh curriculum arena (Levels 0..4)."""

    num_levels: int = 5
    lane_spacing_y: float = 6.0
    lane_width_y: float = 4.4
    x_min: float = -1.6
    approach_end_x: float = 0.6
    x_max: float = 12.6
    dx_res: float = 0.20
    dy_res: float = 0.20
    slope_amp_m: float = 0.22
    slope_period_m: float = 4.8
    rough_max_h_m: float = 0.062
    stair_rise_m: float = 0.072
    stair_run_m: float = 0.34
    stair_num_steps: int = 8
    stair_plateau_m: float = 2.0
    bridge_width_m: float = 0.72
    bridge_height_m: float = 0.24
    bridge_trench_z: float = -0.18
    bridge_ramp_m: float = 0.90


def _lane_height_np(x: np.ndarray, dy: np.ndarray, level: int, cfg: RoughTerrainArenaCfg) -> np.ndarray:
    """Exact heightfield function z(x, y - y_lane) for each curriculum level 0..4."""
    z = np.zeros_like(x, dtype=np.float64)
    s = np.maximum(x - cfg.approach_end_x, 0.0)
    ramp = np.clip(s / 0.8, 0.0, 1.0)

    if level == 0:
        # Level 0: Flat runway
        return z

    if level == 1:
        # Level 1: Smooth rolling slopes (~11 deg max grade)
        wave = cfg.slope_amp_m * np.sin(2.0 * math.pi * s / cfg.slope_period_m)
        return ramp * wave

    if level == 2:
        # Level 2: Deterministic rough stepped boulders / cobblestone blocks
        ix = np.floor(x / 0.40).astype(np.int64)
        iy = np.floor(dy / 0.40).astype(np.int64)
        h_hash = np.sin(ix * 12.9898 + iy * 78.233) * 43758.5453
        frac = h_hash - np.floor(h_hash)  # [0, 1)
        return ramp * (frac * cfg.rough_max_h_m)

    if level == 3:
        # Level 3: Ascending stairs -> top plateau -> descending stairs
        up_len = cfg.stair_num_steps * cfg.stair_run_m
        plat_end = up_len + cfg.stair_plateau_m
        dn_end = plat_end + up_len
        k_up = np.clip(np.floor(s / cfg.stair_run_m) + 1.0, 1.0, float(cfg.stair_num_steps))
        z_up = np.where(x < cfg.approach_end_x, 0.0, k_up * cfg.stair_rise_m)
        top_z = cfg.stair_num_steps * cfg.stair_rise_m
        k_dn = np.clip(np.floor((s - plat_end) / cfg.stair_run_m) + 1.0, 1.0, float(cfg.stair_num_steps))
        z_dn = np.maximum(top_z - k_dn * cfg.stair_rise_m, 0.0)
        z = np.where(
            s <= up_len,
            z_up,
            np.where(s <= plat_end, top_z, np.where(s <= dn_end, z_dn, 0.0)),
        )
        return z

    # Level 4: Narrow elevated balance bridge flanked by drop-off trenches
    in_bridge_x = s > 0.0
    ramp_up = np.clip(s / cfg.bridge_ramp_m, 0.0, 1.0)
    on_deck = np.abs(dy) <= (0.5 * cfg.bridge_width_m)
    z_deck = ramp_up * cfg.bridge_height_m
    z_trench = ramp_up * cfg.bridge_trench_z
    return np.where(in_bridge_x, np.where(on_deck, z_deck, z_trench), 0.0)


def rough_terrain_height_at_xy_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    level: torch.Tensor,
    cfg: RoughTerrainArenaCfg = RoughTerrainArenaCfg(),
) -> torch.Tensor:
    """Vectorized GPU height query (used ONLY for spawn placement & foot-clearance telemetry)."""
    y_lane = level.float() * float(cfg.lane_spacing_y)
    dy = y - y_lane
    s = (x - cfg.approach_end_x).clamp_min(0.0)
    ramp = (s / 0.8).clamp(0.0, 1.0)

    z0 = torch.zeros_like(x)
    z1 = ramp * (cfg.slope_amp_m * torch.sin((2.0 * math.pi / cfg.slope_period_m) * s))

    ix = torch.floor(x / 0.40)
    iy = torch.floor(dy / 0.40)
    hh = torch.sin(ix * 12.9898 + iy * 78.233) * 43758.5453
    z2 = ramp * ((hh - torch.floor(hh)) * cfg.rough_max_h_m)

    up_len = cfg.stair_num_steps * cfg.stair_run_m
    plat_end = up_len + cfg.stair_plateau_m
    dn_end = plat_end + up_len
    k_up = (torch.floor(s / cfg.stair_run_m) + 1.0).clamp(1.0, float(cfg.stair_num_steps))
    z_up = torch.where(x < cfg.approach_end_x, z0, k_up * cfg.stair_rise_m)
    top_z = float(cfg.stair_num_steps * cfg.stair_rise_m)
    k_dn = (torch.floor((s - plat_end) / cfg.stair_run_m) + 1.0).clamp(1.0, float(cfg.stair_num_steps))
    z_dn = (top_z - k_dn * cfg.stair_rise_m).clamp_min(0.0)
    z3 = torch.where(
        s <= up_len,
        z_up,
        torch.where(s <= plat_end, torch.full_like(x, top_z), torch.where(s <= dn_end, z_dn, z0)),
    )

    ramp_br = (s / cfg.bridge_ramp_m).clamp(0.0, 1.0)
    on_deck = dy.abs() <= (0.5 * cfg.bridge_width_m)
    z4 = torch.where(
        s > 0.0,
        torch.where(on_deck, ramp_br * cfg.bridge_height_m, ramp_br * cfg.bridge_trench_z),
        z0,
    )

    out = torch.where(level == 1, z1, z0)
    out = torch.where(level == 2, z2, out)
    out = torch.where(level == 3, z3, out)
    out = torch.where(level >= 4, z4, out)
    return out


def build_rough_terrain_arena_mesh(
    cfg: RoughTerrainArenaCfg = RoughTerrainArenaCfg(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ONE watertight 5-lane triangle mesh covering all 5 curriculum stages for ``GpuTriangleBVH``."""
    v_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    v_off = 0

    for lvl in range(cfg.num_levels):
        y_center = lvl * cfg.lane_spacing_y
        hy = 0.5 * cfg.lane_width_y

        if lvl == 4:
            # Fine lateral sampling around bridge edges for crisp vertical drop-offs
            hw = 0.5 * cfg.bridge_width_m
            dy_pts = np.array(
                [-hy, -1.3, -hw - 0.02, -hw, -0.18, 0.0, 0.18, hw, hw + 0.02, 1.3, hy],
                dtype=np.float64,
            )
            xs = np.linspace(cfg.x_min, cfg.x_max, int(round((cfg.x_max - cfg.x_min) / 0.25)) + 1)
        elif lvl == 3:
            # Align grid closely with stair treads
            xs = np.linspace(cfg.x_min, cfg.x_max, int(round((cfg.x_max - cfg.x_min) / 0.17)) + 1)
            dy_pts = np.linspace(-hy, hy, 9)
        elif lvl == 2:
            # Crisp 0.20 m resolution for boulder tiles
            xs = np.linspace(cfg.x_min, cfg.x_max, int(round((cfg.x_max - cfg.x_min) / cfg.dx_res)) + 1)
            dy_pts = np.linspace(-hy, hy, int(round(cfg.lane_width_y / cfg.dy_res)) + 1)
        elif lvl == 1:
            xs = np.linspace(cfg.x_min, cfg.x_max, int(round((cfg.x_max - cfg.x_min) / 0.22)) + 1)
            dy_pts = np.linspace(-hy, hy, 9)
        else:
            # Flat lane needs minimal triangles
            xs = np.linspace(cfg.x_min, cfg.x_max, 15)
            dy_pts = np.linspace(-hy, hy, 5)

        xx, dd = np.meshgrid(xs, dy_pts, indexing='ij')
        zz = _lane_height_np(xx, dd, lvl, cfg)
        yy = dd + y_center
        verts = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)

        nx, ny = xx.shape
        ii = np.arange(nx - 1, dtype=np.int32)[:, None]
        jj = np.arange(ny - 1, dtype=np.int32)[None, :]
        i00 = (ii * ny + jj).reshape(-1)
        i10 = ((ii + 1) * ny + jj).reshape(-1)
        i11 = ((ii + 1) * ny + (jj + 1)).reshape(-1)
        i01 = (ii * ny + (jj + 1)).reshape(-1)
        # CCW winding for +Z outward normal: (i00, i10, i11) and (i00, i11, i01)
        t1 = np.stack((i00, i10, i11), axis=-1)
        t2 = np.stack((i00, i11, i01), axis=-1)
        faces = np.concatenate((t1, t2), axis=0) + v_off

        v_parts.append(verts)
        f_parts.append(faces)
        v_off += int(verts.shape[0])

    all_v = torch.from_numpy(np.concatenate(v_parts, axis=0)).contiguous()
    all_f = torch.from_numpy(np.concatenate(f_parts, axis=0)).contiguous()
    return all_v, all_f


@dataclass
class Go2RoughTerrainCfg:
    """Configuration for ``FlexGraph-Go2-RoughTerrain-v0``."""

    num_envs: int = 512
    dt: float = 0.005
    decimation: int = 4
    episode_length_s: float = 12.0
    kp: float = 30.0
    kd: float = 0.8
    foot_mu: float = 1.0
    action_scale: float = 0.30
    clip_actions: float = 5.0
    pgs_iters: int = 10
    cmd_vx_range: tuple[float, float] = (0.50, 0.90)
    cmd_vy_range: tuple[float, float] = (-0.10, 0.10)
    cmd_wz_range: tuple[float, float] = (-0.20, 0.20)
    curriculum_enabled: bool = True
    start_level: int = 0
    promote_dist_m: float = 3.8
    demote_dist_m: float = 1.4
    obs_noise: bool = True
    randomize_spawn: bool = True
    device: str = 'cuda'
    seed: int = 42


class Go2RoughTerrainEnv:
    """Unitree Go2 5-stage automatic multi-terrain curriculum on pure ``GpuTriangleBVH`` + ``GpuHeightScanner``."""

    def __init__(
        self,
        cfg: Go2RoughTerrainCfg | None = None,
        *,
        arena_cfg: RoughTerrainArenaCfg | None = None,
        **kwargs: Any,
    ) -> None:
        base_cfg = cfg if cfg is not None else Go2RoughTerrainCfg()
        if kwargs:
            valid = {k: v for k, v in kwargs.items() if hasattr(base_cfg, k)}
            base_cfg = replace(base_cfg, **valid)
        self.cfg = base_cfg
        self.arena_cfg = arena_cfg if arena_cfg is not None else RoughTerrainArenaCfg()

        if not (torch.cuda.is_available() and is_unified_engine_available()):
            raise RuntimeError('Go2RoughTerrainEnv requires CUDA GPU + UnifiedGpuWorld')

        self.num_envs = int(self.cfg.num_envs)
        self.dt = float(self.cfg.dt)
        self.decimation = int(self.cfg.decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(self.cfg.episode_length_s) / self.step_dt)))
        self.max_episode_length = self.max_episode_len
        self.action_scale = float(self.cfg.action_scale)
        self.clip_actions = float(self.cfg.clip_actions)
        self.obs_noise = bool(self.cfg.obs_noise)
        self.randomize_spawn = bool(self.cfg.randomize_spawn)
        self.curriculum_enabled = bool(self.cfg.curriculum_enabled)
        self.device = torch.device(self.cfg.device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        torch.manual_seed(int(self.cfg.seed))

        # 1. Single static 5-lane pure-BVH arena (zero SDF!)
        self.verts, self.faces = build_rough_terrain_arena_mesh(self.arena_cfg)
        self.bvh = GpuTriangleBVH(self.verts, self.faces, device=self.device)

        # 2. Unitree Go2 in UnifiedGpuWorld (pure BVH contacts!)
        self.graph = build_go2_rigid_quadruped_graph(
            kp=float(self.cfg.kp), kd=float(self.cfg.kd), foot_mu=float(self.cfg.foot_mu)
        )
        self.tree = compile_articulation_tree(self.graph)
        self.world: UnifiedGpuWorld = (
            WorldBuilder()
            .add_robot(self.graph)
            .set_triangle_bvh(self.bvh, mu=float(self.cfg.foot_mu))
            .set_sdf_world(None)
            .build(
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=torch.float32,
                pgs_iters=int(self.cfg.pgs_iters),
                speculative_margin=0.004,
                env_mu=float(self.cfg.foot_mu),
                use_cuda_graph=False,
            )
        )

        # 3. Pure-BVH yaw-aligned 7x4 Height Scanner (28D)
        self.height_scan_grid = (7, 4)
        self.height_scanner = GpuHeightScanner(
            world=None,
            mesh=self.bvh,
            grid_shape=self.height_scan_grid,
            size=(0.84, 0.42),
            offset_pos=(0.14, 0.0, 0.0),
            ray_start_z=1.5,
            max_dist=3.5,
            dtype=torch.float32,
            device=self.device,
        )
        self.height_scan_dim = 28
        self.action_dim = 12
        self.obs_dim = 48 + self.height_scan_dim  # 76
        self.critic_obs_dim = self.obs_dim + 13   # 89
        self.observation_space = (self.obs_dim,)
        self.action_space = (self.action_dim,)

        B, dev = self.num_envs, self.device
        self.q_default = torch.tensor(self.tree.q_default, device=dev, dtype=torch.float32)
        self.q_default_j = self.q_default[7:19].contiguous()
        soft_min, soft_max = [], []
        for aid in range(12):
            tb = self.tree.body_of_act[aid]
            lo, hi = float(self.tree.q_min[tb]), float(self.tree.q_max[tb])
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * 0.90
            soft_min.append(mid - half)
            soft_max.append(mid + half)
        self._q_soft_min = torch.tensor(soft_min, device=dev, dtype=torch.float32)
        self._q_soft_max = torch.tensor(soft_max, device=dev, dtype=torch.float32)
        self._g_down = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._foot_off = torch.tensor([0.0, 0.0, -_GO2_L_CALF], device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._hip_idx = torch.tensor([0, 3, 6, 9], device=dev, dtype=torch.long)
        self._other_idx = torch.tensor([1, 2, 4, 5, 7, 8, 10, 11], device=dev, dtype=torch.long)
        self._nonfoot_idx = torch.tensor(list(_GO2_NONFOOT_BODY_IDS), device=dev, dtype=torch.long)

        # Curriculum state (per-env level in 0..4, zero host sync!)
        self.terrain_level = torch.full(
            (B,), max(0, min(self.arena_cfg.num_levels - 1, int(self.cfg.start_level))), device=dev, dtype=torch.int32
        )
        self.spawn_x_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.max_level_reached_buf = self.terrain_level.clone()
        self.total_episodes_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.survived_episodes_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.promotions_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.demotions_buf = torch.zeros((B,), device=dev, dtype=torch.int32)

        self.last_action_buf = torch.zeros((B, 12), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, 12), device=dev, dtype=torch.float32)
        self.commands_buf = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        self.air_time_buf = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        self.contact_time_buf = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.prev_x_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self._act_target_buf = torch.zeros((B, 12), device=dev, dtype=torch.float32)

        self.obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.final_obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self.cos_max_tilt = math.cos(math.radians(65.0))
        self.reset()

    @property
    def unwrapped(self) -> 'Go2RoughTerrainEnv':
        return self

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.episode_len_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.episode_len_buf = value

    def symmetry_spec(self) -> SymmetrySpec:
        extra_perm = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12]
        extra_sign = [1.0] * 13
        return build_go2_symmetry_spec(
            obs_dim=self.obs_dim,
            critic_obs_dim=self.critic_obs_dim,
            height_scan_shape=self.height_scan_grid,
            leg_swap=(1, 0, 3, 2),
            hip_mirror_sign=-1.0,
            thigh_mirror_sign=1.0,
            calf_mirror_sign=1.0,
            extra_critic_perm=extra_perm,
            extra_critic_sign=extra_sign,
            device=self.device,
        )

    def set_terrain_levels(self, levels: int | torch.Tensor) -> None:
        if isinstance(levels, int):
            self.terrain_level.fill_(max(0, min(self.arena_cfg.num_levels - 1, levels)))
        else:
            self.terrain_level.copy_(levels.to(device=self.device, dtype=torch.int32).clamp(0, self.arena_cfg.num_levels - 1))

    def set_commands(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        self.commands_buf[:, 0].fill_(float(vx))
        self.commands_buf[:, 1].fill_(float(vy))
        self.commands_buf[:, 2].fill_(float(wz))
        self._write_obs_inplace(add_noise=False)

    def _sample_commands(self, mask: torch.Tensor) -> None:
        B, dev = self.num_envs, self.device
        vx = torch.empty((B,), device=dev).uniform_(self.cfg.cmd_vx_range[0], self.cfg.cmd_vx_range[1])
        vy = torch.empty((B,), device=dev).uniform_(self.cfg.cmd_vy_range[0], self.cfg.cmd_vy_range[1])
        wz = torch.empty((B,), device=dev).uniform_(self.cfg.cmd_wz_range[0], self.cfg.cmd_wz_range[1])
        # On narrow bridge (level 4), command straight forward to stay centered on deck
        is_bridge = self.terrain_level >= 4
        vy = torch.where(is_bridge, torch.zeros_like(vy), vy)
        wz = torch.where(is_bridge, torch.zeros_like(wz), wz)
        new_cmd = torch.stack((vx, vy, wz), dim=-1)
        self.commands_buf.copy_(torch.where(mask[:, None], new_cmd, self.commands_buf))

    def _apply_masked_reset(self, mask: torch.Tensor, *, randomize: bool) -> None:
        B, dev = self.num_envs, self.device
        self.world.reset_envs(mask)

        q_new = self.q_default[None, :].expand(B, 19).clone()
        qd_new = torch.zeros((B, 18), device=dev, dtype=torch.float32)
        y_lane = self.terrain_level.float() * float(self.arena_cfg.lane_spacing_y)

        if randomize:
            # Spawn along approach or early section of assigned terrain lane
            x0_app = torch.empty((B,), device=dev).uniform_(-0.35, 0.35)
            x0_mid = torch.empty((B,), device=dev).uniform_(0.60, 4.20)
            u_zone = torch.rand((B,), device=dev)
            is_bridge = self.terrain_level >= 4
            # Bridge always starts on approach/ramp so Go2 aligns cleanly onto the 0.72 m deck
            x0 = torch.where(is_bridge | (u_zone < 0.45), x0_app, x0_mid)
            dy_wide = torch.empty((B,), device=dev).uniform_(-0.55, 0.55)
            dy_br = torch.empty((B,), device=dev).uniform_(-0.08, 0.08)
            y0 = y_lane + torch.where(is_bridge, dy_br, dy_wide)

            z_u = rough_terrain_height_at_xy_torch(x0, y0, self.terrain_level, self.arena_cfg)
            z_f = rough_terrain_height_at_xy_torch(x0 + 0.22, y0, self.terrain_level, self.arena_cfg)
            z_r = rough_terrain_height_at_xy_torch(x0 - 0.22, y0, self.terrain_level, self.arena_cfg)
            z0 = torch.maximum(torch.maximum(z_u, z_f), z_r) + float(self.q_default[2].item()) + 0.015

            yaw = torch.where(
                is_bridge,
                torch.empty((B,), device=dev).uniform_(-0.05, 0.05),
                torch.empty((B,), device=dev).uniform_(-0.12, 0.12),
            )
            q_new[:, 0] = x0
            q_new[:, 1] = y0
            q_new[:, 2] = z0
            q_new[:, 3] = 0.0
            q_new[:, 4] = 0.0
            q_new[:, 5] = torch.sin(0.5 * yaw)
            q_new[:, 6] = torch.cos(0.5 * yaw)
            q_new[:, 7:19] = self.q_default_j[None, :] + torch.empty((B, 12), device=dev).uniform_(-0.05, 0.05)
            qd_new[:, 3:6] = torch.empty((B, 3), device=dev).uniform_(-0.04, 0.04)
        else:
            x0 = torch.zeros((B,), device=dev)
            y0 = y_lane
            z_u = rough_terrain_height_at_xy_torch(x0, y0, self.terrain_level, self.arena_cfg)
            q_new[:, 0] = x0
            q_new[:, 1] = y0
            q_new[:, 2] = z_u + float(self.q_default[2].item()) + 0.005

        self.world.q.copy_(torch.where(mask[:, None], q_new, self.world.q))
        self.world.qd.copy_(torch.where(mask[:, None], qd_new, self.world.qd))
        self.world.act_target.copy_(torch.where(mask[:, None], self.q_default_j[None, :], self.world.act_target))
        self.world.sync_fk()

        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.air_time_buf.masked_fill_(mask[:, None], 0.0)
        self.contact_time_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)
        self.spawn_x_buf.copy_(torch.where(mask, self.world.q[:, 0], self.spawn_x_buf))
        self.prev_x_buf.copy_(torch.where(mask, self.world.q[:, 0], self.prev_x_buf))
        self._sample_commands(mask)

    def _scan_bvh_heights(self) -> tuple[torch.Tensor, torch.Tensor]:
        base_pose = self.world.q[:, 0:7].contiguous()
        scan = self.height_scanner.sense(base_pose)
        base_z = base_pose[:, 2]
        fallback_h = base_z[:, None, None] - 0.35
        heights = torch.where(scan.hit_mask, scan.heights, fallback_h)
        rel_h = (heights - base_z[:, None, None]).clamp(-0.9, 0.9)
        h_under = heights[:, 2, 1:3].mean(dim=-1)
        return rel_h.reshape(self.num_envs, self.height_scan_dim), h_under

    def _write_obs_inplace(
        self,
        *,
        add_noise: bool,
        rel_scan: torch.Tensor | None = None,
        h_under: torch.Tensor | None = None,
    ) -> None:
        q = self.world.q
        qd = self.world.qd
        qb = _quat_normalize(q[:, 3:7])
        wb = qd[:, 0:3]
        vb = qd[:, 3:6]
        g_b = quat_rotate(quat_conj(qb), self._g_down)
        q_rel = q[:, 7:19] - self.q_default_j[None, :]
        qdj = qd[:, 6:18]

        if rel_scan is None or h_under is None:
            rel_scan, h_under = self._scan_bvh_heights()
        z_rel = (q[:, 2] - h_under).clamp(-0.5, 1.5)

        cmd_scaled = torch.stack(
            (self.commands_buf[:, 0] * 2.0, self.commands_buf[:, 1] * 2.0, self.commands_buf[:, 2] * 0.25),
            dim=-1,
        )
        clean_proprio = torch.cat(
            (vb * 2.0, wb * 0.25, g_b, cmd_scaled, q_rel, qdj * 0.05, self.last_action_buf),
            dim=-1,
        )
        if add_noise and self.obs_noise:
            noise = torch.zeros_like(clean_proprio)
            noise[:, 0:3].normal_(0.0, 0.05 * 2.0)
            noise[:, 3:6].normal_(0.0, 0.05 * 0.25)
            noise[:, 6:9].normal_(0.0, 0.02)
            noise[:, 12:24].normal_(0.0, 0.01)
            noise[:, 24:36].normal_(0.0, 0.10 * 0.05)
            noisy_scan = rel_scan + torch.randn_like(rel_scan) * 0.008
            actor_obs = torch.cat((clean_proprio + noise, noisy_scan), dim=-1)
        else:
            actor_obs = torch.cat((clean_proprio, rel_scan), dim=-1)

        foot_fmag = torch.linalg.vector_norm(self.world.foot_contact_forces, dim=-1)
        in_c = (foot_fmag > 1.0).float()
        priv = torch.cat(
            (in_c, self.air_time_buf, (foot_fmag * 0.01).clamp_max(5.0), z_rel[:, None]),
            dim=-1,
        )
        self.obs_buf.copy_(actor_obs)
        self.critic_obs_buf.copy_(torch.cat((clean_proprio, rel_scan, priv), dim=-1))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        randomize_pose: bool | None = None,
        reset_levels: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seed is not None:
            torch.manual_seed(int(seed))
        if reset_levels:
            self.set_terrain_levels(int(self.cfg.start_level))
            self.max_level_reached_buf.copy_(self.terrain_level)
        rand = self.randomize_spawn if randomize_pose is None else bool(randomize_pose)
        all_true = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self._apply_masked_reset(all_true, randomize=rand)
        self.rew_buf.zero_()
        self.term_buf.zero_()
        self.trunc_buf.zero_()
        self._write_obs_inplace(add_noise=False)
        return self.obs_buf, self.critic_obs_buf

    @torch.no_grad()
    def step_inplace(self, actions: torch.Tensor) -> None:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        self.prev_action_buf.copy_(self.last_action_buf)
        self.last_action_buf.copy_(act)
        self._act_target_buf.copy_(self.q_default_j[None, :] + self.action_scale * act)
        self.prev_x_buf.copy_(self.world.q[:, 0])

        self.world.step(targets=self._act_target_buf, steps=self.decimation)

        q = self.world.q
        qd = self.world.qd
        x_w = self.world.x
        v_w = self.world.v
        tau = self.world.joint_torque
        foot_f = self.world.foot_contact_forces
        body_f = self.world.body_contact_forces

        qb = _quat_normalize(q[:, 3:7])
        wb = qd[:, 0:3]
        vb = qd[:, 3:6]
        qj = q[:, 7:19]
        g_b = quat_rotate(quat_conj(qb), self._g_down)

        rel_scan, h_under = self._scan_bvh_heights()
        z_rel = q[:, 2] - h_under

        foot_fmag = torch.linalg.vector_norm(foot_f, dim=-1)
        in_c = foot_fmag > 1.0
        first_c = in_c & (self.contact_time_buf == 0.0) & (self.air_time_buf > 0.0)
        cmd_spd = torch.linalg.vector_norm(self.commands_buf[:, :2], dim=-1) + 0.5 * self.commands_buf[:, 2].abs()
        is_moving = (cmd_spd > 0.1).float()
        rew_air = (((self.air_time_buf.clamp_max(0.30) - 0.10) * first_c.float()).sum(dim=-1)) * is_moving

        self.contact_time_buf.copy_(torch.where(in_c, self.contact_time_buf + self.step_dt, torch.zeros_like(self.contact_time_buf)))
        self.air_time_buf.copy_(torch.where(in_c, torch.zeros_like(self.air_time_buf), self.air_time_buf + self.step_dt))

        slip_sq = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        clear_rew = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        undesired = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        for fi, cid in enumerate(_GO2_CALF_BODY_IDS):
            qc = x_w[:, cid, 3:7]
            pc = x_w[:, cid, 0:3]
            arm_w = quat_rotate(qc, self._foot_off)
            p_foot = pc + arm_w
            v_foot = v_w[:, cid, 0:3] + torch.linalg.cross(v_w[:, cid, 3:6], arm_w, dim=-1)
            slip_sq = slip_sq + torch.where(
                in_c[:, fi], v_foot[:, 0].square() + v_foot[:, 1].square(), torch.zeros_like(slip_sq)
            )
            f_ground = rough_terrain_height_at_xy_torch(p_foot[:, 0], p_foot[:, 1], self.terrain_level, self.arena_cfg)
            f_clr = (p_foot[:, 2] - f_ground - 0.022).clamp(0.0, 0.12)
            clear_rew = clear_rew + torch.where(~in_c[:, fi], f_clr, torch.zeros_like(f_clr))
            shin_f = body_f[:, cid, :] - foot_f[:, fi, :]
            undesired = undesired + (shin_f.square().sum(dim=-1) > 1.0).float()

        nf_f = body_f.index_select(1, self._nonfoot_idx)
        undesired = undesired + (nf_f.square().sum(dim=-1) > 1.0).float().sum(dim=-1)

        c0, c1, c2, c3 = in_c[:, 0], in_c[:, 1], in_c[:, 2], in_c[:, 3]
        diag_trot = (c0 & c3 & (~c1) & (~c2)) | (c1 & c2 & (~c0) & (~c3))
        para_bound = (c0 == c1) & (c2 == c3) & (c0 != c2)
        all_air = (~c0) & (~c1) & (~c2) & (~c3)
        trot_sig = torch.where(
            diag_trot,
            torch.ones_like(slip_sq),
            torch.where(para_bound, torch.full_like(slip_sq, -0.7), torch.where(all_air, torch.full_like(slip_sq, -0.5), torch.zeros_like(slip_sq))),
        )

        # Gentle centering cue on narrow bridge (level 4)
        y_lane = self.terrain_level.float() * float(self.arena_cfg.lane_spacing_y)
        dy_lane = q[:, 1] - y_lane
        is_bridge = (self.terrain_level >= 4) & (q[:, 0] > self.arena_cfg.approach_end_x)
        r_bridge_center = torch.where(is_bridge, -2.5 * dy_lane.square(), torch.zeros_like(dy_lane))

        dv_xy = (vb[:, :2] - self.commands_buf[:, :2]).square().sum(dim=-1)
        dw_z = (wb[:, 2] - self.commands_buf[:, 2]).square()
        r_lin_xy = 4.50 * torch.exp(-dv_xy / 0.30)
        r_ang_z = 1.40 * torch.exp(-dw_z / 0.25)
        dx_rate = ((q[:, 0] - self.prev_x_buf) / self.step_dt).clamp(-0.4, 1.1)
        r_prog = 1.25 * dx_rate
        r_height = -11.0 * (z_rel - 0.335).square()
        r_orient = -3.0 * g_b[:, 1].square() - 0.90 * g_b[:, 0].square()
        r_lin_z = -0.35 * vb[:, 2].square()
        r_ang_xy = -0.05 * wb[:, :2].square().sum(dim=-1)
        r_clear = 2.00 * clear_rew * is_moving
        r_trot = 0.65 * is_moving * trot_sig

        lim_pen = (
            (self._q_soft_min[None, :] - qj).clamp_min(0.0).square()
            + (qj - self._q_soft_max[None, :]).clamp_min(0.0).square()
        ).sum(dim=-1)
        dq = qj - self.q_default_j[None, :]
        r_reg = (
            -2.0 * lim_pen
            - 1.0e-4 * tau.square().sum(dim=-1)
            - 0.015 * (self.last_action_buf - self.prev_action_buf).square().sum(dim=-1)
            - 1.50 * undesired
            - 0.20 * slip_sq
            - 0.30 * dq.index_select(1, self._hip_idx).square().sum(dim=-1)
            - 0.015 * dq.index_select(1, self._other_idx).square().sum(dim=-1)
        )

        all_fin = (
            torch.isfinite(q).all(dim=-1)
            & torch.isfinite(qd).all(dim=-1)
            & torch.isfinite(tau).all(dim=-1)
        )
        self.episode_len_buf.add_(1)
        fell_off_bridge = is_bridge & (
            (dy_lane.abs() > 0.5 * self.arena_cfg.bridge_width_m + 0.16)
            | (q[:, 2] < 0.05)
        )
        terminated = (
            self.world.failed_mask.bool()
            | (~all_fin)
            | (g_b[:, 2] > -self.cos_max_tilt)
            | (z_rel < 0.13)
            | (dy_lane.abs() > 0.5 * self.arena_cfg.lane_width_y - 0.25)
            | (q[:, 0] < self.arena_cfg.x_min + 0.15)
            | fell_off_bridge
        )
        reached_end = q[:, 0] > (self.arena_cfg.x_max - 0.6)
        truncated = (~terminated) & ((self.episode_len_buf >= self.max_episode_len) | reached_end)
        r_alive = torch.where(terminated, torch.zeros_like(r_lin_xy), torch.full_like(r_lin_xy, 0.20))

        rew = self.step_dt * (
            r_lin_xy + r_ang_z + r_prog + r_height + r_orient + r_lin_z + r_ang_xy
            + r_clear + r_trot + r_bridge_center + r_reg + r_alive
        ) + 0.50 * rew_air
        rew = torch.where(terminated, rew - 2.5, rew)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(terminated)
        self.trunc_buf.copy_(truncated)

        # Save terminal obs prior to reset
        self._write_obs_inplace(add_noise=False, rel_scan=rel_scan, h_under=h_under)
        self.final_obs_buf.copy_(self.obs_buf)

        # Automatic branch-free per-env curriculum promotion / demotion on episode end
        done = terminated | truncated
        dist_traveled = q[:, 0] - self.spawn_x_buf
        self.total_episodes_buf.add_(done.to(torch.int32))
        self.survived_episodes_buf.add_((done & (~terminated)).to(torch.int32))
        if self.curriculum_enabled:
            promote = done & (~terminated) & ((dist_traveled >= float(self.cfg.promote_dist_m)) | reached_end)
            demote = done & terminated & (dist_traveled < float(self.cfg.demote_dist_m))
            new_lvl = self.terrain_level + promote.to(torch.int32) - demote.to(torch.int32)
            new_lvl = new_lvl.clamp(0, self.arena_cfg.num_levels - 1)
            self.promotions_buf.add_((new_lvl > self.terrain_level).to(torch.int32))
            self.demotions_buf.add_((new_lvl < self.terrain_level).to(torch.int32))
            self.terrain_level.copy_(new_lvl)
            self.max_level_reached_buf.copy_(torch.maximum(self.max_level_reached_buf, self.terrain_level))

        self._apply_masked_reset(done, randomize=self.randomize_spawn)
        self._write_obs_inplace(add_noise=True)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_inplace(actions)
        return (
            {'policy': self.obs_buf, 'critic': self.critic_obs_buf},
            self.rew_buf,
            self.term_buf,
            self.trunc_buf,
            {'final_obs_tensor': self.final_obs_buf, 'log': self.get_log_metrics()},
        )

    def get_log_metrics(self) -> dict[str, float]:
        tot_ep = float(self.total_episodes_buf.sum().item())
        surv_ep = float(self.survived_episodes_buf.sum().item())
        return {
            'terrain/mean_level': float(self.terrain_level.float().mean().item()),
            'terrain/max_level': float(self.terrain_level.max().item()),
            'terrain/max_level_ever': float(self.max_level_reached_buf.max().item()),
            'terrain/promotions': float(self.promotions_buf.sum().item()),
            'terrain/demotions': float(self.demotions_buf.sum().item()),
            'terrain/survival_rate': surv_ep / max(tot_ep, 1.0),
        }

    def close(self) -> None:
        pass


# ============================================================================
# Task 3: Franka Panda Tabletop 2-Cube Stacking (FlexGraph-Franka-Stack2-v0)
# ============================================================================

_STACK_TABLE_HALF = (0.35, 0.35, 0.02)
_STACK_TABLE_POS = (0.36, 0.0, 0.440)  # top surface z = 0.460
_STACK_CUBE_HALF = (0.018, 0.018, 0.018)
_STACK_CUBE_REST_Z = _STACK_TABLE_POS[2] + _STACK_TABLE_HALF[2] + _STACK_CUBE_HALF[2]  # 0.478
_STACK_PAD_LOCAL = (0.0, 0.0, 0.0258)
_STACK_FRANKA_READY_Q = (0.0, -0.88, 0.0, -2.26, 0.0, 1.38, 0.785398163397, 0.04, 0.04)


@dataclass
class FrankaStack2Cfg:
    """Configuration for ``FlexGraph-Franka-Stack2-v0``."""

    num_envs: int = 128
    dt: float = 0.002
    decimation: int = 10
    episode_length_s: float = 4.0
    pgs_iters: int = 32
    condim: int = 4
    torsional_mu: float = 0.02
    warm_start_factor: float = 0.8
    split_impulse: bool = True
    cube_mass_kg: float = 0.16
    cube_mu: float = 1.2
    arm_scale: float = 0.45
    clip_actions: float = 1.0
    randomize_cubes: bool = True
    obs_noise: bool = True
    device: str = 'cuda'
    seed: int = 42


class FrankaStack2Env:
    """Franka Panda tabletop 2-cube manipulation & stacking env in ``UnifiedGpuWorld`` (``condim=4``)."""

    def __init__(self, cfg: FrankaStack2Cfg | None = None, **kwargs: Any) -> None:
        base_cfg = cfg if cfg is not None else FrankaStack2Cfg()
        if kwargs:
            valid = {k: v for k, v in kwargs.items() if hasattr(base_cfg, k)}
            base_cfg = replace(base_cfg, **valid)
        self.cfg = base_cfg

        if not (torch.cuda.is_available() and is_unified_engine_available()):
            raise RuntimeError('FrankaStack2Env requires CUDA GPU + UnifiedGpuWorld')

        self.num_envs = int(self.cfg.num_envs)
        self.dt = float(self.cfg.dt)
        self.decimation = int(self.cfg.decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(self.cfg.episode_length_s) / self.step_dt)))
        self.max_episode_length = self.max_episode_len
        self.arm_scale = float(self.cfg.arm_scale)
        self.clip_actions = float(self.cfg.clip_actions)
        self.randomize_cubes = bool(self.cfg.randomize_cubes)
        self.obs_noise = bool(self.cfg.obs_noise)
        self.device = torch.device(self.cfg.device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        torch.manual_seed(int(self.cfg.seed))

        self.bundle = load_zoo_robot('franka_panda')
        self.graph = self.bundle.graph
        self.tree = compile_articulation_tree(self.graph)

        self.table_spec = RigidObjectSpec(
            shape=BoxShape(_STACK_TABLE_HALF),
            fixed=True,
            pose=(*_STACK_TABLE_POS, 0.0, 0.0, 0.0, 1.0),
            mu=0.85,
            condim=int(self.cfg.condim),
            torsional_mu=float(self.cfg.torsional_mu),
            name='table',
        )
        self.cube_a_spec = RigidObjectSpec(
            shape=BoxShape(_STACK_CUBE_HALF),
            mass=float(self.cfg.cube_mass_kg),
            pose=(0.33, -0.055, _STACK_CUBE_REST_Z, 0.0, 0.0, 0.0, 1.0),
            mu=float(self.cfg.cube_mu),
            condim=int(self.cfg.condim),
            torsional_mu=float(self.cfg.torsional_mu),
            name='cube_a',
        )
        self.cube_b_spec = RigidObjectSpec(
            shape=BoxShape(_STACK_CUBE_HALF),
            mass=float(self.cfg.cube_mass_kg),
            pose=(0.33, 0.055, _STACK_CUBE_REST_Z, 0.0, 0.0, 0.0, 1.0),
            mu=float(self.cfg.cube_mu),
            condim=int(self.cfg.condim),
            torsional_mu=float(self.cfg.torsional_mu),
            name='cube_b',
        )

        self.world: UnifiedGpuWorld = (
            WorldBuilder()
            .add_robot(self.bundle)
            .add_rigid_object(self.table_spec)
            .add_rigid_object(self.cube_a_spec)
            .add_rigid_object(self.cube_b_spec)
            .set_sdf_world(None)
            .build(
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=torch.float32,
                pgs_iters=int(self.cfg.pgs_iters),
                erp=0.25,
                condim=int(self.cfg.condim),
                torsional_mu=float(self.cfg.torsional_mu),
                warm_start_factor=float(self.cfg.warm_start_factor),
                split_impulse=bool(self.cfg.split_impulse),
                use_cuda_graph=False,
            )
        )

        self.lf_bid = self.world.body_index('panda_leftfinger')
        self.rf_bid = self.world.body_index('panda_rightfinger')
        self.hand_bid = self.world.body_index('panda_hand')
        self.cube_a_oid = self.world.object_index('cube_a')
        self.cube_b_oid = self.world.object_index('cube_b')

        self.action_dim = 8
        # Actor obs (51D): q_rel(9) + qd*0.2(9) + p_ee(3) + p_a(3) + p_b(3)
        #                  + (p_a-p_ee)(3) + (p_stack_goal-p_a)(3) + v_a(3) + v_b(3) + q_a(4) + last_act(8)
        self.obs_dim = 51
        # Critic priv (+9D): f_lf(1) + f_rf(1) + f_az(1) + f_bz(1) + d_ee_a(1) + lift_a(1) + d_stack_xy(1) + grasped(1) + stacked(1)
        self.critic_obs_dim = 60
        self.observation_space = (self.obs_dim,)
        self.action_space = (self.action_dim,)

        B, dev = self.num_envs, self.device
        self.q_ready = torch.tensor(_STACK_FRANKA_READY_Q, device=dev, dtype=torch.float32)
        self._act_lo = torch.tensor(
            [float(self.tree.q_min[self.tree.body_of_act[a]]) for a in range(8)], device=dev, dtype=torch.float32
        )
        self._act_hi = torch.tensor(
            [float(self.tree.q_max[self.tree.body_of_act[a]]) for a in range(8)], device=dev, dtype=torch.float32
        )
        self._pad_local = torch.tensor(_STACK_PAD_LOCAL, device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._down_z = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).expand(B, 3).contiguous()

        self.last_action_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._act_target_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self._stacked_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self.obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.final_obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self.reset()

    @property
    def unwrapped(self) -> 'FrankaStack2Env':
        return self

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.episode_len_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.episode_len_buf = value

    def _ee_pad_mid(self) -> torch.Tensor:
        pl = self.world.x[:, self.lf_bid, :3] + quat_rotate(self.world.x[:, self.lf_bid, 3:7], self._pad_local)
        pr = self.world.x[:, self.rf_bid, :3] + quat_rotate(self.world.x[:, self.rf_bid, 3:7], self._pad_local)
        return 0.5 * (pl + pr)

    def _apply_masked_reset(self, mask: torch.Tensor, *, randomize: bool) -> None:
        B, dev = self.num_envs, self.device
        self.world.reset_envs(mask)

        q_new = self.q_ready[None, :].expand(B, 9).clone()
        qd_new = torch.zeros((B, 9), device=dev, dtype=torch.float32)
        pose_a = torch.zeros((B, 7), device=dev, dtype=torch.float32)
        pose_b = torch.zeros((B, 7), device=dev, dtype=torch.float32)
        pose_a[:, 2] = _STACK_CUBE_REST_Z
        pose_b[:, 2] = _STACK_CUBE_REST_Z
        pose_a[:, 6] = 1.0
        pose_b[:, 6] = 1.0

        if randomize:
            q_new[:, :7] = q_new[:, :7] + torch.empty((B, 7), device=dev).uniform_(-0.04, 0.04)
            # Separate Y bands guarantee zero initial cube-cube overlap
            pose_a[:, 0] = torch.empty((B,), device=dev).uniform_(0.30, 0.37)
            pose_a[:, 1] = torch.empty((B,), device=dev).uniform_(-0.085, -0.042)
            pose_b[:, 0] = torch.empty((B,), device=dev).uniform_(0.30, 0.37)
            pose_b[:, 1] = torch.empty((B,), device=dev).uniform_(0.042, 0.085)
        else:
            pose_a[:, 0], pose_a[:, 1] = 0.33, -0.055
            pose_b[:, 0], pose_b[:, 1] = 0.33, 0.055

        self.world.q.copy_(torch.where(mask[:, None], q_new, self.world.q))
        self.world.qd.copy_(torch.where(mask[:, None], qd_new, self.world.qd))
        self.world.act_target.copy_(torch.where(mask[:, None], q_new[:, :8], self.world.act_target))
        self.world.obj_x[:, self.cube_a_oid, :].copy_(
            torch.where(mask[:, None], pose_a, self.world.obj_x[:, self.cube_a_oid, :])
        )
        self.world.obj_x[:, self.cube_b_oid, :].copy_(
            torch.where(mask[:, None], pose_b, self.world.obj_x[:, self.cube_b_oid, :])
        )
        self.world.obj_v[:, self.cube_a_oid, :].masked_fill_(mask[:, None], 0.0)
        self.world.obj_v[:, self.cube_b_oid, :].masked_fill_(mask[:, None], 0.0)
        self.world.sync_fk()

        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)
        self._stacked_buf.masked_fill_(mask, False)

    def _write_obs_inplace(self, *, add_noise: bool) -> None:
        q = self.world.q
        qd = self.world.qd
        p_ee = self._ee_pad_mid()
        p_a = self.world.obj_x[:, self.cube_a_oid, :3]
        q_a = _quat_normalize(self.world.obj_x[:, self.cube_a_oid, 3:7])
        p_b = self.world.obj_x[:, self.cube_b_oid, :3]
        v_a = self.world.obj_v[:, self.cube_a_oid, :3]
        v_b = self.world.obj_v[:, self.cube_b_oid, :3]

        stack_goal = p_b.clone()
        stack_goal[:, 2] = stack_goal[:, 2] + 2.0 * _STACK_CUBE_HALF[2]

        d_ee_a = p_a - p_ee
        d_goal_a = stack_goal - p_a
        clean_obs = torch.cat(
            (q - self.q_ready[None, :], qd * 0.2, p_ee, p_a, p_b, d_ee_a, d_goal_a, v_a, v_b, q_a, self.last_action_buf),
            dim=-1,
        )
        if add_noise and self.obs_noise:
            noise = torch.zeros_like(clean_obs)
            noise[:, 0:9].normal_(0.0, 0.005)
            noise[:, 9:18].normal_(0.0, 0.004)
            noise[:, 21:27].normal_(0.0, 0.002)
            actor_obs = clean_obs + noise
        else:
            actor_obs = clean_obs

        f_lf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.lf_bid, :], dim=-1)
        f_rf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.rf_bid, :], dim=-1)
        f_az = self.world.obj_contact_forces[:, self.cube_a_oid, 2]
        f_bz = self.world.obj_contact_forces[:, self.cube_b_oid, 2]
        dist_ee_a = torch.linalg.vector_norm(d_ee_a, dim=-1)
        lift_a = (p_a[:, 2] - _STACK_CUBE_REST_Z).clamp(-0.1, 0.4)
        d_stack_xy = torch.linalg.vector_norm(p_a[:, :2] - p_b[:, :2], dim=-1)
        grasped = ((dist_ee_a < 0.032) & (f_lf > 0.3) & (f_rf > 0.3)).float()

        priv = torch.stack(
            (
                (f_lf * 0.05).clamp_max(5.0),
                (f_rf * 0.05).clamp_max(5.0),
                (f_az * 0.05).clamp(-5.0, 5.0),
                (f_bz * 0.05).clamp(-5.0, 5.0),
                dist_ee_a,
                lift_a,
                d_stack_xy,
                grasped,
                self._stacked_buf.float(),
            ),
            dim=-1,
        )
        self.obs_buf.copy_(actor_obs)
        self.critic_obs_buf.copy_(torch.cat((clean_obs, priv), dim=-1))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        randomize_cubes: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seed is not None:
            torch.manual_seed(int(seed))
        rand = self.randomize_cubes if randomize_cubes is None else bool(randomize_cubes)
        all_true = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self._apply_masked_reset(all_true, randomize=rand)
        self.rew_buf.zero_()
        self.term_buf.zero_()
        self.trunc_buf.zero_()
        self._write_obs_inplace(add_noise=False)
        return self.obs_buf, self.critic_obs_buf

    def action_to_targets(self, actions: torch.Tensor) -> torch.Tensor:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        arm_t = (self.q_ready[None, :7] + self.arm_scale * act[:, :7]).clamp(self._act_lo[:7], self._act_hi[:7])
        jaw_t = (0.022 + 0.018 * act[:, 7:8]).clamp(0.006, 0.040)
        return torch.cat((arm_t, jaw_t), dim=-1)

    @torch.no_grad()
    def step_inplace(self, actions: torch.Tensor) -> None:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        self.prev_action_buf.copy_(self.last_action_buf)
        self.last_action_buf.copy_(act)
        self._act_target_buf.copy_(self.action_to_targets(act))

        self.world.step(targets=self._act_target_buf, steps=self.decimation)

        q = self.world.q
        qd = self.world.qd
        p_ee = self._ee_pad_mid()
        p_a = self.world.obj_x[:, self.cube_a_oid, :3]
        p_b = self.world.obj_x[:, self.cube_b_oid, :3]
        v_a = self.world.obj_v[:, self.cube_a_oid, :3]

        hand_z_w = quat_rotate(self.world.x[:, self.hand_bid, 3:7], self._down_z)
        down_align = (-hand_z_w[:, 2]).clamp(0.0, 1.0)

        d_ee_a = torch.linalg.vector_norm(p_a - p_ee, dim=-1)
        d_stack_xy = torch.linalg.vector_norm(p_a[:, :2] - p_b[:, :2], dim=-1)
        z_stack_target = p_b[:, 2] + 2.0 * _STACK_CUBE_HALF[2]
        d_stack_z = (p_a[:, 2] - z_stack_target).abs()

        jaw_q = q[:, 7]
        f_lf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.lf_bid, :], dim=-1)
        f_rf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.rf_bid, :], dim=-1)
        in_pinch = d_ee_a < 0.032
        grasped = in_pinch & (f_lf > 0.3) & (f_rf > 0.3)
        lift_a = (p_a[:, 2] - _STACK_CUBE_REST_Z).clamp(0.0, 0.20)
        stacked = (d_stack_xy < 0.020) & (d_stack_z < 0.014) & (torch.linalg.vector_norm(v_a, dim=-1) < 0.08)
        self._stacked_buf.copy_(stacked)

        r_reach = 2.0 * (1.0 - torch.tanh(6.0 * d_ee_a)) + 0.5 * down_align
        r_grasp = torch.where(in_pinch, 2.0 * (1.0 - jaw_q / 0.04).clamp(0.0, 1.0), 0.4 * (jaw_q / 0.04)) + 2.0 * grasped.float()
        r_lift_align = ((d_ee_a < 0.040).float()) * (8.0 * (lift_a / 0.08).clamp_max(1.0) + 6.0 * (1.0 - torch.tanh(8.0 * d_stack_xy)))
        r_stack = 12.0 * stacked.float()
        r_reg = -0.02 * (self.last_action_buf - self.prev_action_buf).square().sum(dim=-1) - 0.01 * qd.square().sum(dim=-1)

        all_fin = torch.isfinite(q).all(dim=-1) & torch.isfinite(p_a).all(dim=-1) & torch.isfinite(p_b).all(dim=-1)
        cube_fell = (p_a[:, 2] < _STACK_TABLE_POS[2] - 0.05) | (p_b[:, 2] < _STACK_TABLE_POS[2] - 0.05)
        self.episode_len_buf.add_(1)
        terminated = self.world.failed_mask.bool() | (~all_fin) | cube_fell
        truncated = (~terminated) & (self.episode_len_buf >= self.max_episode_len)

        rew = self.step_dt * (r_reach + r_grasp + r_lift_align + r_stack + r_reg)
        rew = torch.where(terminated, rew - 2.0, rew)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(terminated)
        self.trunc_buf.copy_(truncated)

        self._write_obs_inplace(add_noise=False)
        self.final_obs_buf.copy_(self.obs_buf)

        done = terminated | truncated
        self._apply_masked_reset(done, randomize=self.randomize_cubes)
        self._write_obs_inplace(add_noise=True)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_inplace(actions)
        return (
            {'policy': self.obs_buf, 'critic': self.critic_obs_buf},
            self.rew_buf,
            self.term_buf,
            self.trunc_buf,
            {'final_obs_tensor': self.final_obs_buf, 'log': self.get_log_metrics()},
        )

    def get_log_metrics(self) -> dict[str, float]:
        p_ee = self._ee_pad_mid()
        p_a = self.world.obj_x[:, self.cube_a_oid, :3]
        p_b = self.world.obj_x[:, self.cube_b_oid, :3]
        return {
            'stack2/ee_cube_a_mm': float(torch.linalg.vector_norm(p_a - p_ee, dim=-1).mean().item() * 1e3),
            'stack2/cube_a_lift_m': float((p_a[:, 2] - _STACK_CUBE_REST_Z).mean().item()),
            'stack2/stack_xy_err_mm': float(torch.linalg.vector_norm(p_a[:, :2] - p_b[:, :2], dim=-1).mean().item() * 1e3),
            'stack2/stacked_rate': float(self._stacked_buf.float().mean().item()),
        }

    def close(self) -> None:
        pass


# ============================================================================
# Unified Isaac-Lab-Parity Task Registry
# ============================================================================

@dataclass(frozen=True)
class TaskSpec:
    """Metadata & factory descriptor for a registered FlexGraph RL benchmark task."""

    task_id: str
    category: str
    robot: str
    obs_dim: int
    critic_obs_dim: int
    action_dim: int
    description: str
    cfg_factory: Callable[..., Any]
    env_factory: Callable[..., Any]


def _make_go2_flat_cfg(**kwargs: Any) -> Any:
    from flexgraph.lab.tasks import Go2RigidQuadrupedEnvCfg
    cfg = Go2RigidQuadrupedEnvCfg()
    num_envs = kwargs.pop('num_envs', None)
    device = kwargs.pop('device', None)
    if num_envs is not None:
        cfg = cfg.replace(scene=cfg.scene.replace(num_envs=int(num_envs)))
    if device is not None:
        cfg = cfg.replace(sim=cfg.sim.replace(device=str(device)))
    return cfg


def _make_go2_flat_env(*, num_envs: int = 64, device: str = 'cuda', **kwargs: Any) -> Any:
    if str(device).startswith('cuda') and torch.cuda.is_available() and kwargs.pop('fused', True):
        from flexgraph.lab.fast_quadruped import FusedGo2QuadrupedEnv
        return FusedGo2QuadrupedEnv(num_envs=int(num_envs), terrain='flat', device=device, **kwargs)
    from flexgraph.lab.tasks import Go2RigidQuadrupedEnv
    return Go2RigidQuadrupedEnv(_make_go2_flat_cfg(num_envs=num_envs, device=device))


def _make_go2_stairs_cfg(**kwargs: Any) -> Any:
    from flexgraph.lab.sim import TerrainCfg
    cfg = _make_go2_flat_cfg(**kwargs)
    return cfg.replace(sim=cfg.sim.replace(terrain=TerrainCfg(terrain_type='stairs')))


def _make_go2_stairs_env(*, num_envs: int = 64, device: str = 'cuda', **kwargs: Any) -> Any:
    if str(device).startswith('cuda') and torch.cuda.is_available() and kwargs.pop('fused', True):
        from flexgraph.lab.fast_quadruped import FusedGo2QuadrupedEnv
        return FusedGo2QuadrupedEnv(num_envs=int(num_envs), terrain='stairs', device=device, **kwargs)
    from flexgraph.lab.tasks import Go2RigidQuadrupedEnv
    return Go2RigidQuadrupedEnv(_make_go2_stairs_cfg(num_envs=num_envs, device=device))


def _make_humanoid_cfg(**kwargs: Any) -> Any:
    from flexgraph.lab.tasks import RigidHumanoidEnvCfg
    cfg = RigidHumanoidEnvCfg()
    if 'num_envs' in kwargs:
        cfg = cfg.replace(scene=cfg.scene.replace(num_envs=int(kwargs['num_envs'])))
    if 'device' in kwargs:
        cfg = cfg.replace(sim=cfg.sim.replace(device=str(kwargs['device'])))
    return cfg


def _make_humanoid_env(*, num_envs: int = 16, device: str = 'cpu', **kwargs: Any) -> Any:
    from flexgraph.lab.tasks import RigidHumanoidEnv
    return RigidHumanoidEnv(_make_humanoid_cfg(num_envs=num_envs, device=device))


def _make_serpworm_cfg(**kwargs: Any) -> Any:
    from flexgraph.lab.tasks import SerpWormLocomotionEnvCfg
    cfg = SerpWormLocomotionEnvCfg()
    if 'num_envs' in kwargs:
        cfg = cfg.replace(scene=cfg.scene.replace(num_envs=int(kwargs['num_envs'])))
    if 'device' in kwargs:
        cfg = cfg.replace(sim=cfg.sim.replace(device=str(kwargs['device'])))
    return cfg


def _make_serpworm_env(*, num_envs: int = 16, device: str = 'cpu', **kwargs: Any) -> Any:
    from flexgraph.lab.tasks import SerpWormLocomotionEnv
    return SerpWormLocomotionEnv(_make_serpworm_cfg(num_envs=num_envs, device=device))


def _make_soft_gripper_cfg(**kwargs: Any) -> Any:
    from flexgraph.lab.tasks import DynamicSoftGripperEnvCfg
    cfg = DynamicSoftGripperEnvCfg()
    if 'num_envs' in kwargs:
        cfg = cfg.replace(scene=cfg.scene.replace(num_envs=int(kwargs['num_envs'])))
    if 'device' in kwargs:
        cfg = cfg.replace(sim=cfg.sim.replace(device=str(kwargs['device'])))
    return cfg


def _make_soft_gripper_env(*, num_envs: int = 8, device: str = 'cpu', **kwargs: Any) -> Any:
    from flexgraph.lab.tasks import DynamicSoftGripperEnv
    return DynamicSoftGripperEnv(_make_soft_gripper_cfg(num_envs=num_envs, device=device))


TASK_REGISTRY: dict[str, TaskSpec] = {
    'FlexGraph-Allegro-Cube-v0': TaskSpec(
        task_id='FlexGraph-Allegro-Cube-v0',
        category='dexterous_manipulation',
        robot='allegro_hand',
        obs_dim=81,
        critic_obs_dim=93,
        action_dim=16,
        description='16-DoF Allegro Hand dynamic in-hand cube reorientation (UnifiedGpuWorld, condim=4)',
        cfg_factory=lambda **kw: AllegroInHandCubeCfg(**{k: v for k, v in kw.items() if hasattr(AllegroInHandCubeCfg, k)}),
        env_factory=lambda **kw: AllegroInHandCubeEnv(**kw),
    ),
    'FlexGraph-Go2-RoughTerrain-v0': TaskSpec(
        task_id='FlexGraph-Go2-RoughTerrain-v0',
        category='locomotion_curriculum',
        robot='unitree_go2',
        obs_dim=76,
        critic_obs_dim=89,
        action_dim=12,
        description='Unitree Go2 5-stage automatic rough-terrain curriculum (flat/slopes/boulders/stairs/bridge, pure BVH)',
        cfg_factory=lambda **kw: Go2RoughTerrainCfg(**{k: v for k, v in kw.items() if hasattr(Go2RoughTerrainCfg, k)}),
        env_factory=lambda **kw: Go2RoughTerrainEnv(**kw),
    ),
    'FlexGraph-Franka-Stack2-v0': TaskSpec(
        task_id='FlexGraph-Franka-Stack2-v0',
        category='manipulation',
        robot='franka_panda',
        obs_dim=51,
        critic_obs_dim=60,
        action_dim=8,
        description='Franka Panda tabletop 2-cube manipulation & stacking (UnifiedGpuWorld, condim=4, mimic gripper)',
        cfg_factory=lambda **kw: FrankaStack2Cfg(**{k: v for k, v in kw.items() if hasattr(FrankaStack2Cfg, k)}),
        env_factory=lambda **kw: FrankaStack2Env(**kw),
    ),
    'FlexGraph-Go2-Flat-v0': TaskSpec(
        task_id='FlexGraph-Go2-Flat-v0',
        category='locomotion',
        robot='unitree_go2',
        obs_dim=48,
        critic_obs_dim=64,
        action_dim=12,
        description='Unitree Go2 high-speed flat-ground locomotion (FusedGo2QuadrupedEnv / IsaacLab parity)',
        cfg_factory=_make_go2_flat_cfg,
        env_factory=_make_go2_flat_env,
    ),
    'FlexGraph-Go2-Stairs-v0': TaskSpec(
        task_id='FlexGraph-Go2-Stairs-v0',
        category='locomotion',
        robot='unitree_go2',
        obs_dim=76,
        critic_obs_dim=92,
        action_dim=12,
        description='Unitree Go2 stair-climbing locomotion with GPU height scanner',
        cfg_factory=_make_go2_stairs_cfg,
        env_factory=_make_go2_stairs_env,
    ),
    'FlexGraph-Humanoid-Walk-v0': TaskSpec(
        task_id='FlexGraph-Humanoid-Walk-v0',
        category='locomotion',
        robot='rigid_humanoid',
        obs_dim=66,
        critic_obs_dim=0,
        action_dim=21,
        description='21-DoF rigid humanoid locomotion benchmark',
        cfg_factory=_make_humanoid_cfg,
        env_factory=_make_humanoid_env,
    ),
    'FlexGraph-SerpWorm-Crawl-v0': TaskSpec(
        task_id='FlexGraph-SerpWorm-Crawl-v0',
        category='soft_continuum',
        robot='serpworm',
        obs_dim=44,
        critic_obs_dim=0,
        action_dim=16,
        description='SerpWorm anisotropic Cosserat rod + tendon continuum locomotion',
        cfg_factory=_make_serpworm_cfg,
        env_factory=_make_serpworm_env,
    ),
    'FlexGraph-SoftGripper-Grasp-v0': TaskSpec(
        task_id='FlexGraph-SoftGripper-Grasp-v0',
        category='soft_manipulation',
        robot='soft_gripper',
        obs_dim=28,
        critic_obs_dim=0,
        action_dim=4,
        description='Tendon-driven compliant soft gripper dynamic object grasping',
        cfg_factory=_make_soft_gripper_cfg,
        env_factory=_make_soft_gripper_env,
    ),
}


def list_tasks() -> list[str]:
    """Return sorted list of all registered FlexGraph RL task IDs."""
    return sorted(TASK_REGISTRY.keys())


def get_task_spec(task_id: str) -> TaskSpec:
    """Return the :class:`TaskSpec` metadata descriptor for ``task_id``."""
    if task_id not in TASK_REGISTRY:
        raise KeyError(f'Unknown FlexGraph task {task_id!r}. Available: {list_tasks()}')
    return TASK_REGISTRY[task_id]


def get_task_cfg(task_id: str, **overrides: Any) -> Any:
    """Return a configured environment dataclass for ``task_id`` with optional field overrides."""
    spec = get_task_spec(task_id)
    return spec.cfg_factory(**overrides)


def make_task(
    task_id: str,
    *,
    num_envs: int | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> Any:
    """Instantiate a registered FlexGraph RL task by ID (Isaac-Lab ``gym.make`` parity)."""
    spec = get_task_spec(task_id)
    call_kw = dict(kwargs)
    if num_envs is not None:
        call_kw['num_envs'] = int(num_envs)
    if device is not None:
        call_kw['device'] = str(device)
    return spec.env_factory(**call_kw)
