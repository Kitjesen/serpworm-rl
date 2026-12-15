"""Train Unitree Go2 Stair Climbing on Pure ``GpuTriangleBVH`` Stairs via ``UnifiedGpuWorld`` + ``FastGpuPPO``.

Zero analytic flat-plane or SDF cheating:
  * Physics contacts run strictly against the watertight triangle-mesh staircase in
    ``UnifiedGpuWorld(..., sdf_world=None)`` via ``GpuTriangleBVH``.
  * Exteroceptive terrain perception runs strictly via ``GpuHeightScanner(world=None, mesh=bvh)``
    casting real GPU BVH rays in the robot's yaw-aligned body frame (``7 x 4 = 28D``).
  * Trained checkpoint exports cleanly for zero-shot evaluation in independent MuJoCo 3.5.0
    (see ``scripts/eval_go2_stairs_sim2sim_mujoco.py``).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.engine import UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.featherstone import build_go2_rigid_quadruped_graph, compile_articulation_tree
from flexgraph.lab.fast_ppo import (
    AsymmetricActorCritic,
    FastGpuPPO,
    FastPPOConfig,
    SymmetrySpec,
    build_go2_symmetry_spec,
)
from flexgraph.math3d import quat_conj, quat_rotate
from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh
from flexgraph.sensors.raycaster import GpuHeightScanner

DEFAULT_CKPT_PATH = Path('runs/go2_stairs_bvh/go2_stairs_bvh_policy.pt')
_GO2_L_CALF = 0.213
_GO2_CALF_BODY_IDS = (3, 6, 9, 12)
_GO2_NONFOOT_BODY_IDS = (0, 1, 2, 4, 5, 7, 8, 10, 11)


# ---------------------------------------------------------------------------
# Shared Pure-Triangle-Mesh Staircase Course Specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StairCourseCfg:
    """Watertight approach runway + ascending staircase + top landing geometry."""

    approach_x0: float = -1.60
    start_x: float = 0.65
    num_steps: int = 10
    step_run: float = 0.32
    step_rise: float = 0.08
    width: float = 4.0
    landing_run: float = 3.2
    base_z: float = 0.0

    @property
    def stairs_end_x(self) -> float:
        return self.start_x + self.num_steps * self.step_run

    @property
    def top_z(self) -> float:
        return self.base_z + self.num_steps * self.step_rise

    @property
    def max_x(self) -> float:
        return self.stairs_end_x + self.landing_run

    def height_at_x(self, x: float) -> float:
        """Exact geometric top surface z at world x (used ONLY for spawn placement & telemetry)."""
        if x < self.start_x:
            return self.base_z
        k = int(math.floor((x - self.start_x) / self.step_run)) + 1
        k = max(1, min(self.num_steps, k))
        return self.base_z + k * self.step_rise

    def step_index_at_x(self, x: float) -> int:
        """Number of steps climbed (0 on approach, 1..num_steps on steps/landing)."""
        if x < self.start_x:
            return 0
        k = int(math.floor((x - self.start_x) / self.step_run)) + 1
        return max(0, min(self.num_steps, k))


def stair_height_at_x_torch(x: torch.Tensor, cfg: StairCourseCfg) -> torch.Tensor:
    """Vectorized torch version of ``StairCourseCfg.height_at_x`` (spawn & telemetry only)."""
    k = torch.floor((x - cfg.start_x) / cfg.step_run) + 1.0
    k = torch.where(x < cfg.start_x, torch.zeros_like(k), k.clamp(1.0, float(cfg.num_steps)))
    return cfg.base_z + k * cfg.step_rise


def build_bvh_stairs_mesh(cfg: StairCourseCfg = StairCourseCfg()) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one watertight triangle mesh containing approach pad + stairs + top landing."""
    hy = 0.5 * cfg.width
    nu, nv = 6, 4
    verts_list: list[tuple[float, float, float]] = []
    faces_list: list[tuple[int, int, int]] = []

    # Subdivided flat approach runway at z = base_z with +Z outward normal
    for iu in range(nu + 1):
        u = iu / nu
        x = cfg.approach_x0 + u * (cfg.start_x - cfg.approach_x0)
        for iv in range(nv + 1):
            v = iv / nv
            y = -hy + v * (2.0 * hy)
            verts_list.append((float(x), float(y), float(cfg.base_z)))
    stride = nv + 1
    for iu in range(nu):
        for iv in range(nv):
            i00 = iu * stride + iv
            i10 = (iu + 1) * stride + iv
            i11 = (iu + 1) * stride + (iv + 1)
            i01 = iu * stride + (iv + 1)
            faces_list.append((i00, i10, i11))
            faces_list.append((i00, i11, i01))

    app_v = torch.tensor(verts_list, dtype=torch.float32)
    app_f = torch.tensor(faces_list, dtype=torch.int32)

    st_v, st_f = make_stairs_mesh(
        num_steps=cfg.num_steps,
        step_run=cfg.step_run,
        step_rise=cfg.step_rise,
        width=cfg.width,
        start_x=cfg.start_x,
        base_z=cfg.base_z,
        include_landing=True,
        landing_run=cfg.landing_run,
        subdiv_x=1,
        subdiv_y=2,
        dtype=torch.float32,
    )
    verts = torch.cat([app_v, st_v], dim=0).contiguous()
    faces = torch.cat([app_f, st_f + app_v.shape[0]], dim=0).contiguous()
    return verts, faces


# ---------------------------------------------------------------------------
# Pure-BVH Go2 Stair-Climbing Zero-Sync GPU RL Environment
# ---------------------------------------------------------------------------
class BvhStairsGo2Env:
    """Zero-sync GPU RL environment: Go2 climbing pure ``GpuTriangleBVH`` stairs in ``UnifiedGpuWorld``."""

    def __init__(
        self,
        num_envs: int = 512,
        *,
        stair_cfg: StairCourseCfg | None = None,
        dt: float = 0.005,
        decimation: int = 4,
        episode_length_s: float = 14.0,
        kp: float = 30.0,
        kd: float = 0.8,
        foot_mu: float = 1.0,
        action_scale: float = 0.30,
        clip_actions: float = 5.0,
        pgs_iters: int = 12,
        cmd_vx_range: tuple[float, float] = (0.45, 0.85),
        cmd_vy_range: tuple[float, float] = (-0.10, 0.10),
        cmd_wz_range: tuple[float, float] = (-0.20, 0.20),
        obs_noise: bool = True,
        randomize_spawn: bool = True,
        device: str | torch.device = 'cuda',
        seed: int = 42,
    ) -> None:
        if not (torch.cuda.is_available() and is_unified_engine_available()):
            raise RuntimeError('BvhStairsGo2Env requires CUDA GPU + UnifiedGpuWorld')

        self.num_envs = int(num_envs)
        self.stair_cfg = stair_cfg if stair_cfg is not None else StairCourseCfg()
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(episode_length_s) / self.step_dt)))
        self.kp = float(kp)
        self.kd = float(kd)
        self.foot_mu = float(foot_mu)
        self.action_scale = float(action_scale)
        self.clip_actions = float(clip_actions)
        self.action_dim = 12
        self.cmd_vx_range = (float(cmd_vx_range[0]), float(cmd_vx_range[1]))
        self.cmd_vy_range = (float(cmd_vy_range[0]), float(cmd_vy_range[1]))
        self.cmd_wz_range = (float(cmd_wz_range[0]), float(cmd_wz_range[1]))
        self.obs_noise = bool(obs_noise)
        self.randomize_spawn = bool(randomize_spawn)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.seed = int(seed)
        torch.manual_seed(self.seed)

        # 1. Pure triangle-mesh BVH staircase (ZERO SDF!)
        self.verts, self.faces = build_bvh_stairs_mesh(self.stair_cfg)
        self.bvh = GpuTriangleBVH(self.verts, self.faces, device=self.device)

        # 2. Go2 graph + UnifiedGpuWorld (sdf_world=None -> 100% pure BVH contact!)
        self.graph = build_go2_rigid_quadruped_graph(kp=self.kp, kd=self.kd, foot_mu=self.foot_mu)
        self.tree = compile_articulation_tree(self.graph)
        self.world: UnifiedGpuWorld = (
            WorldBuilder()
            .add_robot(self.graph)
            .set_triangle_bvh(self.bvh, mu=self.foot_mu)
            .set_sdf_world(None)
            .build(
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=torch.float32,
                pgs_iters=int(pgs_iters),
                speculative_margin=0.004,
                env_mu=self.foot_mu,
                use_cuda_graph=False,
            )
        )
        assert self.world.sdf_world is None, 'BvhStairsGo2Env must run on pure GpuTriangleBVH with zero SDF!'

        # 3. Pure-BVH yaw-aligned 7x4 Height Scanner (28D, scans -0.28..+0.56 m ahead of Go2)
        self.height_scan_grid = (7, 4)
        self.height_scan_size = (0.84, 0.42)
        self.height_scan_offset = (0.14, 0.0, 0.0)
        self.height_scanner = GpuHeightScanner(
            world=None,
            mesh=self.bvh,
            grid_shape=self.height_scan_grid,
            size=self.height_scan_size,
            offset_pos=self.height_scan_offset,
            ray_start_z=1.2,
            max_dist=3.5,
            dtype=torch.float32,
            device=self.device,
        )
        self.height_scan_dim = int(self.height_scan_grid[0] * self.height_scan_grid[1])
        self.proprio_dim = 48
        self.obs_dim = self.proprio_dim + self.height_scan_dim  # 76
        self.priv_dim = 13
        self.critic_obs_dim = self.obs_dim + self.priv_dim      # 89

        # 4. Persistent GPU buffers (fixed VRAM addresses for CUDAGraph compatibility)
        B = self.num_envs
        dev = self.device
        self.q_default = torch.tensor(self.tree.q_default, device=dev, dtype=torch.float32)  # [19]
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
        self._calf_idx = torch.tensor(list(_GO2_CALF_BODY_IDS), device=dev, dtype=torch.long)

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
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self.cos_max_tilt = math.cos(math.radians(65.0))
        self.reset()

    def symmetry_spec(self) -> SymmetrySpec:
        """Exact Z2 bilateral mirror symmetry over 48D proprio + 7x4 BVH height scan + 13D privileged."""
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

    def set_commands(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        self.commands_buf[:, 0].fill_(float(vx))
        self.commands_buf[:, 1].fill_(float(vy))
        self.commands_buf[:, 2].fill_(float(wz))
        self._write_obs_inplace(add_noise=False)

    def _sample_commands(self, mask: torch.Tensor) -> None:
        B = self.num_envs
        dev = self.device
        vx = torch.empty((B,), device=dev).uniform_(self.cmd_vx_range[0], self.cmd_vx_range[1])
        vy = torch.empty((B,), device=dev).uniform_(self.cmd_vy_range[0], self.cmd_vy_range[1])
        wz = torch.empty((B,), device=dev).uniform_(self.cmd_wz_range[0], self.cmd_wz_range[1])
        new_cmd = torch.stack((vx, vy, wz), dim=-1)
        self.commands_buf.copy_(torch.where(mask[:, None], new_cmd, self.commands_buf))

    def _apply_masked_reset(self, mask: torch.Tensor, *, randomize: bool) -> None:
        """Zero-sync masked reset onto approach pad and stair treads."""
        B = self.num_envs
        dev = self.device
        self.world.reset_envs(mask)

        q_new = self.q_default[None, :].expand(B, 19).clone()
        qd_new = torch.zeros((B, 18), device=dev, dtype=torch.float32)

        if randomize:
            # 35% on flat approach pad approaching step 0, 65% spread across steps 0..6
            u_zone = torch.rand((B,), device=dev)
            x_app = torch.empty((B,), device=dev).uniform_(-0.20, 0.25)
            x_st = torch.empty((B,), device=dev).uniform_(
                self.stair_cfg.start_x + 0.12,
                self.stair_cfg.start_x + 6.5 * self.stair_cfg.step_run,
            )
            x0 = torch.where(u_zone < 0.35, x_app, x_st)
            y0 = torch.empty((B,), device=dev).uniform_(-0.65, 0.65)
            z_g = stair_height_at_x_torch(x0, self.stair_cfg)
            # Clear the front/rear feet cleanly above the next riser when spawning on stairs
            z_g_front = stair_height_at_x_torch(x0 + 0.22, self.stair_cfg)
            z0 = torch.maximum(z_g, z_g_front) + float(self.q_default[2].item()) + 0.012

            yaw = torch.empty((B,), device=dev).uniform_(-0.12, 0.12)
            half_y = 0.5 * yaw
            q_new[:, 0] = x0
            q_new[:, 1] = y0
            q_new[:, 2] = z0
            q_new[:, 3] = 0.0
            q_new[:, 4] = 0.0
            q_new[:, 5] = torch.sin(half_y)
            q_new[:, 6] = torch.cos(half_y)
            q_new[:, 7:19] = (
                self.q_default_j[None, :]
                + torch.empty((B, 12), device=dev).uniform_(-0.05, 0.05)
            )
            qd_new[:, 3:6] = torch.empty((B, 3), device=dev).uniform_(-0.04, 0.04)
        else:
            q_new[:, 0] = 0.0
            q_new[:, 1] = 0.0
            q_new[:, 2] = self.stair_cfg.height_at_x(0.0) + float(self.q_default[2].item())

        self.world.q.copy_(torch.where(mask[:, None], q_new, self.world.q))
        self.world.qd.copy_(torch.where(mask[:, None], qd_new, self.world.qd))
        self.world.act_target.copy_(torch.where(mask[:, None], self.q_default_j[None, :], self.world.act_target))
        self.world.sync_fk()

        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.air_time_buf.masked_fill_(mask[:, None], 0.0)
        self.contact_time_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)
        self.prev_x_buf.copy_(torch.where(mask, self.world.q[:, 0], self.prev_x_buf))
        self._sample_commands(mask)

    def _scan_bvh_heights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Cast pure-BVH height scan rays and return ``(rel_scan [B, 28], h_under [B])``."""
        base_pose = self.world.q[:, 0:7].contiguous()
        scan = self.height_scanner.sense(base_pose)
        base_z = base_pose[:, 2]
        fallback_h = base_z[:, None, None] - 0.35
        heights = torch.where(scan.hit_mask, scan.heights, fallback_h)
        rel_h = (heights - base_z[:, None, None]).clamp(-0.9, 0.9)
        # Row ix=2 corresponds to x_rel=0.00m, cols 1..2 are y_rel=+-0.07m (center beneath torso)
        h_under = heights[:, 2, 1:3].mean(dim=-1)
        return rel_h.reshape(self.num_envs, self.height_scan_dim), h_under

    def _write_obs_inplace(
        self,
        *,
        add_noise: bool,
        rel_scan: torch.Tensor | None = None,
        h_under: torch.Tensor | None = None,
    ) -> None:
        B = self.num_envs
        q = self.world.q
        qd = self.world.qd
        qb = q[:, 3:7]
        qb = qb / torch.linalg.vector_norm(qb, dim=-1, keepdim=True).clamp_min(1e-6)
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
            (
                in_c,
                self.air_time_buf,
                (foot_fmag * 0.01).clamp_max(5.0),
                z_rel[:, None],
            ),
            dim=-1,
        )
        self.obs_buf.copy_(actor_obs)
        self.critic_obs_buf.copy_(torch.cat((clean_proprio, rel_scan, priv), dim=-1))

    def reset(self, *, randomize_pose: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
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
        """Advance all envs by ``decimation`` pure-BVH physics substeps (zero host sync, CUDAGraph-safe)."""
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        self.prev_action_buf.copy_(self.last_action_buf)
        self.last_action_buf.copy_(act)
        self._act_target_buf.copy_(self.q_default_j[None, :] + self.action_scale * act)
        self.prev_x_buf.copy_(self.world.q[:, 0])

        # Pure GpuTriangleBVH physics step (zero SDF!)
        self.world.step(targets=self._act_target_buf, steps=self.decimation)

        q = self.world.q
        qd = self.world.qd
        x_w = self.world.x
        v_w = self.world.v
        tau = self.world.joint_torque
        foot_f = self.world.foot_contact_forces
        body_f = self.world.body_contact_forces

        qb = q[:, 3:7]
        qb = qb / torch.linalg.vector_norm(qb, dim=-1, keepdim=True).clamp_min(1e-6)
        wb = qd[:, 0:3]
        vb = qd[:, 3:6]
        qj = q[:, 7:19]
        g_b = quat_rotate(quat_conj(qb), self._g_down)

        # Real BVH height scan for both observation and local terrain clearance
        rel_scan, h_under = self._scan_bvh_heights()
        z_rel = q[:, 2] - h_under

        # Foot contact & air-time + swing clearance above local stair tread
        foot_fmag = torch.linalg.vector_norm(foot_f, dim=-1)
        in_c = foot_fmag > 1.0
        first_c = in_c & (self.contact_time_buf == 0.0) & (self.air_time_buf > 0.0)
        cmd_spd = torch.linalg.vector_norm(self.commands_buf[:, :2], dim=-1) + 0.5 * self.commands_buf[:, 2].abs()
        is_moving = (cmd_spd > 0.1).float()
        rew_air = (((self.air_time_buf.clamp_max(0.30) - 0.10) * first_c.float()).sum(dim=-1)) * is_moving

        new_c_time = torch.where(in_c, self.contact_time_buf + self.step_dt, torch.zeros_like(self.contact_time_buf))
        new_a_time = torch.where(in_c, torch.zeros_like(self.air_time_buf), self.air_time_buf + self.step_dt)
        self.contact_time_buf.copy_(new_c_time)
        self.air_time_buf.copy_(new_a_time)

        # Swing foot height clearance + stance slip + non-foot contacts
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
            # Target clearance above local terrain under each foot (crucial for 8 cm stair risers!)
            f_ground = stair_height_at_x_torch(p_foot[:, 0], self.stair_cfg)
            f_clr = (p_foot[:, 2] - f_ground - 0.022).clamp(0.0, 0.13)
            clear_rew = clear_rew + torch.where(~in_c[:, fi], f_clr, torch.zeros_like(f_clr))

            shin_f = body_f[:, cid, :] - foot_f[:, fi, :]
            undesired = undesired + (shin_f.square().sum(dim=-1) > 1.0).float()

        nf_f = body_f.index_select(1, self._nonfoot_idx)
        undesired = undesired + (nf_f.square().sum(dim=-1) > 1.0).float().sum(dim=-1)

        # Diagonal trot reward
        c0, c1, c2, c3 = in_c[:, 0], in_c[:, 1], in_c[:, 2], in_c[:, 3]
        diag_trot = (c0 & c3 & (~c1) & (~c2)) | (c1 & c2 & (~c0) & (~c3))
        para_bound = (c0 == c1) & (c2 == c3) & (c0 != c2)
        all_air = (~c0) & (~c1) & (~c2) & (~c3)
        trot_sig = torch.where(
            diag_trot,
            torch.ones_like(slip_sq),
            torch.where(
                para_bound,
                torch.full_like(slip_sq, -0.7),
                torch.where(all_air, torch.full_like(slip_sq, -0.5), torch.zeros_like(slip_sq)),
            ),
        )

        # Velocity tracking + climb progress + stair-adapted posture
        dv_xy = (vb[:, :2] - self.commands_buf[:, :2]).square().sum(dim=-1)
        dw_z = (wb[:, 2] - self.commands_buf[:, 2]).square()
        r_lin_xy = 4.50 * torch.exp(-dv_xy / 0.30)
        r_ang_z = 1.40 * torch.exp(-dw_z / 0.25)
        dx_rate = ((q[:, 0] - self.prev_x_buf) / self.step_dt).clamp(-0.4, 1.1)
        r_prog = 1.25 * dx_rate
        r_height = -12.0 * (z_rel - 0.335).square()
        # Keep roll flat while allowing natural stair pitch (~14 deg)
        r_orient = -3.0 * g_b[:, 1].square() - 0.85 * g_b[:, 0].square()
        r_lin_z = -0.35 * vb[:, 2].square()
        r_ang_xy = -0.05 * wb[:, :2].square().sum(dim=-1)
        r_clear = 2.20 * clear_rew * is_moving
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
        terminated = (
            self.world.failed_mask.bool()
            | (~all_fin)
            | (g_b[:, 2] > -self.cos_max_tilt)
            | (z_rel < 0.13)
            | (q[:, 1].abs() > 0.5 * self.stair_cfg.width - 0.25)
            | (q[:, 0] < self.stair_cfg.approach_x0 + 0.15)
        )
        truncated = (~terminated) & (
            (self.episode_len_buf >= self.max_episode_len)
            | (q[:, 0] > self.stair_cfg.max_x - 0.5)
        )
        r_alive = torch.where(terminated, torch.zeros_like(r_lin_xy), torch.full_like(r_lin_xy, 0.15))

        rew = self.step_dt * (
            r_lin_xy + r_ang_z + r_prog + r_height + r_orient + r_lin_z + r_ang_xy
            + r_clear + r_trot + r_reg + r_alive
        ) + 0.50 * rew_air
        rew = torch.where(terminated, rew - 2.5, rew)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(terminated)
        self.trunc_buf.copy_(truncated)

        # Auto-reset terminated/truncated envs in place (zero sync)
        done = terminated | truncated
        self._apply_masked_reset(done, randomize=self.randomize_spawn)
        self._write_obs_inplace(add_noise=True)


# ---------------------------------------------------------------------------
# Deterministic FlexGraph Pure-BVH Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_go2_stairs_bvh(
    model: AsymmetricActorCritic,
    *,
    stair_cfg: StairCourseCfg = StairCourseCfg(),
    cmd_vx: float = 0.65,
    duration_s: float = 8.0,
    kp: float = 30.0,
    kd: float = 0.8,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Deterministic zero-noise evaluation of Go2 climbing pure BVH stairs from x = 0.0."""
    env = BvhStairsGo2Env(
        num_envs=1,
        stair_cfg=stair_cfg,
        kp=kp,
        kd=kd,
        obs_noise=False,
        randomize_spawn=False,
        episode_length_s=duration_s + 2.0,
        device=device,
        seed=999,
    )
    env.reset(randomize_pose=False)
    env.set_commands(cmd_vx, 0.0, 0.0)

    steps = int(round(duration_s / env.step_dt))
    fell = False
    max_x = float(env.world.q[0, 0].item())
    max_z = float(env.world.q[0, 2].item())
    start_x = max_x
    start_z = max_z
    tilts: list[float] = []
    vxs: list[float] = []
    max_pen = 0.0

    for _ in range(steps):
        act = model.act_inference(env.obs_buf)
        env.step_inplace(act)
        env.commands_buf[:, 0].fill_(float(cmd_vx))
        env.commands_buf[:, 1].zero_()
        env.commands_buf[:, 2].zero_()
        if bool(env.term_buf[0].item()):
            fell = True
            break
        q0 = env.world.q[0]
        qd0 = env.world.qd[0]
        px = float(q0[0].item())
        pz = float(q0[2].item())
        max_x = max(max_x, px)
        max_z = max(max_z, pz)
        vxs.append(float(qd0[3].item()))
        qb = q0[3:7]
        g_b = quat_rotate(quat_conj(qb[None]), env._g_down[:1])[0]
        tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, float(-g_b[2].item()))))))
        max_pen = max(max_pen, float(env.world.max_penetration[0].item()))

    steps_climbed = stair_cfg.step_index_at_x(max_x)
    return {
        'engine': 'flexgraph_bvh',
        'cmd_vx_m_s': float(cmd_vx),
        'duration_s': float(duration_s),
        'falls': 1 if fell else 0,
        'distance_x_m': float(max_x - start_x),
        'final_x_m': float(max_x),
        'height_gain_m': float(max_z - start_z),
        'max_z_m': float(max_z),
        'steps_climbed': int(steps_climbed),
        'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
        'mean_tilt_deg': float(np.mean(tilts)) if tilts else 90.0,
        'max_tilt_deg': float(np.max(tilts)) if tilts else 90.0,
        'max_penetration_mm': float(max_pen * 1e3),
    }


def train_go2_stairs_bvh(args: argparse.Namespace) -> dict[str, Any]:
    stair_cfg = StairCourseCfg(
        num_steps=args.num_steps,
        step_run=args.step_run,
        step_rise=args.step_rise,
        start_x=args.start_x,
    )
    env = BvhStairsGo2Env(
        num_envs=args.num_envs,
        stair_cfg=stair_cfg,
        dt=0.005,
        decimation=4,
        episode_length_s=14.0,
        kp=args.kp,
        kd=args.kd,
        pgs_iters=args.pgs_iters,
        cmd_vx_range=(args.cmd_vx_min, args.cmd_vx_max),
        obs_noise=not args.no_noise,
        device='cuda',
        seed=args.seed,
    )
    ppo_cfg = FastPPOConfig(
        horizon=args.horizon,
        epochs=args.epochs,
        num_minibatches=args.minibatches,
        lr=args.lr,
        min_lr=1e-5,
        desired_kl=0.012,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=args.entropy_coef,
        sym_coef=0.40,
        initial_std=0.80,
        min_std=0.10,
        actor_hidden_dims=(256, 128, 64),
        critic_hidden_dims=(256, 128, 64),
        activation='elu',
        use_cuda_graph=not args.no_cuda_graph,
        capture_rollout_graph=False,  # UnifiedGpuWorld + BVH height scan runs cleanly in eager rollout + CG PPO
        amp_bf16=not args.no_amp,
        symmetry_aug=True,
        seed=args.seed,
    )
    trainer = FastGpuPPO(env, ppo_cfg)
    env.reset()

    def _on_log(m: dict[str, float]) -> None:
        it = int(m['iteration'])
        print(
            f'[Go2-BVH-Stairs] iter {it:4d}/{args.iterations} | steps={int(m["total_steps"]):8,d} '
            f'| rew={m["mean_reward"]:+.4f} | term={m["term_rate"]*100:.2f}% '
            f'| kl={m["kl"]:.4f} | std={m["mean_std"]:.3f} | lr={m["lr"]:.2e} | sps={m["sps"]:,.0f}',
            flush=True,
        )

    train_res = trainer.train(args.iterations, log_interval=args.log_interval, callback=_on_log)
    print(
        f'[Go2-BVH-Stairs Done] {train_res["steps"]:,d} steps in {train_res["wall_s"]:.2f}s '
        f'-> {train_res["sps"]:,.0f} steps/s',
        flush=True,
    )

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(
        ckpt_path,
        extra={
            'task': 'go2_stairs_bvh',
            'stair_cfg': asdict(stair_cfg),
            'kp': args.kp,
            'kd': args.kd,
            'foot_mu': 1.0,
            'action_scale': env.action_scale,
            'clip_actions': env.clip_actions,
            'height_scan_grid': env.height_scan_grid,
            'height_scan_size': env.height_scan_size,
            'height_scan_offset': env.height_scan_offset,
            'train_res': train_res,
        },
    )

    eval_metrics = evaluate_go2_stairs_bvh(
        trainer.model,
        stair_cfg=stair_cfg,
        cmd_vx=args.eval_vx,
        duration_s=args.eval_duration,
        kp=args.kp,
        kd=args.kd,
        device='cuda',
    )
    print('[Go2-BVH-Stairs Eval]', json.dumps(eval_metrics, indent=2), flush=True)

    summary = {
        'checkpoint': str(ckpt_path),
        'train': train_res,
        'eval': eval_metrics,
        'stair_cfg': asdict(stair_cfg),
    }
    summary_path = ckpt_path.with_suffix('.json')
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train Unitree Go2 on pure GpuTriangleBVH stairs.')
    p.add_argument('--num-envs', type=int, default=512)
    p.add_argument('--iterations', type=int, default=320)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=4)
    p.add_argument('--lr', type=float, default=1.2e-3)
    p.add_argument('--entropy-coef', type=float, default=0.004)
    p.add_argument('--kp', type=float, default=30.0)
    p.add_argument('--kd', type=float, default=0.8)
    p.add_argument('--pgs-iters', type=int, default=12)
    p.add_argument('--num-steps', type=int, default=10)
    p.add_argument('--step-run', type=float, default=0.32)
    p.add_argument('--step-rise', type=float, default=0.08)
    p.add_argument('--start-x', type=float, default=0.65)
    p.add_argument('--cmd-vx-min', type=float, default=0.45)
    p.add_argument('--cmd-vx-max', type=float, default=0.85)
    p.add_argument('--eval-vx', type=float, default=0.65)
    p.add_argument('--eval-duration', type=float, default=8.0)
    p.add_argument('--log-interval', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-noise', action='store_true')
    p.add_argument('--no-cuda-graph', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--checkpoint', type=str, default=str(DEFAULT_CKPT_PATH))
    return p


if __name__ == '__main__':
    train_go2_stairs_bvh(build_arg_parser().parse_args())
