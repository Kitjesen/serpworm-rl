"""Fast GPU PPO Bipedal Walking Trainer for Unitree G1 (23-DoF Asset Zoo Humanoid).

Trains ``unitree_g1`` from ``flexgraph.assets_zoo`` on ``FeatherstoneGpuSolver`` + ``FastGpuPPO``
with exact Z2 bilateral mirror symmetry (including half-period bipedal gait clock flip) and mild
domain randomization for zero-shot transfer to independent MuJoCo 3.5.0
(see ``scripts/eval_g1_sim2sim_mujoco.py``).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.featherstone import (
    FeatherstoneGpuSolver,
    compile_articulation_tree,
    is_featherstone_gpu_available,
)
from flexgraph.lab.fast_ppo import (
    AsymmetricActorCritic,
    FastGpuPPO,
    FastPPOConfig,
    SymmetrySpec,
)
from flexgraph.math3d import quat_conj, quat_rotate
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

DEFAULT_G1_CKPT_PATH = Path('runs/g1_fast/g1_fast_policy.pt')


def build_g1_symmetry_spec(
    joint_names: list[str],
    obs_dim: int,
    critic_obs_dim: int,
    device: torch.device | str = 'cuda',
) -> SymmetrySpec:
    """Build exact Z2 bilateral left<->right mirror tables for 23-DoF Unitree G1 (+ gait clock)."""
    dev = torch.device(device)
    n_act = len(joint_names)
    name_to_idx = {nm: i for i, nm in enumerate(joint_names)}

    act_perm: list[int] = []
    act_sign: list[float] = []
    for i, nm in enumerate(joint_names):
        if nm.startswith('left_'):
            partner = 'right_' + nm[len('left_'):]
        elif nm.startswith('right_'):
            partner = 'left_' + nm[len('right_'):]
        else:
            partner = nm
        act_perm.append(name_to_idx[partner])
        # Roll (X-axis) and Yaw (Z-axis) flip sign under Y-plane mirror; Pitch (Y-axis) keeps sign
        if ('roll' in nm) or ('yaw' in nm):
            act_sign.append(-1.0)
        else:
            act_sign.append(1.0)

    # Obs layout (83D):
    # [0:3]  v_lin_b      (+1, -1, +1)
    # [3:6]  w_ang_b      (-1, +1, -1)
    # [6:9]  g_b          (+1, -1, +1)
    # [9:12] cmd          (+1, -1, -1)
    # [12:14] gait clock  (-1, -1)  [phi -> phi + 0.5 swaps L/R stance phase!]
    # [14:37] q_rel       (act_perm, act_sign)
    # [37:60] qd          (act_perm, act_sign)
    # [60:83] last_act    (act_perm, act_sign)
    obs_perm: list[int] = list(range(14))
    obs_sign: list[float] = [
        1.0, -1.0, 1.0,
        -1.0, 1.0, -1.0,
        1.0, -1.0, 1.0,
        1.0, -1.0, -1.0,
        -1.0, -1.0,
    ]
    for off in (14, 14 + n_act, 14 + 2 * n_act):
        obs_perm.extend(off + p for p in act_perm)
        obs_sign.extend(act_sign)
    assert len(obs_perm) == obs_dim

    # Extra 11D privileged layout:
    # [0:2] foot_c (swap L<->R), [2:4] foot_air (swap L<->R), [4:6] foot_fz (swap L<->R),
    # [6] pelvis_z, [7:9] foot_z (swap L<->R), [9] dr_mass, [10] dr_mu
    extra_perm = [1, 0, 3, 2, 5, 4, 6, 8, 7, 9, 10]
    extra_sign = [1.0] * 11
    critic_perm = list(obs_perm) + [obs_dim + p for p in extra_perm]
    critic_sign = list(obs_sign) + extra_sign
    assert len(critic_perm) == critic_obs_dim

    return SymmetrySpec(
        obs_perm=torch.tensor(obs_perm, device=dev, dtype=torch.long),
        obs_sign=torch.tensor(obs_sign, device=dev, dtype=torch.float32),
        critic_perm=torch.tensor(critic_perm, device=dev, dtype=torch.long),
        critic_sign=torch.tensor(critic_sign, device=dev, dtype=torch.float32),
        act_perm=torch.tensor(act_perm, device=dev, dtype=torch.long),
        act_sign=torch.tensor(act_sign, device=dev, dtype=torch.float32),
    )


class G1HumanoidWalkEnv:
    """Zero-sync GPU bipedal locomotion environment for 23-DoF Unitree G1 on ``FeatherstoneGpuSolver``."""

    def __init__(
        self,
        num_envs: int = 1024,
        *,
        dt: float = 0.005,
        decimation: int = 4,
        episode_length_s: float = 16.0,
        action_scale: float = 0.35,
        clip_actions: float = 4.0,
        pgs_iters: int = 12,
        gait_freq_hz: float = 1.40,
        cmd_vx_range: tuple[float, float] = (0.50, 1.00),
        cmd_vy_range: tuple[float, float] = (-0.12, 0.12),
        cmd_wz_range: tuple[float, float] = (-0.25, 0.25),
        enable_dr: bool = True,
        obs_noise: bool = True,
        randomize_pose: bool = True,
        device: str | torch.device = 'cuda',
        seed: int = 42,
    ) -> None:
        if not is_featherstone_gpu_available():
            raise RuntimeError('G1HumanoidWalkEnv requires CUDA + bundled NVRTC runtime')

        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(episode_length_s) / self.step_dt)))
        self.action_scale = float(action_scale)
        self.clip_actions = float(clip_actions)
        self.gait_freq_hz = float(gait_freq_hz)
        self.cmd_vx_range = (float(cmd_vx_range[0]), float(cmd_vx_range[1]))
        self.cmd_vy_range = (float(cmd_vy_range[0]), float(cmd_vy_range[1]))
        self.cmd_wz_range = (float(cmd_wz_range[0]), float(cmd_wz_range[1]))
        self.enable_dr = bool(enable_dr)
        self.obs_noise = bool(obs_noise)
        self.randomize_pose = bool(randomize_pose)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.seed = int(seed)
        torch.manual_seed(self.seed)

        # Load authentic 23-DoF Unitree G1 from Asset Zoo
        self.bundle = load_zoo_robot('unitree_g1')
        self.graph = self.bundle.graph
        self.tree = compile_articulation_tree(self.graph)
        self.world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

        self.solver = FeatherstoneGpuSolver(
            self.tree,
            self.world,
            batch=self.num_envs,
            dt=self.dt,
            device=self.device,
            dtype=torch.float32,
            pgs_iters=int(pgs_iters),
            use_cuda_graph=False,
        )

        self.action_dim = int(self.tree.n_act)  # 23
        self.joint_names = [self.tree.joint_names[self.tree.body_of_act[a]] for a in range(self.action_dim)]
        self.body_names = list(self.tree.body_names)
        self.obs_dim = 14 + 3 * self.action_dim  # 83
        self.priv_dim = 11
        self.critic_obs_dim = self.obs_dim + self.priv_dim  # 94

        # Identify foot bodies (in graph body order matching solver.x and solver.body_contact_forces)
        gb_map = {b.name: i for i, b in enumerate(self.graph.bodies)}
        self.left_foot_bid = gb_map['left_ankle_roll_link']
        self.right_foot_bid = gb_map['right_ankle_roll_link']
        nonfoot_bids = [i for i in range(len(self.graph.bodies)) if i not in (self.left_foot_bid, self.right_foot_bid)]

        # Index joint groups for clean posture regularization
        dev = self.device
        B = self.num_envs
        roll_yaw_idx = [
            i for i, nm in enumerate(self.joint_names)
            if ('hip_roll' in nm or 'hip_yaw' in nm or 'ankle_roll' in nm or 'waist' in nm)
        ]
        arm_idx = [
            i for i, nm in enumerate(self.joint_names)
            if ('shoulder' in nm or 'elbow' in nm or 'wrist' in nm)
        ]
        leg_pitch_idx = [
            i for i, nm in enumerate(self.joint_names)
            if ('hip_pitch' in nm or 'knee' in nm or 'ankle_pitch' in nm)
        ]
        self._roll_yaw_idx = torch.tensor(roll_yaw_idx, device=dev, dtype=torch.long)
        self._arm_idx = torch.tensor(arm_idx, device=dev, dtype=torch.long)
        self._leg_pitch_idx = torch.tensor(leg_pitch_idx, device=dev, dtype=torch.long)
        self._nonfoot_bids = torch.tensor(nonfoot_bids, device=dev, dtype=torch.long)

        # Default pose & soft limits
        self.q_default = self.solver.q_default.contiguous()  # [30]
        self.q_default_j = self.q_default[7:].contiguous()   # [23]
        self.target_pelvis_z = float(self.q_default[2].item()) - 0.025

        soft_min, soft_max = [], []
        for aid in range(self.action_dim):
            tb = self.tree.body_of_act[aid]
            lo, hi = float(self.tree.q_min[tb]), float(self.tree.q_max[tb])
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * 0.90
            soft_min.append(mid - half)
            soft_max.append(mid + half)
        self._q_soft_min = torch.tensor(soft_min, device=dev, dtype=torch.float32)
        self._q_soft_max = torch.tensor(soft_max, device=dev, dtype=torch.float32)

        self._g_down = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._sole_off = torch.tensor([0.035, 0.0, -0.035], device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self.cos_max_tilt = math.cos(math.radians(48.0))
        self.min_pelvis_z = 0.45

        # Persistent GPU buffers (fixed addresses)
        self.last_action_buf = torch.zeros((B, self.action_dim), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, self.action_dim), device=dev, dtype=torch.float32)
        self.commands_buf = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        self.phase_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.air_time_buf = torch.zeros((B, 2), device=dev, dtype=torch.float32)
        self.contact_time_buf = torch.zeros((B, 2), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._act_target_buf = torch.zeros((B, self.action_dim), device=dev, dtype=torch.float32)
        self._dr_mass = torch.ones((B,), device=dev, dtype=torch.float32)
        self._dr_mu = torch.ones((B,), device=dev, dtype=torch.float32)

        self.obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self.reset()

    def symmetry_spec(self) -> SymmetrySpec:
        return build_g1_symmetry_spec(
            self.joint_names, self.obs_dim, self.critic_obs_dim, device=self.device,
        )

    def set_commands(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        self.commands_buf[:, 0].fill_(float(vx))
        self.commands_buf[:, 1].fill_(float(vy))
        self.commands_buf[:, 2].fill_(float(wz))
        self._write_obs_inplace(add_noise=False)

    def _sample_commands(self, mask: torch.Tensor) -> None:
        B, dev = self.num_envs, self.device
        vx = torch.empty((B,), device=dev).uniform_(self.cmd_vx_range[0], self.cmd_vx_range[1])
        vy = torch.empty((B,), device=dev).uniform_(self.cmd_vy_range[0], self.cmd_vy_range[1])
        wz = torch.empty((B,), device=dev).uniform_(self.cmd_wz_range[0], self.cmd_wz_range[1])
        new_cmd = torch.stack((vx, vy, wz), dim=-1)
        self.commands_buf.copy_(torch.where(mask[:, None], new_cmd, self.commands_buf))

    def _apply_masked_reset(self, mask: torch.Tensor, *, randomize: bool) -> None:
        B, dev = self.num_envs, self.device
        # Masked reset of q/qd in SoA storage directly (zero host sync!)
        q_cur = self.solver.q.clone()
        qd_cur = self.solver.qd.clone()
        q_new = self.q_default[None, :].expand(B, -1).clone()
        qd_new = torch.zeros_like(qd_cur)

        if randomize:
            yaw = torch.empty((B,), device=dev).uniform_(-0.35, 0.35)
            q_new[:, 0] = torch.empty((B,), device=dev).uniform_(-0.05, 0.05)
            q_new[:, 1] = torch.empty((B,), device=dev).uniform_(-0.05, 0.05)
            q_new[:, 3] = 0.0
            q_new[:, 4] = 0.0
            q_new[:, 5] = torch.sin(0.5 * yaw)
            q_new[:, 6] = torch.cos(0.5 * yaw)
            q_new[:, 7:] = self.q_default_j[None, :] + torch.empty((B, self.action_dim), device=dev).uniform_(-0.05, 0.05)
            qd_new[:, 3:6] = torch.empty((B, 3), device=dev).uniform_(-0.05, 0.05)
            ph_new = torch.rand((B,), device=dev)
        else:
            ph_new = torch.zeros((B,), device=dev)

        q_out = torch.where(mask[:, None], q_new, q_cur)
        qd_out = torch.where(mask[:, None], qd_new, qd_cur)
        self.solver.st_q_soa[: self.tree.n_q, :].copy_(q_out.T)
        self.solver.st_qd_soa[: self.tree.n_v, :].copy_(qd_out.T)
        self.solver.st_q_tgt_soa[: self.action_dim, :].copy_(
            torch.where(mask[:, None], self.q_default_j[None, :], self.solver.st_q_tgt_soa[: self.action_dim, :].T).T
        )
        self.solver.failed_mask.masked_fill_(mask, 0)
        self.solver.sync_fk()

        if self.enable_dr and randomize:
            m_sc = torch.empty((B,), device=dev).uniform_(0.90, 1.10)
            mu_sc = torch.empty((B,), device=dev).uniform_(0.80, 1.20)
            kp_sc = torch.empty((B,), device=dev).uniform_(0.90, 1.10)
            kd_sc = torch.empty((B,), device=dev).uniform_(0.90, 1.10)
            self._dr_mass.copy_(torch.where(mask, m_sc, self._dr_mass))
            self._dr_mu.copy_(torch.where(mask, mu_sc, self._dr_mu))
            self.solver.st_dr_mass_scale[:B].copy_(self._dr_mass)
            self.solver.st_dr_mu_scale[:B].copy_(self._dr_mu)
            self.solver.st_dr_kp_scale[:B].copy_(torch.where(mask, kp_sc, self.solver.st_dr_kp_scale[:B]))
            self.solver.st_dr_kd_scale[:B].copy_(torch.where(mask, kd_sc, self.solver.st_dr_kd_scale[:B]))

        self.phase_buf.copy_(torch.where(mask, ph_new, self.phase_buf))
        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.air_time_buf.masked_fill_(mask[:, None], 0.0)
        self.contact_time_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)
        self._sample_commands(mask)

    def _foot_positions_and_forces(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(p_l [B,3], p_r [B,3], v_l [B,3], v_r [B,3])`` and contact forces via solver state."""
        x_w = self.solver.x
        v_w = self.solver.v
        pl = x_w[:, self.left_foot_bid, :3] + quat_rotate(x_w[:, self.left_foot_bid, 3:7], self._sole_off)
        pr = x_w[:, self.right_foot_bid, :3] + quat_rotate(x_w[:, self.right_foot_bid, 3:7], self._sole_off)
        arm_l = quat_rotate(x_w[:, self.left_foot_bid, 3:7], self._sole_off)
        arm_r = quat_rotate(x_w[:, self.right_foot_bid, 3:7], self._sole_off)
        vl = v_w[:, self.left_foot_bid, :3] + torch.linalg.cross(v_w[:, self.left_foot_bid, 3:6], arm_l, dim=-1)
        vr = v_w[:, self.right_foot_bid, :3] + torch.linalg.cross(v_w[:, self.right_foot_bid, 3:6], arm_r, dim=-1)
        return pl, pr, vl, vr

    def _write_obs_inplace(self, *, add_noise: bool) -> None:
        q = self.solver.q
        qd = self.solver.qd
        qb = q[:, 3:7]
        qb = qb / torch.linalg.vector_norm(qb, dim=-1, keepdim=True).clamp_min(1e-6)
        wb = qd[:, 0:3]
        vb = qd[:, 3:6]
        g_b = quat_rotate(quat_conj(qb), self._g_down)
        q_rel = q[:, 7:] - self.q_default_j[None, :]
        qdj = qd[:, 6:]

        ang = 2.0 * math.pi * self.phase_buf
        clock = torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1)
        cmd_scaled = torch.stack(
            (self.commands_buf[:, 0] * 2.0, self.commands_buf[:, 1] * 2.0, self.commands_buf[:, 2] * 0.25),
            dim=-1,
        )
        clean_obs = torch.cat(
            (vb * 2.0, wb * 0.25, g_b, cmd_scaled, clock, q_rel, qdj * 0.05, self.last_action_buf),
            dim=-1,
        )
        if add_noise and self.obs_noise:
            noise = torch.zeros_like(clean_obs)
            noise[:, 0:3].normal_(0.0, 0.04 * 2.0)
            noise[:, 3:6].normal_(0.0, 0.04 * 0.25)
            noise[:, 6:9].normal_(0.0, 0.015)
            noise[:, 14: 14 + self.action_dim].normal_(0.0, 0.01)
            noise[:, 14 + self.action_dim: 14 + 2 * self.action_dim].normal_(0.0, 0.08 * 0.05)
            actor_obs = clean_obs + noise
        else:
            actor_obs = clean_obs

        bf = self.solver.body_contact_forces
        fz_l = bf[:, self.left_foot_bid, 2].clamp_min(0.0)
        fz_r = bf[:, self.right_foot_bid, 2].clamp_min(0.0)
        fz = torch.stack((fz_l, fz_r), dim=-1)
        in_c = (fz > 5.0).float()
        pl, pr, _, _ = self._foot_positions_and_forces()
        foot_z = torch.stack((pl[:, 2], pr[:, 2]), dim=-1)

        priv = torch.cat(
            (
                in_c,
                self.air_time_buf,
                (fz * 0.003).clamp_max(5.0),
                q[:, 2:3],
                foot_z,
                (self._dr_mass - 1.0)[:, None],
                (self._dr_mu - 1.0)[:, None],
            ),
            dim=-1,
        )
        self.obs_buf.copy_(actor_obs)
        self.critic_obs_buf.copy_(torch.cat((clean_obs, priv), dim=-1))

    def reset(self, *, randomize_pose: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        rand = self.randomize_pose if randomize_pose is None else bool(randomize_pose)
        self.solver.reset()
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

        self.solver.step(targets=self._act_target_buf, steps=self.decimation)
        self.phase_buf.copy_(torch.remainder(self.phase_buf + self.gait_freq_hz * self.step_dt, 1.0))

        q = self.solver.q
        qd = self.solver.qd
        tau = self.solver.joint_torque
        bf = self.solver.body_contact_forces

        qb = q[:, 3:7]
        qb = qb / torch.linalg.vector_norm(qb, dim=-1, keepdim=True).clamp_min(1e-6)
        wb = qd[:, 0:3]
        vb = qd[:, 3:6]
        qj = q[:, 7:]
        g_b = quat_rotate(quat_conj(qb), self._g_down)

        # Foot contacts, air-time, swing height, and lateral spacing
        fz_l = bf[:, self.left_foot_bid, 2].clamp_min(0.0)
        fz_r = bf[:, self.right_foot_bid, 2].clamp_min(0.0)
        fz = torch.stack((fz_l, fz_r), dim=-1)
        in_c = fz > 5.0
        first_c = in_c & (self.contact_time_buf == 0.0) & (self.air_time_buf > 0.0)

        cmd_spd = torch.linalg.vector_norm(self.commands_buf[:, :2], dim=-1) + 0.5 * self.commands_buf[:, 2].abs()
        is_moving = (cmd_spd > 0.1).float()
        rew_air = (((self.air_time_buf.clamp_max(0.45) - 0.18) * first_c.float()).sum(dim=-1)) * is_moving

        new_ct = torch.where(in_c, self.contact_time_buf + self.step_dt, torch.zeros_like(self.contact_time_buf))
        new_at = torch.where(in_c, torch.zeros_like(self.air_time_buf), self.air_time_buf + self.step_dt)
        self.contact_time_buf.copy_(new_ct)
        self.air_time_buf.copy_(new_at)

        pl, pr, vl, vr = self._foot_positions_and_forces()
        # Alternating bipedal gait phase reward (s > 0.20 => L stance / R swing; s < -0.20 => R stance / L swing)
        s_ph = torch.sin(2.0 * math.pi * self.phase_buf)
        l_stance_des = (s_ph > 0.20)
        r_stance_des = (s_ph < -0.20)
        l_swing_des = r_stance_des
        r_swing_des = l_stance_des
        single_des = l_stance_des | r_stance_des

        c_l, c_r = in_c[:, 0], in_c[:, 1]
        phase_match = (
            (l_stance_des & c_l & (~c_r)).float()
            + (r_stance_des & c_r & (~c_l)).float()
        )
        double_during_single = (single_des & c_l & c_r).float()
        phase_wrong = (
            (l_stance_des & (~c_l) & c_r).float()
            + (r_stance_des & (~c_r) & c_l).float()
            + ((~c_l) & (~c_r)).float() * 0.6
        )
        r_phase = is_moving * (2.60 * phase_match - 1.25 * double_during_single - 1.00 * phase_wrong)

        # Swing foot lift clearance (strong pull to lift swing foot 8-12 cm off ground!)
        r_swing_h = is_moving * 9.0 * (
            l_swing_des.float() * pl[:, 2].clamp(0.0, 0.12)
            + r_swing_des.float() * pr[:, 2].clamp(0.0, 0.12)
        )

        # Foot lateral clearance in pelvis frame (prevent leg crossing)
        rel_lr_b = quat_rotate(quat_conj(qb), pl - pr)
        r_lat_clear = -5.0 * (0.15 - rel_lr_b[:, 1]).clamp_min(0.0).square()

        # Foot slip during stance
        slip_sq = (
            torch.where(c_l, vl[:, 0].square() + vl[:, 1].square(), torch.zeros_like(fz_l))
            + torch.where(c_r, vr[:, 0].square() + vr[:, 1].square(), torch.zeros_like(fz_r))
        )

        # Undesired contacts on non-foot bodies
        nf_f = bf.index_select(1, self._nonfoot_bids)
        undesired = (nf_f.square().sum(dim=-1) > 4.0).float().sum(dim=-1)

        # Core tracking (NO free standstill reward: yaw bonus gated by forward progress!)
        dv_xy = (vb[:, :2] - self.commands_buf[:, :2]).square().sum(dim=-1)
        dw_z = (wb[:, 2] - self.commands_buf[:, 2]).square()
        prog_gate = (vb[:, 0] / self.commands_buf[:, 0].clamp_min(0.25)).clamp(0.0, 1.0)
        r_lin_xy = 5.50 * torch.exp(-dv_xy / 0.45) + 2.40 * vb[:, 0].clamp(-0.3, 1.1)
        r_ang_z = 1.60 * prog_gate * torch.exp(-dw_z / 0.25)
        r_orient = -5.5 * (g_b[:, 0].square() + g_b[:, 1].square())
        r_height = -14.0 * (q[:, 2] - self.target_pelvis_z).square()
        r_lin_z = -1.20 * vb[:, 2].square()
        r_ang_xy = -0.08 * (wb[:, 0].square() + wb[:, 1].square())

        dq = qj - self.q_default_j[None, :]
        lim_pen = (
            (self._q_soft_min[None, :] - qj).clamp_min(0.0).square()
            + (qj - self._q_soft_max[None, :]).clamp_min(0.0).square()
        ).sum(dim=-1)
        r_reg = (
            -2.0 * lim_pen
            - 1.5e-5 * tau.square().sum(dim=-1)
            - 0.012 * (self.last_action_buf - self.prev_action_buf).square().sum(dim=-1)
            - 3.0 * undesired
            - 0.30 * slip_sq
            - 0.40 * dq.index_select(1, self._roll_yaw_idx).square().sum(dim=-1)
            - 0.25 * dq.index_select(1, self._arm_idx).square().sum(dim=-1)
            - 0.01 * dq.index_select(1, self._leg_pitch_idx).square().sum(dim=-1)
        )

        all_fin = (
            torch.isfinite(q).all(dim=-1)
            & torch.isfinite(qd).all(dim=-1)
            & torch.isfinite(tau).all(dim=-1)
        )
        self.episode_len_buf.add_(1)
        terminated = (
            self.solver.failed_mask.bool()
            | (~all_fin)
            | (g_b[:, 2] > -self.cos_max_tilt)
            | (q[:, 2] < self.min_pelvis_z)
        )
        truncated = (~terminated) & (self.episode_len_buf >= self.max_episode_len)
        r_alive = torch.where(terminated, torch.zeros_like(r_lin_xy), torch.full_like(r_lin_xy, 0.10))

        rew = self.step_dt * (
            r_lin_xy + r_ang_z + r_phase + r_swing_h + r_lat_clear
            + r_orient + r_height + r_lin_z + r_ang_xy + r_reg + r_alive
        ) + 1.50 * rew_air
        rew = torch.where(terminated, rew - 2.0, rew)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(terminated)
        self.trunc_buf.copy_(truncated)

        done = terminated | truncated
        self._apply_masked_reset(done, randomize=self.randomize_pose)
        self._write_obs_inplace(add_noise=True)


@torch.no_grad()
def evaluate_g1_flexgraph(
    model: AsymmetricActorCritic,
    *,
    cmd_vx: float = 0.70,
    duration_s: float = 6.0,
    gait_freq_hz: float = 1.35,
    action_scale: float = 0.25,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Deterministic zero-noise evaluation of trained Unitree G1 policy in FlexGraph."""
    env = G1HumanoidWalkEnv(
        num_envs=1,
        action_scale=action_scale,
        gait_freq_hz=gait_freq_hz,
        enable_dr=False,
        obs_noise=False,
        randomize_pose=False,
        episode_length_s=duration_s + 2.0,
        device=device,
        seed=999,
    )
    env.reset(randomize_pose=False)
    env.set_commands(cmd_vx, 0.0, 0.0)

    steps = int(round(duration_s / env.step_dt))
    ss_start = int(round(0.8 / env.step_dt))
    start_x = float(env.solver.q[0, 0].item())
    fell = False
    vxs, heights, tilts = [], [], []
    lr_alt = []

    for t in range(steps):
        act = model.act_inference(env.obs_buf)
        env.step_inplace(act)
        env.commands_buf[:, 0].fill_(float(cmd_vx))
        env.commands_buf[:, 1].zero_()
        env.commands_buf[:, 2].zero_()
        if bool(env.term_buf[0].item()):
            fell = True
            break
        q0 = env.solver.q[0]
        qd0 = env.solver.qd[0]
        qb = q0[3:7]
        g_b = quat_rotate(quat_conj(qb[None]), env._g_down[:1])[0]
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g_b[2].item())))))
        if t >= ss_start:
            vxs.append(float(qd0[3].item()))
            heights.append(float(q0[2].item()))
            tilts.append(tilt_deg)
            bf0 = env.solver.body_contact_forces[0]
            cl = float(bf0[env.left_foot_bid, 2].item()) > 5.0
            cr = float(bf0[env.right_foot_bid, 2].item()) > 5.0
            lr_alt.append(1.0 if (cl != cr) else 0.0)

    end_x = float(env.solver.q[0, 0].item())
    return {
        'engine': 'flexgraph_featherstone',
        'cmd_vx_m_s': float(cmd_vx),
        'duration_s': float(duration_s),
        'falls': 1 if fell else 0,
        'distance_x_m': float(end_x - start_x),
        'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
        'vx_mae_m_s': float(np.mean(np.abs(np.asarray(vxs) - cmd_vx))) if vxs else 99.0,
        'mean_pelvis_z_m': float(np.mean(heights)) if heights else 0.0,
        'mean_tilt_deg': float(np.mean(tilts)) if tilts else 90.0,
        'max_tilt_deg': float(np.max(tilts)) if tilts else 90.0,
        'single_support_frac': float(np.mean(lr_alt)) if lr_alt else 0.0,
    }


def train_g1_fast(args: argparse.Namespace) -> dict[str, Any]:
    env = G1HumanoidWalkEnv(
        num_envs=args.num_envs,
        dt=0.005,
        decimation=4,
        episode_length_s=16.0,
        action_scale=args.action_scale,
        pgs_iters=args.pgs_iters,
        gait_freq_hz=args.gait_freq,
        cmd_vx_range=(args.cmd_vx_min, args.cmd_vx_max),
        enable_dr=not args.no_dr,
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
        sym_coef=0.50,
        initial_std=0.85,
        min_std=0.10,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation='elu',
        use_cuda_graph=not args.no_cuda_graph,
        capture_rollout_graph=False,
        amp_bf16=not args.no_amp,
        symmetry_aug=True,
        seed=args.seed,
    )
    trainer = FastGpuPPO(env, ppo_cfg)
    env.reset()

    def _on_log(m: dict[str, float]) -> None:
        it = int(m['iteration'])
        vx_mean = float(env.solver.qd[:, 3].mean().item())
        bf = env.solver.body_contact_forces
        cl = bf[:, env.left_foot_bid, 2] > 5.0
        cr = bf[:, env.right_foot_bid, 2] > 5.0
        ss_frac = float((cl ^ cr).float().mean().item())
        print(
            f'[G1-Walk] iter {it:4d}/{args.iterations} | steps={int(m["total_steps"]):8,d} '
            f'| rew={m["mean_reward"]:+.4f} | vx={vx_mean:+.3f} | ss={ss_frac*100:4.1f}% '
            f'| term={m["term_rate"]*100:.2f}% | std={m["mean_std"]:.3f} | sps={m["sps"]:,.0f}',
            flush=True,
        )

    train_res = trainer.train(args.iterations, log_interval=args.log_interval, callback=_on_log)
    print(
        f'[G1-Walk Done] {train_res["steps"]:,d} steps in {train_res["wall_s"]:.2f}s '
        f'-> {train_res["sps"]:,.0f} steps/s',
        flush=True,
    )

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(
        ckpt_path,
        extra={
            'task': 'unitree_g1_walk',
            'gait_freq_hz': args.gait_freq,
            'action_scale': args.action_scale,
            'clip_actions': env.clip_actions,
            'joint_names': env.joint_names,
            'train_res': train_res,
        },
    )

    eval_metrics = evaluate_g1_flexgraph(
        trainer.model,
        cmd_vx=args.eval_vx,
        duration_s=args.eval_duration,
        gait_freq_hz=args.gait_freq,
        action_scale=args.action_scale,
        device='cuda',
    )
    print('[G1-Walk FlexGraph Eval]', json.dumps(eval_metrics, indent=2), flush=True)

    summary = {'checkpoint': str(ckpt_path), 'train': train_res, 'eval': eval_metrics}
    ckpt_path.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train 23-DoF Unitree G1 humanoid bipedal walking on GPU.')
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--iterations', type=int, default=380)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=4)
    p.add_argument('--lr', type=float, default=1.0e-3)
    p.add_argument('--entropy-coef', type=float, default=0.004)
    p.add_argument('--action-scale', type=float, default=0.35)
    p.add_argument('--gait-freq', type=float, default=1.40)
    p.add_argument('--pgs-iters', type=int, default=12)
    p.add_argument('--cmd-vx-min', type=float, default=0.50)
    p.add_argument('--cmd-vx-max', type=float, default=1.00)
    p.add_argument('--eval-vx', type=float, default=0.75)
    p.add_argument('--eval-duration', type=float, default=6.0)
    p.add_argument('--log-interval', type=int, default=25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-dr', action='store_true')
    p.add_argument('--no-noise', action='store_true')
    p.add_argument('--no-cuda-graph', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--checkpoint', type=str, default=str(DEFAULT_G1_CKPT_PATH))
    return p


if __name__ == '__main__':
    train_g1_fast(build_arg_parser().parse_args())
