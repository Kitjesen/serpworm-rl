"""Contact-Rich Franka Panda Cube Grasp & Lift RL Trainer (``UnifiedGpuWorld`` + ``condim=4`` + ``FastGpuPPO``).

Trains a closed-loop 8-DoF neural grasping policy (7 arm joints + ``<mimic>`` parallel gripper)
on a randomized dynamic rigid cube resting on a tabletop inside ``UnifiedGpuWorld`` with:
  * MuJoCo-grade 4D torsional friction cone (``condim=4, torsional_mu=0.02``)
  * Persistent contact warm-starting (``warm_start_factor=0.8``)
  * Split-impulse zero-bounce penetration correction (``split_impulse=True``)
  * Exact bilateral ``<mimic>`` finger constraint (``panda_finger_joint2 == panda_finger_joint1``)

Exports checkpoint for zero-shot verification in independent MuJoCo 3.5.0
(see ``scripts/eval_franka_sim2sim_mujoco.py``).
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
from flexgraph.collision.shapes import BoxShape
from flexgraph.engine import RigidObjectSpec, UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.featherstone import compile_articulation_tree
from flexgraph.lab.fast_ppo import AsymmetricActorCritic, FastGpuPPO, FastPPOConfig
from flexgraph.math3d import quat_rotate

DEFAULT_FRANKA_CKPT_PATH = Path('runs/franka_grasp/franka_grasp_policy.pt')

# Shared Franka tabletop + dynamic cube physical constants (100% matched in MuJoCo 3.5.0!)
TABLE_HALF = (0.30, 0.30, 0.02)
TABLE_POS = (0.34, 0.0, 0.440)           # Top surface at z = 0.460 m
CUBE_HALF = (0.018, 0.018, 0.018)        # 3.6 cm dynamic cube
CUBE_MASS_KG = 0.18
CUBE_MU = 1.2
CUBE_TORSIONAL_MU = 0.02
CUBE_REST_Z = TABLE_POS[2] + TABLE_HALF[2] + CUBE_HALF[2]  # 0.478 m
LIFT_GOAL_Z = CUBE_REST_Z + 0.18         # 0.658 m (+18 cm target lift!)
PAD_LOCAL = (0.0, 0.0, 0.0258)           # Finger pad center in finger link frame

# Ready hover pose: EE pointing straight down (-Z) ~7.5 cm above table cube center
FRANKA_READY_Q = (
    0.0,
    -0.88,
    0.0,
    -2.26,
    0.0,
    1.38,
    0.785398163397,
    0.04,
    0.04,
)


class FrankaCubeGraspEnv:
    """Zero-sync GPU RL environment: Franka Panda reaching, grasping & lifting a dynamic cube (``condim=4``)."""

    def __init__(
        self,
        num_envs: int = 256,
        *,
        dt: float = 0.002,
        decimation: int = 10,
        episode_length_s: float = 2.4,
        pgs_iters: int = 36,
        condim: int = 4,
        torsional_mu: float = CUBE_TORSIONAL_MU,
        warm_start_factor: float = 0.8,
        split_impulse: bool = True,
        cube_xy_range: tuple[tuple[float, float], tuple[float, float]] = ((0.30, 0.36), (-0.04, 0.04)),
        randomize_cube: bool = True,
        obs_noise: bool = True,
        device: str | torch.device = 'cuda',
        seed: int = 42,
    ) -> None:
        if not (torch.cuda.is_available() and is_unified_engine_available()):
            raise RuntimeError('FrankaCubeGraspEnv requires CUDA GPU + UnifiedGpuWorld')

        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(episode_length_s) / self.step_dt)))
        self.condim = int(condim)
        self.torsional_mu = float(torsional_mu)
        self.warm_start_factor = float(warm_start_factor)
        self.split_impulse = bool(split_impulse)
        self.cube_xy_range = (
            (float(cube_xy_range[0][0]), float(cube_xy_range[0][1])),
            (float(cube_xy_range[1][0]), float(cube_xy_range[1][1])),
        )
        self.randomize_cube = bool(randomize_cube)
        self.obs_noise = bool(obs_noise)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.seed = int(seed)
        torch.manual_seed(self.seed)

        self.bundle = load_zoo_robot('franka_panda')
        self.graph = self.bundle.graph
        self.tree = compile_articulation_tree(self.graph)

        self.table_spec = RigidObjectSpec(
            shape=BoxShape(TABLE_HALF),
            fixed=True,
            pose=TABLE_POS,
            mu=0.8,
            condim=self.condim,
            torsional_mu=self.torsional_mu,
            name='table',
        )
        self.cube_spec = RigidObjectSpec(
            shape=BoxShape(CUBE_HALF),
            mass=CUBE_MASS_KG,
            pose=(0.33, 0.0, CUBE_REST_Z, 0.0, 0.0, 0.0, 1.0),
            mu=CUBE_MU,
            condim=self.condim,
            torsional_mu=self.torsional_mu,
            name='grasp_cube',
        )

        self.world: UnifiedGpuWorld = (
            WorldBuilder()
            .add_robot(self.bundle)
            .add_rigid_object(self.table_spec)
            .add_rigid_object(self.cube_spec)
            .set_sdf_world(None)
            .build(
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=torch.float32,
                pgs_iters=int(pgs_iters),
                erp=0.25,
                condim=self.condim,
                torsional_mu=self.torsional_mu,
                warm_start_factor=self.warm_start_factor,
                split_impulse=self.split_impulse,
                use_cuda_graph=False,
            )
        )

        self.lf_bid = self.world.body_index('panda_leftfinger')
        self.rf_bid = self.world.body_index('panda_rightfinger')
        self.hand_bid = self.world.body_index('panda_hand')
        self.cube_oid = self.world.object_index('grasp_cube')

        self.action_dim = 8  # 7 arm joints + 1 gripper jaw command
        # Obs (41D): q_rel(9) + qd*0.2(9) + p_ee(3) + p_cube(3) + (p_cube-p_ee)(3) + (p_goal-p_cube)(3) + v_cube(3) + last_act(8)
        self.obs_dim = 41
        # Priv (+7D): f_lf_mag(1) + f_rf_mag(1) + f_cube_z(1) + d_ee_cube(1) + lift_h(1) + jaw_q(1) + grasped(1)
        self.critic_obs_dim = 48

        dev = self.device
        B = self.num_envs
        self.q_ready = torch.tensor(FRANKA_READY_Q, device=dev, dtype=torch.float32)  # [9]
        self.arm_scale = 0.45
        self.clip_actions = 1.0

        q_lo = torch.tensor([float(self.tree.q_min[self.tree.body_of_act[a]]) for a in range(8)], device=dev, dtype=torch.float32)
        q_hi = torch.tensor([float(self.tree.q_max[self.tree.body_of_act[a]]) for a in range(8)], device=dev, dtype=torch.float32)
        self._act_lo = q_lo
        self._act_hi = q_hi
        self._pad_local = torch.tensor(PAD_LOCAL, device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._down_z = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).expand(B, 3).contiguous()

        self.cube_init_pos = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        self.goal_pos = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        self.last_action_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._act_target_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)

        self.obs_buf = torch.zeros((B, self.obs_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)

        self.reset()

    def _ee_pad_positions(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(p_ee_mid [B,3], p_left_pad [B,3], p_right_pad [B,3])`` in world frame."""
        pl = self.world.x[:, self.lf_bid, :3] + quat_rotate(self.world.x[:, self.lf_bid, 3:7], self._pad_local)
        pr = self.world.x[:, self.rf_bid, :3] + quat_rotate(self.world.x[:, self.rf_bid, 3:7], self._pad_local)
        return 0.5 * (pl + pr), pl, pr

    def _apply_masked_reset(self, mask: torch.Tensor, *, randomize: bool, fixed_cube_xy: tuple[float, float] | None = None) -> None:
        B, dev = self.num_envs, self.device
        self.world.reset_envs(mask)

        q_new = self.q_ready[None, :].expand(B, 9).clone()
        qd_new = torch.zeros((B, 9), device=dev, dtype=torch.float32)
        if randomize:
            q_new[:, :7] = q_new[:, :7] + torch.empty((B, 7), device=dev).uniform_(-0.04, 0.04)
            cx = torch.empty((B,), device=dev).uniform_(self.cube_xy_range[0][0], self.cube_xy_range[0][1])
            cy = torch.empty((B,), device=dev).uniform_(self.cube_xy_range[1][0], self.cube_xy_range[1][1])
        else:
            fx, fy = (0.33, 0.0) if fixed_cube_xy is None else (float(fixed_cube_xy[0]), float(fixed_cube_xy[1]))
            cx = torch.full((B,), fx, device=dev, dtype=torch.float32)
            cy = torch.full((B,), fy, device=dev, dtype=torch.float32)

        cz = torch.full((B,), CUBE_REST_Z, device=dev, dtype=torch.float32)
        cube_p = torch.stack((cx, cy, cz), dim=-1)
        cube_pose = torch.zeros((B, 7), device=dev, dtype=torch.float32)
        cube_pose[:, :3] = cube_p
        cube_pose[:, 6] = 1.0

        self.world.q.copy_(torch.where(mask[:, None], q_new, self.world.q))
        self.world.qd.copy_(torch.where(mask[:, None], qd_new, self.world.qd))
        self.world.act_target.copy_(torch.where(mask[:, None], q_new[:, :8], self.world.act_target))
        self.world.obj_x[:, self.cube_oid, :].copy_(
            torch.where(mask[:, None], cube_pose, self.world.obj_x[:, self.cube_oid, :])
        )
        self.world.obj_v[:, self.cube_oid, :].masked_fill_(mask[:, None], 0.0)
        self.world.sync_fk()

        self.cube_init_pos.copy_(torch.where(mask[:, None], cube_p, self.cube_init_pos))
        goal_p = cube_p.clone()
        goal_p[:, 2] = LIFT_GOAL_Z
        self.goal_pos.copy_(torch.where(mask[:, None], goal_p, self.goal_pos))

        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)

    def _write_obs_inplace(self, *, add_noise: bool) -> None:
        q = self.world.q
        qd = self.world.qd
        p_ee, _, _ = self._ee_pad_positions()
        p_cube = self.world.obj_x[:, self.cube_oid, :3]
        v_cube = self.world.obj_v[:, self.cube_oid, :3]

        q_rel = q - self.q_ready[None, :]
        d_ee_cube = p_cube - p_ee
        d_goal_cube = self.goal_pos - p_cube
        clean_obs = torch.cat(
            (q_rel, qd * 0.2, p_ee, p_cube, d_ee_cube, d_goal_cube, v_cube, self.last_action_buf),
            dim=-1,
        )
        if add_noise and self.obs_noise:
            noise = torch.zeros_like(clean_obs)
            noise[:, 0:9].normal_(0.0, 0.005)
            noise[:, 9:18].normal_(0.0, 0.02 * 0.2)
            noise[:, 21:24].normal_(0.0, 0.002)
            noise[:, 24:27].normal_(0.0, 0.002)
            actor_obs = clean_obs + noise
        else:
            actor_obs = clean_obs

        f_lf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.lf_bid, :], dim=-1)
        f_rf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.rf_bid, :], dim=-1)
        f_cz = self.world.obj_contact_forces[:, self.cube_oid, 2]
        dist = torch.linalg.vector_norm(d_ee_cube, dim=-1)
        lift_h = (p_cube[:, 2] - CUBE_REST_Z).clamp(-0.1, 0.4)
        jaw_q = q[:, 7]
        grasped = ((dist < 0.032) & (f_lf > 0.3) & (f_rf > 0.3)).float()

        priv = torch.stack(
            (
                (f_lf * 0.05).clamp_max(5.0),
                (f_rf * 0.05).clamp_max(5.0),
                (f_cz * 0.05).clamp(-5.0, 5.0),
                dist,
                lift_h,
                jaw_q * 25.0,
                grasped,
            ),
            dim=-1,
        )
        self.obs_buf.copy_(actor_obs)
        self.critic_obs_buf.copy_(torch.cat((clean_obs, priv), dim=-1))

    def reset(
        self, *, randomize_cube: bool | None = None, fixed_cube_xy: tuple[float, float] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rand = self.randomize_cube if randomize_cube is None else bool(randomize_cube)
        all_true = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self._apply_masked_reset(all_true, randomize=rand, fixed_cube_xy=fixed_cube_xy)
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
        p_ee, _, _ = self._ee_pad_positions()
        p_cube = self.world.obj_x[:, self.cube_oid, :3]
        v_cube = self.world.obj_v[:, self.cube_oid, :3]

        # Hand downward alignment (hand +Z points straight down along world -Z)
        hand_z_w = quat_rotate(self.world.x[:, self.hand_bid, 3:7], self._down_z)
        down_align = (-hand_z_w[:, 2]).clamp(0.0, 1.0)  # 1.0 when pointing straight down

        d_vec = p_cube - p_ee
        dist_3d = torch.linalg.vector_norm(d_vec, dim=-1)
        dist_xy = torch.linalg.vector_norm(d_vec[:, :2], dim=-1)
        dist_goal = torch.linalg.vector_norm(self.goal_pos - p_cube, dim=-1)

        jaw_q = q[:, 7]
        f_lf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.lf_bid, :], dim=-1)
        f_rf = torch.linalg.vector_norm(self.world.body_contact_forces[:, self.rf_bid, :], dim=-1)
        in_pinch_zone = dist_3d < 0.030
        both_contact = (f_lf > 0.3) & (f_rf > 0.3)
        grasped = in_pinch_zone & both_contact

        # Staged ManiSkill3-style dense shaping reward
        r_reach = 2.0 * (1.0 - torch.tanh(6.5 * dist_3d)) + 1.2 * torch.exp(-dist_xy.square() / 0.0020)
        r_orient = 0.6 * down_align
        # Keep jaws open while approaching; close firmly once centered on cube
        r_jaw_open = torch.where(dist_3d > 0.032, 0.6 * (jaw_q / 0.04), torch.zeros_like(jaw_q))
        r_jaw_close = torch.where(in_pinch_zone, 2.2 * (1.0 - jaw_q / 0.04).clamp(0.0, 1.0), torch.zeros_like(jaw_q))
        r_pinch = 2.0 * grasped.float()

        lift_h = (p_cube[:, 2] - CUBE_REST_Z).clamp(0.0, 0.24)
        lift_gate = (dist_3d < 0.036).float()
        r_lift = lift_gate * (14.0 * (lift_h / 0.18) + 5.0 * (1.0 - torch.tanh(6.0 * dist_goal)))
        r_hold = ((lift_h > 0.14) & (dist_3d < 0.032)).float() * 4.5

        r_reg = (
            -0.02 * (self.last_action_buf - self.prev_action_buf).square().sum(dim=-1)
            - 0.01 * qd.square().sum(dim=-1)
            - 0.25 * (v_cube.square().sum(dim=-1) * (~in_pinch_zone).float()).clamp_max(4.0)
        )

        all_fin = torch.isfinite(q).all(dim=-1) & torch.isfinite(p_cube).all(dim=-1)
        cube_fell = p_cube[:, 2] < (TABLE_POS[2] - 0.05)
        self.episode_len_buf.add_(1)
        terminated = self.world.failed_mask.bool() | (~all_fin) | cube_fell
        truncated = (~terminated) & (self.episode_len_buf >= self.max_episode_len)

        rew = self.step_dt * (r_reach + r_orient + r_jaw_open + r_jaw_close + r_pinch + r_lift + r_hold + r_reg)
        rew = torch.where(terminated, rew - 2.0, rew)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(terminated)
        self.trunc_buf.copy_(truncated)

        done = terminated | truncated
        self._apply_masked_reset(done, randomize=self.randomize_cube)
        self._write_obs_inplace(add_noise=True)


@torch.no_grad()
def evaluate_franka_grasp_flexgraph(
    model: AsymmetricActorCritic,
    *,
    cube_xy: tuple[float, float] = (0.33, 0.0),
    duration_s: float = 2.4,
    condim: int = 4,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Deterministic zero-noise evaluation of trained Franka grasp policy in ``UnifiedGpuWorld``."""
    env = FrankaCubeGraspEnv(
        num_envs=1,
        episode_length_s=duration_s + 1.0,
        condim=condim,
        randomize_cube=False,
        obs_noise=False,
        device=device,
        seed=999,
    )
    env.reset(randomize_cube=False, fixed_cube_xy=cube_xy)
    z0 = float(env.world.obj_x[0, env.cube_oid, 2].item())
    n_steps = int(round(duration_s / env.step_dt))
    max_z = z0
    max_mimic = 0.0
    max_pen = 0.0

    for _ in range(n_steps):
        act = model.act_inference(env.obs_buf)
        env.step_inplace(act)
        z_now = float(env.world.obj_x[0, env.cube_oid, 2].item())
        max_z = max(max_z, z_now)
        max_mimic = max(max_mimic, float(env.world.constraint_violation().max().item()))
        max_pen = max(max_pen, float(env.world.max_penetration.max().item()))

    p_ee, _, _ = env._ee_pad_positions()
    p_cube = env.world.obj_x[0, env.cube_oid, :3]
    z_final = float(p_cube[2].item())
    ee_cube_err_mm = float(torch.linalg.vector_norm(p_cube - p_ee[0]).item() * 1e3)
    return {
        'engine': f'flexgraph_unified_condim{condim}',
        'cube_xy': list(cube_xy),
        'z_cube_init_m': z0,
        'z_cube_final_m': z_final,
        'z_cube_max_m': max_z,
        'lift_final_m': z_final - z0,
        'lift_max_m': max_z - z0,
        'ee_cube_err_mm': ee_cube_err_mm,
        'max_mimic_err_rad': max_mimic,
        'max_penetration_mm': max_pen * 1e3,
        'success': bool((z_final - z0) > 0.12 and ee_cube_err_mm < 30.0),
    }


def train_franka_grasp(args: argparse.Namespace) -> dict[str, Any]:
    env = FrankaCubeGraspEnv(
        num_envs=args.num_envs,
        dt=0.002,
        decimation=10,
        episode_length_s=2.4,
        pgs_iters=args.pgs_iters,
        condim=args.condim,
        torsional_mu=args.torsional_mu,
        warm_start_factor=args.warm_start_factor,
        split_impulse=True,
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
        sym_coef=0.0,
        initial_std=0.45,
        min_std=0.05,
        actor_hidden_dims=(256, 128, 64),
        critic_hidden_dims=(256, 128, 64),
        activation='elu',
        use_cuda_graph=not args.no_cuda_graph,
        capture_rollout_graph=False,
        amp_bf16=not args.no_amp,
        symmetry_aug=False,
        seed=args.seed,
    )
    trainer = FastGpuPPO(env, ppo_cfg)
    env.reset()

    def _on_log(m: dict[str, float]) -> None:
        it = int(m['iteration'])
        p_ee, _, _ = env._ee_pad_positions()
        p_cube = env.world.obj_x[:, env.cube_oid, :3]
        d_cm = float(torch.linalg.vector_norm(p_cube - p_ee, dim=-1).mean().item() * 100.0)
        lift_cm = float((p_cube[:, 2] - CUBE_REST_Z).clamp_min(0.0).mean().item() * 100.0)
        max_lift_cm = float((p_cube[:, 2] - CUBE_REST_Z).clamp_min(0.0).max().item() * 100.0)
        print(
            f'[Franka-Grasp] iter {it:4d}/{args.iterations} | steps={int(m["total_steps"]):8,d} '
            f'| rew={m["mean_reward"]:+.4f} | d={d_cm:4.1f}cm | lift={lift_cm:4.1f}cm (max {max_lift_cm:4.1f}) '
            f'| std={m["mean_std"]:.3f} | sps={m["sps"]:,.0f}',
            flush=True,
        )

    train_res = trainer.train(args.iterations, log_interval=args.log_interval, callback=_on_log)
    print(
        f'[Franka-Grasp Done] {train_res["steps"]:,d} steps in {train_res["wall_s"]:.2f}s '
        f'-> {train_res["sps"]:,.0f} steps/s',
        flush=True,
    )

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(
        ckpt_path,
        extra={
            'task': 'franka_cube_grasp',
            'condim': args.condim,
            'torsional_mu': args.torsional_mu,
            'warm_start_factor': args.warm_start_factor,
            'arm_scale': env.arm_scale,
            'clip_actions': env.clip_actions,
            'q_ready': list(FRANKA_READY_Q),
            'train_res': train_res,
        },
    )

    eval_cases = [(0.33, 0.0), (0.35, 0.025), (0.34, -0.015), (0.32, 0.015), (0.32, -0.010)]
    eval_results = [
        evaluate_franka_grasp_flexgraph(trainer.model, cube_xy=xy, condim=args.condim, device='cuda')
        for xy in eval_cases
    ]
    print('[Franka-Grasp FlexGraph Eval]', json.dumps(eval_results, indent=2), flush=True)

    summary = {'checkpoint': str(ckpt_path), 'train': train_res, 'eval': eval_results}
    ckpt_path.with_suffix('.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train Franka Panda contact-rich cube grasp & lift (condim=4).')
    p.add_argument('--num-envs', type=int, default=256)
    p.add_argument('--iterations', type=int, default=280)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=4)
    p.add_argument('--lr', type=float, default=1.0e-3)
    p.add_argument('--entropy-coef', type=float, default=0.003)
    p.add_argument('--pgs-iters', type=int, default=36)
    p.add_argument('--condim', type=int, default=4)
    p.add_argument('--torsional-mu', type=float, default=CUBE_TORSIONAL_MU)
    p.add_argument('--warm-start-factor', type=float, default=0.8)
    p.add_argument('--log-interval', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-noise', action='store_true')
    p.add_argument('--no-cuda-graph', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--checkpoint', type=str, default=str(DEFAULT_FRANKA_CKPT_PATH))
    return p


if __name__ == '__main__':
    train_franka_grasp(build_arg_parser().parse_args())
