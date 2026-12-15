"""Unified Morphology-Agnostic Closed-Loop RL Environment & Universal SafetyGuard (Layers 4-5).

Bridges ANY ``RigidFlexGraph`` + ``ComposableSDFWorld`` + ``GraphSchurSolver`` / ``RustGraphSolverBackend`` / ``FlexGraphGpuSolver``
directly to ``TokenizedHIMDreamWaQ`` / ``FiniteGroupEquivariantWrapper`` with:
  - Automatic entity-token construction ``(B, H, N_act, 8)`` including universal software-torque ``q_err``
  - Global body IMU + velocity-command history ``(B, H, 9)``
  - Morphology-invariant 16D privileged critic summary & 7D EstNet ground-truth targets
  - Vectorized partial resets (``reset_done``), NaN/Inf sanitization, and clean Gymnasium-like batch API
  - Live actuator-fault injection (freezes failed actuators & updates ``active_mask``)
  - Universal SDF arc-length progress telemetry & ``UniversalSafetyGuard`` deployment manifest
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, NamedTuple

import torch

from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import quat_conj, quat_rotate
from flexgraph.rust_backend import create_solver
from flexgraph.sdf_world import ComposableSDFWorld


@dataclass
class SafetyConfig:
    max_tilt_rad: float = 1.15
    max_cmd_delta: float = 0.50
    max_step_timeout_ms: float = 100.0
    estop_on_nonfinite: bool = True
    up_axis_body: tuple[float, float, float] = (0.0, 0.0, 1.0)
    disable_tilt_check: bool = False


@dataclass
class DomainRandSpec:
    """Domain randomization configuration applied per-reset to ``FlexGraphEnv``."""

    enabled: bool = False
    mu_scale_range: tuple[float, float] = (0.75, 1.25)
    rolling_scale_range: tuple[float, float] = (0.75, 1.35)
    clutch_drag_range: tuple[float, float] | None = None
    mass_scale_range: tuple[float, float] = (0.90, 1.10)
    beam_stiffness_scale_range: tuple[float, float] = (0.85, 1.15)
    tendon_stiffness_scale_range: tuple[float, float] = (0.85, 1.15)
    tendon_slack_delta_range: tuple[float, float] = (0.0, 0.0)
    joint_kp_scale_range: tuple[float, float] = (0.85, 1.15)
    joint_kd_scale_range: tuple[float, float] = (0.85, 1.15)
    action_latency_steps_range: tuple[int, int] = (0, 0)
    action_noise_std: float = 0.0
    push_interval_steps: int = 0
    push_vel_xy_range: float = 0.0
    gyro_noise_std: float = 0.0
    grav_noise_std: float = 0.0
    joint_noise_std: float = 0.0

    @classmethod
    def full_sim2real(cls) -> 'DomainRandSpec':
        """Return full sim-to-real randomization preset spanning dynamics, latency, pushes, and sensor noise."""
        return cls(
            enabled=True,
            mu_scale_range=(0.65, 1.35),
            rolling_scale_range=(0.70, 1.40),
            clutch_drag_range=(0.0, 0.04),
            mass_scale_range=(0.85, 1.15),
            beam_stiffness_scale_range=(0.85, 1.15),
            tendon_stiffness_scale_range=(0.85, 1.15),
            tendon_slack_delta_range=(-0.002, 0.002),
            joint_kp_scale_range=(0.85, 1.15),
            joint_kd_scale_range=(0.80, 1.20),
            action_latency_steps_range=(0, 2),
            action_noise_std=0.02,
            push_interval_steps=25,
            push_vel_xy_range=0.20,
            gyro_noise_std=0.02,
            grav_noise_std=0.02,
            joint_noise_std=0.02,
        )


@dataclass
class TaskSpec:
    """Base pluggable task specification decoupling objectives & guidance from ``FlexGraphEnv``."""

    name: str = 'default'
    extra_glob_dim: int = 0
    tip_body_or_node_ref: int | None = None
    hold_reset_state: bool = False

    def query_task_obs(self, env: 'FlexGraphEnv') -> torch.Tensor:
        return torch.zeros((env.batch, self.extra_glob_dim), device=env.device, dtype=torch.float32)

    def sample_commands(self, env: 'FlexGraphEnv', mask: torch.Tensor | None = None) -> torch.Tensor:
        b = env.batch if mask is None else int(mask.sum().item())
        cmd = torch.zeros((b, 3), device=env.device, dtype=env.dtype)
        if env._has_fixed_base:
            cmd[:, 1].uniform_(-1.0, 1.0)
            cmd[:, 2].uniform_(-1.0, 1.0)
        else:
            cmd[:, 0] = 1.0
        return cmd

    def compute_reward(
        self,
        env: 'FlexGraphEnv',
        *,
        action: torch.Tensor,
        action_delta_diff: torch.Tensor,
        v_arc: torch.Tensor,
        vel_b: torch.Tensor,
        grav_b: torch.Tensor,
        omega_b: torch.Tensor,
    ) -> torch.Tensor:
        if env._has_fixed_base:
            tip_idx = env._tip_ref_idx
            tip_pos = env.solver.x[:, tip_idx, :3]
            tip_rest = env.solver.rest[:, tip_idx, :3]
            tip_disp = tip_pos - tip_rest
            tgt_offset = torch.stack(
                (
                    torch.zeros_like(env.cmd[:, 0]),
                    0.025 * env.cmd[:, 1].clamp(-1.0, 1.0),
                    0.025 * env.cmd[:, 2].clamp(-1.0, 1.0),
                ),
                dim=-1,
            )
            tip_err = torch.linalg.vector_norm(tip_disp - tgt_offset, dim=-1)
            progress = torch.exp(-20.0 * tip_err) + 0.5 * v_arc.clamp(-1.0, 1.0)
        else:
            upright_bonus = 0.05 * (-grav_b[:, 2]).clamp(0.0, 1.0)
            cmd_vx = env.cmd[:, 0]
            cmd_wz = env.cmd[:, 1]
            stop_f = env.cmd[:, 2] > 0.5
            track_pen = torch.where(
                stop_f,
                vel_b[:, 0].square() + omega_b[:, 2].square(),
                torch.zeros_like(cmd_vx),
            )
            # Forward arc progress preserves zero-regression on cmd=[1,0,0], plus yaw & stop tracking
            yaw_err = (omega_b[:, 2] - cmd_wz).square() * (cmd_wz.abs() > 1e-3).to(dtype=env.dtype)
            progress = v_arc + upright_bonus - 0.15 * yaw_err - 0.5 * track_pen
        return (
            progress.float()
            - 0.01 * (action.float() ** 2).mean(dim=-1)
            - 0.005 * action_delta_diff.float()
        )


@dataclass
class LocomotionTask(TaskSpec):
    name: str = 'locomotion'
    vel_track_weight: float = 0.25

    def sample_commands(self, env: 'FlexGraphEnv', mask: torch.Tensor | None = None) -> torch.Tensor:
        b = env.batch if mask is None else int(mask.sum().item())
        cmd = torch.zeros((b, 3), device=env.device, dtype=env.dtype)
        cmd[:, 0].uniform_(0.35, 1.0)
        cmd[:, 1].uniform_(-0.5, 0.5)
        return cmd

    def compute_reward(
        self,
        env: 'FlexGraphEnv',
        *,
        action: torch.Tensor,
        action_delta_diff: torch.Tensor,
        v_arc: torch.Tensor,
        vel_b: torch.Tensor,
        grav_b: torch.Tensor,
        omega_b: torch.Tensor,
    ) -> torch.Tensor:
        base_r = super().compute_reward(
            env, action=action, action_delta_diff=action_delta_diff, v_arc=v_arc, vel_b=vel_b, grav_b=grav_b, omega_b=omega_b
        )
        vx_err = ((-vel_b[:, 0]) - 0.15 * env.cmd[:, 0]).square()
        return base_r - self.vel_track_weight * vx_err.float()


@dataclass
class QuadrupedLocomotionTask(TaskSpec):
    """Locomotion task for quadrupeds with height, attitude, yaw, and velocity tracking."""

    name: str = 'quadruped_locomotion'
    target_height_m: float = 0.145
    max_vx_m_s: float = 0.45
    max_wz_rad_s: float = 1.0

    def sample_commands(self, env: 'FlexGraphEnv', mask: torch.Tensor | None = None) -> torch.Tensor:
        b = env.batch if mask is None else int(mask.sum().item())
        cmd = torch.zeros((b, 3), device=env.device, dtype=env.dtype)
        cmd[:, 0].uniform_(0.25, 1.0)
        cmd[:, 1].uniform_(-0.8, 0.8)
        return cmd

    def compute_reward(
        self,
        env: 'FlexGraphEnv',
        *,
        action: torch.Tensor,
        action_delta_diff: torch.Tensor,
        v_arc: torch.Tensor,
        vel_b: torch.Tensor,
        grav_b: torch.Tensor,
        omega_b: torch.Tensor,
    ) -> torch.Tensor:
        v_fwd = -vel_b[:, 0]
        vx_tgt = self.max_vx_m_s * env.cmd[:, 0]
        wz_tgt = self.max_wz_rad_s * env.cmd[:, 1]
        vx_track = torch.exp(-6.0 * (v_fwd - vx_tgt).square())
        wz_track = torch.exp(-2.0 * (omega_b[:, 2] - wz_tgt).square())
        vy_pen = -vel_b[:, 1].square() - 0.5 * vel_b[:, 2].square()
        stand_bias = torch.exp(-6.0 * vx_tgt.square())
        track_r = (
            (vx_track - stand_bias)
            + 0.5 * (vx_track * wz_track - stand_bias)
            + 0.35 * vy_pen
            + 0.4 * (v_fwd * env.cmd[:, 0].sign()).clamp(0.0, 0.5)
        )

        z_front = env.solver.x[:, env._imu_body_idx, 2]
        rear_idx = getattr(env, '_torso_rear_idx', None)
        if rear_idx is None and not hasattr(env, '_torso_rear_idx'):
            rear_idx = next((i for i, b in enumerate(env.graph.bodies) if b.name == 'torso_rear'), None)
            env._torso_rear_idx = rear_idx
        z_min = torch.minimum(z_front, env.solver.x[:, rear_idx, 2]) if rear_idx is not None else z_front
        height_pen = -2.0 * (z_min - self.target_height_m).square()

        pad_ids = getattr(env, '_quad_pad_site_ids', None)
        if pad_ids is None and not hasattr(env, '_quad_pad_site_ids'):
            pids = [i for i, s in enumerate(env.graph.contact_sites) if ('belly_pad' in s.name or 'knee_' in s.name)]
            pad_ids = torch.tensor(pids, device=env.device, dtype=torch.long) if pids else None
            env._quad_pad_site_ids = pad_ids
        if pad_ids is not None and env.solver.n_sites > 0:
            pad_force = env.solver.last_site_normal[:, pad_ids].clamp_min(0.0).sum(dim=-1)
        else:
            pad_force = torch.zeros((env.batch,), device=env.device, dtype=env.dtype)
        pad_pen = -0.5 * pad_force

        tilt_pen = -0.5 * (grav_b[:, 0].square() + grav_b[:, 1].square())
        ang_rate_pen = -0.05 * omega_b[:, :2].square().sum(dim=-1)
        if hasattr(env.solver, 'joint_torques') and env.solver.joint_torques.numel() > 0:
            torque_pen = -0.002 * (env.solver.joint_torques ** 2).mean(dim=-1)
        else:
            torque_pen = torch.zeros((env.batch,), device=env.device, dtype=env.dtype)
        ctrl_pen = -0.01 * (action.float() ** 2).mean(dim=-1) - 0.005 * action_delta_diff.float()
        return (track_r + height_pen + pad_pen + tilt_pen + ang_rate_pen + torque_pen).float() + ctrl_pen


@dataclass
class TipReachTask(TaskSpec):
    name: str = 'tip_reach'
    workspace_radius_m: float = 0.04
    hold_reset_state: bool = True

    def compute_reward(
        self,
        env: 'FlexGraphEnv',
        *,
        action: torch.Tensor,
        action_delta_diff: torch.Tensor,
        v_arc: torch.Tensor,
        vel_b: torch.Tensor,
        grav_b: torch.Tensor,
        omega_b: torch.Tensor,
    ) -> torch.Tensor:
        tip_idx = env._tip_ref_idx
        disp = env.solver.x[:, tip_idx, :3] - env.solver.rest[:, tip_idx, :3]
        r = self.workspace_radius_m
        tgt = torch.stack((0.5 * r * env.cmd[:, 0], r * env.cmd[:, 1], r * env.cmd[:, 2]), dim=-1)
        err = torch.linalg.vector_norm(disp - tgt, dim=-1)
        return torch.exp(-25.0 * err).float() - 0.01 * (action.float() ** 2).mean(dim=-1) - 0.005 * action_delta_diff.float()


@dataclass
class PathTrackingTask(TaskSpec):
    """Curvilinear polyline tracking producing [cte, herr, look_herr, path_active] and velocity guidance."""

    name: str = 'path_tracking'
    waypoints: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (-1.2, 0.25, 0.0))
    lookahead_m: float = 0.25
    target_speed_m_s: float = 0.12
    extra_glob_dim: int = 4

    def _path_metrics(self, env: 'FlexGraphEnv') -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pts = torch.tensor(self.waypoints, device=env.device, dtype=env.dtype)
        com = env._weighted_com()[:, 0]  # (B, 3)
        head_q = env.solver.x[:, env._imu_body_idx, 3:]
        ex = torch.tensor([-1.0, 0.0, 0.0], device=env.device, dtype=env.dtype)[None].expand(env.batch, 3)
        fwd_w = quat_rotate(head_q, ex)
        psi = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])

        a = pts[:-1]  # (S, 3)
        b = pts[1:]
        ab = b - a
        ab_len = torch.linalg.vector_norm(ab, dim=-1).clamp_min(1e-9)
        ap = com[:, None, :] - a[None]
        u = ((ap * ab[None]).sum(-1) / (ab_len[None] ** 2)).clamp(0.0, 1.0)
        closest = a[None] + u[..., None] * ab[None]
        diff = com[:, None, :] - closest
        dist2 = (diff[..., :2] ** 2).sum(-1)
        idx = dist2.argmin(dim=-1)

        c_best = closest[torch.arange(env.batch, device=env.device), idx]
        t_best = ab[idx] / ab_len[idx, None]
        path_psi = torch.atan2(t_best[:, 1], t_best[:, 0])
        rel = com - c_best
        cte = (rel[:, 1] * t_best[:, 0] - rel[:, 0] * t_best[:, 1]).clamp(-2.0, 2.0)
        herr = torch.atan2(torch.sin(path_psi - psi), torch.cos(path_psi - psi))

        look_pt = c_best + self.lookahead_m * t_best
        to_look = look_pt - com
        look_psi = torch.atan2(to_look[:, 1], to_look[:, 0])
        look_herr = torch.atan2(torch.sin(look_psi - psi), torch.cos(look_psi - psi))
        active = (idx < (pts.shape[0] - 1)).to(dtype=env.dtype)
        return cte, herr, look_herr, active

    def query_task_obs(self, env: 'FlexGraphEnv') -> torch.Tensor:
        cte, herr, look_herr, active = self._path_metrics(env)
        env.cmd[:, 0] = self.target_speed_m_s
        env.cmd[:, 1] = (1.5 * look_herr).clamp(-1.0, 1.0)
        env.cmd[:, 2] = 1.0 - active
        return torch.stack((cte, herr, look_herr, active), dim=-1).float()

    def compute_reward(
        self,
        env: 'FlexGraphEnv',
        *,
        action: torch.Tensor,
        action_delta_diff: torch.Tensor,
        v_arc: torch.Tensor,
        vel_b: torch.Tensor,
        grav_b: torch.Tensor,
        omega_b: torch.Tensor,
    ) -> torch.Tensor:
        cte, herr, _, _ = self._path_metrics(env)
        return (
            v_arc.float()
            + 0.4 * torch.exp(-6.0 * cte.abs()).float()
            + 0.2 * torch.cos(herr).float()
            - 0.01 * (action.float() ** 2).mean(dim=-1)
            - 0.005 * action_delta_diff.float()
        )


@dataclass
class GripperGraspTask(TaskSpec):
    """Task reward for multi-finger soft gripper closure + object/wrist lift."""

    name: str = 'gripper_grasp'
    palm_body_idx: int = 1
    lift_target_z_m: float = 0.26
    hold_reset_state: bool = True
    observe_object: bool = False

    def __post_init__(self) -> None:
        if self.observe_object and self.extra_glob_dim == 0:
            self.extra_glob_dim = 6

    def _get_obj_idx(self, env: 'FlexGraphEnv') -> int | None:
        if hasattr(env, '_cached_obj_idx'):
            return env._cached_obj_idx
        obj_idx = next(
            (
                i
                for i, b in enumerate(env.graph.bodies)
                if b.name == 'grasp_object' or 'grasp_object' in getattr(b, 'tags', ())
            ),
            None,
        )
        env._cached_obj_idx = obj_idx
        return obj_idx

    def query_task_obs(self, env: 'FlexGraphEnv') -> torch.Tensor:
        if not self.observe_object or self.extra_glob_dim <= 0:
            return super().query_task_obs(env)
        obj_idx = self._get_obj_idx(env)
        if obj_idx is None:
            return torch.zeros((env.batch, self.extra_glob_dim), device=env.device, dtype=torch.float32)
        p_idx = min(self.palm_body_idx, env.solver.P - 1)
        rel_pos = (env.solver.x[:, obj_idx, :3] - env.solver.x[:, p_idx, :3]).clamp(-2.0, 2.0)
        o_vel = env.solver.v[:, obj_idx, :3].clamp(-5.0, 5.0)
        obs6 = torch.cat((rel_pos, o_vel), dim=-1).float()
        return torch.nan_to_num(obs6, nan=0.0, posinf=0.0, neginf=0.0)

    def sample_commands(self, env: 'FlexGraphEnv', mask: torch.Tensor | None = None) -> torch.Tensor:
        b = env.batch if mask is None else int(mask.sum().item())
        cmd = torch.zeros((b, 3), device=env.device, dtype=env.dtype)
        cmd[:, 0] = 1.0  # grasp command
        cmd[:, 2].uniform_(-0.5, 0.8)  # target lift offset
        return cmd

    def compute_reward(
        self,
        env: 'FlexGraphEnv',
        *,
        action: torch.Tensor,
        action_delta_diff: torch.Tensor,
        v_arc: torch.Tensor,
        vel_b: torch.Tensor,
        grav_b: torch.Tensor,
        omega_b: torch.Tensor,
    ) -> torch.Tensor:
        p_idx = min(self.palm_body_idx, env.solver.P - 1)
        obj_idx = self._get_obj_idx(env)
        tgt_z = self.lift_target_z_m + 0.06 * env.cmd[:, 2]
        ctrl_pen = -0.01 * (action.float() ** 2).mean(dim=-1) - 0.005 * action_delta_diff.float()
        if obj_idx is not None:
            bcf = getattr(env.solver, 'last_body_col_force', None)
            if bcf is not None and bcf.shape[1] > obj_idx:
                force_sum = bcf[:, obj_idx].clamp_min(0.0)
                contact_r = torch.tanh(force_sum / 2.0)
            elif env.solver.n_sites > 0:
                force_sum = env.solver.last_site_normal.clamp_min(0.0).sum(dim=-1)
                contact_r = torch.tanh(force_sum / 5.0)
            else:
                contact_r = torch.zeros((env.batch,), device=env.device, dtype=env.dtype)
            p_pos = env.solver.x[:, p_idx, :3]
            o_pos = env.solver.x[:, obj_idx, :3]
            z_obj = o_pos[:, 2]
            z_obj_rest = env.solver.rest[:, obj_idx, 2]
            dist_po = torch.linalg.vector_norm(p_pos - o_pos, dim=-1)
            lift_r = torch.exp(-15.0 * (z_obj - tgt_z).abs()) + 2.0 * (z_obj - z_obj_rest).clamp_min(0.0)
            prox_r = torch.exp(-8.0 * dist_po)
            return (0.4 * contact_r + 0.4 * lift_r + 0.2 * prox_r).float() + ctrl_pen
        if env.solver.n_sites > 0:
            force_sum = env.solver.last_site_normal.clamp_min(0.0).sum(dim=-1)
            contact_r = torch.tanh(force_sum / 5.0)
        else:
            contact_r = torch.zeros((env.batch,), device=env.device, dtype=env.dtype)
        z_palm = env.solver.x[:, p_idx, 2]
        lift_r = torch.exp(-20.0 * (z_palm - tgt_z).abs())
        return (0.6 * contact_r + 0.4 * lift_r).float() + ctrl_pen


@dataclass
class MultiStageMissionTask(TaskSpec):
    """Chains sequential TaskSpecs triggered by arc progress or step threshold."""

    name: str = 'multi_stage_mission'
    stages: tuple[tuple[float, int, TaskSpec], ...] = field(default_factory=tuple)

    def current_stage_task(self, env: 'FlexGraphEnv') -> TaskSpec:
        if not self.stages:
            return TaskSpec()
        idx = int(getattr(env, '_mission_stage_idx', 0))
        arc_mean = float(env._prev_arc_s.mean().item())
        step_mean = int(env.step_count.max().item()) if env.step_count.numel() > 0 else 0
        while idx + 1 < len(self.stages):
            trig_arc, trig_step, _ = self.stages[idx]
            if (trig_arc > 0.0 and arc_mean >= trig_arc) or (trig_step > 0 and step_mean >= trig_step):
                idx += 1
            else:
                break
        env._mission_stage_idx = idx
        return self.stages[idx][2]

    def compute_reward(self, env: 'FlexGraphEnv', **kwargs: Any) -> torch.Tensor:
        return self.current_stage_task(env).compute_reward(env, **kwargs)


class EnvStepOut(NamedTuple):
    """Structured vectorized transition returned by ``FlexGraphEnv.step_batch``."""

    obs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (tokens, glob, active_mask) after optional auto-reset
    priv: torch.Tensor                 # (B, 16) privileged critic state after optional auto-reset
    est_target: torch.Tensor           # (B, 7) EstNet ground-truth target at pre-reset next state
    next_glob_sens: torch.Tensor       # (B, 6) next-step IMU [omega_b, grav_b] at pre-reset next state
    reward: torch.Tensor               # (B,) FP32 reward
    terminated: torch.Tensor           # (B,) bool physical/nonfinite failure termination
    truncated: torch.Tensor            # (B,) bool time-limit truncation
    done: torch.Tensor                 # (B,) bool terminated | truncated
    terminal_tokens: torch.Tensor      # (B, H, N_act, 8) pre-reset next tokens (for GAE bootstrap)
    terminal_glob: torch.Tensor        # (B, H, 9) pre-reset next glob (for GAE bootstrap)
    terminal_priv: torch.Tensor        # (B, 16) pre-reset next priv (for GAE bootstrap)
    info: dict[str, Any]


class UniversalSafetyGuard:
    """Hardware-agnostic safety monitor enforcing tilt, finiteness, slew-rate, and E-stop latching."""

    def __init__(self, cfg: SafetyConfig | None = None):
        self.cfg = cfg or SafetyConfig()
        self.estop_latched: bool = False
        self.estop_reason: str = ''

    def reset(self) -> None:
        self.estop_latched = False
        self.estop_reason = ''

    def filter_action(
        self,
        action: torch.Tensor,
        prev_u: torch.Tensor,
        grav_body: torch.Tensor,
        elapsed_ms: float = 0.0,
    ) -> torch.Tensor:
        if self.estop_latched:
            return torch.zeros_like(prev_u)
        if self.cfg.estop_on_nonfinite and (not torch.isfinite(action).all() or not torch.isfinite(grav_body).all()):
            self.estop_latched = True
            self.estop_reason = 'nonfinite_signal'
            return torch.zeros_like(prev_u)
        if elapsed_ms > self.cfg.max_step_timeout_ms:
            self.estop_latched = True
            self.estop_reason = f'timeout_{elapsed_ms:.1f}ms'
            return torch.zeros_like(prev_u)
        if not self.cfg.disable_tilt_check:
            up = torch.tensor(self.cfg.up_axis_body, device=grav_body.device, dtype=grav_body.dtype)
            up = up / torch.linalg.vector_norm(up).clamp_min(1e-9)
            gz = (-(grav_body * up).sum(dim=-1)).clamp(-1.0, 1.0)
            tilt = torch.acos(gz)
            if float(tilt.max().item()) > self.cfg.max_tilt_rad:
                self.estop_latched = True
                self.estop_reason = 'tilt_exceeded'
                return torch.zeros_like(prev_u)
        delta = (action - prev_u).clamp(-self.cfg.max_cmd_delta, self.cfg.max_cmd_delta)
        return (prev_u + delta).clamp(-1.0, 1.0)


class FlexGraphEnv:
    """Morphology-agnostic batched proprioceptive RL environment wrapping ANY RigidFlexGraph."""

    PRIV_DIM: int = 16
    EST_DIM: int = 7

    def __init__(
        self,
        graph: RigidFlexGraph,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.001,
        substeps_per_policy: int = 20,
        history_len: int = 16,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float64,
        implicit_contact: bool = True,
        enable_self_contact: bool = False,
        enable_body_collision: bool = False,
        body_collision_k: float = 2500.0,
        body_collision_c: float = 12.0,
        body_collision_mu: float = 0.40,
        solver_mode: str = 'full',
        backend: str = 'python',
        backend_lib_path: str | Path | None = None,
        use_cuda_graph: bool = False,
        max_episode_steps: int = 200,
        max_tilt_rad: float = 1.35,
        auto_reset: bool = False,
        return_done: bool = False,
        task_spec: TaskSpec | None = None,
        dr_spec: DomainRandSpec | None = None,
        safety_cfg: SafetyConfig | None = None,
        include_spatial_tokens: bool = False,
        sync_u_prev_on_reset: bool | None = None,
    ):
        self.graph = graph
        self.task_spec = task_spec or TaskSpec()
        self.dr_spec = dr_spec or DomainRandSpec()
        self.safety_cfg = safety_cfg or SafetyConfig(max_tilt_rad=max_tilt_rad)
        self.include_spatial_tokens = bool(include_spatial_tokens)
        self.sync_u_prev_on_reset = bool(
            self.task_spec.hold_reset_state if sync_u_prev_on_reset is None else sync_u_prev_on_reset
        )

        self.solver = create_solver(
            graph,
            world=world,
            backend=backend,
            lib_path=backend_lib_path,
            batch=batch,
            dt=dt,
            device=device,
            dtype=dtype,
            implicit_contact=implicit_contact,
            enable_self_contact=enable_self_contact,
            enable_body_collision=enable_body_collision,
            body_collision_k=body_collision_k,
            body_collision_c=body_collision_c,
            body_collision_mu=body_collision_mu,
            solver_mode=solver_mode,
            use_cuda_graph=use_cuda_graph,
        )
        self.batch = int(batch)
        self.substeps_per_policy = int(substeps_per_policy)
        self.policy_dt = float(dt) * self.substeps_per_policy
        self.H = int(history_len)
        self.N_act = len(graph.actuators)
        self.device = self.solver.device
        self.dtype = dtype
        self.max_episode_steps = int(max_episode_steps)
        self.max_tilt_rad = float(max_tilt_rad)
        self.auto_reset = bool(auto_reset)
        self.return_done = bool(return_done)
        self.active_backend = getattr(self.solver, 'active_backend', 'python')
        self.d_tok = 11 if self.include_spatial_tokens else 8
        self.d_glob = 9 + int(self.task_spec.extra_glob_dim)

        # Per-actuator static morphology metadata: [seg_norm, side, is_tendon, is_joint]
        meta = []
        lo, hi = [], []
        anc_loc = []
        act_body_ids = []
        for a in graph.actuators:
            meta.append(
                [a.segment_norm, a.side, 1.0 if a.act_type == 'tendon' else 0.0, 1.0 if a.act_type == 'joint' else 0.0]
            )
            lo.append(a.min_cmd)
            hi.append(a.max_cmd)
            anc_loc.append(tuple(getattr(a, 'anchor_local', (0.0, 0.0, 0.0))))
            act_body_ids.append(int(getattr(a, 'body_id', -1)))
        self._meta = torch.tensor(meta, device=self.device, dtype=torch.float32)  # (N_act, 4)
        self._act_anchor_loc = torch.tensor(anc_loc, device=self.device, dtype=dtype)
        self._act_body_ids = torch.tensor(act_body_ids, device=self.device, dtype=torch.long)
        self._cmd_lo = torch.tensor(lo, device=self.device, dtype=dtype)
        self._cmd_hi = torch.tensor(hi, device=self.device, dtype=dtype)
        self._cmd_mid = 0.5 * (self._cmd_lo + self._cmd_hi)
        self._cmd_half = (0.5 * (self._cmd_hi - self._cmd_lo)).clamp_min(1e-6)

        # Precompute site side signs (+1 left y>0, -1 right y<0) for wall_side EstNet target
        if graph.contact_sites:
            s_sides = [
                1.0 if s.local_pos[1] > 1e-4 else (-1.0 if s.local_pos[1] < -1e-4 else 0.0)
                for s in graph.contact_sites
            ]
            self._site_side_sign = torch.tensor(s_sides, device=self.device, dtype=dtype)
        else:
            self._site_side_sign = torch.zeros((0,), device=self.device, dtype=dtype)

        free_masses = [float(b.mass_kg) for b in graph.bodies if not b.fixed]
        self._total_mass_kg = max(sum(free_masses), 1e-3)
        self._has_fixed_base = any(b.fixed for b in graph.bodies)
        self._g_world_unit = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=dtype)

        free_idx = self.solver.free_body_ids if self.solver.n_free > 0 else torch.arange(self.solver.P, device=self.device)
        self._free_idx = free_idx
        if free_masses and len(free_masses) == int(free_idx.numel()):
            w_t = torch.tensor(free_masses, device=self.device, dtype=dtype)
            w_sum = float(w_t.sum().item())
            self._free_weights = w_t / max(w_sum, 1e-9) if w_sum > 1e-9 else torch.full_like(w_t, 1.0 / len(free_masses))
        else:
            self._free_weights = torch.full(
                (max(int(free_idx.numel()), 1),),
                1.0 / max(int(free_idx.numel()), 1),
                device=self.device,
                dtype=dtype,
            )

        # Rolling observation histories (FP32 for fast neural policy consumption)
        self.tok_hist = torch.zeros((self.batch, self.H, self.N_act, self.d_tok), device=self.device, dtype=torch.float32)
        self.glob_hist = torch.zeros((self.batch, self.H, self.d_glob), device=self.device, dtype=torch.float32)
        self.u_prev = torch.zeros((self.batch, self.N_act), device=self.device, dtype=dtype)
        self.a_prev = torch.zeros((self.batch, self.N_act), device=self.device, dtype=dtype)
        self.q_prev = torch.zeros((self.batch, self.N_act), device=self.device, dtype=dtype)
        self.dq_ema = torch.zeros((self.batch, self.N_act), device=self.device, dtype=dtype)
        self.cmd = torch.zeros((self.batch, 3), device=self.device, dtype=dtype)
        self.cmd[:, 0] = 1.0  # default forward command
        self.active_mask = torch.ones((self.batch, self.N_act), device=self.device, dtype=torch.bool)
        self.step_count = torch.zeros((self.batch,), device=self.device, dtype=torch.long)
        self._prev_arc_s = torch.zeros((self.batch,), device=self.device, dtype=dtype)
        self._last_v_arc = torch.zeros((self.batch,), device=self.device, dtype=dtype)
        self._mission_stage_idx = 0

        self._imu_body_idx = 0 if len(graph.bodies) == 1 else (1 if graph.bodies[0].fixed else 0)
        self._tip_body_idx = self.solver.P - 1
        if self.task_spec.tip_body_or_node_ref is not None:
            self._tip_ref_idx = int(min(self.task_spec.tip_body_or_node_ref, self.solver.D - 1))
        elif any(b.body_b < 0 for b in graph.beams) and self.solver.D > self.solver.P:
            self._tip_ref_idx = self.solver.D - 1
        else:
            self._tip_ref_idx = self.solver.P - 1

        # Snapshot baseline physical parameters for optional per-reset domain randomization
        self._base_body_mass = (
            self.solver.body_mass[0].clone() if hasattr(self.solver, 'body_mass') else None
        )
        if hasattr(self.solver, '_site_muf') and self.solver.n_sites > 0:
            self._base_site_muf = self.solver._site_muf[0].clone()
            self._base_site_mur = self.solver._site_mur[0].clone()
            self._base_site_mul = self.solver._site_mul[0].clone()
            self._base_site_roll = self.solver._site_roll[0].clone()
            self._base_site_clutch = self.solver._site_clutch_drag[0].clone()
        else:
            self._base_site_muf = None

        up = torch.tensor(self.safety_cfg.up_axis_body, device=self.device, dtype=dtype)
        self._up_axis_t = up / torch.linalg.vector_norm(up).clamp_min(1e-9)
        self._free_body_mask = torch.tensor(
            [0.0 if b.fixed else 1.0 for b in graph.bodies],
            device=self.device,
            dtype=dtype,
        )
        rom_beam_ids: set[int] = set()
        for rom in getattr(self.solver, 'rom_bundles', ()):
            rom_beam_ids.update(int(idx) for idx in rom.spec.beam_indices)
        free_node_list = [0.0 if b.fixed else 1.0 for b in graph.bodies]
        if self.solver.D > self.solver.P:
            int_list: list[float] = []
            for sid, bm in enumerate(graph.beams):
                if sid in rom_beam_ids:
                    continue
                has_free = (not graph.bodies[bm.body_a].fixed) or (
                    bm.body_b >= 0 and not graph.bodies[bm.body_b].fixed
                )
                n_int_b = int(bm.n_elem) if bm.body_b < 0 else max(int(bm.n_elem) - 1, 0)
                int_list.extend([1.0 if has_free else 0.0] * n_int_b)
            if len(int_list) == self.solver.D - self.solver.P:
                free_node_list.extend(int_list)
            else:
                free_node_list.extend([1.0] * (self.solver.D - self.solver.P))
        self._free_node_mask = torch.tensor(free_node_list, device=self.device, dtype=dtype)

        self._torso_rear_idx = next((i for i, b in enumerate(graph.bodies) if b.name == 'torso_rear'), None)
        pad_ids = [i for i, s in enumerate(graph.contact_sites) if ('belly_pad' in s.name or 'knee_' in s.name)]
        self._quad_pad_site_ids = torch.tensor(pad_ids, device=self.device, dtype=torch.long) if pad_ids else None
        self._cached_obj_idx: int | None = next(
            (
                i
                for i, b in enumerate(graph.bodies)
                if b.name == 'grasp_object' or 'grasp_object' in getattr(b, 'tags', ())
            ),
            None,
        )

        rest_com = (self.solver.rest[:1, self._free_idx, :3] * self._free_weights[None, :, None]).sum(
            dim=1, keepdim=True
        )
        rest_arc0 = torch.nan_to_num(self.solver.world.query(rest_com).arc_s[0, 0], nan=0.0, posinf=0.0, neginf=0.0)
        self._rest_arc_s0 = rest_arc0
        self._rest_arc_s = rest_arc0.expand(self.batch)

        q_imu0 = self.solver.rest[:1, self._imu_body_idx, 3:]
        grav_b0 = torch.nan_to_num(
            quat_rotate(quat_conj(q_imu0), self._g_world_unit[None]), nan=0.0, posinf=0.0, neginf=0.0
        )
        self._rest_grav_b0 = grav_b0
        if self.N_act > 0:
            u_init0 = (
                ((-self._cmd_mid[None]) / self._cmd_half[None]).clamp(-1.0, 1.0)
                if self.sync_u_prev_on_reset
                else torch.zeros((1, self.N_act), device=self.device, dtype=dtype)
            )
            q_norm0 = ((-self._cmd_mid[None]) / self._cmd_half[None]).clamp(-2.0, 2.0)
            z0 = torch.zeros_like(q_norm0)
            dyn0 = torch.nan_to_num(
                torch.stack((q_norm0, z0, z0, u_init0), dim=-1).float(), nan=0.0, posinf=2.0, neginf=-2.0
            )
            meta0 = self._meta[None]
            if self.include_spatial_tokens:
                self._rest_tf0 = torch.cat((meta0, dyn0, self._spatial_token_coords(self.solver.rest[:1])), dim=-1)
            else:
                self._rest_tf0 = torch.cat((meta0, dyn0), dim=-1)
        else:
            self._rest_tf0 = torch.zeros((1, 0, self.d_tok), device=self.device, dtype=torch.float32)

        zero3_f = torch.zeros((1, 3), device=self.device, dtype=torch.float32)
        self._rest_gf0_sens = torch.nan_to_num(
            torch.cat((zero3_f, grav_b0.clamp(-1.0, 1.0).float()), dim=-1), nan=0.0, posinf=0.0, neginf=0.0
        )
        z_com0 = self.solver.rest[:1, self._free_idx, 2].mean(dim=1).clamp(-2.0, 5.0)
        upright0 = (-grav_b0[:, 2]).clamp(-1.0, 1.0)
        zero1 = torch.zeros((1,), device=self.device, dtype=dtype)
        one1 = torch.ones((1,), device=self.device, dtype=dtype)
        fixed1 = torch.full((1,), 1.0 if self._has_fixed_base else 0.0, device=self.device, dtype=dtype)
        self._rest_priv0 = torch.nan_to_num(
            torch.cat(
                (
                    torch.zeros((1, 6), device=self.device, dtype=dtype),
                    torch.stack((z_com0, upright0, zero1, zero1, zero1, zero1, zero1, one1, fixed1, zero1), dim=-1),
                ),
                dim=-1,
            ).float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        lat_lo = max(0, int(self.dr_spec.action_latency_steps_range[0]))
        lat_hi = max(lat_lo, int(self.dr_spec.action_latency_steps_range[1]))
        self._max_action_latency = lat_hi
        self._delay_slots = lat_hi + 1
        self._cmd_delay_buf = torch.zeros(
            (self.batch, self._delay_slots, self.N_act),
            device=self.device,
            dtype=dtype,
        )
        self._delay_cursor = torch.zeros((self.batch,), device=self.device, dtype=torch.long)
        self._env_latency_steps = torch.zeros((self.batch,), device=self.device, dtype=torch.long)
        self._env_arange = torch.arange(self.batch, device=self.device, dtype=torch.long)

    def set_failed_actuators(self, active_mask: torch.Tensor) -> None:
        """Disable arbitrary actuators (False = jammed/unpowered) for live fault-tolerance tests."""
        mask = active_mask.to(device=self.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask[None].expand(self.batch, -1).clone()
        self.active_mask = mask

    def sample_actuator_faults(
        self,
        fault_prob: float,
        max_faults: int = 1,
        env_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample random actuator fault masks (keeping >= 2 healthy actuators per env)."""
        if env_mask is None:
            env_mask = torch.ones((self.batch,), device=self.device, dtype=torch.bool)
        else:
            env_mask = env_mask.to(device=self.device, dtype=torch.bool)
        max_allowed = min(int(max_faults), max(0, self.N_act - 2))
        if generator is None:
            if float(fault_prob) <= 0.0 or max_allowed <= 0:
                self.active_mask.copy_(
                    torch.where(env_mask[:, None], torch.ones_like(self.active_mask), self.active_mask)
                )
                return self.active_mask.clone()
            apply_fault = env_mask & (torch.rand((self.batch,), device=self.device) < float(fault_prob))
            ranks = torch.rand((self.batch, self.N_act), device=self.device).argsort(dim=-1)
            if max_allowed == 1:
                k_vec = torch.ones((self.batch,), device=self.device, dtype=torch.long)
            else:
                k_vec = torch.randint(1, max_allowed + 1, (self.batch,), device=self.device, dtype=torch.long)
            fault_act = (ranks < k_vec[:, None]) & apply_fault[:, None]
            self.active_mask.copy_(torch.where(env_mask[:, None], ~fault_act, self.active_mask))
            return self.active_mask.clone()

        if not bool(env_mask.any().item()):
            return self.active_mask.clone()

        self.active_mask[env_mask] = True
        if fault_prob <= 0.0 or max_allowed <= 0:
            return self.active_mask.clone()

        ids = torch.where(env_mask)[0].tolist()
        for b in ids:
            r = float(torch.rand((), generator=generator).item())
            if r < float(fault_prob):
                k = 1 if max_allowed == 1 else int(torch.randint(1, max_allowed + 1, (), generator=generator).item())
                perm = torch.randperm(self.N_act, generator=generator)[:k]
                self.active_mask[b, perm] = False
        return self.active_mask.clone()

    def _apply_domain_rand(self, env_mask: torch.Tensor, *, fast_gpu: bool = False) -> None:
        if not self.dr_spec.enabled:
            return
        if not fast_gpu and not bool(env_mask.any().item()):
            return

        if fast_gpu:
            def _sample_full(r: tuple[float, float]) -> torch.Tensor:
                lo, hi = float(r[0]), float(r[1])
                if lo == hi:
                    return torch.full((self.batch,), lo, device=self.device, dtype=self.dtype)
                return torch.empty((self.batch,), device=self.device, dtype=self.dtype).uniform_(lo, hi)

            ms_full = _sample_full(self.dr_spec.mass_scale_range)
            mu_full = _sample_full(self.dr_spec.mu_scale_range)
            rl_full = _sample_full(self.dr_spec.rolling_scale_range)
            cd_full = (
                _sample_full(self.dr_spec.clutch_drag_range)
                if self.dr_spec.clutch_drag_range is not None
                else None
            )
            bs_full = _sample_full(self.dr_spec.beam_stiffness_scale_range)
            ts_full = _sample_full(self.dr_spec.tendon_stiffness_scale_range)
            td_full = _sample_full(self.dr_spec.tendon_slack_delta_range)
            kp_full = _sample_full(self.dr_spec.joint_kp_scale_range)
            kd_full = _sample_full(self.dr_spec.joint_kd_scale_range)
            if self._max_action_latency > 0:
                lat_lo = max(0, int(self.dr_spec.action_latency_steps_range[0]))
                lat_hi = max(lat_lo, int(self.dr_spec.action_latency_steps_range[1]))
                lat_s = (
                    torch.full((self.batch,), lat_lo, device=self.device, dtype=torch.long)
                    if lat_lo == lat_hi
                    else torch.randint(lat_lo, lat_hi + 1, (self.batch,), device=self.device, dtype=torch.long)
                )
                self._env_latency_steps.copy_(torch.where(env_mask, lat_s, self._env_latency_steps))
            if hasattr(self.solver, 'apply_domain_rand'):
                self.solver.apply_domain_rand(
                    env_mask,
                    mass_scale=ms_full,
                    mu_scale=mu_full,
                    rolling_scale=rl_full,
                    clutch_drag=cd_full,
                    beam_stiffness_scale=bs_full,
                    tendon_stiffness_scale=ts_full,
                    tendon_slack_delta=td_full,
                    joint_kp_scale=kp_full,
                    joint_kd_scale=kd_full,
                )
                return
            ids = torch.where(env_mask)[0]
        else:
            ids = torch.where(env_mask)[0]
            nb = int(ids.numel())

            def _sample_full(r: tuple[float, float], fill_val: float) -> torch.Tensor:
                full = torch.full((self.batch,), float(fill_val), device=self.device, dtype=self.dtype)
                lo, hi = float(r[0]), float(r[1])
                full[ids] = (
                    torch.full((nb,), lo, device=self.device, dtype=self.dtype)
                    if lo == hi
                    else torch.empty((nb,), device=self.device, dtype=self.dtype).uniform_(lo, hi)
                )
                return full

            ms_full = _sample_full(self.dr_spec.mass_scale_range, 1.0)
            mu_full = _sample_full(self.dr_spec.mu_scale_range, 1.0)
            rl_full = _sample_full(self.dr_spec.rolling_scale_range, 1.0)
            cd_full = (
                _sample_full(self.dr_spec.clutch_drag_range, 0.0)
                if self.dr_spec.clutch_drag_range is not None
                else None
            )
            bs_full = _sample_full(self.dr_spec.beam_stiffness_scale_range, 1.0)
            ts_full = _sample_full(self.dr_spec.tendon_stiffness_scale_range, 1.0)
            td_full = _sample_full(self.dr_spec.tendon_slack_delta_range, 0.0)
            kp_full = _sample_full(self.dr_spec.joint_kp_scale_range, 1.0)
            kd_full = _sample_full(self.dr_spec.joint_kd_scale_range, 1.0)
            if self._max_action_latency > 0:
                lat_lo = max(0, int(self.dr_spec.action_latency_steps_range[0]))
                lat_hi = max(lat_lo, int(self.dr_spec.action_latency_steps_range[1]))
                self._env_latency_steps[ids] = (
                    torch.full((nb,), lat_lo, device=self.device, dtype=torch.long)
                    if lat_lo == lat_hi
                    else torch.randint(lat_lo, lat_hi + 1, (nb,), device=self.device, dtype=torch.long)
                )

            if hasattr(self.solver, 'apply_domain_rand'):
                self.solver.apply_domain_rand(
                    env_mask,
                    mass_scale=ms_full,
                    mu_scale=mu_full,
                    rolling_scale=rl_full,
                    clutch_drag=cd_full,
                    beam_stiffness_scale=bs_full,
                    tendon_stiffness_scale=ts_full,
                    tendon_slack_delta=td_full,
                    joint_kp_scale=kp_full,
                    joint_kd_scale=kd_full,
                )
                return

        if self._base_body_mass is not None and hasattr(self.solver, 'body_mass'):
            self.solver.body_mass[ids] = self._base_body_mass[None] * ms_full[ids, None, None, None]
        if self._base_site_muf is not None:
            self.solver._site_muf[ids] = self._base_site_muf[None] * mu_full[ids, None]
            self.solver._site_mur[ids] = self._base_site_mur[None] * mu_full[ids, None]
            self.solver._site_mul[ids] = self._base_site_mul[None] * mu_full[ids, None]
            self.solver._site_roll[ids] = self._base_site_roll[None] * rl_full[ids, None]
            if cd_full is not None:
                self.solver._site_clutch_drag[ids] = cd_full[ids, None]

    def _weighted_com(self) -> torch.Tensor:
        pos = self.solver.x[:, self._free_idx, :3]  # (B, F, 3)
        com = (pos * self._free_weights[None, :, None]).sum(dim=1, keepdim=True)
        return torch.nan_to_num(com, nan=0.0, posinf=0.0, neginf=0.0)

    def _query_com_arc(self) -> torch.Tensor:
        com = self._weighted_com()  # (B, 1, 3)
        arc = self.solver.world.query(com).arc_s[:, 0]
        return torch.nan_to_num(arc, nan=0.0, posinf=0.0, neginf=0.0)

    def _imu_kinematics(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.batch
        ib = self._imu_body_idx
        q_imu = self.solver.x[:, ib, 3:]
        v_imu = self.solver.v[:, ib, :3]
        w_imu = self.solver.v[:, ib, 3:]
        q_inv = quat_conj(q_imu)
        vel_b = quat_rotate(q_inv, v_imu)
        omega_b = quat_rotate(q_inv, w_imu)
        grav_b = quat_rotate(q_inv, self._g_world_unit[None].expand(B, 3))
        return (
            torch.nan_to_num(vel_b, nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(omega_b, nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(grav_b, nan=0.0, posinf=0.0, neginf=0.0),
        )

    def _spatial_token_coords(self, x_tensor: torch.Tensor | None = None) -> torch.Tensor:
        x_src = self.solver.x if x_tensor is None else x_tensor
        B, N = int(x_src.shape[0]), self.N_act
        if N == 0:
            return torch.zeros((B, 0, 3), device=self.device, dtype=torch.float32)
        ib = self._imu_body_idx
        x_imu = x_src[:, ib, :3]
        q_inv = quat_conj(x_src[:, ib, 3:])
        valid = (self._act_body_ids >= 0) & (self._act_body_ids < self.solver.P)
        safe_ids = self._act_body_ids.clamp(0, max(self.solver.P - 1, 0))
        b_pos = x_src[:, safe_ids, :3]
        b_q = x_src[:, safe_ids, 3:]
        anc_exp = self._act_anchor_loc[None].expand(B, N, 3)
        anc_w = b_pos + quat_rotate(b_q.reshape(-1, 4), anc_exp.reshape(-1, 3)).reshape(B, N, 3)
        rel_w = anc_w - x_imu[:, None, :]
        rel_imu = quat_rotate(q_inv[:, None, :].expand(B, N, 4).reshape(-1, 4), rel_w.reshape(-1, 3)).reshape(B, N, 3)
        coords = torch.where(valid[None, :, None], rel_imu, anc_exp).clamp(-2.0, 2.0)
        return torch.nan_to_num(coords, nan=0.0, posinf=2.0, neginf=-2.0).float()

    def _build_frame(
        self,
        imu: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        *,
        return_clean_sens: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        B, N = self.batch, self.N_act
        q_norm = ((self.solver.act_state - self._cmd_mid) / self._cmd_half).clamp(-2.0, 2.0)
        q_err_norm = ((self.solver.act_target - self.solver.act_state) / self._cmd_half).clamp(-2.0, 2.0)
        dq_norm = (self.dq_ema / 6.0).clamp(-2.0, 2.0)
        if self.dr_spec.enabled and self.dr_spec.joint_noise_std > 0.0:
            q_norm = (q_norm + self.dr_spec.joint_noise_std * torch.randn_like(q_norm)).clamp(-2.0, 2.0)
        dyn = torch.stack((q_norm, dq_norm, q_err_norm, self.u_prev), dim=-1).float()  # (B, N, 4)
        dyn = torch.nan_to_num(dyn, nan=0.0, posinf=2.0, neginf=-2.0)
        meta_exp = self._meta[None].expand(B, N, 4)
        if self.include_spatial_tokens:
            tok_frame = torch.cat((meta_exp, dyn, self._spatial_token_coords()), dim=-1)
        else:
            tok_frame = torch.cat((meta_exp, dyn), dim=-1)  # (B, N, 8)

        task_obs = (
            self.task_spec.query_task_obs(self)
            if self.task_spec.extra_glob_dim > 0
            else torch.zeros((B, 0), device=self.device, dtype=torch.float32)
        )
        _, omega_b, grav_b = self._imu_kinematics() if imu is None else imu
        clean_sens = torch.nan_to_num(
            torch.cat((omega_b.clamp(-20.0, 20.0), grav_b.clamp(-1.0, 1.0)), dim=-1).float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        omega_obs, grav_obs = omega_b, grav_b
        if self.dr_spec.enabled:
            if self.dr_spec.gyro_noise_std > 0.0:
                omega_obs = omega_obs + self.dr_spec.gyro_noise_std * torch.randn_like(omega_obs)
            if self.dr_spec.grav_noise_std > 0.0:
                grav_obs = grav_obs + self.dr_spec.grav_noise_std * torch.randn_like(grav_obs)
                grav_obs = grav_obs / torch.linalg.vector_norm(grav_obs, dim=-1, keepdim=True).clamp_min(1e-6)
        base_glob = torch.cat((omega_obs.clamp(-20.0, 20.0), grav_obs.clamp(-1.0, 1.0), self.cmd), dim=-1).float()
        glob_frame = torch.cat((base_glob, task_obs), dim=-1) if task_obs.shape[-1] > 0 else base_glob
        glob_frame = torch.nan_to_num(glob_frame, nan=0.0, posinf=0.0, neginf=0.0)
        if return_clean_sens:
            return tok_frame, glob_frame, clean_sens
        return tok_frame, glob_frame

    def get_est_target(
        self,
        imu: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute 7D morphology-agnostic EstNet ground-truth targets ``[vx, vy, wz, wall_conf, wall_side, drag, slip]``."""
        rust_summary = getattr(self.solver, 'last_contact_summary', None)
        if getattr(self.solver, 'active_backend', 'python') == 'rust' and rust_summary is not None:
            return torch.nan_to_num(rust_summary.float(), nan=0.0, posinf=1.0, neginf=-1.0)
        vel_b, omega_b, _ = self._imu_kinematics() if imu is None else imu
        vx = vel_b[:, 0].clamp(-3.0, 3.0)
        vy = vel_b[:, 1].clamp(-3.0, 3.0)
        wz = omega_b[:, 2].clamp(-6.0, 6.0)

        weight_n = self._total_mass_kg * 9.81
        if self.solver.n_sites > 0:
            normals = torch.nan_to_num(self.solver.last_site_normal, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            n_sum = normals.sum(dim=-1)
            wall_conf = torch.tanh(n_sum / max(weight_n, 1e-3))
            side_net = (normals * self._site_side_sign[None, :]).sum(dim=-1)
            wall_side = (side_net / n_sum.clamp_min(1e-3)).clamp(-1.0, 1.0)
        else:
            wall_conf = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
            wall_side = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)

        ten_load = (
            self.solver.tendon_tensions.abs().mean(dim=-1) / 40.0
            if self.solver.tendon_tensions.numel() > 0
            else torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        )
        jnt_load = (
            self.solver.joint_torques.abs().mean(dim=-1) / 2.5
            if self.solver.joint_torques.numel() > 0
            else torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        )
        drag = torch.tanh(ten_load + jnt_load).clamp(0.0, 1.0)

        q_err = ((self.solver.act_target - self.solver.act_state) / self._cmd_half).abs().mean(dim=-1)
        slip = torch.tanh(0.5 * q_err).clamp(0.0, 1.0)
        out = torch.stack((vx, vy, wz, wall_conf, wall_side, drag, slip), dim=-1).float()
        return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)

    def get_privileged_obs(
        self,
        imu: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        v_arc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute fixed-width 16D morphology-invariant privileged critic observation."""
        vel_b, omega_b, grav_b = self._imu_kinematics() if imu is None else imu
        z_com = self.solver.x[:, self._free_idx, 2].mean(dim=1).clamp(-2.0, 5.0)
        upright = (-grav_b[:, 2]).clamp(-1.0, 1.0)

        weight_n = self._total_mass_kg * 9.81
        if self.solver.n_sites > 0:
            normals = torch.nan_to_num(self.solver.last_site_normal, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            n_norm = (normals.sum(dim=-1) / max(weight_n, 1e-3)).clamp(0.0, 10.0)
            contact_frac = (normals > 0.05).to(dtype=self.dtype).mean(dim=-1)
        else:
            n_norm = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
            contact_frac = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)

        ten_mean = (
            (self.solver.tendon_tensions.abs().mean(dim=-1) / 50.0).clamp(0.0, 10.0)
            if self.solver.tendon_tensions.numel() > 0
            else torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        )
        jnt_mean = (
            (self.solver.joint_torques.abs().mean(dim=-1) / 3.0).clamp(0.0, 10.0)
            if self.solver.joint_torques.numel() > 0
            else torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        )
        v_arc_val = (self._last_v_arc if v_arc is None else v_arc).clamp(-5.0, 5.0)
        act_frac = self.active_mask.to(dtype=self.dtype).mean(dim=-1)
        fixed_flag = torch.full((self.batch,), 1.0 if self._has_fixed_base else 0.0, device=self.device, dtype=self.dtype)
        sc_e = torch.nan_to_num(self.solver.last_self_contact_energy, nan=0.0).clamp(0.0, 10.0)

        priv = torch.cat(
            (
                vel_b.clamp(-5.0, 5.0),
                omega_b.clamp(-15.0, 15.0),
                torch.stack(
                    (z_com, upright, n_norm, contact_frac, ten_mean, jnt_mean, v_arc_val, act_frac, fixed_flag, sc_e),
                    dim=-1,
                ),
            ),
            dim=-1,
        ).float()
        return torch.nan_to_num(priv, nan=0.0, posinf=0.0, neginf=0.0)

    def _reset_solver_subset(self, mask: torch.Tensor) -> None:
        if hasattr(self.solver, 'reset_envs'):
            self.solver.reset_envs(mask)
            return
        if bool(mask.all().item()):
            self.solver.reset()
            return
        s = self.solver
        s.x[mask] = s.rest[mask]
        s.v[mask] = 0.0
        s.act_state[mask] = 0.0
        s.act_target[mask] = 0.0
        s.tendon_tensions[mask] = 0.0
        s.joint_torques[mask] = 0.0
        s.last_site_normal[mask] = 0.0
        if hasattr(s, 'last_body_col_force'):
            s.last_body_col_force[mask] = 0.0
        s.last_self_contact_energy[mask] = 0.0
        s.contact_state.rut[mask] = 0.0
        s.contact_state.memory[mask] = 0.0
        s.contact_state.spin[mask] = 0.0
        s.contact_state.angle[mask] = 0.0
        s.contact_state.ratchet_play[mask] = 0.0
        if bool(torch.isfinite(s.x).all().item()) and bool(torch.isfinite(s.v).all().item()):
            s.failed.zero_()

    def reset(self, cmd: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.solver.reset()
        all_mask = torch.ones((self.batch,), device=self.device, dtype=torch.bool)
        self._apply_domain_rand(all_mask)
        if self.sync_u_prev_on_reset:
            self.u_prev.copy_(((self.solver.act_state - self._cmd_mid) / self._cmd_half).clamp(-1.0, 1.0))
        else:
            self.u_prev.zero_()
        self.a_prev.zero_()
        self.q_prev.copy_(self.solver.act_state)
        self.dq_ema.zero_()
        self.step_count.zero_()
        self._last_v_arc.zero_()
        self._mission_stage_idx = 0
        if self._max_action_latency > 0:
            init_tgt = self._cmd_mid + self.u_prev * self._cmd_half
            self._cmd_delay_buf.copy_(init_tgt[:, None, :].expand(-1, self._delay_slots, -1))
            self._delay_cursor.zero_()
        if cmd is not None:
            c = torch.as_tensor(cmd, device=self.device, dtype=self.dtype)
            if c.ndim == 1:
                c = c[None].expand(self.batch, -1)
            self.cmd.copy_(c)
        self._prev_arc_s = self._query_com_arc()
        tf, gf = self._build_frame()
        self.tok_hist.copy_(tf[:, None].expand(-1, self.H, -1, -1))
        self.glob_hist.copy_(gf[:, None].expand(-1, self.H, -1))
        return self.tok_hist.clone(), self.glob_hist.clone(), self.active_mask.clone()

    def reset_done(
        self,
        done_mask: torch.Tensor,
        cmd: torch.Tensor | None = None,
        *,
        fast_gpu: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized partial reset for only the environments where ``done_mask`` is True."""
        mask = done_mask.to(device=self.device, dtype=torch.bool)
        if fast_gpu:
            self._reset_solver_subset(mask)
            self._apply_domain_rand(mask, fast_gpu=True)
            m1 = mask[:, None]
            u_init = (
                ((self.solver.act_state - self._cmd_mid) / self._cmd_half).clamp(-1.0, 1.0)
                if self.sync_u_prev_on_reset
                else torch.zeros_like(self.u_prev)
            )
            self.u_prev.copy_(torch.where(m1, u_init, self.u_prev))
            self.a_prev.masked_fill_(m1, 0.0)
            self.q_prev.copy_(torch.where(m1, self.solver.act_state, self.q_prev))
            self.dq_ema.masked_fill_(m1, 0.0)
            self.step_count.masked_fill_(mask, 0)
            self._last_v_arc.masked_fill_(mask, 0.0)
            if self._max_action_latency > 0:
                init_tgt = self._cmd_mid + self.u_prev * self._cmd_half
                self._cmd_delay_buf.copy_(
                    torch.where(mask[:, None, None], init_tgt[:, None, :], self._cmd_delay_buf)
                )
                self._delay_cursor.masked_fill_(mask, 0)
            if cmd is not None:
                c = torch.as_tensor(cmd, device=self.device, dtype=self.dtype)
                if c.ndim == 1:
                    c = c[None].expand(self.batch, -1)
                self.cmd.copy_(torch.where(m1, c, self.cmd))
            self._prev_arc_s.copy_(torch.where(mask, self._rest_arc_s, self._prev_arc_s))
            tf_r = self._rest_tf0.expand(self.batch, -1, -1)
            if self.dr_spec.enabled and self.dr_spec.joint_noise_std > 0.0 and self.N_act > 0:
                tf_r = tf_r.clone()
                tf_r[..., 4] = (tf_r[..., 4] + self.dr_spec.joint_noise_std * torch.randn_like(tf_r[..., 4])).clamp(
                    -2.0, 2.0
                )
            if self.dr_spec.enabled and (self.dr_spec.gyro_noise_std > 0.0 or self.dr_spec.grav_noise_std > 0.0):
                omega_r = (
                    self.dr_spec.gyro_noise_std
                    * torch.randn((self.batch, 3), device=self.device, dtype=self.dtype)
                    if self.dr_spec.gyro_noise_std > 0.0
                    else torch.zeros((self.batch, 3), device=self.device, dtype=self.dtype)
                )
                grav_r = self._rest_grav_b0.expand(self.batch, 3)
                if self.dr_spec.grav_noise_std > 0.0:
                    grav_r = grav_r + self.dr_spec.grav_noise_std * torch.randn_like(grav_r)
                    grav_r = grav_r / torch.linalg.vector_norm(grav_r, dim=-1, keepdim=True).clamp_min(1e-6)
                base_gf = torch.cat(
                    (omega_r.clamp(-20.0, 20.0), grav_r.clamp(-1.0, 1.0), self.cmd), dim=-1
                ).float()
            else:
                base_gf = torch.cat((self._rest_gf0_sens.expand(self.batch, -1), self.cmd.float()), dim=-1)
            if self.task_spec.extra_glob_dim > 0:
                gf_r = torch.cat((base_gf, self.task_spec.query_task_obs(self)), dim=-1)
            else:
                gf_r = base_gf
            gf_r = torch.nan_to_num(gf_r, nan=0.0, posinf=0.0, neginf=0.0)
            self.tok_hist.copy_(
                torch.where(mask[:, None, None, None], tf_r[:, None].expand(-1, self.H, -1, -1), self.tok_hist)
            )
            self.glob_hist.copy_(
                torch.where(mask[:, None, None], gf_r[:, None].expand(-1, self.H, -1), self.glob_hist)
            )
            return self.tok_hist.clone(), self.glob_hist.clone(), self.active_mask.clone()

        if not bool(mask.any().item()):
            return self.tok_hist.clone(), self.glob_hist.clone(), self.active_mask.clone()
        if bool(mask.all().item()):
            return self.reset(cmd=cmd)

        self._reset_solver_subset(mask)
        self._apply_domain_rand(mask)
        if self.sync_u_prev_on_reset:
            self.u_prev[mask] = ((self.solver.act_state[mask] - self._cmd_mid) / self._cmd_half).clamp(-1.0, 1.0)
        else:
            self.u_prev[mask] = 0.0
        self.a_prev[mask] = 0.0
        self.q_prev[mask] = self.solver.act_state[mask]
        self.dq_ema[mask] = 0.0
        self.step_count[mask] = 0
        self._last_v_arc[mask] = 0.0
        if self._max_action_latency > 0:
            init_tgt = self._cmd_mid + self.u_prev[mask] * self._cmd_half
            self._cmd_delay_buf[mask] = init_tgt[:, None, :]
            self._delay_cursor[mask] = 0
        if cmd is not None:
            c = torch.as_tensor(cmd, device=self.device, dtype=self.dtype)
            if c.ndim == 1:
                self.cmd[mask] = c[None]
            elif c.shape[0] == self.batch:
                self.cmd[mask] = c[mask]
            else:
                self.cmd[mask] = c

        arc_all = self._query_com_arc()
        self._prev_arc_s[mask] = arc_all[mask]
        tf, gf = self._build_frame()
        self.tok_hist[mask] = tf[mask, None].expand(-1, self.H, -1, -1)
        self.glob_hist[mask] = gf[mask, None].expand(-1, self.H, -1)
        return self.tok_hist.clone(), self.glob_hist.clone(), self.active_mask.clone()

    def _compute_step_core(
        self,
        action_delta: torch.Tensor,
        *,
        delta_scale: float = 0.50,
        fast_gpu: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        a = torch.as_tensor(action_delta, device=self.device, dtype=self.dtype)
        a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        if a.ndim == 1:
            a = a[None].expand(self.batch, -1)
        u_next = (self.u_prev + float(delta_scale) * a).clamp(-1.0, 1.0)
        # Jammed/failed actuators hold previous state
        u_eff = torch.where(self.active_mask, u_next, self.u_prev)
        if self.dr_spec.enabled and float(self.dr_spec.action_noise_std) > 0.0:
            noise = torch.randn_like(u_eff) * float(self.dr_spec.action_noise_std)
            u_applied = torch.where(self.active_mask, (u_next + noise).clamp(-1.0, 1.0), self.u_prev)
        else:
            u_applied = u_eff
        raw_tgt = self._cmd_mid + u_applied * self._cmd_half
        action_delta_diff = (a - self.a_prev).square().mean(dim=-1)
        self.a_prev.copy_(a)
        self.u_prev.copy_(u_eff)

        if self._max_action_latency > 0:
            cur = self._delay_cursor
            self._cmd_delay_buf[self._env_arange, cur] = raw_tgt
            read_idx = (cur - self._env_latency_steps) % self._delay_slots
            exec_tgt = self._cmd_delay_buf[self._env_arange, read_idx]
            self._delay_cursor.copy_((cur + 1) % self._delay_slots)
        else:
            exec_tgt = raw_tgt

        self.solver.step(exec_tgt, steps=self.substeps_per_policy)
        self.step_count.add_(1)

        if (
            self.dr_spec.enabled
            and int(self.dr_spec.push_interval_steps) > 0
            and float(self.dr_spec.push_vel_xy_range) > 0.0
            and self.solver.n_free > 0
        ):
            interval = int(self.dr_spec.push_interval_steps)
            push_mask = (self.step_count > 0) & ((self.step_count % interval) == 0)
            mag = float(self.dr_spec.push_vel_xy_range)
            dv = torch.empty((self.batch, 1, 2), device=self.device, dtype=self.dtype).uniform_(-mag, mag)
            dv = dv * push_mask.to(dtype=self.dtype)[:, None, None]
            self.solver.v[:, :, :2].add_(dv * self._free_node_mask[None, :, None])

        solver_fail_mask = getattr(self.solver, 'failed_mask', None)
        if (
            fast_gpu
            and solver_fail_mask is not None
            and solver_fail_mask.shape == (self.batch,)
            and getattr(self.solver, 'active_backend', '') == 'gpu_nvrtc'
        ):
            per_env_fail = solver_fail_mask.to(device=self.device, dtype=torch.bool)
            state_finite = ~per_env_fail
            any_failed_flag = False
        else:
            state_finite = (
                torch.isfinite(self.solver.x).all(dim=(1, 2))
                & torch.isfinite(self.solver.v).all(dim=(1, 2))
                & torch.isfinite(self.solver.act_state).all(dim=1)
            )
            if fast_gpu and solver_fail_mask is not None and solver_fail_mask.shape == (self.batch,):
                per_env_fail = solver_fail_mask.to(device=self.device, dtype=torch.bool)
                any_failed_flag = False
            else:
                solver_failed_flag = bool(self.solver.failed.item())
                all_finite = bool(state_finite.all().item())
                if solver_fail_mask is not None and solver_fail_mask.shape == (self.batch,):
                    per_env_fail = solver_fail_mask.to(device=self.device, dtype=torch.bool)
                else:
                    per_env_fail = torch.full(
                        (self.batch,),
                        bool(solver_failed_flag and all_finite),
                        device=self.device,
                        dtype=torch.bool,
                    )
                any_failed_flag = bool(solver_failed_flag or (not all_finite))

        dq_inst = (self.solver.act_state - self.q_prev) / max(self.policy_dt, 1e-6)
        dq_inst = torch.nan_to_num(dq_inst, nan=0.0, posinf=0.0, neginf=0.0).clamp(-50.0, 50.0)
        self.dq_ema.mul_(0.65).add_(0.35 * dq_inst)
        self.q_prev.copy_(self.solver.act_state)

        arc_now = self._query_com_arc()
        v_arc = ((arc_now - self._prev_arc_s) / max(self.policy_dt, 1e-6)).clamp(-5.0, 5.0)
        self._prev_arc_s = arc_now
        self._last_v_arc = v_arc

        imu = self._imu_kinematics()
        vel_b, omega_b, grav_b = imu
        tilt = torch.acos((-(grav_b * self._up_axis_t).sum(dim=-1)).clamp(-1.0, 1.0))

        # Termination & truncation guards (batch-safe per-env detection)
        if self._has_fixed_base or self.safety_cfg.disable_tilt_check:
            terminated = (~state_finite) | per_env_fail
        else:
            flipped = tilt > self.max_tilt_rad
            terminated = (~state_finite) | flipped | per_env_fail
        truncated = (self.step_count >= self.max_episode_steps) & (~terminated)
        done = terminated | truncated

        tf, gf, next_glob_sens = self._build_frame(imu=imu, return_clean_sens=True)
        self.tok_hist = torch.roll(self.tok_hist, shifts=-1, dims=1)
        self.glob_hist = torch.roll(self.glob_hist, shifts=-1, dims=1)
        self.tok_hist[:, -1] = tf
        self.glob_hist[:, -1] = gf

        est_target = self.get_est_target(imu=imu)
        priv = self.get_privileged_obs(imu=imu, v_arc=v_arc)

        # Pluggable dense task reward
        reward = self.task_spec.compute_reward(
            self,
            action=a,
            action_delta_diff=action_delta_diff,
            v_arc=v_arc,
            vel_b=vel_b,
            grav_b=grav_b,
            omega_b=omega_b,
        )
        reward = torch.where(terminated, reward - 1.0, reward)
        reward = torch.nan_to_num(reward, nan=-1.0, posinf=5.0, neginf=-5.0).clamp(-5.0, 5.0)

        tilt_ratio = (
            torch.zeros_like(tilt, dtype=torch.float32)
            if (self._has_fixed_base or self.safety_cfg.disable_tilt_check)
            else (tilt.float() / max(self.max_tilt_rad, 1e-3)).clamp(0.0, 2.0)
        )
        sc_risk = torch.tanh(self.solver.last_self_contact_energy.float().clamp_min(0.0))
        risk_target = torch.where(
            terminated,
            torch.ones_like(tilt_ratio),
            (0.5 * tilt_ratio + 0.3 * est_target[:, 6] + 0.2 * sc_risk).clamp(0.0, 1.0),
        )

        info: dict[str, Any] = {
            'arc_s_m': arc_now,
            'v_arc_m_s': v_arc,
            'body_vel_m_s': vel_b,
            'tilt_rad': tilt,
            'failed': any_failed_flag,
            'failed_mask': per_env_fail | (~state_finite),
            'self_contact_energy': self.solver.last_self_contact_energy,
            'risk_target': risk_target,
            'task_name': self.task_spec.name,
            'mission_stage': int(getattr(self, '_mission_stage_idx', 0)),
            'terminated': terminated,
            'truncated': truncated,
            'time_outs': truncated,
            'done': done,
            'priv': priv,
            'est_target': est_target,
            'next_glob_sens': next_glob_sens,
            'step_count': self.step_count.clone(),
            'backend': self.active_backend,
        }
        return (
            reward,
            terminated,
            truncated,
            done,
            priv,
            est_target,
            next_glob_sens,
            v_arc,
            info,
        )

    def step_batch(
        self,
        action_delta: torch.Tensor,
        *,
        delta_scale: float = 0.50,
        auto_reset: bool = True,
        fast_gpu: bool = False,
    ) -> EnvStepOut:
        """Structured vectorized RL step returning pre-reset terminal obs and post-reset next obs."""
        reward, terminated, truncated, done, priv, est_target, next_glob_sens, _, info = self._compute_step_core(
            action_delta, delta_scale=delta_scale, fast_gpu=fast_gpu
        )
        term_tok = self.tok_hist.clone()
        term_glob = self.glob_hist.clone()
        term_priv = priv.clone()

        if auto_reset and (fast_gpu or bool(done.any().item())):
            obs = self.reset_done(done, fast_gpu=fast_gpu)
            if fast_gpu:
                priv_r = self._rest_priv0.expand(self.batch, -1)
                if self.N_act > 0:
                    priv_r = priv_r.clone()
                    priv_r[:, 13] = self.active_mask.float().mean(dim=-1)
                next_priv = torch.where(done[:, None], priv_r, priv)
            else:
                next_priv = self.get_privileged_obs()
            info['terminal_obs'] = (term_tok, term_glob, self.active_mask.clone())
            info['terminal_priv'] = term_priv
        else:
            obs = (self.tok_hist.clone(), self.glob_hist.clone(), self.active_mask.clone())
            next_priv = priv

        return EnvStepOut(
            obs=obs,
            priv=next_priv,
            est_target=est_target,
            next_glob_sens=next_glob_sens,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            done=done,
            terminal_tokens=term_tok,
            terminal_glob=term_glob,
            terminal_priv=term_priv,
            info=info,
        )

    def step(
        self,
        action_delta: torch.Tensor,
        *,
        delta_scale: float = 0.50,
        return_done: bool | None = None,
    ) -> tuple[Any, ...]:
        """Apply incremental normalized action in [-1, 1], advance physics, and return updated histories.

        Backward compatible by default (returns ``(obs, reward, info)``). Set ``return_done=True``
        on ``__init__`` or ``step(...)`` for Gymnasium-like 4-tuple ``(obs, reward, done, info)``.
        """
        out = self.step_batch(action_delta, delta_scale=delta_scale, auto_reset=self.auto_reset)
        use_4tuple = self.return_done if return_done is None else bool(return_done)
        if use_4tuple:
            return out.obs, out.reward, out.done, out.info
        return out.obs, out.reward, out.info

    def export_manifest(self, safety: SafetyConfig | None = None) -> dict[str, Any]:
        """Export hardware-agnostic RobotManifest dict for 1-hour real-robot onboarding."""
        return {
            'robot_name': self.graph.name,
            'n_actuators': self.N_act,
            'd_tok': self.d_tok,
            'd_glob': self.d_glob,
            'history_len': self.H,
            'policy_hz': round(1.0 / max(self.policy_dt, 1e-6), 2),
            'task_name': self.task_spec.name,
            'symmetry_group': self.graph.symmetry.name if self.graph.symmetry else None,
            'sparsity_route': self.solver.route,
            'physics_backend': self.active_backend,
            'actuators': [asdict(a) for a in self.graph.actuators],
            'safety': asdict(safety or self.safety_cfg),
        }
