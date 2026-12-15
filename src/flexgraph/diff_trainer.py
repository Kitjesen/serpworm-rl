"""Universal Differentiable SHAC Trainer & Millisecond GPU SysID for FlexGraph.

Powered by ``FlexGraphDiffGpuSolver`` (universal topology-driven NVRTC forward-tape +
analytical IFT reverse-mode adjoint), enabling:

  1. ``UniversalShacTrainer``: First-order analytic-gradient Short-Horizon Actor-Critic
     (SHAC, Xu et al. ICLR 2022) out-of-the-box on ANY ``RigidFlexGraph`` archetype
     (``TendonFinger`` tip-reaching, ``ContinuumArm`` 3D target tracking, ``SoftWalker`` /
     ``Snake`` / ``SerpWorm`` forward locomotion) with critic TD(lambda) bootstrapping,
     horizon gradient decay/clamping, and zero-NaN failed-env isolation.
  2. ``UniversalGpuSysId``: Parallel GPU multi-start system identification recovering
     unknown ``(beam_E_scale, body_mass_scale, contact_mu_scale, joint_kp_scale)`` across
     ``B`` simultaneous hypotheses in milliseconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Literal, Sequence

import torch
import torch.nn as nn

from flexgraph.diff_gpu import (
    DIFF_PARAM_NAMES,
    DiffFlexGraphState,
    FlexGraphDiffGpuSolver,
    quat_to_mat_diff,
)
from flexgraph.graph import RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld

__all__ = [
    'DEFAULT_SYSID_BOUNDS',
    'UniversalSysIdConfig',
    'UniversalSysIdResult',
    'UniversalGpuSysId',
    'UniversalShacConfig',
    'UniversalShacMetrics',
    'UniversalShacResult',
    'UniversalShacActor',
    'UniversalShacCritic',
    'UniversalShacTrainer',
    'compute_universal_obs',
]

DEFAULT_SYSID_BOUNDS: dict[str, tuple[float, float]] = {
    'beam_E_scale': (0.30, 2.50),
    'body_mass_scale': (0.40, 2.20),
    'contact_mu_scale': (0.25, 2.50),
    'joint_kp_scale': (0.30, 2.50),
}


def _halton_sequence(n: int, dim: int) -> torch.Tensor:
    """Deterministic low-discrepancy Halton sequence in ``(0, 1)^{n x dim}``."""
    primes = (2, 3, 5, 7, 11, 13, 17, 19)
    out = torch.empty((n, dim), dtype=torch.float64)
    for d in range(dim):
        base = primes[d]
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            out[i, d] = r
    return out


class _GradDecayClamp(torch.autograd.Function):
    """Identity forward; backward multiplies gradients by ``decay`` and clips per-env L2 norm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, decay: float, max_norm: float) -> torch.Tensor:
        ctx.decay = float(decay)
        ctx.max_norm = float(max_norm)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor | None):
        if g is None:
            return None, None, None
        g_clean = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) * ctx.decay
        if ctx.max_norm > 0.0 and g_clean.numel() > 0:
            flat = g_clean.reshape(g_clean.size(0), -1)
            n = flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (ctx.max_norm / n).clamp_max(1.0)
            g_clean = (flat * scale).reshape_as(g_clean)
        return g_clean, None, None


def _decay_clamp_state(state: DiffFlexGraphState, decay: float, max_norm: float) -> DiffFlexGraphState:
    return DiffFlexGraphState(
        x=_GradDecayClamp.apply(state.x, decay, max_norm),
        v=_GradDecayClamp.apply(state.v, decay, max_norm),
        act_state=_GradDecayClamp.apply(state.act_state, decay, max_norm),
        ten_tens=_GradDecayClamp.apply(state.ten_tens, decay, max_norm),
        rut=_GradDecayClamp.apply(state.rut, decay, max_norm),
        mem=_GradDecayClamp.apply(state.mem, decay, max_norm),
        spin=_GradDecayClamp.apply(state.spin, decay, max_norm),
        angle=_GradDecayClamp.apply(state.angle, decay, max_norm),
        play=_GradDecayClamp.apply(state.play, decay, max_norm),
    )


# ===========================================================================
# 1. Universal Millisecond Parallel GPU SysID (`UniversalGpuSysId`)
# ===========================================================================
@dataclass
class UniversalSysIdConfig:
    """Configuration for parallel multi-start GPU system identification."""

    n_hypotheses: int = 32
    param_names: tuple[str, ...] = DIFF_PARAM_NAMES
    bounds: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_SYSID_BOUNDS))
    max_iters: int = 35
    lr: float = 0.25
    lr_min_frac: float = 0.12
    grad_clip_norm: float = 10.0
    dt: float = 0.001
    dtype: torch.dtype = torch.float32

    # Loss weights (positions in mm, vel in cm/s, rotation in rad)
    w_pos: float = 1.0
    w_rot: float = 250.0
    w_vel: float = 0.08
    w_pos_vel: float = 0.05
    w_act: float = 0.50

    early_stop_rmse_mm: float = 0.002


@dataclass
class UniversalSysIdResult:
    """Best-fit physical parameters, residual RMSEs, and GPU wall-clock telemetry."""

    best_params: dict[str, float]
    best_params_tensor: torch.Tensor
    pos_rmse_mm: float
    rot_rmse_deg: float
    initial_loss: float
    best_loss: float
    elapsed_ms: float
    iterations: int
    n_hypotheses: int
    best_hypothesis_idx: int
    loss_history: list[float] = field(default_factory=list)
    all_final_params: torch.Tensor | None = None
    all_final_losses: torch.Tensor | None = None


class UniversalGpuSysId:
    """Parallel GPU multi-start SysID recovering unknown physical parameters of ANY ``RigidFlexGraph``."""

    def __init__(
        self,
        graph: RigidFlexGraph,
        world: ComposableSDFWorld | None = None,
        cfg: UniversalSysIdConfig | None = None,
        *,
        solver: FlexGraphDiffGpuSolver | None = None,
        device: str | torch.device = 'cuda',
        **solver_kwargs,
    ) -> None:
        self.cfg = cfg if cfg is not None else UniversalSysIdConfig()
        if self.cfg.n_hypotheses < 1 or self.cfg.max_iters < 1:
            raise ValueError('n_hypotheses and max_iters must be >= 1')
        if not self.cfg.param_names:
            raise ValueError('param_names must be non-empty')

        self.graph = graph
        self.world = world
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')

        if solver is not None:
            if solver.batch != self.cfg.n_hypotheses:
                raise ValueError(f'solver.batch={solver.batch} != n_hypotheses={self.cfg.n_hypotheses}')
            self.solver = solver
            self.dtype = solver.dtype
        else:
            self.dtype = self.cfg.dtype
            self.solver = FlexGraphDiffGpuSolver(
                graph,
                world=world,
                batch=self.cfg.n_hypotheses,
                dt=self.cfg.dt,
                device=self.device,
                dtype=self.dtype,
                **solver_kwargs,
            )

        for pname in self.cfg.param_names:
            if pname not in DIFF_PARAM_NAMES:
                raise ValueError(f'Unknown parameter {pname!r}; expected subset of {DIFF_PARAM_NAMES}')
            lo, hi = self.cfg.bounds[pname]
            if not (hi > lo > 0.0):
                raise ValueError(f'Invalid bounds for {pname!r}: ({lo}, {hi})')

        self._param_indices = [DIFF_PARAM_NAMES.index(n) for n in self.cfg.param_names]
        self._n_opt = len(self._param_indices)
        self._lo = torch.tensor(
            [float(self.cfg.bounds[n][0]) for n in self.cfg.param_names],
            device=self.device,
            dtype=self.dtype,
        )
        self._hi = torch.tensor(
            [float(self.cfg.bounds[n][1]) for n in self.cfg.param_names],
            device=self.device,
            dtype=self.dtype,
        )
        self._span = self._hi - self._lo

    def _u_to_theta(self, u: torch.Tensor) -> torch.Tensor:
        return self._lo[None, :] + self._span[None, :] * torch.sigmoid(u)

    def _theta_to_u(self, theta: torch.Tensor) -> torch.Tensor:
        frac = ((theta - self._lo[None, :]) / self._span[None, :]).clamp(1e-4, 1.0 - 1e-4)
        return torch.log(frac / (1.0 - frac))

    def _assemble_dp(self, base_dp: torch.Tensor, theta_opt: torch.Tensor) -> torch.Tensor:
        cols = [base_dp[:, i] for i in range(4)]
        for k, pidx in enumerate(self._param_indices):
            cols[pidx] = theta_opt[:, k]
        return torch.stack(cols, dim=-1).contiguous()

    def _init_logits(self, prior: dict[str, float] | None) -> torch.Tensor:
        B = self.cfg.n_hypotheses
        K = self._n_opt
        halton = _halton_sequence(B, K).to(device=self.device, dtype=self.dtype)
        # Keep initial starts inside [0.10, 0.90] of bounds so sigmoid grads are strong
        frac = 0.10 + 0.80 * halton
        theta0 = self._lo[None, :] + self._span[None, :] * frac
        if prior is not None:
            p_vec = torch.tensor(
                [float(prior.get(n, 1.0)) for n in self.cfg.param_names],
                device=self.device,
                dtype=self.dtype,
            )
            theta0[0] = p_vec.clamp(self._lo + 0.02 * self._span, self._hi - 0.02 * self._span)
        else:
            theta0[0] = torch.ones((K,), device=self.device, dtype=self.dtype).clamp(
                self._lo + 0.02 * self._span, self._hi - 0.02 * self._span
            )
        return self._theta_to_u(theta0).detach().clone()

    def identify(
        self,
        act_targets: torch.Tensor,
        obs_x_traj: torch.Tensor,
        *,
        obs_v_traj: torch.Tensor | None = None,
        obs_act_traj: torch.Tensor | None = None,
        state0: DiffFlexGraphState | None = None,
        substeps_per_step: int = 1,
        prior: dict[str, float] | None = None,
        base_params: dict[str, float] | None = None,
        max_iters: int | None = None,
    ) -> UniversalSysIdResult:
        """Recover unknown physical parameters across ``B`` parallel GPU starts in milliseconds.

        Args:
            act_targets: Applied control targets ``[T, N_act]`` or ``[1, T, N_act]``.
            obs_x_traj: Observed poses ``[T, P_or_D, 7]`` (rigid bodies ``P`` or all ``D`` nodes).
            obs_v_traj: Optional observed velocities ``[T, P_or_D, 6]``.
            obs_act_traj: Optional observed actuator states ``[T, N_act]``.
            state0: Optional initial ``DiffFlexGraphState`` (batch 1 or ``B``); defaults to rest.
            substeps_per_step: Physics substeps per observed trajectory frame.
            prior: Optional initial guess dictionary placed in hypothesis 0.
            base_params: Fixed values for any non-optimized parameters (defaults to 1.0).
            max_iters: Optional override for ``cfg.max_iters``.
        """
        cfg = self.cfg
        B = cfg.n_hypotheses
        P = self.solver.P
        dev, dt_t = self.device, self.dtype
        n_iters = int(cfg.max_iters if max_iters is None else max_iters)
        sub = int(substeps_per_step)
        step_dt = float(sub) * float(self.solver.dt)

        # Prepare batched targets & observations
        tgt = torch.as_tensor(act_targets, device=dev, dtype=dt_t)
        if tgt.ndim == 2:
            tgt_b = tgt[None, :, :].expand(B, -1, -1).contiguous()
        elif tgt.ndim == 3 and int(tgt.size(0)) == 1:
            tgt_b = tgt.expand(B, -1, -1).contiguous()
        elif tgt.ndim == 3 and int(tgt.size(0)) == B:
            tgt_b = tgt.contiguous()
        else:
            raise ValueError(f'Unexpected act_targets shape {tuple(tgt.shape)}')

        obs_x = torch.as_tensor(obs_x_traj, device=dev, dtype=dt_t)
        if obs_x.ndim == 4 and int(obs_x.size(0)) == 1:
            obs_x = obs_x[0]
        n_obs_nodes = min(int(obs_x.size(1)), P)
        obs_pos = obs_x[:, :n_obs_nodes, :3].contiguous()   # [T, P_obs, 3]
        obs_quat = obs_x[:, :n_obs_nodes, 3:].contiguous()  # [T, P_obs, 4]
        obs_vel = None
        if obs_v_traj is not None:
            ov = torch.as_tensor(obs_v_traj, device=dev, dtype=dt_t)
            if ov.ndim == 4 and int(ov.size(0)) == 1:
                ov = ov[0]
            obs_vel = ov[:, :n_obs_nodes, :].contiguous()
        obs_act = None
        if obs_act_traj is not None and self.solver.n_actuators > 0:
            oa = torch.as_tensor(obs_act_traj, device=dev, dtype=dt_t)
            if oa.ndim == 3 and int(oa.size(0)) == 1:
                oa = oa[0]
            obs_act = oa.contiguous()

        if state0 is None:
            st0 = self.solver.initial_state()
        elif state0.batch == 1:
            st0 = state0.detach().expand_batch(B)
        elif state0.batch == B:
            st0 = state0.detach().clone()
        else:
            raise ValueError(f'state0.batch={state0.batch} matches neither 1 nor n_hypotheses={B}')

        base_dp = self.solver.default_diff_params(requires_grad=False)
        if base_params is not None:
            for k, val in base_params.items():
                if k in DIFF_PARAM_NAMES:
                    base_dp[:, DIFF_PARAM_NAMES.index(k)] = float(val)

        # Free-body mask so fixed bodies don't dilute MSE scale
        free_obs = (~self.solver.fixed_mask[:n_obs_nodes])
        if not bool(free_obs.any()):
            free_obs = torch.ones((n_obs_nodes,), device=dev, dtype=torch.bool)
        free_idx = torch.where(free_obs)[0]
        obs_pos_f = obs_pos[:, free_idx, :]
        obs_quat_f = obs_quat[:, free_idx, :]
        obs_vel_f = obs_vel[:, free_idx, :] if obs_vel is not None else None
        obs_pos_vel_f = (obs_pos_f[1:] - obs_pos_f[:-1]) / max(step_dt, 1e-6) if int(obs_pos_f.size(0)) > 1 else None

        u = self._init_logits(prior).requires_grad_(True)
        opt = torch.optim.Adam([u], lr=cfg.lr, betas=(0.8, 0.98))

        best_loss_val = float('inf')
        best_u = u.detach().clone()
        best_idx = 0
        best_pos_rmse_mm = float('inf')
        best_rot_rmse_deg = float('inf')
        initial_loss = float('inf')
        loss_history: list[float] = []

        # Sync before timing pure GPU optimization
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters_done = 0

        for it in range(n_iters):
            iters_done = it + 1
            lr_mult = cfg.lr_min_frac + (1.0 - cfg.lr_min_frac) * 0.5 * (
                1.0 + math.cos(math.pi * it / max(n_iters - 1, 1))
            )
            for pg in opt.param_groups:
                pg['lr'] = cfg.lr * lr_mult

            opt.zero_grad(set_to_none=True)
            theta_opt = self._u_to_theta(u)
            dp = self._assemble_dp(base_dp, theta_opt)
            x_tr, v_tr, act_tr, _ = self.solver.rollout_diff(
                st0, tgt_b, dp, substeps_per_step=sub
            )

            pred_pos = x_tr[:, :, free_idx, :3]
            pred_quat = x_tr[:, :, free_idx, 3:]
            pos_err_mm = (pred_pos - obs_pos_f[None]) * 1000.0
            loss_pos = pos_err_mm.square().mean(dim=(1, 2, 3))

            q_dot = (pred_quat * obs_quat_f[None]).sum(dim=-1).clamp(-1.0, 1.0)
            loss_rot = (1.0 - q_dot.square()).mean(dim=(1, 2))

            loss_env = cfg.w_pos * loss_pos + cfg.w_rot * loss_rot
            if obs_vel_f is not None and cfg.w_vel > 0.0:
                pred_vel = v_tr[:, :, free_idx, :]
                vel_err = (pred_vel[:, :, :, :3] - obs_vel_f[None, :, :, :3]) * 100.0
                ang_err = (pred_vel[:, :, :, 3:] - obs_vel_f[None, :, :, 3:]) * 10.0
                loss_env = loss_env + cfg.w_vel * (vel_err.square().mean(dim=(1, 2, 3)) + ang_err.square().mean(dim=(1, 2, 3)))
            if obs_pos_vel_f is not None and cfg.w_pos_vel > 0.0:
                pred_pv = (pred_pos[:, 1:] - pred_pos[:, :-1]) / max(step_dt, 1e-6)
                pv_err = (pred_pv - obs_pos_vel_f[None]) * 100.0
                loss_env = loss_env + cfg.w_pos_vel * pv_err.square().mean(dim=(1, 2, 3))
            if obs_act is not None and cfg.w_act > 0.0:
                loss_env = loss_env + cfg.w_act * ((act_tr - obs_act[None]) * 100.0).square().mean(dim=(1, 2))

            failed = self.solver.last_failed
            valid = torch.isfinite(loss_env) & (~failed)
            safe_loss = torch.where(valid, loss_env, torch.zeros_like(loss_env))
            safe_loss.sum().backward()

            if u.grad is not None:
                torch.nan_to_num_(u.grad, nan=0.0, posinf=0.0, neginf=0.0)
                if cfg.grad_clip_norm > 0.0:
                    gn = u.grad.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    u.grad.mul_((cfg.grad_clip_norm / gn).clamp_max(1.0))

            with torch.no_grad():
                eval_losses = torch.where(valid, loss_env, torch.full_like(loss_env, float('inf')))
                cur_best_val, cur_best_i = eval_losses.min(dim=0)
                cbv = float(cur_best_val.item())
                cbi = int(cur_best_i.item())
                if it == 0:
                    initial_loss = cbv
                loss_history.append(cbv)
                if cbv < best_loss_val:
                    best_loss_val = cbv
                    best_idx = cbi
                    best_u = u.detach().clone()
                    best_pos_rmse_mm = math.sqrt(max(float(loss_pos[cbi].item()), 0.0))
                    # 1 - cos^2(theta/2) = sin^2(theta/2) => theta ~= 2 * asin(sqrt(loss_rot))
                    sin_half = math.sqrt(min(max(float(loss_rot[cbi].item()), 0.0), 1.0))
                    best_rot_rmse_deg = math.degrees(2.0 * math.asin(sin_half))
                if best_pos_rmse_mm <= cfg.early_stop_rmse_mm:
                    break

            opt.step()

        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            final_theta_opt = self._u_to_theta(best_u)
            final_dp = self._assemble_dp(base_dp, final_theta_opt)
            best_dp_vec = final_dp[best_idx].detach().clone()
            best_dict = {name: float(best_dp_vec[i].item()) for i, name in enumerate(DIFF_PARAM_NAMES)}

        return UniversalSysIdResult(
            best_params=best_dict,
            best_params_tensor=best_dp_vec,
            pos_rmse_mm=best_pos_rmse_mm,
            rot_rmse_deg=best_rot_rmse_deg,
            initial_loss=initial_loss,
            best_loss=best_loss_val,
            elapsed_ms=elapsed_ms,
            iterations=iters_done,
            n_hypotheses=B,
            best_hypothesis_idx=best_idx,
            loss_history=loss_history,
            all_final_params=final_dp.detach(),
            all_final_losses=eval_losses.detach(),
        )


# ===========================================================================
# 2. Universal Differentiable SHAC RL Trainer (`UniversalShacTrainer`)
# ===========================================================================
@dataclass
class UniversalShacConfig:
    """Hyperparameters for universal analytic-gradient SHAC RL training."""

    batch_size: int = 32
    horizon: int = 8
    substeps_per_step: int = 10
    dt: float = 0.001
    dtype: torch.dtype = torch.float32
    iterations: int = 20
    episode_steps: int = 80
    settle_steps: int = 40

    # Task specification: 'auto' | 'tip_reach' | 'target_track' | 'locomotion'
    task: Literal['auto', 'tip_reach', 'target_track', 'locomotion'] = 'auto'
    forward_axis: tuple[float, float, float] | None = None
    tip_body_ids: tuple[int, ...] | None = None
    target_pos: tuple[float, float, float] | None = None

    # Optimization & gradient stabilization
    actor_lr: float = 3.0e-3
    critic_lr: float = 3.0e-3
    critic_epochs: int = 5
    gamma: float = 0.99
    td_lambda: float = 0.95
    target_critic_tau: float = 0.20
    horizon_grad_decay: float = 0.85
    state_grad_max_norm: float = 40.0
    action_grad_max_norm: float = 15.0
    max_grad_norm: float = 1.5
    action_noise_std: float = 0.05
    hidden_dim: int = 128

    # Gait & smooth actuator tracking
    gait_freq_hz: float = 1.25
    cmd_amp_frac: float = 0.90
    tendon_slew_frac: float = 0.85

    # Reward weights
    w_fwd: float = 35.0
    w_lat_pos: float = 0.5
    w_lat_vel: float = 0.25
    w_upright: float = 1.5
    w_tip_dist: float = 25.0
    w_tip_sq: float = 150.0
    w_vel_reg: float = 0.02
    w_action: float = 0.01
    w_action_rate: float = 0.01
    w_preact: float = 0.01

    seed: int = 42


@dataclass
class UniversalShacMetrics:
    iteration: int
    mean_reward: float
    mean_speed_mm_s: float
    mean_tip_error_mm: float
    actor_loss: float
    critic_loss: float
    actor_grad_norm: float
    n_failed_envs: int
    step_ms: float


@dataclass
class UniversalShacResult:
    task: str
    initial_reward: float
    final_reward: float
    initial_speed_mm_s: float
    final_speed_mm_s: float
    best_speed_mm_s: float
    initial_eval_speed_mm_s: float
    final_eval_speed_mm_s: float
    initial_tip_error_mm: float
    final_tip_error_mm: float
    best_tip_error_mm: float
    initial_eval_tip_error_mm: float
    final_eval_tip_error_mm: float
    elapsed_s: float
    nan_count: int
    history: list[UniversalShacMetrics] = field(default_factory=list)
    actor: nn.Module | None = None
    critic: nn.Module | None = None


def compute_universal_obs(
    state: DiffFlexGraphState,
    phase_rad: torch.Tensor,
    *,
    free_body_ids: torch.Tensor,
    rest_free_pos: torch.Tensor,
    cmd_mid: torch.Tensor,
    cmd_half: torch.Tensor,
    is_floating_base: bool,
    tip_body_ids: torch.Tensor | None = None,
    target_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build differentiable proprioceptive + phase observation directly from ``DiffFlexGraphState``."""
    p_free = state.x[:, free_body_ids, :3]  # [B, Nf, 3]
    q_free = state.x[:, free_body_ids, 3:]  # [B, Nf, 4]
    v_free = state.v[:, free_body_ids, :]   # [B, Nf, 6]

    if is_floating_base:
        com_xy = p_free[:, :, :2].mean(dim=1, keepdim=True)
        rel_xy = (p_free[:, :, :2] - com_xy) / 0.15
        rel_z = (p_free[:, :, 2:3] - rest_free_pos[None, :, 2:3]) / 0.05
        pos_feat = torch.cat((rel_xy, rel_z), dim=-1).reshape(state.batch, -1)
    else:
        pos_feat = ((p_free - rest_free_pos[None, :, :]) / 0.05).reshape(state.batch, -1)

    R_free = quat_to_mat_diff(q_free)  # [B, Nf, 3, 3]
    ori_feat = torch.cat((R_free[:, :, :, 0], R_free[:, :, :, 2]), dim=-1).reshape(state.batch, -1)
    vel_feat = torch.cat((v_free[:, :, :3] * 3.0, v_free[:, :, 3:] * 0.5), dim=-1).reshape(state.batch, -1)

    parts = [pos_feat, ori_feat, vel_feat]
    if state.act_state.size(1) > 0:
        act_norm = (state.act_state - cmd_mid[None, :]) / cmd_half[None, :].clamp_min(1e-4)
        parts.append(act_norm)
    if tip_body_ids is not None and target_pos is not None:
        tip_p = state.x[:, tip_body_ids, :3]  # [B, Nt, 3]
        err = (target_pos[None, :, :] - tip_p) / 0.05
        parts.append(err.reshape(state.batch, -1))

    ph = torch.stack(
        (
            torch.sin(phase_rad),
            torch.cos(phase_rad),
            torch.sin(2.0 * phase_rad),
            torch.cos(2.0 * phase_rad),
        ),
        dim=-1,
    )
    parts.append(ph)
    return torch.cat(parts, dim=-1)


class UniversalShacActor(nn.Module):
    """Differentiable closed-loop actor (phase-modulated harmonic for locomotion, direct MLP for reaching)."""

    def __init__(
        self,
        state_dim: int,
        phase_dim: int,
        act_dim: int,
        hidden_dim: int = 128,
        *,
        use_harmonic_phase: bool = True,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.phase_dim = int(phase_dim)
        self.act_dim = int(act_dim)
        self.use_harmonic_phase = bool(use_harmonic_phase)
        out_dim = self.act_dim * (self.phase_dim + 1) if self.use_harmonic_phase else self.act_dim
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward_with_raw(
        self,
        obs: torch.Tensor,
        *,
        noise_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_obs = obs[:, : self.state_dim]
        if self.use_harmonic_phase:
            ph = obs[:, self.state_dim : self.state_dim + self.phase_dim]
            h_out = self.net(s_obs).view(-1, self.act_dim, self.phase_dim + 1)
            raw = h_out[:, :, 0] + (h_out[:, :, 1:] * ph[:, None, :]).sum(dim=-1)
        else:
            raw = self.net(s_obs)
        if noise_std > 0.0:
            eps = torch.randn(raw.shape, device=raw.device, dtype=raw.dtype, generator=generator)
            noisy = raw + float(noise_std) * eps
        else:
            noisy = raw
        return torch.tanh(noisy), raw

    def forward(
        self,
        obs: torch.Tensor,
        *,
        noise_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        act, _ = self.forward_with_raw(obs, noise_std=noise_std, generator=generator)
        return act


class UniversalShacCritic(nn.Module):
    """Value network ``V(obs)`` for SHAC terminal bootstrapping."""

    def __init__(self, obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class UniversalShacTrainer:
    """Universal SHAC analytic-gradient RL trainer working out-of-the-box on ANY ``RigidFlexGraph``."""

    def __init__(
        self,
        graph: RigidFlexGraph,
        world: ComposableSDFWorld | None = None,
        cfg: UniversalShacConfig | None = None,
        *,
        solver: FlexGraphDiffGpuSolver | None = None,
        reward_fn: Callable[[DiffFlexGraphState, DiffFlexGraphState, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        device: str | torch.device = 'cuda',
        **solver_kwargs,
    ) -> None:
        self.cfg = cfg if cfg is not None else UniversalShacConfig()
        if self.cfg.batch_size < 1 or self.cfg.horizon < 1 or self.cfg.substeps_per_step < 1:
            raise ValueError('batch_size, horizon, and substeps_per_step must be >= 1')
        self.graph = graph
        self.world = world
        self.custom_reward_fn = reward_fn
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')

        if solver is not None:
            if solver.batch != self.cfg.batch_size:
                raise ValueError(f'solver.batch={solver.batch} != cfg.batch_size={self.cfg.batch_size}')
            self.solver = solver
            self.dtype = solver.dtype
        else:
            self.dtype = self.cfg.dtype
            self.solver = FlexGraphDiffGpuSolver(
                graph,
                world=world,
                batch=self.cfg.batch_size,
                dt=self.cfg.dt,
                device=self.device,
                dtype=self.dtype,
                **solver_kwargs,
            )

        if self.solver.n_actuators < 1:
            raise ValueError(f'UniversalShacTrainer requires >= 1 actuator, got 0 on {graph.name!r}')

        self.ctrl_dt = float(self.cfg.substeps_per_step) * float(self.solver.dt)
        self.is_floating_base = not bool(self.solver.fixed_mask.any().item())
        if self.cfg.task == 'auto':
            self.task = 'locomotion' if self.is_floating_base else 'tip_reach'
        else:
            self.task = str(self.cfg.task)

        # Actuator metadata (cmd bounds, tendon mask & slew caps)
        lo_list = [float(a.min_cmd) for a in graph.actuators]
        hi_list = [float(a.max_cmd) for a in graph.actuators]
        self._cmd_min = torch.tensor(lo_list, device=self.device, dtype=self.dtype)
        self._cmd_max = torch.tensor(hi_list, device=self.device, dtype=self.dtype)
        self._cmd_mid = 0.5 * (self._cmd_min + self._cmd_max)
        self._cmd_half = 0.5 * (self._cmd_max - self._cmd_min)
        self._cmd_amp = self._cmd_half * float(self.cfg.cmd_amp_frac)

        is_ten = [a.act_type == 'tendon' for a in graph.actuators]
        self._is_tendon_act = torch.tensor(is_ten, device=self.device, dtype=torch.bool)
        slew_caps = [1e6] * self.solver.n_actuators
        for ten in graph.tendons:
            aid = int(ten.actuator_idx)
            cap = float(self.cfg.tendon_slew_frac) * float(ten.speed_limit_rad_s) * self.ctrl_dt
            slew_caps[aid] = min(slew_caps[aid], max(cap, 1e-5))
        self._tendon_slew_cap = torch.tensor(slew_caps, device=self.device, dtype=self.dtype)

        # Forward axis (unit vector) for locomotion tasks (auto-aligned to anisotropic scales when omitted)
        if self.cfg.forward_axis is not None:
            f_ax = torch.tensor(self.cfg.forward_axis, device=self.device, dtype=self.dtype)
        else:
            aniso = [s for s in graph.contact_sites if s.contact_mode == 'anisotropic_scale']
            if aniso:
                f_ax = torch.tensor(aniso[0].fwd_local, device=self.device, dtype=self.dtype)
            elif str(graph.metadata.get('archetype', '')) == 'serpworm':
                f_ax = torch.tensor((-1.0, 0.0, 0.0), device=self.device, dtype=self.dtype)
            else:
                f_ax = torch.tensor((1.0, 0.0, 0.0), device=self.device, dtype=self.dtype)
        self._fwd_axis = f_ax / f_ax.norm().clamp_min(1e-8)

        # Tip body IDs & default physically-reachable target(s) for tip_reach / target_track
        self._tip_body_ids, self._target_pos = self._resolve_tips_and_target()

        self._free_ids = self.solver.free_body_ids
        self._rest_free_pos = self.solver.rest_x[self._free_ids, :3].clone()

        # Infer observation dimensionality dynamically
        torch.manual_seed(self.cfg.seed)
        self._gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
        self._diff_params = self.solver.default_diff_params(requires_grad=False)
        self._reset_template = self.solver.initial_state(
            settle_steps=self.cfg.settle_steps,
            act_target=self._cmd_mid,
        )

        dummy_phase = torch.zeros((self.cfg.batch_size,), device=self.device, dtype=self.dtype)
        sample_obs = self._compute_obs(self._reset_template, dummy_phase)
        self.obs_dim = int(sample_obs.size(1))
        self.phase_dim = 4
        self.state_dim = self.obs_dim - self.phase_dim

        use_harm = (self.task == 'locomotion')
        self.actor = UniversalShacActor(
            self.state_dim, self.phase_dim, self.solver.n_actuators,
            self.cfg.hidden_dim, use_harmonic_phase=use_harm,
        ).to(device=self.device, dtype=self.dtype)
        self.critic = UniversalShacCritic(self.obs_dim, self.cfg.hidden_dim).to(device=self.device, dtype=self.dtype)
        self.target_critic = UniversalShacCritic(self.obs_dim, self.cfg.hidden_dim).to(device=self.device, dtype=self.dtype)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr, betas=(0.7, 0.95))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr, betas=(0.7, 0.95))

    def _resolve_tips_and_target(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.task not in ('tip_reach', 'target_track'):
            return None, None
        dev, dt_t = self.device, self.dtype
        graph = self.graph
        if self.cfg.tip_body_ids is not None:
            tip_ids = [int(i) for i in self.cfg.tip_body_ids]
        else:
            arch = str(graph.metadata.get('archetype', ''))
            if arch == 'tendon_soft_gripper':
                # Distal phalanx tips (e.g. finger_0_ph_1, finger_1_ph_1, finger_2_ph_1)
                distal = [i for i, b in enumerate(graph.bodies) if ('_ph_' in b.name and b.name.endswith('_1'))]
                if not distal:
                    distal = [i for i, b in enumerate(graph.bodies) if not b.fixed][-1:]
                tip_ids = distal
            else:
                free_list = [i for i, b in enumerate(graph.bodies) if not b.fixed]
                tip_ids = [free_list[-1]] if free_list else [0]

        tip_t = torch.tensor(tip_ids, device=dev, dtype=torch.long)
        rest_tips = self.solver.rest_x[tip_t, :3].clone()  # [Nt, 3]
        if self.cfg.target_pos is not None:
            tp = torch.tensor(self.cfg.target_pos, device=dev, dtype=dt_t).reshape(1, 3).expand(len(tip_ids), 3).clone()
        else:
            arch = str(graph.metadata.get('archetype', ''))
            if arch == 'tendon_soft_gripper':
                # Pinch inward toward centerline & lower wrist slightly (100% reachable!)
                tp = rest_tips.clone()
                tp[:, 0] = rest_tips[:, 0] * 0.45
                tp[:, 1] = rest_tips[:, 1] * 0.45
                tp[:, 2] = rest_tips[:, 2] - 0.025
            else:
                # Continuum arm / octopus arm: bend laterally (+Y, +Z) by ~2 cm
                tp = rest_tips.clone()
                tp[:, 1] = rest_tips[:, 1] + 0.020
                tp[:, 2] = rest_tips[:, 2] + 0.015
        return tip_t, tp

    def _compute_obs(self, state: DiffFlexGraphState, phase_rad: torch.Tensor) -> torch.Tensor:
        return compute_universal_obs(
            state,
            phase_rad,
            free_body_ids=self._free_ids,
            rest_free_pos=self._rest_free_pos,
            cmd_mid=self._cmd_mid,
            cmd_half=self._cmd_half,
            is_floating_base=self.is_floating_base,
            tip_body_ids=self._tip_body_ids,
            target_pos=self._target_pos,
        )

    def _map_action(
        self,
        state: DiffFlexGraphState,
        action: torch.Tensor,
        *,
        clamp_grad: bool = False,
    ) -> torch.Tensor:
        """Map normalized ``action [B, N_act] in [-1, 1]`` to slew-safe actuator targets."""
        raw_cmd = (self._cmd_mid[None, :] + self._cmd_amp[None, :] * action).clamp(
            self._cmd_min[None, :], self._cmd_max[None, :]
        )
        if bool(self._is_tendon_act.any()):
            cap = self._tendon_slew_cap[None, :]
            delta = cap * torch.tanh((raw_cmd - state.act_state) / cap.clamp_min(1e-5))
            slew_cmd = (state.act_state + delta).clamp(self._cmd_min[None, :], self._cmd_max[None, :])
            cmd = torch.where(self._is_tendon_act[None, :], slew_cmd, raw_cmd)
        else:
            cmd = raw_cmd
        if clamp_grad and self.cfg.action_grad_max_norm > 0.0:
            cmd = _GradDecayClamp.apply(cmd, 1.0, self.cfg.action_grad_max_norm)
        return cmd

    def _step_reward(
        self,
        prev_state: DiffFlexGraphState,
        next_state: DiffFlexGraphState,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        raw_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute differentiable reward, forward speed (m/s), and tip error (m)."""
        cfg = self.cfg
        B = next_state.batch
        zero_b = torch.zeros((B,), device=self.device, dtype=self.dtype)

        if self.custom_reward_fn is not None:
            rew = self.custom_reward_fn(prev_state, next_state, action, prev_action)
            p_prev = prev_state.x[:, self._free_ids, :3].mean(dim=1)
            p_next = next_state.x[:, self._free_ids, :3].mean(dim=1)
            v_fwd = ((p_next - p_prev) * self._fwd_axis[None, :]).sum(dim=-1) / self.ctrl_dt
            tip_err = (
                torch.linalg.vector_norm(next_state.x[:, self._tip_body_ids, :3] - self._target_pos[None], dim=-1).mean(dim=1)
                if (self._tip_body_ids is not None and self._target_pos is not None)
                else zero_b
            )
            return rew, v_fwd, tip_err

        act_pen = (
            cfg.w_action * action.square().mean(dim=1)
            + cfg.w_action_rate * (action - prev_action).square().mean(dim=1)
            + cfg.w_preact * raw_action.square().mean(dim=1)
        )

        if self.task in ('tip_reach', 'target_track'):
            assert self._tip_body_ids is not None and self._target_pos is not None
            tip_p = next_state.x[:, self._tip_body_ids, :3]
            diff = tip_p - self._target_pos[None, :, :]
            # Smooth L2 norm (avoid non-differentiable 0 gradient singularity)
            dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-8).mean(dim=1)
            dist_sq = diff.square().sum(dim=-1).mean(dim=1)
            vel_pen = cfg.w_vel_reg * next_state.v[:, self._free_ids, :3].square().mean(dim=(1, 2))
            rew = -cfg.w_tip_dist * dist - cfg.w_tip_sq * dist_sq - vel_pen - act_pen
            return rew, zero_b, dist

        # Locomotion task
        p_prev = prev_state.x[:, self._free_ids, :3].mean(dim=1)
        p_next = next_state.x[:, self._free_ids, :3].mean(dim=1)
        v_fwd = ((p_next - p_prev) * self._fwd_axis[None, :]).sum(dim=-1) / self.ctrl_dt
        y_com = p_next[:, 1]
        vy_com = next_state.v[:, self._free_ids, 1].mean(dim=1)
        R_next = quat_to_mat_diff(next_state.x[:, self._free_ids, 3:])
        upright_err = (1.0 - R_next[:, :, 2, 2]).clamp_min(0.0).mean(dim=1)
        rew = (
            cfg.w_fwd * v_fwd
            - cfg.w_lat_pos * y_com.square()
            - cfg.w_lat_vel * vy_com.square()
            - cfg.w_upright * upright_err
            - act_pen
        )
        return rew, v_fwd, zero_b

    @torch.no_grad()
    def evaluate(self, steps: int = 24, warmup_steps: int = 4) -> tuple[float, float]:
        """Evaluate deterministic policy returning ``(speed_mm_s, final_tip_error_mm)``."""
        B = self.cfg.batch_size
        state = self._reset_template.clone()
        phase = torch.zeros((B,), device=self.device, dtype=self.dtype)
        dphase = 2.0 * math.pi * self.cfg.gait_freq_hz * self.ctrl_dt

        for _ in range(int(warmup_steps)):
            obs = self._compute_obs(state, phase)
            act = self.actor(obs, noise_std=0.0)
            tgt = self._map_action(state, act, clamp_grad=False)
            state = self.solver.step_diff(state, tgt, self._diff_params, substeps=self.cfg.substeps_per_step)
            phase = phase + dphase

        p0 = state.x[:, self._free_ids, :3].mean(dim=1).clone()
        for _ in range(int(steps)):
            obs = self._compute_obs(state, phase)
            act = self.actor(obs, noise_std=0.0)
            tgt = self._map_action(state, act, clamp_grad=False)
            state = self.solver.step_diff(state, tgt, self._diff_params, substeps=self.cfg.substeps_per_step)
            phase = phase + dphase

        p1 = state.x[:, self._free_ids, :3].mean(dim=1)
        total_t = max(int(steps) * self.ctrl_dt, 1e-6)
        v_fwd = (((p1 - p0) * self._fwd_axis[None, :]).sum(dim=-1) / total_t).mean().item() * 1000.0
        if self._tip_body_ids is not None and self._target_pos is not None:
            tip_err = (
                torch.linalg.vector_norm(state.x[:, self._tip_body_ids, :3] - self._target_pos[None], dim=-1)
                .mean()
                .item()
                * 1000.0
            )
        else:
            tip_err = 0.0
        return float(v_fwd), float(tip_err)

    def train(self, iterations: int | None = None) -> UniversalShacResult:
        """Run universal SHAC analytic-gradient RL training loop."""
        cfg = self.cfg
        n_iters = int(cfg.iterations if iterations is None else iterations)
        B, H = cfg.batch_size, cfg.horizon
        dphase = 2.0 * math.pi * cfg.gait_freq_hz * self.ctrl_dt

        if self.task in ('tip_reach', 'target_track'):
            eval_steps = max(24, min(cfg.episode_steps, 40))
            eval_warm = 0
        else:
            cycle_steps = max(int(round(1.0 / max(cfg.gait_freq_hz * self.ctrl_dt, 1e-4))), 20)
            eval_steps = min(max(cycle_steps, 24), 80)
            eval_warm = 6
        init_eval_speed, init_eval_tip = self.evaluate(steps=eval_steps, warmup_steps=eval_warm)

        state = self._reset_template.clone()
        if self.task == 'locomotion':
            phase = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(B, 1)), B, device=self.device, dtype=self.dtype)
            ep_steps = torch.linspace(0, max(cfg.episode_steps - H, 1), B, device=self.device).to(torch.int32)
        else:
            phase = torch.zeros((B,), device=self.device, dtype=self.dtype)
            ep_steps = torch.zeros((B,), device=self.device, dtype=torch.int32)
        prev_action = torch.zeros((B, self.solver.n_actuators), device=self.device, dtype=self.dtype)

        t_start = time.perf_counter()
        history: list[UniversalShacMetrics] = []
        best_speed = -1e9
        best_tip = 1e9
        best_score = -1e18
        best_actor_state: dict[str, torch.Tensor] | None = None
        nan_count = 0

        for it in range(n_iters):
            t_it = time.perf_counter()
            lr_scale = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters - 1, 1)))
            for pg in self.actor_opt.param_groups:
                pg['lr'] = cfg.actor_lr * lr_scale

            # 1. Differentiable H-step rollout + analytic actor gradient update
            self.actor_opt.zero_grad(set_to_none=True)
            cur_state = state.detach()
            cur_phase = phase.clone()
            cur_prev_act = prev_action.detach()

            obs_list: list[torch.Tensor] = []
            rew_list: list[torch.Tensor] = []
            speed_list: list[torch.Tensor] = []
            tip_list: list[torch.Tensor] = []

            discounted_return = torch.zeros((B,), device=self.device, dtype=self.dtype)
            horizon_failed = torch.zeros((B,), device=self.device, dtype=torch.bool)
            gamma_pow = 1.0

            for h_i in range(H):
                if h_i > 0:
                    cur_state = _decay_clamp_state(
                        cur_state,
                        decay=cfg.horizon_grad_decay,
                        max_norm=cfg.state_grad_max_norm,
                    )
                obs_t = self._compute_obs(cur_state, cur_phase)
                obs_list.append(obs_t.detach())
                act_t, raw_t = self.actor.forward_with_raw(
                    obs_t, noise_std=cfg.action_noise_std, generator=self._gen
                )
                tgt_t = self._map_action(cur_state, act_t, clamp_grad=True)
                next_state = self.solver.step_diff(
                    cur_state, tgt_t, self._diff_params, substeps=cfg.substeps_per_step
                )
                horizon_failed = horizon_failed | self.solver.last_failed
                rew_t, v_fwd_t, tip_t = self._step_reward(cur_state, next_state, act_t, cur_prev_act, raw_t)
                discounted_return = discounted_return + gamma_pow * rew_t
                gamma_pow *= cfg.gamma

                rew_list.append(rew_t.detach())
                speed_list.append(v_fwd_t.detach())
                tip_list.append(tip_t.detach())

                cur_state = next_state
                cur_phase = cur_phase + dphase
                cur_prev_act = act_t

            obs_H = self._compute_obs(cur_state, cur_phase)
            v_term = self.target_critic(obs_H)
            total_return = discounted_return + gamma_pow * v_term

            valid = torch.isfinite(total_return) & (~horizon_failed)
            if bool(valid.any()):
                actor_loss = -total_return[valid].mean()
                actor_loss.backward()
                for p in self.actor.parameters():
                    if p.grad is not None:
                        if not bool(torch.isfinite(p.grad).all()):
                            nan_count += 1
                            torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                grad_norm = float(nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm).item())
                self.actor_opt.step()
                actor_loss_val = float(actor_loss.item())
            else:
                grad_norm = 0.0
                actor_loss_val = 0.0

            # 2. Critic update via TD(lambda)
            with torch.no_grad():
                obs_batch = torch.stack(obs_list, dim=0)
                rew_batch = torch.stack(rew_list, dim=0)
                v_next = self.target_critic(obs_H.detach())
                v_targets = torch.empty((H, B), device=self.device, dtype=self.dtype)
                lam_ret = v_next
                for t in range(H - 1, -1, -1):
                    v_t_boot = self.target_critic(obs_batch[t])
                    lam_ret = rew_batch[t] + cfg.gamma * lam_ret
                    v_targets[t] = lam_ret
                    lam_ret = (1.0 - cfg.td_lambda) * v_t_boot + cfg.td_lambda * lam_ret

                obs_flat = obs_batch.reshape(H * B, self.obs_dim)
                vt_flat = v_targets.reshape(H * B)
                v_ok = torch.isfinite(obs_flat).all(dim=-1) & torch.isfinite(vt_flat)

            critic_loss_val = 0.0
            if bool(v_ok.any()):
                obs_ok = obs_flat[v_ok]
                vt_ok = vt_flat[v_ok]
                for _ in range(cfg.critic_epochs):
                    self.critic_opt.zero_grad(set_to_none=True)
                    pred = self.critic(obs_ok)
                    c_loss = nn.functional.mse_loss(pred, vt_ok)
                    c_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm * 5.0)
                    self.critic_opt.step()
                    critic_loss_val = float(c_loss.item())
                with torch.no_grad():
                    tau = cfg.target_critic_tau
                    for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
                        pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

            # 3. State carry-over & selective reset
            with torch.no_grad():
                state = cur_state.detach()
                phase = torch.remainder(cur_phase, 2.0 * math.pi)
                prev_action = cur_prev_act.detach()
                ep_steps = ep_steps + H

                nonfinite = (~torch.isfinite(state.x).all(dim=(1, 2))) | (~torch.isfinite(state.v).all(dim=(1, 2)))
                if self.is_floating_base:
                    R_end = quat_to_mat_diff(state.x[:, self._free_ids, 3:])
                    flipped = R_end[:, :, 2, 2].amin(dim=1) < 0.35
                else:
                    flipped = torch.zeros((B,), device=self.device, dtype=torch.bool)
                done = (ep_steps >= cfg.episode_steps) | flipped | nonfinite | horizon_failed
                if bool(done.any()):
                    state = state.where_reset(done, self._reset_template)
                    ep_steps = torch.where(done, torch.zeros_like(ep_steps), ep_steps)
                    prev_action = torch.where(done[:, None], torch.zeros_like(prev_action), prev_action)
                    if self.task == 'locomotion':
                        rand_ph = torch.rand((B,), device=self.device, dtype=self.dtype, generator=self._gen) * (2.0 * math.pi)
                        phase = torch.where(done, rand_ph, phase)
                    else:
                        phase = torch.where(done, torch.zeros_like(phase), phase)

                mean_speed_mm_s = float(torch.stack(speed_list, dim=0).mean().item()) * 1000.0
                mean_tip_mm = float(tip_list[-1].mean().item()) * 1000.0
                mean_rew = float(rew_batch.mean().item())
                best_speed = max(best_speed, mean_speed_mm_s)
                best_tip = min(best_tip, mean_tip_mm)

                # Periodically evaluate deterministic full-horizon performance for robust checkpointing
                if (it + 1) % max(n_iters // 8, 1) == 0 or it == n_iters - 1:
                    ev_spd, ev_tip = self.evaluate(steps=eval_steps, warmup_steps=eval_warm)
                    score = (-ev_tip) if self.task in ('tip_reach', 'target_track') else ev_spd
                else:
                    score = -1e18
                if score > best_score:
                    best_score = score
                    best_actor_state = {k: v.detach().clone() for k, v in self.actor.state_dict().items()}

            step_ms = (time.perf_counter() - t_it) * 1000.0
            history.append(
                UniversalShacMetrics(
                    iteration=it,
                    mean_reward=mean_rew,
                    mean_speed_mm_s=mean_speed_mm_s,
                    mean_tip_error_mm=mean_tip_mm,
                    actor_loss=actor_loss_val,
                    critic_loss=critic_loss_val,
                    actor_grad_norm=grad_norm,
                    n_failed_envs=int(horizon_failed.sum().item()),
                    step_ms=step_ms,
                )
            )

        if best_actor_state is not None:
            self.actor.load_state_dict(best_actor_state)
        final_eval_speed, final_eval_tip = self.evaluate(steps=eval_steps, warmup_steps=eval_warm)
        elapsed_s = time.perf_counter() - t_start

        return UniversalShacResult(
            task=self.task,
            initial_reward=history[0].mean_reward if history else 0.0,
            final_reward=history[-1].mean_reward if history else 0.0,
            initial_speed_mm_s=history[0].mean_speed_mm_s if history else 0.0,
            final_speed_mm_s=history[-1].mean_speed_mm_s if history else 0.0,
            best_speed_mm_s=best_speed,
            initial_eval_speed_mm_s=init_eval_speed,
            final_eval_speed_mm_s=final_eval_speed,
            initial_tip_error_mm=history[0].mean_tip_error_mm if history else 0.0,
            final_tip_error_mm=history[-1].mean_tip_error_mm if history else 0.0,
            best_tip_error_mm=best_tip,
            initial_eval_tip_error_mm=init_eval_tip,
            final_eval_tip_error_mm=final_eval_tip,
            elapsed_s=elapsed_s,
            nan_count=nan_count,
            history=history,
            actor=self.actor,
            critic=self.critic,
        )
