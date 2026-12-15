"""SHAC (Short-Horizon Actor-Critic) Analytic-Gradient RL Trainer on `DiffRomHyperGpu`.

Implements first-order analytic-gradient locomotion policy learning (Xu et al., ICLR 2022)
directly through the NVRTC GPU-batched differentiable SerpWorm ROM physics engine:
  - Rolls out `B` parallel robots for short horizon `H` control steps with full autograd
    connectivity through `DiffRomHyperGpu.step_diff(...)` and closed-loop differentiable
    observations (`compute_shac_obs`).
  - Uses a closed-loop phase-modulated neural policy (`ShacActor`: 2-layer LayerNorm+ELU
    MLP mapping 45D robot proprioceptive state to harmonic action modulation coefficients)
    paired with smooth slew-safe actuator tracking, eliminating DC stop-pinning while
    learning rhythmic peristaltic + undulatory crawling purely from physics gradients.
  - Stabilizes stiff-contact reverse-mode gradients with exponential horizon decay,
    per-environment cotangent norm clamping (on both state and action channels),
    finite-gradient sanitization, gradient norm clipping, and TD(lambda) EMA target critic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import torch
import torch.nn as nn

from serpworm.config import HardwareConfig
from serpworm.physics.rom_diff_gpu import (
    DiffRomHyperGpu,
    DiffRomState,
    _quat_to_mat_diff,
    compute_yaw_angles_diff,
)

__all__ = [
    'SHAC_STATE_DIM',
    'SHAC_PHASE_DIM',
    'SHAC_OBS_DIM',
    'SHAC_ACT_DIM',
    'ShacConfig',
    'ShacMetrics',
    'ShacTrainResult',
    'ShacActor',
    'ShacCritic',
    'ShacTrainer',
    'compute_shac_obs',
]

SHAC_STATE_DIM = 45
SHAC_PHASE_DIM = 4
SHAC_OBS_DIM = SHAC_STATE_DIM + SHAC_PHASE_DIM
SHAC_ACT_DIM = 14


class _GradDecayClamp(torch.autograd.Function):
    """Identity forward; backward multiplies gradients by `decay` and clips per-env L2 norm."""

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
        if ctx.max_norm > 0.0:
            flat = g_clean.reshape(g_clean.size(0), -1)
            n = flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (ctx.max_norm / n).clamp_max(1.0)
            g_clean = (flat * scale).reshape_as(g_clean)
        return g_clean, None, None


def _decay_clamp_state(state: DiffRomState, decay: float, max_norm: float) -> DiffRomState:
    return DiffRomState(
        x=_GradDecayClamp.apply(state.x, decay, max_norm),
        v=_GradDecayClamp.apply(state.v, decay, max_norm),
        servo=_GradDecayClamp.apply(state.servo, decay, max_norm),
        tension=_GradDecayClamp.apply(state.tension, decay, max_norm),
        spin=_GradDecayClamp.apply(state.spin, decay, max_norm),
        mem=_GradDecayClamp.apply(state.mem, decay, max_norm),
        rplay=_GradDecayClamp.apply(state.rplay, decay, max_norm),
        sink=_GradDecayClamp.apply(state.sink, decay, max_norm),
    )


@dataclass
class ShacConfig:
    """Hyperparameters for SHAC analytic-gradient locomotion training."""

    batch_size: int = 32
    horizon: int = 8
    substeps_per_step: int = 20
    dt: float = 0.001
    iterations: int = 16
    episode_steps: int = 120
    settle_steps: int = 800

    # Optimization & gradient stabilization
    actor_lr: float = 2.0e-3
    critic_lr: float = 3.0e-3
    critic_epochs: int = 6
    gamma: float = 0.99
    td_lambda: float = 0.95
    target_critic_tau: float = 0.20
    horizon_grad_decay: float = 0.80
    state_grad_max_norm: float = 50.0
    action_grad_max_norm: float = 15.0
    max_grad_norm: float = 1.0
    action_noise_std: float = 0.08
    hidden_dim: int = 128

    # Gait & smooth actuator tracking
    gait_freq_hz: float = 0.95
    servo_amp_rad: float = 0.65
    servo_slew_frac: float = 0.85
    yaw_action_scale: float = 0.85

    # Differentiable locomotion reward weights (forward crawling is -X in SerpWorm frame)
    w_fwd: float = 30.0
    w_lat_pos: float = 0.5
    w_lat_vel: float = 0.25
    w_upright: float = 2.0
    w_action: float = 0.02
    w_action_rate: float = 0.02
    w_preact: float = 0.02

    seed: int = 42


@dataclass
class ShacMetrics:
    iteration: int
    mean_speed_mm_s: float
    mean_reward: float
    actor_loss: float
    critic_loss: float
    actor_grad_norm: float
    step_ms: float


@dataclass
class ShacTrainResult:
    initial_speed_mm_s: float
    final_speed_mm_s: float
    best_speed_mm_s: float
    initial_eval_speed_mm_s: float
    eval_speed_mm_s: float
    initial_reward: float
    final_reward: float
    elapsed_s: float
    history: list[ShacMetrics] = field(default_factory=list)
    actor: nn.Module | None = None
    critic: nn.Module | None = None


def compute_shac_obs(
    state: DiffRomState,
    phase_rad: torch.Tensor,
    *,
    servo_neutral: float,
    servo_half_span: float,
    yaw_limit: float,
    l_rest: float,
) -> torch.Tensor:
    """Build differentiable `[B, 49]` proprioceptive + phase observation directly from `DiffRomState`."""
    sv_norm = (state.servo - servo_neutral) / max(servo_half_span, 1e-3)
    yaw_q = compute_yaw_angles_diff(state.x) / max(yaw_limit, 1e-3)

    v_com = state.v[:, :, :3].mean(dim=1) * 5.0
    w_com = state.v[:, :, 3:].mean(dim=1)

    p_even = state.x[:, 0::2, :3]
    p_odd = state.x[:, 1::2, :3]
    seg_len = (torch.linalg.vector_norm(p_odd - p_even, dim=-1) - l_rest) / 0.03

    rel_z = (state.x[:, :, 2] - 0.088) / 0.03
    R = _quat_to_mat_diff(state.x[:, :, 3:])
    upright = R[:, :, 2, 2]

    ph = torch.stack(
        (
            torch.sin(phase_rad),
            torch.cos(phase_rad),
            torch.sin(2.0 * phase_rad),
            torch.cos(2.0 * phase_rad),
        ),
        dim=-1,
    )
    return torch.cat((sv_norm, yaw_q, v_com, w_com, seg_len, rel_z, upright, ph), dim=-1)


class ShacActor(nn.Module):
    """Closed-loop phase-modulated neural policy (`45D state -> 14x4 harmonic coeffs -> 14D action`)."""

    def __init__(
        self,
        state_dim: int = SHAC_STATE_DIM,
        phase_dim: int = SHAC_PHASE_DIM,
        act_dim: int = SHAC_ACT_DIM,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.phase_dim = int(phase_dim)
        self.act_dim = int(act_dim)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, self.act_dim * self.phase_dim),
        )
        # Small init keeps initial deterministic policy near stationary (~0-3 mm/s)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.04)
        nn.init.zeros_(self.net[-1].bias)

    def forward_with_raw(
        self,
        obs: torch.Tensor,
        *,
        noise_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_obs = obs[:, : self.state_dim]
        ph = obs[:, self.state_dim : self.state_dim + self.phase_dim]
        coeffs = self.net(s_obs).view(-1, self.act_dim, self.phase_dim)
        raw = (coeffs * ph[:, None, :]).sum(dim=-1)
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


class ShacCritic(nn.Module):
    """Value network `V(obs)` for SHAC terminal bootstrapping."""

    def __init__(self, obs_dim: int = SHAC_OBS_DIM, hidden_dim: int = 128) -> None:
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


class ShacTrainer:
    """Short-Horizon Actor-Critic (SHAC) trainer powered by `DiffRomHyperGpu`."""

    def __init__(
        self,
        cfg: ShacConfig | None = None,
        *,
        hardware: HardwareConfig | None = None,
        sim: DiffRomHyperGpu | None = None,
        device: str | torch.device = 'cuda',
    ) -> None:
        self.cfg = cfg if cfg is not None else ShacConfig()
        if self.cfg.batch_size < 1 or self.cfg.horizon < 1 or self.cfg.substeps_per_step < 1 or self.cfg.iterations < 1:
            raise ValueError('ShacConfig batch_size, horizon, substeps_per_step, and iterations must be >= 1')
        self.device = torch.device(device)
        if hardware is None and sim is not None:
            hardware = sim.hardware
        if hardware is None:
            hardware = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
        self.hardware = hardware

        if sim is not None:
            if sim.batch != self.cfg.batch_size:
                raise ValueError(f'Provided sim.batch={sim.batch} != cfg.batch_size={self.cfg.batch_size}')
            self.sim = sim
        else:
            self.sim = DiffRomHyperGpu(
                batch=self.cfg.batch_size,
                dt=self.cfg.dt,
                device=self.device,
                hardware=self.hardware,
                ground_contact=True,
            )

        self.ctrl_dt = float(self.cfg.substeps_per_step) * float(self.sim.dt)
        self.sv_min = float(self.hardware.servo_min_rad) + 0.08
        self.sv_max = float(self.hardware.servo_max_rad) - 0.08
        self.sv_neutral = float(self.hardware.servo_neutral_rad)
        self.sv_half_span = 0.5 * (self.sv_max - self.sv_min)
        self.sv_amp = min(float(self.cfg.servo_amp_rad), self.sv_half_span - 0.05)
        self.yaw_limit = float(self.hardware.yaw_action_limit_rad) * float(self.cfg.yaw_action_scale)
        self.sv_step_cap = float(self.cfg.servo_slew_frac) * float(self.sim.servo_speed_limit_val) * self.ctrl_dt

        torch.manual_seed(self.cfg.seed)
        self._gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed)

        self.actor = ShacActor(SHAC_STATE_DIM, SHAC_PHASE_DIM, SHAC_ACT_DIM, self.cfg.hidden_dim).to(self.device)
        self.critic = ShacCritic(SHAC_OBS_DIM, self.cfg.hidden_dim).to(self.device)
        self.target_critic = ShacCritic(SHAC_OBS_DIM, self.cfg.hidden_dim).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr, betas=(0.7, 0.95))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr, betas=(0.7, 0.95))

        self._diff_params = self.sim.default_diff_params(requires_grad=False)
        self._reset_template = self.sim.initial_state(settle_steps=self.cfg.settle_steps)

    def _map_action(
        self,
        state: DiffRomState,
        action: torch.Tensor,
        *,
        clamp_grad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map normalized `action [B, 14] in [-1, 1]` to slew-safe `(servo_des, yaw_des)`."""
        sv_tgt_cmd = (self.sv_neutral + self.sv_amp * action[:, :10]).clamp(self.sv_min, self.sv_max)
        delta = self.sv_step_cap * torch.tanh((sv_tgt_cmd - state.servo) / max(self.sv_step_cap, 1e-4))
        servo_des = (state.servo + delta).clamp(self.sv_min, self.sv_max)
        yaw_des = self.yaw_limit * action[:, 10:]
        if clamp_grad and self.cfg.action_grad_max_norm > 0.0:
            servo_des = _GradDecayClamp.apply(servo_des, 1.0, self.cfg.action_grad_max_norm)
            yaw_des = _GradDecayClamp.apply(yaw_des, 1.0, self.cfg.action_grad_max_norm)
        return servo_des, yaw_des

    def _step_reward(
        self,
        prev_state: DiffRomState,
        next_state: DiffRomState,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        raw_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable per-step locomotion reward and forward speed (m/s, -X direction)."""
        x_prev = prev_state.x[:, :, 0].mean(dim=1)
        x_next = next_state.x[:, :, 0].mean(dim=1)
        v_fwd = (x_prev - x_next) / self.ctrl_dt

        y_com = next_state.x[:, :, 1].mean(dim=1)
        vy_com = next_state.v[:, :, 1].mean(dim=1)
        R_next = _quat_to_mat_diff(next_state.x[:, :, 3:])
        upright_err = (1.0 - R_next[:, :, 2, 2]).clamp_min(0.0).mean(dim=1)

        cfg = self.cfg
        rew = (
            cfg.w_fwd * v_fwd
            - cfg.w_lat_pos * y_com.square()
            - cfg.w_lat_vel * vy_com.square()
            - cfg.w_upright * upright_err
            - cfg.w_action * action.square().mean(dim=1)
            - cfg.w_action_rate * (action - prev_action).square().mean(dim=1)
            - cfg.w_preact * raw_action.square().mean(dim=1)
        )
        return rew, v_fwd

    def _compute_obs(self, state: DiffRomState, phase_rad: torch.Tensor) -> torch.Tensor:
        return compute_shac_obs(
            state,
            phase_rad,
            servo_neutral=self.sv_neutral,
            servo_half_span=self.sv_half_span,
            yaw_limit=self.yaw_limit,
            l_rest=float(self.sim.rom.L_rest),
        )

    @torch.no_grad()
    def evaluate(self, steps: int = 75, warmup_steps: int = 12) -> float:
        """Evaluate steady-state deterministic forward speed (mm/s) across full gait cycle."""
        B = self.cfg.batch_size
        state = self._reset_template.clone()
        phase = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(B, 1)), B, device=self.device, dtype=torch.float32)
        dphase = 2.0 * math.pi * self.cfg.gait_freq_hz * self.ctrl_dt
        for _ in range(int(warmup_steps)):
            obs = self._compute_obs(state, phase)
            act = self.actor(obs, noise_std=0.0)
            sv_des, yw_des = self._map_action(state, act, clamp_grad=False)
            state = self.sim.step_diff(state, sv_des, yw_des, self._diff_params, substeps=self.cfg.substeps_per_step)
            phase = phase + dphase
        x0 = state.x[:, :, 0].mean(dim=1).clone()
        for _ in range(int(steps)):
            obs = self._compute_obs(state, phase)
            act = self.actor(obs, noise_std=0.0)
            sv_des, yw_des = self._map_action(state, act, clamp_grad=False)
            state = self.sim.step_diff(state, sv_des, yw_des, self._diff_params, substeps=self.cfg.substeps_per_step)
            phase = phase + dphase
        x1 = state.x[:, :, 0].mean(dim=1)
        total_t = max(int(steps) * self.ctrl_dt, 1e-6)
        return float(((x0 - x1) / total_t).mean().item()) * 1000.0

    def train(self, iterations: int | None = None) -> ShacTrainResult:
        """Run SHAC analytic-gradient RL training loop and return training history + metrics."""
        cfg = self.cfg
        n_iters = int(cfg.iterations if iterations is None else iterations)
        B = cfg.batch_size
        H = cfg.horizon
        dphase = 2.0 * math.pi * cfg.gait_freq_hz * self.ctrl_dt

        init_eval_speed = self.evaluate(steps=75, warmup_steps=12)

        state = self._reset_template.clone()
        phase = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(B, 1)), B, device=self.device, dtype=torch.float32)
        ep_steps = torch.linspace(0, max(cfg.episode_steps - H, 1), B, device=self.device).to(torch.int32)
        prev_action = torch.zeros((B, SHAC_ACT_DIM), device=self.device, dtype=torch.float32)

        t_start = time.perf_counter()
        history: list[ShacMetrics] = []
        best_speed = -1e9
        best_actor_state: dict[str, torch.Tensor] | None = None

        for it in range(n_iters):
            t_it = time.perf_counter()

            # Smooth cosine learning-rate decay
            lr_scale = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * it / max(n_iters - 1, 1)))
            for pg in self.actor_opt.param_groups:
                pg['lr'] = cfg.actor_lr * lr_scale

            # -----------------------------------------------------------------
            # 1. Differentiable H-step Rollout + Analytic Actor Gradient Step
            # -----------------------------------------------------------------
            self.actor_opt.zero_grad(set_to_none=True)
            cur_state = state.detach()
            cur_phase = phase.clone()
            cur_prev_act = prev_action.detach()

            obs_list: list[torch.Tensor] = []
            rew_list: list[torch.Tensor] = []
            speed_list: list[torch.Tensor] = []

            discounted_return = torch.zeros((B,), device=self.device, dtype=torch.float32)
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
                sv_des_t, yw_des_t = self._map_action(cur_state, act_t, clamp_grad=True)

                next_state = self.sim.step_diff(
                    cur_state,
                    sv_des_t,
                    yw_des_t,
                    self._diff_params,
                    substeps=cfg.substeps_per_step,
                )
                horizon_failed = horizon_failed | (self.sim.last_failed != 0)
                rew_t, v_fwd_t = self._step_reward(cur_state, next_state, act_t, cur_prev_act, raw_t)
                discounted_return = discounted_return + gamma_pow * rew_t
                gamma_pow *= cfg.gamma

                rew_list.append(rew_t.detach())
                speed_list.append(v_fwd_t.detach())

                cur_state = next_state
                cur_phase = cur_phase + dphase
                cur_prev_act = act_t

            # Terminal bootstrap value from EMA target critic
            obs_H = self._compute_obs(cur_state, cur_phase)
            v_term = self.target_critic(obs_H)
            total_return = discounted_return + gamma_pow * v_term

            valid = torch.isfinite(total_return) & (~horizon_failed)
            if bool(valid.any()):
                actor_loss = -total_return[valid].mean()
                actor_loss.backward()
                for p in self.actor.parameters():
                    if p.grad is not None:
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                grad_norm = float(nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm).item())
                self.actor_opt.step()
                actor_loss_val = float(actor_loss.item())
            else:
                grad_norm = 0.0
                actor_loss_val = 0.0

            # -----------------------------------------------------------------
            # 2. Critic Update via TD(lambda) on Detached H-Step Trajectory
            # -----------------------------------------------------------------
            with torch.no_grad():
                obs_batch = torch.stack(obs_list, dim=0)
                rew_batch = torch.stack(rew_list, dim=0)
                v_next = self.target_critic(obs_H.detach())
                v_targets = torch.empty((H, B), device=self.device, dtype=torch.float32)
                lam_ret = v_next
                for t in range(H - 1, -1, -1):
                    v_t_boot = self.target_critic(obs_batch[t])
                    lam_ret = rew_batch[t] + cfg.gamma * lam_ret
                    v_targets[t] = lam_ret
                    lam_ret = (1.0 - cfg.td_lambda) * v_t_boot + cfg.td_lambda * lam_ret

                obs_flat = obs_batch.reshape(H * B, SHAC_OBS_DIM)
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

            # -----------------------------------------------------------------
            # 3. Continuing State Carry-Over + Selective Episode/Safety Reset
            # -----------------------------------------------------------------
            with torch.no_grad():
                state = cur_state.detach()
                phase = torch.remainder(cur_phase, 2.0 * math.pi)
                prev_action = cur_prev_act.detach()
                ep_steps = ep_steps + H

                R_end = _quat_to_mat_diff(state.x[:, :, 3:])
                flipped = R_end[:, :, 2, 2].amin(dim=1) < 0.55
                nonfinite = (~torch.isfinite(state.x).all(dim=(1, 2))) | (~torch.isfinite(state.v).all(dim=(1, 2)))
                done = (ep_steps >= cfg.episode_steps) | flipped | nonfinite | horizon_failed
                if bool(done.any()):
                    state = state.where_reset(done, self._reset_template)
                    ep_steps = torch.where(done, torch.zeros_like(ep_steps), ep_steps)
                    prev_action = torch.where(done[:, None], torch.zeros_like(prev_action), prev_action)
                    rand_ph = torch.rand((B,), device=self.device, dtype=torch.float32, generator=self._gen) * (2.0 * math.pi)
                    phase = torch.where(done, rand_ph, phase)

                mean_speed_mm_s = float(torch.stack(speed_list, dim=0).mean().item()) * 1000.0
                mean_rew = float(rew_batch.mean().item())
                if mean_speed_mm_s > best_speed:
                    best_speed = mean_speed_mm_s
                    best_actor_state = {k: v.detach().clone() for k, v in self.actor.state_dict().items()}

            step_ms = (time.perf_counter() - t_it) * 1000.0
            history.append(
                ShacMetrics(
                    iteration=it,
                    mean_speed_mm_s=mean_speed_mm_s,
                    mean_reward=mean_rew,
                    actor_loss=actor_loss_val,
                    critic_loss=critic_loss_val,
                    actor_grad_norm=grad_norm,
                    step_ms=step_ms,
                )
            )

        if best_actor_state is not None:
            self.actor.load_state_dict(best_actor_state)
        eval_speed = self.evaluate(steps=75, warmup_steps=12)
        elapsed_s = time.perf_counter() - t_start
        return ShacTrainResult(
            initial_speed_mm_s=history[0].mean_speed_mm_s if history else 0.0,
            final_speed_mm_s=history[-1].mean_speed_mm_s if history else 0.0,
            best_speed_mm_s=best_speed,
            initial_eval_speed_mm_s=init_eval_speed,
            eval_speed_mm_s=eval_speed,
            initial_reward=history[0].mean_reward if history else 0.0,
            final_reward=history[-1].mean_reward if history else 0.0,
            elapsed_s=elapsed_s,
            history=history,
            actor=self.actor,
            critic=self.critic,
        )
