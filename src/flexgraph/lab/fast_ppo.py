"""Ultra-Fast Native Windows/Blackwell ``torch.cuda.CUDAGraph`` PPO Trainer (`FastGpuPPO`).

Designed for zero-sync GPU vectorized environments (such as ``FusedGo2QuadrupedEnv``):
  - Asymmetric Actor-Critic MLP (default ``[512, 256, 128]`` ELU/SiLU matching Isaac Lab ``rsl_rl``)
  - Device-resident FP32 Welford observation normalization (in-place GPU updates, zero CPU sync)
  - Exact Z2 bilateral mirror symmetry augmentation (strictly on-policy PPO ratio + symmetric
    actor/critic consistency loss, zero off-policy KL distortion)
  - Full ``torch.cuda.CUDAGraph`` capture for BOTH:
      1. Single-step & full-horizon rollout (``act + env.step_inplace`` + bootstrap + GAE)
      2. PPO minibatch update (``gather + mirror + fwd + loss + bwd + clip_grad_norm +
         capturable fused Adam + logstd clamp``)
  - Numerically aligned with eager PPO execution (snapshot-and-restore capture is 100%
    side-effect free on weights and optimizer state).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence

import torch
from torch import nn

__all__ = [
    'FastPPOConfig',
    'FastRunningNorm',
    'SymmetrySpec',
    'AsymmetricActorCritic',
    'FastGpuPPO',
    'build_go2_symmetry_spec',
]

_LOG_2PI = math.log(2.0 * math.pi)


class ZeroSyncGpuEnvProtocol(Protocol):
    """Minimal protocol required by ``FastGpuPPO`` for full-graph zero-sync training."""

    num_envs: int
    obs_dim: int
    critic_obs_dim: int
    action_dim: int
    device: torch.device
    obs_buf: torch.Tensor
    critic_obs_buf: torch.Tensor
    rew_buf: torch.Tensor
    term_buf: torch.Tensor
    trunc_buf: torch.Tensor

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]: ...
    def step_inplace(self, actions: torch.Tensor) -> None: ...


# ---------------------------------------------------------------------------
# Configuration & Symmetry Specification
# ---------------------------------------------------------------------------
@dataclass
class FastPPOConfig:
    """Hyperparameters and CUDA-Graph settings for ``FastGpuPPO``."""

    horizon: int = 24
    epochs: int = 5
    num_minibatches: int = 4
    lr: float = 1.0e-3
    min_lr: float = 1.0e-5
    max_lr: float = 1.0e-2
    desired_kl: float = 0.01
    adaptive_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 1.0
    use_clipped_value_loss: bool = True
    entropy_coef: float = 0.005
    sym_coef: float = 0.50
    max_grad_norm: float = 1.0
    initial_std: float = 0.80
    min_std: float = 0.12
    max_std: float = 1.50
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    activation: str = 'elu'
    use_cuda_graph: bool = True
    capture_rollout_graph: bool = True
    amp_bf16: bool = True
    symmetry_aug: bool = True
    normalize_obs: bool = True
    normalize_adv: bool = True
    obs_clip: float = 10.0
    seed: int = 42


@dataclass
class SymmetrySpec:
    """Index permutations and sign flips for exact Z2 bilateral mirror symmetry."""

    obs_perm: torch.Tensor     # [obs_dim] long
    obs_sign: torch.Tensor     # [obs_dim] float32
    critic_perm: torch.Tensor  # [critic_obs_dim] long
    critic_sign: torch.Tensor  # [critic_obs_dim] float32
    act_perm: torch.Tensor     # [action_dim] long
    act_sign: torch.Tensor     # [action_dim] float32

    def to(self, device: torch.device | str) -> 'SymmetrySpec':
        dev = torch.device(device)
        return SymmetrySpec(
            obs_perm=self.obs_perm.to(device=dev, dtype=torch.long).contiguous(),
            obs_sign=self.obs_sign.to(device=dev, dtype=torch.float32).contiguous(),
            critic_perm=self.critic_perm.to(device=dev, dtype=torch.long).contiguous(),
            critic_sign=self.critic_sign.to(device=dev, dtype=torch.float32).contiguous(),
            act_perm=self.act_perm.to(device=dev, dtype=torch.long).contiguous(),
            act_sign=self.act_sign.to(device=dev, dtype=torch.float32).contiguous(),
        )

    def mirror_obs(self, obs: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            return torch.index_select(obs, -1, self.obs_perm) * self.obs_sign
        torch.index_select(obs, -1, self.obs_perm, out=out)
        out.mul_(self.obs_sign)
        return out

    def mirror_critic_obs(self, cobs: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            return torch.index_select(cobs, -1, self.critic_perm) * self.critic_sign
        torch.index_select(cobs, -1, self.critic_perm, out=out)
        out.mul_(self.critic_sign)
        return out

    def mirror_actions(self, actions: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            return torch.index_select(actions, -1, self.act_perm) * self.act_sign
        torch.index_select(actions, -1, self.act_perm, out=out)
        out.mul_(self.act_sign)
        return out


def build_go2_symmetry_spec(
    *,
    obs_dim: int = 48,
    critic_obs_dim: int | None = None,
    height_scan_shape: tuple[int, int] | None = None,
    leg_swap: tuple[int, int, int, int] = (1, 0, 3, 2),
    hip_mirror_sign: float = -1.0,
    thigh_mirror_sign: float = 1.0,
    calf_mirror_sign: float = 1.0,
    extra_critic_perm: Sequence[int] | None = None,
    extra_critic_sign: Sequence[float] | None = None,
    device: torch.device | str = 'cuda',
) -> SymmetrySpec:
    """Build exact Z2 left-right mirror tables for standard 48D (+ optional height scan) Go2 obs.

    Standard 48D proprioceptive layout (Isaac Lab Go2):
      - ``[0:3]``   base_lin_vel (vx, vy, vz)      -> signs ``[+1, -1, +1]``
      - ``[3:6]``   base_ang_vel (wx, wy, wz)      -> signs ``[-1, +1, -1]``
      - ``[6:9]``   projected_gravity (gx, gy, gz) -> signs ``[+1, -1, +1]``
      - ``[9:12]``  commands (vx, vy, wz)          -> signs ``[+1, -1, -1]``
      - ``[12:24]`` dof_pos_rel (4 legs x 3)       -> swap legs, signs ``[hip, thigh, calf]``
      - ``[24:36]`` dof_vel (4 legs x 3)           -> swap legs, signs ``[hip, thigh, calf]``
      - ``[36:48]`` last_action (4 legs x 3)       -> swap legs, signs ``[hip, thigh, calf]``
      - ``[48:..]`` optional height scan ``(H, W)`` -> reverse Y column ``w -> W - 1 - w``
    """
    dev = torch.device(device)
    cobs_dim = obs_dim if critic_obs_dim is None else int(critic_obs_dim)

    act_perm: list[int] = []
    act_sign: list[float] = []
    leg_signs = (float(hip_mirror_sign), float(thigh_mirror_sign), float(calf_mirror_sign))
    for leg in range(4):
        src_leg = int(leg_swap[leg])
        for j in range(3):
            act_perm.append(src_leg * 3 + j)
            act_sign.append(leg_signs[j])

    obs_perm: list[int] = list(range(12))
    obs_sign: list[float] = [
        1.0, -1.0, 1.0,   # base_lin_vel
        -1.0, 1.0, -1.0,  # base_ang_vel
        1.0, -1.0, 1.0,   # projected_gravity
        1.0, -1.0, -1.0,  # commands
    ]
    for block_off in (12, 24, 36):
        obs_perm.extend(block_off + p for p in act_perm)
        obs_sign.extend(act_sign)

    if height_scan_shape is not None:
        H, W = int(height_scan_shape[0]), int(height_scan_shape[1])
        base_off = len(obs_perm)
        for h in range(H):
            for w in range(W):
                obs_perm.append(base_off + h * W + (W - 1 - w))
                obs_sign.append(1.0)

    while len(obs_perm) < obs_dim:
        obs_perm.append(len(obs_perm))
        obs_sign.append(1.0)
    obs_perm = obs_perm[:obs_dim]
    obs_sign = obs_sign[:obs_dim]

    critic_perm = list(obs_perm)
    critic_sign = list(obs_sign)
    extra_n = max(0, cobs_dim - len(critic_perm))
    if extra_n > 0:
        off = len(critic_perm)
        if extra_critic_perm is not None and extra_critic_sign is not None:
            if len(extra_critic_perm) != extra_n or len(extra_critic_sign) != extra_n:
                raise ValueError(
                    f'extra_critic_perm/sign length ({len(extra_critic_perm)}) must match extra critic dims ({extra_n})'
                )
            critic_perm.extend(off + int(p) for p in extra_critic_perm)
            critic_sign.extend(float(s) for s in extra_critic_sign)
        else:
            for k in range(extra_n):
                critic_perm.append(off + k)
                critic_sign.append(1.0)
    critic_perm = critic_perm[:cobs_dim]
    critic_sign = critic_sign[:cobs_dim]

    return SymmetrySpec(
        obs_perm=torch.tensor(obs_perm, device=dev, dtype=torch.long),
        obs_sign=torch.tensor(obs_sign, device=dev, dtype=torch.float32),
        critic_perm=torch.tensor(critic_perm, device=dev, dtype=torch.long),
        critic_sign=torch.tensor(critic_sign, device=dev, dtype=torch.float32),
        act_perm=torch.tensor(act_perm, device=dev, dtype=torch.long),
        act_sign=torch.tensor(act_sign, device=dev, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Device-Resident FP32 Welford Observation Normalizer
# ---------------------------------------------------------------------------
class FastRunningNorm(nn.Module):
    """Device-resident FP32 Welford normalizer with cached ``inv_std`` (zero CPU sync, CUDAGraph safe)."""

    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-4, min_var: float = 1e-3) -> None:
        super().__init__()
        self.dim = int(dim)
        self.clip = float(clip)
        self.min_var = float(min_var)
        self.register_buffer('mean', torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer('var', torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer('inv_std', torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer('count', torch.tensor(float(eps), dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Strictly in-place Welford batch merge on GPU (preserves all VRAM pointers for CUDAGraph)."""
        flat = x.reshape(-1, self.dim).float()
        n = float(flat.shape[0])
        if n <= 0.0:
            return
        bm = flat.mean(dim=0)
        bv = flat.var(dim=0, unbiased=False)
        delta = bm - self.mean
        tot = self.count + n
        w = n / tot
        one_m_w = self.count / tot
        self.mean.add_(delta * w)
        new_var = self.var * one_m_w + bv * w + delta.square() * (one_m_w * w)
        self.var.copy_(new_var.clamp_min(self.min_var))
        self.inv_std.copy_(self.var.clamp_min(self.min_var).rsqrt())
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x.float() - self.mean) * self.inv_std).clamp(-self.clip, self.clip)


# ---------------------------------------------------------------------------
# Asymmetric Actor-Critic MLP ([512, 256, 128] ELU/SiLU)
# ---------------------------------------------------------------------------
def _make_activation(name: str) -> nn.Module:
    key = name.lower().strip()
    if key == 'elu':
        return nn.ELU()
    if key == 'silu':
        return nn.SiLU()
    if key == 'relu':
        return nn.ReLU()
    if key == 'tanh':
        return nn.Tanh()
    raise ValueError(f'Unsupported activation {name!r}; expected elu, silu, relu, or tanh')


def _build_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, activation: str, last_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(in_dim)
    for h in hidden_dims:
        lin = nn.Linear(prev, int(h))
        nn.init.orthogonal_(lin.weight, math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(_make_activation(activation))
        prev = int(h)
    head = nn.Linear(prev, int(out_dim))
    nn.init.orthogonal_(head.weight, float(last_gain))
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class AsymmetricActorCritic(nn.Module):
    """Isaac-Lab ``rsl_rl`` style Asymmetric Actor-Critic MLP with FP32 Welford normalization."""

    def __init__(
        self,
        obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        *,
        actor_hidden_dims: Sequence[int] = (512, 256, 128),
        critic_hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = 'elu',
        initial_std: float = 0.80,
        min_std: float = 0.12,
        max_std: float = 1.50,
        normalize_obs: bool = True,
        obs_clip: float = 10.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.normalize_obs = bool(normalize_obs)
        self.min_logstd = math.log(max(float(min_std), 1e-3))
        self.max_logstd = math.log(max(float(max_std), float(min_std) + 1e-3))

        self.obs_norm = FastRunningNorm(self.obs_dim, clip=obs_clip)
        self.critic_norm = FastRunningNorm(self.critic_obs_dim, clip=obs_clip)
        self.actor = _build_mlp(self.obs_dim, actor_hidden_dims, self.action_dim, activation, last_gain=0.01)
        self.critic = _build_mlp(self.critic_obs_dim, critic_hidden_dims, 1, activation, last_gain=1.0)
        self.logstd = nn.Parameter(torch.full((self.action_dim,), math.log(max(float(initial_std), 0.05))))

    def _norm_actor(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_norm(obs) if self.normalize_obs else obs

    def _norm_critic(self, cobs: torch.Tensor) -> torch.Tensor:
        return self.critic_norm(cobs) if self.normalize_obs else cobs

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self._norm_actor(obs))

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor_mean(obs).float()

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self._norm_critic(critic_obs)).squeeze(-1).float()

    def _clamped_logstd(self) -> torch.Tensor:
        return self.logstd.float().clamp(self.min_logstd, self.max_logstd)

    def act_stochastic(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample Gaussian action and return ``(action, logp, loc, std, value)`` in FP32."""
        loc = self.actor_mean(obs).float()
        val = self.value(critic_obs)
        log_std = self._clamped_logstd()
        std = log_std.exp().expand_as(loc)
        eps = torch.randn_like(loc) if noise is None else noise.float()
        action = loc + std * eps
        inv_std = (-log_std).exp()
        z = (action - loc) * inv_std
        logp = -0.5 * (z.square() + 2.0 * log_std + _LOG_2PI).sum(dim=-1)
        return action, logp, loc, std, val

    def evaluate(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ``(logp, entropy, value, loc, std)`` in FP32 for PPO update."""
        loc = self.actor_mean(obs).float()
        val = self.value(critic_obs)
        log_std = self._clamped_logstd()
        std = log_std.exp().expand_as(loc)
        inv_std = (-log_std).exp()
        z = (actions.float() - loc) * inv_std
        logp = -0.5 * (z.square() + 2.0 * log_std + _LOG_2PI).sum(dim=-1)
        entropy = (0.5 * (1.0 + _LOG_2PI) + log_std).sum().expand(loc.shape[0])
        return logp, entropy, val, loc, std


# ---------------------------------------------------------------------------
# Native CUDA-Graph PPO Trainer
# ---------------------------------------------------------------------------
class FastGpuPPO:
    """Zero-sync native ``torch.cuda.CUDAGraph`` PPO trainer for vectorized GPU environments."""

    def __init__(
        self,
        env: Any,
        cfg: FastPPOConfig | None = None,
        *,
        symmetry_spec: SymmetrySpec | None = None,
        model: AsymmetricActorCritic | None = None,
    ) -> None:
        self.env = env
        self.cfg = cfg if cfg is not None else FastPPOConfig()
        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)
        self.obs_dim = int(env.obs_dim)
        self.critic_obs_dim = int(getattr(env, 'critic_obs_dim', self.obs_dim))
        self.action_dim = int(env.action_dim)

        if self.device.type == 'cuda':
            torch.set_float32_matmul_precision('high')
            torch.backends.cudnn.allow_tf32 = True

        self.use_cuda_graph = bool(self.cfg.use_cuda_graph and self.device.type == 'cuda')
        self.use_amp = bool(self.cfg.amp_bf16 and self.device.type == 'cuda')
        self._amp_ctx = (
            (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16))
            if self.use_amp
            else nullcontext
        )

        # Resolve Z2 symmetry specification
        if symmetry_spec is None and self.cfg.symmetry_aug and hasattr(env, 'symmetry_spec'):
            symmetry_spec = env.symmetry_spec()
        self.sym: SymmetrySpec | None = symmetry_spec.to(self.device) if (self.cfg.symmetry_aug and symmetry_spec is not None) else None
        self.sym_aug: bool = self.sym is not None

        if model is None:
            torch.manual_seed(int(self.cfg.seed))
            if self.device.type == 'cuda':
                torch.cuda.manual_seed_all(int(self.cfg.seed))
            self.model = AsymmetricActorCritic(
                obs_dim=self.obs_dim,
                critic_obs_dim=self.critic_obs_dim,
                action_dim=self.action_dim,
                actor_hidden_dims=self.cfg.actor_hidden_dims,
                critic_hidden_dims=self.cfg.critic_hidden_dims,
                activation=self.cfg.activation,
                initial_std=self.cfg.initial_std,
                min_std=self.cfg.min_std,
                max_std=self.cfg.max_std,
                normalize_obs=self.cfg.normalize_obs,
                obs_clip=self.cfg.obs_clip,
            ).to(self.device)
        else:
            self.model = model.to(self.device)

        self.current_lr: float = float(self.cfg.lr)
        self._lr_tensor: torch.Tensor | None = None
        if self.use_cuda_graph:
            self._lr_tensor = torch.tensor(self.current_lr, device=self.device, dtype=torch.float32)
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self._lr_tensor,
                eps=1e-5,
                fused=True,
                capturable=True,
            )
        else:
            adam_kw: dict[str, Any] = {'fused': True} if self.device.type == 'cuda' else {}
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.current_lr, eps=1e-5, **adam_kw)

        self._grad_params = list(self.model.parameters())

        # Persistent rollout buffers (fixed VRAM addresses for CUDAGraph)
        H = int(self.cfg.horizon)
        B = self.num_envs
        self.horizon = H
        self.base_batch = H * B
        self.num_minibatches = max(1, min(int(self.cfg.num_minibatches), self.base_batch))
        self.half_mb = self.base_batch // self.num_minibatches
        self.full_mb = (2 * self.half_mb) if self.sym_aug else self.half_mb

        dev = self.device
        self.buf_obs = torch.zeros((H, B, self.obs_dim), device=dev, dtype=torch.float32)
        self.buf_cobs = torch.zeros((H, B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.buf_act = torch.zeros((H, B, self.action_dim), device=dev, dtype=torch.float32)
        self.buf_logp = torch.zeros((H, B), device=dev, dtype=torch.float32)
        self.buf_loc = torch.zeros((H, B, self.action_dim), device=dev, dtype=torch.float32)
        self.buf_std = torch.full((H, B, self.action_dim), float(self.cfg.initial_std), device=dev, dtype=torch.float32)
        self.buf_val = torch.zeros((H, B), device=dev, dtype=torch.float32)
        self.buf_rew = torch.zeros((H, B), device=dev, dtype=torch.float32)
        self.buf_term = torch.zeros((H, B), device=dev, dtype=torch.bool)
        self.buf_trunc = torch.zeros((H, B), device=dev, dtype=torch.bool)
        self.buf_last_val = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.buf_adv = torch.zeros((H, B), device=dev, dtype=torch.float32)
        self.buf_ret = torch.zeros((H, B), device=dev, dtype=torch.float32)
        self._gae_running = torch.zeros((B,), device=dev, dtype=torch.float32)

        # Static flat views
        self.f_obs = self.buf_obs.reshape(self.base_batch, self.obs_dim)
        self.f_cobs = self.buf_cobs.reshape(self.base_batch, self.critic_obs_dim)
        self.f_act = self.buf_act.reshape(self.base_batch, self.action_dim)
        self.f_logp = self.buf_logp.reshape(self.base_batch)
        self.f_loc = self.buf_loc.reshape(self.base_batch, self.action_dim)
        self.f_std = self.buf_std.reshape(self.base_batch, self.action_dim)
        self.f_val = self.buf_val.reshape(self.base_batch)
        self.f_adv = self.buf_adv.reshape(self.base_batch)
        self.f_ret = self.buf_ret.reshape(self.base_batch)

        # Static single-step rollout scratch buffers
        self._step_act = torch.zeros((B, self.action_dim), device=dev, dtype=torch.float32)
        self._step_logp = torch.zeros((B,), device=dev, dtype=torch.float32)
        self._step_loc = torch.zeros((B, self.action_dim), device=dev, dtype=torch.float32)
        self._step_std = torch.full((B, self.action_dim), float(self.cfg.initial_std), device=dev, dtype=torch.float32)
        self._step_val = torch.zeros((B,), device=dev, dtype=torch.float32)

        # Static PPO minibatch gather buffers
        self._cg_sub = torch.arange(self.half_mb, device=dev, dtype=torch.long)
        self._mb_obs = torch.zeros((self.full_mb, self.obs_dim), device=dev, dtype=torch.float32)
        self._mb_cobs = torch.zeros((self.full_mb, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self._mb_act = torch.zeros((self.full_mb, self.action_dim), device=dev, dtype=torch.float32)
        self._mb_ret = torch.zeros((self.full_mb,), device=dev, dtype=torch.float32)
        self._mb_val_old = torch.zeros((self.full_mb,), device=dev, dtype=torch.float32)
        self._mb_adv = torch.zeros((self.half_mb,), device=dev, dtype=torch.float32)
        self._mb_logp = torch.zeros((self.half_mb,), device=dev, dtype=torch.float32)
        self._mb_loc = torch.zeros((self.half_mb, self.action_dim), device=dev, dtype=torch.float32)
        self._mb_std = torch.full((self.half_mb, self.action_dim), float(self.cfg.initial_std), device=dev, dtype=torch.float32)

        # Static stats accumulators: [kl, clip_frac, entropy, v_loss, pol_loss, sym_loss]
        self._opt_stats = torch.zeros(6, device=dev, dtype=torch.float32)
        self._ep_kl = torch.zeros((), device=dev, dtype=torch.float32)
        self._ent_coef_t = torch.tensor(float(self.cfg.entropy_coef), device=dev, dtype=torch.float32)

        # Graph handles
        self.cg_step: torch.cuda.CUDAGraph | None = None
        self.cg_rollout: torch.cuda.CUDAGraph | None = None
        self.cg_ppo: torch.cuda.CUDAGraph | None = None
        self.total_steps: int = 0
        self.iteration: int = 0

        # Ensure env is reset before capture
        self.env.reset()
        if self.use_cuda_graph:
            self._capture_graphs()

    # ------------------------------------------------------------------
    # Core Eager / Graph-Capturable Step Primitives
    # ------------------------------------------------------------------
    def _single_rollout_step_ops(self) -> None:
        """Execute 1 policy inference + env.step_inplace reading/writing fixed env buffers."""
        with torch.no_grad(), self._amp_ctx():
            act, logp, loc, std, val = self.model.act_stochastic(self.env.obs_buf, self.env.critic_obs_buf)
            self._step_act.copy_(act)
            self._step_logp.copy_(logp)
            self._step_loc.copy_(loc)
            self._step_std.copy_(std)
            self._step_val.copy_(val)
        self.env.step_inplace(self._step_act)

    def _full_rollout_and_gae_ops(self) -> None:
        """Execute full H-step rollout + bootstrap value + GAE + adv normalization (zero CPU sync)."""
        H = self.horizon
        gamma = float(self.cfg.gamma)
        lam = float(self.cfg.gae_lambda)
        with torch.no_grad():
            for t in range(H):
                self.buf_obs[t].copy_(self.env.obs_buf)
                self.buf_cobs[t].copy_(self.env.critic_obs_buf)
                with self._amp_ctx():
                    act, logp, loc, std, val = self.model.act_stochastic(
                        self.buf_obs[t], self.buf_cobs[t]
                    )
                self.buf_act[t].copy_(act)
                self.buf_logp[t].copy_(logp)
                self.buf_loc[t].copy_(loc)
                self.buf_std[t].copy_(std)
                self.buf_val[t].copy_(val)

                self.env.step_inplace(self.buf_act[t])
                self.buf_rew[t].copy_(self.env.rew_buf)
                self.buf_term[t].copy_(self.env.term_buf)
                self.buf_trunc[t].copy_(self.env.trunc_buf)

            with self._amp_ctx():
                last_v = self.model.value(self.env.critic_obs_buf)
            self.buf_last_val.copy_(last_v)

            # GAE with RSL-RL zero-sync timeout bootstrap:
            # - terminated: no bootstrap, cut trace
            # - truncated (and not terminated): bootstrap with val[t], cut trace
            # - continuing: bootstrap with next_val, continue trace
            running = self._gae_running
            running.zero_()
            for t in range(H - 1, -1, -1):
                next_v = self.buf_last_val if (t == H - 1) else self.buf_val[t + 1]
                term_t = self.buf_term[t]
                trunc_t = self.buf_trunc[t]
                done_t = term_t | trunc_t
                boot_v = torch.where(trunc_t, self.buf_val[t], next_v)
                not_term = (~term_t).float()
                not_done = (~done_t).float()
                delta = self.buf_rew[t] + gamma * not_term * boot_v - self.buf_val[t]
                running.mul_(gamma * lam * not_done).add_(delta)
                self.buf_adv[t].copy_(running)

            torch.add(self.buf_adv, self.buf_val, out=self.buf_ret)
            if self.cfg.normalize_adv:
                adv_mean = self.buf_adv.mean()
                adv_std = self.buf_adv.std(unbiased=False).clamp_min(1e-6)
                self.buf_adv.sub_(adv_mean).div_(adv_std)

    def _ppo_minibatch_ops(self) -> None:
        """Execute 1 full PPO minibatch update (gather + mirror + fwd + loss + bwd + clip + Adam)."""
        k_sub = self.half_mb
        sub = self._cg_sub
        if self.sym_aug:
            assert self.sym is not None
            torch.index_select(self.f_obs, 0, sub, out=self._mb_obs[:k_sub])
            self.sym.mirror_obs(self._mb_obs[:k_sub], out=self._mb_obs[k_sub:])
            torch.index_select(self.f_cobs, 0, sub, out=self._mb_cobs[:k_sub])
            self.sym.mirror_critic_obs(self._mb_cobs[:k_sub], out=self._mb_cobs[k_sub:])
            torch.index_select(self.f_act, 0, sub, out=self._mb_act[:k_sub])
            self.sym.mirror_actions(self._mb_act[:k_sub], out=self._mb_act[k_sub:])
            torch.index_select(self.f_ret, 0, sub, out=self._mb_ret[:k_sub])
            self._mb_ret[k_sub:].copy_(self._mb_ret[:k_sub])
            torch.index_select(self.f_val, 0, sub, out=self._mb_val_old[:k_sub])
            self._mb_val_old[k_sub:].copy_(self._mb_val_old[:k_sub])
        else:
            torch.index_select(self.f_obs, 0, sub, out=self._mb_obs)
            torch.index_select(self.f_cobs, 0, sub, out=self._mb_cobs)
            torch.index_select(self.f_act, 0, sub, out=self._mb_act)
            torch.index_select(self.f_ret, 0, sub, out=self._mb_ret)
            torch.index_select(self.f_val, 0, sub, out=self._mb_val_old)

        torch.index_select(self.f_adv, 0, sub, out=self._mb_adv)
        torch.index_select(self.f_logp, 0, sub, out=self._mb_logp)
        torch.index_select(self.f_loc, 0, sub, out=self._mb_loc)
        torch.index_select(self.f_std, 0, sub, out=self._mb_std)

        self.optimizer.zero_grad(set_to_none=False)
        with self._amp_ctx():
            new_logp, ent, new_val, loc, std = self.model.evaluate(
                self._mb_obs, self._mb_cobs, self._mb_act
            )

        # Strictly FP32 PPO loss + closed-form Gaussian KL
        clip_eps = float(self.cfg.clip_eps)
        new_lp_o = new_logp[:k_sub]
        new_loc_o = loc[:k_sub]
        new_std_o = std[:k_sub]
        old_std = self._mb_std
        old_loc = self._mb_loc

        log_ratio = (new_lp_o - self._mb_logp).clamp(-8.0, 8.0)
        ratio = log_ratio.exp()
        kl = (
            torch.log((new_std_o / old_std).clamp_min(1e-6))
            + (old_std.square() + (old_loc - new_loc_o).square()) / (2.0 * new_std_o.square().clamp_min(1e-8))
            - 0.5
        ).sum(dim=-1).mean()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

        surr1 = ratio * self._mb_adv
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * self._mb_adv
        pol_loss = -torch.minimum(surr1, surr2).mean()

        if self.cfg.use_clipped_value_loss:
            val_clip = self._mb_val_old + (new_val - self._mb_val_old).clamp(-clip_eps, clip_eps)
            v_loss = 0.5 * torch.maximum(
                (new_val - self._mb_ret).square(),
                (val_clip - self._mb_ret).square(),
            ).mean()
        else:
            v_loss = 0.5 * (new_val - self._mb_ret).square().mean()

        ent_mean = ent[:k_sub].mean()
        loss = pol_loss + float(self.cfg.value_coef) * v_loss - self._ent_coef_t * ent_mean

        if self.sym_aug:
            assert self.sym is not None
            loc_tgt = torch.index_select(new_loc_o, 1, self.sym.act_perm) * self.sym.act_sign
            sym_loss = (
                (loc[k_sub:] - loc_tgt).square().mean()
                + 0.25 * (new_val[k_sub:] - new_val[:k_sub]).square().mean()
            )
            loss = loss + float(self.cfg.sym_coef) * sym_loss
        else:
            sym_loss = torch.zeros_like(pol_loss)

        loss.backward()
        nn.utils.clip_grad_norm_(self._grad_params, float(self.cfg.max_grad_norm))
        self.optimizer.step()
        self.model.logstd.data.clamp_(self.model.min_logstd, self.model.max_logstd)

        with torch.no_grad():
            stats = torch.stack((kl, clip_frac, ent_mean, v_loss, pol_loss, sym_loss)).detach()
            self._opt_stats.add_(stats)
            self._ep_kl.add_(kl.detach())

    # ------------------------------------------------------------------
    # Side-Effect-Free CUDA Graph Capture
    # ------------------------------------------------------------------
    def _capture_graphs(self) -> None:
        """Capture rollout step, full-horizon rollout+GAE, and PPO update graphs side-effect-free."""
        cg_stream = torch.cuda.Stream()
        can_step_inplace = hasattr(self.env, 'step_inplace') and hasattr(self.env, 'obs_buf')

        # 1. Capture PPO minibatch update graph (strictly snapshot & in-place restore weights + Adam state!)
        param_snap = [p.detach().clone() for p in self._grad_params]
        opt_state_snap = {
            id(p): {k: v.detach().clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
            for p, st in self.optimizer.state.items()
        }
        try:
            cg_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cg_stream):
                for _ in range(3):
                    self._ppo_minibatch_ops()
            torch.cuda.current_stream().wait_stream(cg_stream)

            g_ppo = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ppo, stream=cg_stream):
                self._ppo_minibatch_ops()
            torch.cuda.current_stream().wait_stream(cg_stream)
            self.cg_ppo = g_ppo
        except RuntimeError:
            self.cg_ppo = None
        finally:
            with torch.no_grad():
                for p, snap in zip(self._grad_params, param_snap):
                    p.copy_(snap)
                    if p.grad is not None:
                        p.grad.zero_()
                for p, st in self.optimizer.state.items():
                    saved_st = opt_state_snap.get(id(p))
                    for k, v in st.items():
                        if isinstance(v, torch.Tensor):
                            if saved_st is not None and k in saved_st:
                                v.copy_(saved_st[k])
                            else:
                                v.zero_()
                self._opt_stats.zero_()
                self._ep_kl.zero_()
            del param_snap, opt_state_snap

        # 2. Capture rollout step & full-horizon rollout+GAE graphs (then reset env cleanly!)
        if can_step_inplace and self.cfg.capture_rollout_graph:
            try:
                cg_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cg_stream):
                    for _ in range(3):
                        self._single_rollout_step_ops()
                torch.cuda.current_stream().wait_stream(cg_stream)

                g_step = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_step, stream=cg_stream):
                    self._single_rollout_step_ops()
                torch.cuda.current_stream().wait_stream(cg_stream)
                self.cg_step = g_step

                cg_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cg_stream):
                    self._full_rollout_and_gae_ops()
                torch.cuda.current_stream().wait_stream(cg_stream)

                g_roll = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_roll, stream=cg_stream):
                    self._full_rollout_and_gae_ops()
                torch.cuda.current_stream().wait_stream(cg_stream)
                self.cg_rollout = g_roll
            except RuntimeError:
                self.cg_step = None
                self.cg_rollout = None
            finally:
                # Reset env & rollout buffers cleanly so training begins from exact t=0
                self.env.reset()
                self.buf_obs.zero_()
                self.buf_cobs.zero_()
                self.buf_act.zero_()
                self.buf_rew.zero_()
                self.buf_term.zero_()
                self.buf_trunc.zero_()

    # ------------------------------------------------------------------
    # Execution Methods
    # ------------------------------------------------------------------
    def step_rollout_once(self) -> None:
        """Run a single ``act + env.step_inplace`` step via CUDAGraph when captured."""
        if self.cg_step is not None:
            self.cg_step.replay()
        else:
            self._single_rollout_step_ops()

    def collect_rollout(self) -> None:
        """Collect ``horizon * num_envs`` transitions + compute GAE with ZERO CPU syncs."""
        if self.cg_rollout is not None:
            self.cg_rollout.replay()
        else:
            self._full_rollout_and_gae_ops()
        self.total_steps += self.base_batch

    def _set_lr(self, lr: float) -> None:
        self.current_lr = float(lr)
        if self._lr_tensor is not None:
            self._lr_tensor.fill_(self.current_lr)
        else:
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.current_lr

    def update(
        self,
        *,
        perm_list: Sequence[torch.Tensor] | None = None,
        sync_stats: bool = True,
    ) -> dict[str, float]:
        """Run ``epochs`` of PPO minibatch updates on the current rollout buffer."""
        self._opt_stats.zero_()
        n_epochs = int(self.cfg.epochs)
        n_mb = self.num_minibatches
        half_mb = self.half_mb
        total_updates = n_epochs * n_mb

        for ep in range(n_epochs):
            self._ep_kl.zero_()
            perm = (
                perm_list[ep].to(device=self.device, dtype=torch.long)
                if perm_list is not None
                else torch.randperm(self.base_batch, device=self.device)
            )
            for mb in range(n_mb):
                self._cg_sub.copy_(perm[mb * half_mb : (mb + 1) * half_mb])
                if self.cg_ppo is not None:
                    self.cg_ppo.replay()
                else:
                    self._ppo_minibatch_ops()

            if self.cfg.adaptive_lr and self.cfg.desired_kl > 0.0:
                if self._lr_tensor is not None:
                    ep_kl_t = self._ep_kl / float(max(n_mb, 1))
                    hi = ep_kl_t > (float(self.cfg.desired_kl) * 2.0)
                    lo = (ep_kl_t > 0.0) & (ep_kl_t < (float(self.cfg.desired_kl) * 0.5))
                    new_lr = torch.where(
                        hi,
                        (self._lr_tensor / 1.5).clamp_min(float(self.cfg.min_lr)),
                        torch.where(
                            lo,
                            (self._lr_tensor * 1.5).clamp_max(float(self.cfg.max_lr)),
                            self._lr_tensor,
                        ),
                    )
                    self._lr_tensor.copy_(new_lr)
                else:
                    ep_kl = float(self._ep_kl.item()) / max(n_mb, 1)
                    if ep_kl > self.cfg.desired_kl * 2.0:
                        self._set_lr(max(self.cfg.min_lr, self.current_lr / 1.5))
                    elif 0.0 < ep_kl < self.cfg.desired_kl * 0.5:
                        self._set_lr(min(self.cfg.max_lr, self.current_lr * 1.5))

        if not sync_stats:
            return {}

        if self._lr_tensor is not None:
            self.current_lr = float(self._lr_tensor.item())
        s = (self._opt_stats / max(total_updates, 1)).detach().cpu().tolist()
        return {
            'kl': float(s[0]),
            'clip_frac': float(s[1]),
            'entropy': float(s[2]),
            'value_loss': float(s[3]),
            'policy_loss': float(s[4]),
            'sym_loss': float(s[5]),
            'lr': float(self.current_lr),
            'mean_std': float(self.model._clamped_logstd().exp().mean().item()),
        }

    def update_obs_norm(self) -> None:
        """Update actor & critic FP32 Welford normalizers in-place from current rollout buffer."""
        if self.cfg.normalize_obs:
            self.model.obs_norm.update(self.f_obs)
            self.model.critic_norm.update(self.f_cobs)

    def train_iteration(self, *, sync_metrics: bool = True) -> dict[str, float]:
        """Run 1 complete PPO iteration (rollout + PPO update + obs-norm update)."""
        t0 = time.perf_counter()
        self.collect_rollout()
        t_roll = time.perf_counter()
        upd = self.update(sync_stats=sync_metrics)
        self.update_obs_norm()
        self.iteration += 1

        if not sync_metrics:
            return {}

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        t_end = time.perf_counter()
        iter_s = max(t_end - t0, 1e-9)
        roll_s = max(t_roll - t0, 1e-9)
        mean_rew = float(self.buf_rew.mean().item())
        term_rate = float(self.buf_term.float().mean().item())
        trunc_rate = float(self.buf_trunc.float().mean().item())
        return {
            'iteration': float(self.iteration),
            'total_steps': float(self.total_steps),
            'mean_reward': mean_rew,
            'term_rate': term_rate,
            'trunc_rate': trunc_rate,
            'rollout_s': roll_s,
            'iter_s': iter_s,
            'sps': float(self.base_batch) / iter_s,
            **upd,
        }

    def train(
        self,
        num_iterations: int,
        *,
        log_interval: int = 10,
        callback: Callable[[dict[str, float]], None] | None = None,
    ) -> dict[str, Any]:
        """Run ``num_iterations`` of fast GPU PPO training."""
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()
        steps_start = self.total_steps
        history: list[dict[str, float]] = []

        for it in range(1, int(num_iterations) + 1):
            do_log = (it == 1) or (it == num_iterations) or (log_interval > 0 and it % log_interval == 0)
            metrics = self.train_iteration(sync_metrics=do_log)
            if do_log:
                history.append(metrics)
                if callback is not None:
                    callback(metrics)

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        wall_s = max(time.perf_counter() - t_start, 1e-9)
        steps_done = self.total_steps - steps_start
        return {
            'iterations': int(num_iterations),
            'steps': int(steps_done),
            'wall_s': float(wall_s),
            'sps': float(steps_done) / wall_s,
            'cuda_graph_rollout': self.cg_rollout is not None,
            'cuda_graph_step': self.cg_step is not None,
            'cuda_graph_ppo': self.cg_ppo is not None,
            'history': history,
            'final_metrics': history[-1] if history else {},
        }

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._lr_tensor is not None:
            self.current_lr = float(self._lr_tensor.item())
        opt_sd = self.optimizer.state_dict()
        for pg in opt_sd.get('param_groups', ()):
            if isinstance(pg.get('lr'), torch.Tensor):
                pg['lr'] = float(pg['lr'].item())
            if pg.get('capturable', False):
                pg['capturable'] = False
        payload = {
            'schema': 'flexgraph_fast_ppo_v1',
            'cfg': asdict(self.cfg),
            'obs_dim': self.obs_dim,
            'critic_obs_dim': self.critic_obs_dim,
            'action_dim': self.action_dim,
            'model': self.model.state_dict(),
            'optimizer': opt_sd,
            'iteration': int(self.iteration),
            'total_steps': int(self.total_steps),
            'current_lr': float(self.current_lr),
            'extra': extra or {},
        }
        tmp = target.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(target)

    def load(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer'])
            if self.use_cuda_graph and self._lr_tensor is not None:
                self._lr_tensor.fill_(float(ckpt.get('current_lr', self.cfg.lr)))
                for pg in self.optimizer.param_groups:
                    pg['capturable'] = True
                    pg['fused'] = True
                    pg['lr'] = self._lr_tensor
        self.iteration = int(ckpt.get('iteration', 0))
        self.total_steps = int(ckpt.get('total_steps', 0))
        self.current_lr = float(ckpt.get('current_lr', self.cfg.lr))
        return ckpt
