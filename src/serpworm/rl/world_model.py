"""FlexWM v9.1: Proprioceptive Continuous-Deterministic World Model + Soft-MoE Actor-Critic.

Synthesizes 2024-2026 embodied world-model and MoE locomotion advances for high-stiffness
rigid-flexible robots with zero exteroception (no vision, no force sensors):

1. **Dreamer-CDP (Hauri & Zenke, arXiv:2603.07083, ICLR 2026 World Models Workshop) +
   JEPA / VICReg / TD-MPC2 (Hansen et al., ICLR 2024):**
   - Replaces noisy pixel/sensor decoders and high-variance VAE KL bottlenecks with a
     continuous-deterministic RSSM (``h_t`` 64D GRU + ``z_t`` 24D LayerNorm latent) trained
     via multi-step discounted cosine + SmoothL1 latent prediction (Dreamer-CDP) against a
     Polyak EMA target encoder plus VICReg variance/covariance anti-collapse regularization.
   - Residual latent transition ``z_{t+k} = LN(z_{t+k-1} + dz(h_{t+k}, z_{t+k-1}, a_{t+k-1}))``
     remains norm-bounded across full 1.0 s open-loop rollouts (``K = 10`` @ 10 Hz).

2. **WM-LOCO (arXiv:2609.02542, 2026) & MoE-Loco (Huang et al., arXiv:2503.08564, IROS 2025):**
   - Predicts future ``K``-step physical state (7D ``[vx, vy, wz, wall_conf, wall_side, drag,
     slip]``), step rewards, and spike-weighted 3D safety risks (``[wall_force_norm, slip_norm,
     clearance_risk]``) strictly in latent space.
   - Feeds anticipatory latent features ``f_t^WM`` (self-bootstrapped over ``K_plan = 2`` steps
     using a deterministic-distilled latent-action emulator) through a zero-initialized residual
     gate ``tanh(wm_gate) * LN(f_wm)`` alongside a PPO-trainable 4-frame raw proprioceptive skip
     into a vectorized 4-Expert Soft-MoE Actor with mild load-balancing and Z2 router mirror
     invariance, keeping 1-thread CPU TorchScript inference under 1.5 ms.

3. **WMR (arXiv:2502.16230, Feb 2025) — Strict Policy-to-World Gradient Cutoff:**
   - All world-model features (``ctx_enc``, ``h_t``, ``z_t``, ``est_t``, ``f_wm``) are strictly
     ``detach()``-ed (and cached once under ``torch.no_grad()`` before PPO epochs) so PPO
     variance never corrupts multi-step latent dynamics.

Fully drop-in compatible with SerpWorm-RL PPO rollouts (``sample``, ``value``,
``evaluate_full``, ``evaluate_full_dist``, ``cache_world_features``,
``evaluate_from_world_cache``), deterministic evaluators (``action``, ``action_with_estimate``,
``action_with_context``), TorchScript ``DeployableFlexWMActor``, and saddle-safe exact Z2
``GroupEquivariantPolicyWrapper``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields as dc_fields
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from serpworm.rl.him_dreamwaq import (
    _MultiScaleCausalTCN,
    _RightAlignedCausalConv1d,
)
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic, RunningNorm, _tanh_squashed_log_prob

__all__ = [
    'WorldModelConfig',
    'WorldModelState',
    'WorldFeatureCache',
    'ImaginationOutput',
    'ProprioWorldModelActorCritic',
    'build_autonomous_model_from_ckpt',
    'extract_valid_sequence_chunks',
    'mirror_world_model_chunks',
    'compute_risk_targets',
]


class WorldModelState(NamedTuple):
    """Encoded world state and anticipatory rollout summary at step ``t``."""

    h: torch.Tensor              # [B, deter_dim]
    z: torch.Tensor              # [B, latent_dim]
    est_pred: torch.Tensor       # [B, est_size]
    risk_pred: torch.Tensor      # [B, risk_size]
    rew_pred: torch.Tensor       # [B]
    f_wm: torch.Tensor           # [B, f_wm_dim] anticipatory summary fed to actor
    ctx_enc: torch.Tensor        # [B, ctx_in]
    future_est: torch.Tensor     # [B, K_plan, est_size]
    future_risk: torch.Tensor    # [B, K_plan, risk_size]


class WorldFeatureCache(NamedTuple):
    """Detached world-model features cached once before PPO epochs for 3-4x faster updates."""

    ctx_enc: torch.Tensor        # [B, ctx_in]
    h: torch.Tensor              # [B, deter_dim]
    z: torch.Tensor              # [B, latent_dim]
    est_pred: torch.Tensor       # [B, est_size]
    f_wm: torch.Tensor           # [B, f_wm_dim]
    raw_skip: torch.Tensor       # [B, raw_skip_frames * frame_size]

    def index_select(self, idx: torch.Tensor) -> WorldFeatureCache:
        return WorldFeatureCache(
            ctx_enc=self.ctx_enc[idx],
            h=self.h[idx],
            z=self.z[idx],
            est_pred=self.est_pred[idx],
            f_wm=self.f_wm[idx],
            raw_skip=self.raw_skip[idx],
        )


class ImaginationOutput(NamedTuple):
    """Multi-step future physical & latent trajectory imagined over ``K`` steps (up to 1.0 s+)."""

    h_seq: torch.Tensor          # [B, K, deter_dim]
    z_seq: torch.Tensor          # [B, K, latent_dim]
    pred_z_seq: torch.Tensor     # [B, K, latent_dim] (asymmetric JEPA/CDP projection)
    est_seq: torch.Tensor        # [B, K, est_size]
    risk_seq: torch.Tensor       # [B, K, risk_size]
    rew_seq: torch.Tensor        # [B, K]
    act_seq: torch.Tensor        # [B, K, action_size]


@dataclass(frozen=True)
class WorldModelConfig:
    """Hyperparameters for FlexWM v9.1 (ProprioWorldModelActorCritic)."""

    deter_dim: int = 64
    latent_dim: int = 24
    imagine_horizon: int = 10        # K = 10 steps @ 10 Hz = 1.0 s future prediction
    plan_horizon: int = 2            # K_plan = 2 steps (0.2 s) closed-loop deploy anticipation
    num_experts: int = 4             # MoE-Loco / WM-LOCO 4-Expert Soft-MoE Actor
    expert_hidden: int = 128         # Legacy v9.0 fallback width (used when actor_stem_dim == 0)
    actor_stem_dim: int = 256        # v9.1 upgraded Soft-MoE shared stem width
    actor_expert_dim: int = 96       # v9.1 upgraded Soft-MoE per-expert hidden width
    raw_skip_frames: int = 4         # PPO-trainable 4-frame raw proprio skip (0 = legacy v9.0)
    raw_skip_dim: int = 64           # Projected dimension of 4-frame raw skip
    use_wm_gate: bool = True         # Zero-init tanh(wm_gate) * LN(f_wm) cold-start gate
    moe_bal_coef: float = 2e-3       # Gentle Switch/CV^2 MoE load-balancing penalty
    moe_z2_coef: float = 0.05        # Z2 mirror invariance loss on MoE router weights
    risk_spike_alpha: float = 2.0    # Positive-spike emphasis: (1 + alpha * y)
    risk_underpred_alpha: float = 0.35  # Asymmetric under-prediction emphasis on wall & clearance
    risk_size: int = 3               # [wall_force_norm, slip_norm, clearance_risk]
    wm_discount: float = 0.92        # 0.92^9 = 0.472 -> keeps k=10 (1.0 s) strongly supervised
    cdp_coef: float = 1.0            # Multi-step Dreamer-CDP / JEPA latent alignment
    vicreg_var_coef: float = 0.10    # Anti-collapse variance floor (std >= 1.0)
    vicreg_cov_coef: float = 0.04    # Off-diagonal decorrelation penalty
    est_coef: float = 2.0            # Current + K-step future 7D physical state supervision
    risk_coef: float = 1.0           # K-step future 3D safety risk supervision
    reward_coef: float = 0.25        # K-step future step-reward supervision
    latent_act_coef: float = 0.50    # Deterministic-distilled latent-space actor emulator
    cl_rollout_coef: float = 0.50    # Closed-loop K-step self-imagination rollout consistency
    rec_coef: float = 0.0            # Decoder-free by default (Dreamer-CDP); >0 enables ablation decoder
    ema_momentum: float = 0.995
    mean_bound: float = 4.0
    cmd_dim: int = 3                 # 3=[vx,wz,stop]; 7 adds [path_cte,path_herr,path_look_herr,path_active]


def compute_risk_targets(
    wall_mean_n: torch.Tensor,
    slip_m_s: torch.Tensor,
    clearance_m: torch.Tensor,
) -> torch.Tensor:
    """Build normalized 3D physical safety-risk targets in ``[0, 1]`` from env telemetry.

    Channels:
      0. ``wall_force_norm``: ``clamp(wall_mean_n / 4.0, 0, 1)``
      1. ``slip_norm``: ``clamp(slip_m_s / 0.08, 0, 1)``
      2. ``clearance_risk``: ``clamp((0.0065 - clearance_m) / 0.0045, 0, 1)``
         (0.0 above 6.5 mm safe clearance, ~0.49 at nominal 4.3 mm gait, 1.0 at 2.0 mm guard)
    """
    w_n = (wall_mean_n / 4.0).clamp(0.0, 1.0)
    s_n = (slip_m_s / 0.08).clamp(0.0, 1.0)
    c_r = ((0.0065 - clearance_m) / 0.0045).clamp(0.0, 1.0)
    return torch.stack((w_n, s_n, c_r), dim=-1).float()


def extract_valid_sequence_chunks(
    obs_buf: torch.Tensor,
    act_buf: torch.Tensor,
    est_buf: torch.Tensor,
    risk_buf: torch.Tensor,
    rew_buf: torch.Tensor,
    done_buf: torch.Tensor,
    horizon: int,
    max_chunks: int = 1024,
    *,
    next_risk_buf: torch.Tensor | None = None,
    det_act_buf: torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | None:
    """Sample contiguous length-(K+1) trajectory chunks from ``[T, N, ...]`` rollout buffers.

    Returns two causal masks:
      - ``valid_mask [M, K]``: 1 iff no episode reset occurred at or before step ``k``
        (safe for ``obs[t0+k+1]`` and ``est[t0+k+1]`` which reset on ``done``).
      - ``valid_incl_term [M, K]``: 1 iff no episode reset occurred strictly before step ``k``
        (includes the terminal transition ``t0+k -> terminal`` so ``next_risk_targets`` and
        ``rew_targets`` learn directly from guard-breach spikes and failure penalties!).
    Requires ``T >= horizon + 1``.
    """
    t_len, n_envs = done_buf.shape
    k_steps = int(horizon)
    if t_len <= k_steps or n_envs <= 0:
        return None
    max_start = t_len - k_steps  # valid start t in [0, max_start - 1]
    total_pairs = max_start * n_envs
    num = min(int(max_chunks), total_pairs)
    device = obs_buf.device

    flat_idx = torch.randperm(total_pairs, device=device)[:num]
    t0 = flat_idx // n_envs
    e0 = flat_idx % n_envs
    offsets_k1 = torch.arange(k_steps + 1, device=device)  # [K+1]
    offsets_k = torch.arange(k_steps, device=device)       # [K]

    t_k1 = t0[:, None] + offsets_k1[None, :]  # [M, K+1]
    t_k = t0[:, None] + offsets_k[None, :]    # [M, K]
    e_k1 = e0[:, None].expand(-1, k_steps + 1)
    e_k = e0[:, None].expand(-1, k_steps)

    # Transition k (from t0+k -> t0+k+1):
    # - valid_mask: zero at & after done (because obs[t0+k+1] is post-reset)
    # - valid_incl_term: zero strictly after done (keeps terminal failure transition for risk/reward)
    dones_k = done_buf[t_k, e_k].bool()  # [M, K]
    cum_done = torch.cumsum(dones_k.to(torch.int32), dim=1)
    valid_mask = (cum_done == 0).float()
    prev_done = torch.cat(
        (torch.zeros((num, 1), device=device, dtype=torch.int32), cum_done[:, :-1]),
        dim=1,
    )
    valid_incl_term = (prev_done == 0).float()

    out: dict[str, torch.Tensor] = {
        'obs_seq_chunks': obs_buf[t_k1, e_k1],    # [M, K+1, H, F]
        'actions': act_buf[t_k, e_k],             # [M, K, A]
        'est_targets': est_buf[t_k1, e_k1],       # [M, K+1, E]
        'risk_targets': risk_buf[t_k1, e_k1],     # [M, K+1, R]
        'rew_targets': rew_buf[t_k, e_k],         # [M, K]
        'valid_mask': valid_mask,                 # [M, K]
        'valid_incl_term': valid_incl_term,       # [M, K]
    }
    if next_risk_buf is not None:
        out['next_risk_targets'] = next_risk_buf[t_k, e_k]  # [M, K, R]
    if det_act_buf is not None:
        out['det_actions'] = det_act_buf[t_k, e_k]          # [M, K, A]
    return out


class _VectorizedSoftMoEActor(nn.Module):
    """Shared-Stem + E-Expert Soft-MoE Actor (MoE-Loco / WM-LOCO style) with single-GEMM expert dispatch."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_experts: int = 4,
        hidden_dim: int = 128,
        mean_bound: float = 4.0,
        *,
        stem_dim: int | None = None,
        expert_dim: int | None = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_experts = int(num_experts)
        self.stem_dim = int(stem_dim) if (stem_dim is not None and int(stem_dim) > 0) else max(96, int(hidden_dim) + 32)
        self.expert_dim = int(expert_dim) if (expert_dim is not None and int(expert_dim) > 0) else max(48, int(hidden_dim) // 2)
        self.mean_bound = float(mean_bound)

        self.in_norm = nn.LayerNorm(self.in_dim)
        self.router = nn.Linear(self.in_dim, self.num_experts)

        # Shared proprioceptive stem runs once; E specialized experts run in a single fused GEMM
        self.stem = nn.Sequential(
            nn.Linear(self.in_dim, self.stem_dim),
            nn.LayerNorm(self.stem_dim),
            nn.SiLU(),
        )
        self.exp_fc1 = nn.Linear(self.stem_dim, self.num_experts * self.expert_dim)
        self.exp_ln1 = nn.LayerNorm(self.expert_dim)
        self.w_out = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.out_dim))
        self.b_out = nn.Parameter(torch.zeros(self.num_experts, self.out_dim))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.router.weight, 0.25)
        nn.init.zeros_(self.router.bias)
        nn.init.orthogonal_(self.stem[0].weight, math.sqrt(2.0))
        nn.init.zeros_(self.stem[0].bias)
        nn.init.orthogonal_(self.exp_fc1.weight, math.sqrt(2.0))
        nn.init.zeros_(self.exp_fc1.bias)
        for e in range(self.num_experts):
            nn.init.orthogonal_(self.w_out[e], 0.05)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        xn = self.in_norm(x)
        # Keep router softmax & weighted expert readout in FP32 to prevent BF16 AMP underflow
        router_w = F.softmax(self.router(xn).float(), dim=-1)  # [B, E]
        s = self.stem(xn)
        h = self.exp_fc1(s).view(bsz, self.num_experts, self.expert_dim)
        h = F.silu(self.exp_ln1(h))
        # Batched per-expert readout: [E, B, H] @ [E, H, A] -> [B, E, A]
        w_out = self.w_out.to(dtype=h.dtype)
        b_out = self.b_out.to(dtype=h.dtype)
        exp_out = torch.bmm(h.transpose(0, 1), w_out).transpose(0, 1) + b_out.unsqueeze(0)
        raw_mean = (router_w.unsqueeze(-1) * exp_out.float()).sum(dim=1)
        mean = self.mean_bound * torch.tanh(raw_mean / self.mean_bound)
        return mean, router_w


class ProprioWorldModelActorCritic(nn.Module):
    """FlexWM: 2026 Proprioceptive CDP-RSSM Multi-Step World Model + 4-Expert MoE Actor-Critic.

    Supports both:
      - Open-loop 1.0 s (K=10) physical state & safety-risk prediction given action sequences:
        ``imagine(obs_seq, future_actions)``
      - Closed-loop 1.0 s (K=10) self-bootstrapped future rollout from pure current history:
        ``imagine_policy(obs_seq, horizon=10)``
      - Drop-in PPO & Z2-equivariant control interfaces matching ``ProprioceptiveEstimatorActorCritic``.
    """

    def __init__(
        self,
        frame_size: int,
        history_len: int,
        privileged_size: int,
        est_size: int = 7,
        action_size: int = 14,
        initial_std: float = 0.45,
        config: WorldModelConfig | None = None,
        sensor_dim: int | None = None,
    ):
        super().__init__()
        self.cfg = config or WorldModelConfig()
        self.frame_size = int(frame_size)
        self.history_len = int(history_len)
        self.privileged_size = int(privileged_size)
        self.est_size = int(est_size)
        self.action_size = int(action_size)
        self.deter_dim = int(self.cfg.deter_dim)
        self.latent_dim = int(self.cfg.latent_dim)
        self.risk_size = int(self.cfg.risk_size)
        self.mean_bound = float(self.cfg.mean_bound)
        cfg_cmd_dim = int(self.cfg.cmd_dim)
        cmd_dim = cfg_cmd_dim if self.frame_size >= cfg_cmd_dim else 0
        self.sensor_dim = int(sensor_dim) if sensor_dim is not None else (
            self.frame_size - cmd_dim if self.frame_size > cmd_dim else self.frame_size
        )

        self.obs_norm = RunningNorm(self.frame_size)
        self.priv_norm = RunningNorm(self.privileged_size)

        t_out = math.ceil(math.ceil(self.history_len / 2) / 2)
        self.t_out = t_out

        # 1. Shared Multi-Scale Right-Aligned Causal TCN (fast 0.7s + slow 1.3s)
        self.context_tcn = _MultiScaleCausalTCN(
            self.frame_size, fast_c1=48, fast_c2=32, slow_c1=24, slow_c2=16
        )
        ctx_in = self.context_tcn.out_channels * t_out + self.frame_size
        self.ctx_in = ctx_in

        # 2. Continuous-Deterministic RSSM Encoder (Dreamer-CDP)
        self.encoder_trunk = nn.Sequential(
            nn.Linear(ctx_in, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.init_h_head = nn.Linear(128, self.deter_dim)
        self.latent_head = nn.Sequential(
            nn.Linear(128, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )

        # 3. Action-Conditioned Residual CDP-RSSM Dynamics Kernel (stable across K=10 = 1.0 s)
        self.dyn_in_proj = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_size, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.dyn_gru = nn.GRUCell(96, self.deter_dim)
        self.dyn_delta = nn.Sequential(
            nn.Linear(self.deter_dim + self.latent_dim + self.action_size, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, self.latent_dim),
        )
        self.dyn_z_norm = nn.LayerNorm(self.latent_dim)

        # Asymmetric JEPA / Dreamer-CDP predictor mapping imagined z -> EMA target latent space
        self.cdp_predictor = nn.Sequential(
            nn.Linear(self.latent_dim, 48),
            nn.SiLU(),
            nn.Linear(48, self.latent_dim),
        )

        # 4. Physical State, Safety Risk, Reward & Compact Latent-Action Heads
        hz_dim = self.deter_dim + self.latent_dim
        self.est_head = nn.Sequential(
            nn.Linear(hz_dim, 96),
            nn.SiLU(),
            nn.Linear(96, self.est_size),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(hz_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.risk_size),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(hz_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        # Phase-aware latent-space actor emulator for closed-loop K-step self-imagination (zero raw obs needed)
        self.cmd_dim = cmd_dim
        self.latent_action_head = nn.Sequential(
            nn.Linear(hz_dim + cmd_dim + self.action_size, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, self.action_size),
        )

        # Optional decoder (disabled by default per Dreamer-CDP; enabled only when rec_coef > 0 for ablations)
        self.obs_decoder = nn.Sequential(
            nn.Linear(self.est_size + self.latent_dim + self.action_size, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, self.sensor_dim),
        )

        # 5. Upgraded MoE-Loco / WM-LOCO Soft-MoE Actor with WMR strict gradient cutoff
        #    + PPO-trainable 4-frame raw proprioceptive skip + zero-init tanh(wm_gate) * LN(f_wm)
        # f_wm = [mean_future_z (latent_dim), max_future_risk (risk_size), end_future_est (est_size)]
        self.f_wm_dim = self.latent_dim + self.risk_size + self.est_size
        self.raw_skip_frames = max(0, int(self.cfg.raw_skip_frames))
        self.raw_skip_dim = int(self.cfg.raw_skip_dim) if self.raw_skip_frames > 0 else 0
        self.use_wm_gate = bool(self.cfg.use_wm_gate)

        if self.raw_skip_frames > 0:
            self.raw_skip_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.raw_skip_frames * self.frame_size, self.raw_skip_dim),
                nn.LayerNorm(self.raw_skip_dim),
                nn.SiLU(),
            )
        else:
            self.raw_skip_proj = None

        if self.use_wm_gate:
            # Parameter-free LayerNorm + zero-init learnable per-channel gate ensures exact cold-start
            # identity (zero noise at rollout 1) while giving wm_gate immediate non-zero gradient on step 1.
            self.f_wm_norm: nn.LayerNorm | None = nn.LayerNorm(self.f_wm_dim, elementwise_affine=False)
            self.wm_gate: nn.Parameter | None = nn.Parameter(torch.zeros(self.f_wm_dim))
        else:
            self.f_wm_norm = None
            self.register_parameter('wm_gate', None)

        actor_in = self.raw_skip_dim + ctx_in + self.deter_dim + self.latent_dim + self.est_size + self.f_wm_dim
        self.actor_moe = _VectorizedSoftMoEActor(
            in_dim=actor_in,
            out_dim=self.action_size,
            num_experts=self.cfg.num_experts,
            hidden_dim=self.cfg.expert_hidden,
            mean_bound=self.mean_bound,
            stem_dim=self.cfg.actor_stem_dim if self.cfg.actor_stem_dim > 0 else None,
            expert_dim=self.cfg.actor_expert_dim if self.cfg.actor_expert_dim > 0 else None,
        )

        # 6. Asymmetric Privileged Critic (training only)
        self.critic_tcn = nn.Sequential(
            _RightAlignedCausalConv1d(self.frame_size, 64, kernel_size=3, stride=2),
            nn.SiLU(),
            _RightAlignedCausalConv1d(64, 48, kernel_size=3, stride=2),
            nn.SiLU(),
        )
        critic_in = 48 * t_out + self.frame_size + self.privileged_size
        self.critic_mlp = nn.Sequential(
            nn.Linear(critic_in, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        self.logstd = nn.Parameter(torch.full((self.action_size,), math.log(max(float(initial_std), 0.05))))
        self._init_weights()

        # 7. Polyak EMA Target Encoder (frozen, never optimized by Adam)
        self.ema_context_tcn = copy.deepcopy(self.context_tcn)
        self.ema_encoder_trunk = copy.deepcopy(self.encoder_trunk)
        self.ema_latent_head = copy.deepcopy(self.latent_head)
        for mod in (self.ema_context_tcn, self.ema_encoder_trunk, self.ema_latent_head):
            for p in mod.parameters():
                p.requires_grad_(False)

    def _init_weights(self) -> None:
        for name, mod in self.named_modules():
            if name.startswith('actor_moe'):
                continue
            if isinstance(mod, (nn.Linear, nn.Conv1d)):
                nn.init.orthogonal_(mod.weight, math.sqrt(2.0))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.init_h_head.weight, 0.5)
        nn.init.orthogonal_(self.dyn_delta[-1].weight, 0.10)
        nn.init.orthogonal_(self.est_head[-1].weight, 0.25)
        nn.init.orthogonal_(self.risk_head[-1].weight, 0.20)
        nn.init.orthogonal_(self.reward_head[-1].weight, 0.25)
        nn.init.orthogonal_(self.latent_action_head[-1].weight, 0.10)
        nn.init.orthogonal_(self.critic_mlp[-1].weight, 1.0)

    @torch.no_grad()
    def update_ema_target(self, momentum: float | None = None) -> None:
        """Polyak-update EMA target encoder toward online encoder using fused foreach ops."""
        m = self.cfg.ema_momentum if momentum is None else float(momentum)
        ema_params = [
            p.data
            for mod in (self.ema_context_tcn, self.ema_encoder_trunk, self.ema_latent_head)
            for p in mod.parameters()
        ]
        on_params = [
            p.data
            for mod in (self.context_tcn, self.encoder_trunk, self.latent_head)
            for p in mod.parameters()
        ]
        if ema_params:
            torch._foreach_mul_(ema_params, m)
            torch._foreach_add_(ema_params, on_params, alpha=1.0 - m)

    def parameter_summary(self) -> dict[str, int]:
        """Split parameter counts into deployable core vs training-only modules."""
        deploy_mods: list[nn.Module] = [
            self.context_tcn,
            self.encoder_trunk,
            self.init_h_head,
            self.latent_head,
            self.dyn_in_proj,
            self.dyn_gru,
            self.dyn_delta,
            self.dyn_z_norm,
            self.est_head,
            self.risk_head,
            self.latent_action_head,
            self.actor_moe,
        ]
        if self.raw_skip_proj is not None:
            deploy_mods.append(self.raw_skip_proj)
        deploy_params = sum(p.numel() for m in deploy_mods for p in m.parameters())
        if self.wm_gate is not None:
            deploy_params += self.wm_gate.numel()
        critic_params = sum(p.numel() for m in (self.critic_tcn, self.critic_mlp) for p in m.parameters())
        aux_params = sum(
            p.numel() for m in (self.cdp_predictor, self.reward_head, self.obs_decoder) for p in m.parameters()
        )
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'deploy_params': int(deploy_params),
            'critic_params': int(critic_params),
            'aux_params': int(aux_params),
            'total_trainable_params': int(total_trainable),
        }

    def world_model_parameters(self) -> list[nn.Parameter]:
        """Parameters belonging strictly to the world model (encoder, dynamics, physics/risk/reward heads)."""
        mods = (
            self.context_tcn,
            self.encoder_trunk,
            self.init_h_head,
            self.latent_head,
            self.dyn_in_proj,
            self.dyn_gru,
            self.dyn_delta,
            self.dyn_z_norm,
            self.cdp_predictor,
            self.est_head,
            self.risk_head,
            self.reward_head,
            self.latent_action_head,
            self.obs_decoder,
        )
        return [p for m in mods for p in m.parameters() if p.requires_grad]

    def policy_parameters(self) -> list[nn.Parameter]:
        """Parameters belonging to PPO Actor + Critic (strictly separated via stop-gradient)."""
        mods: list[nn.Module] = [self.actor_moe, self.critic_tcn, self.critic_mlp]
        if self.raw_skip_proj is not None:
            mods.append(self.raw_skip_proj)
        params = [p for m in mods for p in m.parameters() if p.requires_grad]
        if self.wm_gate is not None and self.wm_gate.requires_grad:
            params.append(self.wm_gate)
        params.append(self.logstd)
        return params

    @staticmethod
    def _encode_seq(seq_norm: torch.Tensor, tcn: nn.Module) -> torch.Tensor:
        feat = tcn(seq_norm.transpose(1, 2))
        return torch.cat((feat.flatten(1), seq_norm[:, -1, :]), dim=-1)

    def _activate_est(self, raw: torch.Tensor) -> torch.Tensor:
        if self.est_size == 7:
            vel = raw[..., :3]
            w_conf = torch.sigmoid(raw[..., 3:4])
            w_side = torch.tanh(raw[..., 4:5])
            drag_slip = torch.sigmoid(raw[..., 5:7])
            return torch.cat((vel, w_conf, w_side, drag_slip), dim=-1)
        return raw

    def _decode_hz(self, h: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hz = torch.cat((h, z), dim=-1)
        est = self._activate_est(self.est_head(hz))
        risk = torch.sigmoid(self.risk_head(hz))
        rew = self.reward_head(hz).squeeze(-1)
        return est, risk, rew

    def _extract_cmd(self, obs_seq: torch.Tensor) -> torch.Tensor:
        if self.cmd_dim == 0:
            return obs_seq.new_empty(obs_seq.shape[0], 0)
        return obs_seq[:, -1, -self.cmd_dim :]

    def _extract_prev_act(self, obs_seq: torch.Tensor) -> torch.Tensor:
        if self.frame_size >= self.action_size + self.cmd_dim:
            end = self.frame_size - self.cmd_dim
            start = end - self.action_size
            return obs_seq[:, -1, start:end]
        return obs_seq.new_zeros((obs_seq.shape[0], self.action_size))

    def encode_latent_online(self, seq_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode normalized history ``[B, H, F]`` into ``(ctx_enc, h_0, z_0)``."""
        ctx_enc = self._encode_seq(seq_n, self.context_tcn)
        trunk = self.encoder_trunk(ctx_enc)
        h = torch.tanh(self.init_h_head(trunk))
        z = self.latent_head(trunk)
        return ctx_enc, h, z

    @torch.no_grad()
    def encode_latent_ema(self, seq_n: torch.Tensor) -> torch.Tensor:
        """Frozen EMA target latent ``[B, latent_dim]`` for Dreamer-CDP / JEPA alignment."""
        ctx_enc = self._encode_seq(seq_n, self.ema_context_tcn)
        trunk = self.ema_encoder_trunk(ctx_enc)
        return self.ema_latent_head(trunk)

    def dyn_step(self, h: torch.Tensor, z: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single action-conditioned residual CDP-RSSM transition ``(h, z, a) -> (h_next, z_next)``."""
        act_c = act.to(dtype=z.dtype)
        inp = self.dyn_in_proj(torch.cat((z, act_c), dim=-1))
        # Harmonize dtype under AMP bf16 where LayerNorm may upcast while GRUCell requires matching dtypes
        h_next = self.dyn_gru(inp, h.to(dtype=inp.dtype))
        z_m = z.to(dtype=h_next.dtype)
        act_m = act_c.to(dtype=h_next.dtype)
        dz = self.dyn_delta(torch.cat((h_next, z_m, act_m), dim=-1))
        z_next = self.dyn_z_norm(z_m + dz)
        return h_next, z_next

    def _latent_act(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        cmd: torch.Tensor,
        prev_a: torch.Tensor,
    ) -> torch.Tensor:
        pa = prev_a.to(dtype=z.dtype)
        parts = (h, z, cmd.to(dtype=z.dtype), pa) if self.cmd_dim > 0 else (h, z, pa)
        return torch.tanh(self.latent_action_head(torch.cat(parts, dim=-1)))

    def _imagine_from_hz(
        self,
        h0: torch.Tensor,
        z0: torch.Tensor,
        *,
        future_actions: torch.Tensor | None = None,
        cmd: torch.Tensor | None = None,
        future_cmds: torch.Tensor | None = None,
        init_prev_act: torch.Tensor | None = None,
        horizon: int | None = None,
    ) -> ImaginationOutput:
        """Roll out ``K`` steps purely inside latent space (open-loop if ``future_actions`` given, else closed-loop)."""
        if future_actions is not None:
            k_steps = int(future_actions.shape[1])
        elif future_cmds is not None:
            k_steps = int(future_cmds.shape[1])
        else:
            k_steps = int(self.cfg.imagine_horizon if horizon is None else horizon)
        if k_steps <= 0:
            raise ValueError(f'Imagination horizon must be >= 1, got {k_steps}')

        h_cur, z_cur = h0, z0
        prev_a = (
            h0.new_zeros((h0.shape[0], self.action_size))
            if init_prev_act is None
            else init_prev_act.to(dtype=z0.dtype)
        )
        hs, zs, pzs, ests, risks, rews, acts = [], [], [], [], [], [], []
        for k in range(k_steps):
            if future_actions is not None:
                a_k = future_actions[:, k, :]
            else:
                cmd_k = future_cmds[:, k, :] if future_cmds is not None else cmd
                assert cmd_k is not None
                a_k = self._latent_act(h_cur, z_cur, cmd_k, prev_a)
            prev_a = a_k
            h_cur, z_cur = self.dyn_step(h_cur, z_cur, a_k)
            pz = self.cdp_predictor(z_cur)
            est_k, risk_k, rew_k = self._decode_hz(h_cur, z_cur)
            hs.append(h_cur)
            zs.append(z_cur)
            pzs.append(pz)
            ests.append(est_k)
            risks.append(risk_k)
            rews.append(rew_k)
            acts.append(a_k)

        return ImaginationOutput(
            h_seq=torch.stack(hs, dim=1),
            z_seq=torch.stack(zs, dim=1),
            pred_z_seq=torch.stack(pzs, dim=1),
            est_seq=torch.stack(ests, dim=1),
            risk_seq=torch.stack(risks, dim=1),
            rew_seq=torch.stack(rews, dim=1),
            act_seq=torch.stack(acts, dim=1),
        )

    def imagine(self, obs_seq: torch.Tensor, future_actions: torch.Tensor) -> ImaginationOutput:
        """Open-loop multi-step future prediction (e.g. ``K=10`` = 1.0 s) given candidate ``future_actions [B, K, A]``."""
        seq_n = self.obs_norm(obs_seq)
        _, h0, z0 = self.encode_latent_online(seq_n)
        return self._imagine_from_hz(h0, z0, future_actions=future_actions)

    def imagine_policy(
        self,
        obs_seq: torch.Tensor,
        horizon: int | None = None,
        future_cmds: torch.Tensor | None = None,
    ) -> ImaginationOutput:
        """Closed-loop self-imagination for ``horizon`` steps (default ``K=10`` = 1.0 s) from current history only.

        If ``future_cmds [B, K, 3]`` is provided, conditions the latent-space actor emulator on the
        planned command trajectory (supporting counterfactual command evaluation); otherwise holds
        the current command extracted from ``obs_seq[:, -1, -3:]``.
        """
        seq_n = self.obs_norm(obs_seq)
        _, h0, z0 = self.encode_latent_online(seq_n)
        cmd = None if future_cmds is not None else self._extract_cmd(obs_seq)
        prev_a0 = self._extract_prev_act(obs_seq)
        return self._imagine_from_hz(
            h0,
            z0,
            cmd=cmd,
            future_cmds=future_cmds,
            init_prev_act=prev_a0,
            horizon=self.cfg.imagine_horizon if horizon is None else int(horizon),
        )

    def _encode_world_state_from_norm(
        self,
        seq_n: torch.Tensor,
        raw_obs_seq: torch.Tensor,
        *,
        plan_horizon: int | None = None,
        decode_reward: bool = False,
    ) -> WorldModelState:
        ctx_enc, h0, z0 = self.encode_latent_online(seq_n)
        hz0 = torch.cat((h0, z0), dim=-1)
        kp = int(self.cfg.plan_horizon if plan_horizon is None else plan_horizon)
        cmd = self._extract_cmd(raw_obs_seq)
        prev_a = self._extract_prev_act(raw_obs_seq)
        bsz = h0.shape[0]
        if kp > 0:
            # Closed-loop deployment anticipation (fast K_plan=2 steps = 0.2 s);
            # strictly no-grad per WMR cutoff, with single batched decode across step 0 + steps 1..K_plan!
            with torch.no_grad():
                h_cur, z_cur = h0.detach(), z0.detach()
                pa_cur = prev_a.detach()
                hz_list = [hz0.detach()]
                z_list = []
                for _ in range(kp):
                    a_k = self._latent_act(h_cur, z_cur, cmd, pa_cur)
                    pa_cur = a_k
                    h_cur, z_cur = self.dyn_step(h_cur, z_cur, a_k)
                    hz_list.append(torch.cat((h_cur, z_cur), dim=-1))
                    z_list.append(z_cur)
                fut_z = torch.stack(z_list, dim=1)             # [B, kp, D_z]
                hz_all = torch.stack(hz_list, dim=1)           # [B, 1+kp, D_h+D_z]
                hz_flat = hz_all.reshape(bsz * (1 + kp), -1)
                risk_all = torch.sigmoid(self.risk_head(hz_flat)).reshape(bsz, 1 + kp, self.risk_size)
                est_all = self._activate_est(self.est_head(hz_flat)).reshape(bsz, 1 + kp, self.est_size)
                est0 = est_all[:, 0, :]
                risk0 = risk_all[:, 0, :]
                fut_est = est_all[:, 1:, :]
                fut_risk = risk_all[:, 1:, :]
                f_wm = torch.cat((fut_z.mean(dim=1), fut_risk.amax(dim=1), fut_est[:, -1, :]), dim=-1)
            rew0 = self.reward_head(hz0).squeeze(-1) if decode_reward else h0.new_zeros((bsz,))
        else:
            est0 = self._activate_est(self.est_head(hz0))
            risk0 = torch.sigmoid(self.risk_head(hz0))
            rew0 = self.reward_head(hz0).squeeze(-1) if decode_reward else h0.new_zeros((bsz,))
            fut_est = est0.unsqueeze(1)
            fut_risk = risk0.unsqueeze(1)
            f_wm = torch.cat((z0.detach(), risk0.detach(), est0.detach()), dim=-1)

        return WorldModelState(
            h=h0,
            z=z0,
            est_pred=est0,
            risk_pred=risk0,
            rew_pred=rew0,
            f_wm=f_wm,
            ctx_enc=ctx_enc,
            future_est=fut_est,
            future_risk=fut_risk,
        )

    def encode_world_state(self, obs_seq: torch.Tensor, *, plan_horizon: int | None = None) -> WorldModelState:
        """Pure-proprioceptive forward pass returning current state + anticipatory ``f_t^WM``."""
        seq_n = self.obs_norm(obs_seq)
        return self._encode_world_state_from_norm(seq_n, obs_seq, plan_horizon=plan_horizon, decode_reward=True)

    def estimate(self, obs_seq: torch.Tensor) -> torch.Tensor:
        """Current 7D physical state estimate ``[vx, vy, wz, wall_conf, wall_side, drag, slip]``."""
        return self.encode_world_state(obs_seq, plan_horizon=0).est_pred

    def _extract_raw_skip(self, seq_n: torch.Tensor) -> torch.Tensor:
        """Extract latest ``raw_skip_frames`` normalized frames (left-repeating if ``H < raw_skip_frames``)."""
        k = self.raw_skip_frames
        if k <= 0:
            return seq_n.new_empty((seq_n.shape[0], 0))
        t = seq_n.shape[1]
        if t >= k:
            win = seq_n[:, -k:, :]
        else:
            pad = seq_n[:, :1, :].expand(-1, k - t, -1)
            win = torch.cat((pad, seq_n), dim=1)
        return win.reshape(seq_n.shape[0], k * self.frame_size)

    def _actor_input_from_parts(
        self,
        ctx_enc: torch.Tensor,
        h: torch.Tensor,
        z: torch.Tensor,
        est_pred: torch.Tensor,
        f_wm: torch.Tensor,
        raw_skip: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble actor input from strictly detached WM features + PPO-trainable skip & zero-init gate."""
        parts: list[torch.Tensor] = []
        if self.raw_skip_proj is not None:
            parts.append(self.raw_skip_proj(raw_skip))
        if self.use_wm_gate and self.wm_gate is not None and self.f_wm_norm is not None:
            gate = torch.tanh(self.wm_gate).to(dtype=f_wm.dtype)
            f_wm_eff = gate * self.f_wm_norm(f_wm)
        else:
            f_wm_eff = f_wm
        parts.extend((ctx_enc, h, z, est_pred, f_wm_eff))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def cache_world_features(self, obs_seq: torch.Tensor, *, include_raw_skip: bool = True) -> WorldFeatureCache:
        """Precompute detached world-model features once under ``torch.no_grad()`` before PPO epochs."""
        seq_n = self.obs_norm(obs_seq)
        ws = self._encode_world_state_from_norm(seq_n, obs_seq, decode_reward=False)
        raw_skip = self._extract_raw_skip(seq_n).detach() if include_raw_skip else seq_n.new_empty((obs_seq.shape[0], 0))
        return WorldFeatureCache(
            ctx_enc=ws.ctx_enc.detach(),
            h=ws.h.detach(),
            z=ws.z.detach(),
            est_pred=ws.est_pred.detach(),
            f_wm=ws.f_wm.detach(),
            raw_skip=raw_skip,
        )

    def _actor_mean_and_world(
        self,
        seq_n: torch.Tensor,
        raw_obs_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, WorldModelState]:
        # Strict WMR gradient cutoff: run world-model encoding under no_grad so PPO never builds WM graphs
        with torch.no_grad():
            ws = self._encode_world_state_from_norm(seq_n, raw_obs_seq)
        raw_skip = self._extract_raw_skip(seq_n).detach()
        actor_in = self._actor_input_from_parts(
            ws.ctx_enc.detach(),
            ws.h.detach(),
            ws.z.detach(),
            ws.est_pred.detach(),
            ws.f_wm.detach(),
            raw_skip,
        )
        mean, router_w = self.actor_moe(actor_in)
        return mean, router_w, ws

    def _actor_dist_and_world(
        self,
        seq_n: torch.Tensor,
        raw_obs_seq: torch.Tensor,
    ) -> tuple[torch.distributions.Normal, torch.Tensor, WorldModelState]:
        mean, router_w, ws = self._actor_mean_and_world(seq_n, raw_obs_seq)
        std = self.logstd.clamp(-2.8, 0.5).exp().expand_as(mean)
        return torch.distributions.Normal(mean.float(), std.float(), validate_args=False), router_w, ws

    @staticmethod
    def log_probability(dist: torch.distributions.Normal, latent: torch.Tensor) -> torch.Tensor:
        return _tanh_squashed_log_prob(dist, latent)

    def value(self, obs_seq: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        seq_n = self.obs_norm(obs_seq)
        priv_n = self.priv_norm(priv)
        enc = self._encode_seq(seq_n, self.critic_tcn)
        return self.critic_mlp(torch.cat((enc, priv_n), dim=-1)).squeeze(-1)

    def sample(self, obs_seq: torch.Tensor, priv: torch.Tensor):
        seq_n = self.obs_norm(obs_seq)
        dist, _, _ = self._actor_dist_and_world(seq_n, obs_seq)
        latent = dist.rsample()
        priv_n = self.priv_norm(priv)
        val = self.critic_mlp(torch.cat((self._encode_seq(seq_n, self.critic_tcn), priv_n), dim=-1)).squeeze(-1)
        return latent.tanh(), latent, self.log_probability(dist, latent), val

    def sample_with_mean(self, obs_seq: torch.Tensor, priv: torch.Tensor):
        """Rollout sampling returning ``(act, latent, logp, val, det_act)`` for deterministic WM distillation."""
        seq_n = self.obs_norm(obs_seq)
        dist, _, _ = self._actor_dist_and_world(seq_n, obs_seq)
        latent = dist.rsample()
        priv_n = self.priv_norm(priv)
        val = self.critic_mlp(torch.cat((self._encode_seq(seq_n, self.critic_tcn), priv_n), dim=-1)).squeeze(-1)
        return latent.tanh(), latent, self.log_probability(dist, latent), val, dist.loc.tanh()

    def evaluate_from_world_cache(
        self,
        obs_seq: torch.Tensor,
        priv: torch.Tensor,
        latent: torch.Tensor,
        wm_cache: WorldFeatureCache,
    ):
        """Fast PPO evaluation reusing cached detached WM features; returns 7-tuple incl. ``router_w``."""
        seq_n = self.obs_norm(obs_seq)
        if self.raw_skip_frames > 0 and wm_cache.raw_skip.shape[-1] == self.raw_skip_frames * self.frame_size:
            raw_skip = wm_cache.raw_skip
        else:
            raw_skip = self._extract_raw_skip(seq_n).detach()
        actor_in = self._actor_input_from_parts(
            wm_cache.ctx_enc,
            wm_cache.h,
            wm_cache.z,
            wm_cache.est_pred,
            wm_cache.f_wm,
            raw_skip,
        )
        mean, router_w = self.actor_moe(actor_in)
        std = self.logstd.clamp(-2.8, 0.5).exp().expand_as(mean)
        dist = torch.distributions.Normal(mean.float(), std.float(), validate_args=False)
        logp = self.log_probability(dist, latent)
        entropy = -self.log_probability(dist, dist.rsample())
        priv_n = self.priv_norm(priv)
        val = self.critic_mlp(torch.cat((self._encode_seq(seq_n, self.critic_tcn), priv_n), dim=-1)).squeeze(-1)
        return logp, entropy, val, dist.loc.float(), dist.scale.float(), wm_cache.est_pred, router_w

    def evaluate_full(self, obs_seq: torch.Tensor, priv: torch.Tensor, latent: torch.Tensor):
        """Drop-in single-pass evaluation returning ``(logp, entropy, value, det_mu, est_pred)``."""
        seq_n = self.obs_norm(obs_seq)
        dist, _, ws = self._actor_dist_and_world(seq_n, obs_seq)
        logp = self.log_probability(dist, latent)
        entropy = -self.log_probability(dist, dist.rsample())
        priv_n = self.priv_norm(priv)
        val = self.critic_mlp(torch.cat((self._encode_seq(seq_n, self.critic_tcn), priv_n), dim=-1)).squeeze(-1)
        return logp, entropy, val, dist.mean.tanh(), ws.est_pred

    def evaluate_full_dist(self, obs_seq: torch.Tensor, priv: torch.Tensor, latent: torch.Tensor):
        """Drop-in exact-KL evaluation returning ``(logp, entropy, value, raw_loc, std, est_pred)``."""
        seq_n = self.obs_norm(obs_seq)
        dist, _, ws = self._actor_dist_and_world(seq_n, obs_seq)
        logp = self.log_probability(dist, latent)
        entropy = -self.log_probability(dist, dist.rsample())
        priv_n = self.priv_norm(priv)
        val = self.critic_mlp(torch.cat((self._encode_seq(seq_n, self.critic_tcn), priv_n), dim=-1)).squeeze(-1)
        return logp, entropy, val, dist.loc.float(), dist.scale.float(), ws.est_pred

    def action(self, obs_seq: torch.Tensor) -> torch.Tensor:
        seq_n = self.obs_norm(obs_seq)
        mean, _, _ = self._actor_mean_and_world(seq_n, obs_seq)
        return mean.float().tanh()

    def action_with_estimate(self, obs_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_n = self.obs_norm(obs_seq)
        mean, _, ws = self._actor_mean_and_world(seq_n, obs_seq)
        return mean.float().tanh(), ws.est_pred

    def action_with_context(
        self,
        obs_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compatible with ``GroupEquivariantPolicyWrapper.action_with_context`` -> ``(act, est, z, f_wm)``."""
        seq_n = self.obs_norm(obs_seq)
        mean, _, ws = self._actor_mean_and_world(seq_n, obs_seq)
        return mean.float().tanh(), ws.est_pred, ws.z, ws.f_wm

    def action_with_world_model(
        self,
        obs_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, WorldModelState, torch.Tensor]:
        """Full deploy/diagnostic output: ``(action, WorldModelState, moe_router_weights [B, E])``."""
        seq_n = self.obs_norm(obs_seq)
        mean, router_w, ws = self._actor_mean_and_world(seq_n, obs_seq)
        return mean.float().tanh(), ws, router_w

    def _weighted_risk_loss(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Spike-weighted + asymmetric under-prediction SmoothL1 loss on 3D safety risks."""
        elem = F.smooth_l1_loss(pred, tgt, beta=0.10, reduction='none')
        w = 1.0 + float(self.cfg.risk_spike_alpha) * tgt
        if self.cfg.risk_underpred_alpha > 0.0 and pred.shape[-1] == 3:
            under = (pred < tgt).to(dtype=pred.dtype)
            ch_mask = pred.new_tensor([1.0, 0.0, 1.0])
            w = w * (1.0 + float(self.cfg.risk_underpred_alpha) * under * ch_mask)
        return (elem * w).mean(dim=-1)

    def compute_world_model_losses(
        self,
        obs_seq_chunks: torch.Tensor,
        actions: torch.Tensor,
        est_targets: torch.Tensor,
        risk_targets: torch.Tensor | None = None,
        rew_targets: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        *,
        det_actions: torch.Tensor | None = None,
        next_risk_targets: torch.Tensor | None = None,
        valid_incl_term: torch.Tensor | None = None,
        cl_coef_scale: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Multi-step ``K``-horizon (default 1.0 s = 10 steps) Dreamer-CDP + WM-LOCO loss.

        Args:
            obs_seq_chunks: ``[M, K+1, H, F]`` consecutive observation history windows.
            actions: ``[M, K, A]`` executed actions ``a_t .. a_{t+K-1}`` (used for open-loop dynamics).
            est_targets: ``[M, K+1, E]`` ground-truth physical states ``e_t .. e_{t+K}``.
            risk_targets: Optional ``[M, K+1, 3]`` (or ``[M, K, 3]``) safety risk targets.
            rew_targets: Optional ``[M, K]`` step rewards ``r_t .. r_{t+K-1}``.
            valid_mask: Optional ``[M, K]`` binary mask (0 at & after episode reset).
            det_actions: Optional ``[M, K, A]`` deterministic ``tanh(loc)`` actions for noise-free
                ``latent_action_head`` & closed-loop distillation (falls back to ``actions``).
            next_risk_targets: Optional ``[M, K, 3]`` pre-reset post-step risk targets so terminal
                guard-breach spikes are supervised via ``valid_incl_term``.
            valid_incl_term: Optional ``[M, K]`` binary mask (0 strictly after reset; includes terminal
                failure step for risk and reward supervision).
            cl_coef_scale: Warmup multiplier in ``[0, 1]`` applied to ``cfg.cl_rollout_coef``.
        """
        m_batch, kp1, h_len, f_dim = obs_seq_chunks.shape
        k_steps = kp1 - 1
        assert actions.shape[1] == k_steps and est_targets.shape[1] == kp1
        device = obs_seq_chunks.device

        if valid_mask is None:
            valid = torch.ones((m_batch, k_steps), device=device, dtype=torch.float32)
        else:
            valid = valid_mask.float()
        valid_term = valid if valid_incl_term is None else valid_incl_term.float()

        # Discount weights gamma^{k-1} across k = 1..K
        discounts = (float(self.cfg.wm_discount) ** torch.arange(k_steps, device=device, dtype=torch.float32))
        step_w = valid * discounts[None, :]  # [M, K]
        w_sum = step_w.sum().clamp_min(1.0)
        step_w_term = valid_term * discounts[None, :]  # [M, K]
        w_term_sum = step_w_term.sum().clamp_min(1.0)

        # Normalize entire chunk in one batched call
        flat_obs = obs_seq_chunks.reshape(m_batch * kp1, h_len, f_dim)
        flat_norm = self.obs_norm(flat_obs).reshape(m_batch, kp1, h_len, f_dim)

        # Encode step-0 online state
        _, h0, z0 = self.encode_latent_online(flat_norm[:, 0])
        est0, risk0, _ = self._decode_hz(h0, z0)

        # Compute EMA target latents for all future steps k = 1..K (zero gradient)
        with torch.no_grad():
            fut_norm_flat = flat_norm[:, 1:].reshape(m_batch * k_steps, h_len, f_dim)
            ema_z_fut = self.encode_latent_ema(fut_norm_flat).reshape(m_batch, k_steps, self.latent_dim).float()

        # Open-loop K-step latent rollout strictly conditioned on executed actions (zero peeking at future obs!)
        imag = self._imagine_from_hz(h0, z0, future_actions=actions)

        # 1. Step-0 explicit 7D physical state loss (emphasize [vx, wz, drag] so velocity never lags!)
        est_ch_w = (
            est0.new_tensor([2.0, 1.0, 1.5, 1.0, 1.0, 1.2, 1.0], dtype=torch.float32)
            if self.est_size == 7
            else est0.new_ones((self.est_size,), dtype=torch.float32)
        )
        est_w_norm = est_ch_w / est_ch_w.mean()
        est0_loss = (F.smooth_l1_loss(est0.float(), est_targets[:, 0].float(), beta=0.15, reduction='none') * est_w_norm).mean()

        # 2. Multi-step Dreamer-CDP / JEPA latent prediction loss (SmoothL1 + Cosine)
        pred_z = imag.pred_z_seq.float()  # [M, K, D]
        l1_per = F.smooth_l1_loss(pred_z, ema_z_fut, beta=0.5, reduction='none').mean(dim=-1)  # [M, K]
        cos_per = 1.0 - F.cosine_similarity(pred_z, ema_z_fut, dim=-1, eps=1e-6)             # [M, K]
        cdp_loss = ((0.5 * l1_per + 0.5 * cos_per) * step_w).sum() / w_sum

        # 3. VICReg anti-collapse on online latent z0 (std >= 1.0 + off-diagonal decorrelation)
        z0_f = z0.float()
        if m_batch > 1:
            z_std = torch.sqrt(z0_f.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(1.0 - z_std).mean()
            z_cent = z0_f - z0_f.mean(dim=0, keepdim=True)
            cov = (z_cent.t() @ z_cent) / float(m_batch - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            cov_loss = off_diag.square().sum() / float(self.latent_dim)
        else:
            var_loss = torch.zeros((), device=device, dtype=torch.float32)
            cov_loss = torch.zeros((), device=device, dtype=torch.float32)
        vicreg_loss = self.cfg.vicreg_var_coef * var_loss + self.cfg.vicreg_cov_coef * cov_loss

        # 4. Multi-step future 7D physical state supervision across k = 1..K (0.1 s .. 1.0 s)
        fut_est_per = (
            F.smooth_l1_loss(imag.est_seq.float(), est_targets[:, 1:].float(), beta=0.15, reduction='none') * est_w_norm
        ).mean(dim=-1)  # [M, K]
        fut_est_loss = (fut_est_per * step_w).sum() / w_sum

        # 5. Spike-weighted, failure-inclusive 3D safety risk supervision (wall force, slip, clearance)
        fut_risk_tgt: torch.Tensor | None = None
        risk_step_w = step_w
        risk_w_sum = w_sum
        risk_valid = valid
        if next_risk_targets is not None:
            fut_risk_tgt = next_risk_targets.float()
            risk_step_w = step_w_term
            risk_w_sum = w_term_sum
            risk_valid = valid_term
            if risk_targets is not None and risk_targets.shape[1] == kp1:
                risk0_loss = self._weighted_risk_loss(risk0.float(), risk_targets[:, 0].float()).mean()
            else:
                risk0_loss = torch.zeros((), device=device, dtype=torch.float32)
            fut_risk_per = self._weighted_risk_loss(imag.risk_seq.float(), fut_risk_tgt)
            fut_risk_loss = 0.25 * risk0_loss + (fut_risk_per * risk_step_w).sum() / risk_w_sum
        elif risk_targets is not None:
            if risk_targets.shape[1] == kp1:
                risk0_loss = self._weighted_risk_loss(risk0.float(), risk_targets[:, 0].float()).mean()
                fut_risk_tgt = risk_targets[:, 1:].float()
            elif risk_targets.shape[1] == k_steps:
                risk0_loss = torch.zeros((), device=device, dtype=torch.float32)
                fut_risk_tgt = risk_targets.float()
            else:
                raise ValueError(f'Expected risk_targets.shape[1] in ({k_steps}, {kp1}), got {risk_targets.shape[1]}')
            fut_risk_per = self._weighted_risk_loss(imag.risk_seq.float(), fut_risk_tgt)
            fut_risk_loss = 0.25 * risk0_loss + (fut_risk_per * risk_step_w).sum() / risk_w_sum
        else:
            fut_risk_loss = torch.zeros((), device=device, dtype=torch.float32)

        # 6. Multi-step reward supervision (failure-inclusive via step_w_term)
        if rew_targets is not None:
            fut_rew_per = F.smooth_l1_loss(
                imag.rew_seq.float(), rew_targets.float(), beta=0.5, reduction='none'
            )
            fut_rew_loss = (fut_rew_per * step_w_term).sum() / w_term_sum
        else:
            fut_rew_loss = torch.zeros((), device=device, dtype=torch.float32)

        # 7. Deterministic-distilled latent-action emulator + Closed-loop K-step self-imagination consistency
        h_all = torch.cat((h0.unsqueeze(1), imag.h_seq[:, :-1]), dim=1).detach()  # [M, K, D_h]
        z_all = torch.cat((z0.unsqueeze(1), imag.z_seq[:, :-1]), dim=1).detach()  # [M, K, D_z]
        prev_a0 = self._extract_prev_act(obs_seq_chunks[:, 0])                    # [M, A]
        prev_a_all = torch.cat((prev_a0.unsqueeze(1), actions[:, :-1]), dim=1).to(dtype=z_all.dtype)
        cmds_k = (
            obs_seq_chunks[:, :k_steps, -1, -self.cmd_dim :]
            if self.cmd_dim > 0
            else obs_seq_chunks.new_empty((m_batch, k_steps, 0))
        )
        lat_a_in = (
            torch.cat((h_all, z_all, cmds_k.to(dtype=z_all.dtype), prev_a_all), dim=-1)
            if self.cmd_dim > 0
            else torch.cat((h_all, z_all, prev_a_all), dim=-1)
        )
        act_distill_tgt = actions.float() if det_actions is None else det_actions.float()
        pred_lat_act = torch.tanh(self.latent_action_head(lat_a_in)).float()
        lat_act_per = (pred_lat_act - act_distill_tgt).square().mean(dim=-1)
        latent_act_loss = (lat_act_per * valid).sum() / valid.sum().clamp_min(1.0)

        cl_is_tensor = isinstance(cl_coef_scale, torch.Tensor)
        if cl_is_tensor:
            eff_cl_coef: float | torch.Tensor = float(self.cfg.cl_rollout_coef) * cl_coef_scale.to(device=device, dtype=torch.float32).clamp_min(0.0)
            run_cl = float(self.cfg.cl_rollout_coef) > 0.0
        else:
            eff_cl_coef = float(self.cfg.cl_rollout_coef) * max(0.0, float(cl_coef_scale))
            run_cl = eff_cl_coef > 0.0
        if run_cl:
            imag_cl = self._imagine_from_hz(
                h0.detach(),
                z0.detach(),
                future_cmds=cmds_k if self.cmd_dim > 0 else None,
                cmd=cmds_k[:, 0] if self.cmd_dim == 0 else None,
                init_prev_act=prev_a0,
                horizon=k_steps,
            )
            cl_act_per = (imag_cl.act_seq.float() - act_distill_tgt).square().mean(dim=-1)
            cl_est_per = F.smooth_l1_loss(
                imag_cl.est_seq.float(), est_targets[:, 1:].float(), beta=0.15, reduction='none'
            ).mean(dim=-1)
            cl_cos_per = 1.0 - F.cosine_similarity(imag_cl.pred_z_seq.float(), ema_z_fut, dim=-1, eps=1e-6)
            cl_loss = (
                0.50 * (cl_act_per * valid).sum() / valid.sum().clamp_min(1.0)
                + 1.00 * (cl_est_per * step_w).sum() / w_sum
                + 0.35 * (cl_cos_per * step_w).sum() / w_sum
            )
            if fut_risk_tgt is not None:
                cl_risk_per = self._weighted_risk_loss(imag_cl.risk_seq.float(), fut_risk_tgt)
                cl_loss = cl_loss + 0.40 * (cl_risk_per * risk_step_w).sum() / risk_w_sum
        else:
            imag_cl = None
            cl_loss = torch.zeros((), device=device, dtype=torch.float32)

        # 8. Optional step-1 sensor reconstruction (disabled when rec_coef == 0.0 per Dreamer-CDP)
        if self.cfg.rec_coef > 0.0:
            next_sens_n = flat_norm[:, 1, -1, : self.sensor_dim].detach().float()
            dec_in = torch.cat((est0, z0, actions[:, 0].to(dtype=z0.dtype)), dim=-1)
            pred_next_sens = self.obs_decoder(dec_in).float()
            rec_per = (pred_next_sens - next_sens_n).square().mean(dim=-1)
            rec_loss = (rec_per * valid[:, 0]).sum() / valid[:, 0].sum().clamp_min(1.0)
        else:
            rec_loss = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = (
            self.cfg.cdp_coef * cdp_loss
            + vicreg_loss
            + self.cfg.est_coef * (est0_loss + fut_est_loss)
            + self.cfg.risk_coef * fut_risk_loss
            + self.cfg.reward_coef * fut_rew_loss
            + self.cfg.latent_act_coef * latent_act_loss
            + eff_cl_coef * cl_loss
            + self.cfg.rec_coef * rec_loss
        )

        # Horizon-indexed & safety-risk diagnostics (step 1 = 0.1 s, mid = 0.5 s for K=10, end = 1.0 s)
        mid_idx = (k_steps - 1) // 2
        with torch.no_grad():
            valid_per_k = valid.sum(dim=0).clamp_min(1.0)
            vx_abs = (imag.est_seq.float()[..., 0] - est_targets[:, 1:, 0].float()).abs()
            vx_mae_by_k = (vx_abs * valid).sum(dim=0) / valid_per_k
            wz_abs = (imag.est_seq.float()[..., 2] - est_targets[:, 1:, 2].float()).abs()
            wz_mae_by_k = (wz_abs * valid).sum(dim=0) / valid_per_k
            if imag_cl is not None:
                imag_cl_eval = imag_cl
            else:
                # Still measure honest 1.0 s closed-loop error under no_grad when cl_coef_scale == 0 (e.g. rollout 1)
                imag_cl_eval = self._imagine_from_hz(
                    h0.detach(),
                    z0.detach(),
                    future_cmds=cmds_k if self.cmd_dim > 0 else None,
                    cmd=cmds_k[:, 0] if self.cmd_dim == 0 else None,
                    init_prev_act=prev_a0,
                    horizon=k_steps,
                )
            cl_vx_end = (
                (imag_cl_eval.est_seq.float()[:, -1, 0] - est_targets[:, -1, 0].float()).abs() * valid[:, -1]
            ).sum() / valid_per_k[-1]
            if fut_risk_tgt is not None:
                r_err = (imag.risk_seq.float() - fut_risk_tgt).abs()  # [M, K, R]
                vm3 = risk_valid.unsqueeze(-1).expand_as(r_err)
                spike_f = ((fut_risk_tgt >= 0.30) & (vm3 > 0.5)).to(dtype=torch.float32)
                risk_spike_mae = (r_err * spike_f).sum() / spike_f.sum().clamp_min(1.0)
                clr_mae = (r_err[..., 2] * risk_valid).sum() / risk_valid.sum().clamp_min(1.0)
            else:
                risk_spike_mae = torch.zeros((), device=device, dtype=torch.float32)
                clr_mae = torch.zeros((), device=device, dtype=torch.float32)

        metrics = {
            'wm_total_loss': total_loss.detach(),
            'cdp_loss': cdp_loss.detach(),
            'vicreg_loss': vicreg_loss.detach(),
            'est0_loss': est0_loss.detach(),
            'fut_est_loss': fut_est_loss.detach(),
            'fut_risk_loss': fut_risk_loss.detach(),
            'fut_rew_loss': fut_rew_loss.detach(),
            'latent_act_loss': latent_act_loss.detach(),
            'cl_loss': cl_loss.detach(),
            'rec_loss': rec_loss.detach(),
            'vx_mae_k1': vx_mae_by_k[0].detach(),
            'vx_mae_kmid': vx_mae_by_k[mid_idx].detach(),
            'vx_mae_kend': vx_mae_by_k[-1].detach(),
            'wz_mae_k1': wz_mae_by_k[0].detach(),
            'wz_mae_kmid': wz_mae_by_k[mid_idx].detach(),
            'wz_mae_kend': wz_mae_by_k[-1].detach(),
            'cl_vx_mae_kend': cl_vx_end.detach(),
            'risk_spike_mae': risk_spike_mae.detach(),
            'clearance_risk_mae': clr_mae.detach(),
        }
        return total_loss, metrics


_WM_PAIR_SWAP_10 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8)


def mirror_world_model_chunks(
    chunks: dict[str, torch.Tensor],
    include_q_err: bool = False,
    include_path_obs: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact Z2 (y -> -y) left-right reflection of multi-step world-model sequence chunks.

    Mirrors ``obs_seq_chunks [M, K+1, H, F]``, ``actions [M, K, 14|17]``, optional
    ``det_actions [M, K, 14|17]``, and ``est_targets [M, K+1, 7]``; preserves Z2-invariant
    ``risk_targets``, ``next_risk_targets``, ``rew_targets``, ``valid_mask``, and ``valid_incl_term``.
    """
    obs = chunks['obs_seq_chunks']
    act = chunks['actions']
    est = chunks['est_targets']
    dev = obs.device
    act_dim = int(act.shape[-1])
    if act_dim == 17:
        from serpworm.thesis_v2.obs import get_frame_dim, get_v2_thesis_mirror_tables

        obs_dim = int(obs.shape[-1])
        layout_map = {
            60: (False, False),
            64: (False, True),
            77: (True, False),
            81: (True, True),
        }
        if obs_dim in layout_map:
            inc_qe, inc_po = layout_map[obs_dim]
        else:
            inc_qe, inc_po = bool(include_q_err), bool(include_path_obs)
            exp_dim = get_frame_dim(include_q_err=inc_qe, include_path_obs=inc_po)
            if obs_dim != exp_dim:
                raise ValueError(f'6-segment obs_dim={obs_dim} does not match expected {exp_dim}')
        obs_p, obs_s, _, _, est_s, lat_p, lat_s = get_v2_thesis_mirror_tables(
            dev, include_q_err=inc_qe, include_path_obs=inc_po
        )
        m_obs = obs.index_select(-1, obs_p) * obs_s.to(dtype=obs.dtype)
        m_act = act.index_select(-1, lat_p) * lat_s.to(dtype=act.dtype)
        m_est = est * est_s.to(dtype=est.dtype)
        out = dict(chunks)
        out['obs_seq_chunks'] = m_obs
        out['actions'] = m_act
        out['est_targets'] = m_est
        if 'det_actions' in chunks and chunks['det_actions'] is not None:
            da = chunks['det_actions']
            out['det_actions'] = da.index_select(-1, lat_p) * lat_s.to(dtype=da.dtype)
        return out

    p10 = torch.tensor(_WM_PAIR_SWAP_10, device=dev, dtype=torch.long)

    m_obs = obs.clone()
    m_obs[..., 0:10] = obs[..., p10]
    m_obs[..., 10:14] = -obs[..., 10:14]
    m_obs[..., 14:24] = obs[..., 14 + p10]
    m_obs[..., 24:28] = -obs[..., 24:28]
    off = 28
    if include_q_err:
        m_obs[..., off : off + 10] = obs[..., off + p10]
        m_obs[..., off + 10 : off + 14] = -obs[..., off + 10 : off + 14]
        off += 14
    m_obs[..., off + 0] = -obs[..., off + 0]
    m_obs[..., off + 2] = -obs[..., off + 2]
    m_obs[..., off + 4] = -obs[..., off + 4]
    off += 6
    m_obs[..., off : off + 10] = obs[..., off + p10]
    m_obs[..., off + 10 : off + 14] = -obs[..., off + 10 : off + 14]
    off += 14
    m_obs[..., off + 1] = -obs[..., off + 1]
    off += 3
    if include_path_obs:
        m_obs[..., off + 0] = -obs[..., off + 0]
        m_obs[..., off + 1] = -obs[..., off + 1]
        m_obs[..., off + 2] = -obs[..., off + 2]

    m_act = act.clone()
    m_act[..., 0:10] = act[..., p10]
    m_act[..., 10:14] = -act[..., 10:14]

    m_est = est.clone()
    m_est[..., 1] = -est[..., 1]
    m_est[..., 2] = -est[..., 2]
    m_est[..., 4] = -est[..., 4]

    out = dict(chunks)
    out['obs_seq_chunks'] = m_obs
    out['actions'] = m_act
    out['est_targets'] = m_est
    if 'det_actions' in chunks and chunks['det_actions'] is not None:
        da = chunks['det_actions']
        m_da = da.clone()
        m_da[..., 0:10] = da[..., p10]
        m_da[..., 10:14] = -da[..., 10:14]
        out['det_actions'] = m_da
    return out


def build_autonomous_model_from_ckpt(
    ckpt: dict,
    device: str | torch.device = 'cpu',
) -> ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic:
    """Instantiate and load EstNet (v6-v8), HIM-DreamWaQ, or FlexWM (v9.0 / v9.1) from a checkpoint dict."""
    arch = str(ckpt.get('arch', 'estnet')).lower()
    if arch == 'flexwm' or ckpt.get('wm_config') is not None:
        wm_raw = dict(ckpt.get('wm_config') or {})
        state_dict = ckpt.get('model', {})
        # Backward compatibility with v9.0 checkpoints that lacked raw_skip_proj, wm_gate, and wider MoE
        if 'raw_skip_proj.0.weight' not in state_dict:
            wm_raw.setdefault('raw_skip_frames', 0)
        if 'wm_gate' not in state_dict:
            wm_raw.setdefault('use_wm_gate', False)
        if 'actor_stem_dim' not in wm_raw and 'actor_moe.stem.0.weight' in state_dict:
            wm_raw['actor_stem_dim'] = int(state_dict['actor_moe.stem.0.weight'].shape[0])
        if 'actor_expert_dim' not in wm_raw and 'actor_moe.w_out' in state_dict:
            wm_raw['actor_expert_dim'] = int(state_dict['actor_moe.w_out'].shape[1])
        valid_fields = {f.name for f in dc_fields(WorldModelConfig)}
        wm_cfg = WorldModelConfig(**{k: v for k, v in wm_raw.items() if k in valid_fields})
        model: nn.Module = ProprioWorldModelActorCritic(
            frame_size=int(ckpt['frame_size']),
            history_len=int(ckpt['history_len']),
            privileged_size=int(ckpt['privileged_size']),
            est_size=int(ckpt.get('est_size', 7)),
            action_size=int(ckpt['action_size']),
            config=wm_cfg,
        ).to(device)
    elif arch == 'him_dreamwaq' or ckpt.get('him_config') is not None:
        from serpworm.rl.him_dreamwaq import HIMDreamWaQActorCritic, HIMDreamWaQConfig

        him_raw = dict(ckpt.get('him_config') or {})
        valid_fields = {f.name for f in dc_fields(HIMDreamWaQConfig)}
        him_cfg = HIMDreamWaQConfig(**{k: v for k, v in him_raw.items() if k in valid_fields})
        model = HIMDreamWaQActorCritic(
            frame_size=int(ckpt['frame_size']),
            history_len=int(ckpt['history_len']),
            privileged_size=int(ckpt['privileged_size']),
            est_size=int(ckpt.get('est_size', 7)),
            action_size=int(ckpt['action_size']),
            config=him_cfg,
        ).to(device)
    else:
        model = ProprioceptiveEstimatorActorCritic(
            frame_size=int(ckpt['frame_size']),
            history_len=int(ckpt['history_len']),
            privileged_size=int(ckpt['privileged_size']),
            est_size=int(ckpt.get('est_size', 7)),
            action_size=int(ckpt['action_size']),
        ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model
