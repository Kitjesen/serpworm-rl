"""Morphology-Agnostic Entity-Tokenized HIM-DreamWaQ Policy & Universal Finite-Group Equivariance.

Decouples proprioceptive RL control from any fixed robot dimension (e.g. 5-segment 65D/14D):
  1. ``TokenRunningNorm`` -- FP64 Welford running normalizer for variable-N entity tokens
     (masking inactive actuators and preserving static morphology metadata channels), global
     IMU/command streams, and fixed-width privileged critic observations.
  2. ``TokenizedHIMDreamWaQ`` -- processes variable-length actuator/module tokens
     ``(B, H, N_act, d_tok)`` + global IMU/command history ``(B, H, d_glob)`` + optional
     ``active_mask (B, N_act)`` (enabling mixed-length training, zero-shot cross-length transfer
     e.g. N=3..6 -> N=7, and live mid-mission actuator failure resilience).
     Includes morphology-invariant conditioning, an asymmetric value head (``critic``),
     exact FP32 tanh-squashed PPO distribution methods, DreamWaQ beta-VAE uncertainty-gated
     context, and HIMLoco contrastive dynamics (InfoNCE + 3-step Sinkhorn-Knopp SwAV).
  3. ``FiniteGroupEquivariantWrapper`` -- generalizes Reynolds group averaging
     ``pi_eq(o) = (1/|G|) sum_{g in G} K_g^{-1} pi(L_g o)``
     to ANY finite symmetry group (Z2, Z2xZ2, C4, D4, ...) defined by ``SymmetryGroupSpec``,
     guaranteeing exact algebraic equivariance by construction for both inference and PPO training.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from flexgraph.graph import SymmetryGroupSpec


@dataclass(frozen=True)
class TokenizedPolicyConfig:
    d_tok: int = 8              # per-actuator token: [pos_norm, side, is_tendon, is_joint, q, dq, q_err, u_prev]
    d_glob: int = 9             # global token: [omega_b(3), grav_b(3), cmd(3)]
    d_model: int = 64           # shared token embedding dimension
    n_heads: int = 4
    n_attn_layers: int = 2
    est_dim: int = 7            # explicit proprioceptive state estimate [vx, vy, wz, wall_conf, wall_side, drag, slip]
    latent_dim: int = 16        # beta-VAE implicit terrain/contact context z_t
    contrast_dim: int = 32      # HIM contrastive unit-sphere dimension
    num_prototypes: int = 16
    beta_kl: float = 0.002
    temperature: float = 0.10
    sinkhorn_iters: int = 3
    sinkhorn_eps: float = 0.05
    # Additive multi-morphology RL & asymmetric PPO extensions (100% backward-compatible defaults)
    d_priv: int = 16            # morphology-invariant privileged critic summary dimension
    morph_dim: int = 8          # automatically extracted permutation-invariant morphology descriptor
    critic_hidden: int = 128
    use_obs_norm: bool = True
    tok_norm_start: int = 4     # preserve static metadata [0:4] (seg_norm, side, is_tendon, is_joint)
    norm_clip: float = 10.0
    initial_log_std: float = -0.5
    min_std: float = 0.05
    max_std: float = 1.5
    detach_actor_tokens: bool = False  # False allows PPO actor gradients through tok_tcn/glob_tcn/module_attn
    next_sens_dim: int = 6      # [omega_b(3), grav_b(3)] predicted by auxiliary dynamics heads


class TokenizedForwardOut(NamedTuple):
    action_mean: torch.Tensor   # (B, N_act)
    action_std: torch.Tensor    # (B, N_act)
    est_pred: torch.Tensor      # (B, est_dim)
    z_mu: torch.Tensor          # (B, latent_dim)
    z_logvar: torch.Tensor      # (B, latent_dim)
    z_gate: torch.Tensor        # (B, latent_dim)
    z_gated: torch.Tensor       # (B, latent_dim)


class ActionSampleOut(NamedTuple):
    action: torch.Tensor        # (B, N_act) in [-1, 1], 0 on masked actuators
    latent: torch.Tensor        # (B, N_act) pre-tanh sample
    log_prob: torch.Tensor      # (B,) joint log-prob over active actuators
    value: torch.Tensor         # (B,) critic value estimate
    raw_loc: torch.Tensor       # (B, N_act) pre-tanh Gaussian mean (for exact PPO KL)
    forward_out: TokenizedForwardOut


class ActionEvalOut(NamedTuple):
    log_prob: torch.Tensor      # (B,) joint log-prob over active actuators
    entropy: torch.Tensor       # (B,) mean per-active-actuator entropy
    value: torch.Tensor         # (B,) critic value estimate
    raw_loc: torch.Tensor       # (B, N_act) pre-tanh Gaussian mean
    std: torch.Tensor           # (B, N_act) Gaussian std
    forward_out: TokenizedForwardOut


class TokenRunningNorm(nn.Module):
    """Device-resident FP64 Welford running normalizer for variable-N tokens, global obs, and privileged obs.

    - Respects ``active_mask (B, N_act)`` so jammed/padded actuators never corrupt token statistics.
    - Leaves static token metadata channels ``[0:tok_norm_start]`` untouched to preserve morphology
      geometry and exact finite-group reflection signs.
    - Acts as an exact identity pass-through before the first ``.update()`` call so freshly
      initialized policies retain bit-exact zero-mean behavior and algebraic equivariance.
    """

    def __init__(
        self,
        d_tok: int,
        d_glob: int,
        d_priv: int = 16,
        *,
        tok_norm_start: int = 4,
        clip: float = 10.0,
        min_var: float = 1e-2,
    ):
        super().__init__()
        self.d_tok = int(d_tok)
        self.d_glob = int(d_glob)
        self.d_priv = int(d_priv)
        self.tok_norm_start = max(0, min(int(tok_norm_start), self.d_tok))
        self.tok_dyn_dim = max(0, self.d_tok - self.tok_norm_start)
        self.clip = float(clip)
        self.min_var = float(min_var)

        self.register_buffer('tok_mean', torch.zeros(max(1, self.tok_dyn_dim), dtype=torch.float32))
        self.register_buffer('tok_var', torch.ones(max(1, self.tok_dyn_dim), dtype=torch.float32))
        self.register_buffer('tok_count', torch.zeros((), dtype=torch.float32))

        self.register_buffer('glob_mean', torch.zeros(max(1, self.d_glob), dtype=torch.float32))
        self.register_buffer('glob_var', torch.ones(max(1, self.d_glob), dtype=torch.float32))
        self.register_buffer('glob_count', torch.zeros((), dtype=torch.float32))

        self.register_buffer('priv_mean', torch.zeros(max(1, self.d_priv), dtype=torch.float32))
        self.register_buffer('priv_var', torch.ones(max(1, self.d_priv), dtype=torch.float32))
        self.register_buffer('priv_count', torch.zeros((), dtype=torch.float32))
        self._sync_has_stats_flags()

    def _sync_has_stats_flags(self) -> None:
        self._has_tok_stats: bool = bool(self.tok_dyn_dim > 0 and float(self.tok_count.item()) > 0.0)
        self._has_glob_stats: bool = bool(self.d_glob > 0 and float(self.glob_count.item()) > 0.0)
        self._has_priv_stats: bool = bool(self.d_priv > 0 and float(self.priv_count.item()) > 0.0)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._sync_has_stats_flags()

    @staticmethod
    @torch.no_grad()
    def _welford_update(
        mean: torch.Tensor,
        var: torch.Tensor,
        count: torch.Tensor,
        flat: torch.Tensor,
        min_var: float,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        if flat.numel() == 0:
            return
        flat_f = flat.to(device=mean.device, dtype=torch.float32)
        finite_m = torch.isfinite(flat_f).all(dim=-1)
        if valid_mask is not None:
            finite_m = finite_m & valid_mask.to(device=mean.device, dtype=torch.bool)
        safe_flat = torch.where(finite_m[:, None], flat_f, 0.0)
        n_b = finite_m.sum().to(dtype=torch.float32)
        denom = n_b.clamp_min(1.0)
        bm = safe_flat.sum(dim=0) / denom
        diff = torch.where(finite_m[:, None], safe_flat - bm[None, :], 0.0)
        bv = diff.square().sum(dim=0) / denom

        c_old = count.to(dtype=torch.float32)
        tot = (c_old + n_b).clamp_min(1.0)
        mean_f = mean.to(dtype=torch.float32)
        var_f = var.to(dtype=torch.float32)
        delta = bm - mean_f
        is_init = c_old <= 0.0
        cand_mean = torch.where(is_init, bm, mean_f + delta * (n_b / tot))
        m2 = var_f * c_old + bv * n_b + delta.square() * (c_old * n_b / tot)
        cand_var = torch.where(is_init, bv.clamp_min(min_var), (m2 / tot).clamp_min(min_var))
        cand_count = c_old + n_b

        has_data = n_b > 0.0
        mean.copy_(torch.where(has_data, cand_mean, mean_f).to(dtype=mean.dtype))
        var.copy_(torch.where(has_data, cand_var, var_f).to(dtype=var.dtype))
        count.copy_(torch.where(has_data, cand_count, c_old).to(dtype=count.dtype))

    @torch.no_grad()
    def update(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Update running statistics from the newest frame (frozen in ``.eval()`` unless ``force=True``)."""
        if (not self.training) and (not force):
            return
        if self.tok_dyn_dim > 0 and tokens.numel() > 0:
            # Use newest frame when 4D (B, H, N, d_tok) or directly when 3D (B, N, d_tok)
            t_cur = tokens[:, -1] if tokens.ndim == 4 else tokens
            t_dyn = t_cur[..., self.tok_norm_start:]
            t_flat = t_dyn.reshape(-1, self.tok_dyn_dim)
            v_mask = active_mask.reshape(-1) if active_mask is not None else None
            self._welford_update(self.tok_mean, self.tok_var, self.tok_count, t_flat, self.min_var, valid_mask=v_mask)
            self._has_tok_stats = True

        if self.d_glob > 0 and glob.numel() > 0:
            g_cur = glob[:, -1] if glob.ndim == 3 else glob
            self._welford_update(
                self.glob_mean, self.glob_var, self.glob_count, g_cur.reshape(-1, self.d_glob), self.min_var
            )
            self._has_glob_stats = True

        if priv is not None and self.d_priv > 0 and priv.numel() > 0:
            self._welford_update(
                self.priv_mean, self.priv_var, self.priv_count, priv.reshape(-1, self.d_priv), self.min_var
            )
            self._has_priv_stats = True

    def normalize_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.tok_dyn_dim == 0 or (not self._has_tok_stats):
            return tokens
        mean = self.tok_mean.to(device=tokens.device, dtype=tokens.dtype)
        inv_std = self.tok_var.clamp_min(self.min_var).rsqrt().to(device=tokens.device, dtype=tokens.dtype)
        dyn = ((tokens[..., self.tok_norm_start:] - mean) * inv_std).clamp(-self.clip, self.clip)
        if self.tok_norm_start == 0:
            return dyn
        return torch.cat((tokens[..., :self.tok_norm_start], dyn), dim=-1)

    def normalize_glob(self, glob: torch.Tensor) -> torch.Tensor:
        if self.d_glob == 0 or (not self._has_glob_stats):
            return glob
        mean = self.glob_mean.to(device=glob.device, dtype=glob.dtype)
        inv_std = self.glob_var.clamp_min(self.min_var).rsqrt().to(device=glob.device, dtype=glob.dtype)
        return ((glob - mean) * inv_std).clamp(-self.clip, self.clip)

    def normalize_priv(self, priv: torch.Tensor) -> torch.Tensor:
        if self.d_priv == 0 or (not self._has_priv_stats):
            return priv
        mean = self.priv_mean.to(device=priv.device, dtype=priv.dtype)
        inv_std = self.priv_var.clamp_min(self.min_var).rsqrt().to(device=priv.device, dtype=priv.dtype)
        return ((priv - mean) * inv_std).clamp(-self.clip, self.clip)


def _tanh_squashed_log_prob(
    loc: torch.Tensor,
    std: torch.Tensor,
    latent: torch.Tensor,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact tanh-squashed Normal log-probability in FP32, summed strictly over active actuators."""
    loc_f = loc.float()
    std_f = std.float().clamp_min(1e-5)
    lat_f = latent.float().clamp(-6.0, 6.0)
    dist = torch.distributions.Normal(loc_f, std_f, validate_args=False)
    log_jac = 2.0 * (math.log(2.0) - lat_f - F.softplus(-2.0 * lat_f))
    per_dim = dist.log_prob(lat_f) - log_jac
    if active_mask is not None:
        per_dim = per_dim * active_mask.to(device=per_dim.device, dtype=torch.float32)
    return per_dim.sum(dim=-1)


def _mean_active_entropy(std: torch.Tensor, active_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean per-active-actuator Gaussian entropy in FP32 (scale-invariant across robot actuator count N)."""
    std_f = std.float().clamp_min(1e-5)
    per_dim = 0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std_f)
    if active_mask is not None:
        w = active_mask.to(device=per_dim.device, dtype=torch.float32)
        return (per_dim * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1.0)
    return per_dim.mean(dim=-1)


@torch.no_grad()
def sinkhorn_knopp(scores: torch.Tensor, eps: float = 0.05, n_iters: int = 3) -> torch.Tensor:
    logits = scores.detach().float()
    b_size, k_size = logits.shape
    if b_size == 0 or k_size == 0:
        return torch.empty_like(logits)
    shifted = (logits - logits.max(dim=-1, keepdim=True).values) / max(float(eps), 1e-4)
    q = torch.exp(shifted.clamp(-30.0, 0.0)).t()
    q = q / q.sum().clamp_min(1e-8)
    for _ in range(max(1, int(n_iters))):
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8) / float(k_size)
        q = q / q.sum(dim=0, keepdim=True).clamp_min(1e-8) / float(b_size)
    return (q * float(b_size)).t().contiguous()


class _RightAlignedCausalConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left_pad = self.kernel_size - 1
        if self.stride == 2 and self.kernel_size >= 2 and (x.shape[-1] % 2 == 0):
            left_pad -= 1
        return self.conv(F.pad(x, (left_pad, 0)))


class _EntityMultiScaleTCN(nn.Module):
    """Shared right-aligned multi-scale causal temporal encoder applied independently per entity token."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        c1 = d_out // 2
        c2 = d_out - c1
        self.short_branch = nn.Sequential(
            _RightAlignedCausalConv1d(d_in, c1, kernel_size=3, stride=2),
            nn.SiLU(),
            _RightAlignedCausalConv1d(c1, c1, kernel_size=3, stride=2),
            nn.SiLU(),
        )
        self.long_branch = nn.Sequential(
            _RightAlignedCausalConv1d(d_in, c2, kernel_size=5, stride=2),
            nn.SiLU(),
            _RightAlignedCausalConv1d(c2, c2, kernel_size=5, stride=2),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(nn.Linear(d_out + d_in, d_out), nn.LayerNorm(d_out), nn.SiLU())

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (N_entities, H, d_in) -> (N_entities, d_out)."""
        x_t = seq.transpose(1, 2)  # (N_ent, d_in, H)
        h_s = self.short_branch(x_t)[..., -1]  # newest right-aligned slot
        h_l = self.long_branch(x_t)[..., -1]
        return self.proj(torch.cat((h_s, h_l, seq[:, -1, :]), dim=-1))


class TokenizedHIMDreamWaQ(nn.Module):
    """Morphology-agnostic proprioceptive Actor-Critic + HIM-DreamWaQ bottleneck over arbitrary N actuators."""

    def __init__(self, cfg: TokenizedPolicyConfig | None = None):
        super().__init__()
        self.cfg = cfg or TokenizedPolicyConfig()
        c = self.cfg

        self.obs_norm = TokenRunningNorm(
            d_tok=c.d_tok,
            d_glob=c.d_glob,
            d_priv=c.d_priv,
            tok_norm_start=c.tok_norm_start,
            clip=c.norm_clip,
        )

        self.tok_tcn = _EntityMultiScaleTCN(c.d_tok, c.d_model)
        self.glob_tcn = _EntityMultiScaleTCN(c.d_glob, c.d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=2 * c.d_model,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.module_attn = nn.TransformerEncoder(enc_layer, num_layers=c.n_attn_layers, enable_nested_tensor=False)

        # Shared DreamWaQ CENet trunk -> 7D explicit EstNet + 16D beta-VAE + uncertainty gate
        self.cenet_trunk = nn.Sequential(nn.Linear(2 * c.d_model + c.morph_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.est_head = nn.Linear(128, c.est_dim)
        self.vae_mu = nn.Linear(128, c.latent_dim)
        self.vae_logvar = nn.Linear(128, c.latent_dim)
        self.gate_net = nn.Linear(2 * c.latent_dim, c.latent_dim)

        # Shared per-actuator action head (independent of N_act!)
        self.actor_head = nn.Sequential(
            nn.Linear(c.d_model + c.est_dim + c.latent_dim + c.morph_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        # Small init on final actor projection prevents initial tanh saturation
        nn.init.orthogonal_(self.actor_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.actor_head[-1].bias)
        self.log_std = nn.Parameter(torch.full((1,), float(c.initial_log_std)))

        # Asymmetric morphology-agnostic Critic head: pools variable-N tokens + fixed-width privileged summary
        critic_in_dim = 3 * c.d_model + c.morph_dim + c.est_dim + c.latent_dim + c.d_priv
        self.critic = nn.Sequential(
            nn.Linear(critic_in_dim, c.critic_hidden),
            nn.LayerNorm(c.critic_hidden),
            nn.SiLU(),
            nn.Linear(c.critic_hidden, c.critic_hidden),
            nn.LayerNorm(c.critic_hidden),
            nn.SiLU(),
            nn.Linear(c.critic_hidden, 1),
        )
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

        # Bottleneck HIM contrastive dynamics & next-global-sensor decoder (training-only auxiliary)
        sens_dim = c.next_sens_dim if c.d_glob >= c.next_sens_dim else max(1, c.d_glob - 3)
        self._sens_dim = int(sens_dim)
        self.next_glob_dec = nn.Sequential(
            nn.Linear(c.est_dim + c.latent_dim + c.d_model, 64),
            nn.SiLU(),
            nn.Linear(64, sens_dim),  # predict next IMU [omega, grav], excluding exogenous cmd/task obs
        )
        self.him_src = nn.Sequential(nn.Linear(c.latent_dim + c.d_model, 64), nn.SiLU(), nn.Linear(64, c.contrast_dim))
        self.him_tgt = nn.Sequential(nn.Linear(sens_dim, 64), nn.SiLU(), nn.Linear(64, c.contrast_dim))
        self.prototypes = nn.Parameter(F.normalize(torch.randn(c.num_prototypes, c.contrast_dim), dim=-1))

    def update_obs_norm(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> None:
        if self.cfg.use_obs_norm:
            self.obs_norm.update(tokens, glob, active_mask=active_mask, priv=priv)

    def _compute_morph_descriptor(
        self,
        tokens: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Permutation- & reflection-invariant 8D morphology summary derived purely from entity tokens."""
        B, _, N, d_t = tokens.shape
        if self.cfg.morph_dim == 0:
            return torch.zeros((B, 0), device=tokens.device, dtype=tokens.dtype)
        cur = tokens[:, -1]  # (B, N, d_t)
        if active_mask is not None:
            w = active_mask.to(device=tokens.device, dtype=tokens.dtype)
        else:
            w = torch.ones((B, N), device=tokens.device, dtype=tokens.dtype)
        n_act_eff = w.sum(dim=1)  # (B,)
        denom = n_act_eff.clamp_min(1.0)

        log_n_active = torch.log1p(n_act_eff) / 3.0
        active_frac = n_act_eff / float(max(N, 1))
        log_n_total = torch.full((B,), math.log1p(float(N)) / 3.0, device=tokens.device, dtype=tokens.dtype)

        if d_t >= 4:
            seg = cur[..., 0]
            side = cur[..., 1]
            is_ten = cur[..., 2]
            is_jnt = cur[..., 3]
            ten_frac = (is_ten * w).sum(dim=1) / denom
            jnt_frac = (is_jnt * w).sum(dim=1) / denom
            # Symmetric around segment midpoint 0.5 -> invariant under Z2, Z2xZ2 (F-B reversal), C4, D4
            seg_spread = ((seg - 0.5).abs() * w).sum(dim=1) / denom
            seg_mean = (seg * w).sum(dim=1) / denom
            seg_std = torch.sqrt((((seg - seg_mean[:, None]) ** 2) * w).sum(dim=1) / denom + 1e-6)
            side_abs = (side.abs() * w).sum(dim=1) / denom
        else:
            zeros = torch.zeros((B,), device=tokens.device, dtype=tokens.dtype)
            ten_frac = jnt_frac = seg_spread = seg_std = side_abs = zeros

        desc = torch.stack(
            (log_n_active, active_frac, ten_frac, jnt_frac, seg_spread, seg_std, side_abs, log_n_total),
            dim=-1,
        )
        if desc.shape[-1] >= self.cfg.morph_dim:
            return desc[..., :self.cfg.morph_dim]
        pad = torch.zeros((B, self.cfg.morph_dim - desc.shape[-1]), device=tokens.device, dtype=tokens.dtype)
        return torch.cat((desc, pad), dim=-1)

    def _encode_context(
        self,
        tokens: torch.Tensor,          # (B, H, N_act, d_tok)
        glob: torch.Tensor,            # (B, H, d_glob)
        active_mask: torch.Tensor | None = None,  # (B, N_act) bool, True = healthy/present
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        morph_desc = self._compute_morph_descriptor(tokens, active_mask)
        if self.cfg.use_obs_norm:
            tokens_in = self.obs_norm.normalize_tokens(tokens)
            glob_in = self.obs_norm.normalize_glob(glob)
        else:
            tokens_in, glob_in = tokens, glob

        B, H, N, d_t = tokens_in.shape
        tok_emb = self.tok_tcn(tokens_in.transpose(1, 2).reshape(B * N, H, d_t)).reshape(B, N, self.cfg.d_model)
        glob_emb = self.glob_tcn(glob_in)  # (B, d_model)

        # Prepend global body token at slot 0 -> (B, 1+N, d_model)
        seq = torch.cat((glob_emb[:, None, :], tok_emb), dim=1)
        if active_mask is not None:
            act_b = active_mask.bool()
            pad_mask = torch.cat(
                (torch.zeros((B, 1), device=tokens.device, dtype=torch.bool), ~act_b), dim=1
            )
            h_all = self.module_attn(seq, src_key_padding_mask=pad_mask)
            w = act_b.to(dtype=tokens.dtype)[..., None]
            tok_pool = (h_all[:, 1:] * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            neg_inf = torch.full_like(h_all[:, 1:], -1e4)
            has_any = act_b.any(dim=1, keepdim=True)
            tok_max_raw = torch.where(act_b[..., None], h_all[:, 1:], neg_inf).max(dim=1).values
            tok_max = torch.where(has_any, tok_max_raw, torch.zeros_like(tok_max_raw))
        else:
            h_all = self.module_attn(seq)
            tok_pool = h_all[:, 1:].mean(dim=1)
            tok_max = h_all[:, 1:].max(dim=1).values

        h_glob = h_all[:, 0]
        h_tok = h_all[:, 1:]  # (B, N, d_model)
        ctx = self.cenet_trunk(torch.cat((h_glob, tok_pool, morph_desc), dim=-1))

        raw_e = self.est_head(ctx)
        if self.cfg.est_dim == 7:
            est_pred = torch.stack(
                (
                    raw_e[:, 0],
                    raw_e[:, 1],
                    raw_e[:, 2],
                    torch.sigmoid(raw_e[:, 3]),
                    torch.tanh(raw_e[:, 4]),
                    torch.sigmoid(raw_e[:, 5]),
                    torch.sigmoid(raw_e[:, 6]),
                ),
                dim=-1,
            )
        else:
            est_pred = raw_e

        z_mu = self.vae_mu(ctx)
        z_logvar = self.vae_logvar(ctx).clamp(-6.0, 2.0)
        z_sample = z_mu + torch.exp(0.5 * z_logvar) * torch.randn_like(z_mu) if self.training else z_mu
        z_gate = torch.sigmoid(self.gate_net(torch.cat((z_mu.detach(), z_logvar.detach()), dim=-1)))
        z_gated = z_gate * z_sample.detach()
        return h_glob, h_tok, tok_pool, tok_max, morph_desc, est_pred, z_sample, z_mu, z_logvar, z_gate, z_gated

    def _critic_from_ctx(
        self,
        h_glob: torch.Tensor,
        tok_pool: torch.Tensor,
        tok_max: torch.Tensor,
        morph_desc: torch.Tensor,
        est_pred: torch.Tensor,
        z_gated: torch.Tensor,
        priv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = h_glob.shape[0]
        if self.cfg.d_priv > 0:
            if priv is None:
                priv_in = torch.zeros((B, self.cfg.d_priv), device=h_glob.device, dtype=h_glob.dtype)
            else:
                p = priv.to(device=h_glob.device, dtype=h_glob.dtype)
                if p.shape[-1] < self.cfg.d_priv:
                    pad = torch.zeros((B, self.cfg.d_priv - p.shape[-1]), device=h_glob.device, dtype=h_glob.dtype)
                    p = torch.cat((p, pad), dim=-1)
                elif p.shape[-1] > self.cfg.d_priv:
                    p = p[..., :self.cfg.d_priv]
                priv_in = self.obs_norm.normalize_priv(p) if self.cfg.use_obs_norm else p
            critic_in = torch.cat(
                (h_glob, tok_pool, tok_max, morph_desc, est_pred.detach(), z_gated.detach(), priv_in),
                dim=-1,
            )
        else:
            critic_in = torch.cat(
                (h_glob, tok_pool, tok_max, morph_desc, est_pred.detach(), z_gated.detach()),
                dim=-1,
            )
        return self.critic(critic_in).squeeze(-1)

    def _actor_critic_from_ctx(
        self,
        h_glob: torch.Tensor,
        h_tok: torch.Tensor,
        tok_pool: torch.Tensor,
        tok_max: torch.Tensor,
        morph_desc: torch.Tensor,
        est_pred: torch.Tensor,
        z_mu: torch.Tensor,
        z_logvar: torch.Tensor,
        z_gate: torch.Tensor,
        z_gated: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TokenizedForwardOut]:
        B, N, _ = h_tok.shape
        cond = torch.cat((est_pred.detach(), z_gated, morph_desc), dim=-1)[:, None, :].expand(B, N, -1)
        h_tok_in = h_tok.detach() if self.cfg.detach_actor_tokens else h_tok
        act_in = torch.cat((h_tok_in, cond), dim=-1)
        raw_loc = self.actor_head(act_in).squeeze(-1).clamp(-5.0, 5.0)
        mean = torch.tanh(raw_loc)
        if active_mask is not None:
            m = active_mask.to(dtype=mean.dtype)
            raw_loc = raw_loc * m
            mean = mean * m
        std = torch.exp(self.log_std).clamp(self.cfg.min_std, self.cfg.max_std).expand_as(mean)
        value = self._critic_from_ctx(h_glob, tok_pool, tok_max, morph_desc, est_pred, z_gated, priv=priv)
        fwd = TokenizedForwardOut(
            action_mean=mean,
            action_std=std,
            est_pred=est_pred,
            z_mu=z_mu,
            z_logvar=z_logvar,
            z_gate=z_gate,
            z_gated=z_gated,
        )
        return raw_loc, std, value, fwd

    def raw_actor_critic(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TokenizedForwardOut]:
        """Compute unsquashed Gaussian loc, std, critic value, and ``TokenizedForwardOut``."""
        (
            h_glob,
            h_tok,
            tok_pool,
            tok_max,
            morph_desc,
            est_pred,
            _,
            z_mu,
            z_logvar,
            z_gate,
            z_gated,
        ) = self._encode_context(tokens, glob, active_mask)
        return self._actor_critic_from_ctx(
            h_glob, h_tok, tok_pool, tok_max, morph_desc, est_pred, z_mu, z_logvar, z_gate, z_gated,
            active_mask=active_mask, priv=priv,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> TokenizedForwardOut:
        _, _, _, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=None)
        return fwd

    def evaluate_value(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_glob, _, tok_pool, tok_max, morph_desc, est_pred, _, _, _, _, z_gated = self._encode_context(
            tokens, glob, active_mask
        )
        return self._critic_from_ctx(h_glob, tok_pool, tok_max, morph_desc, est_pred, z_gated, priv=priv)

    def sample_actions(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> ActionSampleOut:
        """Sample (or take deterministic mean) tanh-squashed actions + exact log-prob & critic value."""
        raw_loc, std, value, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=priv)
        if deterministic:
            latent = raw_loc
        else:
            latent = (raw_loc + std * torch.randn_like(raw_loc)).clamp(-5.5, 5.5)
        action = torch.tanh(latent)
        if active_mask is not None:
            m = active_mask.to(dtype=action.dtype)
            latent = latent * m
            action = action * m
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        return ActionSampleOut(
            action=action, latent=latent, log_prob=log_prob, value=value, raw_loc=raw_loc, forward_out=fwd
        )

    def evaluate_actions(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        latent: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> ActionEvalOut:
        """Evaluate stored pre-tanh ``latent`` for PPO update."""
        raw_loc, std, value, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=priv)
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        entropy = _mean_active_entropy(std, active_mask)
        return ActionEvalOut(
            log_prob=log_prob,
            entropy=entropy,
            value=value,
            raw_loc=raw_loc,
            std=std,
            forward_out=fwd,
        )

    def _aux_from_ctx(
        self,
        tok_pool: torch.Tensor,
        est_pred: torch.Tensor,
        z_s: torch.Tensor,
        z_mu: torch.Tensor,
        z_lv: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        *,
        tok_dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        l_est = F.smooth_l1_loss(est_pred.float(), est_target.detach().float(), beta=0.15)
        next_s = next_glob_sens.detach()[..., :self._sens_dim]
        pred_next = self.next_glob_dec(torch.cat((est_pred, z_s, tok_pool.detach()), dim=-1))
        l_rec = F.mse_loss(pred_next.float(), next_s.float())
        l_kl = -0.5 * torch.mean(1.0 + z_lv.float() - z_mu.float().pow(2) - z_lv.float().exp())

        # HIM symmetric InfoNCE (chunked at 512 to prevent O(B^2) memory spikes at large batches) + 3-step Sinkhorn SwAV
        src = F.normalize(self.him_src(torch.cat((z_s, tok_pool.detach()), dim=-1)).float(), dim=-1, eps=1e-6)
        tgt = F.normalize(self.him_tgt(next_s.to(dtype=tok_dtype)).float(), dim=-1, eps=1e-6)
        temp_eff = max(self.cfg.temperature, 1e-3)
        n_b = int(src.shape[0])
        nce_chunk = 512
        if n_b <= nce_chunk:
            logits = (src @ tgt.t()) / temp_eff
            labels = torch.arange(n_b, device=logits.device)
            l_infonce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        else:
            l_infonce = torch.zeros((), device=src.device, dtype=torch.float32)
            total_w = 0.0
            for s0 in range(0, n_b, nce_chunk):
                s1 = min(n_b, s0 + nce_chunk)
                k_sz = s1 - s0
                if k_sz < 2:
                    continue
                logits_c = (src[s0:s1] @ tgt[s0:s1].t()) / temp_eff
                labels_c = torch.arange(k_sz, device=src.device)
                nce_c = 0.5 * (F.cross_entropy(logits_c, labels_c) + F.cross_entropy(logits_c.t(), labels_c))
                w_c = float(k_sz)
                l_infonce = l_infonce + nce_c * w_c
                total_w += w_c
            if total_w > 0.0:
                l_infonce = l_infonce / total_w

        proto = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
        s_src = src @ proto.t()
        s_tgt = tgt @ proto.t()
        q_src = sinkhorn_knopp(s_src, self.cfg.sinkhorn_eps, self.cfg.sinkhorn_iters)
        q_tgt = sinkhorn_knopp(s_tgt, self.cfg.sinkhorn_eps, self.cfg.sinkhorn_iters)
        p_src = F.log_softmax(s_src / max(self.cfg.temperature, 1e-3), dim=-1)
        p_tgt = F.log_softmax(s_tgt / max(self.cfg.temperature, 1e-3), dim=-1)
        l_swav = -0.5 * ((q_src * p_tgt).sum(-1).mean() + (q_tgt * p_src).sum(-1).mean())
        total = l_est + 0.5 * (l_rec + self.cfg.beta_kl * l_kl) + 0.25 * l_infonce + 0.05 * l_swav
        return {
            'total_aux': total,
            'l_est': l_est,
            'l_rec': l_rec,
            'l_kl': l_kl,
            'l_infonce': l_infonce,
            'l_swav': l_swav,
        }

    def compute_aux_losses(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        next_glob_sens: torch.Tensor,  # (B, >= next_sens_dim)
        est_target: torch.Tensor,      # (B, est_dim)
        active_mask: torch.Tensor | None = None,
        **_unused: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute FP32 EstNet + beta-VAE reconstruction + HIM InfoNCE + SwAV auxiliary losses."""
        _, _, tok_pool, _, _, est_pred, z_s, z_mu, z_lv, _, _ = self._encode_context(tokens, glob, active_mask)
        return self._aux_from_ctx(
            tok_pool, est_pred, z_s, z_mu, z_lv, next_glob_sens, est_target, tok_dtype=tokens.dtype
        )

    def evaluate_actions_and_aux(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        latent: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        risk_target: torch.Tensor | None = None,
        reward_target: torch.Tensor | None = None,
    ) -> tuple[ActionEvalOut, dict[str, torch.Tensor]]:
        """Evaluate PPO actions and HIM-DreamWaQ auxiliary losses in a single shared encoder pass."""
        del risk_target, reward_target
        (
            h_glob,
            h_tok,
            tok_pool,
            tok_max,
            morph_desc,
            est_pred,
            z_s,
            z_mu,
            z_lv,
            z_gate,
            z_gated,
        ) = self._encode_context(tokens, glob, active_mask)
        raw_loc, std, value, fwd = self._actor_critic_from_ctx(
            h_glob, h_tok, tok_pool, tok_max, morph_desc, est_pred, z_mu, z_lv, z_gate, z_gated,
            active_mask=active_mask, priv=priv,
        )
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        entropy = _mean_active_entropy(std, active_mask)
        ev = ActionEvalOut(
            log_prob=log_prob, entropy=entropy, value=value, raw_loc=raw_loc, std=std, forward_out=fwd
        )
        aux = self._aux_from_ctx(
            tok_pool, est_pred, z_s, z_mu, z_lv, next_glob_sens, est_target, tok_dtype=tokens.dtype
        )
        return ev, aux


# ---------------------------------------------------------------------------
# Universal Finite-Group Reynolds Equivariance Wrapper (Z2, Z2xZ2, C4, D4, ...)
# ---------------------------------------------------------------------------
def _invert_perm_sign(perm: list[int], sign: list[float]) -> tuple[list[int], list[float]]:
    """Compute inverse of signed permutation matrix K_g (so K_g^{-1} K_g = I)."""
    n = len(perm)
    inv_p = [0] * n
    inv_s = [1.0] * n
    for i, p_i in enumerate(perm):
        inv_p[p_i] = i
        inv_s[p_i] = float(sign[i])
    return inv_p, inv_s


def apply_signed_perm(x: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor, dim: int = -1) -> torch.Tensor:
    y = x.index_select(dim, perm)
    shape = [1] * y.ndim
    shape[dim] = sign.numel()
    return y * sign.reshape(shape)


def default_glob_signs_for_group(group: SymmetryGroupSpec, d_glob: int = 9) -> list[list[float]] | None:
    """Return physically consistent IMU/command sign flips for bilateral/planar symmetry groups."""
    spec_signs = getattr(group, 'glob_signs', None)
    if spec_signs and len(spec_signs) == group.order and len(spec_signs[0]) == d_glob:
        return [list(row) for row in spec_signs]
    if d_glob != 9:
        return None
    name_l = group.name.lower()
    if group.order == 2 and 'z2' in name_l and 'z2xz2' not in name_l:
        # [wx, wy, wz, gx, gy, gz, cmd_vx, cmd_vy_or_yaw, cmd_stop]
        # Under L-R mirror (y -> -y): wx -> -wx, wz -> -wz, gy -> -gy, cmd_y/yaw -> -cmd_y/yaw
        return [
            [1.0] * 9,
            [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
        ]
    return None


def default_glob_rot_mats_for_group(group: SymmetryGroupSpec) -> list[list[list[float]]] | None:
    """Return per-element 3x3 O(3) coordinate transforms stored on ``SymmetryGroupSpec``, if any."""
    mats = getattr(group, 'glob_rot_mats', None)
    if mats and len(mats) == group.order:
        return [[list(row) for row in m] for m in mats]
    return None


class FiniteGroupEquivariantWrapper(nn.Module):
    """Exact Reynolds group-averaging equivariant wrapper for ANY finite symmetry group G.

    Given any base policy taking actuator tokens ``(B, H, N_act, d_tok)`` + global history
    ``(B, H, d_glob)``, enforces by construction:
        pi_eq(L_g(o)) == K_g(pi_eq(o))     for every g in G (error = 0.0 up to floating-point rounding)
    Works seamlessly across Z2, Z2xZ2, C3, C4, D4, or any custom permutation-sign group with
    optional full 3D SO(3)/O(3) tensor transformations on ``omega_b``, ``grav_b``, ``cmd``, and
    spatial actuator token coordinates.
    """

    def __init__(
        self,
        base_policy: nn.Module,
        group: SymmetryGroupSpec,
        *,
        glob_signs: list[list[float]] | None = None,
        glob_rot_mats: list[list[list[float]]] | None = None,
        spatial_tok_slice: tuple[int, int] | None = None,
        rotate_cmd: bool = True,
        auto_glob_transforms: bool = False,
        tok_feat_signs: list[list[float]] | None = None,
        saddle_break_tol: float = 0.0,
    ):
        super().__init__()
        self.base_policy = base_policy
        self.group = group
        self.order = group.order
        self.saddle_break_tol = float(saddle_break_tol)
        self.spatial_tok_slice = spatial_tok_slice
        self.rotate_cmd = bool(rotate_cmd)

        if auto_glob_transforms:
            if glob_rot_mats is None:
                glob_rot_mats = default_glob_rot_mats_for_group(group)
            if glob_rot_mats is None and glob_signs is None:
                c = getattr(base_policy, 'cfg', None)
                d_g = int(getattr(c, 'd_glob', 9))
                glob_signs = default_glob_signs_for_group(group, d_glob=d_g)

        act_p = torch.tensor(group.act_perms, dtype=torch.long)
        act_s = torch.tensor(group.act_signs, dtype=torch.float32)
        inv_p_list, inv_s_list = [], []
        for p, s in zip(group.act_perms, group.act_signs):
            ip, isg = _invert_perm_sign(p, s)
            inv_p_list.append(ip)
            inv_s_list.append(isg)
        self.register_buffer('act_perms', act_p)
        self.register_buffer('act_signs', act_s)
        self.register_buffer('act_inv_perms', torch.tensor(inv_p_list, dtype=torch.long))
        self.register_buffer('act_inv_signs', torch.tensor(inv_s_list, dtype=torch.float32))

        if group.est_perms:
            est_ip, est_is = [], []
            for p, s in zip(group.est_perms, group.est_signs):
                ip, isg = _invert_perm_sign(p, s)
                est_ip.append(ip)
                est_is.append(isg)
            self.register_buffer('est_perms', torch.tensor(group.est_perms, dtype=torch.long))
            self.register_buffer('est_signs', torch.tensor(group.est_signs, dtype=torch.float32))
            self.register_buffer('est_inv_perms', torch.tensor(est_ip, dtype=torch.long))
            self.register_buffer('est_inv_signs', torch.tensor(est_is, dtype=torch.float32))
        else:
            self.est_perms = None
            self.est_signs = None
            self.est_inv_perms = None
            self.est_inv_signs = None

        if glob_rot_mats is not None:
            rm = torch.tensor(glob_rot_mats, dtype=torch.float64)
            self.register_buffer('glob_rot_mats', rm)
            self.register_buffer('glob_rot_dets', torch.linalg.det(rm))
        else:
            self.glob_rot_mats = None
            self.glob_rot_dets = None

        if glob_signs is not None:
            self.register_buffer('glob_signs', torch.tensor(glob_signs, dtype=torch.float32))
        else:
            self.glob_signs = None

        if tok_feat_signs is not None:
            self.register_buffer('tok_feat_signs', torch.tensor(tok_feat_signs, dtype=torch.float32))
        else:
            self.tok_feat_signs = None

    @property
    def cfg(self) -> Any:
        return getattr(self.base_policy, 'cfg', None)

    @property
    def log_std(self) -> nn.Parameter:
        return self.base_policy.log_std

    def _transform_sens_6d(self, sens: torch.Tensor, g_idx: int) -> torch.Tensor:
        if self.glob_rot_mats is not None:
            r = self.glob_rot_mats[g_idx].to(dtype=sens.dtype)
            det_r = self.glob_rot_dets[g_idx].to(dtype=sens.dtype)
            out = sens.clone()
            out[..., 0:3] = (sens[..., 0:3] @ r.t()) * det_r
            out[..., 3:6] = sens[..., 3:6] @ r.t()
            return out
        if self.glob_signs is not None:
            n = min(6, self.glob_signs.shape[-1], sens.shape[-1])
            out = sens.clone()
            out[..., :n] = out[..., :n] * self.glob_signs[g_idx, :n].to(dtype=sens.dtype)
            return out
        return sens

    def transform_priv(self, priv: torch.Tensor, g_idx: int) -> torch.Tensor:
        """Transform privileged critic state: polar vel_b[0:3], axial omega_b[3:6], invariant scalars[6:]."""
        if priv.shape[-1] < 6:
            return priv
        if self.glob_rot_mats is not None:
            r = self.glob_rot_mats[g_idx].to(dtype=priv.dtype)
            det_r = self.glob_rot_dets[g_idx].to(dtype=priv.dtype)
            out = priv.clone()
            out[..., 0:3] = priv[..., 0:3] @ r.t()
            out[..., 3:6] = (priv[..., 3:6] @ r.t()) * det_r
            return out
        if self.glob_signs is not None and self.glob_signs.shape[-1] >= 6:
            gs = self.glob_signs[g_idx].to(dtype=priv.dtype)
            out = priv.clone()
            out[..., 0:3] = priv[..., 0:3] * gs[3:6]
            out[..., 3:6] = priv[..., 3:6] * gs[0:3]
            return out
        return priv

    def transform_inputs(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        g_idx: int,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply group element L_g to entity tokens (permuting actuator slots & transforming 3D frames)."""
        perm = self.act_perms[g_idx]
        act_s = self.act_signs[g_idx].to(dtype=tokens.dtype)
        # Permute actuator axis (dim=2 of (B, H, N_act, d_tok)), keeping [0:4] anchored to physical slots
        t_g = tokens.index_select(2, perm).clone()
        if t_g.shape[-1] >= 4 and tokens.shape[-1] >= 4:
            t_g[..., 0:4] = tokens[..., 0:4]
        # Signed action/position features (q, dq, q_err, u_prev at indices 4..7) follow act_s
        if t_g.shape[-1] >= 8:
            t_g[..., 4:8] = t_g[..., 4:8] * act_s[None, None, :, None]
        if self.spatial_tok_slice is not None and self.glob_rot_mats is not None:
            s0, s1 = self.spatial_tok_slice
            if s1 - s0 == 3 and t_g.shape[-1] >= s1:
                r = self.glob_rot_mats[g_idx].to(dtype=t_g.dtype)
                t_g[..., s0:s1] = t_g[..., s0:s1] @ r.t()
        if self.tok_feat_signs is not None:
            fs = self.tok_feat_signs[g_idx].to(dtype=tokens.dtype)
            t_g = t_g * fs[None, None, None, :]

        if self.glob_rot_mats is not None and glob.shape[-1] >= 6:
            r = self.glob_rot_mats[g_idx].to(dtype=glob.dtype)
            det_r = self.glob_rot_dets[g_idx].to(dtype=glob.dtype)
            g_g = glob.clone()
            g_g[..., 0:3] = (glob[..., 0:3] @ r.t()) * det_r
            g_g[..., 3:6] = glob[..., 3:6] @ r.t()
            if self.rotate_cmd and glob.shape[-1] >= 9:
                grp_name = str(getattr(self.group, 'name', ''))
                if 'C3' in grp_name or 'radial_lift' in grp_name:
                    g_g[..., 6:9] = glob[..., 6:9]
                elif grp_name.startswith('Z2'):
                    cmd_scale = torch.stack((r[0, 0], det_r * r[2, 2], torch.ones_like(det_r)))
                    g_g[..., 6:9] = glob[..., 6:9] * cmd_scale[None, None, :]
                else:
                    g_g[..., 6:9] = glob[..., 6:9] @ r.t()
            if glob.shape[-1] > 9:
                n_signed = min(12, glob.shape[-1])
                refl_s = torch.where(det_r < 0, -torch.ones_like(det_r), torch.ones_like(det_r))
                g_g[..., 9:n_signed] = glob[..., 9:n_signed] * refl_s
        elif self.glob_signs is not None:
            gs = self.glob_signs[g_idx].to(dtype=glob.dtype)
            if gs.numel() == glob.shape[-1]:
                g_g = glob * gs[None, None, :]
            else:
                g_g = glob.clone()
                n = min(gs.numel(), glob.shape[-1])
                g_g[..., :n] = glob[..., :n] * gs[:n][None, None, :]
        else:
            g_g = glob

        m_g = active_mask.index_select(1, perm) if active_mask is not None else None
        return t_g, g_g, m_g

    def _orbit_batch(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        t_all, g_all, m_all = [], [], []
        for g_idx in range(self.order):
            tg, gg, mg = self.transform_inputs(tokens, glob, g_idx, active_mask)
            t_all.append(tg)
            g_all.append(gg)
            if mg is not None:
                m_all.append(mg)
        t_cat = torch.cat(t_all, dim=0)
        g_cat = torch.cat(g_all, dim=0)
        m_cat = torch.cat(m_all, dim=0) if active_mask is not None else None
        p_cat = priv.repeat(self.order, 1) if priv is not None else None
        return t_cat, g_cat, m_cat, p_cat

    def update_obs_norm(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> None:
        """Update base normalizer over the full group orbit so running stats stay G-invariant."""
        if not hasattr(self.base_policy, 'update_obs_norm'):
            return
        tok_cur = tokens[:, -1:] if tokens.ndim == 4 else tokens
        glob_cur = glob[:, -1:] if glob.ndim == 3 else glob
        t_cat, g_cat, m_cat, p_cat = self._orbit_batch(tok_cur, glob_cur, active_mask, priv)
        self.base_policy.update_obs_norm(t_cat, g_cat, active_mask=m_cat, priv=p_cat)

    def _saddle_break_mask(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Optional fixed-point saddle-breaking gate for straight-moving commands (off when tol <= 0)."""
        if self.saddle_break_tol <= 0.0 or self.order <= 1 or glob.shape[-1] < 9:
            return None
        cmd = glob[:, -1, 6:9]
        straight_moving = (cmd[:, 2] < 0.5) & (cmd[:, 0].abs() > 1e-3) & (cmd[:, 1].abs() < 1e-3)
        if not bool(straight_moving.any().item()):
            return None
        max_asym = torch.zeros((tokens.shape[0],), device=tokens.device, dtype=tokens.dtype)
        for g_idx in range(1, self.order):
            tg, gg, mg = self.transform_inputs(tokens, glob, g_idx, active_mask)
            if tokens.shape[-1] >= 8:
                # Compare dynamic actuator channels [4:] only; static metadata [0:4] is anchored.
                t_diff = (tokens[..., 4:] - tg[..., 4:]).abs()
            else:
                t_diff = (tokens - tg).abs()
            if active_mask is not None:
                t_diff = t_diff * active_mask[:, None, :, None].to(dtype=tokens.dtype)
            asym_g = torch.maximum(t_diff.amax(dim=(1, 2, 3)), (glob - gg).abs().amax(dim=(1, 2)))
            if active_mask is not None and mg is not None:
                asym_g = torch.maximum(asym_g, (active_mask != mg).any(dim=1).to(dtype=tokens.dtype))
            max_asym = torch.maximum(max_asym, asym_g)
        mask = straight_moving & (max_asym < self.saddle_break_tol)
        return mask if bool(mask.any().item()) else None

    def _reynolds_average_out(
        self,
        B: int,
        N: int,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None,
        raw_loc_cat: torch.Tensor,
        std_cat: torch.Tensor,
        val_cat: torch.Tensor,
        out: TokenizedForwardOut,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TokenizedForwardOut]:
        locs = raw_loc_cat.reshape(self.order, B, N)
        means = out.action_mean.reshape(self.order, B, N)
        stds = std_cat.reshape(self.order, B, N)
        vals = val_cat.reshape(self.order, B)
        ests = out.est_pred.reshape(self.order, B, -1)

        avg_loc = torch.zeros((B, N), device=tokens.device, dtype=raw_loc_cat.dtype)
        avg_mean = torch.zeros((B, N), device=tokens.device, dtype=out.action_mean.dtype)
        avg_std = torch.zeros((B, N), device=tokens.device, dtype=std_cat.dtype)
        avg_est = torch.zeros_like(ests[0])
        for g_idx in range(self.order):
            ip = self.act_inv_perms[g_idx]
            isg_loc = self.act_inv_signs[g_idx].to(dtype=raw_loc_cat.dtype)
            isg_m = self.act_inv_signs[g_idx].to(dtype=out.action_mean.dtype)
            avg_loc = avg_loc + apply_signed_perm(locs[g_idx], ip, isg_loc, dim=-1)
            avg_mean = avg_mean + apply_signed_perm(means[g_idx], ip, isg_m, dim=-1)
            avg_std = avg_std + stds[g_idx].index_select(-1, ip)
            if self.est_inv_perms is not None:
                avg_est = avg_est + apply_signed_perm(
                    ests[g_idx], self.est_inv_perms[g_idx], self.est_inv_signs[g_idx].to(dtype=ests.dtype), dim=-1
                )
            else:
                avg_est = avg_est + ests[g_idx]

        inv_ord = 1.0 / float(self.order)
        avg_loc = avg_loc * inv_ord
        avg_mean = avg_mean * inv_ord
        avg_std = avg_std * inv_ord
        saddle_mask = self._saddle_break_mask(tokens, glob, active_mask)
        if saddle_mask is not None:
            avg_loc = torch.where(saddle_mask[:, None], locs[0], avg_loc)
            avg_mean = torch.where(saddle_mask[:, None], means[0], avg_mean)
        avg_val = vals.mean(dim=0)
        avg_z_mu = out.z_mu.reshape(self.order, B, -1).mean(dim=0)
        avg_z_lv = out.z_logvar.reshape(self.order, B, -1).mean(dim=0)
        avg_z_gate = out.z_gate.reshape(self.order, B, -1).mean(dim=0)
        avg_z_gated = out.z_gated.reshape(self.order, B, -1).mean(dim=0)
        fwd = TokenizedForwardOut(
            action_mean=avg_mean,
            action_std=avg_std,
            est_pred=avg_est * inv_ord,
            z_mu=avg_z_mu,
            z_logvar=avg_z_lv,
            z_gate=avg_z_gate,
            z_gated=avg_z_gated,
        )
        return avg_loc, avg_std, avg_val, fwd

    def raw_actor_critic(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TokenizedForwardOut]:
        B, _, N, _ = tokens.shape
        t_cat, g_cat, m_cat, p_cat = self._orbit_batch(tokens, glob, active_mask, priv)
        raw_loc_cat, std_cat, val_cat, out = self.base_policy.raw_actor_critic(
            t_cat, g_cat, active_mask=m_cat, priv=p_cat
        )
        return self._reynolds_average_out(B, N, tokens, glob, active_mask, raw_loc_cat, std_cat, val_cat, out)

    def forward(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> TokenizedForwardOut:
        """Batched exact Reynolds average across all |G| group elements in a single parallel pass."""
        if hasattr(self.base_policy, 'raw_actor_critic'):
            _, _, _, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=None)
            return fwd
        B, _, N, _ = tokens.shape
        t_cat, g_cat, m_cat, _ = self._orbit_batch(tokens, glob, active_mask, None)
        out = self.base_policy(t_cat, g_cat, m_cat)
        means = out.action_mean.reshape(self.order, B, N)
        stds = out.action_std.reshape(self.order, B, N)
        ests = out.est_pred.reshape(self.order, B, -1)

        avg_mean = torch.zeros((B, N), device=tokens.device, dtype=out.action_mean.dtype)
        avg_std = torch.zeros((B, N), device=tokens.device, dtype=out.action_std.dtype)
        avg_est = torch.zeros_like(ests[0])
        for g_idx in range(self.order):
            ip = self.act_inv_perms[g_idx]
            isg = self.act_inv_signs[g_idx].to(dtype=out.action_mean.dtype)
            avg_mean = avg_mean + apply_signed_perm(means[g_idx], ip, isg, dim=-1)
            avg_std = avg_std + stds[g_idx].index_select(-1, ip)
            if self.est_inv_perms is not None:
                avg_est = avg_est + apply_signed_perm(
                    ests[g_idx], self.est_inv_perms[g_idx], self.est_inv_signs[g_idx].to(dtype=ests.dtype), dim=-1
                )
            else:
                avg_est = avg_est + ests[g_idx]

        inv_ord = 1.0 / float(self.order)
        return TokenizedForwardOut(
            action_mean=avg_mean * inv_ord,
            action_std=avg_std * inv_ord,
            est_pred=avg_est * inv_ord,
            z_mu=out.z_mu.reshape(self.order, B, -1).mean(dim=0),
            z_logvar=out.z_logvar.reshape(self.order, B, -1).mean(dim=0),
            z_gate=out.z_gate.reshape(self.order, B, -1).mean(dim=0),
            z_gated=out.z_gated.reshape(self.order, B, -1).mean(dim=0),
        )

    def evaluate_value(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = tokens.shape[0]
        t_cat, g_cat, m_cat, p_cat = self._orbit_batch(tokens, glob, active_mask, priv)
        vals = self.base_policy.evaluate_value(t_cat, g_cat, active_mask=m_cat, priv=p_cat)
        return vals.reshape(self.order, B).mean(dim=0)

    def sample_actions(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> ActionSampleOut:
        raw_loc, std, value, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=priv)
        if deterministic:
            latent = raw_loc
        else:
            latent = (raw_loc + std * torch.randn_like(raw_loc)).clamp(-5.5, 5.5)
        action = torch.tanh(latent)
        if active_mask is not None:
            m = active_mask.to(dtype=action.dtype)
            latent = latent * m
            action = action * m
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        return ActionSampleOut(
            action=action, latent=latent, log_prob=log_prob, value=value, raw_loc=raw_loc, forward_out=fwd
        )

    def evaluate_actions(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        latent: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> ActionEvalOut:
        raw_loc, std, value, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=priv)
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        entropy = _mean_active_entropy(std, active_mask)
        return ActionEvalOut(
            log_prob=log_prob,
            entropy=entropy,
            value=value,
            raw_loc=raw_loc,
            std=std,
            forward_out=fwd,
        )

    def compute_aux_losses(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        has_transform = (
            self.order > 1
            and (self.glob_rot_mats is not None or self.glob_signs is not None or self.est_perms is not None)
        )
        if not has_transform:
            return self.base_policy.compute_aux_losses(
                tokens, glob, next_glob_sens=next_glob_sens, est_target=est_target, active_mask=active_mask, **kwargs
            )
        prev_action = kwargs.get('prev_action', None)
        acc: dict[str, torch.Tensor] = {}
        inv_ord = 1.0 / float(self.order)
        for g_idx in range(self.order):
            tg, gg, mg = self.transform_inputs(tokens, glob, g_idx, active_mask)
            ng_g = self._transform_sens_6d(next_glob_sens, g_idx)
            if self.est_perms is not None:
                et_g = apply_signed_perm(
                    est_target, self.est_perms[g_idx], self.est_signs[g_idx].to(dtype=est_target.dtype), dim=-1
                )
            else:
                et_g = est_target
            step_kwargs = dict(kwargs)
            if prev_action is not None:
                step_kwargs['prev_action'] = apply_signed_perm(
                    prev_action, self.act_perms[g_idx], self.act_signs[g_idx].to(dtype=prev_action.dtype), dim=-1
                )
            losses_g = self.base_policy.compute_aux_losses(
                tg, gg, next_glob_sens=ng_g, est_target=et_g, active_mask=mg, **step_kwargs
            )
            for k, v in losses_g.items():
                acc[k] = acc[k] + v * inv_ord if k in acc else v * inv_ord
        return acc

    def evaluate_actions_and_aux(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        latent: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        risk_target: torch.Tensor | None = None,
        reward_target: torch.Tensor | None = None,
    ) -> tuple[ActionEvalOut, dict[str, torch.Tensor]]:
        """Evaluate equivariant PPO actions and orbit-averaged auxiliary losses in a single shared encoder pass."""
        B, _, N, _ = tokens.shape
        has_transform = (
            self.order > 1
            and (self.glob_rot_mats is not None or self.glob_signs is not None or self.est_perms is not None)
        )
        if isinstance(self.base_policy, TokenizedHIMDreamWaQ):
            t_cat, g_cat, m_cat, p_cat = self._orbit_batch(tokens, glob, active_mask, priv)
            ctx_cat = self.base_policy._encode_context(t_cat, g_cat, m_cat)
            raw_loc_cat, std_cat, val_cat, out = self.base_policy._actor_critic_from_ctx(
                *ctx_cat[:5], ctx_cat[5], ctx_cat[7], ctx_cat[8], ctx_cat[9], ctx_cat[10],
                active_mask=m_cat, priv=p_cat,
            )
            avg_loc, avg_std, avg_val, fwd = self._reynolds_average_out(
                B, N, tokens, glob, active_mask, raw_loc_cat, std_cat, val_cat, out
            )
            ev = ActionEvalOut(
                log_prob=_tanh_squashed_log_prob(avg_loc, avg_std, latent, active_mask),
                entropy=_mean_active_entropy(avg_std, active_mask),
                value=avg_val,
                raw_loc=avg_loc,
                std=avg_std,
                forward_out=fwd,
            )
            _, _, tok_pool, _, _, est_pred, z_s, z_mu, z_lv, _, _ = ctx_cat
            if not has_transform:
                aux = self.base_policy._aux_from_ctx(
                    tok_pool[:B], est_pred[:B], z_s[:B], z_mu[:B], z_lv[:B],
                    next_glob_sens, est_target, tok_dtype=tokens.dtype,
                )
                return ev, aux
            acc: dict[str, torch.Tensor] = {}
            inv_ord = 1.0 / float(self.order)
            for g_idx in range(self.order):
                s0, s1 = g_idx * B, (g_idx + 1) * B
                ng_g = self._transform_sens_6d(next_glob_sens, g_idx)
                et_g = (
                    apply_signed_perm(
                        est_target, self.est_perms[g_idx], self.est_signs[g_idx].to(dtype=est_target.dtype), dim=-1
                    )
                    if self.est_perms is not None
                    else est_target
                )
                losses_g = self.base_policy._aux_from_ctx(
                    tok_pool[s0:s1], est_pred[s0:s1], z_s[s0:s1], z_mu[s0:s1], z_lv[s0:s1],
                    ng_g, et_g, tok_dtype=tokens.dtype,
                )
                for k, v in losses_g.items():
                    acc[k] = acc[k] + v * inv_ord if k in acc else v * inv_ord
            return ev, acc

        if isinstance(self.base_policy, TokenizedFlexWMActorCritic):
            t_cat, g_cat, m_cat, p_cat = self._orbit_batch(tokens, glob, active_mask, priv)
            state_cat = self.base_policy._encode_state(t_cat, g_cat, m_cat)
            _, h_glob, h_tok, tok_pool, tok_max, morph_desc, h_t, z_q, mu_q, lv_q, mu_p, lv_p, st, est_pred = state_cat
            raw_loc_cat, std_cat, val_cat, out = self.base_policy._actor_critic_from_state(
                h_glob, h_tok, tok_pool, tok_max, morph_desc, mu_q, lv_q, st, est_pred,
                active_mask=m_cat, priv=p_cat,
            )
            avg_loc, avg_std, avg_val, fwd = self._reynolds_average_out(
                B, N, tokens, glob, active_mask, raw_loc_cat, std_cat, val_cat, out
            )
            ev = ActionEvalOut(
                log_prob=_tanh_squashed_log_prob(avg_loc, avg_std, latent, active_mask),
                entropy=_mean_active_entropy(avg_std, active_mask),
                value=avg_val,
                raw_loc=avg_loc,
                std=avg_std,
                forward_out=fwd,
            )
            with torch.no_grad():
                if not has_transform:
                    e_ema, _, _, _, _, _ = self.base_policy._encode_branch(tokens, glob, active_mask, use_ema=True)
                else:
                    e_ema, _, _, _, _, _ = self.base_policy._encode_branch(t_cat, g_cat, m_cat, use_ema=True)
            if not has_transform:
                aux = self.base_policy._aux_from_state(
                    e_ema, z_q[:B], mu_q[:B], lv_q[:B], mu_p[:B], lv_p[:B], st[:B], est_pred[:B],
                    next_glob_sens, est_target, risk_target=risk_target, reward_target=reward_target,
                )
                return ev, aux
            acc = {}
            inv_ord = 1.0 / float(self.order)
            for g_idx in range(self.order):
                s0, s1 = g_idx * B, (g_idx + 1) * B
                ng_g = self._transform_sens_6d(next_glob_sens, g_idx)
                et_g = (
                    apply_signed_perm(
                        est_target, self.est_perms[g_idx], self.est_signs[g_idx].to(dtype=est_target.dtype), dim=-1
                    )
                    if self.est_perms is not None
                    else est_target
                )
                losses_g = self.base_policy._aux_from_state(
                    e_ema[s0:s1], z_q[s0:s1], mu_q[s0:s1], lv_q[s0:s1], mu_p[s0:s1], lv_p[s0:s1],
                    st[s0:s1], est_pred[s0:s1], ng_g, et_g, risk_target=risk_target, reward_target=reward_target,
                )
                for k, v in losses_g.items():
                    acc[k] = acc[k] + v * inv_ord if k in acc else v * inv_ord
            return ev, acc

        ev = self.evaluate_actions(tokens, glob, latent, active_mask=active_mask, priv=priv)
        aux = self.compute_aux_losses(
            tokens,
            glob,
            next_glob_sens=next_glob_sens,
            est_target=est_target,
            active_mask=active_mask,
            risk_target=risk_target,
            reward_target=reward_target,
        )
        return ev, aux


# ---------------------------------------------------------------------------
# FlexWM: Continuous Dreamer-CDP RSSM + Polyak EMA + VICReg + Soft-MoE Policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FlexWMConfig(TokenizedPolicyConfig):
    deter_dim: int = 128
    stoch_dim: int = 32
    num_experts: int = 4
    ema_decay: float = 0.995
    vicreg_inv_w: float = 1.0
    vicreg_var_w: float = 0.5
    vicreg_cov_w: float = 0.04
    imagine_horizon: int = 3
    risk_weight: float = 0.25


def _vicreg_loss(
    pred: torch.Tensor,
    target_ema: torch.Tensor,
    *,
    inv_w: float = 1.0,
    var_w: float = 0.5,
    cov_w: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Variance-Invariance-Covariance Regularization (VICReg) without representation collapse."""
    x = pred.float()
    y = target_ema.detach().float()
    l_inv = F.mse_loss(x, y)
    if x.shape[0] < 2:
        zero = torch.zeros((), device=x.device, dtype=torch.float32)
        return inv_w * l_inv, l_inv, zero, zero
    std_x = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
    l_var = F.relu(1.0 - std_x).mean()
    xc = x - x.mean(dim=0, keepdim=True)
    cov = (xc.t() @ xc) / float(max(x.shape[0] - 1, 1))
    diag = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    off = cov * (1.0 - diag)
    l_cov = (off ** 2).sum() / float(max(cov.shape[0], 1))
    return inv_w * l_inv + var_w * l_var + cov_w * l_cov, l_inv, l_var, l_cov


class TokenizedFlexWMActorCritic(nn.Module):
    """World-model-driven Soft-MoE Actor-Critic with Continuous CDP RSSM + Polyak EMA + VICReg."""

    def __init__(self, cfg: FlexWMConfig | None = None):
        super().__init__()
        self.cfg = cfg or FlexWMConfig()
        c = self.cfg
        self._sens_dim = int(c.next_sens_dim if c.d_glob >= c.next_sens_dim else max(1, c.d_glob - 3))
        self.embed_dim = 2 * c.d_model + c.morph_dim

        self.obs_norm = TokenRunningNorm(
            d_tok=c.d_tok,
            d_glob=c.d_glob,
            d_priv=c.d_priv,
            tok_norm_start=c.tok_norm_start,
            clip=c.norm_clip,
        )
        self.tok_tcn = _EntityMultiScaleTCN(c.d_tok, c.d_model)
        self.glob_tcn = _EntityMultiScaleTCN(c.d_glob, c.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=2 * c.d_model,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.module_attn = nn.TransformerEncoder(enc_layer, num_layers=c.n_attn_layers, enable_nested_tensor=False)

        # Polyak EMA target encoder for collapse-free VICReg self-prediction
        self.ema_tok_tcn = copy.deepcopy(self.tok_tcn)
        self.ema_glob_tcn = copy.deepcopy(self.glob_tcn)
        self.ema_module_attn = copy.deepcopy(self.module_attn)
        for m in (self.ema_tok_tcn, self.ema_glob_tcn, self.ema_module_attn):
            for p in m.parameters():
                p.requires_grad_(False)

        # Permutation-invariant action pooling encoder (handles arbitrary N_act)
        self.act_summary_enc = nn.Sequential(
            nn.Linear(5, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.rssm_gru = nn.GRUCell(c.stoch_dim + c.d_model, c.deter_dim)
        self.rssm_ctx_proj = nn.Sequential(nn.Linear(self.embed_dim, c.deter_dim), nn.LayerNorm(c.deter_dim), nn.Tanh())

        self.prior_net = nn.Sequential(nn.Linear(c.deter_dim, 128), nn.SiLU(), nn.Linear(128, 2 * c.stoch_dim))
        self.post_net = nn.Sequential(
            nn.Linear(c.deter_dim + self.embed_dim, 128), nn.SiLU(), nn.Linear(128, 2 * c.stoch_dim)
        )
        self.z_to_ctx = nn.Linear(c.deter_dim + c.stoch_dim, c.latent_dim)
        self.est_head = nn.Sequential(nn.Linear(c.deter_dim + c.stoch_dim, 64), nn.SiLU(), nn.Linear(64, c.est_dim))
        self.reward_head = nn.Sequential(nn.Linear(c.deter_dim + c.stoch_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.risk_head = nn.Sequential(nn.Linear(c.deter_dim + c.stoch_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.next_embed_head = nn.Sequential(
            nn.Linear(c.deter_dim + c.stoch_dim, 128), nn.SiLU(), nn.Linear(128, self.embed_dim)
        )
        self.next_sens_head = nn.Sequential(
            nn.Linear(c.deter_dim + c.stoch_dim, 64), nn.SiLU(), nn.Linear(64, self._sens_dim)
        )

        # Context-routed Soft-MoE per-actuator actor (permutation-equivariant across N_act!)
        self.moe_router = nn.Sequential(
            nn.Linear(c.deter_dim + c.stoch_dim + c.morph_dim, 64),
            nn.SiLU(),
            nn.Linear(64, max(1, c.num_experts)),
        )
        actor_in = c.d_model + c.est_dim + c.latent_dim + c.morph_dim
        self.actor_experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(actor_in, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1))
                for _ in range(max(1, c.num_experts))
            ]
        )
        for exp in self.actor_experts:
            nn.init.orthogonal_(exp[-1].weight, gain=0.1)
            nn.init.zeros_(exp[-1].bias)
        self.log_std = nn.Parameter(torch.full((1,), float(c.initial_log_std)))

        critic_in_dim = 3 * c.d_model + c.morph_dim + c.est_dim + c.latent_dim + c.d_priv
        self.critic = nn.Sequential(
            nn.Linear(critic_in_dim, c.critic_hidden),
            nn.LayerNorm(c.critic_hidden),
            nn.SiLU(),
            nn.Linear(c.critic_hidden, c.critic_hidden),
            nn.LayerNorm(c.critic_hidden),
            nn.SiLU(),
            nn.Linear(c.critic_hidden, 1),
        )
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    @torch.no_grad()
    def update_ema(self, decay: float | None = None) -> None:
        tau = float(self.cfg.ema_decay if decay is None else decay)
        for onl, tgt in (
            (self.tok_tcn, self.ema_tok_tcn),
            (self.glob_tcn, self.ema_glob_tcn),
            (self.module_attn, self.ema_module_attn),
        ):
            for p_o, p_t in zip(onl.parameters(), tgt.parameters()):
                p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def update_obs_norm(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> None:
        if self.cfg.use_obs_norm:
            self.obs_norm.update(tokens, glob, active_mask=active_mask, priv=priv)

    def _compute_morph_descriptor(
        self,
        tokens: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return TokenizedHIMDreamWaQ._compute_morph_descriptor(self, tokens, active_mask)  # type: ignore[arg-type]

    def _encode_branch(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None,
        *,
        use_ema: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        morph_desc = self._compute_morph_descriptor(tokens, active_mask)
        if self.cfg.use_obs_norm:
            tokens_in = self.obs_norm.normalize_tokens(tokens)
            glob_in = self.obs_norm.normalize_glob(glob)
        else:
            tokens_in, glob_in = tokens, glob
        B, H, N, d_t = tokens_in.shape
        t_enc = self.ema_tok_tcn if use_ema else self.tok_tcn
        g_enc = self.ema_glob_tcn if use_ema else self.glob_tcn
        m_enc = self.ema_module_attn if use_ema else self.module_attn
        tok_emb = t_enc(tokens_in.transpose(1, 2).reshape(B * N, H, d_t)).reshape(B, N, self.cfg.d_model)
        glob_emb = g_enc(glob_in)
        seq = torch.cat((glob_emb[:, None, :], tok_emb), dim=1)
        if active_mask is not None:
            act_b = active_mask.bool()
            pad_mask = torch.cat((torch.zeros((B, 1), device=tokens.device, dtype=torch.bool), ~act_b), dim=1)
            h_all = m_enc(seq, src_key_padding_mask=pad_mask)
            w = act_b.to(dtype=tokens.dtype)[..., None]
            tok_pool = (h_all[:, 1:] * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            neg_inf = torch.full_like(h_all[:, 1:], -1e4)
            has_any = act_b.any(dim=1, keepdim=True)
            tok_max = torch.where(
                has_any,
                torch.where(act_b[..., None], h_all[:, 1:], neg_inf).max(dim=1).values,
                torch.zeros_like(tok_pool),
            )
        else:
            h_all = m_enc(seq)
            tok_pool = h_all[:, 1:].mean(dim=1)
            tok_max = h_all[:, 1:].max(dim=1).values
        h_glob = h_all[:, 0]
        h_tok = h_all[:, 1:]
        e_t = torch.cat((h_glob, tok_pool, morph_desc), dim=-1)
        return e_t, h_glob, h_tok, tok_pool, tok_max, morph_desc

    def _summarize_action(
        self,
        action: torch.Tensor,
        tokens: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N = action.shape
        meta = tokens[:, -1, :, :4] if tokens.shape[-1] >= 4 else torch.zeros((B, N, 4), device=action.device)
        feat = torch.cat((action[..., None].float(), meta.float()), dim=-1)
        emb = self.act_summary_enc(feat)
        if active_mask is not None:
            w = active_mask.to(dtype=emb.dtype)[..., None]
            return (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        return emb.mean(dim=1)

    def _post_from_h(
        self, h: torch.Tensor, e_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        prior_stats = self.prior_net(h)
        mu_p, lv_p = torch.chunk(prior_stats, 2, dim=-1)
        lv_p = lv_p.clamp(-6.0, 2.0)
        post_stats = self.post_net(torch.cat((h, e_t), dim=-1))
        mu_q, lv_q = torch.chunk(post_stats, 2, dim=-1)
        lv_q = lv_q.clamp(-6.0, 2.0)
        z_q = mu_q + torch.exp(0.5 * lv_q) * torch.randn_like(mu_q) if self.training else mu_q
        return z_q, mu_q, lv_q, mu_p, lv_p

    def _est_from_state(self, state: torch.Tensor) -> torch.Tensor:
        raw_e = self.est_head(state)
        if self.cfg.est_dim == 7:
            return torch.stack(
                (
                    raw_e[:, 0],
                    raw_e[:, 1],
                    raw_e[:, 2],
                    torch.sigmoid(raw_e[:, 3]),
                    torch.tanh(raw_e[:, 4]),
                    torch.sigmoid(raw_e[:, 5]),
                    torch.sigmoid(raw_e[:, 6]),
                ),
                dim=-1,
            )
        return raw_e

    def rssm_step_posterior(
        self,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a_emb: torch.Tensor,
        e_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_t = self.rssm_gru(torch.cat((z_prev, a_emb), dim=-1), h_prev)
        z_q, mu_q, lv_q, mu_p, lv_p = self._post_from_h(h_t, e_t)
        return h_t, z_q, mu_q, lv_q, mu_p, lv_p

    def rssm_imagine(
        self,
        h_0: torch.Tensor,
        z_0: torch.Tensor,
        action_emb_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, z = h_0, z_0
        hs, zs, rews, risks, embeds = [], [], [], [], []
        horizon = action_emb_seq.shape[1]
        for t in range(horizon):
            h = self.rssm_gru(torch.cat((z, action_emb_seq[:, t]), dim=-1), h)
            mu_p, lv_p = torch.chunk(self.prior_net(h), 2, dim=-1)
            lv_p = lv_p.clamp(-6.0, 2.0)
            z = mu_p + torch.exp(0.5 * lv_p) * torch.randn_like(mu_p) if self.training else mu_p
            st = torch.cat((h, z), dim=-1)
            hs.append(h)
            zs.append(z)
            rews.append(self.reward_head(st)[..., 0])
            risks.append(torch.sigmoid(self.risk_head(st)[..., 0]))
            embeds.append(self.next_embed_head(st))
        return (
            torch.stack(hs, dim=1),
            torch.stack(zs, dim=1),
            torch.stack(rews, dim=1),
            torch.stack(risks, dim=1),
            torch.stack(embeds, dim=1),
        )

    def _encode_state(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        e_t, h_glob, h_tok, tok_pool, tok_max, morph_desc = self._encode_branch(
            tokens, glob, active_mask, use_ema=False
        )
        h_t = self.rssm_ctx_proj(e_t)
        z_q, mu_q, lv_q, mu_p, lv_p = self._post_from_h(h_t, e_t)
        st = torch.cat((h_t, z_q), dim=-1)
        est_pred = self._est_from_state(st)
        return e_t, h_glob, h_tok, tok_pool, tok_max, morph_desc, h_t, z_q, mu_q, lv_q, mu_p, lv_p, st, est_pred

    def _actor_critic_from_state(
        self,
        h_glob: torch.Tensor,
        h_tok: torch.Tensor,
        tok_pool: torch.Tensor,
        tok_max: torch.Tensor,
        morph_desc: torch.Tensor,
        mu_q: torch.Tensor,
        lv_q: torch.Tensor,
        st: torch.Tensor,
        est_pred: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TokenizedForwardOut]:
        z_ctx = torch.tanh(self.z_to_ctx(st))
        z_mu_c = mu_q[..., :self.cfg.latent_dim]
        z_lv_c = lv_q[..., :self.cfg.latent_dim]
        z_gate = torch.sigmoid(-z_lv_c.detach())

        B, N, _ = h_tok.shape
        tok_ctx = h_tok.detach() if self.cfg.detach_actor_tokens else h_tok
        ctx_exp = torch.cat((est_pred.detach(), z_ctx.detach(), morph_desc), dim=-1)[:, None, :].expand(B, N, -1)
        actor_in = torch.cat((tok_ctx, ctx_exp), dim=-1)

        w_exp = F.softmax(self.moe_router(torch.cat((st.detach(), morph_desc), dim=-1)), dim=-1)  # (B, K)
        expert_outs = torch.stack([exp(actor_in).squeeze(-1) for exp in self.actor_experts], dim=-1)  # (B, N, K)
        raw_loc = (expert_outs * w_exp[:, None, :]).sum(dim=-1).clamp(-5.0, 5.0)
        if active_mask is not None:
            raw_loc = raw_loc * active_mask.to(dtype=raw_loc.dtype)

        std = torch.exp(self.log_std).clamp(self.cfg.min_std, self.cfg.max_std).expand_as(raw_loc)
        action_mean = torch.tanh(raw_loc)
        if active_mask is not None:
            action_mean = action_mean * active_mask.to(dtype=action_mean.dtype)

        value = TokenizedHIMDreamWaQ._critic_from_ctx(  # type: ignore[arg-type]
            self, h_glob, tok_pool, tok_max, morph_desc, est_pred, z_ctx, priv=priv
        )
        fwd = TokenizedForwardOut(
            action_mean=action_mean,
            action_std=std,
            est_pred=est_pred,
            z_mu=z_mu_c,
            z_logvar=z_lv_c,
            z_gate=z_gate,
            z_gated=z_ctx,
        )
        return raw_loc, std, value, fwd

    def raw_actor_critic(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, TokenizedForwardOut]:
        _, h_glob, h_tok, tok_pool, tok_max, morph_desc, _, _, mu_q, lv_q, _, _, st, est_pred = self._encode_state(
            tokens, glob, active_mask
        )
        return self._actor_critic_from_state(
            h_glob, h_tok, tok_pool, tok_max, morph_desc, mu_q, lv_q, st, est_pred,
            active_mask=active_mask, priv=priv,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> TokenizedForwardOut:
        _, _, _, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=None)
        return fwd

    def evaluate_value(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, h_glob, _, tok_pool, tok_max, morph_desc, _, _, _, _, _, _, st, est_pred = self._encode_state(
            tokens, glob, active_mask
        )
        z_ctx = torch.tanh(self.z_to_ctx(st))
        return TokenizedHIMDreamWaQ._critic_from_ctx(  # type: ignore[arg-type]
            self, h_glob, tok_pool, tok_max, morph_desc, est_pred, z_ctx, priv=priv
        )

    def sample_actions(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> ActionSampleOut:
        raw_loc, std, value, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=priv)
        latent = raw_loc if deterministic else (raw_loc + std * torch.randn_like(raw_loc)).clamp(-5.5, 5.5)
        action = torch.tanh(latent)
        if active_mask is not None:
            m = active_mask.to(dtype=action.dtype)
            latent = latent * m
            action = action * m
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        return ActionSampleOut(
            action=action, latent=latent, log_prob=log_prob, value=value, raw_loc=raw_loc, forward_out=fwd
        )

    def evaluate_actions(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        latent: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
    ) -> ActionEvalOut:
        raw_loc, std, value, fwd = self.raw_actor_critic(tokens, glob, active_mask=active_mask, priv=priv)
        log_prob = _tanh_squashed_log_prob(raw_loc, std, latent, active_mask)
        entropy = _mean_active_entropy(std, active_mask)
        return ActionEvalOut(log_prob=log_prob, entropy=entropy, value=value, raw_loc=raw_loc, std=std, forward_out=fwd)

    def _aux_from_state(
        self,
        e_ema: torch.Tensor,
        z_q: torch.Tensor,
        mu_q: torch.Tensor,
        lv_q: torch.Tensor,
        mu_p: torch.Tensor,
        lv_p: torch.Tensor,
        st: torch.Tensor,
        est_pred: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        *,
        risk_target: torch.Tensor | None = None,
        reward_target: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del z_q
        l_est = F.smooth_l1_loss(est_pred.float(), est_target.detach().float(), beta=0.15)
        next_s = next_glob_sens.detach()[..., :self._sens_dim]
        l_rec = F.mse_loss(self.next_sens_head(st).float(), next_s.float())

        # KL balancing between prior p(z|h) and posterior q(z|h, e)
        var_q = lv_q.exp()
        var_p = lv_p.exp()
        def _gauss_kl(mq: torch.Tensor, lq: torch.Tensor, vq: torch.Tensor, mp: torch.Tensor, lp: torch.Tensor, vp: torch.Tensor) -> torch.Tensor:
            return 0.5 * (lp - lq + (vq + (mq - mp).pow(2)) / vp.clamp_min(1e-6) - 1.0).sum(dim=-1).mean()
        l_kl = 0.8 * _gauss_kl(mu_q.detach(), lv_q.detach(), var_q.detach(), mu_p, lv_p, var_p) + 0.2 * _gauss_kl(
            mu_q, lv_q, var_q, mu_p.detach(), lv_p.detach(), var_p.detach()
        )

        # VICReg between predicted embedding and EMA target embedding (zero representation collapse)
        pred_e = self.next_embed_head(st)
        l_vic, l_inv, l_var, l_cov = _vicreg_loss(
            pred_e, e_ema, inv_w=self.cfg.vicreg_inv_w, var_w=self.cfg.vicreg_var_w, cov_w=self.cfg.vicreg_cov_w
        )
        total = l_est + 0.5 * l_rec + self.cfg.beta_kl * l_kl + 0.25 * l_vic
        out: dict[str, torch.Tensor] = {
            'l_est': l_est,
            'l_rec': l_rec,
            'l_kl': l_kl,
            'l_vicreg': l_vic,
            'l_vic_inv': l_inv,
            'l_vic_var': l_var,
            'l_vic_cov': l_cov,
        }
        if risk_target is not None:
            l_risk = F.binary_cross_entropy_with_logits(self.risk_head(st)[..., 0].float(), risk_target.detach().float().clamp(0.0, 1.0))
            out['l_risk'] = l_risk
            total = total + self.cfg.risk_weight * l_risk
        if reward_target is not None:
            l_rew = F.mse_loss(self.reward_head(st)[..., 0].float(), reward_target.detach().float())
            out['l_rew'] = l_rew
            total = total + 0.25 * l_rew
        out['total_aux'] = total
        return out

    def compute_aux_losses(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        *,
        risk_target: torch.Tensor | None = None,
        reward_target: torch.Tensor | None = None,
        **_unused: Any,
    ) -> dict[str, torch.Tensor]:
        """Single-step continuous RSSM posterior + VICReg + EstNet + risk/reward losses."""
        _, _, _, _, _, _, _, z_q, mu_q, lv_q, mu_p, lv_p, st, est_pred = self._encode_state(tokens, glob, active_mask)
        with torch.no_grad():
            e_ema, _, _, _, _, _ = self._encode_branch(tokens, glob, active_mask, use_ema=True)
        return self._aux_from_state(
            e_ema, z_q, mu_q, lv_q, mu_p, lv_p, st, est_pred, next_glob_sens, est_target,
            risk_target=risk_target, reward_target=reward_target,
        )

    def evaluate_actions_and_aux(
        self,
        tokens: torch.Tensor,
        glob: torch.Tensor,
        latent: torch.Tensor,
        next_glob_sens: torch.Tensor,
        est_target: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        priv: torch.Tensor | None = None,
        *,
        risk_target: torch.Tensor | None = None,
        reward_target: torch.Tensor | None = None,
    ) -> tuple[ActionEvalOut, dict[str, torch.Tensor]]:
        """Evaluate FlexWM Soft-MoE PPO actions and RSSM/VICReg auxiliary losses in a single shared encoder pass."""
        _, h_glob, h_tok, tok_pool, tok_max, morph_desc, _, z_q, mu_q, lv_q, mu_p, lv_p, st, est_pred = self._encode_state(
            tokens, glob, active_mask
        )
        raw_loc, std, value, fwd = self._actor_critic_from_state(
            h_glob, h_tok, tok_pool, tok_max, morph_desc, mu_q, lv_q, st, est_pred,
            active_mask=active_mask, priv=priv,
        )
        ev = ActionEvalOut(
            log_prob=_tanh_squashed_log_prob(raw_loc, std, latent, active_mask),
            entropy=_mean_active_entropy(std, active_mask),
            value=value,
            raw_loc=raw_loc,
            std=std,
            forward_out=fwd,
        )
        with torch.no_grad():
            e_ema, _, _, _, _, _ = self._encode_branch(tokens, glob, active_mask, use_ema=True)
        aux = self._aux_from_state(
            e_ema, z_q, mu_q, lv_q, mu_p, lv_p, st, est_pred, next_glob_sens, est_target,
            risk_target=risk_target, reward_target=reward_target,
        )
        return ev, aux

    def compute_sequence_loss(
        self,
        tokens_seq: torch.Tensor,      # (B, T, H, N_act, d_tok)
        glob_seq: torch.Tensor,        # (B, T, H, d_glob)
        actions_seq: torch.Tensor,     # (B, T, N_act)
        rewards_seq: torch.Tensor,     # (B, T)
        risks_seq: torch.Tensor,       # (B, T)
        est_seq: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Unrolled multi-step RSSM world-model sequence loss with EMA target + VICReg + reward/risk heads."""
        B, T = tokens_seq.shape[:2]
        device = tokens_seq.device
        h = torch.zeros((B, self.cfg.deter_dim), device=device, dtype=torch.float32)
        z = torch.zeros((B, self.cfg.stoch_dim), device=device, dtype=torch.float32)

        e_list, ema_list = [], []
        for t in range(T):
            e_t, _, _, _, _, _ = self._encode_branch(tokens_seq[:, t], glob_seq[:, t], active_mask, use_ema=False)
            with torch.no_grad():
                e_m, _, _, _, _, _ = self._encode_branch(tokens_seq[:, t], glob_seq[:, t], active_mask, use_ema=True)
            e_list.append(e_t)
            ema_list.append(e_m)

        l_kl_acc = torch.zeros((), device=device, dtype=torch.float32)
        l_rew_acc = torch.zeros((), device=device, dtype=torch.float32)
        l_risk_acc = torch.zeros((), device=device, dtype=torch.float32)
        l_vic_acc = torch.zeros((), device=device, dtype=torch.float32)
        l_est_acc = torch.zeros((), device=device, dtype=torch.float32)

        for t in range(T):
            a_t = self._summarize_action(actions_seq[:, t], tokens_seq[:, t], active_mask)
            h, z, mu_q, lv_q, mu_p, lv_p = self.rssm_step_posterior(h, z, a_t, e_list[t])
            st = torch.cat((h, z), dim=-1)
            vq, vp = lv_q.exp(), lv_p.exp()
            kl_t = 0.5 * (lv_p - lv_q + (vq + (mu_q - mu_p).pow(2)) / vp.clamp_min(1e-6) - 1.0).sum(dim=-1).mean()
            l_kl_acc = l_kl_acc + kl_t
            l_rew_acc = l_rew_acc + F.mse_loss(self.reward_head(st)[..., 0].float(), rewards_seq[:, t].float())
            l_risk_acc = l_risk_acc + F.binary_cross_entropy_with_logits(
                self.risk_head(st)[..., 0].float(), risks_seq[:, t].float().clamp(0.0, 1.0)
            )
            if est_seq is not None:
                l_est_acc = l_est_acc + F.smooth_l1_loss(self._est_from_state(st).float(), est_seq[:, t].float(), beta=0.15)
            if t + 1 < T:
                pred_next_e = self.next_embed_head(st)
                l_vic_t, _, _, _ = _vicreg_loss(
                    pred_next_e,
                    ema_list[t + 1],
                    inv_w=self.cfg.vicreg_inv_w,
                    var_w=self.cfg.vicreg_var_w,
                    cov_w=self.cfg.vicreg_cov_w,
                )
                l_vic_acc = l_vic_acc + l_vic_t

        inv_t = 1.0 / float(max(T, 1))
        inv_p = 1.0 / float(max(T - 1, 1))
        l_kl = l_kl_acc * inv_t
        l_rew = l_rew_acc * inv_t
        l_risk = l_risk_acc * inv_t
        l_vic = l_vic_acc * inv_p
        l_est = l_est_acc * inv_t
        total = 0.25 * l_vic + 0.5 * l_rew + self.cfg.risk_weight * l_risk + self.cfg.beta_kl * l_kl + l_est
        return {
            'total_wm': total,
            'l_vicreg': l_vic,
            'l_rew': l_rew,
            'l_risk': l_risk,
            'l_kl': l_kl,
            'l_est': l_est,
        }


def build_policy(
    policy_arch: str = 'him_dreamwaq',
    *,
    cfg: TokenizedPolicyConfig | None = None,
    symmetry: SymmetryGroupSpec | None = None,
    glob_signs: list[list[float]] | None = None,
    glob_rot_mats: list[list[list[float]]] | None = None,
    spatial_tok_slice: tuple[int, int] | None = None,
    auto_glob_transforms: bool = True,
    saddle_break_tol: float = 0.0,
) -> nn.Module:
    """Factory creating either ``TokenizedHIMDreamWaQ`` or ``TokenizedFlexWMActorCritic`` optionally equivariant."""
    arch = policy_arch.lower()
    if arch == 'flexwm':
        base: nn.Module = TokenizedFlexWMActorCritic(cfg if isinstance(cfg, FlexWMConfig) else FlexWMConfig(**(vars(cfg) if cfg is not None else {})))
    elif arch == 'him_dreamwaq':
        base = TokenizedHIMDreamWaQ(cfg)
    else:
        raise ValueError(f"Unknown policy_arch '{policy_arch}'; expected 'him_dreamwaq' or 'flexwm'")
    if symmetry is None or symmetry.order <= 1:
        return base
    return FiniteGroupEquivariantWrapper(
        base,
        symmetry,
        glob_signs=glob_signs,
        glob_rot_mats=glob_rot_mats,
        spatial_tok_slice=spatial_tok_slice,
        auto_glob_transforms=auto_glob_transforms,
        saddle_break_tol=saddle_break_tol,
    )
