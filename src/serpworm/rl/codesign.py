"""Differentiable SerpWorm Morphology + Control Co-Design via Multi-Fidelity Trust-Region GPU IFT Adjoints.

Jointly optimizes SerpWorm's 4 physical CAD morphology scales relative to the canonical V9 hardware
specification (``SerpWormMorphologySpec``: 65Mn spring steel ``0.220 mm / 30.00 mm / 101.0 mm``,
asymmetric 10-plate mass profile ``2.7385 kg`` / ``26.8645 N``, eccentric-crank tendons, needle-clutch
ratchet wheels):
  - ``alpha_t`` (strip thickness scale, 65Mn spring steel)
  - ``alpha_b`` (pre-curved arch bow height scale)
  - ``alpha_L`` (segment strip chord length scale)
  - ``alpha_W`` (lateral wheel track width scale)
simultaneously with a closed-loop parametric peristaltic-serpentine CPG + neural residual
control policy directly through ``DiffRomHyperGpu``'s exact reverse-mode IFT adjoint.

Architecture & Fair-Comparison Guarantees:
  1. **Single Source of Truth**: All physical dimensions, asymmetric 10-plate + parabolic arc-length
     steel masses, wheel parallel-axis inertia, 65Mn bending stress, and ``spec_hash`` derive from
     ``SerpWormMorphologySpec.from_hardware(...)`` across FEM, ROM, DiffROM, and MPM.
  2. **Multi-Fidelity Trust-Region Co-Design (``MFTrustRegionCoDesign``)**: Outer trust-region loop
     fitting 7-point 16-element FP64 FEM local ROM directional Jacobians (``dK0_u``, ``dK0_std``,
     ``dcoef_nl``, ``d_sm_ratio``, ``dI_w``), stepping via exact NVRTC directional VJPs inside
     trust-region box ``||Delta alpha||_inf <= delta_k``, and accepting/rejecting via Nocedal-Wright
     ratio ``rho_k`` verified in independent fresh-FEM ROM with real non-smooth deadband & stiction.
  3. **Strictly Fair Baselines on Identical Policy, Unified Objective & Real Hardware Eval**:
       - Baseline 1: Original V9 CAD ``(1, 1, 1, 1)`` + Default Peristaltic Gait
       - Baseline 2: Original V9 CAD ``(1, 1, 1, 1)`` + Control-Only Model-Free PPO (with live
         on-policy ``freq_logit`` gradient!)
       - Baseline 3: Original V9 CAD ``(1, 1, 1, 1)`` + Control-Only True SHAC (``CoDesignShacCritic``
         + EMA target critic + TD(lambda) terminal bootstrap, Xu et al. ICLR 2022)
       - Baseline 4: Original V9 CAD ``(1, 1, 1, 1)`` + Control-Only Diff-BPTT (truncated
         differentiable BPTT without value critic)
       - Baseline 5: Derivative-Free CMA-ES Morphology + CPG Co-Design
  4. **Exact Physical Readouts**: True curved-pipe centerline arc-length progress
     (``eval_pipe_arc_progress_torch``), split ``CoT_total`` / ``CoT_tendon`` / ``CoT_shaft`` via
     exact eccentric-crank lever arm + yaw shaft work, dynamic belly clearance, 65Mn bending stress,
     25 Hz real-hardware-aligned evaluation, independent 610-node FP64 Corotational FEM verification
     (``verify_morphology_in_full_fem``), and independent zero-shot Klár-2016 pure-MPM deep sand
     cross-validation (``SerpWormFullBearingSandTask``, ``ground_contact=False``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from flexgraph.math3d import quat_rotate, quat_to_mat
from serpworm.config import HardwareConfig, SerpWormMorphologySpec
from serpworm.physics.pipe_geometry import (
    eval_pipe_arc_progress_torch,
    make_bend90_pipe,
    make_off_pipe,
    make_scurve_pipe,
)
from serpworm.physics.rom_core import RomCore
from serpworm.physics.rom_diff_gpu import (
    DiffRolloutMetrics,
    DiffRomHyperGpu,
    DiffRomState,
    MfRomTangentPack,
    _quat_to_mat_diff,
    build_morph_initial_state,
    compute_effective_total_mass_diff,
    compute_yaw_angles_diff,
    fit_mf_local_rom_tangents,
)
from serpworm.physics.steel_rom import SteelStripROM, fit_steel_strip_rom, strip_kinematics_torch

__all__ = [
    'MORPH_PARAM_NAMES',
    'CODESIGN_OBS_DIM',
    'MorphologyBounds',
    'MorphologyDesign',
    'MorphologyParam',
    'CoDesignControlPolicy',
    'CoDesignShacCritic',
    'CoDesignConfig',
    'CoDesignIterLog',
    'TrustRegionIterLog',
    'MFTrustRegionConfig',
    'CoDesignResult',
    'SerpWormCoDesignOptimizer',
    'MFTrustRegionCoDesign',
    'build_regime_sim',
    'compute_codesign_obs',
    'evaluate_design_exact_fem',
    'reconstruct_morph_x610',
    'apply_morphology_to_mpm_task',
    'cross_validate_in_mpm_sand',
    'verify_morphology_in_full_fem',
    'run_fixed_morph_ppo_baseline',
    'run_fixed_morph_true_shac_baseline',
    'run_fixed_morph_diff_bptt_baseline',
    'run_cmaes_codesign_baseline',
    'verify_morphology_ift_gradients',
    'save_codesign_checkpoint',
    'load_codesign_checkpoint',
]

MORPH_PARAM_NAMES: tuple[str, ...] = (
    'alpha_t',
    'alpha_b',
    'alpha_L',
    'alpha_W',
)


def _base_v9_hardware(
    terrain: Literal['kelvin', 'hard', 'carpet', 'soft_soil'] = 'soft_soil',
    *,
    smooth_ift: bool = False,
) -> HardwareConfig:
    """Canonical V9 needle-clutch hardware preset (single source of truth across all solvers)."""
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain=terrain)
    hw.strip_node_contact = True
    if smooth_ift:
        hw.servo_deadband_rad = 0.0
        hw.yaw_static_friction_nm = 0.0
    return hw


_CANONICAL_V9_SPEC = SerpWormMorphologySpec.from_hardware(_base_v9_hardware('soft_soil', smooth_ift=False))


class _GradDecayClamp(torch.autograd.Function):
    """Identity forward; backward sanitizes NaN/Inf, scales by ``decay``, and clamps per-env L2 norm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, decay: float, max_norm: float) -> torch.Tensor:
        ctx.decay = float(decay)
        ctx.max_norm = float(max_norm)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor | None):
        if g is None:
            return None, None, None
        gc = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) * ctx.decay
        if ctx.max_norm > 0.0:
            flat = gc.reshape(gc.size(0), -1)
            n = flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sc = (ctx.max_norm / n).clamp_max(1.0)
            gc = (flat * sc).reshape_as(gc)
        return gc, None, None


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


def _differentiable_bending_stress_mpa(
    morph: torch.Tensor,
    *,
    base_t_m: float = _CANONICAL_V9_SPEC.base_strip_thickness_m,
    base_b_m: float = _CANONICAL_V9_SPEC.base_bow_height_m,
    base_L_m: float = _CANONICAL_V9_SPEC.base_strip_chord_m,
    youngs_pa: float = _CANONICAL_V9_SPEC.youngs_modulus_pa,
    poisson: float = _CANONICAL_V9_SPEC.poisson_ratio,
    axial_compression_m: float = 0.036,
) -> torch.Tensor:
    """Differentiable PyTorch mirror of ``SerpWormMorphologySpec.estimate_max_bending_stress_mpa``."""
    t_m = float(base_t_m) * morph[:, 0]
    b0 = float(base_b_m) * morph[:, 1]
    L0 = float(base_L_m) * morph[:, 2]
    Lc = (L0 - float(axial_compression_m)).clamp_min(0.035)
    b_c = torch.sqrt((b0 * b0 + (3.0 / 16.0) * (L0 * L0 - Lc * Lc).clamp_min(0.0)).clamp_min(1e-10))
    dk = ((8.0 * b_c) / (Lc * Lc) - (8.0 * b0) / (L0 * L0)).abs()
    e_eff = float(youngs_pa) / max(1.0 - float(poisson) ** 2, 1e-6)
    return 0.5 * e_eff * t_m * dk * 1e-6


def _crank_lever_torch(
    sv_rad: torch.Tensor,
    *,
    horn_r: float,
    guide_d: float,
    crank_mode: bool,
) -> torch.Tensor:
    """Exact eccentric-crank moment arm ``r_eff(sv)`` (m) matching ``rom_physics.cu``."""
    ch = torch.sqrt((guide_d * guide_d + horn_r * horn_r - 2.0 * guide_d * horn_r * torch.cos(sv_rad)).clamp_min(1e-12))
    raw = horn_r * guide_d * torch.sin(sv_rad).abs() / ch
    if crank_mode:
        return raw.clamp_max(horn_r)
    alpha_wrap = math.acos(min(horn_r / max(guide_d, 1e-7), 1.0))
    return torch.where(sv_rad <= alpha_wrap, raw, torch.full_like(raw, horn_r))


# ---------------------------------------------------------------------------
# 1. Morphology Bounds, Design Container & Smooth Bounded Parameterization
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MorphologyBounds:
    """Manufacturable physical bounds for SerpWorm's 4 morphology scale factors (V9 baseline)."""

    alpha_t: tuple[float, float] = (0.65, 1.45)  # 65Mn steel 0.143 - 0.319 mm (V9 base 0.220 mm)
    alpha_b: tuple[float, float] = (0.65, 1.35)  # arch bow 19.5 - 40.5 mm (V9 base 30.0 mm)
    alpha_L: tuple[float, float] = (0.78, 1.30)  # strip chord 78.8 - 131.3 mm (V9 base 101.0 mm)
    alpha_W: tuple[float, float] = (0.75, 1.35)  # wheel track 92.6 - 166.8 mm (V9 base 123.52 mm)

    def low_tensor(self, device: torch.device | str = 'cpu') -> torch.Tensor:
        return torch.tensor(
            [self.alpha_t[0], self.alpha_b[0], self.alpha_L[0], self.alpha_W[0]],
            device=device, dtype=torch.float32,
        )

    def high_tensor(self, device: torch.device | str = 'cpu') -> torch.Tensor:
        return torch.tensor(
            [self.alpha_t[1], self.alpha_b[1], self.alpha_L[1], self.alpha_W[1]],
            device=device, dtype=torch.float32,
        )

    def intersect_trust_region(self, center: 'MorphologyDesign', radius: float) -> 'MorphologyBounds':
        """Intersect global manufacturable bounds with L_inf trust-region box around ``center``."""
        r = max(1e-4, float(radius))
        return MorphologyBounds(
            alpha_t=(max(self.alpha_t[0], center.alpha_t - r), min(self.alpha_t[1], center.alpha_t + r)),
            alpha_b=(max(self.alpha_b[0], center.alpha_b - r), min(self.alpha_b[1], center.alpha_b + r)),
            alpha_L=(max(self.alpha_L[0], center.alpha_L - r), min(self.alpha_L[1], center.alpha_L + r)),
            alpha_W=(max(self.alpha_W[0], center.alpha_W - r), min(self.alpha_W[1], center.alpha_W + r)),
        )

    def as_dict(self) -> dict[str, list[float]]:
        return {
            'alpha_t': list(self.alpha_t),
            'alpha_b': list(self.alpha_b),
            'alpha_L': list(self.alpha_L),
            'alpha_W': list(self.alpha_W),
        }


@dataclass(frozen=True)
class MorphologyDesign:
    """Concrete 4-parameter SerpWorm morphology specification backed by ``SerpWormMorphologySpec``."""

    alpha_t: float = 1.0  # strip thickness scale
    alpha_b: float = 1.0  # arch bow height scale
    alpha_L: float = 1.0  # segment strip chord length scale
    alpha_W: float = 1.0  # wheel track lateral scale

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (float(self.alpha_t), float(self.alpha_b), float(self.alpha_L), float(self.alpha_W))

    def as_list(self) -> list[float]:
        return [float(self.alpha_t), float(self.alpha_b), float(self.alpha_L), float(self.alpha_W)]

    def as_dict(self) -> dict[str, float]:
        return {
            'alpha_t': float(self.alpha_t),
            'alpha_b': float(self.alpha_b),
            'alpha_L': float(self.alpha_L),
            'alpha_W': float(self.alpha_W),
        }

    def to_tensor(self, device: torch.device | str = 'cuda', batch: int | None = None) -> torch.Tensor:
        t = torch.tensor(self.as_list(), device=device, dtype=torch.float32)
        if batch is not None:
            return t[None, :].expand(int(batch), 4).contiguous()
        return t

    def to_spec(
        self,
        *,
        terrain: Literal['kelvin', 'hard', 'carpet', 'soft_soil'] = 'soft_soil',
        smooth_ift: bool = False,
    ) -> SerpWormMorphologySpec:
        """Build canonical single-source-of-truth ``SerpWormMorphologySpec``."""
        hw = _base_v9_hardware(terrain=terrain, smooth_ift=smooth_ift)
        return SerpWormMorphologySpec.from_hardware(
            hw,
            alpha_t=float(self.alpha_t),
            alpha_b=float(self.alpha_b),
            alpha_L=float(self.alpha_L),
            alpha_W=float(self.alpha_W),
        )

    def to_hardware_config(
        self,
        *,
        terrain: Literal['kelvin', 'hard', 'carpet', 'soft_soil'] = 'soft_soil',
        smooth_ift: bool = False,
    ) -> HardwareConfig:
        """Build exact ``HardwareConfig`` for FEM, ROM, DiffROM, and MPM solvers."""
        return self.to_spec(terrain=terrain, smooth_ift=smooth_ift).to_hardware_config()

    @property
    def k_arch(self) -> float:
        """Legacy shallow-arch compliance reference scalar ``1 / (0.35 + 0.65 * alpha_b^2)``."""
        return 1.0 / (0.35 + 0.65 * float(self.alpha_b) ** 2)

    @property
    def effective_stiffness_scale(self) -> float:
        """Analytical scaling heuristic reference (MF-TR uses exact 16-element FEM Jacobians)."""
        return (float(self.alpha_t) ** 3) * self.k_arch / (float(self.alpha_L) ** 3)

    @property
    def total_mass_kg(self) -> float:
        """Exact V9 10-plate asymmetric core + 40-strip parabolic arc-length steel mass (kg)."""
        return self.to_spec().total_mass_kg

    @property
    def total_weight_n(self) -> float:
        return self.total_mass_kg * 9.81

    @property
    def peak_bending_stress_mpa(self) -> float:
        return self.to_spec().estimate_max_bending_stress_mpa(0.036)

    @property
    def spec_hash(self) -> str:
        return self.to_spec().spec_hash

    def physical_dims_mm(self) -> dict[str, Any]:
        dims = self.to_spec().physical_dims_mm()
        dims['effective_stiffness_ratio'] = round(self.effective_stiffness_scale, 4)
        return dims

    @classmethod
    def from_tensor(cls, t: torch.Tensor) -> 'MorphologyDesign':
        v = t.detach().reshape(-1).cpu().tolist()
        return cls(alpha_t=float(v[0]), alpha_b=float(v[1]), alpha_L=float(v[2]), alpha_W=float(v[3]))


class MorphologyParam(nn.Module):
    """Smooth sigmoid-bounded differentiable module for ``(alpha_t, alpha_b, alpha_L, alpha_W)``."""

    def __init__(
        self,
        init: MorphologyDesign | None = None,
        bounds: MorphologyBounds | None = None,
        *,
        frozen: bool = False,
    ) -> None:
        super().__init__()
        self.bounds = bounds if bounds is not None else MorphologyBounds()
        self.frozen = bool(frozen)
        init_d = init if init is not None else MorphologyDesign()

        lo = self.bounds.low_tensor('cpu')
        hi = self.bounds.high_tensor('cpu')
        self.register_buffer('lo', lo)
        self.register_buffer('hi', hi)

        x0 = torch.tensor(init_d.as_list(), dtype=torch.float32)
        u0 = ((x0 - lo) / (hi - lo).clamp_min(1e-6)).clamp(1e-4, 1.0 - 1e-4)
        z0 = torch.log(u0 / (1.0 - u0))
        self.logits = nn.Parameter(z0, requires_grad=not self.frozen)

    def forward(self, batch: int | None = None) -> torch.Tensor:
        alpha = self.lo + (self.hi - self.lo) * torch.sigmoid(self.logits)
        if batch is not None:
            return alpha[None, :].expand(int(batch), 4)
        return alpha

    def design(self) -> MorphologyDesign:
        with torch.no_grad():
            return MorphologyDesign.from_tensor(self.forward())

    def set_design(self, d: MorphologyDesign) -> None:
        with torch.no_grad():
            x = torch.tensor(d.as_list(), device=self.lo.device, dtype=torch.float32)
            u = ((x - self.lo) / (self.hi - self.lo).clamp_min(1e-6)).clamp(1e-4, 1.0 - 1e-4)
            self.logits.copy_(torch.log(u / (1.0 - u)))

    def set_bounds(self, new_bounds: MorphologyBounds, preserve_design: MorphologyDesign | None = None) -> None:
        """Dynamically update trust-region box bounds while preserving current design point."""
        d_cur = self.design() if preserve_design is None else preserve_design
        self.bounds = new_bounds
        with torch.no_grad():
            self.lo.copy_(new_bounds.low_tensor(self.lo.device))
            self.hi.copy_(new_bounds.high_tensor(self.hi.device))
        self.set_design(d_cur)


# ---------------------------------------------------------------------------
# 2. Differentiable Hybrid CPG + Closed-Loop Neural Residual Policy & SHAC Critic
# ---------------------------------------------------------------------------
CODESIGN_OBS_DIM = 49


def _quat_up_z_diff(q: torch.Tensor) -> torch.Tensor:
    """Fast exact differentiable R[..., 2, 2] for quaternion (x, y, z, w) without allocating full 3x3 matrix."""
    n2 = (q * q).sum(dim=-1).clamp_min(1e-12)
    return 1.0 - 2.0 * (q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1]) / n2


def compute_codesign_obs(
    state: DiffRomState,
    phase_rad: torch.Tensor,
    *,
    servo_neutral: float,
    servo_half_span: float,
    yaw_limit: float,
    l_rest_eff: torch.Tensor | float,
) -> torch.Tensor:
    """Build differentiable ``[B, 49]`` proprioceptive + phase observation directly from ``DiffRomState``."""
    sv_norm = (state.servo - float(servo_neutral)) / max(float(servo_half_span), 1e-3)
    yaw_q = compute_yaw_angles_diff(state.x) / max(float(yaw_limit), 1e-3)

    v_com = state.v[:, :, :3].mean(dim=1) * 5.0
    w_com = state.v[:, :, 3:].mean(dim=1)

    p_even = state.x[:, 0::2, :3]
    p_odd = state.x[:, 1::2, :3]
    l_ref = l_rest_eff[:, None] if isinstance(l_rest_eff, torch.Tensor) and l_rest_eff.ndim == 1 else l_rest_eff
    seg_len = (torch.linalg.vector_norm(p_odd - p_even, dim=-1) - l_ref) / 0.03

    rel_z = (state.x[:, :, 2] - 0.132) / 0.04
    upright = _quat_up_z_diff(state.x[:, :, 3:])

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


class CoDesignControlPolicy(nn.Module):
    """Differentiable parametric harmonic/phase CPG + closed-loop LayerNorm-ELU neural residual policy.

    Shared identically across Default CAD, PPO, True SHAC, Diff-BPTT, CMA-ES, and MF-TR Co-Design.
    """

    def __init__(
        self,
        obs_dim: int = CODESIGN_OBS_DIM,
        hidden_dim: int = 64,
        *,
        init_freq_hz: float = 1.45,
        freq_bounds: tuple[float, float] = (0.65, 2.50),
        init_amp_norm: float = 0.78,
        init_phase_step_deg: float = 72.0,
        residual_scale: float = 0.35,
        allow_yaw_wave: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.freq_lo = float(freq_bounds[0])
        self.freq_hi = float(freq_bounds[1])
        self.residual_scale = float(residual_scale)
        self.allow_yaw_wave = bool(allow_yaw_wave)

        u_f = max(1e-4, min(1.0 - 1e-4, (float(init_freq_hz) - self.freq_lo) / max(self.freq_hi - self.freq_lo, 1e-4)))
        self.freq_logit = nn.Parameter(torch.tensor(math.log(u_f / (1.0 - u_f)), dtype=torch.float32))

        a0 = max(1e-3, min(0.95, float(init_amp_norm)))
        self.seg_amp_logit = nn.Parameter(torch.full((5,), math.log(a0 / (1.0 - a0)), dtype=torch.float32))
        self.seg_amp2 = nn.Parameter(torch.zeros(5, dtype=torch.float32))
        self.seg_bias = nn.Parameter(torch.zeros(5, dtype=torch.float32))
        self.seg_lr_diff = nn.Parameter(torch.zeros(5, dtype=torch.float32))
        ph_init = torch.tensor([s * math.radians(init_phase_step_deg) for s in range(5)], dtype=torch.float32)
        self.seg_phase = nn.Parameter(ph_init)
        self.seg_phase2 = nn.Parameter(2.0 * ph_init)

        self.yaw_amp = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.yaw_phase = nn.Parameter(torch.tensor([j * math.radians(90.0) for j in range(4)], dtype=torch.float32))
        self.yaw_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))

        self.residual_net = nn.Sequential(
            nn.Linear(self.obs_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), 14),
        )
        nn.init.orthogonal_(self.residual_net[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.residual_net[0].bias)
        nn.init.orthogonal_(self.residual_net[3].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.residual_net[3].bias)
        nn.init.zeros_(self.residual_net[-1].weight)
        nn.init.zeros_(self.residual_net[-1].bias)

    def param_groups(self, policy_lr: float, *, residual_lr_scale: float = 0.20) -> list[dict[str, Any]]:
        """Split CPG oscillator scalars from 64-wide MLP residual weights so MLP never overshoots."""
        res_ids = {id(p) for p in self.residual_net.parameters()}
        cpg_params = [p for p in self.parameters() if id(p) not in res_ids]
        res_params = list(self.residual_net.parameters())
        return [
            {'params': cpg_params, 'lr': float(policy_lr)},
            {'params': res_params, 'lr': float(policy_lr) * float(residual_lr_scale)},
        ]

    @property
    def gait_freq_hz(self) -> torch.Tensor:
        return self.freq_lo + (self.freq_hi - self.freq_lo) * torch.sigmoid(self.freq_logit)

    def freq_from_logit(self, logit: torch.Tensor) -> torch.Tensor:
        return self.freq_lo + (self.freq_hi - self.freq_lo) * torch.sigmoid(logit)

    def forward(
        self,
        obs: torch.Tensor,
        phase_rad: torch.Tensor,
        *,
        ramp: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ph = phase_rad[:, None]  # [B, 1]
        amp1 = torch.sigmoid(self.seg_amp_logit)[None, :]
        amp2 = 0.35 * torch.tanh(self.seg_amp2)[None, :]
        bias = 0.35 * torch.tanh(self.seg_bias)[None, :]
        lr_d = 0.25 * torch.tanh(self.seg_lr_diff)[None, :]

        wave_seg = bias + ramp * (
            amp1 * torch.sin(ph + self.seg_phase[None, :])
            + amp2 * torch.sin(2.0 * ph + self.seg_phase2[None, :])
        )
        sv_l = wave_seg + lr_d
        sv_r = wave_seg - lr_d
        sv_cpg = torch.stack((sv_l, sv_r), dim=-1).reshape(-1, 10)

        if self.allow_yaw_wave:
            yw_cpg = (
                0.35 * torch.tanh(self.yaw_bias)[None, :]
                + ramp * 0.65 * torch.tanh(self.yaw_amp)[None, :] * torch.sin(ph + self.yaw_phase[None, :])
            )
        else:
            yw_cpg = torch.zeros((obs.size(0), 4), device=obs.device, dtype=obs.dtype)

        base_raw = torch.cat((sv_cpg, yw_cpg), dim=-1)
        res = self.residual_scale * torch.tanh(self.residual_net(obs))
        if not self.allow_yaw_wave:
            res = torch.cat((res[:, :10], torch.zeros_like(res[:, 10:])), dim=-1)
        raw = base_raw + ramp * res
        return torch.tanh(raw), raw


class CoDesignShacCritic(nn.Module):
    """Differentiable Value Critic ``V(obs)`` for true Short-Horizon Actor-Critic (SHAC, ICLR 2022)."""

    def __init__(self, obs_dim: int = CODESIGN_OBS_DIM, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(obs_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.ELU(),
            nn.Linear(int(hidden_dim), 1),
        )
        nn.init.orthogonal_(self.net[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.net[0].bias)
        nn.init.orthogonal_(self.net[3].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.net[3].bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


# ---------------------------------------------------------------------------
# 3. Track-1 Differentiable Rollout Helpers
# ---------------------------------------------------------------------------
def build_morph_state0_diff(
    sim: DiffRomHyperGpu,
    morph: torch.Tensor,
    *,
    settle_steps: int = 0,
    diff_params: torch.Tensor | None = None,
) -> DiffRomState:
    """Build differentiable initial ``DiffRomState`` whose plate X positions scale with ``alpha_L``."""
    B = sim.batch
    dev = sim.device
    m_b = morph[None, :].expand(B, 4) if morph.ndim == 1 else morph
    state = build_morph_initial_state(sim, m_b)
    if settle_steps > 0:
        sv_neut = float(sim.hardware.servo_neutral_rad)
        dp = assemble_diff_params_10(sim, m_b, base_params=diff_params)
        drop_n = min(40, int(settle_steps) // 3)
        if drop_n > 0:
            sv_zero = torch.zeros((B, 1, 10), device=dev, dtype=torch.float32)
            yw_zero = torch.zeros((B, 1, 4), device=dev, dtype=torch.float32)
            _, _, _, state, _ = rollout_with_aux(sim, state, sv_zero, yw_zero, dp, substeps_per_step=drop_n)
        rem = int(settle_steps) - drop_n
        if rem > 0:
            sv_cmd = torch.full((B, 1, 10), sv_neut, device=dev, dtype=torch.float32)
            yw_zero = torch.zeros((B, 1, 4), device=dev, dtype=torch.float32)
            _, _, _, state, _ = rollout_with_aux(sim, state, sv_cmd, yw_zero, dp, substeps_per_step=rem)
    return state


def assemble_diff_params_10(
    sim: DiffRomHyperGpu,
    morph: torch.Tensor,
    *,
    base_params: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble ``[B, 10]`` differentiable params ``[wheel_mu..yaw_kd, alpha_t, alpha_b, alpha_L, alpha_W]``."""
    B = sim.batch
    m_b = morph[None, :].expand(B, 4) if morph.ndim == 1 else morph
    if base_params is None:
        base = sim.default_diff_params(requires_grad=False, include_morph=False)
    else:
        base = base_params[None, :].expand(B, base_params.shape[-1]) if base_params.ndim == 1 else base_params
    return sim.pack_diff_params(base[:, :6], morph_params=m_b)


def rollout_with_aux(
    sim: DiffRomHyperGpu,
    state0: DiffRomState,
    servo_des: torch.Tensor,
    yaw_des: torch.Tensor,
    diff_params_10: torch.Tensor,
    *,
    substeps_per_step: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, DiffRomState, dict[str, torch.Tensor]]:
    """Run differentiable ``DiffRomHyperGpu.rollout_diff(..., return_metrics=True)`` with exact work & wall energy."""
    x_tr, v_tr, sv_tr, final_state, metrics = sim.rollout_diff(
        state0,
        servo_des,
        yaw_des,
        diff_params_10,
        substeps_per_step=int(substeps_per_step),
        return_metrics=True,
    )
    assert isinstance(metrics, DiffRolloutMetrics)
    aux: dict[str, torch.Tensor] = {
        'tendon_work': metrics.work,
        'wall_energy': metrics.wall_energy,
        'wall_penalty': metrics.wall_energy,
        'total_mass_kg': metrics.total_mass_kg,
        'forward_dist_m': metrics.forward_dist_m,
        'cot_step': metrics.cot,
    }
    return x_tr, v_tr, sv_tr, final_state, aux


# ---------------------------------------------------------------------------
# 4. Multi-Regime Simulation Factory (`open_flat`, `curved_pipe`, `soft_sand`)
# ---------------------------------------------------------------------------
RegimeName = Literal['open_flat', 'curved_pipe', 'soft_sand', 'all_terrain']


def build_regime_sim(
    regime: Literal['open_flat', 'curved_pipe', 'soft_sand'],
    *,
    batch: int = 8,
    dt: float = 0.001,
    device: str | torch.device = 'cuda',
    hardware: HardwareConfig | None = None,
    rom: SteelStripROM | None = None,
    smooth_ift: bool = True,
    crank_work_mode: bool = True,
) -> DiffRomHyperGpu:
    """Construct a GPU-batched ``DiffRomHyperGpu`` configured for the requested physical regime."""
    terrain: Literal['hard', 'soft_soil'] = 'soft_soil' if regime == 'soft_sand' else 'hard'
    if hardware is not None:
        hw = replace(hardware)
        hw.strip_node_contact = True
        if smooth_ift:
            hw.servo_deadband_rad = 0.0
            hw.yaw_static_friction_nm = 0.0
    else:
        hw = _base_v9_hardware(terrain=terrain, smooth_ift=smooth_ift)

    sim = DiffRomHyperGpu(
        batch=int(batch),
        dt=float(dt),
        device=device,
        hardware=hw,
        ground_contact=True,
        rom=rom,
        strip_node_contact=True,
    )
    if crank_work_mode:
        sim.set_crank_work_mode(True)

    if regime == 'curved_pipe':
        cfgs: list[list[float]] = []
        for i in range(int(batch)):
            sgn = +1.0 if (i % 2 == 0) else -1.0
            if (i // 2) % 2 == 0:
                cfgs.append(make_bend90_pipe(
                    x_entry=0.12,
                    x_bend=-0.52,
                    R_bend=0.46,
                    r_in=0.110,
                    bend_sgn=sgn,
                    L_exit=1.15,
                    y0=0.0,
                    z_center=0.112,
                    k_wall=2600.0,
                ))
            else:
                cfgs.append(make_scurve_pipe(
                    x_entry=0.12,
                    x_bend=-0.48,
                    R_bend=0.48,
                    bend_angle_deg=58.0,
                    r_in=0.112,
                    bend_sgn=sgn,
                    L_exit=1.05,
                    y0=0.0,
                    z_center=0.112,
                    k_wall=2600.0,
                ))
        sim.pipe_cfg.copy_(torch.tensor(cfgs, device=sim.device, dtype=torch.float32))
        sim.mark_params_dirty()
    else:
        sim.pipe_cfg.copy_(torch.tensor(make_off_pipe(), device=sim.device, dtype=torch.float32)[None, :].repeat(int(batch), 1))
        if regime == 'soft_sand':
            # Realistic cross-slope + subtle dune undulation so wheel track (alpha_W) experiences
            # genuine granular roll-stability and bearing-width demand rather than flat-plane shrinkage.
            g_rows = []
            for i in range(int(batch)):
                sy = +0.030 if (i % 2 == 0) else -0.030
                amp = 0.0018 if (i >= 2) else 0.0010
                g_rows.append([0.0, sy, amp, 8.0, 7.0])
            sim.ground_geom.copy_(torch.tensor(g_rows, device=sim.device, dtype=torch.float32))
        sim.mark_params_dirty()

    return sim


# ---------------------------------------------------------------------------
# 5. Co-Design Configuration, Logging & Unified Objective
# ---------------------------------------------------------------------------
@dataclass
class CoDesignConfig:
    """Hyperparameters & unified physical objective weights for Morphology + Control Co-Design."""

    regime: RegimeName = 'all_terrain'
    batch_per_regime: int = 4
    dt: float = 0.001
    substeps_per_step: int = 20          # 20 ms control tick (50 Hz); use 40 for 25 Hz HW check
    horizon_steps: int = 45              # 0.9 s differentiable IFT horizon per gradient step
    eval_steps: int = 100                # 2.0 s full deterministic evaluation rollout
    settle_steps: int = 80               # 0.08 s smooth initial settle
    iterations: int = 36

    # Optimization
    morph_lr: float = 0.075
    policy_lr: float = 0.04
    grad_decay: float = 0.96
    state_grad_max_norm: float = 60.0
    action_grad_max_norm: float = 20.0
    max_grad_norm: float = 5.0
    hidden_dim: int = 64

    # Real-hardware serial bus timing (for 25 Hz / 115200 bps UART delay & jitter co-design)
    obs_delay_ticks: int = 0             # 1 = exact 1-tick sensor/command transport latency (40 ms @ 25 Hz)
    jitter_substeps: int = 0             # deterministic +-jitter_substeps ms tick timing jitter (e.g. +-4 ms)

    # Unified physical objective (shared across ALL baselines & Co-Design)
    w_speed: float = 24.0
    w_cot: float = 0.16
    w_wall: float = 0.14
    w_roll: float = 8.0
    w_lat: float = 0.50
    w_act: float = 0.015

    # Physical manufacturability & safety constraints (65Mn stress + belly clearance)
    stress_allow_mpa: float = 1650.0     # V9 base=1516 MPa (parabolic upper bound -> ~1140 MPa real elastica)
    w_stress: float = 2e-4               # quadratic penalty above stress_allow_mpa
    min_belly_clearance_m: float = 0.025 # 25 mm minimum belly ground clearance
    w_belly: float = 500.0               # quadratic penalty below min_belly_clearance_m

    use_crank_work: bool = True
    eval_real_hardware_nonsmooth: bool = True
    freeze_morphology: bool = False
    bounds: MorphologyBounds = field(default_factory=MorphologyBounds)
    seed: int = 42
    device: str = 'cuda'


@dataclass
class CoDesignIterLog:
    iteration: int
    loss: float
    speed_mm_s: float
    cot: float
    wall_penalty: float
    roll_deg: float
    alpha_t: float
    alpha_b: float
    alpha_L: float
    alpha_W: float
    gait_freq_hz: float
    morph_grad_norm: float
    policy_grad_norm: float
    elapsed_s: float
    sim_steps: int = 0
    cot_tendon: float = 0.0
    cot_shaft: float = 0.0


@dataclass
class TrustRegionIterLog:
    """Outer Multi-Fidelity Trust-Region verification log entry."""

    outer_iter: int
    alpha0: list[float]
    alpha_cand: list[float]
    loss_low_before: float
    loss_low_after: float
    loss_high_before: float
    loss_high_after: float
    pred_drop_low: float
    true_drop_high: float
    rho: float
    accepted: bool
    tr_radius_before: float
    tr_radius_after: float
    fem_fit_s: float
    stress_mpa: float
    min_belly_clearance_mm: float
    spec_hash_cand: str


@dataclass
class MFTrustRegionConfig:
    """Outer trust-region settings for Multi-Fidelity FEM-verified Co-Design."""

    outer_iters: int = 4
    inner_iters: int = 9
    init_tr_radius: float = 0.14
    min_tr_radius: float = 0.025
    max_tr_radius: float = 0.26
    fem_fd_delta: tuple[float, float, float] = (0.04, 0.04, 0.04)
    rho_accept: float = 0.20
    rho_expand: float = 0.75
    r_plate_min_m: float = 0.074
    use_cache: bool = True


@dataclass
class CoDesignResult:
    regime: str
    freeze_morphology: bool
    initial_design: MorphologyDesign
    final_design: MorphologyDesign
    best_design: MorphologyDesign
    initial_metrics: dict[str, float]
    final_metrics: dict[str, float]
    best_metrics: dict[str, float]
    history: list[CoDesignIterLog]
    elapsed_s: float
    policy_state: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    checkpoint_designs: dict[int, MorphologyDesign] = field(default_factory=dict)
    method: str = 'diff_bptt'
    tr_history: list[TrustRegionIterLog] = field(default_factory=list)
    total_sim_steps: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            'method': self.method,
            'regime': self.regime,
            'freeze_morphology': self.freeze_morphology,
            'initial_design': self.initial_design.as_dict(),
            'final_design': self.final_design.as_dict(),
            'best_design': self.best_design.as_dict(),
            'best_physical_dims_mm': self.best_design.physical_dims_mm(),
            'spec_hash': self.best_design.spec_hash,
            'initial_metrics': dict(self.initial_metrics),
            'final_metrics': dict(self.final_metrics),
            'best_metrics': dict(self.best_metrics),
            'elapsed_s': round(float(self.elapsed_s), 3),
            'total_sim_steps': int(self.total_sim_steps),
            'history': [asdict(h) for h in self.history],
            'tr_history': [asdict(t) for t in self.tr_history],
            'checkpoint_designs': {str(k): v.as_dict() for k, v in self.checkpoint_designs.items()},
        }


def _regime_weights(cfg: CoDesignConfig, regime_name: str) -> tuple[float, float, float]:
    is_pipe = (regime_name == 'curved_pipe')
    w_wall_eff = cfg.w_wall * (2.2 if is_pipe else 0.4)
    w_roll_eff = cfg.w_roll * (2.2 if regime_name == 'soft_sand' else 1.0)
    w_cot_eff = cfg.w_cot * (1.25 if regime_name == 'soft_sand' else 1.0)
    return w_wall_eff, w_roll_eff, w_cot_eff


def _evaluate_rollout_loss(
    sim: DiffRomHyperGpu,
    policy: CoDesignControlPolicy,
    morph: torch.Tensor,
    *,
    regime_name: str,
    n_steps: int,
    substeps_per_step: int,
    settle_steps: int,
    cfg: CoDesignConfig,
    differentiable: bool = True,
    record_x10: bool = False,
    morph_for_constraints: torch.Tensor | None = None,
    obs_delay_ticks: int | None = None,
    jitter_substeps: int | None = None,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor | None]:
    """Roll out ``sim`` for ``n_steps`` control ticks under ``(morph, policy)`` and compute unified objective + metrics.

    Supports optional real-hardware UART bus latency (``obs_delay_ticks``) and deterministic tick jitter
    (``jitter_substeps`` in 1 ms substeps, zero mean over time).
    """
    B = sim.batch
    dev = sim.device
    ctrl_dt_nom = float(substeps_per_step) * float(sim.dt)
    delay_k = max(0, int(cfg.obs_delay_ticks if obs_delay_ticks is None else obs_delay_ticks))
    jitter_k = max(0, int(cfg.jitter_substeps if jitter_substeps is None else jitter_substeps))
    sv_min = float(sim.hardware.servo_min_rad) + 0.03
    sv_max = float(sim.hardware.servo_max_rad) - 0.03
    sv_neutral = float(sim.hardware.servo_neutral_rad)
    sv_half_span = 0.5 * (sv_max - sv_min)
    sv_amp = sv_half_span
    yaw_limit = float(sim.hardware.yaw_action_limit_rad) * 0.90

    m_b = morph[None, :].expand(B, 4) if morph.ndim == 1 else morph
    m_con = m_b if morph_for_constraints is None else (
        morph_for_constraints[None, :].expand(B, 4) if morph_for_constraints.ndim == 1 else morph_for_constraints
    )
    dp10 = assemble_diff_params_10(sim, m_b)
    l_rest_eff = float(sim.rom.L_rest) * m_b[:, 2]
    state = build_morph_state0_diff(sim, m_b, settle_steps=settle_steps, diff_params=dp10)

    is_pipe = (regime_name == 'curved_pipe')
    x_start_com = state.x[:, :, :3].mean(dim=1)
    if is_pipe:
        s_start_pipe = eval_pipe_arc_progress_torch(x_start_com[:, None, :2], sim.pipe_cfg)[:, 0]
    else:
        s_start_pipe = torch.zeros((B,), device=dev, dtype=torch.float32)

    freq_hz = policy.gait_freq_hz
    phase = torch.zeros((B,), device=dev, dtype=torch.float32)

    total_vprog = torch.zeros((B,), device=dev, dtype=torch.float32)
    total_work = torch.zeros((B,), device=dev, dtype=torch.float32)
    total_wall = torch.zeros((B,), device=dev, dtype=torch.float32)
    total_roll = torch.zeros((B,), device=dev, dtype=torch.float32)
    total_lat = torch.zeros((B,), device=dev, dtype=torch.float32)
    total_act = torch.zeros((B,), device=dev, dtype=torch.float32)
    min_belly_z = torch.full((B,), 1.0, device=dev, dtype=torch.float32)

    # Split work telemetry (crank tendon vs yaw shaft)
    work_tendon_est = torch.zeros((B,), device=dev, dtype=torch.float32)
    work_yaw_est = torch.zeros((B,), device=dev, dtype=torch.float32)
    base_bow_m = float(_CANONICAL_V9_SPEC.base_bow_height_m)

    x10_frames: list[torch.Tensor] = []
    if record_x10:
        x10_frames.append(state.x.detach().clone())

    prev_act: torch.Tensor | None = None
    prev_yaw = compute_yaw_angles_diff(state.x).detach()
    obs_queue: list[tuple[torch.Tensor, torch.Tensor]] = []
    jitter_pattern = (0, 1, -1, 1, -1, 0)
    elapsed_sim_s = 0.0

    for t in range(int(n_steps)):
        sub_t = max(1, int(substeps_per_step) + jitter_k * jitter_pattern[t % len(jitter_pattern)]) if jitter_k > 0 else int(substeps_per_step)
        ctrl_dt = float(sub_t) * float(sim.dt)
        sv_step_cap = 1.0 * float(sim.servo_speed_limit_val) * ctrl_dt
        elapsed_sim_s += ctrl_dt
        u_r = min(1.0, elapsed_sim_s / 0.20)
        ramp = u_r * u_r * (3.0 - 2.0 * u_r)

        obs_now = compute_codesign_obs(
            state,
            phase,
            servo_neutral=sv_neutral,
            servo_half_span=sv_half_span,
            yaw_limit=yaw_limit,
            l_rest_eff=l_rest_eff,
        )
        if delay_k > 0:
            obs_queue.append((obs_now, phase))
            obs_in, ph_in = obs_queue[0] if len(obs_queue) <= delay_k else obs_queue.pop(0)
        else:
            obs_in, ph_in = obs_now, phase
        act, raw_act = policy(obs_in, ph_in, ramp=ramp)

        sv_tgt = (sv_neutral + sv_amp * act[:, :10]).clamp(sv_min, sv_max)
        delta_sv = sv_step_cap * torch.tanh((sv_tgt - state.servo) / max(sv_step_cap, 1e-4))
        servo_des = (state.servo + delta_sv).clamp(sv_min, sv_max)
        yaw_des = yaw_limit * act[:, 10:]

        if differentiable and cfg.action_grad_max_norm > 0.0:
            servo_des = _GradDecayClamp.apply(servo_des, 1.0, cfg.action_grad_max_norm)
            yaw_des = _GradDecayClamp.apply(yaw_des, 1.0, cfg.action_grad_max_norm)

        if is_pipe:
            s_prev = eval_pipe_arc_progress_torch(state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]

        prev_sv_det = state.servo.detach()
        x_tr, v_tr, _, next_state, aux = rollout_with_aux(
            sim,
            state,
            servo_des[:, None, :],
            yaw_des[:, None, :],
            dp10,
            substeps_per_step=sub_t,
        )

        # True curved-pipe centerline arc-length progress (zero 1.25x diagonal projection cheat!)
        if is_pipe:
            s_next = eval_pipe_arc_progress_torch(next_state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]
            d_fwd = s_next - s_prev
        else:
            d_fwd = aux['forward_dist_m']
        total_vprog = total_vprog + (d_fwd / max(ctrl_dt_nom, 1e-6))

        total_work = total_work + aux['tendon_work']
        total_wall = total_wall + aux['wall_penalty']

        up_z = _quat_up_z_diff(next_state.x[:, :, 3:7])
        total_roll = total_roll + (1.0 - up_z).clamp_min(0.0).mean(dim=1)

        # Dynamic strip-bow belly clearance above ground
        bow_cur = base_bow_m * m_con[:, 1]
        z_belly_t = next_state.x[:, :, 2].amin(dim=1) - 0.049 - bow_cur
        min_belly_z = torch.minimum(min_belly_z, z_belly_t)

        if not is_pipe:
            y_com = next_state.x[:, :, 1].mean(dim=1)
            total_lat = total_lat + (y_com * y_com)

        act_pen = 0.01 * (raw_act * raw_act).mean(dim=-1)
        if prev_act is not None:
            act_pen = act_pen + 0.05 * ((act - prev_act) ** 2).mean(dim=-1)
        total_act = total_act + act_pen
        prev_act = act

        with torch.no_grad():
            sv_mid = 0.5 * (prev_sv_det + next_state.servo)
            lev_mid = _crank_lever_torch(
                sv_mid, horn_r=float(sim.horn_radius), guide_d=float(sim.guide_dist), crank_mode=bool(sim.tendon_crank_mode)
            )
            ten_pair = next_state.tension.reshape(B, 10, 2).sum(dim=-1).clamp_min(0.0)
            work_tendon_est = work_tendon_est + (ten_pair * (next_state.servo - prev_sv_det).abs() * lev_mid).sum(dim=-1)
            cur_yaw = compute_yaw_angles_diff(next_state.x)
            d_yaw = (cur_yaw - prev_yaw).abs()
            tau_y = (float(sim.default_yaw_kp) * (yaw_des.detach() - 0.5 * (cur_yaw + prev_yaw))).clamp(
                -float(sim.yaw_torque_limit_val), float(sim.yaw_torque_limit_val)
            )
            work_yaw_est = work_yaw_est + (tau_y.abs() * d_yaw).sum(dim=-1)
            prev_yaw = cur_yaw

        if record_x10:
            x10_frames.append(next_state.x.detach().clone())

        if differentiable and cfg.grad_decay < 1.0:
            state = _decay_clamp_state(next_state, cfg.grad_decay, cfg.state_grad_max_norm)
        else:
            state = next_state
        phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz

    dur_s = max(elapsed_sim_s, 1e-6)
    speed_m_s = (total_vprog * ctrl_dt_nom) / dur_s
    dist_int = speed_m_s * dur_s

    with torch.no_grad():
        x_end_com = state.x[:, :, :3].mean(dim=1)
        if is_pipe:
            s_end_pipe = eval_pipe_arc_progress_torch(x_end_com[:, None, :2], sim.pipe_cfg)[:, 0]
            dist_meas = s_end_pipe - s_start_pipe
        else:
            dist_meas = x_start_com[:, 0] - x_end_com[:, 0]
        speed_meas_mm_s = float((dist_meas / dur_s).mean().item() * 1000.0)

    weight_n = compute_effective_total_mass_diff(sim, dp10) * 9.81
    dist_safe = torch.sqrt(torch.relu(dist_int) ** 2 + 0.05 ** 2)
    cot = total_work / (weight_n * dist_safe)

    mean_wall = total_wall / float(n_steps)
    mean_roll = total_roll / float(n_steps)
    mean_lat = total_lat / float(n_steps)
    mean_act = total_act / float(n_steps)

    # Differentiable physical constraints: 65Mn peak bending stress & belly ground clearance
    stress_mpa = _differentiable_bending_stress_mpa(m_con)
    stress_pen = cfg.w_stress * torch.relu(stress_mpa - float(cfg.stress_allow_mpa)).square()
    belly_pen = cfg.w_belly * torch.relu(float(cfg.min_belly_clearance_m) - min_belly_z).square()

    w_wall_eff, w_roll_eff, w_cot_eff = _regime_weights(cfg, regime_name)

    loss_b = (
        -cfg.w_speed * speed_m_s
        + w_cot_eff * cot
        + w_wall_eff * mean_wall
        + w_roll_eff * mean_roll
        + cfg.w_lat * mean_lat
        + cfg.w_act * mean_act
        + stress_pen
        + belly_pen
    )
    loss = loss_b.mean()

    with torch.no_grad():
        up_final = _quat_up_z_diff(state.x[:, :, 3:7]).clamp(-1.0, 1.0)
        roll_deg = float(torch.rad2deg(torch.acos(up_final)).mean().item())
        # Rescale tendon/yaw split to sum strictly to exact substep NVRTC total_work
        w_split_sum = (work_tendon_est + work_yaw_est).clamp_min(1e-9)
        frac_ten = (work_tendon_est / w_split_sum).clamp(0.0, 1.0)
        w_ten_exact = total_work * frac_ten
        w_yaw_exact = total_work * (1.0 - frac_ten)
        dist_m_safe = dist_meas.clamp_min(0.05)
        cot_tendon = w_ten_exact / (weight_n * dist_m_safe)
        cot_shaft = w_yaw_exact / (weight_n * dist_m_safe)
        metrics = {
            'loss': float(loss.item()),
            'objective': float(-loss.item()),
            'dist_m': float(dist_meas.mean().item()),
            'speed_mm_s': speed_meas_mm_s,
            'cot': float(cot.mean().item()),
            'cot_loss': float(cot.mean().item()),
            'cot_tendon': float(cot_tendon.mean().item()),
            'cot_shaft': float(cot_shaft.mean().item()),
            'work_j': float(total_work.mean().item()),
            'work_tendon_j': float(w_ten_exact.mean().item()),
            'work_yaw_j': float(w_yaw_exact.mean().item()),
            'wall_penalty': float(mean_wall.mean().item()),
            'roll_deg': roll_deg,
            'lat_drift_mm': float(x_end_com[:, 1].abs().mean().item() * 1000.0),
            'weight_n': float(weight_n.mean().item()),
            'gait_freq_hz': float(freq_hz.item()),
            'peak_stress_mpa': float(stress_mpa.mean().item()),
            'min_belly_clearance_mm': float(min_belly_z.amin().item() * 1000.0),
        }

    traj = torch.stack(x10_frames, dim=1) if record_x10 else None
    return loss, metrics, traj


@torch.no_grad()
def evaluate_design_exact_fem(
    design: MorphologyDesign,
    policy: CoDesignControlPolicy,
    *,
    regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = ('open_flat', 'curved_pipe', 'soft_sand'),
    cfg: CoDesignConfig,
    n_steps: int | None = None,
    substeps_per_step: int | None = None,
    obs_delay_ticks: int | None = None,
    jitter_substeps: int | None = None,
    smooth_ift: bool = False,
    device: str | torch.device = 'cuda',
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Independent high-fidelity evaluation using fresh 16-element FP64 FEM ROM at ``design`` + real HW deadband/stiction."""
    dev = torch.device(device)
    pol = policy.to(dev).eval()
    steps = int(cfg.eval_steps if n_steps is None else n_steps)
    sub = int(cfg.substeps_per_step if substeps_per_step is None else substeps_per_step)
    unit_m = torch.ones((4,), device=dev, dtype=torch.float32)
    true_m = design.to_tensor(dev)

    # Fit exact fresh FEM ROM once (strip mechanics are identical across hard & soft_soil terrains)
    hw_ref = design.to_hardware_config(terrain='soft_soil', smooth_ift=smooth_ift)
    exact_rom = fit_steel_strip_rom(hw_ref, device=dev, use_cache=True)

    per_reg: dict[str, dict[str, float]] = {}
    for rname in regimes:
        terrain: Literal['hard', 'soft_soil'] = 'soft_soil' if rname == 'soft_sand' else 'hard'
        hw_r = design.to_hardware_config(terrain=terrain, smooth_ift=smooth_ift)
        sim = build_regime_sim(
            rname,
            batch=cfg.batch_per_regime,
            dt=cfg.dt,
            device=dev,
            hardware=hw_r,
            rom=exact_rom,
            smooth_ift=smooth_ift,
            crank_work_mode=cfg.use_crank_work,
        )
        _, met, _ = _evaluate_rollout_loss(
            sim,
            pol,
            unit_m,
            regime_name=rname,
            n_steps=steps,
            substeps_per_step=sub,
            settle_steps=cfg.settle_steps,
            cfg=cfg,
            differentiable=False,
            morph_for_constraints=true_m,
            obs_delay_ticks=obs_delay_ticks,
            jitter_substeps=jitter_substeps,
        )
        per_reg[rname] = met

    keys = list(next(iter(per_reg.values())).keys())
    agg = {k: float(np.mean([per_reg[r][k] for r in per_reg])) for k in keys}
    agg['min_belly_clearance_mm'] = float(min(per_reg[r]['min_belly_clearance_mm'] for r in per_reg))
    return agg, per_reg


# ---------------------------------------------------------------------------
# 6. Truncated Differentiable BPTT Optimizer (`SerpWormCoDesignOptimizer`)
# ---------------------------------------------------------------------------
class SerpWormCoDesignOptimizer:
    """Simultaneous Morphology + Control (or Fixed-CAD Diff-BPTT) optimizer via GPU reverse-mode IFT."""

    def __init__(
        self,
        cfg: CoDesignConfig | None = None,
        *,
        init_design: MorphologyDesign | None = None,
        policy: CoDesignControlPolicy | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else CoDesignConfig()
        self.device = torch.device(self.cfg.device)
        torch.manual_seed(int(self.cfg.seed))

        if self.cfg.regime == 'all_terrain':
            self.sub_regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = (
                'open_flat', 'curved_pipe', 'soft_sand',
            )
        else:
            self.sub_regimes = (self.cfg.regime,)  # type: ignore[assignment]

        self.sims: dict[str, DiffRomHyperGpu] = {
            r: build_regime_sim(
                r, batch=self.cfg.batch_per_regime, dt=self.cfg.dt, device=self.device,
                smooth_ift=True, crank_work_mode=self.cfg.use_crank_work,
            )
            for r in self.sub_regimes
        }
        self.eval_sims: dict[str, DiffRomHyperGpu] = (
            {
                r: build_regime_sim(
                    r, batch=self.cfg.batch_per_regime, dt=self.cfg.dt, device=self.device,
                    rom=self.sims[r].rom, smooth_ift=not self.cfg.eval_real_hardware_nonsmooth,
                    crank_work_mode=self.cfg.use_crank_work,
                )
                for r in self.sub_regimes
            }
            if self.cfg.eval_real_hardware_nonsmooth
            else self.sims
        )

        self.morph_param = MorphologyParam(
            init=init_design if init_design is not None else MorphologyDesign(),
            bounds=self.cfg.bounds,
            frozen=self.cfg.freeze_morphology,
        ).to(self.device)

        if policy is not None:
            self.policy = policy.to(self.device)
        else:
            self.policy = CoDesignControlPolicy(
                obs_dim=CODESIGN_OBS_DIM,
                hidden_dim=self.cfg.hidden_dim,
                allow_yaw_wave=(self.cfg.regime in ('curved_pipe', 'all_terrain')),
            ).to(self.device)

        param_groups: list[dict[str, Any]] = self.policy.param_groups(float(self.cfg.policy_lr))
        if not self.cfg.freeze_morphology:
            param_groups.append({'params': [self.morph_param.logits], 'lr': float(self.cfg.morph_lr)})
        self.optimizer = torch.optim.Adam(param_groups, betas=(0.8, 0.98))

    @torch.no_grad()
    def evaluate(
        self,
        *,
        n_steps: int | None = None,
        design: MorphologyDesign | None = None,
        record_x10: bool = False,
        use_eval_sims: bool = True,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, torch.Tensor]]:
        """Deterministic evaluation across all active sub-regimes (with real HW deadband/stiction by default)."""
        steps = int(self.cfg.eval_steps if n_steps is None else n_steps)
        m_vec = design.to_tensor(self.device) if design is not None else self.morph_param()
        target_sims = self.eval_sims if use_eval_sims else self.sims
        per_reg: dict[str, dict[str, float]] = {}
        trajs: dict[str, torch.Tensor] = {}
        for rname, sim in target_sims.items():
            _, m, tr = _evaluate_rollout_loss(
                sim, self.policy, m_vec,
                regime_name=rname,
                n_steps=steps,
                substeps_per_step=self.cfg.substeps_per_step,
                settle_steps=self.cfg.settle_steps,
                cfg=self.cfg,
                differentiable=False,
                record_x10=record_x10,
            )
            per_reg[rname] = m
            if tr is not None:
                trajs[rname] = tr

        keys = list(next(iter(per_reg.values())).keys())
        agg = {k: float(np.mean([per_reg[r][k] for r in per_reg])) for k in keys}
        return agg, per_reg, trajs

    def run(
        self,
        *,
        checkpoint_iters: tuple[int, ...] = (0, 12, 24),
    ) -> CoDesignResult:
        """Execute joint morphology + control (or fixed-CAD Diff-BPTT) optimization."""
        t0 = time.perf_counter()
        init_design = self.morph_param.design()
        init_metrics, _, _ = self.evaluate()

        best_loss = init_metrics['loss']
        best_design = init_design
        best_metrics = dict(init_metrics)
        best_policy_state = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

        ckpt_set = set(int(i) for i in checkpoint_iters)
        ckpt_designs: dict[int, MorphologyDesign] = {}
        if 0 in ckpt_set:
            ckpt_designs[0] = init_design

        sim_steps_per_iter = len(self.sims) * self.cfg.batch_per_regime * (
            self.cfg.settle_steps + self.cfg.horizon_steps * self.cfg.substeps_per_step
        )
        cum_sim_steps = 0

        history: list[CoDesignIterLog] = [
            CoDesignIterLog(
                iteration=0,
                loss=init_metrics['loss'],
                speed_mm_s=init_metrics['speed_mm_s'],
                cot=init_metrics['cot'],
                wall_penalty=init_metrics['wall_penalty'],
                roll_deg=init_metrics['roll_deg'],
                alpha_t=init_design.alpha_t,
                alpha_b=init_design.alpha_b,
                alpha_L=init_design.alpha_L,
                alpha_W=init_design.alpha_W,
                gait_freq_hz=init_metrics['gait_freq_hz'],
                morph_grad_norm=0.0,
                policy_grad_norm=0.0,
                elapsed_s=0.0,
                sim_steps=0,
                cot_tendon=init_metrics['cot_tendon'],
                cot_shaft=init_metrics['cot_shaft'],
            )
        ]

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, int(self.cfg.iterations)), eta_min=0.15 * min(self.cfg.morph_lr, self.cfg.policy_lr)
        )

        for it in range(1, int(self.cfg.iterations) + 1):
            self.optimizer.zero_grad(set_to_none=True)
            m_vec = self.morph_param()

            total_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            step_metrics_list: list[dict[str, float]] = []
            for rname, sim in self.sims.items():
                l_r, m_r, _ = _evaluate_rollout_loss(
                    sim, self.policy, m_vec,
                    regime_name=rname,
                    n_steps=self.cfg.horizon_steps,
                    substeps_per_step=self.cfg.substeps_per_step,
                    settle_steps=self.cfg.settle_steps,
                    cfg=self.cfg,
                    differentiable=True,
                    record_x10=False,
                )
                total_loss = total_loss + l_r / float(len(self.sims))
                step_metrics_list.append(m_r)

            total_loss.backward()
            cum_sim_steps += sim_steps_per_iter

            morph_gnorm = 0.0
            if (not self.cfg.freeze_morphology) and self.morph_param.logits.grad is not None:
                self.morph_param.logits.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                morph_gnorm = float(self.morph_param.logits.grad.norm().item())
                nn.utils.clip_grad_norm_([self.morph_param.logits], self.cfg.max_grad_norm)

            pol_params = [p for p in self.policy.parameters() if p.grad is not None]
            for p in pol_params:
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            pol_gnorm = float(nn.utils.clip_grad_norm_(pol_params, self.cfg.max_grad_norm).item()) if pol_params else 0.0

            self.optimizer.step()
            scheduler.step()

            cur_design = self.morph_param.design()
            agg_step = {k: float(np.mean([m[k] for m in step_metrics_list])) for k in step_metrics_list[0]}
            if it in ckpt_set:
                ckpt_designs[it] = cur_design

            history.append(
                CoDesignIterLog(
                    iteration=it,
                    loss=agg_step['loss'],
                    speed_mm_s=agg_step['speed_mm_s'],
                    cot=agg_step['cot'],
                    wall_penalty=agg_step['wall_penalty'],
                    roll_deg=agg_step['roll_deg'],
                    alpha_t=cur_design.alpha_t,
                    alpha_b=cur_design.alpha_b,
                    alpha_L=cur_design.alpha_L,
                    alpha_W=cur_design.alpha_W,
                    gait_freq_hz=agg_step['gait_freq_hz'],
                    morph_grad_norm=morph_gnorm,
                    policy_grad_norm=pol_gnorm,
                    elapsed_s=round(time.perf_counter() - t0, 3),
                    sim_steps=cum_sim_steps,
                    cot_tendon=agg_step['cot_tendon'],
                    cot_shaft=agg_step['cot_shaft'],
                )
            )

            if (it % 6 == 0) or (it == int(self.cfg.iterations)):
                ev_m, _, _ = self.evaluate()
                if ev_m['loss'] < best_loss:
                    best_loss = ev_m['loss']
                    best_design = cur_design
                    best_metrics = dict(ev_m)
                    best_policy_state = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

        final_design = self.morph_param.design()
        final_metrics, _, _ = self.evaluate()
        # Preserve true final-iteration design in checkpoint_designs (never overwrite with best_design!)
        ckpt_designs[int(self.cfg.iterations)] = final_design

        self.morph_param.set_design(best_design)
        self.policy.load_state_dict({k: v.to(self.device) for k, v in best_policy_state.items()})

        return CoDesignResult(
            regime=self.cfg.regime,
            freeze_morphology=self.cfg.freeze_morphology,
            initial_design=init_design,
            final_design=final_design,
            best_design=best_design,
            initial_metrics=init_metrics,
            final_metrics=final_metrics,
            best_metrics=best_metrics,
            history=history,
            elapsed_s=time.perf_counter() - t0,
            policy_state=best_policy_state,
            checkpoint_designs=ckpt_designs,
            method='fixed_cad_diff_bptt' if self.cfg.freeze_morphology else 'legacy_scalar_codesign',
            total_sim_steps=cum_sim_steps,
        )


def run_fixed_morph_diff_bptt_baseline(
    cfg: CoDesignConfig,
    *,
    checkpoint_iters: tuple[int, ...] = (0, 12, 24),
) -> CoDesignResult:
    """Honest Control-Only Fixed-CAD Diff-BPTT baseline (truncated differentiable BPTT without critic)."""
    cfg_b = replace(cfg, freeze_morphology=True)
    return SerpWormCoDesignOptimizer(cfg_b).run(checkpoint_iters=checkpoint_iters)


# ---------------------------------------------------------------------------
# 7. Multi-Fidelity Trust-Region Co-Design (`MFTrustRegionCoDesign`)
# ---------------------------------------------------------------------------
class MFTrustRegionCoDesign:
    """FEM-Grounded Multi-Fidelity Trust-Region Differentiable Co-Design.

    Outer loop fits exact 7-point 16-element FP64 FEM local ROM directional Jacobians at ``alpha_k``,
    runs inner NVRTC directional-VJP gradient updates inside trust-region box ``||Delta alpha||_inf <= delta_k``,
    and accepts/rejects via Nocedal-Wright ratio ``rho_k`` verified in independent fresh-FEM ROM with real
    non-smooth deadband & stiction.
    """

    def __init__(
        self,
        cfg: CoDesignConfig | None = None,
        tr_cfg: MFTrustRegionConfig | None = None,
        *,
        init_design: MorphologyDesign | None = None,
        policy: CoDesignControlPolicy | None = None,
    ) -> None:
        self.cfg = replace(cfg, freeze_morphology=False) if cfg is not None else CoDesignConfig(freeze_morphology=False)
        self.tr_cfg = tr_cfg if tr_cfg is not None else MFTrustRegionConfig()
        self.device = torch.device(self.cfg.device)
        torch.manual_seed(int(self.cfg.seed))

        if self.cfg.regime == 'all_terrain':
            self.sub_regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = (
                'open_flat', 'curved_pipe', 'soft_sand',
            )
        else:
            self.sub_regimes = (self.cfg.regime,)  # type: ignore[assignment]

        self.sims: dict[str, DiffRomHyperGpu] = {
            r: build_regime_sim(
                r, batch=self.cfg.batch_per_regime, dt=self.cfg.dt, device=self.device,
                smooth_ift=True, crank_work_mode=self.cfg.use_crank_work,
            )
            for r in self.sub_regimes
        }
        self.init_design = init_design if init_design is not None else MorphologyDesign()
        self.policy = (
            policy.to(self.device)
            if policy is not None
            else CoDesignControlPolicy(
                obs_dim=CODESIGN_OBS_DIM,
                hidden_dim=self.cfg.hidden_dim,
                allow_yaw_wave=(self.cfg.regime in ('curved_pipe', 'all_terrain')),
            ).to(self.device)
        )

    def _eval_low_fidelity(self, design: MorphologyDesign, pol: CoDesignControlPolicy) -> dict[str, float]:
        m_vec = design.to_tensor(self.device)
        ms: list[dict[str, float]] = []
        with torch.no_grad():
            for rname, sim in self.sims.items():
                _, m, _ = _evaluate_rollout_loss(
                    sim, pol, m_vec,
                    regime_name=rname,
                    n_steps=self.cfg.eval_steps,
                    substeps_per_step=self.cfg.substeps_per_step,
                    settle_steps=self.cfg.settle_steps,
                    cfg=self.cfg,
                    differentiable=False,
                )
                ms.append(m)
        return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}

    def run(self) -> CoDesignResult:
        """Execute Multi-Fidelity Trust-Region Co-Design with exact FEM local tangents & verification."""
        t0 = time.perf_counter()
        cur_design = self.init_design
        tr_radius = float(self.tr_cfg.init_tr_radius)

        # Initial independent exact-FEM evaluation with real non-smooth deadband & stiction
        cur_high_metrics, _ = evaluate_design_exact_fem(
            cur_design,
            self.policy,
            regimes=self.sub_regimes,
            cfg=self.cfg,
            smooth_ift=not self.cfg.eval_real_hardware_nonsmooth,
            device=self.device,
        )
        init_metrics = dict(cur_high_metrics)

        best_loss = cur_high_metrics['loss']
        best_design = cur_design
        best_metrics = dict(cur_high_metrics)
        best_policy_state = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

        ckpt_designs: dict[int, MorphologyDesign] = {0: cur_design}
        history: list[CoDesignIterLog] = [
            CoDesignIterLog(
                iteration=0,
                loss=cur_high_metrics['loss'],
                speed_mm_s=cur_high_metrics['speed_mm_s'],
                cot=cur_high_metrics['cot'],
                wall_penalty=cur_high_metrics['wall_penalty'],
                roll_deg=cur_high_metrics['roll_deg'],
                alpha_t=cur_design.alpha_t,
                alpha_b=cur_design.alpha_b,
                alpha_L=cur_design.alpha_L,
                alpha_W=cur_design.alpha_W,
                gait_freq_hz=cur_high_metrics['gait_freq_hz'],
                morph_grad_norm=0.0,
                policy_grad_norm=0.0,
                elapsed_s=0.0,
                sim_steps=0,
                cot_tendon=cur_high_metrics['cot_tendon'],
                cot_shaft=cur_high_metrics['cot_shaft'],
            )
        ]
        tr_history: list[TrustRegionIterLog] = []
        hw_base = _base_v9_hardware('soft_soil', smooth_ift=True)

        global_it = 0
        cum_sim_steps = 0
        sim_steps_per_iter = len(self.sims) * self.cfg.batch_per_regime * (
            self.cfg.settle_steps + self.cfg.horizon_steps * self.cfg.substeps_per_step
        )
        cached_pack: MfRomTangentPack | None = None
        cached_center: tuple[float, float, float, float] | None = None

        for outer in range(int(self.tr_cfg.outer_iters)):
            # 1. Fit (or reuse if previous candidate was rejected) 7-point 16-element FP64 FEM local ROM tangents
            if cached_pack is not None and cached_center == cur_design.as_tuple():
                pack = cached_pack
                fem_fit_s = 0.0
            else:
                pack = fit_mf_local_rom_tangents(
                    hw_base,
                    alpha0=cur_design.as_tuple(),
                    delta=self.tr_cfg.fem_fd_delta,
                    device=self.device,
                    use_cache=self.tr_cfg.use_cache,
                )
                cached_pack = pack
                cached_center = cur_design.as_tuple()
                fem_fit_s = float(pack.fit_wall_s)

            for sim in self.sims.values():
                sim.set_mf_local_rom(
                    pack,
                    crank_work_mode=self.cfg.use_crank_work,
                    r_plate_min=self.tr_cfg.r_plate_min_m,
                )

            # Snapshot pre-step policy & low-fidelity baseline loss
            prev_policy_state = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}
            low_before = self._eval_low_fidelity(cur_design, self.policy)['loss']

            # 2. Inner joint gradient descent strictly inside active trust-region box TR_k.
            #    Compensate the sigmoid Jacobian d(alpha)/d(logit) = 0.5 * tr_radius so Adam takes
            #    consistent physical steps across the active trust region while smoothly annealing policy_lr.
            tr_bounds = self.cfg.bounds.intersect_trust_region(cur_design, tr_radius)
            morph_param = MorphologyParam(init=cur_design, bounds=tr_bounds, frozen=False).to(self.device)
            outer_pol_lr = float(self.cfg.policy_lr) * (0.82 ** outer)
            morph_logit_lr = min(1.35, (0.62 * float(self.cfg.morph_lr)) / max(0.5 * tr_radius, 0.02))
            opt = torch.optim.Adam(
                self.policy.param_groups(outer_pol_lr)
                + [{'params': [morph_param.logits], 'lr': morph_logit_lr}],
                betas=(0.8, 0.98),
            )
            n_in = max(1, int(self.tr_cfg.inner_iters))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda step, _n=n_in: 0.45 + 0.55 * 0.5 * (1.0 + math.cos(math.pi * min(step, _n) / float(_n))),
            )

            best_inner_loss = float('inf')
            best_inner_design = cur_design
            best_inner_pol = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

            for _ in range(int(self.tr_cfg.inner_iters)):
                global_it += 1
                opt.zero_grad(set_to_none=True)
                eval_step_d = morph_param.design()
                m_vec = morph_param()

                total_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                step_ms: list[dict[str, float]] = []
                for rname, sim in self.sims.items():
                    l_r, m_r, _ = _evaluate_rollout_loss(
                        sim, self.policy, m_vec,
                        regime_name=rname,
                        n_steps=self.cfg.horizon_steps,
                        substeps_per_step=self.cfg.substeps_per_step,
                        settle_steps=self.cfg.settle_steps,
                        cfg=self.cfg,
                        differentiable=True,
                        record_x10=False,
                    )
                    total_loss = total_loss + l_r / float(len(self.sims))
                    step_ms.append(m_r)

                agg_step = {k: float(np.mean([m[k] for m in step_ms])) for k in step_ms[0]}
                if agg_step['loss'] < best_inner_loss:
                    best_inner_loss = agg_step['loss']
                    best_inner_design = eval_step_d
                    best_inner_pol = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

                total_loss.backward()
                cum_sim_steps += sim_steps_per_iter

                morph_gnorm = 0.0
                if morph_param.logits.grad is not None:
                    morph_param.logits.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                    morph_gnorm = float(morph_param.logits.grad.norm().item())
                    nn.utils.clip_grad_norm_([morph_param.logits], self.cfg.max_grad_norm)

                pol_params = [p for p in self.policy.parameters() if p.grad is not None]
                for p in pol_params:
                    p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                pol_gnorm = float(nn.utils.clip_grad_norm_(pol_params, self.cfg.max_grad_norm).item()) if pol_params else 0.0

                opt.step()
                sched.step()

                post_step_d = morph_param.design()
                history.append(
                    CoDesignIterLog(
                        iteration=global_it,
                        loss=agg_step['loss'],
                        speed_mm_s=agg_step['speed_mm_s'],
                        cot=agg_step['cot'],
                        wall_penalty=agg_step['wall_penalty'],
                        roll_deg=agg_step['roll_deg'],
                        alpha_t=post_step_d.alpha_t,
                        alpha_b=post_step_d.alpha_b,
                        alpha_L=post_step_d.alpha_L,
                        alpha_W=post_step_d.alpha_W,
                        gait_freq_hz=agg_step['gait_freq_hz'],
                        morph_grad_norm=morph_gnorm,
                        policy_grad_norm=pol_gnorm,
                        elapsed_s=round(time.perf_counter() - t0, 3),
                        sim_steps=cum_sim_steps,
                        cot_tendon=agg_step['cot_tendon'],
                        cot_shaft=agg_step['cot_shaft'],
                    )
                )

            # Evaluate the post-final-step iterate so the last Adam update is never skipped
            final_inner_d = morph_param.design()
            final_inner_pol = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}
            final_low_m = self._eval_low_fidelity(final_inner_d, self.policy)
            self.policy.load_state_dict({k: v.to(self.device) for k, v in best_inner_pol.items()})
            best_low_m = self._eval_low_fidelity(best_inner_design, self.policy)
            if final_low_m['loss'] <= best_low_m['loss']:
                cand_design = final_inner_d
                self.policy.load_state_dict({k: v.to(self.device) for k, v in final_inner_pol.items()})
                low_after = final_low_m['loss']
            else:
                cand_design = best_inner_design
                low_after = best_low_m['loss']

            cand_high_metrics, _ = evaluate_design_exact_fem(
                cand_design,
                self.policy,
                regimes=self.sub_regimes,
                cfg=self.cfg,
                smooth_ift=not self.cfg.eval_real_hardware_nonsmooth,
                device=self.device,
            )

            pred_drop = low_before - low_after
            true_drop = cur_high_metrics['loss'] - cand_high_metrics['loss']
            rho = true_drop / pred_drop if pred_drop > 1e-6 else (1.0 if true_drop > 0.0 else -1.0)

            stress_ok = float(cand_design.peak_bending_stress_mpa) <= float(self.cfg.stress_allow_mpa) + 150.0
            accepted = bool((true_drop > 0.0) and (rho >= float(self.tr_cfg.rho_accept) or true_drop > 0.05) and stress_ok)

            tr_before = tr_radius
            step_inf = max(
                abs(cand_design.alpha_t - cur_design.alpha_t),
                abs(cand_design.alpha_b - cur_design.alpha_b),
                abs(cand_design.alpha_L - cur_design.alpha_L),
                abs(cand_design.alpha_W - cur_design.alpha_W),
            )
            if accepted:
                cur_design = cand_design
                cur_high_metrics = dict(cand_high_metrics)
                ckpt_designs[global_it] = cur_design
                if cand_high_metrics['loss'] < best_loss:
                    best_loss = cand_high_metrics['loss']
                    best_design = cand_design
                    best_metrics = dict(cand_high_metrics)
                    best_policy_state = {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}
                if rho >= float(self.tr_cfg.rho_expand) and step_inf >= 0.75 * tr_radius:
                    tr_radius = min(float(self.tr_cfg.max_tr_radius), 1.4 * tr_radius)
            else:
                # Reject step, restore pre-step policy, shrink trust region
                self.policy.load_state_dict({k: v.to(self.device) for k, v in prev_policy_state.items()})
                tr_radius = max(float(self.tr_cfg.min_tr_radius), 0.5 * tr_radius)

            tr_history.append(
                TrustRegionIterLog(
                    outer_iter=outer + 1,
                    alpha0=cur_design.as_list() if not accepted else list(pack.alpha0),
                    alpha_cand=cand_design.as_list(),
                    loss_low_before=round(float(low_before), 5),
                    loss_low_after=round(float(low_after), 5),
                    loss_high_before=round(float(cur_high_metrics['loss'] + true_drop if accepted else cur_high_metrics['loss']), 5),
                    loss_high_after=round(float(cand_high_metrics['loss']), 5),
                    pred_drop_low=round(float(pred_drop), 5),
                    true_drop_high=round(float(true_drop), 5),
                    rho=round(float(rho), 4),
                    accepted=accepted,
                    tr_radius_before=round(float(tr_before), 4),
                    tr_radius_after=round(float(tr_radius), 4),
                    fem_fit_s=round(float(fem_fit_s), 2),
                    stress_mpa=round(float(cand_design.peak_bending_stress_mpa), 1),
                    min_belly_clearance_mm=round(float(cand_high_metrics['min_belly_clearance_mm']), 2),
                    spec_hash_cand=cand_design.spec_hash,
                )
            )

        # Clean up MF local ROM state on sims & restore verified best checkpoint
        for sim in self.sims.values():
            sim.clear_mf_local_rom()
        self.policy.load_state_dict({k: v.to(self.device) for k, v in best_policy_state.items()})

        return CoDesignResult(
            regime=self.cfg.regime,
            freeze_morphology=False,
            initial_design=self.init_design,
            final_design=cur_design,
            best_design=best_design,
            initial_metrics=init_metrics,
            final_metrics=cur_high_metrics,
            best_metrics=best_metrics,
            history=history,
            elapsed_s=time.perf_counter() - t0,
            policy_state=best_policy_state,
            checkpoint_designs=ckpt_designs,
            method='mf_tr_codesign',
            tr_history=tr_history,
            total_sim_steps=cum_sim_steps,
        )


# ---------------------------------------------------------------------------
# 8. Fair Baseline 2: Control-Only Model-Free PPO (FIXED freq_logit learning!)
# ---------------------------------------------------------------------------
def run_fixed_morph_ppo_baseline(
    cfg: CoDesignConfig,
    *,
    num_iters: int | None = None,
    batch_size: int = 16,
    ppo_epochs: int = 4,
    clip_eps: float = 0.15,
    lr: float = 6e-3,
    critic_lr: float = 1.2e-2,
    init_std: float = 0.07,
    init_freq_std: float = 0.18,
) -> CoDesignResult:
    """Strictly fair Control-Only Model-Free PPO baseline with live on-policy ``freq_logit`` learning.

    Morphology is strictly frozen at V9 CAD ``(1, 1, 1, 1)``. Rolls out all active regimes simultaneously
    every iteration (matching Diff-BPTT & SHAC), pre-fits the critic on iteration 1 before the first policy
    step to prevent cold-critic CPG corruption, normalizes advantages per regime, and evaluates on the
    identical real-hardware non-smooth evaluator.
    """
    t0 = time.perf_counter()
    dev = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed) + 101)
    iters = int(cfg.iterations if num_iters is None else num_iters)

    sub_regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = (
        ('open_flat', 'curved_pipe', 'soft_sand')
        if cfg.regime == 'all_terrain'
        else (cfg.regime,)  # type: ignore[assignment]
    )
    sims = {
        r: build_regime_sim(
            r, batch=int(batch_size), dt=cfg.dt, device=dev,
            smooth_ift=True, crank_work_mode=cfg.use_crank_work,
        )
        for r in sub_regimes
    }
    eval_sims = {
        r: build_regime_sim(
            r, batch=cfg.batch_per_regime, dt=cfg.dt, device=dev,
            rom=sims[r].rom, smooth_ift=not cfg.eval_real_hardware_nonsmooth,
            crank_work_mode=cfg.use_crank_work,
        )
        for r in sub_regimes
    }

    policy = CoDesignControlPolicy(
        obs_dim=CODESIGN_OBS_DIM,
        hidden_dim=cfg.hidden_dim,
        allow_yaw_wave=(cfg.regime in ('curved_pipe', 'all_terrain')),
    ).to(dev)
    init_stds = [float(init_std)] * 10 + [float(init_std) * 0.5] * 4
    log_std = nn.Parameter(torch.tensor([math.log(s) for s in init_stds], device=dev, dtype=torch.float32))
    log_std_freq = nn.Parameter(torch.tensor(math.log(float(init_freq_std)), device=dev, dtype=torch.float32))
    value_net = CoDesignShacCritic(obs_dim=CODESIGN_OBS_DIM, hidden_dim=cfg.hidden_dim).to(dev)

    actor_opt = torch.optim.Adam(
        policy.param_groups(float(lr), residual_lr_scale=0.20)
        + [{'params': [log_std, log_std_freq], 'lr': float(lr) * 0.30}],
        betas=(0.9, 0.999),
    )
    critic_opt = torch.optim.Adam(value_net.parameters(), lr=float(critic_lr))
    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        actor_opt, T_max=max(1, iters), eta_min=0.20 * float(lr),
    )

    fixed_design = MorphologyDesign(1.0, 1.0, 1.0, 1.0)
    fixed_vec = fixed_design.to_tensor(dev)
    weight_n = fixed_design.total_weight_n

    @torch.no_grad()
    def _eval_ppo() -> dict[str, float]:
        ms = []
        for rname, esim in eval_sims.items():
            _, m, _ = _evaluate_rollout_loss(
                esim, policy, fixed_vec,
                regime_name=rname,
                n_steps=cfg.eval_steps,
                substeps_per_step=cfg.substeps_per_step,
                settle_steps=cfg.settle_steps,
                cfg=cfg,
                differentiable=False,
            )
            ms.append(m)
        return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}

    init_metrics = _eval_ppo()
    best_loss = init_metrics['loss']
    best_metrics = dict(init_metrics)
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    history: list[CoDesignIterLog] = [
        CoDesignIterLog(
            iteration=0,
            loss=init_metrics['loss'],
            speed_mm_s=init_metrics['speed_mm_s'],
            cot=init_metrics['cot'],
            wall_penalty=init_metrics['wall_penalty'],
            roll_deg=init_metrics['roll_deg'],
            alpha_t=1.0, alpha_b=1.0, alpha_L=1.0, alpha_W=1.0,
            gait_freq_hz=init_metrics['gait_freq_hz'],
            morph_grad_norm=0.0,
            policy_grad_norm=0.0,
            elapsed_s=0.0,
            sim_steps=0,
            cot_tendon=init_metrics['cot_tendon'],
            cot_shaft=init_metrics['cot_shaft'],
        )
    ]

    ctrl_dt = float(cfg.substeps_per_step) * float(cfg.dt)
    T = int(cfg.horizon_steps)
    cum_sim_steps = 0

    for it in range(1, iters + 1):
        obs_all_l: list[torch.Tensor] = []
        ph_all_l: list[torch.Tensor] = []
        ramp_all_l: list[torch.Tensor] = []
        act_all_l: list[torch.Tensor] = []
        old_lp_l: list[torch.Tensor] = []
        adv_all_l: list[torch.Tensor] = []
        ret_all_l: list[torch.Tensor] = []
        freq_z_l: list[torch.Tensor] = []
        old_lp_f_l: list[torch.Tensor] = []
        adv_f_l: list[torch.Tensor] = []
        # Store per-regime trajectories so iter-1 critic pre-fit can recompute clean GAE advantages
        reg_rollouts: list[tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]] = []

        with torch.no_grad():
            std = log_std.exp().clamp(0.03, 0.25)
            std_f = log_std_freq.exp().clamp(0.04, 0.40)

            for rname, sim in sims.items():
                B = sim.batch
                sv_min = float(sim.hardware.servo_min_rad) + 0.03
                sv_max = float(sim.hardware.servo_max_rad) - 0.03
                sv_neutral = float(sim.hardware.servo_neutral_rad)
                sv_half_span = 0.5 * (sv_max - sv_min)
                sv_amp = sv_half_span
                yaw_limit = float(sim.hardware.yaw_action_limit_rad) * 0.90
                sv_step_cap = 1.0 * float(sim.servo_speed_limit_val) * ctrl_dt

                dp10 = assemble_diff_params_10(sim, fixed_vec)
                state = build_morph_state0_diff(sim, fixed_vec, settle_steps=cfg.settle_steps, diff_params=dp10)
                phase = torch.zeros((B,), device=dev, dtype=torch.float32)

                dist_f0 = torch.distributions.Normal(policy.freq_logit.expand(B), std_f.expand(B))
                freq_z_sample = dist_f0.sample()
                old_lp_freq = dist_f0.log_prob(freq_z_sample)
                freq_hz_b = policy.freq_from_logit(freq_z_sample)

                is_pipe = (rname == 'curved_pipe')
                w_wall_eff, w_roll_eff, w_cot_eff = _regime_weights(cfg, rname)
                prev_act_s: torch.Tensor | None = None

                obs_buf: list[torch.Tensor] = []
                ph_buf: list[torch.Tensor] = []
                ramp_buf: list[float] = []
                act_buf: list[torch.Tensor] = []
                logp_buf: list[torch.Tensor] = []
                rew_buf: list[torch.Tensor] = []
                val_buf: list[torch.Tensor] = []
                ep_dist = torch.zeros((B,), device=dev)
                ep_work = torch.zeros((B,), device=dev)
                ep_wall = torch.zeros((B,), device=dev)
                ep_roll = torch.zeros((B,), device=dev)
                ep_lat = torch.zeros((B,), device=dev)

                for t in range(T):
                    t_s = (t + 1) * ctrl_dt
                    u_r = min(1.0, t_s / 0.20)
                    ramp = u_r * u_r * (3.0 - 2.0 * u_r)
                    obs = compute_codesign_obs(
                        state, phase,
                        servo_neutral=sv_neutral,
                        servo_half_span=sv_half_span,
                        yaw_limit=yaw_limit,
                        l_rest_eff=float(sim.rom.L_rest),
                    )
                    mean_act, raw_mean = policy(obs, phase, ramp=ramp)
                    dist = torch.distributions.Normal(mean_act, std)
                    raw_sample = dist.sample()
                    act_s = raw_sample.clamp(-1.0, 1.0)
                    lp = dist.log_prob(raw_sample).sum(dim=-1)
                    val = value_net(obs)

                    sv_tgt = (sv_neutral + sv_amp * act_s[:, :10]).clamp(sv_min, sv_max)
                    delta_sv = sv_step_cap * torch.tanh((sv_tgt - state.servo) / max(sv_step_cap, 1e-4))
                    servo_des = (state.servo + delta_sv).clamp(sv_min, sv_max)
                    yaw_des = yaw_limit * act_s[:, 10:]

                    if is_pipe:
                        s_prev = eval_pipe_arc_progress_torch(state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]

                    _, _, _, next_state, aux = rollout_with_aux(
                        sim, state, servo_des[:, None, :], yaw_des[:, None, :], dp10,
                        substeps_per_step=cfg.substeps_per_step,
                    )
                    if is_pipe:
                        s_next = eval_pipe_arc_progress_torch(next_state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]
                        d_step = s_next - s_prev
                    else:
                        d_step = aux['forward_dist_m']
                    v_step = d_step / ctrl_dt
                    up_z = _quat_up_z_diff(next_state.x[:, :, 3:7]).mean(dim=1)
                    roll_p = (1.0 - up_z).clamp_min(0.0)
                    cur_y = next_state.x[:, :, 1].mean(dim=1)
                    lat_p = torch.zeros_like(roll_p) if is_pipe else (cur_y * cur_y)
                    cot_step = aux['tendon_work'] / (weight_n * max(0.05 / float(T), ctrl_dt * 0.08))
                    act_p = 0.01 * (raw_mean * raw_mean).mean(dim=-1)
                    if prev_act_s is not None:
                        act_p = act_p + 0.05 * ((act_s - prev_act_s) ** 2).mean(dim=-1)
                    prev_act_s = act_s

                    rew = (
                        cfg.w_speed * v_step
                        - w_cot_eff * cot_step
                        - w_wall_eff * aux['wall_penalty']
                        - w_roll_eff * roll_p
                        - cfg.w_lat * lat_p
                        - cfg.w_act * act_p
                    ) / float(T)

                    ep_dist = ep_dist + d_step
                    ep_work = ep_work + aux['tendon_work']
                    ep_wall = ep_wall + aux['wall_penalty']
                    ep_roll = ep_roll + roll_p
                    ep_lat = ep_lat + lat_p

                    obs_buf.append(obs)
                    ph_buf.append(phase.clone())
                    ramp_buf.append(ramp)
                    act_buf.append(raw_sample)
                    logp_buf.append(lp)
                    rew_buf.append(rew)
                    val_buf.append(val)

                    state = next_state
                    phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz_b

                # Exact episode-level unified objective (zero CoT/reward mismatch vs evaluator!)
                dur_s = max(float(T) * ctrl_dt, 1e-6)
                ep_cot = ep_work / (weight_n * torch.sqrt(torch.relu(ep_dist).square() + 0.05 ** 2))
                ep_obj = (
                    cfg.w_speed * (ep_dist / dur_s)
                    - w_cot_eff * ep_cot
                    - w_wall_eff * (ep_wall / float(T))
                    - w_roll_eff * (ep_roll / float(T))
                    - cfg.w_lat * (ep_lat / float(T))
                )
                approx_cot_sum = ep_work / (weight_n * max(0.05, float(T) * ctrl_dt * 0.08))
                rew_buf[-1] = rew_buf[-1] - w_cot_eff * (ep_cot - approx_cot_sum)

                cum_sim_steps += B * (cfg.settle_steps + T * cfg.substeps_per_step)
                obs_last = compute_codesign_obs(
                    state, phase,
                    servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                    yaw_limit=yaw_limit, l_rest_eff=float(sim.rom.L_rest),
                )
                reg_rollouts.append((obs_buf, rew_buf, obs_last))

                next_val = value_net(obs_last)
                advs = [torch.zeros((B,), device=dev) for _ in range(T)]
                gae = torch.zeros((B,), device=dev)
                for t in reversed(range(T)):
                    nv = next_val if t == T - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + 0.99 * nv - val_buf[t]
                    gae = delta + 0.99 * 0.95 * gae
                    advs[t] = gae
                returns = [advs[t] + val_buf[t] for t in range(T)]

                # Subtract per-geometry-variant group baseline (i % 4 shares exact pipe/slope geometry)
                # to eliminate cross-geometry variance while keeping 100% model-free on-policy PPO!
                n_grp = 4 if (B >= 8 and B % 4 == 0) else 1
                ep_adv = torch.zeros_like(ep_obj)
                for g_i in range(n_grp):
                    idx_g = slice(g_i, B, n_grp)
                    sub_o = ep_obj[idx_g]
                    ep_adv[idx_g] = sub_o - sub_o.mean()
                adv_freq = ep_adv / (ep_adv.std() + 1e-6)

                # Blend step-level GAE (group-centered per timestep) with exact episode-level advantage
                adv_t_mat = torch.stack(advs, dim=0)  # [T, B]
                adv_t_cen = torch.zeros_like(adv_t_mat)
                for g_i in range(n_grp):
                    sub_a = adv_t_mat[:, g_i::n_grp]
                    adv_t_cen[:, g_i::n_grp] = sub_a - sub_a.mean(dim=1, keepdim=True)
                adv_t_norm = adv_t_cen / (adv_t_cen.std() + 1e-6)
                adv_blend = 0.5 * adv_t_norm + 0.5 * adv_freq[None, :].expand(T, B)
                adv_r = adv_blend.reshape(-1)
                adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-6)
                obs_all_l.append(torch.cat(obs_buf, dim=0))
                ph_all_l.append(torch.cat(ph_buf, dim=0))
                ramp_all_l.append(torch.cat([torch.full((B,), r, device=dev) for r in ramp_buf], dim=0)[:, None])
                act_all_l.append(torch.cat(act_buf, dim=0))
                old_lp_l.append(torch.cat(logp_buf, dim=0))
                adv_all_l.append(adv_r)
                ret_all_l.append(torch.cat(returns, dim=0))
                freq_z_l.append(freq_z_sample)
                old_lp_f_l.append(old_lp_freq)
                adv_f_l.append(adv_freq)

        obs_all = torch.cat(obs_all_l, dim=0)
        ph_all = torch.cat(ph_all_l, dim=0)
        ramp_all = torch.cat(ramp_all_l, dim=0)
        act_all = torch.cat(act_all_l, dim=0)
        old_lp = torch.cat(old_lp_l, dim=0)
        ret_all = torch.cat(ret_all_l, dim=0)
        freq_z_all = torch.cat(freq_z_l, dim=0)
        old_lp_f_all = torch.cat(old_lp_f_l, dim=0)
        adv_f_all = torch.cat(adv_f_l, dim=0)

        # Iter-1 critic pre-fit: warm up value network before first policy step
        if it == 1:
            for _ in range(12):
                critic_opt.zero_grad(set_to_none=True)
                v_loss = 0.5 * ((value_net(obs_all) - ret_all) ** 2).mean()
                v_loss.backward()
                nn.utils.clip_grad_norm_(value_net.parameters(), 2.0)
                critic_opt.step()
        adv_all = torch.cat(adv_all_l, dim=0)

        pol_gnorm = 0.0
        for _ in range(int(ppo_epochs)):
            actor_opt.zero_grad(set_to_none=True)
            mean_new, _ = policy(obs_all, ph_all, ramp=ramp_all)
            std_new = log_std.exp().clamp(0.03, 0.25)
            dist_new = torch.distributions.Normal(mean_new, std_new)
            new_lp = dist_new.log_prob(act_all).sum(dim=-1)
            ratio = (new_lp - old_lp).exp()
            s1 = ratio * adv_all
            s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_all
            pi_loss = -torch.minimum(s1, s2).mean()

            # Exact on-policy PPO clipped surrogate for gait oscillator frequency logit!
            std_f_new = log_std_freq.exp().clamp(0.04, 0.40)
            dist_f_new = torch.distributions.Normal(policy.freq_logit.expand(freq_z_all.shape[0]), std_f_new.expand(freq_z_all.shape[0]))
            new_lp_f = dist_f_new.log_prob(freq_z_all)
            ratio_f = (new_lp_f - old_lp_f_all).exp()
            pi_loss_f = -torch.minimum(ratio_f * adv_f_all, ratio_f.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_f_all).mean()

            ent = dist_new.entropy().sum(dim=-1).mean() + 0.15 * dist_f_new.entropy().mean()
            loss_actor = pi_loss + 0.35 * pi_loss_f - 0.001 * ent
            loss_actor.backward()
            pol_gnorm = float(nn.utils.clip_grad_norm_(list(policy.parameters()) + [log_std, log_std_freq], 1.0).item())
            actor_opt.step()

            critic_opt.zero_grad(set_to_none=True)
            v_pred = value_net(obs_all)
            v_loss = 0.5 * ((v_pred - ret_all) ** 2).mean()
            v_loss.backward()
            nn.utils.clip_grad_norm_(value_net.parameters(), 2.0)
            critic_opt.step()

        actor_sched.step()

        if (it % 4 == 0) or (it == iters):
            ev = _eval_ppo()
            if ev['loss'] < best_loss:
                best_loss = ev['loss']
                best_metrics = dict(ev)
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        else:
            prev_h = history[-1]
            ev = {
                'loss': prev_h.loss, 'speed_mm_s': prev_h.speed_mm_s, 'cot': prev_h.cot,
                'wall_penalty': prev_h.wall_penalty, 'roll_deg': prev_h.roll_deg,
                'gait_freq_hz': float(policy.gait_freq_hz.item()),
                'cot_tendon': prev_h.cot_tendon, 'cot_shaft': prev_h.cot_shaft,
            }

        history.append(
            CoDesignIterLog(
                iteration=it,
                loss=ev['loss'],
                speed_mm_s=ev['speed_mm_s'],
                cot=ev['cot'],
                wall_penalty=ev['wall_penalty'],
                roll_deg=ev['roll_deg'],
                alpha_t=1.0, alpha_b=1.0, alpha_L=1.0, alpha_W=1.0,
                gait_freq_hz=ev['gait_freq_hz'],
                morph_grad_norm=0.0,
                policy_grad_norm=pol_gnorm,
                elapsed_s=round(time.perf_counter() - t0, 3),
                sim_steps=cum_sim_steps,
                cot_tendon=ev.get('cot_tendon', 0.0),
                cot_shaft=ev.get('cot_shaft', 0.0),
            )
        )

    final_metrics = _eval_ppo()
    if final_metrics['loss'] < best_loss:
        best_loss = final_metrics['loss']
        best_metrics = dict(final_metrics)
        best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    policy.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    return CoDesignResult(
        regime=cfg.regime,
        freeze_morphology=True,
        initial_design=fixed_design,
        final_design=fixed_design,
        best_design=fixed_design,
        initial_metrics=init_metrics,
        final_metrics=final_metrics,
        best_metrics=best_metrics,
        history=history,
        elapsed_s=time.perf_counter() - t0,
        policy_state=best_state,
        method='fixed_cad_ppo',
        total_sim_steps=cum_sim_steps,
    )


# ---------------------------------------------------------------------------
# 9. Fair Baseline 3: True Critic-Based SHAC (Xu et al. ICLR 2022) on Frozen CAD
# ---------------------------------------------------------------------------
def run_fixed_morph_true_shac_baseline(
    cfg: CoDesignConfig,
    *,
    shac_horizon: int = 15,
    gamma: float = 0.99,
    td_lambda: float = 0.95,
    critic_lr: float = 5e-3,
    critic_epochs: int = 4,
    ema_tau: float = 0.05,
) -> CoDesignResult:
    """True Short-Horizon Actor-Critic (SHAC) baseline with ``CoDesignShacCritic``, EMA target, & TD(lambda).

    Morphology is strictly frozen at V9 CAD ``(1, 1, 1, 1)``. Chained short-horizon differentiable
    windows (`shac_horizon`) backpropagate exact physics gradients + terminal ``target_critic(obs_h)``
    bootstrap into ``CoDesignControlPolicy``, while ``CoDesignShacCritic`` fits TD(lambda) returns.
    """
    t0 = time.perf_counter()
    dev = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed) + 202)

    sub_regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = (
        ('open_flat', 'curved_pipe', 'soft_sand')
        if cfg.regime == 'all_terrain'
        else (cfg.regime,)  # type: ignore[assignment]
    )
    sims = {
        r: build_regime_sim(
            r, batch=cfg.batch_per_regime, dt=cfg.dt, device=dev,
            smooth_ift=True, crank_work_mode=cfg.use_crank_work,
        )
        for r in sub_regimes
    }
    eval_sims = {
        r: build_regime_sim(
            r, batch=cfg.batch_per_regime, dt=cfg.dt, device=dev,
            rom=sims[r].rom, smooth_ift=not cfg.eval_real_hardware_nonsmooth,
            crank_work_mode=cfg.use_crank_work,
        )
        for r in sub_regimes
    }

    policy = CoDesignControlPolicy(
        obs_dim=CODESIGN_OBS_DIM,
        hidden_dim=cfg.hidden_dim,
        allow_yaw_wave=(cfg.regime in ('curved_pipe', 'all_terrain')),
    ).to(dev)
    critic = CoDesignShacCritic(obs_dim=CODESIGN_OBS_DIM, hidden_dim=cfg.hidden_dim).to(dev)
    target_critic = CoDesignShacCritic(obs_dim=CODESIGN_OBS_DIM, hidden_dim=cfg.hidden_dim).to(dev)
    target_critic.load_state_dict(critic.state_dict())
    for p in target_critic.parameters():
        p.requires_grad_(False)

    actor_opt = torch.optim.Adam(policy.param_groups(float(cfg.policy_lr)), betas=(0.75, 0.96))
    critic_opt = torch.optim.Adam(critic.parameters(), lr=float(critic_lr), betas=(0.8, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        actor_opt, T_max=max(1, int(cfg.iterations)), eta_min=0.15 * float(cfg.policy_lr)
    )

    fixed_design = MorphologyDesign(1.0, 1.0, 1.0, 1.0)
    fixed_vec = fixed_design.to_tensor(dev)
    weight_n = fixed_design.total_weight_n
    ctrl_dt = float(cfg.substeps_per_step) * float(cfg.dt)
    H = max(5, min(int(shac_horizon), int(cfg.horizon_steps)))
    n_windows = max(1, int(round(float(cfg.horizon_steps) / float(H))))

    @torch.no_grad()
    def _eval_shac() -> dict[str, float]:
        ms = []
        for rname, esim in eval_sims.items():
            _, m, _ = _evaluate_rollout_loss(
                esim, policy, fixed_vec,
                regime_name=rname,
                n_steps=cfg.eval_steps,
                substeps_per_step=cfg.substeps_per_step,
                settle_steps=cfg.settle_steps,
                cfg=cfg,
                differentiable=False,
            )
            ms.append(m)
        return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}

    init_metrics = _eval_shac()
    best_loss = init_metrics['loss']
    best_metrics = dict(init_metrics)
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    history: list[CoDesignIterLog] = [
        CoDesignIterLog(
            iteration=0,
            loss=init_metrics['loss'],
            speed_mm_s=init_metrics['speed_mm_s'],
            cot=init_metrics['cot'],
            wall_penalty=init_metrics['wall_penalty'],
            roll_deg=init_metrics['roll_deg'],
            alpha_t=1.0, alpha_b=1.0, alpha_L=1.0, alpha_W=1.0,
            gait_freq_hz=init_metrics['gait_freq_hz'],
            morph_grad_norm=0.0,
            policy_grad_norm=0.0,
            elapsed_s=0.0,
            sim_steps=0,
            cot_tendon=init_metrics['cot_tendon'],
            cot_shaft=init_metrics['cot_shaft'],
        )
    ]

    cum_sim_steps = 0
    for it in range(1, int(cfg.iterations) + 1):
        obs_critic_all: list[torch.Tensor] = []
        td_targets_all: list[torch.Tensor] = []
        pol_gnorm_acc = 0.0

        # Chained short-horizon SHAC windows across each active regime
        for rname, sim in sims.items():
            B = sim.batch
            sv_min = float(sim.hardware.servo_min_rad) + 0.03
            sv_max = float(sim.hardware.servo_max_rad) - 0.03
            sv_neutral = float(sim.hardware.servo_neutral_rad)
            sv_half_span = 0.5 * (sv_max - sv_min)
            yaw_limit = float(sim.hardware.yaw_action_limit_rad) * 0.90
            sv_step_cap = 1.0 * float(sim.servo_speed_limit_val) * ctrl_dt
            dp10 = assemble_diff_params_10(sim, fixed_vec)
            is_pipe = (rname == 'curved_pipe')
            w_wall_eff, w_roll_eff, w_cot_eff = _regime_weights(cfg, rname)

            with torch.no_grad():
                state_w = build_morph_state0_diff(sim, fixed_vec, settle_steps=cfg.settle_steps, diff_params=dp10).detach()
                phase_w = torch.zeros((B,), device=dev, dtype=torch.float32)
            cum_sim_steps += B * cfg.settle_steps

            for w_idx in range(n_windows):
                actor_opt.zero_grad(set_to_none=True)
                state = state_w.detach()
                phase = phase_w.detach()
                freq_hz = policy.gait_freq_hz
                prev_act: torch.Tensor | None = None

                win_rews: list[torch.Tensor] = []
                win_obs_det: list[torch.Tensor] = []
                disc = 1.0
                ret_diff = torch.zeros((B,), device=dev, dtype=torch.float32)

                for step_in_w in range(H):
                    t_global = w_idx * H + step_in_w
                    t_s = (t_global + 1) * ctrl_dt
                    u_r = min(1.0, t_s / 0.20)
                    ramp = u_r * u_r * (3.0 - 2.0 * u_r)

                    obs = compute_codesign_obs(
                        state, phase,
                        servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                        yaw_limit=yaw_limit, l_rest_eff=float(sim.rom.L_rest),
                    )
                    win_obs_det.append(obs.detach())
                    act, raw_act = policy(obs, phase, ramp=ramp)

                    sv_tgt = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
                    delta_sv = sv_step_cap * torch.tanh((sv_tgt - state.servo) / max(sv_step_cap, 1e-4))
                    servo_des = (state.servo + delta_sv).clamp(sv_min, sv_max)
                    yaw_des = yaw_limit * act[:, 10:]
                    if cfg.action_grad_max_norm > 0.0:
                        servo_des = _GradDecayClamp.apply(servo_des, 1.0, cfg.action_grad_max_norm)
                        yaw_des = _GradDecayClamp.apply(yaw_des, 1.0, cfg.action_grad_max_norm)

                    if is_pipe:
                        s_prev = eval_pipe_arc_progress_torch(state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]

                    _, _, _, next_state, aux = rollout_with_aux(
                        sim, state, servo_des[:, None, :], yaw_des[:, None, :], dp10,
                        substeps_per_step=cfg.substeps_per_step,
                    )
                    if is_pipe:
                        s_next = eval_pipe_arc_progress_torch(next_state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]
                        d_step = s_next - s_prev
                    else:
                        d_step = aux['forward_dist_m']

                    v_step = d_step / ctrl_dt
                    up_z = _quat_up_z_diff(next_state.x[:, :, 3:7]).mean(dim=1)
                    roll_p = (1.0 - up_z).clamp_min(0.0)
                    cur_y = next_state.x[:, :, 1].mean(dim=1)
                    lat_p = torch.zeros_like(roll_p) if is_pipe else (cur_y * cur_y)
                    cot_step = aux['tendon_work'] / (weight_n * max(0.05 / float(H), ctrl_dt * 0.12))
                    act_p = 0.01 * (raw_act * raw_act).mean(dim=-1)
                    if prev_act is not None:
                        act_p = act_p + 0.05 * ((act - prev_act) ** 2).mean(dim=-1)
                    prev_act = act

                    rew_t = (
                        cfg.w_speed * v_step
                        - w_cot_eff * cot_step
                        - w_wall_eff * aux['wall_penalty']
                        - w_roll_eff * roll_p
                        - cfg.w_lat * lat_p
                        - cfg.w_act * act_p
                    ) / float(H)
                    ret_diff = ret_diff + disc * rew_t
                    win_rews.append(rew_t.detach())
                    disc *= float(gamma)

                    state = _decay_clamp_state(next_state, cfg.grad_decay, cfg.state_grad_max_norm)
                    phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz

                cum_sim_steps += B * H * cfg.substeps_per_step
                obs_end = compute_codesign_obs(
                    state, phase,
                    servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                    yaw_limit=yaw_limit, l_rest_eff=float(sim.rom.L_rest),
                )
                # SHAC terminal value bootstrap through differentiable physics state!
                v_term = target_critic(obs_end)
                actor_loss = -(ret_diff + disc * v_term).mean() / float(len(sims) * n_windows)
                actor_loss.backward()

                pol_params = [p for p in policy.parameters() if p.grad is not None]
                for p in pol_params:
                    p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                pol_gnorm_acc += float(nn.utils.clip_grad_norm_(pol_params, cfg.max_grad_norm).item()) if pol_params else 0.0
                actor_opt.step()

                # Compute TD(lambda) critic regression targets over this window
                with torch.no_grad():
                    v_next_boot = target_critic(obs_end.detach())
                    v_preds = [target_critic(o) for o in win_obs_det]
                    g_lam = v_next_boot
                    win_tgts = [torch.zeros((B,), device=dev) for _ in range(H)]
                    for k in reversed(range(H)):
                        v_n = v_next_boot if k == H - 1 else v_preds[k + 1]
                        g_lam = win_rews[k] + float(gamma) * ((1.0 - float(td_lambda)) * v_n + float(td_lambda) * g_lam)
                        win_tgts[k] = g_lam
                    obs_critic_all.append(torch.cat(win_obs_det, dim=0))
                    td_targets_all.append(torch.cat(win_tgts, dim=0))
                    state_w = state.detach()
                    phase_w = phase.detach()

        # Critic TD(lambda) update + EMA target critic sync
        obs_c = torch.cat(obs_critic_all, dim=0)
        tgt_c = torch.cat(td_targets_all, dim=0)
        for _ in range(int(critic_epochs)):
            critic_opt.zero_grad(set_to_none=True)
            v_c = critic(obs_c)
            c_loss = 0.5 * ((v_c - tgt_c) ** 2).mean()
            c_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            critic_opt.step()
        with torch.no_grad():
            for p_t, p in zip(target_critic.parameters(), critic.parameters()):
                p_t.lerp_(p, float(ema_tau))
        sched.step()

        if (it % 6 == 0) or (it == int(cfg.iterations)):
            ev = _eval_shac()
            if ev['loss'] < best_loss:
                best_loss = ev['loss']
                best_metrics = dict(ev)
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        else:
            prev_h = history[-1]
            ev = {
                'loss': prev_h.loss, 'speed_mm_s': prev_h.speed_mm_s, 'cot': prev_h.cot,
                'wall_penalty': prev_h.wall_penalty, 'roll_deg': prev_h.roll_deg,
                'gait_freq_hz': float(policy.gait_freq_hz.item()),
                'cot_tendon': prev_h.cot_tendon, 'cot_shaft': prev_h.cot_shaft,
            }

        history.append(
            CoDesignIterLog(
                iteration=it,
                loss=ev['loss'],
                speed_mm_s=ev['speed_mm_s'],
                cot=ev['cot'],
                wall_penalty=ev['wall_penalty'],
                roll_deg=ev['roll_deg'],
                alpha_t=1.0, alpha_b=1.0, alpha_L=1.0, alpha_W=1.0,
                gait_freq_hz=ev['gait_freq_hz'],
                morph_grad_norm=0.0,
                policy_grad_norm=pol_gnorm_acc / float(len(sims) * n_windows),
                elapsed_s=round(time.perf_counter() - t0, 3),
                sim_steps=cum_sim_steps,
                cot_tendon=ev.get('cot_tendon', 0.0),
                cot_shaft=ev.get('cot_shaft', 0.0),
            )
        )

    final_metrics = _eval_shac()
    policy.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    return CoDesignResult(
        regime=cfg.regime,
        freeze_morphology=True,
        initial_design=fixed_design,
        final_design=fixed_design,
        best_design=fixed_design,
        initial_metrics=init_metrics,
        final_metrics=final_metrics,
        best_metrics=best_metrics,
        history=history,
        elapsed_s=time.perf_counter() - t0,
        policy_state=best_state,
        method='fixed_cad_true_shac',
        total_sim_steps=cum_sim_steps,
    )


# ---------------------------------------------------------------------------
# 10. Fair Baseline 4: Derivative-Free CMA-ES Morphology + CPG Co-Design
# ---------------------------------------------------------------------------
def run_cmaes_codesign_baseline(
    cfg: CoDesignConfig,
    *,
    generations: int | None = None,
    pop_size: int = 16,
    init_sigma: float = 0.35,
) -> CoDesignResult:
    """Derivative-free CMA-ES baseline optimizing 4 morphology scales + CPG control parameters in parallel on GPU.

    Evaluates all ``pop_size`` candidates simultaneously in one GPU-batched ``DiffRomHyperGpu`` rollout per
    generation, then verifies the discovered optimum in the identical exact-FEM real-hardware evaluator.
    """
    t0 = time.perf_counter()
    dev = torch.device(cfg.device)
    rng = np.random.default_rng(int(cfg.seed) + 303)
    gens = int(cfg.iterations if generations is None else generations)
    lam = max(8, int(pop_size))
    mu = lam // 2
    allow_yaw = (cfg.regime in ('curved_pipe', 'all_terrain'))

    sub_regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = (
        ('open_flat', 'curved_pipe', 'soft_sand')
        if cfg.regime == 'all_terrain'
        else (cfg.regime,)  # type: ignore[assignment]
    )
    sims = {
        r: build_regime_sim(
            r, batch=lam, dt=cfg.dt, device=dev,
            smooth_ift=True, crank_work_mode=cfg.use_crank_work,
        )
        for r in sub_regimes
    }

    # Genome layout: [4 morph_logits, 1 freq_logit, 5 seg_amp_logit, 5 seg_phase, 5 seg_bias, (4 yaw_amp)]
    n_dim = 24 if allow_yaw else 20
    init_pol = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=cfg.hidden_dim, allow_yaw_wave=allow_yaw).to(dev)
    init_mp = MorphologyParam(init=MorphologyDesign(), bounds=cfg.bounds).to(dev)

    def _pack_init_vec() -> np.ndarray:
        parts = [
            init_mp.logits.detach().cpu().numpy(),
            np.array([float(init_pol.freq_logit.item())], dtype=np.float64),
            init_pol.seg_amp_logit.detach().cpu().numpy(),
            init_pol.seg_phase.detach().cpu().numpy(),
            init_pol.seg_bias.detach().cpu().numpy(),
        ]
        if allow_yaw:
            parts.append(init_pol.yaw_amp.detach().cpu().numpy())
        return np.concatenate(parts).astype(np.float64)

    def _vec_to_design_and_policy(vec: np.ndarray) -> tuple[MorphologyDesign, CoDesignControlPolicy]:
        v = torch.tensor(vec, device=dev, dtype=torch.float32)
        lo = cfg.bounds.low_tensor(dev)
        hi = cfg.bounds.high_tensor(dev)
        alpha = lo + (hi - lo) * torch.sigmoid(v[:4])
        design = MorphologyDesign.from_tensor(alpha)
        pol = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=cfg.hidden_dim, allow_yaw_wave=allow_yaw).to(dev)
        with torch.no_grad():
            pol.freq_logit.fill_(float(v[4].item()))
            pol.seg_amp_logit.copy_(v[5:10])
            pol.seg_phase.copy_(v[10:15])
            pol.seg_bias.copy_(v[15:20])
            if allow_yaw:
                pol.yaw_amp.copy_(v[20:24])
        return design, pol

    @torch.no_grad()
    def _eval_population_batched(pop_np: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]]]:
        """Evaluate all ``lam`` candidates in ONE parallel GPU rollout per regime (zero Python loop over candidates!)."""
        V = torch.tensor(pop_np, device=dev, dtype=torch.float32)  # [lam, n_dim]
        lo = cfg.bounds.low_tensor(dev)[None, :]
        hi = cfg.bounds.high_tensor(dev)[None, :]
        morph_b = lo + (hi - lo) * torch.sigmoid(V[:, :4])  # [lam, 4]
        freq_lo, freq_hi = init_pol.freq_lo, init_pol.freq_hi
        freq_b = freq_lo + (freq_hi - freq_lo) * torch.sigmoid(V[:, 4])  # [lam]
        amp1_b = torch.sigmoid(V[:, 5:10])                              # [lam, 5]
        ph_seg_b = V[:, 10:15]                                          # [lam, 5]
        bias_b = 0.35 * torch.tanh(V[:, 15:20])                         # [lam, 5]
        yaw_amp_b = 0.65 * torch.tanh(V[:, 20:24]) if allow_yaw else torch.zeros((lam, 4), device=dev)
        yaw_ph0 = init_pol.yaw_phase[None, :]                           # [1, 4]

        ctrl_dt = float(cfg.substeps_per_step) * float(cfg.dt)
        T = int(cfg.horizon_steps)
        dur_s = max(float(T) * ctrl_dt, 1e-6)
        base_bow_m = float(_CANONICAL_V9_SPEC.base_bow_height_m)

        loss_total = torch.zeros((lam,), device=dev, dtype=torch.float32)
        spd_acc = torch.zeros((lam,), device=dev, dtype=torch.float32)
        cot_acc = torch.zeros((lam,), device=dev, dtype=torch.float32)
        wall_acc = torch.zeros((lam,), device=dev, dtype=torch.float32)
        roll_acc = torch.zeros((lam,), device=dev, dtype=torch.float32)

        for rname, sim in sims.items():
            is_pipe = (rname == 'curved_pipe')
            sv_min = float(sim.hardware.servo_min_rad) + 0.03
            sv_max = float(sim.hardware.servo_max_rad) - 0.03
            sv_neutral = float(sim.hardware.servo_neutral_rad)
            sv_half_span = 0.5 * (sv_max - sv_min)
            yaw_limit = float(sim.hardware.yaw_action_limit_rad) * 0.90
            sv_step_cap = 1.0 * float(sim.servo_speed_limit_val) * ctrl_dt

            dp10 = assemble_diff_params_10(sim, morph_b)
            state = build_morph_state0_diff(sim, morph_b, settle_steps=cfg.settle_steps, diff_params=dp10)
            phase = torch.zeros((lam,), device=dev, dtype=torch.float32)

            vprog = torch.zeros((lam,), device=dev, dtype=torch.float32)
            work = torch.zeros((lam,), device=dev, dtype=torch.float32)
            wall = torch.zeros((lam,), device=dev, dtype=torch.float32)
            roll = torch.zeros((lam,), device=dev, dtype=torch.float32)
            lat = torch.zeros((lam,), device=dev, dtype=torch.float32)
            act_p = torch.zeros((lam,), device=dev, dtype=torch.float32)
            min_bz = torch.full((lam,), 1.0, device=dev, dtype=torch.float32)
            prev_a: torch.Tensor | None = None

            for t in range(T):
                t_s = (t + 1) * ctrl_dt
                u_r = min(1.0, t_s / 0.20)
                ramp = u_r * u_r * (3.0 - 2.0 * u_r)

                wave = bias_b + ramp * amp1_b * torch.sin(phase[:, None] + ph_seg_b)
                sv_cpg = torch.stack((wave, wave), dim=-1).reshape(lam, 10)
                yw_cpg = ramp * yaw_amp_b * torch.sin(phase[:, None] + yaw_ph0) if allow_yaw else torch.zeros((lam, 4), device=dev)
                raw = torch.cat((sv_cpg, yw_cpg), dim=-1)
                act = torch.tanh(raw)

                sv_tgt = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
                d_sv = sv_step_cap * torch.tanh((sv_tgt - state.servo) / max(sv_step_cap, 1e-4))
                sv_des = (state.servo + d_sv).clamp(sv_min, sv_max)
                yw_des = yaw_limit * act[:, 10:]

                if is_pipe:
                    s_prev = eval_pipe_arc_progress_torch(state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]
                _, _, _, next_state, aux = rollout_with_aux(
                    sim, state, sv_des[:, None, :], yw_des[:, None, :], dp10, substeps_per_step=cfg.substeps_per_step
                )
                if is_pipe:
                    s_next = eval_pipe_arc_progress_torch(next_state.x[:, :, :2].mean(dim=1, keepdim=True), sim.pipe_cfg)[:, 0]
                    d_fwd = s_next - s_prev
                else:
                    d_fwd = aux['forward_dist_m']
                vprog = vprog + d_fwd / ctrl_dt
                work = work + aux['tendon_work']
                wall = wall + aux['wall_penalty']
                up_z = _quat_up_z_diff(next_state.x[:, :, 3:7]).mean(dim=1)
                roll = roll + (1.0 - up_z).clamp_min(0.0)
                bz = next_state.x[:, :, 2].amin(dim=1) - 0.049 - base_bow_m * morph_b[:, 1]
                min_bz = torch.minimum(min_bz, bz)
                if not is_pipe:
                    lat = lat + next_state.x[:, :, 1].mean(dim=1).square()
                ap = 0.01 * raw.square().mean(dim=-1)
                if prev_a is not None:
                    ap = ap + 0.05 * (act - prev_a).square().mean(dim=-1)
                act_p = act_p + ap
                prev_a = act
                state = next_state
                phase = phase + (2.0 * math.pi * ctrl_dt) * freq_b

            spd = vprog / float(T)
            dist_i = spd * dur_s
            w_n = compute_effective_total_mass_diff(sim, dp10) * 9.81
            cot_b = work / (w_n * torch.sqrt(torch.relu(dist_i).square() + 0.05 ** 2))
            stress_b = _differentiable_bending_stress_mpa(morph_b)
            s_pen = cfg.w_stress * torch.relu(stress_b - float(cfg.stress_allow_mpa)).square()
            b_pen = cfg.w_belly * torch.relu(float(cfg.min_belly_clearance_m) - min_bz).square()
            w_wall_eff, w_roll_eff, w_cot_eff = _regime_weights(cfg, rname)

            lr = (
                -cfg.w_speed * spd
                + w_cot_eff * cot_b
                + w_wall_eff * (wall / float(T))
                + w_roll_eff * (roll / float(T))
                + cfg.w_lat * (lat / float(T))
                + cfg.w_act * (act_p / float(T))
                + s_pen + b_pen
            )
            lr = torch.nan_to_num(lr, nan=1e3, posinf=1e3, neginf=1e3)
            loss_total = loss_total + lr / float(len(sims))
            spd_acc = spd_acc + (spd * 1000.0) / float(len(sims))
            cot_acc = cot_acc + cot_b / float(len(sims))
            wall_acc = wall_acc + (wall / float(T)) / float(len(sims))
            roll_acc = roll_acc + torch.rad2deg(torch.acos((1.0 - roll / float(T)).clamp(-1.0, 1.0))) / float(len(sims))

        losses_np = loss_total.detach().cpu().numpy().astype(np.float64)
        infos = [
            {
                'loss': float(losses_np[k]),
                'speed_mm_s': float(spd_acc[k].item()),
                'cot': float(cot_acc[k].item()),
                'wall_penalty': float(wall_acc[k].item()),
                'roll_deg': float(roll_acc[k].item()),
                'gait_freq_hz': float(freq_b[k].item()),
            }
            for k in range(lam)
        ]
        return losses_np, infos

    # Hansen CMA-ES state initialization
    mean = _pack_init_vec()
    sigma = float(init_sigma)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
    weights /= np.sum(weights)
    mu_eff = 1.0 / np.sum(weights * weights)
    c_sigma = (mu_eff + 2.0) / (n_dim + mu_eff + 5.0)
    d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n_dim + 1.0)) - 1.0) + c_sigma
    c_c = (4.0 + mu_eff / n_dim) / (n_dim + 4.0 + 2.0 * mu_eff / n_dim)
    c_1 = 2.0 / ((n_dim + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n_dim + 2.0) ** 2 + mu_eff))
    chi_n = math.sqrt(n_dim) * (1.0 - 1.0 / (4.0 * n_dim) + 1.0 / (21.0 * n_dim * n_dim))

    p_sigma = np.zeros(n_dim, dtype=np.float64)
    p_c = np.zeros(n_dim, dtype=np.float64)
    C = np.eye(n_dim, dtype=np.float64)

    init_design = MorphologyDesign()
    init_metrics, _ = evaluate_design_exact_fem(
        init_design, init_pol, regimes=sub_regimes, cfg=cfg,
        smooth_ift=not cfg.eval_real_hardware_nonsmooth, device=dev,
    )
    best_vec = mean.copy()
    best_fit_loss = float('inf')
    history: list[CoDesignIterLog] = [
        CoDesignIterLog(
            iteration=0,
            loss=init_metrics['loss'],
            speed_mm_s=init_metrics['speed_mm_s'],
            cot=init_metrics['cot'],
            wall_penalty=init_metrics['wall_penalty'],
            roll_deg=init_metrics['roll_deg'],
            alpha_t=1.0, alpha_b=1.0, alpha_L=1.0, alpha_W=1.0,
            gait_freq_hz=init_metrics['gait_freq_hz'],
            morph_grad_norm=0.0, policy_grad_norm=0.0, elapsed_s=0.0, sim_steps=0,
            cot_tendon=init_metrics['cot_tendon'], cot_shaft=init_metrics['cot_shaft'],
        )
    ]

    sim_steps_per_gen = len(sims) * lam * (cfg.settle_steps + cfg.horizon_steps * cfg.substeps_per_step)
    cum_sim_steps = 0

    for g in range(1, gens + 1):
        eigvals, B_mat = np.linalg.eigh(0.5 * (C + C.T))
        eigvals = np.maximum(eigvals, 1e-8)
        D_vec = np.sqrt(eigvals)
        inv_sqrt_C = B_mat @ np.diag(1.0 / D_vec) @ B_mat.T

        Z = rng.standard_normal((lam, n_dim))
        Y = (Z * D_vec[None, :]) @ B_mat.T
        X = mean[None, :] + sigma * Y
        X[:, :4] = np.clip(X[:, :4], -4.5, 4.5)
        X[:, 4] = np.clip(X[:, 4], -4.0, 4.0)

        losses_g, infos_g = _eval_population_batched(X)
        cum_sim_steps += sim_steps_per_gen
        order = np.argsort(losses_g)
        top_idx = order[:mu]

        if losses_g[order[0]] < best_fit_loss:
            best_fit_loss = float(losses_g[order[0]])
            best_vec = X[order[0]].copy()

        old_mean = mean.copy()
        mean = np.sum(weights[:, None] * X[top_idx], axis=0)
        y_w = (mean - old_mean) / max(sigma, 1e-8)

        p_sigma = (1.0 - c_sigma) * p_sigma + math.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * (inv_sqrt_C @ y_w)
        norm_ps = float(np.linalg.norm(p_sigma))
        h_sig = 1.0 if (norm_ps / math.sqrt(1.0 - (1.0 - c_sigma) ** (2 * g)) < (1.4 + 2.0 / (n_dim + 1.0)) * chi_n) else 0.0
        p_c = (1.0 - c_c) * p_c + h_sig * math.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w

        Y_sel = (X[top_idx] - old_mean[None, :]) / max(sigma, 1e-8)
        C = (
            (1.0 - c_1 - c_mu) * C
            + c_1 * (np.outer(p_c, p_c) + (1.0 - h_sig) * c_c * (2.0 - c_c) * C)
            + c_mu * ((Y_sel * weights[:, None]).T @ Y_sel)
        )
        sigma = float(np.clip(sigma * math.exp((c_sigma / d_sigma) * (norm_ps / chi_n - 1.0)), 0.03, 1.5))

        d_best_g, _ = _vec_to_design_and_policy(X[order[0]])
        bi = infos_g[int(order[0])]
        history.append(
            CoDesignIterLog(
                iteration=g,
                loss=bi['loss'],
                speed_mm_s=bi['speed_mm_s'],
                cot=bi['cot'],
                wall_penalty=bi['wall_penalty'],
                roll_deg=bi['roll_deg'],
                alpha_t=d_best_g.alpha_t,
                alpha_b=d_best_g.alpha_b,
                alpha_L=d_best_g.alpha_L,
                alpha_W=d_best_g.alpha_W,
                gait_freq_hz=bi['gait_freq_hz'],
                morph_grad_norm=0.0,
                policy_grad_norm=0.0,
                elapsed_s=round(time.perf_counter() - t0, 3),
                sim_steps=cum_sim_steps,
            )
        )

    best_design, best_pol = _vec_to_design_and_policy(best_vec)
    best_metrics, _ = evaluate_design_exact_fem(
        best_design, best_pol, regimes=sub_regimes, cfg=cfg,
        smooth_ift=not cfg.eval_real_hardware_nonsmooth, device=dev,
    )
    final_design, final_pol = _vec_to_design_and_policy(mean)
    final_metrics, _ = evaluate_design_exact_fem(
        final_design, final_pol, regimes=sub_regimes, cfg=cfg,
        smooth_ift=not cfg.eval_real_hardware_nonsmooth, device=dev,
    )
    if final_metrics['loss'] < best_metrics['loss']:
        best_design, best_pol, best_metrics = final_design, final_pol, dict(final_metrics)

    best_state = {k: v.detach().cpu().clone() for k, v in best_pol.state_dict().items()}
    return CoDesignResult(
        regime=cfg.regime,
        freeze_morphology=False,
        initial_design=init_design,
        final_design=final_design,
        best_design=best_design,
        initial_metrics=init_metrics,
        final_metrics=final_metrics,
        best_metrics=best_metrics,
        history=history,
        elapsed_s=time.perf_counter() - t0,
        policy_state=best_state,
        method='cmaes_codesign',
        total_sim_steps=cum_sim_steps,
    )


# ---------------------------------------------------------------------------
# 11. Analytical IFT vs Central Finite-Difference Morphology Gradient Check
# ---------------------------------------------------------------------------
def verify_morphology_ift_gradients(
    *,
    regimes: tuple[Literal['open_flat', 'curved_pipe', 'soft_sand'], ...] = ('open_flat', 'curved_pipe', 'soft_sand'),
    n_steps: int = 1,
    substeps_per_step: int = 1,
    eps: float = 5e-4,
    use_mf_local_rom: bool = True,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Compare analytical GPU reverse-mode IFT morphology gradients vs Central Finite Differences.

    When ``use_mf_local_rom=True`` (default), verifies the upgraded FEM-fitted Multi-Fidelity
    Trust-Region directional VJP kernel (``dK0_u``, ``dK0_std``, ``dcoef_nl``, parabolic arc-length
    mass, wheel parallel-axis inertia ``dI_w``, eccentric-crank tendon + yaw shaft work, and
    ``r_plate_min = 74 mm``).
    """
    dev = torch.device(device)
    report: dict[str, Any] = {}

    pack_cache: dict[tuple[float, float, float, float], MfRomTangentPack] = {}
    hw_mf_base = _base_v9_hardware('soft_soil', smooth_ift=True)

    for rname in regimes:
        sim = build_regime_sim(rname, batch=1, dt=0.001, device=dev, smooth_ift=True, crank_work_mode=True)
        if rname == 'open_flat':
            base_m = torch.tensor([1.05, 1.25, 1.03, 1.07], device=dev, dtype=torch.float32)
            sim.ground_geom[0] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
            sim.mark_params_dirty()
        elif rname == 'curved_pipe':
            base_m = torch.tensor([1.06, 1.12, 1.03, 1.08], device=dev, dtype=torch.float32)
            pcfg = make_bend90_pipe(x_entry=0.25, x_bend=-0.45, R_bend=0.45, r_in=0.104, bend_sgn=1.0, k_wall=3200.0)
            sim.pipe_cfg[0] = torch.tensor(pcfg, device=dev, dtype=torch.float32)
            sim.mark_params_dirty()
        else:
            base_m = torch.tensor([1.05, 1.14, 1.03, 1.08], device=dev, dtype=torch.float32)
            sim.ground_geom[0] = torch.tensor([0.015, -0.020, 0.0012, 6.0, 7.0], device=dev, dtype=torch.float32)
            sim.mark_params_dirty()

        if use_mf_local_rom:
            a0_key = (1.04, 1.12, 1.02, 1.05)
            if a0_key not in pack_cache:
                pack_cache[a0_key] = fit_mf_local_rom_tangents(hw_mf_base, alpha0=a0_key, delta=(0.04, 0.04, 0.04), device=dev, use_cache=True)
            sim.set_mf_local_rom(pack_cache[a0_key], crank_work_mode=True, r_plate_min=0.074)

        dp_base = sim.default_diff_params(include_morph=True)
        dp_base[:, 0] = 0.28 if rname != 'curved_pipe' else 0.30
        dp_base[:, 6:10] = base_m[None, :]

        with torch.no_grad():
            st_w = sim.initial_state(settle_steps=260)
            sv_w = torch.tensor(
                [[[1.75, 1.35, 1.80, 1.30, 1.70, 1.40, 1.85, 1.25, 1.75, 1.35]]],
                device=dev, dtype=torch.float32,
            )
            yw_w = torch.tensor([[[0.26, -0.22, 0.24, -0.20]]], device=dev, dtype=torch.float32)
            _, _, _, st_w = sim.rollout_diff(st_w, sv_w, yw_w, substeps_per_step=35)
            st_w = st_w.detach()
            if rname == 'open_flat':
                st_w.x[:, :, 2] -= 0.025
            elif rname == 'curved_pipe':
                st_w.x[:, :, 1] += 0.032

        T = int(n_steps)
        sv_seq = (st_w.servo[:, None, :] + 0.008 * torch.linspace(1.0, float(T), T, device=dev)[None, :, None]).contiguous()
        yw_seq = torch.tensor([[[0.28, -0.24, 0.20, -0.26]]], device=dev, dtype=torch.float32).expand(1, T, 4).contiguous()
        w_v = torch.linspace(0.5, 2.0, 60, device=dev, dtype=torch.float32).view(1, 1, 10, 6)

        with torch.no_grad():
            _, vt0, svt0, _, met0 = sim.rollout_diff(
                st_w, sv_seq, yw_seq, dp_base, substeps_per_step=int(substeps_per_step), return_metrics=True,
            )

        def _eval_obj(m_vec: torch.Tensor) -> torch.Tensor:
            dp10 = sim.pack_diff_params(dp_base[:, :6], morph_params=m_vec[None, :])
            _, vt, svt, _, met = sim.rollout_diff(
                st_w, sv_seq, yw_seq, dp10, substeps_per_step=int(substeps_per_step), return_metrics=True,
            )
            wall_w = 0.50 if rname == 'curved_pipe' else 0.0
            return (
                ((vt - vt0) * w_v).sum()
                + 2.0 * (svt - svt0).sum()
                + 15.0 * (met.work - met0.work).sum()
                + wall_w * (met.wall_energy - met0.wall_energy).sum()
            )

        m_ad = base_m.clone().detach().requires_grad_(True)
        loss_ad = _eval_obj(m_ad)
        loss_ad.backward()
        g_ift = m_ad.grad.detach().cpu().numpy().astype(np.float64)

        g_fd = np.zeros(4, dtype=np.float64)
        with torch.no_grad():
            for j in range(4):
                mp = base_m.clone(); mp[j] += float(eps)
                mm = base_m.clone(); mm[j] -= float(eps)
                g_fd[j] = float((_eval_obj(mp).item() - _eval_obj(mm).item()) / (2.0 * float(eps)))

        denom = max(float(np.linalg.norm(g_ift) * np.linalg.norm(g_fd)), 1e-12)
        cos_sim = float(np.dot(g_ift, g_fd) / denom)
        rel_err = [
            float(abs(g_ift[j] - g_fd[j]) / max(abs(g_fd[j]), abs(g_ift[j]), 1e-8))
            for j in range(4)
        ]
        report[rname] = {
            'mode': 'mf_tr_fem_vjp' if use_mf_local_rom else 'legacy_scalar',
            'param_names': list(MORPH_PARAM_NAMES),
            'grad_ift': [float(v) for v in g_ift],
            'grad_fd': [float(v) for v in g_fd],
            'cosine_similarity': cos_sim,
            'rel_err_per_param': rel_err,
            'max_rel_err': float(max(rel_err)),
        }
    return report


# ---------------------------------------------------------------------------
# 12. Independent 610-Node FP64 Corotational FEM Dynamic Verification
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_morphology_in_full_fem(
    design: MorphologyDesign,
    policy: CoDesignControlPolicy,
    *,
    regime: Literal['open_flat', 'curved_pipe', 'soft_sand'] = 'soft_sand',
    duration_s: float = 2.0,
    substeps_per_step: int = 20,
    obs_delay_ticks: int = 0,
    settle_steps: int = 80,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Independent closed-loop dynamic verification in full 610-node FP64 Corotational Beam FEM (``GPUCore``).

    Solves all 640 Euler-Bernoulli beam elements directly in FP64 (zero ROM approximation) with real
    V9 hardware deadband & yaw stiction (plus optional UART transport latency ``obs_delay_ticks``).
    """
    from serpworm.physics.fused_cuda import is_available as fused_cuda_ok
    from serpworm.physics.gpu_core import GPUCore

    t0 = time.perf_counter()
    dev = torch.device(device)
    terrain: Literal['hard', 'soft_soil'] = 'soft_soil' if regime == 'soft_sand' else 'hard'
    spec = design.to_spec(terrain=terrain, smooth_ift=False)
    hw = spec.to_hardware_config()
    hw.strip_node_contact = True

    ps = 'fused_cuda' if (dev.type == 'cuda' and fused_cuda_ok()) else 'segment_lu'
    core = GPUCore(
        5, 1, dt=0.001, device=str(dev), plate_solver=ps,
        hardware=hw, elements_per_strip=16, ground_contact=True,
    )
    if regime == 'curved_pipe':
        pcfg = make_bend90_pipe(
            x_entry=0.12, x_bend=-0.52, R_bend=0.46, r_in=0.110,
            bend_sgn=1.0, L_exit=1.15, y0=0.0, z_center=0.112, k_wall=2600.0,
        )
        core.pipe_cfg[0] = torch.tensor(pcfg, device=dev, dtype=torch.float64)
    elif regime == 'soft_sand':
        core.ground_geom[0] = torch.tensor([0.0, 0.030, 0.0010, 8.0, 7.0], device=dev, dtype=torch.float64)

    pol = policy.to(dev).eval()
    sv_min = float(hw.servo_min_rad) + 0.03
    sv_max = float(hw.servo_max_rad) - 0.03
    sv_neutral = float(hw.servo_neutral_rad)
    sv_half_span = 0.5 * (sv_max - sv_min)
    yaw_limit = float(hw.yaw_action_limit_rad) * 0.90
    ctrl_dt = float(substeps_per_step) * 0.001
    sv_step_cap = float(hw.servo_speed_limit_rad_s) * ctrl_dt

    # Settle identically to DiffRomHyperGpu
    drop_n = min(40, int(settle_steps) // 3)
    core.target.zero_()
    core.yaw.zero_()
    core.advance_steps(drop_n)
    core.target.fill_(sv_neutral)
    core.advance_steps(int(settle_steps) - drop_n)

    is_pipe = (regime == 'curved_pipe')
    x_start_com = core.x[:, :10, :3].mean(dim=1).float()
    if is_pipe:
        s_start = eval_pipe_arc_progress_torch(x_start_com[:, None, :2], core.pipe_cfg.float())[:, 0]

    n_steps = max(1, int(round(float(duration_s) / ctrl_dt)))
    phase = torch.zeros((1,), device=dev, dtype=torch.float32)
    freq_hz = float(pol.gait_freq_hz.item())
    work_tendon = 0.0
    work_yaw = 0.0
    min_strip_z = 1.0
    prev_sv = core.servo.float().clone()
    prev_yw = compute_yaw_angles_diff(core.x[:, :10].float())
    delay_k = max(0, int(obs_delay_ticks))
    obs_queue: list[tuple[torch.Tensor, torch.Tensor]] = []

    for t in range(n_steps):
        t_s = (t + 1) * ctrl_dt
        u_r = min(1.0, t_s / 0.20)
        ramp = u_r * u_r * (3.0 - 2.0 * u_r)

        st_view = DiffRomState(
            x=core.x[:, :10].float(),
            v=core.v[:, :10].float(),
            servo=core.servo.float(),
            tension=core.tension.reshape(1, 20).float(),
            spin=core.spin.reshape(1, 20).float(),
            mem=core.memory.reshape(1, 20, 3).float(),
            rplay=core.ratchet_play.reshape(1, 20).float(),
            sink=core.soil_sinkage.reshape(1, 20).float(),
        )
        obs_now = compute_codesign_obs(
            st_view, phase,
            servo_neutral=sv_neutral, servo_half_span=sv_half_span,
            yaw_limit=yaw_limit, l_rest_eff=float(spec.strip_chord_m),
        )
        if delay_k > 0:
            obs_queue.append((obs_now, phase.clone()))
            obs_in, ph_in = obs_queue[0] if len(obs_queue) <= delay_k else obs_queue.pop(0)
        else:
            obs_in, ph_in = obs_now, phase
        act, _ = pol(obs_in, ph_in, ramp=ramp)
        sv_tgt = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
        d_sv = sv_step_cap * torch.tanh((sv_tgt - st_view.servo) / max(sv_step_cap, 1e-4))
        sv_des = (st_view.servo + d_sv).clamp(sv_min, sv_max)
        yw_des = yaw_limit * act[:, 10:]

        core.target.copy_(sv_des.double())
        core.yaw.copy_(yw_des.double())
        for _ in range(int(substeps_per_step)):
            core.advance_steps(1)
            cur_sv = core.servo.float()
            lev = _crank_lever_torch(
                0.5 * (cur_sv + prev_sv),
                horn_r=float(core.horn_radius), guide_d=float(core.guide_dist),
                crank_mode=bool(core.tendon_crank_mode),
            )
            ten_p = core.tension.reshape(1, 10, 2).float().sum(dim=-1).clamp_min(0.0)
            work_tendon += float((ten_p * (cur_sv - prev_sv).abs() * lev).sum().item())
            prev_sv = cur_sv
            cur_yw = compute_yaw_angles_diff(core.x[:, :10].float())
            tau_y = (float(hw.yaw_kp_nm_rad) * (yw_des - cur_yw)).clamp(-float(hw.yaw_torque_limit_nm), float(hw.yaw_torque_limit_nm))
            work_yaw += float((tau_y.abs() * (cur_yw - prev_yw).abs()).sum().item())
            prev_yw = cur_yw
            min_strip_z = min(min_strip_z, float(core.x[0, 10:, 2].amin().item()))

        phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz

    x_end_com = core.x[:, :10, :3].mean(dim=1).float()
    if is_pipe:
        s_end = eval_pipe_arc_progress_torch(x_end_com[:, None, :2], core.pipe_cfg.float())[:, 0]
        dist_m = float((s_end - s_start).item())
    else:
        dist_m = float((x_start_com[0, 0] - x_end_com[0, 0]).item())

    dur_eff = n_steps * ctrl_dt
    work_tot = work_tendon + work_yaw
    weight_n = float(core.total_mass().item() * 9.81) if hasattr(core, 'total_mass') else float(spec.total_weight_n)
    cot_tot = work_tot / (weight_n * max(dist_m, 0.05))
    return {
        'regime': regime,
        'solver': 'GPUCore_610node_FP64_FEM',
        'spec_hash': spec.spec_hash,
        'morph': design.as_dict(),
        'duration_s': round(dur_eff, 3),
        'dist_m': round(dist_m, 4),
        'speed_mm_s': round(dist_m / max(dur_eff, 1e-6) * 1000.0, 2),
        'work_j': round(work_tot, 4),
        'work_tendon_j': round(work_tendon, 4),
        'work_yaw_j': round(work_yaw, 4),
        'cot': round(cot_tot, 4),
        'cot_tendon': round(work_tendon / (weight_n * max(dist_m, 0.05)), 4),
        'cot_shaft': round(work_yaw / (weight_n * max(dist_m, 0.05)), 4),
        'weight_n': round(weight_n, 4),
        'min_strip_belly_z_mm': round(min_strip_z * 1000.0, 2),
        'finite': bool(torch.isfinite(core.x).all().item() and torch.isfinite(core.v).all().item()),
        'wall_time_s': round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 13. Morphology-Aware 610-Node Reconstruction & 393k Pure-MPM Cross-Validation
# ---------------------------------------------------------------------------
def reconstruct_morph_x610(
    x10: torch.Tensor,
    rom_core_or_diff: Any,
    strip_nodes: torch.Tensor,
    morph: MorphologyDesign,
    *,
    bow0_base: float | None = None,
    z_floor_clamp: float | None = None,
) -> torch.Tensor:
    """Reconstruct exact 610-node CAD + 40-spring-steel-ribbon pose for arbitrary ``MorphologyDesign``."""
    B = x10.shape[0]
    dev = x10.device
    dt_t = x10.dtype

    p_even = x10[:, 0::2, :3]
    q_even = x10[:, 0::2, 3:7]
    p_odd = x10[:, 1::2, :3]
    q_odd = x10[:, 1::2, 3:7]

    rom_obj = rom_core_or_diff.rom
    t_p0 = rom_obj.t_p0.to(device=dev, dtype=dt_t)
    t_p1 = rom_obj.t_p1.to(device=dev, dtype=dt_t)
    q_sr = rom_obj.q_sr.to(device=dev, dtype=dt_t)
    spec = morph.to_spec()
    L_rest_eff = float(spec.strip_chord_m)
    bow0_eff = float(spec.bow_height_m) if bow0_base is None else float(bow0_base) * float(morph.alpha_b)

    _, _, Rmid, _ = strip_kinematics_torch(
        p_even, q_even, p_odd, q_odd, t_p0, t_p1, q_sr, L_rest_eff,
    )
    R0 = quat_to_mat(q_even)
    R1 = quat_to_mat(q_odd)
    P0 = (p_even[:, :, None, :] + (R0[:, :, None, :, :] @ t_p0[None, None, :, :, None])[..., 0]).reshape(B, 40, 3)
    P16 = (p_odd[:, :, None, :] + (R1[:, :, None, :, :] @ t_p1[None, None, :, :, None])[..., 0]).reshape(B, 40, 3)

    chord = P16 - P0
    d2 = (chord * chord).sum(dim=-1, keepdim=True)
    d = torch.sqrt(d2.clamp_min(1e-10))
    ex = chord / d
    rad_raw = Rmid[..., :, 1].reshape(B, 40, 3)
    rad_orth = rad_raw - (rad_raw * ex).sum(dim=-1, keepdim=True) * ex
    e_rad = rad_orth / torch.linalg.vector_norm(rad_orth, dim=-1, keepdim=True).clamp_min(1e-9)

    S2_arc = L_rest_eff * L_rest_eff + (16.0 / 3.0) * (bow0_eff * bow0_eff)
    min_b = 0.012 * float(morph.alpha_b)
    max_b = 0.088 * float(morph.alpha_b)
    bow = torch.sqrt(((3.0 / 16.0) * (S2_arc - d2).clamp_min(0.0)).clamp_min(min_b * min_b)).clamp_max(max_b)

    u = torch.linspace(1.0 / 16.0, 15.0 / 16.0, 15, device=dev, dtype=dt_t).view(1, 1, 15, 1)
    arch = 4.0 * u * (1.0 - u)
    pts_int = (1.0 - u) * P0[:, :, None, :] + u * P16[:, :, None, :] + (arch * bow[:, :, None, :]) * e_rad[:, :, None, :]
    if z_floor_clamp is not None:
        pts_int[..., 2] = pts_int[..., 2].clamp_min(float(z_floor_clamp))

    out = torch.zeros((B, 610, 7), device=dev, dtype=dt_t)
    out[:, :10, :] = x10
    out[:, 10:, 6] = 1.0
    int_ids = strip_nodes[:, 1:16].reshape(-1).long()
    out[:, int_ids, :3] = pts_int.reshape(B, 600, 3)

    seg_front_q = x10[:, 0::2, 3:7].repeat_interleave(8, dim=1)
    seg_back_q = x10[:, 1::2, 3:7].repeat_interleave(8, dim=1)
    dot_q = (seg_front_q * seg_back_q).sum(dim=-1, keepdim=True)
    seg_back_q = torch.where(dot_q < 0.0, -seg_back_q, seg_back_q)
    q_int = (1.0 - u) * seg_front_q[:, :, None, :] + u * seg_back_q[:, :, None, :]
    q_int = q_int / torch.linalg.vector_norm(q_int, dim=-1, keepdim=True).clamp_min(1e-9)
    out[:, int_ids, 3:7] = q_int.reshape(B, 600, 4)
    return out


def apply_morphology_to_mpm_task(
    task: Any,
    morph: MorphologyDesign,
) -> None:
    """Apply exact V9 ``SerpWormMorphologySpec`` (fresh FEM ROM, asymmetric plate masses, wheel track, chord) to a live MPM task."""
    spec = morph.to_spec(terrain='soft_soil', smooth_ift=False)
    hw = spec.to_hardware_config()
    rom: RomCore = task.rom
    dev = task.device

    # 1. Install freshly FEM-fitted SteelStripROM for exact (alpha_t, alpha_b, alpha_L)
    fresh_rom = fit_steel_strip_rom(hw, device=dev, use_cache=True)
    rom.rom = fresh_rom
    rom._K0_std = fresh_rom.K0_std.to(device=dev, dtype=torch.float32).contiguous()
    rom._K0_u = fresh_rom.K0_u.to(device=dev, dtype=torch.float32).contiguous()
    rom._coef_nl = fresh_rom.coef_nl.to(device=dev, dtype=torch.float32).contiguous()
    rom._bow_coef = fresh_rom.bow_coef.to(device=dev, dtype=torch.float32).contiguous()
    rom._bow_q_coef = fresh_rom.bow_q_coef.to(device=dev, dtype=torch.float32).contiguous()

    # 2. Exact V9 asymmetric 10-plate masses + parabolic arc-length steel mass
    pm = torch.tensor(spec.plate_total_masses_kg, device=dev, dtype=torch.float32)
    rom.plate_masses_base.copy_(pm)
    rom.plate_masses.copy_(pm[None, :].expand(task.batch, 10))
    task._couple_mass = (rom.plate_masses * rom.mass_scale[:, None]).contiguous()
    task.robot_weight_n = float((rom.plate_masses[0] * rom.mass_scale[0]).sum().item() * 9.81)
    if hasattr(task, 'spec_hash'):
        task.spec_hash = spec.spec_hash

    # 3. Wheel track scaling (exact mounts + MPM tire OBB offsets)
    base_mounts = torch.as_tensor(task._topo['wheel_mounts'], device=dev, dtype=torch.float32).clone()
    base_mounts[:, :, 1] *= float(morph.alpha_W)
    rom.mounts = base_mounts.contiguous()
    task._local_box_offsets = rom.mounts.clone()
    task._local_box_offsets[:, :, 2] += float(task.cfg.wheel_half_extents[2]) - 0.018
    task._local_box_offsets = task._local_box_offsets.contiguous()

    # 4. Exact segment chord spacing & tendon slack
    rom.env_dynamics[:, 4] = float(hw.tendon_slack_m)
    rest_x = torch.as_tensor(task._topo['rest'][:10], device=dev, dtype=torch.float32).clone()
    dx_seg = -float(spec.intra_plate_spacing_m)
    conn_arm = float(spec.conn_arm_m)
    cur_x = 0.0
    rest_x[0, 0] = 0.0
    for i in range(1, 10):
        cur_x += dx_seg if (i % 2 == 1) else -conn_arm
        rest_x[i, 0] = cur_x
    nose_target = float(task._topo['rest'][9, 0])
    shift_x = nose_target - float(rest_x[9, 0].item())
    max_tail_x = float(task.cfg.sand_x_range[1]) - 0.06
    if float(rest_x[0, 0].item()) + shift_x > max_tail_x:
        shift_x = max_tail_x - float(rest_x[0, 0].item())
    rest_x[:, 0] += shift_x
    rom.rest.copy_(rest_x[None, :, :].expand(task.batch, 10, 7))

    # 5. Exact arch bow height for 610-node reconstruction & belly-clearance telemetry
    task._bow0 = float(spec.bow_height_m)
    w_rest = rom.rest[0, :, None, :3] + quat_rotate(
        rom.rest[0, :, None, 3:7].expand(10, 2, 4), rom.mounts
    )
    task._rest_wheel_bot_z = float(w_rest[:, :, 2].mean().item() - 0.018)
    task.reset()


def cross_validate_in_mpm_sand(
    morph: MorphologyDesign,
    policy: CoDesignControlPolicy,
    *,
    duration_s: float = 6.0,
    fps: int = 30,
    ctrl_hz: float = 50.0,
    obs_delay_ticks: int = 0,
    fast_mode: bool = False,
    record_frames: bool = False,
    grid_origin_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    device: str = 'cuda',
) -> dict[str, Any]:
    """Zero-shot cross-validation of ``(morph, policy)`` in independent 100% pure-MPM Klár-2016 sand.

    Constructs ``SerpWormFullBearingSandTask`` directly from ``morph.to_spec().to_hardware_config()``
    (exact V9 asymmetric plate masses, exact FEM-refitted ``SteelStripROM``, exact ``crank_calibrated``
    tendons, ``ground_contact=False``, zero rigid floor cheat!).
    """
    from flexgraph.engine.terramechanics import SerpWormFullBearingSandCfg, SerpWormFullBearingSandTask

    spec = morph.to_spec(terrain='soft_soil', smooth_ift=False)
    hw_morph = spec.to_hardware_config()

    cfg = (
        SerpWormFullBearingSandCfg.fast_test(batch=1, device=device)
        if fast_mode
        else SerpWormFullBearingSandCfg(batch=1, device=device)
    )
    cfg.hardware = hw_morph
    cfg.hardware_preset = 'v9_needle_clutch'
    cfg.grid_origin_offset_m = tuple(float(v) for v in grid_origin_offset_m)
    cfg.sand_x_range = (-2.10, 0.14)
    half_y = max(0.24, round(0.22 * max(1.0, morph.alpha_W) + 0.02, 3))
    cfg.sand_y_range = (-half_y, half_y)

    task = SerpWormFullBearingSandTask(cfg)
    # Align nose start position to canonical baseline x=-0.8195 m for fair side-by-side races
    nose_ref = -0.8195
    shift_x = nose_ref - float(task.rom.rest[0, 9, 0].item())
    max_tail_x = float(cfg.sand_x_range[1]) - 0.06
    if float(task.rom.rest[0, 0, 0].item()) + shift_x > max_tail_x:
        shift_x = max_tail_x - float(task.rom.rest[0, 0, 0].item())
    if abs(shift_x) > 1e-6:
        task.rom.rest[:, :, 0] += shift_x
        task.reset()

    policy = policy.to(task.device).eval()
    hw = task.rom.hardware
    sv_min = float(hw.servo_min_rad) + 0.03
    sv_max = float(hw.servo_max_rad) - 0.03
    sv_neutral = float(hw.servo_neutral_rad)
    sv_half_span = 0.5 * (sv_max - sv_min)
    yaw_limit = float(hw.yaw_action_limit_rad) * 0.90
    ctrl_ticks = max(1, int(round((1.0 / max(float(ctrl_hz), 1.0)) / task._dt_tick)))
    ctrl_dt = ctrl_ticks * task._dt_tick
    sv_step_cap = 1.0 * float(hw.servo_speed_limit_rad_s) * ctrl_dt
    delay_k = max(0, int(obs_delay_ticks))
    obs_queue: list[tuple[torch.Tensor, torch.Tensor]] = []

    n_total_ticks = int(round(float(duration_s) / task._dt_tick))
    frame_stride = max(1, int(round((1.0 / float(fps)) / task._dt_tick)))

    x610_list: list[np.ndarray] = []
    hf_list: list[np.ndarray] = []
    comp_list: list[np.ndarray] = []
    grains_list: list[np.ndarray] = []

    work_tendon_j = 0.0
    work_yaw_j = 0.0
    prev_servo = task.rom.servo.clone()
    prev_yaw = compute_yaw_angles_diff(task.rom.x)
    phase = torch.zeros((1,), device=task.device, dtype=torch.float32)
    freq_hz = float(policy.gait_freq_hz.item())

    x_start_com = float(task.rom.x[0, :, 0].mean().item())
    cur_tgt = torch.full((1, 10), sv_neutral, device=task.device, dtype=torch.float32)
    cur_yaw = torch.zeros((1, 4), device=task.device, dtype=torch.float32)

    with torch.no_grad():
        for tick in range(n_total_ticks):
            if record_frames and (tick % frame_stride == 0):
                x610 = reconstruct_morph_x610(
                    task.rom.x, task.rom, task._strip_nodes_t, morph, bow0_base=None,
                )
                hf, _, _, comp = task.compute_sand_surface_hf()
                x610_list.append(x610[0].cpu().numpy().astype(np.float32))
                hf_list.append(hf[0].cpu().numpy().astype(np.float32))
                comp_list.append(comp[0].cpu().numpy().astype(np.float32))
                grains_list.append(task.get_loose_grains().cpu().numpy().astype(np.float32))

            if tick % ctrl_ticks == 0:
                t_gait = max(0.0, task.sim_time_s - float(cfg.settle_s))
                u_r = min(1.0, t_gait / 0.25)
                ramp = u_r * u_r * (3.0 - 2.0 * u_r)

                st_view = DiffRomState(
                    x=task.rom.x,
                    v=task.rom.v,
                    servo=task.rom.servo,
                    tension=task.rom.tension.reshape(1, 20),
                    spin=task.rom.spin.reshape(1, 20),
                    mem=task.rom.memory.reshape(1, 20, 3),
                    rplay=task.rom.ratchet_play.reshape(1, 20),
                    sink=task.rom.soil_sinkage.reshape(1, 20),
                )
                obs_now = compute_codesign_obs(
                    st_view, phase,
                    servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                    yaw_limit=yaw_limit, l_rest_eff=float(task.rom.rom.L_rest),
                )
                if delay_k > 0:
                    obs_queue.append((obs_now, phase.clone()))
                    obs_in, ph_in = obs_queue[0] if len(obs_queue) <= delay_k else obs_queue.pop(0)
                else:
                    obs_in, ph_in = obs_now, phase
                act, _ = policy(obs_in, ph_in, ramp=ramp)
                sv_cmd = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
                d_sv = sv_step_cap * torch.tanh((sv_cmd - task.rom.servo) / max(sv_step_cap, 1e-4))
                cur_tgt = (task.rom.servo + d_sv).clamp(sv_min, sv_max)

                # Ground-axle heading hold identical to SerpWormFullBearingSandTask
                p_pl = task.rom.x[:, :, :3]
                q_pl = task.rom.x[:, :, 3:7]
                q_ex = q_pl[:, :, None, :].expand(1, 10, 2, 4)
                w_mid = (p_pl[:, :, None, :] + quat_rotate(q_ex, task.rom.mounts[None])).mean(dim=2)
                y_err = w_mid[:, 9, 1]
                dx_ht = (w_mid[:, 0, 0] - w_mid[:, 9, 0]).clamp_min(0.2)
                psi = torch.atan2(w_mid[:, 9, 1] - w_mid[:, 0, 1], dx_ht)
                steer = (cfg.heading_kp_y * y_err + cfg.heading_kp_psi * psi).clamp(-0.08, 0.08)
                cur_yaw = torch.zeros((1, 4), device=task.device, dtype=torch.float32)
                cur_yaw[:, 2:4] = steer[:, None]

                if task.sim_time_s >= float(cfg.settle_s):
                    phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz

            task.step(cur_tgt, cur_yaw, ticks=1)

            # Accumulate exact eccentric-crank tendon mechanical work + yaw shaft work
            if task.sim_time_s >= float(cfg.settle_s):
                d_sv_tick = (task.rom.servo - prev_servo).abs()
                lev_mid = _crank_lever_torch(
                    0.5 * (task.rom.servo + prev_servo),
                    horn_r=float(task.rom.horn_radius),
                    guide_d=float(task.rom.guide_dist),
                    crank_mode=bool(task.rom.tendon_crank_mode),
                )
                ten_pair = task.rom.tension.reshape(1, 10, 2).sum(dim=-1).clamp_min(0.0)
                work_tendon_j += float((ten_pair * d_sv_tick * lev_mid).sum().item())

                cur_yw = compute_yaw_angles_diff(task.rom.x)
                tau_y = (float(hw.yaw_kp_nm_rad) * (cur_yaw - cur_yw)).clamp(
                    -float(hw.yaw_torque_limit_nm), float(hw.yaw_torque_limit_nm)
                )
                work_yaw_j += float((tau_y.abs() * (cur_yw - prev_yaw).abs()).sum().item())
                prev_yaw = cur_yw
            prev_servo.copy_(task.rom.servo)

    summ = task.summary()
    dist_m = float(x_start_com - float(task.rom.x[0, :, 0].mean().item()))
    crawl_s = max(float(duration_s) - float(cfg.settle_s), 1e-6)
    speed_mm_s = dist_m / crawl_s * 1000.0
    work_j = work_tendon_j + work_yaw_j
    cot = work_j / (task.robot_weight_n * max(dist_m, 0.05))
    cot_tendon = work_tendon_j / (task.robot_weight_n * max(dist_m, 0.05))
    cot_shaft = work_yaw_j / (task.robot_weight_n * max(dist_m, 0.05))
    mean_fz = float(summ.get('mean_total_fz_n', task.robot_weight_n))
    w_err_pct = abs(mean_fz - task.robot_weight_n) / max(task.robot_weight_n, 1e-6) * 100.0

    out: dict[str, Any] = {
        'morph': morph.as_dict(),
        'physical_dims_mm': morph.physical_dims_mm(),
        'spec_hash': spec.spec_hash,
        'ground_contact': False,
        'n_mpm_particles': int(task.mpm.N),
        'youngs_modulus_pa': float(cfg.youngs_modulus),
        'grid_origin_offset_m': list(cfg.grid_origin_offset_m),
        'duration_s': float(duration_s),
        'dist_m': dist_m,
        'speed_mm_s': speed_mm_s,
        'work_j': work_j,
        'work_tendon_j': work_tendon_j,
        'work_yaw_j': work_yaw_j,
        'cot': cot,
        'cot_tendon': cot_tendon,
        'cot_shaft': cot_shaft,
        'weight_n': float(task.robot_weight_n),
        'mean_total_fz_n': mean_fz,
        'weight_err_pct': w_err_pct,
        'mean_up_z': float(summ.get('mean_up_z', 1.0)),
        'rut_depth_mm': float(summ.get('rut_depth_mm', 0.0)),
        'global_mean_dh_mm': float(summ.get('global_mean_dh_mm', 0.0)),
        'min_belly_clearance_mm': float(summ.get('min_belly_clearance_mm', 0.0)),
        'n_strip_sand_penetrations': int(summ.get('n_strip_sand_penetrations', 0)),
        'clamp_stats': dict(summ.get('clamp_stats', {})),
        'mpm_diagnostics': dict(summ.get('mpm_diagnostics', {})),
        'finite': bool(torch.isfinite(task.rom.x).all().item() and torch.isfinite(task.mpm.x).all().item()),
    }
    if record_frames:
        _, hx, hy, _ = task.compute_sand_surface_hf()
        out['frames'] = {
            'x_610': np.stack(x610_list, axis=0),
            'sand_hf': np.stack(hf_list, axis=0),
            'sand_compaction': np.stack(comp_list, axis=0),
            'loose_grains': np.stack(grains_list, axis=0),
            'sand_hf_x': hx.detach().cpu().numpy().astype(np.float32),
            'sand_hf_y': hy.detach().cpu().numpy().astype(np.float32),
            'sand_bounds': np.array(
                [[cfg.sand_x_range[0], cfg.sand_y_range[0], cfg.sand_z_bottom],
                 [cfg.sand_x_range[1], cfg.sand_y_range[1], cfg.sand_z_top]],
                dtype=np.float32,
            ),
            'topo': task._topo,
        }
    return out


# ---------------------------------------------------------------------------
# 14. Loadable Checkpoint Persistence (with spec_hash verification)
# ---------------------------------------------------------------------------
def save_codesign_checkpoint(
    path: str | Path,
    *,
    result: CoDesignResult,
    cfg: CoDesignConfig,
    allow_yaw_wave: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist a full loadable ``.pt`` Co-Design checkpoint (design + policy weights + spec_hash + metrics)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        'format_version': 2,
        'method': result.method,
        'regime': result.regime,
        'design': result.best_design.as_dict(),
        'physical_dims_mm': result.best_design.physical_dims_mm(),
        'spec_hash': result.best_design.spec_hash,
        'policy_cfg': {
            'obs_dim': CODESIGN_OBS_DIM,
            'hidden_dim': int(cfg.hidden_dim),
            'allow_yaw_wave': bool(allow_yaw_wave),
        },
        'policy_state_dict': {k: v.detach().cpu().clone() for k, v in result.policy_state.items()},
        'metrics': dict(result.best_metrics),
        'seed': int(cfg.seed),
    }
    if extra:
        payload['extra'] = extra
    torch.save(payload, out_p)
    return out_p


def load_codesign_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = 'cuda',
) -> tuple[MorphologyDesign, CoDesignControlPolicy, dict[str, Any]]:
    """Load a saved Co-Design ``.pt`` checkpoint and verify ``spec_hash`` parity."""
    ckpt = torch.load(Path(path), map_location='cpu', weights_only=False)
    design = MorphologyDesign(**ckpt['design'])
    expected_hash = str(ckpt.get('spec_hash', ''))
    if expected_hash and design.spec_hash != expected_hash:
        raise ValueError(f'Checkpoint spec_hash mismatch: {design.spec_hash} != {expected_hash}')
    pcfg = ckpt['policy_cfg']
    pol = CoDesignControlPolicy(
        obs_dim=int(pcfg['obs_dim']),
        hidden_dim=int(pcfg['hidden_dim']),
        allow_yaw_wave=bool(pcfg['allow_yaw_wave']),
    ).to(torch.device(device))
    pol.load_state_dict({k: v.to(torch.device(device)) for k, v in ckpt['policy_state_dict'].items()})
    pol.eval()
    return design, pol, ckpt
