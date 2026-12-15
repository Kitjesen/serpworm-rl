"""GPU-Batched Differentiable SerpWorm ROM Physics Engine (`DiffRomHyperGpu`).

Zero-`nvcc` NVRTC forward-tape + analytical Implicit Function Theorem (IFT) reverse-mode
adjoint wrapped in a native `torch.autograd.Function` so PyTorch `loss.backward()` flows
directly through multi-step 10-plate / 20-wheel / 40-strip GPU rollouts into:
  - Initial Markov states `(x0, v0, servo0, ...)`
  - Control trajectories `(servo_des[t], yaw_des[t])` or closed-loop neural policies (SHAC)
  - Physical SysID parameters (`[0..5]`):
      `(wheel_mu, stiffness_scale, clutch_drag_nm, mass_scale, yaw_kp, yaw_kd)`
  - Co-Design morphology parameters (`[6..9]`, optional; 100% backward-compatible with 6D):
      `(strip_thickness_scale, bow_height_scale, seg_length_scale, wheel_track_scale)`
  - Differentiable energy/CoT and 8-type pipe-wall contact penalty readouts.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch

from serpworm.config import HardwareConfig, SerpWormMorphologySpec
from serpworm.paths import INPUTS_DIR
from serpworm.physics.gpu_core import _CONTACT_MODEL_IDS
from serpworm.physics.pipe_geometry import make_off_pipe
from serpworm.physics.rom_nvrtc import NvrtcModule, _NVRTC_PREAMBLE, _ptr_val, is_nvrtc_available
from serpworm.physics.steel_rom import SteelStripROM, fit_steel_strip_rom
from serpworm.physics.topology import build_topology

__all__ = [
    'DIFF_PARAM_NAMES',
    'MORPH_PARAM_NAMES',
    'ALL_DIFF_PARAM_NAMES',
    'DiffRomState',
    'DiffRolloutMetrics',
    'MfRomTangentPack',
    'fit_mf_local_rom_tangents',
    'DiffRomHyperGpu',
    'get_adjoint_nvrtc_module',
    'is_diff_rom_available',
    'compute_yaw_angles_diff',
    'compute_effective_total_mass_diff',
    'build_morph_initial_state',
]

DIFF_PARAM_NAMES: tuple[str, ...] = (
    'wheel_mu',
    'stiffness_scale',
    'clutch_drag_nm',
    'mass_scale',
    'yaw_kp',
    'yaw_kd',
)

MORPH_PARAM_NAMES: tuple[str, ...] = (
    'strip_thickness_scale',
    'bow_height_scale',
    'seg_length_scale',
    'wheel_track_scale',
)

ALL_DIFF_PARAM_NAMES: tuple[str, ...] = DIFF_PARAM_NAMES + MORPH_PARAM_NAMES

_ADJOINT_MOD: NvrtcModule | None = None
_LAST_CONST_UID: int = -1
_NEXT_CONST_UID: int = 0
_AD_THREADS = 64
_AD_STATE_FLOATS = 280
_AD_PARAM_FLOATS = 50


def is_diff_rom_available() -> bool:
    return is_nvrtc_available()


def _build_adjoint_nvrtc_source() -> str:
    from serpworm.physics.rom_hyper import extract_rom_physics_splice

    csrc = Path(__file__).resolve().parent / 'csrc'
    v1_src = (csrc / 'rom_physics.cu').read_text(encoding='utf-8')
    adj_src = (csrc / 'rom_hyper_adjoint.cu').read_text(encoding='utf-8')

    # Splice single-source-of-truth math, 8-type pipe contact, RomConsts, and 1-strip NL grad via markers.
    math_and_pipe = extract_rom_physics_splice(v1_src, 'MATH')
    nl_grad = extract_rom_physics_splice(v1_src, 'NLGRAD')
    return _NVRTC_PREAMBLE + '\n' + math_and_pipe + '\n' + nl_grad + '\n' + adj_src + '\n'


def get_adjoint_nvrtc_module() -> NvrtcModule:
    global _ADJOINT_MOD
    if _ADJOINT_MOD is None:
        src = _build_adjoint_nvrtc_source()
        _ADJOINT_MOD = NvrtcModule(
            src,
            'serpworm_rom_hyper_adjoint_nvrtc',
            extra_opts=('--use_fast_math',),
        )
        for kname in (
            'rom_hyper_adjoint_pack_params',
            'rom_hyper_adjoint_fwd_kernel',
            'rom_hyper_adjoint_bwd_kernel',
        ):
            _ADJOINT_MOD.func(kname)
    return _ADJOINT_MOD


@dataclass
class DiffRomState:
    """Complete Markov state of a batch of `B` 5-segment SerpWorm robots on GPU."""

    x: torch.Tensor       # [B, 10, 7]  plate positions + unit quaternions (x, y, z, w)
    v: torch.Tensor       # [B, 10, 6]  plate linear & world angular velocities
    servo: torch.Tensor   # [B, 10]     tendon servo angles (rad)
    tension: torch.Tensor # [B, 20]     tendon tensions (N)
    spin: torch.Tensor    # [B, 20]     ratchet wheel angular velocities (rad/s)
    mem: torch.Tensor     # [B, 20, 3]  wheel bristle memory in world frame (m)
    rplay: torch.Tensor   # [B, 20]     needle-clutch / pawl backlash state (rad)
    sink: torch.Tensor    # [B, 20]     Bekker soil rut sinkage (m)

    @property
    def batch(self) -> int:
        return int(self.x.size(0))

    def detach(self) -> DiffRomState:
        return DiffRomState(
            x=self.x.detach(),
            v=self.v.detach(),
            servo=self.servo.detach(),
            tension=self.tension.detach(),
            spin=self.spin.detach(),
            mem=self.mem.detach(),
            rplay=self.rplay.detach(),
            sink=self.sink.detach(),
        )

    def clone(self) -> DiffRomState:
        return DiffRomState(
            x=self.x.clone(),
            v=self.v.clone(),
            servo=self.servo.clone(),
            tension=self.tension.clone(),
            spin=self.spin.clone(),
            mem=self.mem.clone(),
            rplay=self.rplay.clone(),
            sink=self.sink.clone(),
        )

    def expand_batch(self, batch: int) -> DiffRomState:
        """Broadcast a single-robot (`B=1`) state to `B=batch` contiguous independent copies."""
        b = int(batch)
        if self.batch == b:
            return self.clone()
        if self.batch != 1:
            raise ValueError(f'Can only expand from B=1, got B={self.batch}')
        return DiffRomState(
            x=self.x.expand(b, -1, -1).clone().contiguous(),
            v=self.v.expand(b, -1, -1).clone().contiguous(),
            servo=self.servo.expand(b, -1).clone().contiguous(),
            tension=self.tension.expand(b, -1).clone().contiguous(),
            spin=self.spin.expand(b, -1).clone().contiguous(),
            mem=self.mem.expand(b, -1, -1).clone().contiguous(),
            rplay=self.rplay.expand(b, -1).clone().contiguous(),
            sink=self.sink.expand(b, -1).clone().contiguous(),
        )

    def where_reset(self, mask: torch.Tensor, reset_state: DiffRomState) -> DiffRomState:
        """Selectively replace masked environments `[B]` with `reset_state` (detached)."""
        m1 = mask[:, None]
        m2 = mask[:, None, None]
        return DiffRomState(
            x=torch.where(m2, reset_state.x, self.x),
            v=torch.where(m2, reset_state.v, self.v),
            servo=torch.where(m1, reset_state.servo, self.servo),
            tension=torch.where(m1, reset_state.tension, self.tension),
            spin=torch.where(m1, reset_state.spin, self.spin),
            mem=torch.where(m2, reset_state.mem, self.mem),
            rplay=torch.where(m1, reset_state.rplay, self.rplay),
            sink=torch.where(m1, reset_state.sink, self.sink),
        )


@dataclass
class DiffRolloutMetrics:
    """Differentiable energy, Cost-of-Transport (CoT), and pipe-wall contact penalty readouts."""

    work: torch.Tensor            # [B] smooth tendon mechanical work sum(sqrt((T * d_sv * r)^2 + eps) - sqrt(eps)) (J)
    wall_energy: torch.Tensor     # [B] smooth pipe/wall contact penalty 0.5 * sum(h * fn^2) (N^2 * s)
    total_mass_kg: torch.Tensor   # [B] effective total robot mass including alpha_t*alpha_L strip mass (kg)
    forward_dist_m: torch.Tensor  # [B] COM forward displacement along -X: x_start - x_end (m)
    cot: torch.Tensor             # [B] differentiable Cost of Transport = work / (m_tot * g * max(dist, eps))

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            'work': self.work,
            'wall_energy': self.wall_energy,
            'total_mass_kg': self.total_mass_kg,
            'forward_dist_m': self.forward_dist_m,
            'cot': self.cot,
        }


@dataclass
class MfRomTangentPack:
    """FEM-fitted local Multi-Fidelity Trust-Region ROM & directional Jacobians at ``alpha0``."""

    alpha0: tuple[float, float, float, float]
    center_rom: SteelStripROM
    dK0_u: torch.Tensor       # [3, 6, 6] float32 (d/d alpha_t, d/d alpha_b, d/d alpha_L)
    dK0_std: torch.Tensor     # [3, 6, 6] float32
    dcoef_nl: torch.Tensor    # [3, 31] float32
    sm_ratio0: float          # exact parabolic strip mass ratio at alpha0
    d_sm_ratio: tuple[float, float, float]
    wheel_y0_m: float = 0.0617601286221
    spec_hash: str = ''
    fit_wall_s: float = 0.0


def fit_mf_local_rom_tangents(
    base_hardware: HardwareConfig | None = None,
    *,
    alpha0: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    delta: tuple[float, float, float] = (0.04, 0.04, 0.04),
    device: str | torch.device = 'cuda',
    inputs_dir: Path | None = None,
    use_cache: bool = True,
) -> MfRomTangentPack:
    """Build exact 16-element FP64 FEM local ROM + central-FD Jacobians at trust-region center ``alpha0``.

    Evaluates 1 + 6 = 7 real FEM morphologies (center and ±delta along ``alpha_t, alpha_b, alpha_L``;
    ``alpha_W`` does not alter single-strip internal mechanics and enters exactly via parallel-axis
    wheel inertia & wheel contact kinematics). Eliminates uncalibrated scalar ``k_arch`` heuristics.
    """
    import time as _time

    t0 = _time.perf_counter()
    at0, ab0, aL0, aW0 = (float(alpha0[0]), float(alpha0[1]), float(alpha0[2]), float(alpha0[3]))
    dt_s, db_s, dL_s = (float(delta[0]), float(delta[1]), float(delta[2]))
    hw_base = base_hardware if base_hardware is not None else HardwareConfig.v9_needle_clutch(
        tendon_pairing='independent_10d', terrain='soft_soil',
    )
    spec0 = SerpWormMorphologySpec.from_hardware(hw_base, alpha_t=at0, alpha_b=ab0, alpha_L=aL0, alpha_W=aW0)
    center_rom = fit_steel_strip_rom(spec0.to_hardware_config(), device=device, inputs_dir=inputs_dir, use_cache=use_cache)

    dK0_u_list: list[torch.Tensor] = []
    dK0_std_list: list[torch.Tensor] = []
    dcnl_list: list[torch.Tensor] = []
    dsm_list: list[float] = []

    perturbs = (
        (dt_s, 0.0, 0.0),
        (0.0, db_s, 0.0),
        (0.0, 0.0, dL_s),
    )
    for (pt, pb, pL) in perturbs:
        eps = pt + pb + pL
        sp_p = SerpWormMorphologySpec.from_hardware(
            hw_base, alpha_t=at0 + pt, alpha_b=ab0 + pb, alpha_L=aL0 + pL, alpha_W=aW0,
        )
        sp_m = SerpWormMorphologySpec.from_hardware(
            hw_base, alpha_t=max(0.2, at0 - pt), alpha_b=max(0.2, ab0 - pb), alpha_L=max(0.4, aL0 - pL), alpha_W=aW0,
        )
        rom_p = fit_steel_strip_rom(sp_p.to_hardware_config(), device=device, inputs_dir=inputs_dir, use_cache=use_cache)
        rom_m = fit_steel_strip_rom(sp_m.to_hardware_config(), device=device, inputs_dir=inputs_dir, use_cache=use_cache)
        span = 2.0 * eps
        dK0_u_list.append(((rom_p.K0_u.double() - rom_m.K0_u.double()) / span).float())
        dK0_std_list.append(((rom_p.K0_std.double() - rom_m.K0_std.double()) / span).float())
        dcnl_list.append(((rom_p.coef_nl.double() - rom_m.coef_nl.double()) / span).float())
        dsm_list.append(float((sp_p.strip_mass_ratio - sp_m.strip_mass_ratio) / span))

    return MfRomTangentPack(
        alpha0=(at0, ab0, aL0, aW0),
        center_rom=center_rom,
        dK0_u=torch.stack(dK0_u_list, dim=0).contiguous(),
        dK0_std=torch.stack(dK0_std_list, dim=0).contiguous(),
        dcoef_nl=torch.stack(dcnl_list, dim=0).contiguous(),
        sm_ratio0=float(spec0.strip_mass_ratio),
        d_sm_ratio=(dsm_list[0], dsm_list[1], dsm_list[2]),
        wheel_y0_m=float(spec0.base_wheel_half_track_m),
        spec_hash=str(spec0.spec_hash),
        fit_wall_s=float(_time.perf_counter() - t0),
    )


def compute_effective_total_mass_diff(
    sim: DiffRomHyperGpu,
    diff_params: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute differentiable `[B]` effective total robot mass (kg) matching the CUDA adjoint kernel."""
    m_nom_tot = sim.plate_masses.sum(dim=-1)
    if diff_params is None:
        return m_nom_tot
    dp = diff_params
    if dp.ndim == 1:
        dp = dp[None, :].expand(sim.batch, -1)
    mass_scale = dp[:, 3].clamp_min(1e-4)
    if dp.size(-1) >= 10:
        alpha_t = dp[:, 6].clamp_min(1e-3)
        alpha_b = dp[:, 7].clamp_min(1e-3)
        alpha_L = dp[:, 8].clamp_min(1e-3)
        m_strip_tot = 10.0 * float(sim.rom.lumped_plate_mass_kg)
        pack = getattr(sim, '_mf_pack', None)
        if pack is not None:
            da_t = alpha_t - float(pack.alpha0[0])
            da_b = alpha_b - float(pack.alpha0[1])
            da_L = alpha_L - float(pack.alpha0[2])
            sm_ratio = (
                float(pack.sm_ratio0)
                + da_t * float(pack.d_sm_ratio[0])
                + da_b * float(pack.d_sm_ratio[1])
                + da_L * float(pack.d_sm_ratio[2])
            )
            return (m_nom_tot + m_strip_tot * (sm_ratio - 1.0)) * mass_scale
        return (m_nom_tot + m_strip_tot * (alpha_t * alpha_L - 1.0)) * mass_scale
    return m_nom_tot * mass_scale


def build_morph_initial_state(
    sim: DiffRomHyperGpu,
    morph_params: torch.Tensor,
    base_state: DiffRomState | None = None,
    *,
    seg_length_idx: int | None = None,
) -> DiffRomState:
    """Build differentiable initial `DiffRomState` whose 10 plate X poses scale smoothly with `alpha_L`.

    Accepts `morph_params` of shape `[4]` / `[B, 4]` (`[alpha_t, alpha_b, alpha_L, alpha_W]`),
    `[10]` / `[B, 10]` (full `diff_params`), or scalar / `[B]` / `[B, 1]` `alpha_L`.
    At `alpha_L = 1.0`, output `x` is bit-identical to `base_state.x` (or `sim.rest_x`), and for
    any `alpha_L > 0` every segment starts at zero strip/tendon axial strain while inter-segment
    yaw connector arms stay fixed at their rigid CAD length (`-0.058 m`).
    """
    B = sim.batch
    dev = sim.device
    mp = morph_params.to(device=dev, dtype=torch.float32)
    if seg_length_idx is not None:
        alpha_L = mp[..., int(seg_length_idx)]
    elif mp.ndim == 0:
        alpha_L = mp.expand(B)
    elif mp.ndim == 1:
        if mp.numel() == 4:
            alpha_L = mp[2].expand(B)
        elif mp.numel() == 10:
            alpha_L = mp[8].expand(B)
        elif mp.numel() == B:
            alpha_L = mp
        elif mp.numel() == 1:
            alpha_L = mp[0].expand(B)
        else:
            raise ValueError(f'Ambiguous 1D morph_params shape {tuple(mp.shape)} for batch={B}')
    elif mp.ndim == 2:
        if mp.size(0) == 1 and B > 1:
            mp = mp.expand(B, -1)
        elif mp.size(0) != B:
            raise ValueError(f'morph_params batch {mp.size(0)} != sim.batch {B}')
        if mp.size(1) == 4:
            alpha_L = mp[:, 2]
        elif mp.size(1) == 10:
            alpha_L = mp[:, 8]
        elif mp.size(1) == 1:
            alpha_L = mp[:, 0]
        else:
            raise ValueError(f'Expected morph_params last dim in (1, 4, 10), got {mp.size(1)}')
    else:
        raise ValueError(f'morph_params must be 0D, 1D, or 2D, got ndim={mp.ndim}')

    alpha_L = alpha_L.clamp_min(1e-3)
    st0 = sim.initial_state(settle_steps=0) if base_state is None else base_state
    if st0.batch == 1 and B > 1:
        st0 = st0.expand_batch(B)
    elif st0.batch != B:
        raise ValueError(f'base_state batch {st0.batch} != sim.batch {B}')

    # Plate p has (p + 1) // 2 segments ahead of it: [0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    k_seg = torch.tensor(
        [0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0],
        device=dev,
        dtype=torch.float32,
    )
    shift_x = -k_seg[None, :] * float(sim.rom.L_rest) * (alpha_L[:, None] - 1.0)
    x_pos = torch.stack((st0.x[..., 0] + shift_x, st0.x[..., 1], st0.x[..., 2]), dim=-1)
    x_new = torch.cat((x_pos, st0.x[..., 3:]), dim=-1).contiguous()
    return DiffRomState(
        x=x_new,
        v=st0.v,
        servo=st0.servo,
        tension=st0.tension,
        spin=st0.spin,
        mem=st0.mem,
        rplay=st0.rplay,
        sink=st0.sink,
    )


def _quat_to_mat_diff(q: torch.Tensor) -> torch.Tensor:
    """Differentiable quaternion `[..., 4]` `(x, y, z, w)` -> rotation matrix `[..., 3, 3]`."""
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def compute_yaw_angles_diff(x: torch.Tensor) -> torch.Tensor:
    """Differentiable inter-segment 4 yaw angles `[..., 4]` from plate poses `[..., 10, 7]`."""
    R = _quat_to_mat_diff(x[..., 3:])
    Ra = R[..., 1:9:2, :, :]
    Rb = R[..., 2:10:2, :, :]
    rel = Ra.transpose(-1, -2) @ Rb
    return torch.atan2(rel[..., 1, 0], rel[..., 0, 0])


class _DiffRomRolloutFn(torch.autograd.Function):
    """Native `torch.autograd.Function` backed by NVRTC forward-tape & IFT adjoint kernels."""

    @staticmethod
    def forward(
        ctx,
        sim: DiffRomHyperGpu,
        substeps_per_step: int,
        x0: torch.Tensor,
        v0: torch.Tensor,
        sv0: torch.Tensor,
        ten0: torch.Tensor,
        sp0: torch.Tensor,
        mem0: torch.Tensor,
        rplay0: torch.Tensor,
        sink0: torch.Tensor,
        servo_des: torch.Tensor,
        yaw_des: torch.Tensor,
        diff_params: torch.Tensor,
    ):
        B = int(x0.size(0))
        T_ctrl = int(servo_des.size(1))
        sub = int(substeps_per_step)
        N_sub = T_ctrl * sub
        if B != sim.batch:
            raise ValueError(f'Batch mismatch: DiffRomHyperGpu(batch={sim.batch}) vs input B={B}')
        if T_ctrl < 1 or sub < 1:
            raise ValueError(f'T_ctrl ({T_ctrl}) and substeps_per_step ({sub}) must be >= 1')

        expected_shapes = (
            ('x0', x0, (B, 10, 7)),
            ('v0', v0, (B, 10, 6)),
            ('servo0', sv0, (B, 10)),
            ('tension0', ten0, (B, 20)),
            ('spin0', sp0, (B, 20)),
            ('mem0', mem0, (B, 20, 3)),
            ('rplay0', rplay0, (B, 20)),
            ('sink0', sink0, (B, 20)),
            ('servo_des', servo_des, (B, T_ctrl, 10)),
            ('yaw_des', yaw_des, (B, T_ctrl, 4)),
        )
        for name, t, exp_shape in expected_shapes:
            if tuple(t.shape) != exp_shape:
                raise ValueError(f'{name} must have shape {exp_shape}, got {tuple(t.shape)}')
            if t.device != sim.device:
                raise ValueError(f'{name} must be on device {sim.device}, got {t.device}')
            if t.dtype != torch.float32:
                raise ValueError(f'{name} must have dtype float32, got {t.dtype}')

        if diff_params.ndim != 2 or diff_params.size(0) != B or diff_params.size(1) not in (6, 10):
            raise ValueError(
                f'diff_params must have shape {(B, 6)} or {(B, 10)}, got {tuple(diff_params.shape)}'
            )
        if diff_params.device != sim.device:
            raise ValueError(f'diff_params must be on device {sim.device}, got {diff_params.device}')
        if diff_params.dtype != torch.float32:
            raise ValueError(f'diff_params must have dtype float32, got {diff_params.dtype}')

        orig_dp_dim = int(diff_params.size(1))
        x0_c = x0.contiguous()
        v0_c = v0.contiguous()
        sv0_c = sv0.contiguous()
        ten0_c = ten0.contiguous()
        sp0_c = sp0.contiguous()
        mem0_c = mem0.contiguous()
        rplay0_c = rplay0.contiguous()
        sink0_c = sink0.contiguous()
        sv_des_c = servo_des.contiguous()
        yw_des_c = yaw_des.contiguous()
        if orig_dp_dim == 6:
            ones_morph = torch.ones((B, 4), device=sim.device, dtype=torch.float32)
            dp_c = torch.cat((diff_params, ones_morph), dim=-1).contiguous()
        else:
            dp_c = diff_params.contiguous()

        dev = sim.device
        S = sim._soa_stride
        sim._upload_consts()
        if sim._params_dirty:
            sim._pack_static_params()

        # Allocate per-call forward tape (saved in ctx so chained SHAC steps never alias tapes)
        tape_state = torch.empty((N_sub + 1, _AD_STATE_FLOATS, S), device=dev, dtype=torch.float32)
        tape_chol = torch.empty((N_sub, 450, S), device=dev, dtype=torch.float32)

        out_x_traj = torch.empty((B, T_ctrl, 10, 7), device=dev, dtype=torch.float32)
        out_v_traj = torch.empty((B, T_ctrl, 10, 6), device=dev, dtype=torch.float32)
        out_sv_traj = torch.empty((B, T_ctrl, 10), device=dev, dtype=torch.float32)
        out_ten_end = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_sp_end = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_mem_end = torch.empty((B, 20, 3), device=dev, dtype=torch.float32)
        out_rplay_end = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_sink_end = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_work = torch.empty((B,), device=dev, dtype=torch.float32)
        out_wall_energy = torch.empty((B,), device=dev, dtype=torch.float32)
        out_failed = torch.empty((B,), device=dev, dtype=torch.int32)

        flat_ground = 1 if sim._is_flat_ground() else 0
        strip_node_contact = 1 if sim.strip_node_contact else 0
        m_strip_lumped = float(sim.rom.lumped_plate_mass_kg)
        blocks = (B + _AD_THREADS - 1) // _AD_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(S),
            ctypes.c_int(T_ctrl),
            ctypes.c_int(sub),
            ctypes.c_float(float(sim.dt)),
            ctypes.c_int(1 if sim.ground_contact else 0),
            ctypes.c_float(float(sim.stop_gap)),
            ctypes.c_int(1 if sim.tendon_crank_mode else 0),
            ctypes.c_float(float(sim.horn_radius)),
            ctypes.c_float(float(sim.guide_dist)),
            ctypes.c_float(float(sim.tendon_stiffness)),
            ctypes.c_float(float(sim.tendon_damping)),
            ctypes.c_int(int(sim.contact_model_id)),
            ctypes.c_int(1 if sim.implicit_contact else 0),
            ctypes.c_float(float(sim.ground_kn)),
            ctypes.c_float(float(sim.ground_cn)),
            ctypes.c_float(float(sim.ground_hc_alpha)),
            ctypes.c_float(float(sim.ground_soil_exp)),
            ctypes.c_float(float(sim.ground_rut_relax_m)),
            ctypes.c_float(float(sim.wheel_pivot_mu)),
            ctypes.c_float(float(sim.rayleigh_alpha)),
            ctypes.c_float(float(sim.wheel_mass_kg)),
            ctypes.c_float(float(sim.rom.L_rest)),
            ctypes.c_int(flat_ground),
            ctypes.c_int(strip_node_contact),
            ctypes.c_float(m_strip_lumped),
            _ptr_val(x0_c), _ptr_val(v0_c), _ptr_val(sv0_c),
            _ptr_val(ten0_c), _ptr_val(sp0_c), _ptr_val(mem0_c),
            _ptr_val(rplay0_c), _ptr_val(sink0_c),
            _ptr_val(sv_des_c), _ptr_val(yw_des_c), _ptr_val(dp_c),
            _ptr_val(sim._pr_soa),
            _ptr_val(tape_state), _ptr_val(tape_chol), _ptr_val(sim._scratch_ws),
            _ptr_val(out_x_traj), _ptr_val(out_v_traj), _ptr_val(out_sv_traj),
            _ptr_val(out_ten_end), _ptr_val(out_sp_end), _ptr_val(out_mem_end),
            _ptr_val(out_rplay_end), _ptr_val(out_sink_end),
            _ptr_val(out_work), _ptr_val(out_wall_energy), _ptr_val(out_failed),
        ]
        sim._mod.launch('rom_hyper_adjoint_fwd_kernel', (blocks, 1, 1), (_AD_THREADS, 1, 1), args)
        sim.last_failed = out_failed

        ctx.sim = sim
        ctx.T_ctrl = T_ctrl
        ctx.substeps_per_step = sub
        ctx.flat_ground = flat_ground
        ctx.strip_node_contact = strip_node_contact
        ctx.m_strip_lumped = m_strip_lumped
        ctx.orig_dp_dim = orig_dp_dim
        ctx.save_for_backward(sv_des_c, yw_des_c, dp_c, tape_state, tape_chol)

        return (
            out_x_traj,
            out_v_traj,
            out_sv_traj,
            out_ten_end,
            out_sp_end,
            out_mem_end,
            out_rplay_end,
            out_sink_end,
            out_work,
            out_wall_energy,
        )

    @staticmethod
    def backward(
        ctx,
        grad_x_traj: torch.Tensor | None,
        grad_v_traj: torch.Tensor | None,
        grad_sv_traj: torch.Tensor | None,
        grad_ten_end: torch.Tensor | None,
        grad_sp_end: torch.Tensor | None,
        grad_mem_end: torch.Tensor | None,
        grad_rplay_end: torch.Tensor | None,
        grad_sink_end: torch.Tensor | None,
        grad_work: torch.Tensor | None,
        grad_wall_energy: torch.Tensor | None,
    ):
        sim: DiffRomHyperGpu = ctx.sim
        T_ctrl: int = ctx.T_ctrl
        sub: int = ctx.substeps_per_step
        flat_ground: int = ctx.flat_ground
        strip_node_contact: int = ctx.strip_node_contact
        m_strip_lumped: float = ctx.m_strip_lumped
        orig_dp_dim: int = ctx.orig_dp_dim
        sv_des_c, yw_des_c, dp_c, tape_state, tape_chol = ctx.saved_tensors

        B = sim.batch
        S = sim._soa_stride
        dev = sim.device
        sim._upload_consts()

        gx_c = None if grad_x_traj is None else grad_x_traj.contiguous()
        gv_c = None if grad_v_traj is None else grad_v_traj.contiguous()
        gsv_c = None if grad_sv_traj is None else grad_sv_traj.contiguous()
        gten_c = None if grad_ten_end is None else grad_ten_end.contiguous()
        gsp_c = None if grad_sp_end is None else grad_sp_end.contiguous()
        gmem_c = None if grad_mem_end is None else grad_mem_end.contiguous()
        grp_c = None if grad_rplay_end is None else grad_rplay_end.contiguous()
        gsnk_c = None if grad_sink_end is None else grad_sink_end.contiguous()
        gwork_c = None if grad_work is None else grad_work.contiguous()
        gwall_c = None if grad_wall_energy is None else grad_wall_energy.contiguous()

        out_gx0 = torch.empty((B, 10, 7), device=dev, dtype=torch.float32)
        out_gv0 = torch.empty((B, 10, 6), device=dev, dtype=torch.float32)
        out_gsv0 = torch.empty((B, 10), device=dev, dtype=torch.float32)
        out_gten0 = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_gsp0 = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_gmem0 = torch.empty((B, 20, 3), device=dev, dtype=torch.float32)
        out_grp0 = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_gsnk0 = torch.empty((B, 20), device=dev, dtype=torch.float32)
        out_gsv_des = torch.empty((B, T_ctrl, 10), device=dev, dtype=torch.float32)
        out_gyw_des = torch.empty((B, T_ctrl, 4), device=dev, dtype=torch.float32)
        out_gparams = torch.empty((B, 10), device=dev, dtype=torch.float32)

        blocks = (B + _AD_THREADS - 1) // _AD_THREADS
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(S),
            ctypes.c_int(T_ctrl),
            ctypes.c_int(sub),
            ctypes.c_float(float(sim.dt)),
            ctypes.c_int(1 if sim.ground_contact else 0),
            ctypes.c_float(float(sim.stop_gap)),
            ctypes.c_int(1 if sim.tendon_crank_mode else 0),
            ctypes.c_float(float(sim.horn_radius)),
            ctypes.c_float(float(sim.guide_dist)),
            ctypes.c_float(float(sim.tendon_stiffness)),
            ctypes.c_float(float(sim.tendon_damping)),
            ctypes.c_int(int(sim.contact_model_id)),
            ctypes.c_int(1 if sim.implicit_contact else 0),
            ctypes.c_float(float(sim.ground_kn)),
            ctypes.c_float(float(sim.ground_cn)),
            ctypes.c_float(float(sim.ground_hc_alpha)),
            ctypes.c_float(float(sim.ground_soil_exp)),
            ctypes.c_float(float(sim.ground_rut_relax_m)),
            ctypes.c_float(float(sim.wheel_pivot_mu)),
            ctypes.c_float(float(sim.rayleigh_alpha)),
            ctypes.c_float(float(sim.wheel_mass_kg)),
            ctypes.c_float(float(sim.rom.L_rest)),
            ctypes.c_int(flat_ground),
            ctypes.c_int(strip_node_contact),
            ctypes.c_float(m_strip_lumped),
            _ptr_val(sv_des_c), _ptr_val(yw_des_c), _ptr_val(dp_c),
            _ptr_val(sim._pr_soa),
            _ptr_val(tape_state), _ptr_val(tape_chol),
            _ptr_val(gx_c), _ptr_val(gv_c), _ptr_val(gsv_c),
            _ptr_val(gten_c), _ptr_val(gsp_c), _ptr_val(gmem_c),
            _ptr_val(grp_c), _ptr_val(gsnk_c),
            _ptr_val(gwork_c), _ptr_val(gwall_c),
            _ptr_val(sim._bar_ws_a), _ptr_val(sim._bar_ws_b), _ptr_val(sim._lam_ws),
            _ptr_val(out_gx0), _ptr_val(out_gv0), _ptr_val(out_gsv0),
            _ptr_val(out_gten0), _ptr_val(out_gsp0), _ptr_val(out_gmem0),
            _ptr_val(out_grp0), _ptr_val(out_gsnk0),
            _ptr_val(out_gsv_des), _ptr_val(out_gyw_des), _ptr_val(out_gparams),
        ]
        sim._mod.launch('rom_hyper_adjoint_bwd_kernel', (blocks, 1, 1), (_AD_THREADS, 1, 1), args)

        ret_gparams = out_gparams[:, :6].contiguous() if orig_dp_dim == 6 else out_gparams
        return (
            None,         # sim
            None,         # substeps_per_step
            out_gx0,
            out_gv0,
            out_gsv0,
            out_gten0,
            out_gsp0,
            out_gmem0,
            out_grp0,
            out_gsnk0,
            out_gsv_des,
            out_gyw_des,
            ret_gparams,
        )


class DiffRomHyperGpu:
    """GPU-batched differentiable 5-segment / 10-plate SerpWorm ROM engine via NVRTC IFT adjoint."""

    def __init__(
        self,
        batch: int = 1,
        dt: float = 0.001,
        device: str | torch.device = 'cuda',
        hardware: HardwareConfig | None = None,
        ground_contact: bool = True,
        inputs_dir: Path | str | None = None,
        rom: SteelStripROM | None = None,
        strip_node_contact: bool | None = None,
    ) -> None:
        if batch < 1 or not (0.0 < dt <= 0.002):
            raise ValueError('Invalid batch size or dt')
        dev = torch.device(device)
        if dev.type != 'cuda':
            raise ValueError('DiffRomHyperGpu requires a CUDA device')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())

        self.batch = int(batch)
        self.dt = float(dt)
        self.device = dev
        self.dtype = torch.float32
        self.ground_contact = bool(ground_contact)
        hw = hardware if hardware is not None else HardwareConfig.v9_needle_clutch(
            tendon_pairing='independent_10d', terrain='hard'
        )
        self.hardware = hw
        self.strip_node_contact = (
            bool(getattr(hw, 'strip_node_contact', False))
            if strip_node_contact is None
            else bool(strip_node_contact)
        )

        # Extract physical configuration identically to RomCore
        self.default_wheel_mu = float(hw.wheel_mu)
        self.default_stiffness_scale = 1.0
        self.default_clutch_drag_nm = float(getattr(hw, 'wheel_clutch_drag_nm', 0.0))
        self.default_mass_scale = 1.0
        self.default_yaw_kp = float(hw.yaw_kp_nm_rad)
        self.default_yaw_kd = float(hw.yaw_kd_nms_rad)
        self.default_strip_thickness_scale = 1.0
        self.default_bow_height_scale = 1.0
        self.default_seg_length_scale = 1.0
        self.default_wheel_track_scale = 1.0

        self.yaw_torque_limit_val = float(hw.yaw_torque_limit_nm)
        self.yaw_speed_limit_val = float(hw.yaw_speed_limit_rad_s)
        self.servo_torque_limit_val = float(hw.servo_torque_limit_nm)
        self.servo_speed_limit_val = float(hw.servo_speed_limit_rad_s)
        self.stop_gap = float(hw.plate_stop_gap_m)
        self.tendon_crank_mode = (getattr(hw, 'tendon_model', 'legacy_wrap') == 'crank_calibrated')
        self.horn_radius = float(getattr(hw, 'tendon_horn_radius_m', 0.0235))
        self.guide_dist = float(getattr(hw, 'tendon_guide_dist_m', 0.0350))
        self.tendon_slack = float(getattr(hw, 'tendon_slack_m', 0.0))
        self.tendon_stiffness = float(getattr(hw, 'tendon_stiffness_n_m', 2000.0))
        self.tendon_damping = float(getattr(hw, 'tendon_damping_ns_m', 0.5))
        self.tendon_y_m = float(getattr(hw, 'tendon_y_m', 0.0285))
        self.contact_model = str(getattr(hw, 'contact_model', 'kelvin'))
        self.contact_model_id = _CONTACT_MODEL_IDS[self.contact_model]
        self.implicit_contact = bool(getattr(hw, 'implicit_contact', False))
        self.ground_kn = float(getattr(hw, 'ground_kn_n_m', 5000.0))
        self.ground_cn = float(getattr(hw, 'ground_cn_ns_m', 8.0))
        self.ground_hc_k = float(getattr(hw, 'ground_hc_k', 1.6e5))
        self.ground_hc_alpha = float(getattr(hw, 'ground_hc_alpha', 3.5))
        self.ground_soil_exp = float(getattr(hw, 'ground_soil_exp', 1.5))
        self.ground_soil_unload_ratio = float(getattr(hw, 'ground_soil_unload_ratio', 1.0))
        self.ground_rut_relax_m = float(getattr(hw, 'ground_rut_relax_m', 0.025))
        self.ground_rut_lat_k = float(getattr(hw, 'ground_rut_lat_k', 400.0))
        self.wheel_mu_lat_ratio = float(getattr(hw, 'wheel_mu_lat_ratio', 1.0))
        self.wheel_rolling = float(getattr(hw, 'wheel_rolling', 0.06))
        self.wheel_mass_kg = float(getattr(hw, 'wheel_mass_kg', 0.009))
        self.wheel_patch_radius = float(getattr(hw, 'wheel_patch_radius_m', 0.0))
        self.wheel_pivot_mu = float(getattr(hw, 'wheel_pivot_mu', 0.65))
        self.ratchet_backlash = float(getattr(hw, 'ratchet_backlash_rad', 0.0))
        self.wheel_static_mu_ratio = float(getattr(hw, 'wheel_static_mu_ratio', 1.0))
        self.rayleigh_alpha = float(getattr(hw, 'rayleigh_alpha', 0.05))
        self.rayleigh_beta = float(getattr(hw, 'rayleigh_beta', 0.002))
        self.tendon_capstan_mu_theta = float(getattr(hw, 'tendon_capstan_mu_theta', 0.0))
        self.yaw_static_friction = float(getattr(hw, 'yaw_static_friction_nm', 0.0))
        self.servo_deadband = float(getattr(hw, 'servo_deadband_rad', 0.0))
        self._plate_masses_cfg = getattr(hw, 'plate_masses_kg', None)

        # Load topology & calibrated universal 1-strip SteelStripROM
        data_dir = Path(inputs_dir) if inputs_dir is not None else INPUTS_DIR
        self.parameters = json.loads((data_dir / 'parameters.json').read_text(encoding='utf-8'))
        custom_topo = False
        for key in ('strip_width_m', 'strip_thickness_m', 'stress_free_bow_m', 'strip_chord_m', 'wheel_track_scale'):
            val = getattr(hw, key, None)
            if val is not None:
                self.parameters[key] = float(val)
                custom_topo = True
        npz_path = data_dir / 'topology_5.npz'
        if (not custom_topo) and npz_path.is_file():
            raw = dict(np.load(npz_path))
        else:
            raw = build_topology(count=5, elements_per_strip=16, parameters=self.parameters)

        self.rom = rom if rom is not None else fit_steel_strip_rom(hardware=hw, device=dev, inputs_dir=data_dir)
        self._mod = get_adjoint_nvrtc_module()

        # Rest poses and static topology tables
        self.rest_x = torch.as_tensor(raw['rest'][:10], device=dev, dtype=torch.float32).contiguous()
        wheel_mounts = torch.as_tensor(raw['wheel_mounts'], device=dev, dtype=torch.float32)
        self.mounts = wheel_mounts[torch.arange(10, device=dev) % 2].contiguous()
        self.anchors = torch.as_tensor(raw['anchors'], device=dev, dtype=torch.float32).contiguous()
        self.guides = torch.as_tensor(raw['guides'], device=dev, dtype=torch.float32).contiguous()
        if abs(self.tendon_y_m - 0.0285) > 1e-9:
            yt = self.tendon_y_m
            self.anchors = self.anchors.clone()
            self.guides = self.guides.clone()
            y_vec = torch.tensor([yt, yt, -yt, -yt], device=dev, dtype=torch.float32)
            self.anchors[:, 1] = y_vec
            self.guides[:, 1] = y_vec
            self.anchors = self.anchors.contiguous()
            self.guides = self.guides.contiguous()
        self.connector_arm = torch.tensor([-0.058, 0.0, -0.0010452742534], device=dev, dtype=torch.float32).contiguous()
        self.plate_inertia_diag = (torch.tensor([0.0016, 0.0009, 0.0009], device=dev, dtype=torch.float32) * 0.28).contiguous()

        # Static per-env parameter buffers
        B = self.batch
        self.yaw_torque_limit = torch.full((B,), self.yaw_torque_limit_val, device=dev, dtype=torch.float32)
        self.yaw_speed_limit = torch.full((B,), self.yaw_speed_limit_val, device=dev, dtype=torch.float32)
        self.servo_torque_limit = torch.full((B,), self.servo_torque_limit_val, device=dev, dtype=torch.float32)
        self.servo_speed_limit = torch.full((B,), self.servo_speed_limit_val, device=dev, dtype=torch.float32)
        self.rayleigh_beta_env = torch.full((B,), self.rayleigh_beta, device=dev, dtype=torch.float32)

        if self._plate_masses_cfg is not None and len(self._plate_masses_cfg) >= 10:
            pm_base = torch.tensor(self._plate_masses_cfg[:10], device=dev, dtype=torch.float32)
        else:
            pm_base = torch.full((10,), 0.28, device=dev, dtype=torch.float32)
        self.plate_masses_base = (pm_base + float(self.rom.lumped_plate_mass_kg)).contiguous()
        self.plate_masses = self.plate_masses_base[None, :].expand(B, -1).clone().contiguous()

        self.env_terrain = torch.empty((B, 5), device=dev, dtype=torch.float32)
        self.env_terrain[:, 0] = self.wheel_rolling
        self.env_terrain[:, 1] = self.ground_hc_k
        self.env_terrain[:, 2] = self.ground_soil_unload_ratio
        self.env_terrain[:, 3] = self.ground_rut_lat_k
        self.env_terrain[:, 4] = self.wheel_mu_lat_ratio

        self.env_dynamics = torch.empty((B, 8), device=dev, dtype=torch.float32)
        self.env_dynamics[:, 0] = self.ratchet_backlash
        self.env_dynamics[:, 1] = self.wheel_static_mu_ratio
        self.env_dynamics[:, 2] = self.wheel_patch_radius
        self.env_dynamics[:, 3] = self.tendon_capstan_mu_theta
        self.env_dynamics[:, 4] = self.tendon_slack
        self.env_dynamics[:, 5] = self.yaw_static_friction
        self.env_dynamics[:, 6] = self.servo_deadband
        self.env_dynamics[:, 7] = self.default_clutch_drag_nm

        self.ground_geom = torch.zeros((B, 5), device=dev, dtype=torch.float32)
        self.wall_cfg = torch.zeros((B, 5), device=dev, dtype=torch.float32)
        self.wall_cfg[:, 1] = 1e6
        self.wall_cfg[:, 2] = 1e6
        self.wall_cfg[:, 3] = -1e6
        self.pipe_cfg = torch.tensor(make_off_pipe(), device=dev, dtype=torch.float32)[None, :].repeat(B, 1).contiguous()

        # Pack constant-memory RomConsts struct (exact field order matching rom_physics.cu)
        self._base_rom = self.rom
        self._mf_pack: MfRomTangentPack | None = None
        self._crank_work_mode: bool = False
        self._mf_tangents_packed = torch.zeros((324,), device=dev, dtype=torch.float32)
        self._rom_consts_packed = self._pack_rom_consts(self.rom)

        # Coalesced warp-aligned SoA workspaces
        self._soa_stride = ((B + 31) // 32) * 32
        S = self._soa_stride
        self._pr_soa = torch.empty((_AD_PARAM_FLOATS, S), device=dev, dtype=torch.float32)
        self._scratch_ws = torch.empty((48, S), device=dev, dtype=torch.float32)
        self._bar_ws_a = torch.empty((_AD_STATE_FLOATS, S), device=dev, dtype=torch.float32)
        self._bar_ws_b = torch.empty((_AD_STATE_FLOATS, S), device=dev, dtype=torch.float32)
        self._lam_ws = torch.empty((60, S), device=dev, dtype=torch.float32)
        self.last_failed = torch.zeros((B,), device=dev, dtype=torch.int32)

        global _NEXT_CONST_UID
        _NEXT_CONST_UID += 1
        self._const_uid = _NEXT_CONST_UID
        self._params_dirty = True
        self._upload_consts()
        self._pack_static_params()

    def _pack_rom_consts(self, rom_obj: SteelStripROM) -> torch.Tensor:
        dev = self.device
        return torch.cat((
            rom_obj.K0_std.to(device=dev, dtype=torch.float32).reshape(-1),
            rom_obj.K0_u.to(device=dev, dtype=torch.float32).reshape(-1),
            rom_obj.coef_nl.to(device=dev, dtype=torch.float32).reshape(-1),
            rom_obj.bow_coef.to(device=dev, dtype=torch.float32).reshape(-1),
            rom_obj.bow_q_coef.to(device=dev, dtype=torch.float32).reshape(-1),
            self._base_rom.t_p0.to(device=dev, dtype=torch.float32).reshape(-1),
            self._base_rom.t_p1.to(device=dev, dtype=torch.float32).reshape(-1),
            self._base_rom.q_sr.to(device=dev, dtype=torch.float32).reshape(-1),
            self.mounts.reshape(-1),
            self.anchors.reshape(-1),
            self.guides.reshape(-1),
            self.connector_arm.reshape(-1),
            self.plate_inertia_diag.reshape(-1),
        )).contiguous()

    def set_mf_local_rom(
        self,
        pack: MfRomTangentPack,
        *,
        crank_work_mode: bool = True,
        r_plate_min: float = 0.074,
    ) -> None:
        """Install FEM-fitted local Multi-Fidelity Trust-Region ROM & directional Jacobians on GPU."""
        global _NEXT_CONST_UID
        dev = self.device
        self._mf_pack = pack
        self._crank_work_mode = bool(crank_work_mode)
        self._rom_consts_packed = self._pack_rom_consts(pack.center_rom)
        head = torch.tensor(
            [1.0, float(pack.alpha0[0]), float(pack.alpha0[1]), float(pack.alpha0[2]), float(pack.alpha0[3])],
            device=dev, dtype=torch.float32,
        )
        tail = torch.tensor(
            [
                float(pack.sm_ratio0),
                float(pack.d_sm_ratio[0]),
                float(pack.d_sm_ratio[1]),
                float(pack.d_sm_ratio[2]),
                float(pack.wheel_y0_m),
                float(r_plate_min),
                1.0 if crank_work_mode else 0.0,
                1.0 / max(float(pack.alpha0[1]), 1e-3),
                0.0,
                0.0,
            ],
            device=dev, dtype=torch.float32,
        )
        packed = torch.cat((
            head,
            pack.dK0_u.to(device=dev, dtype=torch.float32).reshape(-1),
            pack.dK0_std.to(device=dev, dtype=torch.float32).reshape(-1),
            pack.dcoef_nl.to(device=dev, dtype=torch.float32).reshape(-1),
            tail,
        )).contiguous()
        assert packed.numel() == 324, f'Expected 324 floats in MfRomTangents, got {packed.numel()}'
        self._mf_tangents_packed = packed
        _NEXT_CONST_UID += 1
        self._const_uid = _NEXT_CONST_UID
        self._upload_consts()

    def set_crank_work_mode(self, enabled: bool = True) -> None:
        """Toggle exact eccentric-crank tendon work + yaw shaft work in legacy or MF-TR mode."""
        global _NEXT_CONST_UID
        self._crank_work_mode = bool(enabled)
        self._mf_tangents_packed[320] = 1.0 if enabled else 0.0
        _NEXT_CONST_UID += 1
        self._const_uid = _NEXT_CONST_UID
        self._upload_consts()

    def clear_mf_local_rom(self) -> None:
        """Revert to legacy scalar-scaling mode (bit-identical to original 10D kernel)."""
        global _NEXT_CONST_UID
        self._mf_pack = None
        self._crank_work_mode = False
        self._rom_consts_packed = self._pack_rom_consts(self._base_rom)
        self._mf_tangents_packed.zero_()
        _NEXT_CONST_UID += 1
        self._const_uid = _NEXT_CONST_UID
        self._upload_consts()

    def _upload_consts(self) -> None:
        global _LAST_CONST_UID
        if _LAST_CONST_UID != self._const_uid:
            self._mod.copy_to_symbol_from_device('c_rom_ad', self._rom_consts_packed)
            self._mod.copy_to_symbol_from_device('c_mf_ad', self._mf_tangents_packed)
            _LAST_CONST_UID = self._const_uid

    def _pack_static_params(self) -> None:
        B = self.batch
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B),
            ctypes.c_int64(self._soa_stride),
            _ptr_val(self._pr_soa),
            _ptr_val(self.yaw_torque_limit.contiguous()),
            _ptr_val(self.yaw_speed_limit.contiguous()),
            _ptr_val(self.servo_torque_limit.contiguous()),
            _ptr_val(self.servo_speed_limit.contiguous()),
            _ptr_val(self.rayleigh_beta_env.contiguous()),
            _ptr_val(self.plate_masses.contiguous()),
            _ptr_val(self.env_terrain.contiguous()),
            _ptr_val(self.env_dynamics.contiguous()),
            _ptr_val(self.ground_geom.contiguous()),
            _ptr_val(self.pipe_cfg.contiguous()),
            _ptr_val(self.wall_cfg.contiguous()),
        ]
        self._mod.launch('rom_hyper_adjoint_pack_params', (blocks, 1, 1), (256, 1, 1), args)
        self._flat_ground_cached = not bool((self.ground_geom[:, :3].abs() > 0.0).any())
        self._params_dirty = False

    def mark_params_dirty(self) -> None:
        """Call after mutating static per-env tensors (`ground_geom`, `env_terrain`, etc.)."""
        self._params_dirty = True

    def _is_flat_ground(self) -> bool:
        if self._params_dirty:
            self._pack_static_params()
        return self._flat_ground_cached

    def default_diff_params(
        self,
        *,
        requires_grad: bool = False,
        include_morph: bool = False,
    ) -> torch.Tensor:
        """Return default `[B, 6]` (or `[B, 10]` if `include_morph=True`) differentiable params tensor."""
        vals = [
            self.default_wheel_mu,
            self.default_stiffness_scale,
            self.default_clutch_drag_nm,
            self.default_mass_scale,
            self.default_yaw_kp,
            self.default_yaw_kd,
        ]
        if include_morph:
            vals.extend([
                self.default_strip_thickness_scale,
                self.default_bow_height_scale,
                self.default_seg_length_scale,
                self.default_wheel_track_scale,
            ])
        base = torch.tensor(vals, device=self.device, dtype=torch.float32)
        t = base[None, :].repeat(self.batch, 1).contiguous()
        if requires_grad:
            t.requires_grad_(True)
        return t

    def default_morph_params(self, *, requires_grad: bool = False) -> torch.Tensor:
        """Return default `[B, 4]` morphology scales `(alpha_t, alpha_b, alpha_L, alpha_W) = (1, 1, 1, 1)`."""
        t = torch.ones((self.batch, 4), device=self.device, dtype=torch.float32)
        if requires_grad:
            t.requires_grad_(True)
        return t

    def pack_diff_params(
        self,
        diff_params: torch.Tensor | None = None,
        *,
        wheel_mu: torch.Tensor | float | None = None,
        stiffness_scale: torch.Tensor | float | None = None,
        clutch_drag_nm: torch.Tensor | float | None = None,
        mass_scale: torch.Tensor | float | None = None,
        yaw_kp: torch.Tensor | float | None = None,
        yaw_kd: torch.Tensor | float | None = None,
        strip_thickness_scale: torch.Tensor | float | None = None,
        bow_height_scale: torch.Tensor | float | None = None,
        seg_length_scale: torch.Tensor | float | None = None,
        wheel_track_scale: torch.Tensor | float | None = None,
        morph_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble `[B, 6]` or `[B, 10]` differentiable parameter tensor preserving autograd edges."""
        base_overrides = (wheel_mu, stiffness_scale, clutch_drag_nm, mass_scale, yaw_kp, yaw_kd)
        morph_overrides = (
            strip_thickness_scale,
            bow_height_scale,
            seg_length_scale,
            wheel_track_scale,
        )
        has_morph_kw = (morph_params is not None) or any(v is not None for v in morph_overrides)
        in_is_10 = (diff_params is not None) and (int(diff_params.shape[-1]) == 10)
        want_10 = bool(in_is_10 or has_morph_kw)
        out_dim = 10 if want_10 else 6

        if diff_params is not None and not has_morph_kw and all(v is None for v in base_overrides):
            if diff_params.ndim == 1:
                return diff_params[None, :].expand(self.batch, int(diff_params.numel())).contiguous()
            return diff_params

        if diff_params is None:
            base = self.default_diff_params(include_morph=want_10)
        else:
            base = diff_params.to(device=self.device, dtype=torch.float32)
            if base.ndim == 1:
                base = base[None, :].expand(self.batch, int(base.numel()))
            if want_10 and base.size(-1) == 6:
                ones4 = torch.ones((self.batch, 4), device=self.device, dtype=torch.float32)
                base = torch.cat((base, ones4), dim=-1)

        mp_cols: tuple[torch.Tensor | float | None, ...] = morph_overrides
        if morph_params is not None:
            mp = morph_params.to(device=self.device, dtype=torch.float32)
            if mp.ndim == 1:
                if mp.numel() != 4:
                    raise ValueError(f'morph_params must have 4 elements, got shape {tuple(mp.shape)}')
                mp = mp[None, :].expand(self.batch, 4)
            elif mp.ndim == 2:
                if mp.size(0) == 1 and self.batch > 1:
                    mp = mp.expand(self.batch, 4)
                if tuple(mp.shape) != (self.batch, 4):
                    raise ValueError(f'morph_params must have shape {(self.batch, 4)}, got {tuple(mp.shape)}')
            else:
                raise ValueError(f'morph_params must be 1D or 2D, got ndim={mp.ndim}')
            mp_cols = tuple(
                (mp[:, i] if morph_overrides[i] is None else morph_overrides[i])
                for i in range(4)
            )

        overrides = base_overrides + mp_cols if want_10 else base_overrides
        cols: list[torch.Tensor] = []
        for idx in range(out_dim):
            ov = overrides[idx]
            if ov is None:
                cols.append(base[:, idx])
            elif isinstance(ov, torch.Tensor):
                col = ov.to(device=self.device, dtype=torch.float32)
                if col.ndim == 0:
                    col = col.expand(self.batch)
                else:
                    col = col.reshape(self.batch)
                cols.append(col)
            else:
                cols.append(torch.full((self.batch,), float(ov), device=self.device, dtype=torch.float32))
        return torch.stack(cols, dim=-1).contiguous()

    def initial_state(
        self,
        *,
        settle_steps: int = 0,
        servo_neutral: float | None = None,
        diff_params: torch.Tensor | None = None,
    ) -> DiffRomState:
        """Build rest (or settled) initial Markov state for `self.batch` robots."""
        B = self.batch
        dev = self.device
        state = DiffRomState(
            x=self.rest_x[None].repeat(B, 1, 1).contiguous(),
            v=torch.zeros((B, 10, 6), device=dev, dtype=torch.float32),
            servo=torch.zeros((B, 10), device=dev, dtype=torch.float32),
            tension=torch.zeros((B, 20), device=dev, dtype=torch.float32),
            spin=torch.zeros((B, 20), device=dev, dtype=torch.float32),
            mem=torch.zeros((B, 20, 3), device=dev, dtype=torch.float32),
            rplay=torch.zeros((B, 20), device=dev, dtype=torch.float32),
            sink=torch.zeros((B, 20), device=dev, dtype=torch.float32),
        )
        n_set = int(settle_steps)
        if n_set > 0:
            sv_neut = float(self.hardware.servo_neutral_rad if servo_neutral is None else servo_neutral)
            with torch.no_grad():
                dp = self.pack_diff_params(diff_params)
                # Drop onto wheels first, then settle smoothly to servo_neutral
                drop_n = min(150, n_set // 3)
                if drop_n > 0:
                    sv_zero = torch.zeros((B, 1, 10), device=dev, dtype=torch.float32)
                    yw_zero = torch.zeros((B, 1, 4), device=dev, dtype=torch.float32)
                    _, _, _, state = self.rollout_diff(state, sv_zero, yw_zero, dp, substeps_per_step=drop_n)
                rem = n_set - drop_n
                if rem > 0:
                    sv_cmd = torch.full((B, 1, 10), sv_neut, device=dev, dtype=torch.float32)
                    yw_zero = torch.zeros((B, 1, 4), device=dev, dtype=torch.float32)
                    _, _, _, state = self.rollout_diff(state, sv_cmd, yw_zero, dp, substeps_per_step=rem)
            state = state.detach()
        return state

    def rollout_diff(
        self,
        state0: DiffRomState,
        servo_des: torch.Tensor,
        yaw_des: torch.Tensor,
        diff_params: torch.Tensor | None = None,
        *,
        substeps_per_step: int = 1,
        wheel_mu: torch.Tensor | float | None = None,
        stiffness_scale: torch.Tensor | float | None = None,
        clutch_drag_nm: torch.Tensor | float | None = None,
        mass_scale: torch.Tensor | float | None = None,
        yaw_kp: torch.Tensor | float | None = None,
        yaw_kd: torch.Tensor | float | None = None,
        strip_thickness_scale: torch.Tensor | float | None = None,
        bow_height_scale: torch.Tensor | float | None = None,
        seg_length_scale: torch.Tensor | float | None = None,
        wheel_track_scale: torch.Tensor | float | None = None,
        morph_params: torch.Tensor | None = None,
        return_metrics: bool = False,
        cot_dist_eps: float = 1e-3,
    ):
        """Differentiable `T`-step GPU rollout returning `(x_traj, v_traj, sv_traj, final_state)`
        (or `(x_traj, v_traj, sv_traj, final_state, metrics)` when `return_metrics=True`).

        Shapes:
          - `servo_des`:   `[B, T, 10]`
          - `yaw_des`:     `[B, T, 4]`
          - `diff_params`: `[B, 6]` or `[B, 10]` (optional; 6D auto-pads morph scales with `1.0`)
          - `x_traj`:      `[B, T, 10, 7]`
          - `v_traj`:      `[B, T, 10, 6]`
          - `sv_traj`:     `[B, T, 10]`
          - `metrics`:     `DiffRolloutMetrics(work, wall_energy, total_mass_kg, forward_dist_m, cot)`
        """
        dp = self.pack_diff_params(
            diff_params,
            wheel_mu=wheel_mu,
            stiffness_scale=stiffness_scale,
            clutch_drag_nm=clutch_drag_nm,
            mass_scale=mass_scale,
            yaw_kp=yaw_kp,
            yaw_kd=yaw_kd,
            strip_thickness_scale=strip_thickness_scale,
            bow_height_scale=bow_height_scale,
            seg_length_scale=seg_length_scale,
            wheel_track_scale=wheel_track_scale,
            morph_params=morph_params,
        )
        x_tr, v_tr, sv_tr, ten_e, sp_e, mem_e, rp_e, snk_e, work, wall_energy = _DiffRomRolloutFn.apply(
            self,
            int(substeps_per_step),
            state0.x,
            state0.v,
            state0.servo,
            state0.tension,
            state0.spin,
            state0.mem,
            state0.rplay,
            state0.sink,
            servo_des,
            yaw_des,
            dp,
        )
        final_state = DiffRomState(
            x=x_tr[:, -1],
            v=v_tr[:, -1],
            servo=sv_tr[:, -1],
            tension=ten_e,
            spin=sp_e,
            mem=mem_e,
            rplay=rp_e,
            sink=snk_e,
        )
        if not return_metrics:
            return x_tr, v_tr, sv_tr, final_state

        total_mass = compute_effective_total_mass_diff(self, dp)
        fwd_dist = state0.x[:, :, 0].mean(dim=1) - x_tr[:, -1, :, 0].mean(dim=1)
        cot = work / (total_mass * 9.81 * fwd_dist.clamp_min(float(cot_dist_eps)))
        metrics = DiffRolloutMetrics(
            work=work,
            wall_energy=wall_energy,
            total_mass_kg=total_mass,
            forward_dist_m=fwd_dist,
            cot=cot,
        )
        return x_tr, v_tr, sv_tr, final_state, metrics

    rollout = rollout_diff

    def step_diff(
        self,
        state: DiffRomState,
        servo_des: torch.Tensor,
        yaw_des: torch.Tensor,
        diff_params: torch.Tensor | None = None,
        *,
        substeps: int = 20,
        wheel_mu: torch.Tensor | float | None = None,
        stiffness_scale: torch.Tensor | float | None = None,
        clutch_drag_nm: torch.Tensor | float | None = None,
        mass_scale: torch.Tensor | float | None = None,
        yaw_kp: torch.Tensor | float | None = None,
        yaw_kd: torch.Tensor | float | None = None,
        strip_thickness_scale: torch.Tensor | float | None = None,
        bow_height_scale: torch.Tensor | float | None = None,
        seg_length_scale: torch.Tensor | float | None = None,
        wheel_track_scale: torch.Tensor | float | None = None,
        morph_params: torch.Tensor | None = None,
        return_metrics: bool = False,
        cot_dist_eps: float = 1e-3,
    ):
        """Single differentiable control step (`servo_des: [B, 10]`, `yaw_des: [B, 4]`) -> next `DiffRomState`."""
        res = self.rollout_diff(
            state,
            servo_des[:, None, :],
            yaw_des[:, None, :],
            diff_params,
            substeps_per_step=int(substeps),
            wheel_mu=wheel_mu,
            stiffness_scale=stiffness_scale,
            clutch_drag_nm=clutch_drag_nm,
            mass_scale=mass_scale,
            yaw_kp=yaw_kp,
            yaw_kd=yaw_kd,
            strip_thickness_scale=strip_thickness_scale,
            bow_height_scale=bow_height_scale,
            seg_length_scale=seg_length_scale,
            wheel_track_scale=wheel_track_scale,
            morph_params=morph_params,
            return_metrics=return_metrics,
            cot_dist_eps=cot_dist_eps,
        )
        if return_metrics:
            return res[3], res[4]
        return res[3]
