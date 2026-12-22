"""Pure first-principles open-loop wood-board dynamics, FP64 FEM calibration, and centered MC."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, mul, rotate
from serpworm.sim2real.dataset import ENV_DT, GAIT_FREQ_HZ, GAIT_ORDER

SIM_DT = 0.0005
SUBSTEPS_PER_FRAME = int(round(ENV_DT / SIM_DT))  # 20

# Oblique S-curve unit steering pattern (shared mechanical basis; strictly anti-symmetric L<->R)
B_L_UNIT_DEG = np.array([+10.0, +4.0, -2.0, -12.0], dtype=np.float64)

# Fixed physical bench constants (not tuned during v5 calibration)
FIXED_STRIP_CHORD_M = 0.1140
FIXED_PLATE_STOP_GAP_M = 0.068 + (FIXED_STRIP_CHORD_M - 0.101)  # 0.081 m
FIXED_STRIP_THICKNESS_M = 0.000220
FIXED_STRESS_FREE_BOW_M = 0.0300
FIXED_RAYLEIGH_BETA = 0.0005
FIXED_BACKLASH_DEG = 1.8
FIXED_STATIC_MU_RATIO = 1.15
FIXED_YAW_SF_NM = 0.035
FIXED_CAPSTAN_MU_THETA = 0.18
FIXED_TENDON_SLACK_M = 0.0114
FIXED_SERVO_DEADBAND_DEG = 0.50
FIXED_TAU_S = 0.030
FIXED_SLEW_RAD_S = 14.0
FIXED_WAVE_AMP_NOM_M = 0.0
FIXED_WAVE_K_NOM = 6.0

# 13 physical dynamics/session-trim params + 2 L30-only steering command params = 15 total (vs 29 in v4.1)
PARAM_NAMES: tuple[str, ...] = (
    'wheel_mu',
    'wheel_mu_lat_ratio',
    'wheel_rolling',
    'wheel_clutch_drag_nm',
    'wheel_patch_radius_m',
    'yaw_kp',
    'yaw_kd',
    'yaw_torque_limit_nm',
    'yaw_speed_limit_rad_s',
    'servo_neutral_deg',
    'phi_start_deg',
    'b_0_oct28_deg',
    'b_0_nov3_deg',
    's_L_scale',
    'b_L_unif_deg',
)

PARAM_BOUNDS_LO = np.array([
    0.28,   # 0: wheel_mu (also coupled wheel_pivot_mu == wheel_mu)
    0.85,   # 1: wheel_mu_lat_ratio (>= 0.85, physically realistic)
    0.008,  # 2: wheel_rolling
    0.0001, # 3: wheel_clutch_drag_nm
    0.0012, # 4: wheel_patch_radius_m
    12.0,   # 5: yaw_kp
    0.05,   # 6: yaw_kd
    0.72,   # 7: yaw_torque_limit_nm (loaded 5-6 V bus servo)
    4.8,    # 8: yaw_speed_limit_rad_s (DC motor no-load ceiling)
    46.0,   # 9: servo_neutral_deg (strictly > 38 deg crank takeup -> live tendon preload!)
    145.0,  # 10: phi_start_deg (step-start firmware phase)
    -1.5,   # 11: b_0_oct28_deg (Oct-28 F30 straight trim)
    -1.5,   # 12: b_0_nov3_deg (Nov-3 shared trim across F40, L30, and zero-shot R30)
    0.45,   # 13: s_L_scale (L30 steering gain)
    -4.0,   # 14: b_L_unif_deg (L30 steering uniform offset)
], dtype=np.float64)

PARAM_BOUNDS_HI = np.array([
    0.68,
    1.25,
    0.036,
    0.0018,
    0.0055,
    30.0,
    0.22,
    1.45,
    9.5,
    68.0,
    220.0,
    +1.5,
    +2.0,
    1.40,
    +4.0,
], dtype=np.float64)

PARAM_SEED_INIT = np.array([
    0.52,   # wheel_mu
    0.93,   # wheel_mu_lat_ratio
    0.022,  # wheel_rolling
    0.0006, # wheel_clutch_drag_nm
    0.0030, # wheel_patch_radius_m
    18.5,   # yaw_kp
    0.13,   # yaw_kd
    0.92,   # yaw_torque_limit_nm
    7.4,    # yaw_speed_limit_rad_s
    52.5,   # servo_neutral_deg (live >2 N tendon tension!)
    180.0,  # phi_start_deg
    +0.15,  # b_0_oct28_deg
    +0.65,  # b_0_nov3_deg
    0.85,   # s_L_scale
    -1.10,  # b_L_unif_deg
], dtype=np.float64)

# Single-plate physical observation convention locked from Step 1:
# Even plates (0,2,4,6,8) = PCB front plate carrying Vicon optical marker;
# Odd plates  (1,3,5,7,9) = CF rear plate carrying IMU.
MARKER_PLATE_OFFSET = 0  # 0::2 (even)
IMU_PLATE_OFFSET = 1     # 1::2 (odd)


@dataclass(frozen=True)
class V5DynamicsConfig:
    """Single-resolution exact dt=0.0005, els=16 Batched GPU Levenberg-Marquardt & MC config."""

    sim_dt: float = 0.0005
    elements_per_strip: int = 16
    n_lm_iters_fast: int = 6
    fast_rollout_s: float = 6.5
    n_lm_iters_full: int = 2
    full_rollout_s: float = 10.0
    reg_weight: float = 0.06
    mc_warmup_s: float = 1.0
    mc_record_s: float = 10.0
    seed: int = 202612215
    run_identifiability_audit: bool = True


def _halton(n: int, dim: int) -> np.ndarray:
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
    out = np.empty((n, dim), dtype=np.float64)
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


def compute_crank_tendon_takeup_m(
    servo_deg: float,
    *,
    horn_radius_m: float = 0.0250,
    guide_dist_m: float = 0.0360,
    slack_m: float = FIXED_TENDON_SLACK_M,
) -> tuple[float, float]:
    """Return ``(takeup_m, rigid_clamp_stretch_m)`` matching ``GPUCore`` eccentric crank geometry."""
    th = math.radians(float(servo_deg))
    d0 = abs(guide_dist_m - horn_radius_m)
    d = math.sqrt(horn_radius_m ** 2 + guide_dist_m ** 2 - 2.0 * horn_radius_m * guide_dist_m * math.cos(th))
    takeup = d - d0
    return takeup, max(0.0, takeup - slack_m)


def make_v5_base_hw(
    *,
    wheel_mu: float = 0.46,
    wheel_mu_lat_ratio: float = 1.00,
    wheel_rolling: float = 0.024,
    wheel_clutch_drag_nm: float = 0.0008,
    wheel_patch_radius_m: float = 0.0040,
    yaw_kp: float = 20.0,
    yaw_kd: float = 0.14,
    yaw_torque_limit_nm: float = 1.05,
    yaw_speed_limit_rad_s: float = 7.5,
    servo_neutral_deg: float = 56.0,
) -> HardwareConfig:
    """Build v5 base HardwareConfig with uniform Coulomb-consistent wood friction & live tendon preload."""
    hw = HardwareConfig.v9_needle_clutch(
        tendon_pairing='independent_10d',
        terrain='hard',
        wheel_rolling=wheel_rolling,
        clutch_drag_nm=wheel_clutch_drag_nm,
    )
    hw.strip_chord_m = FIXED_STRIP_CHORD_M
    hw.tendon_rest_base_m = FIXED_STRIP_CHORD_M
    hw.plate_stop_gap_m = FIXED_PLATE_STOP_GAP_M
    hw.strip_thickness_m = FIXED_STRIP_THICKNESS_M
    hw.stress_free_bow_m = FIXED_STRESS_FREE_BOW_M
    hw.strip_thin_shell_compat = False
    hw.timoshenko_shear = False
    hw.rayleigh_beta = FIXED_RAYLEIGH_BETA
    hw.ratchet_backlash_rad = math.radians(FIXED_BACKLASH_DEG)
    hw.wheel_static_mu_ratio = FIXED_STATIC_MU_RATIO
    hw.yaw_static_friction_nm = FIXED_YAW_SF_NM
    hw.tendon_capstan_mu_theta = FIXED_CAPSTAN_MU_THETA
    hw.tendon_slack_m = FIXED_TENDON_SLACK_M
    hw.servo_deadband_rad = math.radians(FIXED_SERVO_DEADBAND_DEG)

    hw.wheel_mu = float(wheel_mu)
    hw.wheel_pivot_mu = float(wheel_mu)  # Coulomb-consistent!
    hw.wheel_mu_lat_ratio = float(wheel_mu_lat_ratio)
    hw.wheel_rolling = float(wheel_rolling)
    hw.wheel_clutch_drag_nm = float(wheel_clutch_drag_nm)
    hw.wheel_patch_radius_m = float(wheel_patch_radius_m)
    hw.yaw_kp_nm_rad = float(yaw_kp)
    hw.yaw_kd_nms_rad = float(yaw_kd)
    hw.yaw_torque_limit_nm = float(yaw_torque_limit_nm)
    hw.yaw_speed_limit_rad_s = float(yaw_speed_limit_rad_s)
    hw.servo_neutral_deg = float(servo_neutral_deg)

    hw.yaw_hard_limit_deg = 65.0
    hw.yaw_action_limit_deg = 60.0
    hw.yaw_slew_rad_s = FIXED_SLEW_RAD_S
    hw.yaw_filter_tau_s = FIXED_TAU_S
    return hw


def _reset_core_state(core: GPUCore, neutral_rad: float) -> None:
    """Reset GPUCore buffers cleanly to rest state at ``neutral_rad``."""
    core.x.copy_(core.rest)
    core.v.zero_()
    core.servo.fill_(float(neutral_rad))
    core.target.fill_(float(neutral_rad))
    core.yaw.zero_()
    core.spin.zero_()
    core.angle.zero_()
    core.memory.zero_()
    core.ratchet_play.zero_()
    core.soil_sinkage.zero_()
    core.tension.zero_()
    core.support.zero_()
    core.failed.zero_()
    core.ground_geom.zero_()
    core.obs_field.zero_()
    core.pipe_cfg.zero_()
    core.use_plate_terrain.zero_()
    core.plate_terrain.zero_()
    if hasattr(core, 'last_slip'):
        core.last_slip.zero_()
    if hasattr(core, 'last_yaw_torque'):
        core.last_yaw_torque.zero_()
    if hasattr(core, 'last_yaw_cap'):
        core.last_yaw_cap.zero_()
    if hasattr(core, 'mass_scale'):
        core.mass_scale.fill_(1.0)


class _BusServoChainV5:
    """100 Hz first-order servo filter + slew cap + angular-velocity feedforward (zero delay at nominal)."""

    def __init__(
        self,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        kp: torch.Tensor,
        kd: torch.Tensor,
        *,
        tau_s: torch.Tensor | float = FIXED_TAU_S,
        slew_rad_s: float = FIXED_SLEW_RAD_S,
        ff_gain: float = 0.85,
    ) -> None:
        self.q_filt = torch.zeros((batch, 4), device=device, dtype=dtype)
        self.q_prev = torch.zeros((batch, 4), device=device, dtype=dtype)
        tau_t = tau_s if isinstance(tau_s, torch.Tensor) else torch.full((batch, 1), float(tau_s), device=device, dtype=dtype)
        self.alpha = ENV_DT / (tau_t.reshape(batch, 1).clamp_min(1e-4) + ENV_DT)
        self.max_step = float(slew_rad_s) * ENV_DT
        self.ff_kd_kp = float(ff_gain) * (kd / kp.clamp_min(1e-3)).reshape(batch, 1)
        self.max_eff_rad = math.radians(75.0)

    def step(self, q_des_rad: torch.Tensor) -> torch.Tensor:
        self.q_prev.copy_(self.q_filt)
        dq = (self.alpha * (q_des_rad - self.q_filt)).clamp(-self.max_step, self.max_step)
        self.q_filt.add_(dq)
        qd_filt = (self.q_filt - self.q_prev) / ENV_DT
        return (self.q_filt + self.ff_kd_kp * qd_filt).clamp(-self.max_eff_rad, self.max_eff_rad)


def build_openloop_command_params(
    gait: str,
    b_0_oct28_deg: float,
    b_0_nov3_deg: float,
    s_L_scale: float,
    b_L_unif_deg: float,
) -> dict[str, Any]:
    """Build strictly pure open-loop firmware command parameters (zero replay, zero 3f injection)."""
    if gait not in GAIT_ORDER:
        raise ValueError(f'Unknown gait: {gait!r}')
    amp_deg = 40.0 if gait == 'F40' else 30.0
    b_0 = float(b_0_oct28_deg) if gait == 'F30' else float(b_0_nov3_deg)
    b_steer_L = s_L_scale * B_L_UNIT_DEG + b_L_unif_deg
    if gait in ('F30', 'F40'):
        b_steer = np.zeros(4, dtype=np.float64)
    elif gait == 'L30':
        b_steer = b_steer_L
    else:
        # Strict anti-symmetric steering mirror; Nov-3 session trim b_0_nov3 is NOT mirrored!
        b_steer = -b_steer_L
    total_bias_deg = b_0 + b_steer
    return {
        'gait': gait,
        'amp_deg': amp_deg,
        'dphi_deg': 60.0,
        'freq_hz': GAIT_FREQ_HZ,
        'ramp_s': 0.0,
        'b_0_deg': b_0,
        'b_0_oct28_deg': float(b_0_oct28_deg),
        'b_0_nov3_deg': float(b_0_nov3_deg),
        'b_steer_deg': b_steer,
        'bias4_deg': total_bias_deg,
        'amp3_deg': 0.0,
    }


def _batch_metrics_v5(
    P_full: np.ndarray,
    WZ5_all: np.ndarray,
    k_start_idx: int,
    dt_s: float,
) -> dict[str, np.ndarray]:
    """Static-rest-aligned metrics over P_full [1+T_all, B, 5, 2] & WZ5_all [T_all, B, 5]."""
    L_full = -(P_full[:, :, 1:, :] - P_full[:, :, :-1, :])
    ang_full = np.unwrap(np.arctan2(L_full[..., 1], L_full[..., 0]), axis=0)
    hdg_full = ang_full.mean(axis=2)
    hdg_rest = hdg_full[0:1, :]

    P_act = P_full[1 + k_start_idx:]
    WZ_act = WZ5_all[k_start_idx:]
    hdg_act = hdg_full[1 + k_start_idx:]
    j_full = np.rad2deg(ang_full[:, :, 1:] - ang_full[:, :, :-1])
    j_delta3 = np.mean(j_full[1 + k_start_idx:] - j_full[0:1], axis=0)

    com = P_act.mean(axis=2)
    xr = -(com[:, :, 0] - com[0:1, :, 0])
    yr = -(com[:, :, 1] - com[0:1, :, 1])
    c0, s0 = np.cos(-hdg_rest), np.sin(-hdg_rest)
    x_al = c0 * xr - s0 * yr
    y_al = s0 * xr + c0 * yr
    hdg_al = hdg_act - hdg_rest
    hdg_deg = np.rad2deg(hdg_al)

    vx = np.gradient(x_al, dt_s, axis=0)
    vy = np.gradient(y_al, dt_s, axis=0)
    ch, sh = np.cos(hdg_al), np.sin(hdg_al)
    v_fwd_t = vx * ch + vy * sh
    v_lat_t = -vx * sh + vy * ch

    T, B = P_act.shape[0], P_act.shape[1]
    t = np.arange(T, dtype=np.float64) * dt_s
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    X1 = np.column_stack([np.sin(w * t), np.cos(w * t), t, np.ones_like(t)])
    coef1, *_ = np.linalg.lstsq(X1, hdg_deg, rcond=None)
    hdg_1f = np.hypot(coef1[0], coef1[1])
    yaw_rate = coef1[2]
    phi0_deg = np.rad2deg(np.arctan2(coef1[1], coef1[0]))

    X3 = np.column_stack([np.sin(3.0 * w * t), np.cos(3.0 * w * t), np.ones_like(t)])
    c3, *_ = np.linalg.lstsq(X3, WZ_act[:, :, 2], rcond=None)
    w3_s3 = np.hypot(c3[0], c3[1])

    wz5_rms = np.sqrt(np.mean(WZ_act * WZ_act, axis=0))
    return {
        'x_al': x_al,
        'y_al': y_al,
        'hdg_deg': hdg_deg,
        'v_fwd_t': v_fwd_t,
        'v_fwd': v_fwd_t.mean(axis=0),
        'v_lat_rms': np.sqrt(np.mean(v_lat_t * v_lat_t, axis=0)),
        'yaw_rate': yaw_rate,
        'hdg_1f_deg': hdg_1f,
        'hdg_0_deg': hdg_deg[0],
        'phi0_deg': phi0_deg,
        'j_delta3': j_delta3,
        'wz5_rms': wz5_rms,
        'w3_S3': w3_s3,
    }


def _apply_uniform_params(
    core: GPUCore,
    X_b: np.ndarray,
    *,
    wave_amp: float = 0.0,
    wave_kx: float = FIXED_WAVE_K_NOM,
    wave_ky: float = FIXED_WAVE_K_NOM,
    slope_y: float = 0.0,
) -> None:
    """Apply uniform Coulomb-consistent wood/actuator params [B, 15] (uses cols 0..9) to GPUCore."""
    B = X_b.shape[0]
    pt = torch.as_tensor(X_b, device=core.device, dtype=core.dtype)
    core.wheel_mu[:, 0, 0].copy_(pt[:, 0])
    core.env_terrain[:, 4].copy_(pt[:, 1])
    core.env_terrain[:, 0].copy_(pt[:, 2])
    core.env_dynamics[:, 7].copy_(pt[:, 3])
    core.env_dynamics[:, 2].copy_(pt[:, 4])
    core.env_dynamics[:, 0].fill_(math.radians(FIXED_BACKLASH_DEG))
    core.env_dynamics[:, 1].fill_(FIXED_STATIC_MU_RATIO)
    core.env_dynamics[:, 3].fill_(FIXED_CAPSTAN_MU_THETA)
    core.env_dynamics[:, 4].fill_(FIXED_TENDON_SLACK_M)
    core.env_dynamics[:, 5].fill_(FIXED_YAW_SF_NM)
    core.env_dynamics[:, 6].fill_(math.radians(FIXED_SERVO_DEADBAND_DEG))
    core.yaw_kp.copy_(pt[:, 5])
    core.yaw_kd.copy_(pt[:, 6])
    core.yaw_torque_limit.copy_(pt[:, 7])
    core.yaw_speed_limit.copy_(pt[:, 8])
    core.rayleigh_beta_env.fill_(FIXED_RAYLEIGH_BETA)
    neu_rad = torch.deg2rad(pt[:, 9])[:, None].expand(B, 10)
    core.servo.copy_(neu_rad)
    core.target.copy_(neu_rad)
    # Note: wheel_pivot_mu is a scalar float inside fused_physics.cu kernel.
    core.wheel_pivot_mu = float(np.mean(X_b[:, 0]))
    core.use_plate_terrain.fill_(False)

    gg = torch.zeros((B, 5), device=core.device, dtype=core.dtype)
    gg[:, 1] = float(slope_y)
    gg[:, 2] = float(wave_amp)
    gg[:, 3] = float(wave_kx)
    gg[:, 4] = float(wave_ky)
    core.ground_geom.copy_(gg)


def _eval_train3_batch(
    core: GPUCore,
    X_pop: np.ndarray,
    *,
    rollout_s: float,
    stride: int,
    pivot_mu: float | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate N candidates simultaneously on F30 [0:N], F40 [N:2N], and L30 [2N:3N] in FP64 FEM."""
    N = X_pop.shape[0]
    B = 3 * N
    assert core.batch == B
    dt_eff = float(core.dt)
    sub_eff = int(round(ENV_DT / dt_eff))
    neu_init = math.radians(float(np.mean(X_pop[:, 9])))
    _reset_core_state(core, neu_init)

    X_3 = np.concatenate([X_pop, X_pop, X_pop], axis=0)
    _apply_uniform_params(core, X_3, wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(X_pop[0, 0] if pivot_mu is None else pivot_mu)
    core.advance_steps(int(round(0.25 / dt_eff)))

    P_rest = core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy()
    t_rest_per_env = core.tension[:N].mean(dim=(1, 2)).cpu().numpy()
    span_rest_per_env = np.linalg.norm(np.diff(P_rest[:N], axis=1), axis=2).sum(axis=1)

    amp_deg = np.full((B, 4), 30.0, dtype=np.float64)
    amp_deg[N:2 * N] = 40.0
    dphi_deg = np.array([0.0, 60.0, 120.0, 180.0], dtype=np.float64)[None, :]
    phi_deg = X_3[:, 10:11] + dphi_deg

    bias_deg = np.zeros((B, 4), dtype=np.float64)
    bias_deg[:N] = X_pop[:, 11:12]  # Oct-28 F30 trim
    bias_deg[N:2 * N] = X_pop[:, 12:13]  # Nov-3 F40 trim
    bias_deg[2 * N:] = X_pop[:, 12:13] + X_pop[:, 13:14] * B_L_UNIT_DEG[None, :] + X_pop[:, 14:15]  # Nov-3 L30

    amp_t = torch.deg2rad(torch.as_tensor(amp_deg, device=core.device, dtype=core.dtype))
    phi_t = torch.deg2rad(torch.as_tensor(phi_deg, device=core.device, dtype=core.dtype))
    bias_t = torch.deg2rad(torch.as_tensor(bias_deg, device=core.device, dtype=core.dtype))

    servo = _BusServoChainV5(B, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
    total_frames = int(round(rollout_s / ENV_DT))
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    Pr: list[np.ndarray] = []
    WZr: list[np.ndarray] = []
    for k in range(total_frames):
        t = k * ENV_DT
        qd = amp_t * torch.sin(w * t + phi_t) + bias_t
        core.yaw.copy_(servo.step(qd))
        core.advance_steps(sub_eff)
        if k % stride == 0:
            Pr.append(core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy())
            WZr.append(core.v[:, IMU_PLATE_OFFSET:10:2, 5].cpu().numpy())

    if bool(core.failed.item()):
        core.failed.zero_()
    P_full = np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0)
    WZ_all = np.stack(WZr, 0)
    m = _batch_metrics_v5(P_full, WZ_all, 100 // stride, ENV_DT * stride)
    m['valid'] = np.all(np.isfinite(P_full), axis=(0, 2, 3)) & np.all(np.isfinite(WZ_all), axis=(0, 2))
    m['t_rest_n'] = t_rest_per_env
    m['span_rest_m'] = span_rest_per_env
    return m


def _compute_train3_residuals(
    m: dict[str, np.ndarray],
    X_pop: np.ndarray,
    tr_f30: dict[str, Any],
    tr_f40: dict[str, Any],
    tr_l30: dict[str, Any],
    *,
    reg_weight: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 39-D physical residual matrix [N, 39] and regularized total loss [N].

    Strictly uses F30_train (Oct-28), F40_train (early Nov-3), and L30_train (early Nov-3).
    Zero R30 or held-out test data touched!
    """
    N = X_pop.shape[0]
    cols: list[np.ndarray] = []
    for gi, gname, tr in ((0, 'F30', tr_f30), (1, 'F40', tr_f40), (2, 'L30', tr_l30)):
        sl = slice(gi * N, (gi + 1) * N)
        dphi = ((m['phi0_deg'][sl] - tr['phi0_mean_deg'] + 180.0) % 360.0) - 180.0
        w3_wt = math.sqrt(2.8 if gname == 'F40' else 1.8)
        cols.extend([
            math.sqrt(4.5) * (m['v_fwd'][sl] - tr['v_fwd_mean']) / 0.014,
            math.sqrt(3.5) * (m['v_lat_rms'][sl] - tr['v_lat_rms_mean']) / 0.010,
            math.sqrt(4.0) * (m['yaw_rate'][sl] - tr['yaw_rate_mean']) / 0.35,
            math.sqrt(2.2) * (m['hdg_1f_deg'][sl] - tr['hdg_1f_mean']) / 0.65,
            math.sqrt(1.5) * (m['hdg_0_deg'][sl] - tr['hdg_0_mean']) / 2.2,
            math.sqrt(1.2) * dphi / 8.0,
            w3_wt * (m['w3_S3'][sl] - tr['w3_S3_mean']) / 0.16,
        ])
        w5_t = np.asarray(tr['wz5_rms_mean'], dtype=np.float64)
        w5_sc = math.sqrt(2.6 / 5.0) / 0.20
        for k in range(5):
            cols.append(w5_sc * (m['wz5_rms'][sl, k] - w5_t[k]))

    jd_t = np.asarray(tr_l30['j_delta3_mean'], dtype=np.float64)
    jd_sc = math.sqrt(1.2 / 3.0) / 2.5
    for k in range(3):
        cols.append(jd_sc * (m['j_delta3'][2 * N:, k] - jd_t[k]))

    R_phys = np.column_stack(cols)
    mid = 0.5 * (PARAM_BOUNDS_LO + PARAM_BOUNDS_HI)
    span = PARAM_BOUNDS_HI - PARAM_BOUNDS_LO
    reg = float(reg_weight) * np.sum(((X_pop - mid[None, :]) / span[None, :]) ** 2, axis=1)
    loss_phys = np.sum(R_phys * R_phys, axis=1)
    loss_tot = loss_phys + reg

    valid_all = m['valid'][:N] & m['valid'][N:2 * N] & m['valid'][2 * N:]
    valid_ok = valid_all & np.all(np.isfinite(R_phys), axis=1) & np.isfinite(loss_tot)
    loss_tot[~valid_ok] = 1e9
    return R_phys, loss_tot, valid_ok


def _run_identifiability_audit(
    core: GPUCore,
    x_best: np.ndarray,
    tr_f30: dict[str, Any],
    tr_f40: dict[str, Any],
    tr_l30: dict[str, Any],
    cfg: V5DynamicsConfig,
) -> dict[str, Any]:
    """Compute central-difference Gauss-Newton Jacobian & bound-clamping audit on exact FP64 FEM."""
    dim = len(x_best)
    span = PARAM_BOUNDS_HI - PARAM_BOUNDS_LO
    delta = 0.015 * span
    X_fd = np.repeat(x_best[None, :], 2 * dim, axis=0)
    h_used = np.zeros(dim, dtype=np.float64)
    for d in range(dim):
        lo_d, hi_d = PARAM_BOUNDS_LO[d], PARAM_BOUNDS_HI[d]
        hd = min(delta[d], 0.49 * min(x_best[d] - lo_d, hi_d - x_best[d]))
        hd = max(hd, 1e-6 * span[d])
        X_fd[2 * d, d] = np.clip(x_best[d] + hd, lo_d, hi_d)
        X_fd[2 * d + 1, d] = np.clip(x_best[d] - hd, lo_d, hi_d)
        h_used[d] = 0.5 * (X_fd[2 * d, d] - X_fd[2 * d + 1, d])

    n_chunk = core.batch // 3
    res_pm = np.zeros((2 * dim, 39), dtype=np.float64)
    ok_pm = np.zeros(2 * dim, dtype=bool)
    for start in range(0, 2 * dim, n_chunk):
        end = min(start + n_chunk, 2 * dim)
        k_act = end - start
        X_pad = np.repeat(x_best[None, :], n_chunk, axis=0)
        X_pad[:k_act] = X_fd[start:end]
        m_c = _eval_train3_batch(
            core, X_pad, rollout_s=cfg.fast_rollout_s, stride=2, pivot_mu=float(x_best[0]),
        )
        R_c, _, ok_c = _compute_train3_residuals(
            m_c, X_pad, tr_f30, tr_f40, tr_l30, reg_weight=cfg.reg_weight,
        )
        res_pm[start:end] = R_c[:k_act]
        ok_pm[start:end] = ok_c[:k_act]

    J = np.zeros((39, dim), dtype=np.float64)
    for d in range(dim):
        if ok_pm[2 * d] and ok_pm[2 * d + 1]:
            step_norm = (2.0 * h_used[d]) / max(span[d], 1e-12)
            J[:, d] = (res_pm[2 * d] - res_pm[2 * d + 1]) / max(step_norm, 1e-12)

    svals = np.linalg.svd(J, compute_uv=False)
    cond = float(svals[0] / max(svals[-1], 1e-12))
    sens_norms = np.linalg.norm(J, axis=0)
    clamped = []
    rel_pos = (x_best - PARAM_BOUNDS_LO) / span
    for d, name in enumerate(PARAM_NAMES):
        if rel_pos[d] <= 0.01 or rel_pos[d] >= 0.99:
            clamped.append({'name': name, 'rel_pos': float(rel_pos[d]), 'value': float(x_best[d])})

    return {
        'n_residuals': int(J.shape[0]),
        'n_params': int(dim),
        'jacobian_singular_values': [float(v) for v in svals],
        'jacobian_cond': cond,
        'param_sensitivity_norm': {name: float(sens_norms[d]) for d, name in enumerate(PARAM_NAMES)},
        'param_rel_pos': {name: float(rel_pos[d]) for d, name in enumerate(PARAM_NAMES)},
        'clamped_params': clamped,
    }


def _diag_4gaits_nominal(x_best: np.ndarray, data: dict[str, Any], cfg: V5DynamicsConfig) -> None:
    """Quick 4-gait nominal diagnostic on exact high-res FP64 FEM before launching 64-MC."""
    hw_nom = make_v5_base_hw(
        wheel_mu=float(x_best[0]),
        wheel_mu_lat_ratio=float(x_best[1]),
        wheel_rolling=float(x_best[2]),
        wheel_clutch_drag_nm=float(x_best[3]),
        wheel_patch_radius_m=float(x_best[4]),
        yaw_kp=float(x_best[5]),
        yaw_kd=float(x_best[6]),
        yaw_torque_limit_nm=float(x_best[7]),
        yaw_speed_limit_rad_s=float(x_best[8]),
        servo_neutral_deg=float(x_best[9]),
    )
    dt_eff = cfg.sim_dt
    sub_eff = int(round(ENV_DT / dt_eff))
    core = GPUCore(
        count=5, batch=4, dt=dt_eff, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
        elements_per_strip=cfg.elements_per_strip,
    )
    _reset_core_state(core, math.radians(float(x_best[9])))
    X4 = np.repeat(x_best[None, :], 4, axis=0)
    _apply_uniform_params(core, X4, wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(x_best[0])
    core.advance_steps(int(round(0.25 / dt_eff)))
    P_rest = core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy()

    amp_deg = np.zeros((4, 4), dtype=np.float64)
    bias_deg = np.zeros((4, 4), dtype=np.float64)
    for gi, g in enumerate(GAIT_ORDER):
        cmd = build_openloop_command_params(
            g, float(x_best[11]), float(x_best[12]), float(x_best[13]), float(x_best[14]),
        )
        amp_deg[gi] = cmd['amp_deg']
        bias_deg[gi] = cmd['bias4_deg']
    dphi_deg = np.array([0.0, 60.0, 120.0, 180.0], dtype=np.float64)[None, :]
    amp_t = torch.deg2rad(torch.as_tensor(amp_deg, device=core.device, dtype=core.dtype))
    phi_t = torch.deg2rad(torch.as_tensor(float(x_best[10]) + dphi_deg, device=core.device, dtype=core.dtype))
    bias_t = torch.deg2rad(torch.as_tensor(bias_deg, device=core.device, dtype=core.dtype))

    servo = _BusServoChainV5(4, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    Pr, WZr = [], []
    for k in range(int(round(10.0 / ENV_DT))):
        t = k * ENV_DT
        core.yaw.copy_(servo.step(amp_t * torch.sin(w * t + phi_t) + bias_t))
        core.advance_steps(sub_eff)
        Pr.append(core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy())
        WZr.append(core.v[:, IMU_PLATE_OFFSET:10:2, 5].cpu().numpy())
    del core
    torch.cuda.empty_cache()

    m = _batch_metrics_v5(np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0), np.stack(WZr, 0), 100, ENV_DT)
    print('[V5.2 4-Gait Nominal Pre-MC Check (R30 ZERO-SHOT)]', flush=True)
    for gi, g in enumerate(GAIT_ORDER):
        te = data['gaits'][g]['test']
        ve = 100.0 * abs(m['v_fwd'][gi] - te['v_fwd_mean']) / max(abs(te['v_fwd_mean']), 1e-9)
        print(
            f"  {g}: v={m['v_fwd'][gi]:.3f} (real {te['v_fwd_mean']:.3f}, {ve:.1f}%) "
            f"vl={m['v_lat_rms'][gi]:.3f} ({te['v_lat_rms_mean']:.3f}) "
            f"yr={m['yaw_rate'][gi]:+.2f} ({te['yaw_rate_mean']:+.2f}) "
            f"h1={m['hdg_1f_deg'][gi]:.1f} ({te['hdg_1f_mean']:.1f}) "
            f"h0={m['hdg_0_deg'][gi]:+.1f} ({te['hdg_0_mean']:+.1f}) "
            f"w3={m['w3_S3'][gi]:.2f} ({te['w3_S3_mean']:.2f}) "
            f"w5={np.round(m['wz5_rms'][gi], 2).tolist()}",
            flush=True,
        )


def _solve_lm_step(H: np.ndarray, diag_H: np.ndarray, g: np.ndarray, lam: float) -> np.ndarray:
    A = H + float(lam) * np.diag(diag_H)
    try:
        return np.linalg.solve(A, -g)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(A, -g, rcond=None)
        return sol


def run_v5_calibration(
    data: dict[str, Any],
    cfg: V5DynamicsConfig | None = None,
) -> dict[str, Any]:
    """Single-resolution exact dt=0.0005, els=16 Batched GPU LM on F30/F40/L30 early-10 (R30 100% unseen!)."""
    cfg = cfg or V5DynamicsConfig()
    t_start = time.perf_counter()
    tr_f30 = data['gaits']['F30']['train']
    tr_f40 = data['gaits']['F40']['train']
    tr_l30 = data['gaits']['L30']['train']
    dim = len(PARAM_NAMES)
    assert dim == 15
    lo, hi = PARAM_BOUNDS_LO, PARAM_BOUNDS_HI
    span = hi - lo
    s_lo = lo + 0.015 * span
    s_hi = hi - 0.015 * span

    N = dim + 1  # 16 candidates per batch (1 base + 15 FD perturbations)
    B = 3 * N    # 48 parallel envs on exact dt=0.0005, els=16
    core = GPUCore(
        count=5, batch=B, dt=cfg.sim_dt, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=make_v5_base_hw(),
        elements_per_strip=cfg.elements_per_strip,
    )

    # Warm multi-start screen: 4 physics-verified sweet-spot seeds + 12 interior Halton points
    X_init = lo[None, :] + (0.10 + 0.80 * _halton(N, dim)) * span[None, :]
    base_seed = PARAM_SEED_INIT.copy()
    X_init[0] = base_seed
    s1 = base_seed.copy(); s1[[0, 1, 2, 7, 8, 9]] = [0.48, 0.92, 0.020, 0.96, 6.8, 54.0]; X_init[1] = s1
    s2 = base_seed.copy(); s2[[0, 1, 2, 7, 8, 9]] = [0.55, 0.96, 0.024, 0.90, 7.2, 51.5]; X_init[2] = s2
    s3 = base_seed.copy(); s3[[0, 1, 2, 7, 8, 9]] = [0.46, 0.90, 0.019, 1.05, 6.2, 55.0]; X_init[3] = s3
    X_init = np.clip(X_init, s_lo, s_hi)

    m0 = _eval_train3_batch(core, X_init, rollout_s=cfg.fast_rollout_s, stride=2)
    _, loss0, ok0 = _compute_train3_residuals(m0, X_init, tr_f30, tr_f40, tr_l30, reg_weight=cfg.reg_weight)
    best_idx = int(np.argmin(loss0))
    if not bool(ok0[best_idx]):
        raise RuntimeError('All V5.2 warm multi-start seeds failed!')
    x_best = X_init[best_idx].copy()
    cur_loss = float(loss0[best_idx])
    t_rest_best = float(m0['t_rest_n'][best_idx])
    span_rest_best = float(m0['span_rest_m'][best_idx])
    print(
        f"[V5.2 Init] seed={best_idx} loss={cur_loss:.2f} | "
        f"F30 v={m0['v_fwd'][best_idx]:.3f} vl={m0['v_lat_rms'][best_idx]:.3f} yr={m0['yaw_rate'][best_idx]:+.2f} | "
        f"F40 v={m0['v_fwd'][N+best_idx]:.3f} w3={m0['w3_S3'][N+best_idx]:.2f} | "
        f"L30 v={m0['v_fwd'][2*N+best_idx]:.3f} yr={m0['yaw_rate'][2*N+best_idx]:+.2f} | "
        f"mu={x_best[0]:.3f} rr={x_best[2]:.3f} tlim={x_best[7]:.2f} neu={x_best[9]:.1f} T={t_rest_best:.2f}N",
        flush=True,
    )

    lm_fast_hist: list[float] = [cur_loss]
    lm_full_hist: list[float] = []

    def _run_lm_phase(phase_name: str, n_iters: int, roll_s: float, stride: int, max_step_base: float) -> list[float]:
        nonlocal x_best, cur_loss, t_rest_best, span_rest_best
        hist: list[float] = []
        stall_cnt = 0
        for it in range(n_iters):
            fd_frac = (0.024 if it < 3 else 0.014) if phase_name == 'FAST' else 0.010
            X_jac = np.repeat(x_best[None, :], N, axis=0)
            du_fd = np.zeros(dim, dtype=np.float64)
            u_cur = (x_best - lo) / span
            for d in range(dim):
                sign = 1.0 if u_cur[d] <= 0.85 else -1.0
                cand = float(np.clip(x_best[d] + sign * fd_frac * span[d], s_lo[d], s_hi[d]))
                if abs(cand - x_best[d]) < 1e-6 * span[d]:
                    cand = float(np.clip(x_best[d] - sign * fd_frac * span[d], s_lo[d], s_hi[d]))
                X_jac[1 + d, d] = cand
                du_fd[d] = (cand - x_best[d]) / span[d]

            m_j = _eval_train3_batch(core, X_jac, rollout_s=roll_s, stride=stride, pivot_mu=float(x_best[0]))
            R_j, loss_j, ok_j = _compute_train3_residuals(
                m_j, X_jac, tr_f30, tr_f40, tr_l30, reg_weight=cfg.reg_weight,
            )
            if not bool(ok_j[0]):
                raise RuntimeError(f'LM base point failed at {phase_name} iter {it + 1}!')
            base_loss_eval = float(loss_j[0])
            r0 = R_j[0]
            J = np.zeros((39, dim), dtype=np.float64)
            for d in range(dim):
                if ok_j[1 + d] and abs(du_fd[d]) > 1e-9:
                    J[:, d] = (R_j[1 + d] - r0) / du_fd[d]

            # Track if any perturbed Jacobian point itself beat base_loss_eval
            ord_j = np.argsort(loss_j)
            best_a_idx = int(ord_j[0])
            best_a_x = X_jac[best_a_idx].copy() if (best_a_idx > 0 and loss_j[best_a_idx] < base_loss_eval) else x_best.copy()

            # Normal equations in normalized coordinates u = (x - lo) / span
            g = J.T @ r0 + cfg.reg_weight * (u_cur - 0.5)
            H = J.T @ J + cfg.reg_weight * np.eye(dim)
            diag_H = np.maximum(np.diag(H), 1.0)

            X_try = np.repeat(x_best[None, :], N, axis=0)
            X_try[0] = best_a_x
            lams_wide = (0.005, 0.02, 0.08, 0.30, 1.2, 5.0, 20.0, 80.0)
            for k, lam in enumerate(lams_wide):
                du = _solve_lm_step(H, diag_H, g, lam)
                mx = float(np.max(np.abs(du)))
                if mx > max_step_base:
                    du = du * (max_step_base / mx)
                X_try[1 + k] = np.clip(x_best + du * span, s_lo, s_hi)

            lams_tight = (0.02, 0.15, 1.0, 8.0)
            tight_cap = min(0.045, 0.5 * max_step_base)
            for k, lam in enumerate(lams_tight):
                du = _solve_lm_step(H, diag_H, g, lam)
                mx = float(np.max(np.abs(du)))
                if mx > tight_cap:
                    du = du * (tight_cap / mx)
                X_try[9 + k] = np.clip(x_best + du * span, s_lo, s_hi)

            grad_dir = -g / diag_H
            gnrm = float(np.max(np.abs(grad_dir)))
            if gnrm > 1e-12:
                grad_unit = grad_dir / gnrm
            else:
                grad_unit = np.zeros(dim, dtype=np.float64)
            for k, alpha in enumerate((0.02, 0.06, 0.15)):
                X_try[13 + k] = np.clip(x_best + (alpha * grad_unit) * span, s_lo, s_hi)

            m_t = _eval_train3_batch(core, X_try, rollout_s=roll_s, stride=stride, pivot_mu=float(x_best[0]))
            _, loss_t, ok_t = _compute_train3_residuals(
                m_t, X_try, tr_f30, tr_f40, tr_l30, reg_weight=cfg.reg_weight,
            )
            best_t = int(np.argmin(loss_t))
            prev_ref = cur_loss if phase_name == 'FAST' else (base_loss_eval if it == 0 else cur_loss)
            accepted = False
            if bool(ok_t[best_t]) and float(loss_t[best_t]) < (base_loss_eval if it == 0 and phase_name == 'FULL' else cur_loss):
                rel_imp = (prev_ref - float(loss_t[best_t])) / max(prev_ref, 1e-9)
                x_best = X_try[best_t].copy()
                cur_loss = float(loss_t[best_t])
                t_rest_best = float(m_t['t_rest_n'][best_t])
                span_rest_best = float(m_t['span_rest_m'][best_t])
                accepted = True
                m_log, i_log = m_t, best_t
                stall_cnt = 0 if rel_imp > 0.001 else stall_cnt + 1
            else:
                if phase_name == 'FULL' and it == 0:
                    cur_loss = base_loss_eval
                    t_rest_best = float(m_j['t_rest_n'][0])
                    span_rest_best = float(m_j['span_rest_m'][0])
                m_log, i_log = m_j, 0
                stall_cnt += 1

            hist.append(cur_loss)
            print(
                f"[V5.2 LM-{phase_name} {it+1}/{n_iters}] {'ACC' if accepted else 'REJ'}(idx={best_t}) "
                f"loss={cur_loss:.2f} (base={base_loss_eval:.2f}) | "
                f"F30 v={m_log['v_fwd'][i_log]:.3f} vl={m_log['v_lat_rms'][i_log]:.3f} yr={m_log['yaw_rate'][i_log]:+.2f} | "
                f"F40 v={m_log['v_fwd'][N+i_log]:.3f} w3={m_log['w3_S3'][N+i_log]:.2f} | "
                f"L30 v={m_log['v_fwd'][2*N+i_log]:.3f} yr={m_log['yaw_rate'][2*N+i_log]:+.2f} | "
                f"mu={x_best[0]:.3f} rr={x_best[2]:.3f} tlim={x_best[7]:.2f} neu={x_best[9]:.1f} "
                f"b0n={x_best[12]:+.2f} T={t_rest_best:.2f}N",
                flush=True,
            )
            if phase_name == 'FAST' and stall_cnt >= 2:
                print(f"[V5.2 LM-FAST] converged early at iter {it+1}; moving to 10.0s full polish.", flush=True)
                break
        return hist

    lm_fast_hist.extend(_run_lm_phase('FAST', cfg.n_lm_iters_fast, cfg.fast_rollout_s, 2, 0.14))
    lm_full_hist.extend(_run_lm_phase('FULL', cfg.n_lm_iters_full, cfg.full_rollout_s, 1, 0.06))

    ident = (
        _run_identifiability_audit(core, x_best, tr_f30, tr_f40, tr_l30, cfg)
        if cfg.run_identifiability_audit else {}
    )
    del core
    torch.cuda.empty_cache()

    takeup_m, clamp_ext_m = compute_crank_tendon_takeup_m(float(x_best[9]))
    params_dict = {name: float(x_best[d]) for d, name in enumerate(PARAM_NAMES)}
    params_dict['wheel_pivot_mu'] = float(x_best[0])
    params_dict.update({
        'elapsed_s': time.perf_counter() - t_start,
        'final_best_loss': cur_loss,
        'lm_fast_history_losses': lm_fast_hist,
        'lm_full_history_losses': lm_full_hist,
        'params15': [float(v) for v in x_best],
        'strip_chord_m': FIXED_STRIP_CHORD_M,
        'tendon_rest_base_m': FIXED_STRIP_CHORD_M,
        'plate_stop_gap_m': FIXED_PLATE_STOP_GAP_M,
        'strip_thickness_m': FIXED_STRIP_THICKNESS_M,
        'stress_free_bow_m': FIXED_STRESS_FREE_BOW_M,
        'strip_thin_shell_compat': False,
        'timoshenko_shear': False,
        'rayleigh_beta': FIXED_RAYLEIGH_BETA,
        'ratchet_backlash_deg': FIXED_BACKLASH_DEG,
        'wheel_static_mu_ratio': FIXED_STATIC_MU_RATIO,
        'yaw_static_friction_nm': FIXED_YAW_SF_NM,
        'tendon_capstan_mu_theta': FIXED_CAPSTAN_MU_THETA,
        'tendon_slack_m': FIXED_TENDON_SLACK_M,
        'servo_deadband_deg': FIXED_SERVO_DEADBAND_DEG,
        'tau_s': FIXED_TAU_S,
        'slew_rad_s': FIXED_SLEW_RAD_S,
        'ramp_s': 0.0,
        'marker_plate_offset': MARKER_PLATE_OFFSET,
        'imu_plate_offset': IMU_PLATE_OFFSET,
        'rest_span_m': span_rest_best,
        'rest_tendon_tension_n': t_rest_best,
        'crank_takeup_mm': takeup_m * 1000.0,
        'crank_clamp_stretch_mm': clamp_ext_m * 1000.0,
        'b_L30_total_deg': build_openloop_command_params('L30', float(x_best[11]), float(x_best[12]), float(x_best[13]), float(x_best[14]))['bias4_deg'].tolist(),
        'b_R30_mirror_total_deg': build_openloop_command_params('R30', float(x_best[11]), float(x_best[12]), float(x_best[13]), float(x_best[14]))['bias4_deg'].tolist(),
        'identifiability': ident,
    })
    print(
        f"[V5.2 Cal Done] {params_dict['elapsed_s']:.1f}s | final_loss={cur_loss:.2f} | "
        f"rest_L={span_rest_best:.4f}m | T_rest={t_rest_best:.2f}N | "
        f"cond(J)={ident.get('jacobian_cond', float('nan')):.1f} | "
        f"clamped={len(ident.get('clamped_params', []))}",
        flush=True,
    )
    _diag_4gaits_nominal(x_best, data, cfg)
    return params_dict


def sample_v5_mc_params(
    cal: dict[str, Any],
    n_mc: int,
    seed: int,
    base_plate_masses: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Sample strictly nominal-centered, zero-mean stochastic wood/actuator/tendon perturbations.

    Row 0 is ALWAYS exact nominal; rows 1..n_mc are centered symmetric draws around nominal.
    """
    B = 1 + int(n_mc)
    rng = np.random.default_rng(seed)
    x_nom = np.asarray(cal['params15'], dtype=np.float64)
    pm0 = (
        np.asarray(base_plate_masses, dtype=np.float64)
        if base_plate_masses is not None
        else np.array([0.1460, 0.2893, 0.2530, 0.2893, 0.2530, 0.2893, 0.2530, 0.2893, 0.2530, 0.2893], dtype=np.float64)
    )

    out: dict[str, np.ndarray] = {
        'wheel_mu': np.full(B, x_nom[0], dtype=np.float64),
        'grain_mult': np.ones((B, 10), dtype=np.float64),
        'mu_lat_ratio': np.full(B, x_nom[1], dtype=np.float64),
        'wheel_rolling': np.full(B, x_nom[2], dtype=np.float64),
        'clutch_drag_nm': np.full(B, x_nom[3], dtype=np.float64),
        'patch_radius_m': np.full(B, x_nom[4], dtype=np.float64),
        'yaw_kp': np.full(B, x_nom[5], dtype=np.float64),
        'yaw_kd': np.full(B, x_nom[6], dtype=np.float64),
        'yaw_tlim': np.full(B, x_nom[7], dtype=np.float64),
        'yaw_slim': np.full(B, x_nom[8], dtype=np.float64),
        'servo_neutral_deg': np.full(B, x_nom[9], dtype=np.float64),
        'phi_start_deg': np.full(B, x_nom[10], dtype=np.float64),
        'bias_jitter_deg': np.zeros((B, 4), dtype=np.float64),
        'amp_mult': np.ones((B, 4), dtype=np.float64),
        'phase_jitter_deg': np.zeros((B, 4), dtype=np.float64),
        'backlash_deg': np.full(B, FIXED_BACKLASH_DEG, dtype=np.float64),
        'static_mu_ratio': np.full(B, FIXED_STATIC_MU_RATIO, dtype=np.float64),
        'yaw_sf_nm': np.full(B, FIXED_YAW_SF_NM, dtype=np.float64),
        'capstan_mt': np.full(B, FIXED_CAPSTAN_MU_THETA, dtype=np.float64),
        'tendon_slack_m': np.full(B, FIXED_TENDON_SLACK_M, dtype=np.float64),
        'servo_db_deg': np.full(B, FIXED_SERVO_DEADBAND_DEG, dtype=np.float64),
        'rayleigh_beta': np.full(B, FIXED_RAYLEIGH_BETA, dtype=np.float64),
        'plate_masses': np.repeat(pm0[None, :], B, axis=0),
        'tau_s': np.full(B, FIXED_TAU_S, dtype=np.float64),
        'slope_x': np.zeros(B, dtype=np.float64),
        'slope_y': np.zeros(B, dtype=np.float64),
        'wave_amp': np.full(B, FIXED_WAVE_AMP_NOM_M, dtype=np.float64),
        'wave_kx': np.full(B, FIXED_WAVE_K_NOM, dtype=np.float64),
        'wave_ky': np.full(B, FIXED_WAVE_K_NOM, dtype=np.float64),
        'wave_phase_x': np.zeros(B, dtype=np.float64),
        'wave_phase_y': np.zeros(B, dtype=np.float64),
        'init_yaw_deg': np.zeros(B, dtype=np.float64),
        'init_rplay_frac': np.full(B, 0.5, dtype=np.float64),
    }
    if n_mc <= 0:
        return out

    def _anti_normal(std: float, shape: tuple[int, ...]) -> np.ndarray:
        half = n_mc // 2
        rest = shape[1:]
        z = rng.standard_normal((half, *rest))
        if n_mc % 2 == 1:
            z_full = np.concatenate([z, -z, np.zeros((1, *rest), dtype=np.float64)], axis=0)
        else:
            z_full = np.concatenate([z, -z], axis=0)
        return float(std) * z_full

    def _anti_uniform(lo_u: float, hi_u: float, shape: tuple[int, ...]) -> np.ndarray:
        half = n_mc // 2
        rest = shape[1:]
        u = rng.uniform(0.0, 1.0, (half, *rest))
        if n_mc % 2 == 1:
            u_full = np.concatenate([u, 1.0 - u, np.full((1, *rest), 0.5, dtype=np.float64)], axis=0)
        else:
            u_full = np.concatenate([u, 1.0 - u], axis=0)
        return float(lo_u) + (float(hi_u) - float(lo_u)) * u_full

    def _anti_phase() -> np.ndarray:
        half = n_mc // 2
        u = rng.uniform(0.0, 1.0, (half,))
        u_opp = (u + 0.5) % 1.0
        if n_mc % 2 == 1:
            u_full = np.concatenate([u, u_opp, np.array([0.0], dtype=np.float64)], axis=0)
        else:
            u_full = np.concatenate([u, u_opp], axis=0)
        return (2.0 * math.pi) * u_full

    si = slice(1, B)
    out['slope_x'][si] = _anti_normal(0.0010, (n_mc,))
    out['slope_y'][si] = _anti_normal(0.0015, (n_mc,))
    out['wave_amp'][si] = _anti_uniform(0.00005, 0.00025, (n_mc,))
    out['wave_kx'][si] = _anti_uniform(4.0, 8.0, (n_mc,))
    out['wave_ky'][si] = _anti_uniform(4.0, 8.0, (n_mc,))
    out['wave_phase_x'][si] = _anti_phase()
    out['wave_phase_y'][si] = _anti_phase()

    out['wheel_mu'][si] = np.clip(x_nom[0] * (1.0 + _anti_normal(0.016, (n_mc,))), 0.22, 0.80)
    out['grain_mult'][si] = np.clip(1.0 + _anti_normal(0.018, (n_mc, 10)), 0.93, 1.07)
    out['mu_lat_ratio'][si] = np.clip(x_nom[1] * (1.0 + _anti_normal(0.016, (n_mc,))), 0.80, 1.35)
    out['wheel_rolling'][si] = np.clip(x_nom[2] * (1.0 + _anti_normal(0.035, (n_mc,))), 0.004, 0.050)
    out['clutch_drag_nm'][si] = np.clip(x_nom[3] * (1.0 + _anti_normal(0.045, (n_mc,))), 0.00005, 0.0030)
    out['patch_radius_m'][si] = np.clip(x_nom[4] * (1.0 + _anti_normal(0.045, (n_mc,))), 0.0008, 0.009)

    out['backlash_deg'][si] = np.clip(FIXED_BACKLASH_DEG + _anti_normal(0.22, (n_mc,)), 0.90, 2.70)
    out['static_mu_ratio'][si] = np.clip(FIXED_STATIC_MU_RATIO + _anti_normal(0.025, (n_mc,)), 1.06, 1.24)
    out['plate_masses'][si] = pm0[None, :] * np.clip(1.0 + _anti_normal(0.012, (n_mc, 10)), 0.96, 1.04)
    out['rayleigh_beta'][si] = np.clip(FIXED_RAYLEIGH_BETA * (1.0 + _anti_normal(0.08, (n_mc,))), 0.00025, 0.0009)
    out['servo_neutral_deg'][si] = np.clip(x_nom[9] + _anti_normal(0.65, (n_mc,)), 45.0, 72.0)
    out['tendon_slack_m'][si] = np.clip(FIXED_TENDON_SLACK_M + _anti_normal(0.0005, (n_mc,)), 0.0095, 0.0133)
    out['capstan_mt'][si] = _anti_uniform(0.16, 0.20, (n_mc,))

    out['yaw_kp'][si] = np.clip(x_nom[5] * (1.0 + _anti_normal(0.018, (n_mc,))), 9.0, 36.0)
    out['yaw_kd'][si] = np.clip(x_nom[6] * (1.0 + _anti_normal(0.025, (n_mc,))), 0.04, 0.28)
    out['yaw_tlim'][si] = np.clip(x_nom[7] * (1.0 + _anti_normal(0.015, (n_mc,))), 0.55, 1.85)
    out['yaw_slim'][si] = np.clip(x_nom[8] * (1.0 + _anti_normal(0.020, (n_mc,))), 4.2, 11.5)
    out['yaw_sf_nm'][si] = np.clip(FIXED_YAW_SF_NM + _anti_normal(0.005, (n_mc,)), 0.018, 0.052)
    out['servo_db_deg'][si] = _anti_uniform(0.35, 0.65, (n_mc,))
    out['tau_s'][si] = _anti_uniform(0.027, 0.033, (n_mc,))

    out['bias_jitter_deg'][si] = _anti_normal(0.28, (n_mc, 1)) + _anti_normal(0.10, (n_mc, 4))
    out['amp_mult'][si] = np.clip(1.0 + _anti_normal(0.009, (n_mc, 4)), 0.96, 1.04)
    out['phase_jitter_deg'][si] = _anti_normal(1.0, (n_mc, 4))
    out['init_yaw_deg'][si] = _anti_normal(1.0, (n_mc,))
    out['init_rplay_frac'][si] = _anti_uniform(0.0, 1.0, (n_mc,))
    return out


def rollout_mc_gait_v5(
    gait: str,
    cal: dict[str, Any],
    noise_stats: dict[str, Any],
    seed: int,
    *,
    n_mc: int = 64,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, Any]:
    """Run 1 exact nominal + n_mc centered stochastic trials on 610-node FP64 FEM."""
    t0 = time.perf_counter()
    B = 1 + int(n_mc)
    x_nom = np.asarray(cal['params15'], dtype=np.float64)
    cmd = build_openloop_command_params(
        gait, float(x_nom[11]), float(x_nom[12]), float(x_nom[13]), float(x_nom[14]),
    )
    hw_nom = make_v5_base_hw(
        wheel_mu=float(x_nom[0]),
        wheel_mu_lat_ratio=float(x_nom[1]),
        wheel_rolling=float(x_nom[2]),
        wheel_clutch_drag_nm=float(x_nom[3]),
        wheel_patch_radius_m=float(x_nom[4]),
        yaw_kp=float(x_nom[5]),
        yaw_kd=float(x_nom[6]),
        yaw_torque_limit_nm=float(x_nom[7]),
        yaw_speed_limit_rad_s=float(x_nom[8]),
        servo_neutral_deg=float(x_nom[9]),
    )
    hc_k = hw_nom.ground_hc_k

    core = GPUCore(
        count=5, batch=B, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw_nom,
    )
    _reset_core_state(core, math.radians(float(x_nom[9])))
    base_pm = core.plate_masses[0].detach().cpu().numpy().copy()
    mc = sample_v5_mc_params(cal, n_mc=n_mc, seed=seed, base_plate_masses=base_pm)

    dev = core.device
    dtp = core.dtype
    w_mu_t = torch.as_tensor(mc['wheel_mu'], device=dev, dtype=dtp)
    grain_t = torch.as_tensor(mc['grain_mult'], device=dev, dtype=dtp)
    lat_t = torch.as_tensor(mc['mu_lat_ratio'], device=dev, dtype=dtp)
    rr_t = torch.as_tensor(mc['wheel_rolling'], device=dev, dtype=dtp)
    t0_t = torch.as_tensor(mc['clutch_drag_nm'], device=dev, dtype=dtp)
    pr_t = torch.as_tensor(mc['patch_radius_m'], device=dev, dtype=dtp)
    bl_t = torch.deg2rad(torch.as_tensor(mc['backlash_deg'], device=dev, dtype=dtp))
    smr_t = torch.as_tensor(mc['static_mu_ratio'], device=dev, dtype=dtp)
    kp_t = torch.as_tensor(mc['yaw_kp'], device=dev, dtype=dtp)
    kd_t = torch.as_tensor(mc['yaw_kd'], device=dev, dtype=dtp)
    tlim_t = torch.as_tensor(mc['yaw_tlim'], device=dev, dtype=dtp)
    slim_t = torch.as_tensor(mc['yaw_slim'], device=dev, dtype=dtp)
    ysf_t = torch.as_tensor(mc['yaw_sf_nm'], device=dev, dtype=dtp)
    cap_t = torch.as_tensor(mc['capstan_mt'], device=dev, dtype=dtp)
    slk_t = torch.as_tensor(mc['tendon_slack_m'], device=dev, dtype=dtp)
    db_t = torch.deg2rad(torch.as_tensor(mc['servo_db_deg'], device=dev, dtype=dtp))
    beta_t = torch.as_tensor(mc['rayleigh_beta'], device=dev, dtype=dtp)
    neu_t = torch.deg2rad(torch.as_tensor(mc['servo_neutral_deg'], device=dev, dtype=dtp))[:, None].expand(B, 10)

    core.wheel_mu[:, 0, 0].copy_(w_mu_t)
    core.env_terrain[:, 0].copy_(rr_t)
    core.env_terrain[:, 4].copy_(lat_t)
    core.env_dynamics[:, 0].copy_(bl_t)
    core.env_dynamics[:, 1].copy_(smr_t)
    core.env_dynamics[:, 2].copy_(pr_t)
    core.env_dynamics[:, 3].copy_(cap_t)
    core.env_dynamics[:, 4].copy_(slk_t)
    core.env_dynamics[:, 5].copy_(ysf_t)
    core.env_dynamics[:, 6].copy_(db_t)
    core.env_dynamics[:, 7].copy_(t0_t)
    core.yaw_kp.copy_(kp_t)
    core.yaw_kd.copy_(kd_t)
    core.yaw_torque_limit.copy_(tlim_t)
    core.yaw_speed_limit.copy_(slim_t)
    core.rayleigh_beta_env.copy_(beta_t)
    core.plate_masses.copy_(torch.as_tensor(mc['plate_masses'], device=dev, dtype=dtp))
    core.servo.copy_(neu_t)
    core.target.copy_(neu_t)
    core.wheel_pivot_mu = float(x_nom[0])  # exact Coulomb consistency with nominal!

    gg = torch.zeros((B, 5), device=dev, dtype=dtp)
    gg[:, 0] = torch.as_tensor(mc['slope_x'], device=dev, dtype=dtp)
    gg[:, 1] = torch.as_tensor(mc['slope_y'], device=dev, dtype=dtp)
    gg[:, 2] = torch.as_tensor(mc['wave_amp'], device=dev, dtype=dtp)
    gg[:, 3] = torch.as_tensor(mc['wave_kx'], device=dev, dtype=dtp)
    gg[:, 4] = torch.as_tensor(mc['wave_ky'], device=dev, dtype=dtp)
    core.ground_geom.copy_(gg)

    # Plate-level terrain carrying both wood grain variation AND floor wave amp/kx/ky
    core.use_plate_terrain.fill_(True)
    pterr = torch.zeros((B, 10, 9), device=dev, dtype=dtp)
    pterr[:, :, 0] = rr_t[:, None]
    pterr[:, :, 1] = float(hc_k)
    pterr[:, :, 2] = 1.0
    pterr[:, :, 4] = lat_t[:, None]
    pterr[:, :, 5] = (w_mu_t[:, None] * grain_t).clamp_min(0.15)
    pterr[:, :, 6] = gg[:, 2:3]
    pterr[:, :, 7] = gg[:, 3:4]
    pterr[:, :, 8] = gg[:, 4:5]
    core.plate_terrain.copy_(pterr)

    # Initial yaw + random spatial wave phase via exact XY shift (subtracted on readout)
    th_init = torch.deg2rad(torch.as_tensor(mc['init_yaw_deg'], device=dev, dtype=dtp))
    qz = torch.zeros((B, 1, 4), device=dev, dtype=dtp)
    qz[:, 0, 2] = torch.sin(0.5 * th_init)
    qz[:, 0, 3] = torch.cos(0.5 * th_init)
    qz_exp = qz.expand(-1, core.D, -1)
    com0 = core.x[:, :10, :3].mean(dim=1, keepdim=True)
    core.x[..., :3].copy_(rotate(qz_exp, core.x[..., :3] - com0) + com0)
    core.x[..., 3:].copy_(mul(qz_exp, core.x[..., 3:]))

    dx_env = mc['wave_phase_x'] / np.maximum(mc['wave_kx'], 1e-6)
    dy_env = mc['wave_phase_y'] / np.maximum(mc['wave_ky'], 1e-6)
    shift_xy = np.stack([dx_env, dy_env], axis=1)  # [B, 2]
    shift_t = torch.as_tensor(shift_xy, device=dev, dtype=dtp)
    core.x[..., 0].add_(shift_t[:, 0:1])
    core.x[..., 1].add_(shift_t[:, 1:2])

    rplay_t = bl_t[:, None] * torch.as_tensor(mc['init_rplay_frac'], device=dev, dtype=dtp)[:, None]
    core.ratchet_play.copy_(rplay_t.unsqueeze(-1).expand(-1, core.P, 2))

    # Settle and record static rest pose (shift subtracted back to origin frame)
    core.advance_steps(int(round(0.25 / SIM_DT)))
    P_rest = core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy() - shift_xy[:, None, :]

    dphi_deg = np.array([0.0, 60.0, 120.0, 180.0], dtype=np.float64)[None, :]
    amp_mat = float(cmd['amp_deg']) * mc['amp_mult']
    phi_mat = mc['phi_start_deg'][:, None] + dphi_deg + mc['phase_jitter_deg']
    bias_mat = cmd['bias4_deg'][None, :] + mc['bias_jitter_deg']

    amp_t = torch.deg2rad(torch.as_tensor(amp_mat, device=dev, dtype=dtp))
    phi_t = torch.deg2rad(torch.as_tensor(phi_mat, device=dev, dtype=dtp))
    bias_t = torch.deg2rad(torch.as_tensor(bias_mat, device=dev, dtype=dtp))
    tau_t = torch.as_tensor(mc['tau_s'], device=dev, dtype=dtp)
    servo = _BusServoChainV5(B, dev, dtp, core.yaw_kp, core.yaw_kd, tau_s=tau_t)

    k_start = int(round(warmup_s / ENV_DT))
    record_frames = int(round(record_s / ENV_DT))
    total_frames = k_start + record_frames
    Pr: list[np.ndarray] = []
    WZr: list[np.ndarray] = []
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    for k in range(total_frames):
        t = k * ENV_DT
        qd = amp_t * torch.sin(w * t + phi_t) + bias_t
        core.yaw.copy_(servo.step(qd))
        core.advance_steps(SUBSTEPS_PER_FRAME)
        Pr.append(core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy() - shift_xy[:, None, :])
        WZr.append(core.v[:, IMU_PLATE_OFFSET:10:2, 5].cpu().numpy())

    if bool(core.failed.item()):
        core.failed.zero_()
    del core
    torch.cuda.empty_cache()

    P_full = np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0)
    WZ_all = np.stack(WZr, 0)
    m = _batch_metrics_v5(P_full, WZ_all, k_start, ENV_DT)

    valid_all = np.all(np.isfinite(P_full), axis=(0, 2, 3)) & np.all(np.isfinite(WZ_all), axis=(0, 2))
    if not bool(valid_all[0]):
        raise RuntimeError(f'Nominal env 0 failed during v5 MC rollout for gait {gait}!')
    mc_valid_idx = np.where(valid_all[1:])[0] + 1
    if len(mc_valid_idx) == 0:
        raise RuntimeError(f'All MC draws failed for gait {gait}!')

    # Add realistic static MEMS gyro noise to MC draws (env 0 nominal stays clean)
    rng_n = np.random.default_rng(seed + 99991)
    gyr_med = noise_stats.get('gyr_std_radps_median', [0.0118, 0.03975, 0.02274])
    gyro_noise_std = float(gyr_med[1])  # vertical axis (ay ≈ -9.81)
    wz_act = WZ_all[k_start:]  # [record_frames, B, 5]
    wz_noisy = wz_act.copy()
    wz_noisy[:, mc_valid_idx, :] += rng_n.normal(0.0, gyro_noise_std, size=(record_frames, len(mc_valid_idx), 5))
    mc_wz5_rms = np.sqrt(np.mean(wz_noisy[:, mc_valid_idx, :] ** 2, axis=0))

    print(
        f"[V5.2 MC {gait}] {len(mc_valid_idx)}/{n_mc} valid in {time.perf_counter() - t0:.1f}s | "
        f"nom v={m['v_fwd'][0]:.3f} mc={m['v_fwd'][mc_valid_idx].mean():.3f}±{m['v_fwd'][mc_valid_idx].std():.3f} | "
        f"vl={m['v_lat_rms'][mc_valid_idx].mean():.3f} yr={m['yaw_rate'][mc_valid_idx].mean():+.2f}±{m['yaw_rate'][mc_valid_idx].std():.2f} | "
        f"h1={m['hdg_1f_deg'][mc_valid_idx].mean():.2f} h0={m['hdg_0_deg'][mc_valid_idx].mean():+.1f} "
        f"w3S3={m['w3_S3'][mc_valid_idx].mean():.2f} w5={np.round(mc_wz5_rms.mean(axis=0), 2).tolist()}",
        flush=True,
    )
    return {
        'gait': gait,
        'n_mc_requested': int(n_mc),
        'n_mc_valid': int(len(mc_valid_idx)),
        'k_start': k_start,
        'record_frames': record_frames,
        'nom_x': m['x_al'][:, 0],
        'nom_y': m['y_al'][:, 0],
        'nom_hdg_deg': m['hdg_deg'][:, 0],
        'nom_v_fwd_t': m['v_fwd_t'][:, 0],
        'nom_wz_t': wz_act[:, 0, 2],
        'nom_wz5_rms': m['wz5_rms'][0],
        'nom_v_fwd': float(m['v_fwd'][0]),
        'nom_v_lat': float(m['v_lat_rms'][0]),
        'nom_yr': float(m['yaw_rate'][0]),
        'nom_hdg_1f': float(m['hdg_1f_deg'][0]),
        'nom_hdg_0': float(m['hdg_0_deg'][0]),
        'nom_phi0': float(m['phi0_deg'][0]),
        'nom_hdg_9s': float(m['hdg_deg'][900, 0]),
        'nom_x9': float(m['x_al'][900, 0]),
        'nom_y9': float(m['y_al'][900, 0]),
        'nom_w3_S3': float(m['w3_S3'][0]),
        'nom_j_delta3': m['j_delta3'][0],
        'mc_x': m['x_al'][:, mc_valid_idx].T,
        'mc_y': m['y_al'][:, mc_valid_idx].T,
        'mc_hdg_deg': m['hdg_deg'][:, mc_valid_idx].T,
        'mc_v_fwd_t': m['v_fwd_t'][:, mc_valid_idx].T,
        'mc_wz_t': wz_noisy[:, mc_valid_idx, 2].T,
        'mc_wz5_rms': mc_wz5_rms,
        'mc_v_fwd': m['v_fwd'][mc_valid_idx],
        'mc_v_lat': m['v_lat_rms'][mc_valid_idx],
        'mc_yr': m['yaw_rate'][mc_valid_idx],
        'mc_hdg_1f': m['hdg_1f_deg'][mc_valid_idx],
        'mc_hdg_0': m['hdg_0_deg'][mc_valid_idx],
        'mc_phi0': m['phi0_deg'][mc_valid_idx],
        'mc_w3_S3': m['w3_S3'][mc_valid_idx],
        'mc_j_delta3': m['j_delta3'][mc_valid_idx],
    }


def run_v5_mc_suite(
    data: dict[str, Any],
    cal: dict[str, Any],
    *,
    n_mc: int = 64,
    seed: int = 202612215,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Run centered FP64 MC ensembles across all 4 gaits (F30, F40, L30, R30)."""
    out: dict[str, dict[str, Any]] = {}
    for gi, g in enumerate(GAIT_ORDER):
        out[g] = rollout_mc_gait_v5(
            g,
            cal,
            data['imu_static_noise'],
            seed + 1000 * (gi + 1),
            n_mc=n_mc,
            warmup_s=warmup_s,
            record_s=record_s,
        )
    return out
