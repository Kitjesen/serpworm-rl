"""Pure first-principles open-loop wood-board dynamics for 6-segment ``integrated_head_v2`` (2026-12-04).

All simulations, LM calibrations, and centered Monte-Carlo ensembles run natively on the
authentic Dec-4 6-segment, 12-plate, 48-strip, 12-tendon, 5-yaw-joint PA12 LiDAR robot
(``assets/cad/meshes/integrated_head_v2/``) with zero kinematic replay, zero 3-zone friction
cliffs, and zero ``3f`` harmonic injection.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any

import numpy as np
import torch

from flexgraph.engine.integrated_head_v2 import (
    V2_CASTER_RADIUS_M,
    V2_MESH_DIR,
    V2_OVERHANG_COM_X_M,
    _load_v2_assets,
    _make_v2_hardware,
    compute_tendon_takeup,
    compute_v2_plate_inertia_diag,
)
from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, mul, rotate
from serpworm.sim2real.dataset import ENV_DT, GAIT_FREQ_HZ, GAIT_ORDER
from serpworm.sim2real.dynamics import (
    FIXED_BACKLASH_DEG,
    FIXED_CAPSTAN_MU_THETA,
    FIXED_RAYLEIGH_BETA,
    FIXED_SERVO_DEADBAND_DEG,
    FIXED_SLEW_RAD_S,
    FIXED_STATIC_MU_RATIO,
    FIXED_TAU_S,
    FIXED_WAVE_AMP_NOM_M,
    FIXED_WAVE_K_NOM,
    FIXED_YAW_SF_NM,
    _halton,
    _solve_lm_step,
)

V2_SIM_DT = 0.0005
V2_ELS = 8
V2_SUBSTEPS_PER_FRAME = int(round(ENV_DT / V2_SIM_DT))  # 20
V2_FIXED_TENDON_SLACK_M = 0.0
V2_FIXED_PATCH_RADIUS_M = 0.0032
V2_FIXED_WAVE_AMP_NOM_M = 0.0
V2_NEUTRAL_REF_DEG = 90.0
V2_ACTIVE_IDX: tuple[int, ...] = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
V2_MARKER_PLATE_OFFSET = 0  # even plates 0,2,4,6,8,10
V2_IMU_PLATE_OFFSET = 1     # odd plates 1,3,5,7,9 (body S1..S5) + 11 (LiDAR head S6)

# 5-yaw-joint oblique S-curve unit steering basis (strictly anti-symmetric L30 <-> R30)
B_L_UNIT_5_DEG = np.array([+10.0, +5.0, 0.0, -5.0, -10.0], dtype=np.float64)

V2_PARAM_NAMES: tuple[str, ...] = (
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

V2_PARAM_BOUNDS_LO = np.array([
    0.38,    # 0: wheel_mu (coupled wheel_pivot_mu == wheel_mu; authentic rubber-on-birch floor)
    0.85,    # 1: wheel_mu_lat_ratio
    0.012,   # 2: wheel_rolling
    0.0001,  # 3: wheel_clutch_drag_nm
    0.0012,  # 4: wheel_patch_radius_m (fixed to V2_FIXED_PATCH_RADIUS_M in 14D LM)
    10.0,    # 5: yaw_kp
    0.055,   # 6: yaw_kd (authentic damped bus servo)
    0.72,    # 7: yaw_torque_limit_nm
    4.5,     # 8: yaw_speed_limit_rad_s
    92.0,    # 9: servo_neutral_deg (> 90 deg neutral ref -> live tendon preload!)
    95.0,    # 10: phi_start_deg
    -2.0,    # 11: b_0_oct28_deg
    -2.0,    # 12: b_0_nov3_deg
    0.45,    # 13: s_L_scale
    -5.0,    # 14: b_L_unif_deg
], dtype=np.float64)

V2_PARAM_BOUNDS_HI = np.array([
    0.72,
    1.35,
    0.065,
    0.0028,
    0.0080,
    34.0,
    0.32,
    1.85,
    9.5,
    122.0,
    220.0,
    +2.0,
    +2.4,
    2.60,
    +5.0,
], dtype=np.float64)

V2_PARAM_SEED_INIT = np.array([
    0.44,    # wheel_mu
    0.98,    # wheel_mu_lat_ratio
    0.035,   # wheel_rolling
    0.00082, # wheel_clutch_drag_nm
    V2_FIXED_PATCH_RADIUS_M,  # wheel_patch_radius_m (fixed during 14D LM)
    15.5,    # yaw_kp
    0.10,    # yaw_kd
    1.04,    # yaw_torque_limit_nm
    6.4,     # yaw_speed_limit_rad_s
    103.5,   # servo_neutral_deg
    148.0,   # phi_start_deg
    +0.12,   # b_0_oct28_deg
    +0.60,   # b_0_nov3_deg
    1.90,    # s_L_scale
    -1.60,   # b_L_unif_deg
], dtype=np.float64)


def _expand_14_to_15(x14: np.ndarray) -> np.ndarray:
    arr = np.asarray(x14, dtype=np.float64)
    if arr.ndim == 1:
        return np.insert(arr, 4, V2_FIXED_PATCH_RADIUS_M)
    return np.insert(arr, 4, V2_FIXED_PATCH_RADIUS_M, axis=1)


@dataclass(frozen=True)
class V2WoodDynamicsConfig:
    """Single-resolution exact dt=0.0005, els=8 Batched GPU LM & 64-MC config for ``integrated_head_v2``."""

    sim_dt: float = V2_SIM_DT
    elements_per_strip: int = V2_ELS
    n_lm_iters_fast: int = 6
    fast_rollout_s: float = 6.5
    n_lm_iters_full: int = 3
    full_rollout_s: float = 10.0
    reg_weight: float = 0.14
    mc_warmup_s: float = 1.0
    mc_record_s: float = 10.0
    seed: int = 202612226
    run_identifiability_audit: bool = True


def make_v2_wood_base_hw(
    *,
    wheel_mu: float = 0.48,
    wheel_mu_lat_ratio: float = 0.98,
    wheel_rolling: float = 0.022,
    wheel_clutch_drag_nm: float = 0.0006,
    wheel_patch_radius_m: float = 0.0032,
    yaw_kp: float = 16.0,
    yaw_kd: float = 0.16,
    yaw_torque_limit_nm: float = 1.10,
    yaw_speed_limit_rad_s: float = 7.2,
    servo_neutral_deg: float = 98.0,
    manifest: dict[str, Any] | None = None,
) -> HardwareConfig:
    """Build canonical ``integrated_head_v2`` HardwareConfig with uniform wood friction & live preload."""
    if manifest is None:
        manifest, _ = _load_v2_assets()
    base = _make_v2_hardware(manifest)
    mu = float(wheel_mu)
    return replace(
        base,
        name='integrated_head_v2_wood',
        contact_model='arpc_soft_soil',
        implicit_contact=True,
        ground_hc_k=1.6e5,
        ground_soil_unload_ratio=1.0,
        ground_rut_lat_k=0.0,
        wheel_mu=mu,
        wheel_pivot_mu=mu,
        wheel_mu_lat_ratio=float(wheel_mu_lat_ratio),
        wheel_rolling=float(wheel_rolling),
        wheel_clutch_drag_nm=float(wheel_clutch_drag_nm),
        wheel_patch_radius_m=float(wheel_patch_radius_m),
        yaw_kp_nm_rad=float(yaw_kp),
        yaw_kd_nms_rad=float(yaw_kd),
        yaw_torque_limit_nm=float(yaw_torque_limit_nm),
        yaw_speed_limit_rad_s=float(yaw_speed_limit_rad_s),
        servo_neutral_deg=float(servo_neutral_deg),
        tendon_neutral_ref_rad=math.radians(V2_NEUTRAL_REF_DEG),
        tendon_slack_m=V2_FIXED_TENDON_SLACK_M,
        rayleigh_beta=FIXED_RAYLEIGH_BETA,
        ratchet_backlash_rad=math.radians(FIXED_BACKLASH_DEG),
        wheel_static_mu_ratio=FIXED_STATIC_MU_RATIO,
        yaw_static_friction_nm=FIXED_YAW_SF_NM,
        tendon_capstan_mu_theta=FIXED_CAPSTAN_MU_THETA,
        servo_deadband_rad=math.radians(FIXED_SERVO_DEADBAND_DEG),
        yaw_hard_limit_deg=55.0,
        yaw_action_limit_deg=50.0,
        yaw_slew_rad_s=FIXED_SLEW_RAD_S,
        yaw_filter_tau_s=FIXED_TAU_S,
    )


def configure_v2_wood_core(
    core: GPUCore,
    manifest: dict[str, Any],
    hw: HardwareConfig,
) -> None:
    """Apply every canonical Dec-4 ``integrated_head_v2`` mount, wheel, caster, CoM & inertia override."""
    dev, dtp = core.device, core.dtype
    inter_gap = float(manifest.get('inter_gap_m', 0.0745))
    wheel_r = float(manifest.get('wheel_radius_m', hw.wheel_radius_m))
    caster_r = float(manifest.get('front_caster_radius_m', V2_CASTER_RADIUS_M))
    y_half = float(manifest.get('wheel_track_half_y_m', 0.02748))
    wheel_bot_z = float(manifest.get('wheel_bot_z_rel_plate_m', -0.07823))
    caster_bot_z = float(manifest.get('front_caster_bot_z_rel_plate_m', wheel_bot_z))
    casters = manifest.get(
        'front_casters_rel_p11_m',
        [[-0.11120, 0.03000, -0.070607], [-0.11120, -0.03000, -0.070607]],
    )

    core.connector_arm = core.tensor([-inter_gap, 0.0, 0.0])
    core.anchors[:, 0] = -0.004
    core.guides[:, 0] = 0.0
    core.env_dynamics[:, 4] = float(hw.tendon_slack_m)

    z_mount = wheel_bot_z + wheel_r
    z_front = caster_bot_z + caster_r
    new_mounts = torch.zeros((12, 2, 3), device=dev, dtype=dtp)
    for p in range(11):
        if p % 2 == 0:
            new_mounts[p, 0] = core.tensor([-0.0425, +y_half, z_mount])
            new_mounts[p, 1] = core.tensor([-0.0425, -y_half, z_mount])
        else:
            new_mounts[p, 0] = core.tensor([0.0, +y_half, 0.50])
            new_mounts[p, 1] = core.tensor([0.0, -y_half, 0.50])
    new_mounts[11, 0] = core.tensor([float(casters[0][0]), float(casters[0][1]), z_front])
    new_mounts[11, 1] = core.tensor([float(casters[1][0]), float(casters[1][1]), z_front])
    core.mounts.copy_(new_mounts)

    core.caster_plate_mask.zero_()
    core.caster_plate_mask[11] = True
    core.caster_radius = caster_r

    radii = torch.full((12,), wheel_r, device=dev, dtype=dtp)
    radii[11] = caster_r
    core.plate_wheel_radii = radii

    core.plate_inertia_per_plate = compute_v2_plate_inertia_diag(
        core.plate_masses_base[None], core.plate_inertia_diag,
    )[0]

    com_off = torch.zeros((12, 3), device=dev, dtype=dtp)
    com_off[0, 0] = V2_OVERHANG_COM_X_M[0]
    com_off[11, 0] = V2_OVERHANG_COM_X_M[1]
    core.plate_com_offsets = com_off

    has_wh = torch.zeros((12,), device=dev, dtype=torch.bool)
    has_wh[[0, 2, 4, 6, 8, 10, 11]] = True
    core.plate_has_wheel = has_wh

    if hasattr(core, '_mounts_c'):
        core._mounts_c = core.mounts.contiguous()
        core._anchors_c = core.anchors.contiguous()
        core._guides_c = core.guides.contiguous()
    if hasattr(core, 'refresh_static_consts'):
        core.refresh_static_consts()

    # Align rest elevation once so all 12 bottom wheels & twin CY-15A omni casters touch z=0 cleanly.
    rest_bot_z = float(core.rest[0, 0, 2].item()) + wheel_bot_z
    core.rest[..., 2].add_(-rest_bot_z)
    core.x.copy_(core.rest)


def compute_v2_wheel_poses(
    x_nodes: np.ndarray,
    rest_nodes: np.ndarray,
    strip_nodes_np: np.ndarray,
    manifest: dict[str, Any],
) -> np.ndarray:
    """Compute live 12 strip-mounted wheel-hub poses ``[..., 12, 7]`` matching ``integrated_head_v2``."""
    lead_shape = x_nodes.shape[:-2]
    x_flat = np.asarray(x_nodes, dtype=np.float64).reshape(-1, x_nodes.shape[-2], 7)
    rest = np.asarray(rest_nodes, dtype=np.float64)
    if rest.ndim == 3:
        rest = rest[0]
    s_nodes = np.asarray(strip_nodes_np, dtype=np.int64)

    wheel_mid_nids = np.array([int(s_nodes[8 * s + st, 4]) for s in range(6) for st in (6, 5)], dtype=np.int64)
    wheel_seg_ids = np.array([s for s in range(6) for _ in (0, 1)], dtype=np.int64)

    seg_mid_rest = 0.5 * (rest[0:12:2, :3] + rest[1:12:2, :3])
    w_left_rel = np.asarray(manifest['wheel_left_rel_seg_mid_w'], dtype=np.float64)
    w_right_rel = np.asarray(manifest['wheel_right_rel_seg_mid_w'], dtype=np.float64)
    w_rel_pair = np.stack((w_left_rel, w_right_rel), axis=0)
    w_target_rest = seg_mid_rest[wheel_seg_ids] + np.tile(w_rel_pair, (6, 1))
    delta_w_loc = w_target_rest - rest[wheel_mid_nids, :3]  # [12, 3]

    qa = x_flat[:, 0:12:2, 3:7]
    qb = x_flat[:, 1:12:2, 3:7]
    dot = np.sum(qa * qb, axis=-1, keepdims=True)
    q_seg = qa + np.where(dot < 0.0, -qb, qb)
    q_seg = q_seg / np.maximum(np.linalg.norm(q_seg, axis=-1, keepdims=True), 1e-12)
    q_w = q_seg[:, wheel_seg_ids, :]  # [M, 12, 4]

    # Vectorized xyzw quaternion rotation: q * v * q^-1
    qv = q_w[..., :3]
    qw = q_w[..., 3:4]
    dw = delta_w_loc[None, :, :]
    t = 2.0 * np.cross(qv, dw)
    dr_w = dw + qw * t + np.cross(qv, t)
    p_w = x_flat[:, wheel_mid_nids, :3] + dr_w

    out = np.concatenate((p_w, q_w), axis=-1).astype(np.float32)
    return out.reshape(*lead_shape, 12, 7)


def _reset_v2_core_state(core: GPUCore, neutral_rad: float) -> None:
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


class _BusServoChainV2:
    """100 Hz first-order servo filter + slew cap + angular-velocity feedforward for 5 yaw joints."""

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
        self.q_filt = torch.zeros((batch, 5), device=device, dtype=dtype)
        self.q_prev = torch.zeros((batch, 5), device=device, dtype=dtype)
        tau_t = tau_s if isinstance(tau_s, torch.Tensor) else torch.full((batch, 1), float(tau_s), device=device, dtype=dtype)
        self.alpha = ENV_DT / (tau_t.reshape(batch, 1).clamp_min(1e-4) + ENV_DT)
        self.max_step = float(slew_rad_s) * ENV_DT
        self.ff_kd_kp = float(ff_gain) * (kd / kp.clamp_min(1e-3)).reshape(batch, 1)
        self.max_eff_rad = math.radians(60.0)

    def step(self, q_des_rad: torch.Tensor) -> torch.Tensor:
        self.q_prev.copy_(self.q_filt)
        dq = (self.alpha * (q_des_rad - self.q_filt)).clamp(-self.max_step, self.max_step)
        self.q_filt.add_(dq)
        qd_filt = (self.q_filt - self.q_prev) / ENV_DT
        return (self.q_filt + self.ff_kd_kp * qd_filt).clamp(-self.max_eff_rad, self.max_eff_rad)


def build_v2_openloop_command_params(
    gait: str,
    b_0_oct28_deg: float,
    b_0_nov3_deg: float,
    s_L_scale: float,
    b_L_unif_deg: float,
) -> dict[str, Any]:
    """Build strictly pure open-loop 5-yaw-joint sine command (zero replay, zero 3f injection)."""
    if gait not in GAIT_ORDER:
        raise ValueError(f'Unknown gait: {gait!r}')
    amp_deg = 40.0 if gait == 'F40' else 30.0
    b_0 = float(b_0_oct28_deg) if gait == 'F30' else float(b_0_nov3_deg)
    b_steer_L = float(s_L_scale) * B_L_UNIT_5_DEG + float(b_L_unif_deg)
    if gait in ('F30', 'F40'):
        b_steer = np.zeros(5, dtype=np.float64)
    elif gait == 'L30':
        b_steer = b_steer_L
    else:
        # Strict anti-symmetric steering mirror; Nov-3 session trim b_0_nov3 is NOT mirrored.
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
        'bias5_deg': total_bias_deg,
        'amp3_deg': 0.0,
    }


def _batch_metrics_v2(
    P_full: np.ndarray,
    WZ6_all: np.ndarray,
    k_start_idx: int,
    dt_s: float,
) -> dict[str, np.ndarray]:
    """Static-rest-aligned 6-seg metrics over P_full [1+T_all, B, 6, 2] & WZ6_all [T_all, B, 6]."""
    L_full = -(P_full[:, :, 1:, :] - P_full[:, :, :-1, :])  # [..., B, 5, 2]
    ang_full = np.unwrap(np.arctan2(L_full[..., 1], L_full[..., 0]), axis=0)
    hdg_full = ang_full.mean(axis=2)
    hdg_rest = hdg_full[0:1, :]

    P_act = P_full[1 + k_start_idx:]
    WZ_act = WZ6_all[k_start_idx:]
    hdg_act = hdg_full[1 + k_start_idx:]
    # 3 interior body inter-link angle differences (L0->L1, L1->L2, L2->L3) matching 5-seg real j_delta3
    j_full = np.rad2deg(ang_full[:, :, 1:4] - ang_full[:, :, 0:3])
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

    T, _ = P_act.shape[0], P_act.shape[1]
    t = np.arange(T, dtype=np.float64) * dt_s
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    X1 = np.column_stack([np.sin(w * t), np.cos(w * t), t, np.ones_like(t)])
    coef1, *_ = np.linalg.lstsq(X1, hdg_deg, rcond=None)
    hdg_1f = np.hypot(coef1[0], coef1[1])
    yaw_rate = coef1[2]
    phi0_deg = np.rad2deg(np.arctan2(coef1[1], coef1[0]))

    # Mid-body segment S3 (p5, index 2) 3rd harmonic
    X3 = np.column_stack([np.sin(3.0 * w * t), np.cos(3.0 * w * t), np.ones_like(t)])
    c3, *_ = np.linalg.lstsq(X3, WZ_act[:, :, 2], rcond=None)
    w3_s3 = np.hypot(c3[0], c3[1])

    # Velocity stationarity drift (late window minus early window) to penalize runaway acceleration
    i_e0, i_e1 = max(0, int(0.10 * T)), max(1, int(0.45 * T))
    i_l0, i_l1 = max(i_e1, int(0.55 * T)), max(i_e1 + 1, int(0.90 * T))
    v_drift = v_fwd_t[i_l0:i_l1].mean(axis=0) - v_fwd_t[i_e0:i_e1].mean(axis=0)

    wz6_rms = np.sqrt(np.mean(WZ_act * WZ_act, axis=0))
    return {
        'x_al': x_al,
        'y_al': y_al,
        'hdg_deg': hdg_deg,
        'v_fwd_t': v_fwd_t,
        'v_fwd': v_fwd_t.mean(axis=0),
        'v_drift': v_drift,
        'v_lat_rms': np.sqrt(np.mean(v_lat_t * v_lat_t, axis=0)),
        'yaw_rate': yaw_rate,
        'hdg_1f_deg': hdg_1f,
        'hdg_0_deg': hdg_deg[0],
        'phi0_deg': phi0_deg,
        'j_delta3': j_delta3,
        'wz5_rms': wz6_rms[:, :5],
        'wz6_rms': wz6_rms,
        'w3_S3': w3_s3,
    }


def _apply_v2_uniform_params(
    core: GPUCore,
    X_b: np.ndarray,
    *,
    wave_amp: float = 0.0,
    wave_kx: float = FIXED_WAVE_K_NOM,
    wave_ky: float = FIXED_WAVE_K_NOM,
    slope_y: float = 0.0,
) -> None:
    """Apply uniform Coulomb-consistent wood/actuator params [B, 15] to 6-seg ``integrated_head_v2``."""
    B = X_b.shape[0]
    pt = torch.as_tensor(X_b, device=core.device, dtype=core.dtype)
    core.wheel_mu[:, 0, 0].copy_(pt[:, 0])
    core.env_terrain[:, 0].copy_(pt[:, 2])
    core.env_terrain[:, 1].fill_(1.6e5)
    core.env_terrain[:, 2].fill_(1.0)
    core.env_terrain[:, 3].fill_(0.0)
    core.env_terrain[:, 4].copy_(pt[:, 1])
    core.env_dynamics[:, 0].fill_(math.radians(FIXED_BACKLASH_DEG))
    core.env_dynamics[:, 1].fill_(FIXED_STATIC_MU_RATIO)
    core.env_dynamics[:, 2].copy_(pt[:, 4])
    core.env_dynamics[:, 3].fill_(FIXED_CAPSTAN_MU_THETA)
    core.env_dynamics[:, 4].fill_(V2_FIXED_TENDON_SLACK_M)
    core.env_dynamics[:, 5].fill_(FIXED_YAW_SF_NM)
    core.env_dynamics[:, 6].fill_(math.radians(FIXED_SERVO_DEADBAND_DEG))
    core.env_dynamics[:, 7].copy_(pt[:, 3])
    core.yaw_kp.copy_(pt[:, 5])
    core.yaw_kd.copy_(pt[:, 6])
    core.yaw_torque_limit.copy_(pt[:, 7])
    core.yaw_speed_limit.copy_(pt[:, 8])
    core.rayleigh_beta_env.fill_(FIXED_RAYLEIGH_BETA)
    neu_rad = torch.deg2rad(pt[:, 9])[:, None].expand(B, 12)
    core.servo.copy_(neu_rad)
    core.target.copy_(neu_rad)
    core.wheel_pivot_mu = float(np.mean(X_b[:, 0]))
    core.use_plate_terrain.fill_(False)

    gg = torch.zeros((B, 5), device=core.device, dtype=core.dtype)
    gg[:, 1] = float(slope_y)
    gg[:, 2] = float(wave_amp)
    gg[:, 3] = float(wave_kx)
    gg[:, 4] = float(wave_ky)
    core.ground_geom.copy_(gg)


def _eval_v2_train3_batch(
    core: GPUCore,
    X_pop: np.ndarray,
    *,
    rollout_s: float,
    stride: int,
    pivot_mu: float | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate N candidates simultaneously on F30 [0:N], F40 [N:2N], and L30 [2N:3N]."""
    N = X_pop.shape[0]
    B = 3 * N
    assert core.batch == B
    dt_eff = float(core.dt)
    sub_eff = int(round(ENV_DT / dt_eff))
    neu_init = math.radians(float(np.mean(X_pop[:, 9])))
    _reset_v2_core_state(core, neu_init)

    X_3 = np.concatenate([X_pop, X_pop, X_pop], axis=0)
    _apply_v2_uniform_params(core, X_3, wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(X_pop[0, 0] if pivot_mu is None else pivot_mu)
    core.advance_steps(int(round(0.25 / dt_eff)))

    P_rest = core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy()
    t_rest_per_env = core.tension[:N].mean(dim=(1, 2)).cpu().numpy()
    span_rest_per_env = np.linalg.norm(np.diff(P_rest[:N], axis=1), axis=2).sum(axis=1)

    amp_deg = np.full((B, 5), 30.0, dtype=np.float64)
    amp_deg[N:2 * N] = 40.0
    dphi_deg = np.array([0.0, 60.0, 120.0, 180.0, 240.0], dtype=np.float64)[None, :]
    phi_deg = X_3[:, 10:11] + dphi_deg

    bias_deg = np.zeros((B, 5), dtype=np.float64)
    bias_deg[:N] = X_pop[:, 11:12]
    bias_deg[N:2 * N] = X_pop[:, 12:13]
    bias_deg[2 * N:] = X_pop[:, 12:13] + X_pop[:, 13:14] * B_L_UNIT_5_DEG[None, :] + X_pop[:, 14:15]

    amp_t = torch.deg2rad(torch.as_tensor(amp_deg, device=core.device, dtype=core.dtype))
    phi_t = torch.deg2rad(torch.as_tensor(phi_deg, device=core.device, dtype=core.dtype))
    bias_t = torch.deg2rad(torch.as_tensor(bias_deg, device=core.device, dtype=core.dtype))

    servo = _BusServoChainV2(B, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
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
            Pr.append(core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy())
            WZr.append(core.v[:, V2_IMU_PLATE_OFFSET:12:2, 5].cpu().numpy())

    if bool(core.failed.item()):
        core.failed.zero_()
    P_full = np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0)
    WZ_all = np.stack(WZr, 0)
    m = _batch_metrics_v2(P_full, WZ_all, 100 // stride, ENV_DT * stride)
    m['valid'] = np.all(np.isfinite(P_full), axis=(0, 2, 3)) & np.all(np.isfinite(WZ_all), axis=(0, 2))
    m['t_rest_n'] = t_rest_per_env
    m['span_rest_m'] = span_rest_per_env
    return m


def _compute_train_v_drift_targets(data: dict[str, Any]) -> dict[str, float]:
    """Compute steady-state velocity drift targets strictly from training splits."""
    targets: dict[str, float] = {}
    for g in ('F30', 'F40', 'L30'):
        drifts: list[float] = []
        for tr in data['gaits'][g].get('train_trials', []):
            vt = np.asarray(tr.get('v_fwd_t', []), dtype=np.float64)[:901]
            n = len(vt)
            if n >= 200:
                i_e0, i_e1 = max(0, int(0.10 * n)), max(1, int(0.45 * n))
                i_l0, i_l1 = max(i_e1, int(0.55 * n)), max(i_e1 + 1, int(0.90 * n))
                e_seg, l_seg = vt[i_e0:i_e1], vt[i_l0:i_l1]
                if np.all(np.isfinite(e_seg)) and np.all(np.isfinite(l_seg)):
                    drifts.append(float(l_seg.mean() - e_seg.mean()))
        targets[g] = float(np.mean(drifts)) if drifts else 0.0
    return targets


def _compute_v2_train3_residuals(
    m: dict[str, np.ndarray],
    X_pop: np.ndarray,
    tr_f30: dict[str, Any],
    tr_f40: dict[str, Any],
    tr_l30: dict[str, Any],
    *,
    reg_weight: float = 0.06,
    v_drift_targets: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 42-D physical residual matrix [N, 42] on F30/F40/L30 early-10 ONLY."""
    N = X_pop.shape[0]
    cols: list[np.ndarray] = []
    vd_tgts = v_drift_targets or {}
    for gi, gname, tr in ((0, 'F30', tr_f30), (1, 'F40', tr_f40), (2, 'L30', tr_l30)):
        sl = slice(gi * N, (gi + 1) * N)
        dphi = ((m['phi0_deg'][sl] - tr['phi0_mean_deg'] + 180.0) % 360.0) - 180.0
        w3_wt = math.sqrt(2.8 if gname == 'F40' else 1.8)
        cols.extend([
            math.sqrt(4.5) * (m['v_fwd'][sl] - tr['v_fwd_mean']) / 0.014,
            math.sqrt(3.0) * (m['v_drift'][sl] - float(vd_tgts.get(gname, 0.0))) / 0.025,
            math.sqrt(0.25) * (m['v_lat_rms'][sl] - tr['v_lat_rms_mean']) / 0.010,
            math.sqrt(4.0) * (m['yaw_rate'][sl] - tr['yaw_rate_mean']) / 0.35,
            math.sqrt(0.25) * (m['hdg_1f_deg'][sl] - tr['hdg_1f_mean']) / 0.65,
            math.sqrt(1.0) * (m['hdg_0_deg'][sl] - tr['hdg_0_mean']) / 2.2,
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
    mid = 0.5 * (V2_PARAM_BOUNDS_LO + V2_PARAM_BOUNDS_HI)
    span = V2_PARAM_BOUNDS_HI - V2_PARAM_BOUNDS_LO
    reg = float(reg_weight) * np.sum(((X_pop - mid[None, :]) / span[None, :]) ** 2, axis=1)
    loss_phys = np.sum(R_phys * R_phys, axis=1)
    loss_tot = loss_phys + reg

    valid_all = m['valid'][:N] & m['valid'][N:2 * N] & m['valid'][2 * N:]
    valid_ok = valid_all & np.all(np.isfinite(R_phys), axis=1) & np.isfinite(loss_tot)
    loss_tot[~valid_ok] = 1e9
    return R_phys, loss_tot, valid_ok


def _run_v2_identifiability_audit(
    core: GPUCore,
    x_best14: np.ndarray,
    tr_f30: dict[str, Any],
    tr_f40: dict[str, Any],
    tr_l30: dict[str, Any],
    cfg: V2WoodDynamicsConfig,
    v_drift_targets: dict[str, float] | None = None,
) -> dict[str, Any]:
    act = list(V2_ACTIVE_IDX)
    active_names = [V2_PARAM_NAMES[i] for i in act]
    lo = V2_PARAM_BOUNDS_LO[act]
    hi = V2_PARAM_BOUNDS_HI[act]
    span = hi - lo
    dim = len(act)
    delta = 0.015 * span
    X_fd = np.repeat(x_best14[None, :], 2 * dim, axis=0)
    h_used = np.zeros(dim, dtype=np.float64)
    for d in range(dim):
        lo_d, hi_d = lo[d], hi[d]
        hd = min(delta[d], 0.49 * min(x_best14[d] - lo_d, hi_d - x_best14[d]))
        hd = max(hd, 1e-6 * span[d])
        X_fd[2 * d, d] = np.clip(x_best14[d] + hd, lo_d, hi_d)
        X_fd[2 * d + 1, d] = np.clip(x_best14[d] - hd, lo_d, hi_d)
        h_used[d] = 0.5 * (X_fd[2 * d, d] - X_fd[2 * d + 1, d])

    n_chunk = core.batch // 3
    res_pm: np.ndarray | None = None
    ok_pm = np.zeros(2 * dim, dtype=bool)
    for start in range(0, 2 * dim, n_chunk):
        end = min(start + n_chunk, 2 * dim)
        k_act = end - start
        X_pad14 = np.repeat(x_best14[None, :], n_chunk, axis=0)
        X_pad14[:k_act] = X_fd[start:end]
        X_pad15 = _expand_14_to_15(X_pad14)
        m_c = _eval_v2_train3_batch(
            core, X_pad15, rollout_s=cfg.fast_rollout_s, stride=2, pivot_mu=float(x_best14[0]),
        )
        R_c, _, ok_c = _compute_v2_train3_residuals(
            m_c, X_pad15, tr_f30, tr_f40, tr_l30,
            reg_weight=cfg.reg_weight, v_drift_targets=v_drift_targets,
        )
        if res_pm is None:
            res_pm = np.zeros((2 * dim, R_c.shape[1]), dtype=np.float64)
        res_pm[start:end] = R_c[:k_act]
        ok_pm[start:end] = ok_c[:k_act]

    assert res_pm is not None
    n_res = int(res_pm.shape[1])
    J = np.zeros((n_res, dim), dtype=np.float64)
    for d in range(dim):
        if ok_pm[2 * d] and ok_pm[2 * d + 1]:
            step_norm = (2.0 * h_used[d]) / max(span[d], 1e-12)
            J[:, d] = (res_pm[2 * d] - res_pm[2 * d + 1]) / max(step_norm, 1e-12)

    svals = np.linalg.svd(J, compute_uv=False)
    cond = float(svals[0] / max(svals[-1], 1e-12))
    sens_norms = np.linalg.norm(J, axis=0)
    clamped = []
    rel_pos = (x_best14 - lo) / span
    for d, name in enumerate(active_names):
        if rel_pos[d] <= 0.01 or rel_pos[d] >= 0.99:
            clamped.append({'name': name, 'rel_pos': float(rel_pos[d]), 'value': float(x_best14[d])})

    return {
        'n_residuals': int(J.shape[0]),
        'n_params': int(dim),
        'fixed_params': {'wheel_patch_radius_m': V2_FIXED_PATCH_RADIUS_M},
        'jacobian_singular_values': [float(v) for v in svals],
        'jacobian_cond': cond,
        'param_sensitivity_norm': {name: float(sens_norms[d]) for d, name in enumerate(active_names)},
        'param_rel_pos': {name: float(rel_pos[d]) for d, name in enumerate(active_names)},
        'clamped_params': clamped,
    }


def _diag_v2_4gaits_nominal(
    x_best: np.ndarray,
    data: dict[str, Any],
    cfg: V2WoodDynamicsConfig,
    manifest: dict[str, Any],
) -> None:
    hw_nom = make_v2_wood_base_hw(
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
        manifest=manifest,
    )
    dt_eff = cfg.sim_dt
    sub_eff = int(round(ENV_DT / dt_eff))
    core = GPUCore(
        count=6, batch=4, dt=dt_eff, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', inputs_dir=V2_MESH_DIR,
        hardware=hw_nom, elements_per_strip=cfg.elements_per_strip,
    )
    configure_v2_wood_core(core, manifest, hw_nom)
    _reset_v2_core_state(core, math.radians(float(x_best[9])))
    _apply_v2_uniform_params(core, np.repeat(x_best[None, :], 4, axis=0), wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(x_best[0])
    core.advance_steps(int(round(0.25 / dt_eff)))
    P_rest = core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy()

    amp_deg = np.zeros((4, 5), dtype=np.float64)
    bias_deg = np.zeros((4, 5), dtype=np.float64)
    for gi, g in enumerate(GAIT_ORDER):
        cmd = build_v2_openloop_command_params(
            g, float(x_best[11]), float(x_best[12]), float(x_best[13]), float(x_best[14]),
        )
        amp_deg[gi] = cmd['amp_deg']
        bias_deg[gi] = cmd['bias5_deg']
    dphi_deg = np.array([0.0, 60.0, 120.0, 180.0, 240.0], dtype=np.float64)[None, :]
    amp_t = torch.deg2rad(torch.as_tensor(amp_deg, device=core.device, dtype=core.dtype))
    phi_t = torch.deg2rad(torch.as_tensor(float(x_best[10]) + dphi_deg, device=core.device, dtype=core.dtype))
    bias_t = torch.deg2rad(torch.as_tensor(bias_deg, device=core.device, dtype=core.dtype))

    servo = _BusServoChainV2(4, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    Pr, WZr = [], []
    for k in range(int(round(10.0 / ENV_DT))):
        core.yaw.copy_(servo.step(amp_t * torch.sin(w * (k * ENV_DT) + phi_t) + bias_t))
        core.advance_steps(sub_eff)
        Pr.append(core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy())
        WZr.append(core.v[:, V2_IMU_PLATE_OFFSET:12:2, 5].cpu().numpy())
    del core
    torch.cuda.empty_cache()

    m = _batch_metrics_v2(np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0), np.stack(WZr, 0), 100, ENV_DT)
    print('[V2 Wood 4-Gait Nominal Pre-MC Check (R30 ZERO-SHOT)]', flush=True)
    for gi, g in enumerate(GAIT_ORDER):
        te = data['gaits'][g]['test']
        ve = 100.0 * abs(m['v_fwd'][gi] - te['v_fwd_mean']) / max(abs(te['v_fwd_mean']), 1e-9)
        print(
            f"  {g}: v={m['v_fwd'][gi]:.3f} (real {te['v_fwd_mean']:.3f}, {ve:.1f}%) "
            f"dv={m['v_drift'][gi]:+.3f} "
            f"vl={m['v_lat_rms'][gi]:.3f} ({te['v_lat_rms_mean']:.3f}) "
            f"yr={m['yaw_rate'][gi]:+.2f} ({te['yaw_rate_mean']:+.2f}) "
            f"h1={m['hdg_1f_deg'][gi]:.1f} ({te['hdg_1f_mean']:.1f}) "
            f"w3={m['w3_S3'][gi]:.2f} ({te['w3_S3_mean']:.2f}) "
            f"wz6={np.round(m['wz6_rms'][gi], 2).tolist()}",
            flush=True,
        )


def run_v2_wood_calibration(
    data: dict[str, Any],
    cfg: V2WoodDynamicsConfig | None = None,
) -> dict[str, Any]:
    """Single-resolution exact dt=0.0005, els=8 Batched GPU LM on 6-seg ``integrated_head_v2``."""
    cfg = cfg or V2WoodDynamicsConfig()
    t_start = time.perf_counter()
    manifest, _ = _load_v2_assets()
    tr_f30 = data['gaits']['F30']['train']
    tr_f40 = data['gaits']['F40']['train']
    tr_l30 = data['gaits']['L30']['train']
    v_drift_targets = _compute_train_v_drift_targets(data)
    print(f"[V2 Wood Train Drift Targets] { {k: round(v, 4) for k, v in v_drift_targets.items()} }", flush=True)
    act = list(V2_ACTIVE_IDX)
    dim = len(act)  # 14 free params (wheel_patch_radius_m fixed to V2_FIXED_PATCH_RADIUS_M)
    assert dim == 14
    lo = V2_PARAM_BOUNDS_LO[act]
    hi = V2_PARAM_BOUNDS_HI[act]
    span = hi - lo
    s_lo = lo + 0.015 * span
    s_hi = hi - 0.015 * span

    N = dim + 1  # 15 candidates per batch
    B = 3 * N    # 45 parallel envs on 6-seg integrated_head_v2
    hw0 = make_v2_wood_base_hw(manifest=manifest)
    core = GPUCore(
        count=6, batch=B, dt=cfg.sim_dt, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', inputs_dir=V2_MESH_DIR,
        hardware=hw0, elements_per_strip=cfg.elements_per_strip,
    )
    configure_v2_wood_core(core, manifest, hw0)

    X_init14 = lo[None, :] + (0.12 + 0.76 * _halton(N, dim)) * span[None, :]
    # 14 active cols: [mu, mu_lat, rr, t0, kp, kd, tlim, slim, neu, phi0, b0_oct, b0_nov, s_L, b_L]
    X_init14[0] = np.array([0.40, 1.05, 0.036, 0.00078, 15.0, 0.09, 1.12, 6.6, 103.0, 145.0, 0.12, 0.62, 1.85, -1.50], dtype=np.float64)
    X_init14[1] = np.array([0.44, 0.98, 0.035, 0.00082, 15.5, 0.10, 1.04, 6.4, 103.5, 148.0, 0.12, 0.60, 1.90, -1.60], dtype=np.float64)
    X_init14[2] = np.array([0.46, 0.95, 0.036, 0.00085, 16.0, 0.11, 1.10, 6.5, 103.0, 148.0, 0.12, 0.60, 1.95, -1.50], dtype=np.float64)
    X_init14[3] = np.array([0.48, 0.94, 0.034, 0.00080, 17.0, 0.12, 0.98, 6.3, 104.0, 152.0, 0.10, 0.58, 1.80, -1.70], dtype=np.float64)
    X_init14[4] = np.array([0.52, 0.92, 0.030, 0.00085, 18.0, 0.14, 0.95, 6.5, 104.5, 158.0, 0.10, 0.55, 1.70, -1.80], dtype=np.float64)
    X_init14 = np.clip(X_init14, s_lo, s_hi)
    X_init15 = _expand_14_to_15(X_init14)

    m0 = _eval_v2_train3_batch(core, X_init15, rollout_s=cfg.fast_rollout_s, stride=2)
    _, loss0, ok0 = _compute_v2_train3_residuals(
        m0, X_init15, tr_f30, tr_f40, tr_l30,
        reg_weight=cfg.reg_weight, v_drift_targets=v_drift_targets,
    )
    best_idx = int(np.argmin(loss0))
    if not bool(ok0[best_idx]):
        raise RuntimeError('All integrated_head_v2 warm multi-start seeds failed!')
    x_best14 = X_init14[best_idx].copy()
    x_best = _expand_14_to_15(x_best14)
    cur_loss = float(loss0[best_idx])
    t_rest_best = float(m0['t_rest_n'][best_idx])
    span_rest_best = float(m0['span_rest_m'][best_idx])
    print(
        f"[V2 Wood Init-14D] seed={best_idx} loss={cur_loss:.2f} | "
        f"F30 v={m0['v_fwd'][best_idx]:.3f} vl={m0['v_lat_rms'][best_idx]:.3f} yr={m0['yaw_rate'][best_idx]:+.2f} | "
        f"F40 v={m0['v_fwd'][N+best_idx]:.3f} w3={m0['w3_S3'][N+best_idx]:.2f} | "
        f"L30 v={m0['v_fwd'][2*N+best_idx]:.3f} yr={m0['yaw_rate'][2*N+best_idx]:+.2f} | "
        f"mu={x_best[0]:.3f} rr={x_best[2]:.3f} tlim={x_best[7]:.2f} neu={x_best[9]:.1f} phi={x_best[10]:.1f} T={t_rest_best:.2f}N",
        flush=True,
    )

    lm_fast_hist: list[float] = [cur_loss]
    lm_full_hist: list[float] = []

    def _run_lm_phase(phase_name: str, n_iters: int, roll_s: float, stride: int, max_step_base: float) -> list[float]:
        nonlocal x_best14, x_best, cur_loss, t_rest_best, span_rest_best
        hist: list[float] = []
        stall_cnt = 0
        for it in range(n_iters):
            fd_frac = (0.024 if it < 3 else 0.014) if phase_name == 'FAST' else 0.010
            X_jac14 = np.repeat(x_best14[None, :], N, axis=0)
            du_fd = np.zeros(dim, dtype=np.float64)
            u_cur = (x_best14 - lo) / span
            for d in range(dim):
                sign = 1.0 if u_cur[d] <= 0.85 else -1.0
                cand = float(np.clip(x_best14[d] + sign * fd_frac * span[d], s_lo[d], s_hi[d]))
                if abs(cand - x_best14[d]) < 1e-6 * span[d]:
                    cand = float(np.clip(x_best14[d] - sign * fd_frac * span[d], s_lo[d], s_hi[d]))
                X_jac14[1 + d, d] = cand
                du_fd[d] = (cand - x_best14[d]) / span[d]
            X_jac15 = _expand_14_to_15(X_jac14)

            m_j = _eval_v2_train3_batch(core, X_jac15, rollout_s=roll_s, stride=stride, pivot_mu=float(x_best14[0]))
            R_j, loss_j, ok_j = _compute_v2_train3_residuals(
                m_j, X_jac15, tr_f30, tr_f40, tr_l30,
                reg_weight=cfg.reg_weight, v_drift_targets=v_drift_targets,
            )
            if not bool(ok_j[0]):
                raise RuntimeError(f'V2 LM base point failed at {phase_name} iter {it + 1}!')
            base_loss_eval = float(loss_j[0])
            r0 = R_j[0]
            J = np.zeros((R_j.shape[1], dim), dtype=np.float64)
            for d in range(dim):
                if ok_j[1 + d] and abs(du_fd[d]) > 1e-9:
                    J[:, d] = (R_j[1 + d] - r0) / du_fd[d]

            ord_j = np.argsort(loss_j)
            best_a_idx = int(ord_j[0])
            best_a_x14 = X_jac14[best_a_idx].copy() if (best_a_idx > 0 and loss_j[best_a_idx] < base_loss_eval) else x_best14.copy()

            g = J.T @ r0 + cfg.reg_weight * (u_cur - 0.5)
            H = J.T @ J + cfg.reg_weight * np.eye(dim)
            diag_H = np.maximum(np.diag(H), 1.0)

            X_try14 = np.repeat(x_best14[None, :], N, axis=0)
            X_try14[0] = best_a_x14
            lams_wide = (0.005, 0.02, 0.08, 0.30, 1.2, 5.0, 20.0)
            for k, lam in enumerate(lams_wide):
                du = _solve_lm_step(H, diag_H, g, lam)
                mx = float(np.max(np.abs(du)))
                if mx > max_step_base:
                    du = du * (max_step_base / mx)
                X_try14[1 + k] = np.clip(x_best14 + du * span, s_lo, s_hi)

            lams_tight = (0.02, 0.15, 1.0, 8.0)
            tight_cap = min(0.045, 0.5 * max_step_base)
            for k, lam in enumerate(lams_tight):
                du = _solve_lm_step(H, diag_H, g, lam)
                mx = float(np.max(np.abs(du)))
                if mx > tight_cap:
                    du = du * (tight_cap / mx)
                X_try14[8 + k] = np.clip(x_best14 + du * span, s_lo, s_hi)

            grad_dir = -g / diag_H
            gnrm = float(np.max(np.abs(grad_dir)))
            grad_unit = grad_dir / gnrm if gnrm > 1e-12 else np.zeros(dim, dtype=np.float64)
            for k, alpha in enumerate((0.02, 0.06, 0.15)):
                X_try14[12 + k] = np.clip(x_best14 + (alpha * grad_unit) * span, s_lo, s_hi)
            X_try15 = _expand_14_to_15(X_try14)

            m_t = _eval_v2_train3_batch(core, X_try15, rollout_s=roll_s, stride=stride, pivot_mu=float(x_best14[0]))
            _, loss_t, ok_t = _compute_v2_train3_residuals(
                m_t, X_try15, tr_f30, tr_f40, tr_l30,
                reg_weight=cfg.reg_weight, v_drift_targets=v_drift_targets,
            )
            best_t = int(np.argmin(loss_t))
            prev_ref = cur_loss if phase_name == 'FAST' else (base_loss_eval if it == 0 else cur_loss)
            accepted = False
            if bool(ok_t[best_t]) and float(loss_t[best_t]) < (base_loss_eval if it == 0 and phase_name == 'FULL' else cur_loss):
                rel_imp = (prev_ref - float(loss_t[best_t])) / max(prev_ref, 1e-9)
                x_best14 = X_try14[best_t].copy()
                x_best = _expand_14_to_15(x_best14)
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
                f"[V2 Wood LM-{phase_name} {it+1}/{n_iters}] {'ACC' if accepted else 'REJ'}(idx={best_t}) "
                f"loss={cur_loss:.2f} (base={base_loss_eval:.2f}) | "
                f"F30 v={m_log['v_fwd'][i_log]:.3f} vl={m_log['v_lat_rms'][i_log]:.3f} yr={m_log['yaw_rate'][i_log]:+.2f} | "
                f"F40 v={m_log['v_fwd'][N+i_log]:.3f} w3={m_log['w3_S3'][N+i_log]:.2f} | "
                f"L30 v={m_log['v_fwd'][2*N+i_log]:.3f} yr={m_log['yaw_rate'][2*N+i_log]:+.2f} | "
                f"mu={x_best[0]:.3f} rr={x_best[2]:.3f} kd={x_best[6]:.3f} tlim={x_best[7]:.2f} "
                f"neu={x_best[9]:.1f} phi={x_best[10]:.1f} T={t_rest_best:.2f}N",
                flush=True,
            )
            if phase_name == 'FAST' and stall_cnt >= 2:
                print(f"[V2 Wood LM-FAST] converged early at iter {it+1}; moving to 10.0s full polish.", flush=True)
                break
        return hist

    lm_fast_hist.extend(_run_lm_phase('FAST', cfg.n_lm_iters_fast, cfg.fast_rollout_s, 2, 0.14))
    lm_full_hist.extend(_run_lm_phase('FULL', cfg.n_lm_iters_full, cfg.full_rollout_s, 1, 0.06))

    ident = (
        _run_v2_identifiability_audit(core, x_best14, tr_f30, tr_f40, tr_l30, cfg, v_drift_targets=v_drift_targets)
        if cfg.run_identifiability_audit else {}
    )
    del core
    torch.cuda.empty_cache()

    takeup_m = float(
        compute_tendon_takeup(
            torch.tensor([math.radians(float(x_best[9]))], dtype=torch.float64),
            0.0250, 0.0360, crank_mode=True, neutral_ref_rad=math.radians(V2_NEUTRAL_REF_DEG),
        ).item()
    )
    params_dict = {name: float(x_best[d]) for d, name in enumerate(V2_PARAM_NAMES)}
    params_dict['wheel_pivot_mu'] = float(x_best[0])
    params_dict.update({
        'robot_model': 'integrated_head_v2',
        'num_segments': 6,
        'elements_per_strip': int(cfg.elements_per_strip),
        'elapsed_s': time.perf_counter() - t_start,
        'final_best_loss': cur_loss,
        'lm_fast_history_losses': lm_fast_hist,
        'lm_full_history_losses': lm_full_hist,
        'params15': [float(v) for v in x_best],
        'strip_chord_m': float(manifest.get('intra_spacing_m', 0.0860)),
        'inter_gap_m': float(manifest.get('inter_gap_m', 0.0745)),
        'strip_thickness_m': 0.000220,
        'stress_free_bow_m': float(manifest.get('stress_free_bow_m', 0.0237)),
        'strip_thin_shell_compat': True,
        'timoshenko_shear': True,
        'rayleigh_beta': FIXED_RAYLEIGH_BETA,
        'ratchet_backlash_deg': FIXED_BACKLASH_DEG,
        'wheel_static_mu_ratio': FIXED_STATIC_MU_RATIO,
        'yaw_static_friction_nm': FIXED_YAW_SF_NM,
        'tendon_capstan_mu_theta': FIXED_CAPSTAN_MU_THETA,
        'tendon_slack_m': V2_FIXED_TENDON_SLACK_M,
        'tendon_neutral_ref_deg': V2_NEUTRAL_REF_DEG,
        'servo_deadband_deg': FIXED_SERVO_DEADBAND_DEG,
        'tau_s': FIXED_TAU_S,
        'slew_rad_s': FIXED_SLEW_RAD_S,
        'ramp_s': 0.0,
        'marker_plate_offset': V2_MARKER_PLATE_OFFSET,
        'imu_plate_offset': V2_IMU_PLATE_OFFSET,
        'rest_span_m': span_rest_best,
        'rest_tendon_tension_n': t_rest_best,
        'crank_takeup_mm': takeup_m * 1000.0,
        'b_L30_total_deg': build_v2_openloop_command_params('L30', float(x_best[11]), float(x_best[12]), float(x_best[13]), float(x_best[14]))['bias5_deg'].tolist(),
        'b_R30_mirror_total_deg': build_v2_openloop_command_params('R30', float(x_best[11]), float(x_best[12]), float(x_best[13]), float(x_best[14]))['bias5_deg'].tolist(),
        'identifiability': ident,
    })
    print(
        f"[V2 Wood Cal Done] {params_dict['elapsed_s']:.1f}s | final_loss={cur_loss:.2f} | "
        f"rest_L={span_rest_best:.4f}m | T_rest={t_rest_best:.2f}N | "
        f"cond(J)={ident.get('jacobian_cond', float('nan')):.1f} | "
        f"clamped={len(ident.get('clamped_params', []))}",
        flush=True,
    )
    _diag_v2_4gaits_nominal(x_best, data, cfg, manifest)
    return params_dict


def sample_v2_mc_params(
    cal: dict[str, Any],
    n_mc: int,
    seed: int,
    base_plate_masses: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Strictly nominal-centered, zero-mean antithetic stochastic perturbations for 12-plate V2."""
    B = 1 + int(n_mc)
    rng = np.random.default_rng(seed)
    x_nom = np.asarray(cal['params15'], dtype=np.float64)
    pm0 = (
        np.asarray(base_plate_masses, dtype=np.float64)
        if base_plate_masses is not None
        else np.array([0.48, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24, 0.26, 0.68], dtype=np.float64)
    )
    assert pm0.shape == (12,)

    out: dict[str, np.ndarray] = {
        'wheel_mu': np.full(B, x_nom[0], dtype=np.float64),
        'grain_mult': np.ones((B, 12), dtype=np.float64),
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
        'bias_jitter_deg': np.zeros((B, 5), dtype=np.float64),
        'amp_mult': np.ones((B, 5), dtype=np.float64),
        'phase_jitter_deg': np.zeros((B, 5), dtype=np.float64),
        'backlash_deg': np.full(B, FIXED_BACKLASH_DEG, dtype=np.float64),
        'static_mu_ratio': np.full(B, FIXED_STATIC_MU_RATIO, dtype=np.float64),
        'yaw_sf_nm': np.full(B, FIXED_YAW_SF_NM, dtype=np.float64),
        'capstan_mt': np.full(B, FIXED_CAPSTAN_MU_THETA, dtype=np.float64),
        'tendon_slack_m': np.full(B, V2_FIXED_TENDON_SLACK_M, dtype=np.float64),
        'servo_db_deg': np.full(B, FIXED_SERVO_DEADBAND_DEG, dtype=np.float64),
        'rayleigh_beta': np.full(B, FIXED_RAYLEIGH_BETA, dtype=np.float64),
        'plate_masses': np.repeat(pm0[None, :], B, axis=0),
        'tau_s': np.full(B, FIXED_TAU_S, dtype=np.float64),
        'slope_x': np.zeros(B, dtype=np.float64),
        'slope_y': np.zeros(B, dtype=np.float64),
        'wave_amp': np.full(B, V2_FIXED_WAVE_AMP_NOM_M, dtype=np.float64),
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
        z_full = np.concatenate([z, -z, np.zeros((1, *rest), dtype=np.float64)], axis=0) if n_mc % 2 == 1 else np.concatenate([z, -z], axis=0)
        return float(std) * z_full

    def _anti_uniform(lo_u: float, hi_u: float, shape: tuple[int, ...]) -> np.ndarray:
        half = n_mc // 2
        rest = shape[1:]
        u = rng.uniform(0.0, 1.0, (half, *rest))
        u_full = np.concatenate([u, 1.0 - u, np.full((1, *rest), 0.5, dtype=np.float64)], axis=0) if n_mc % 2 == 1 else np.concatenate([u, 1.0 - u], axis=0)
        return float(lo_u) + (float(hi_u) - float(lo_u)) * u_full

    def _anti_phase() -> np.ndarray:
        half = n_mc // 2
        u = rng.uniform(0.0, 1.0, (half,))
        u_opp = (u + 0.5) % 1.0
        u_full = np.concatenate([u, u_opp, np.array([0.0], dtype=np.float64)], axis=0) if n_mc % 2 == 1 else np.concatenate([u, u_opp], axis=0)
        return (2.0 * math.pi) * u_full

    si = slice(1, B)
    out['slope_x'][si] = _anti_normal(0.0008, (n_mc,))
    out['slope_y'][si] = _anti_normal(0.0018, (n_mc,))
    out['wave_amp'][si] = _anti_uniform(0.0, 0.00004, (n_mc,))
    out['wave_kx'][si] = _anti_uniform(4.0, 8.0, (n_mc,))
    out['wave_ky'][si] = _anti_uniform(4.0, 8.0, (n_mc,))
    out['wave_phase_x'][si] = _anti_phase()
    out['wave_phase_y'][si] = _anti_phase()

    out['wheel_mu'][si] = np.clip(x_nom[0] * (1.0 + _anti_normal(0.008, (n_mc,))), 0.18, 0.92)
    out['grain_mult'][si] = np.clip(1.0 + _anti_normal(0.009, (n_mc, 12)), 0.96, 1.04)
    out['mu_lat_ratio'][si] = np.clip(x_nom[1] * (1.0 + _anti_normal(0.010, (n_mc,))), 0.65, 1.60)
    out['wheel_rolling'][si] = np.clip(x_nom[2] * (1.0 + _anti_normal(0.018, (n_mc,))), 0.004, 0.090)
    out['clutch_drag_nm'][si] = np.clip(x_nom[3] * (1.0 + _anti_normal(0.020, (n_mc,))), 0.00002, 0.0045)
    out['patch_radius_m'][si] = np.clip(x_nom[4] * (1.0 + _anti_normal(0.025, (n_mc,))), 0.0005, 0.012)

    out['backlash_deg'][si] = np.clip(FIXED_BACKLASH_DEG + _anti_normal(0.22, (n_mc,)), 0.90, 2.70)
    out['static_mu_ratio'][si] = np.clip(FIXED_STATIC_MU_RATIO + _anti_normal(0.025, (n_mc,)), 1.06, 1.24)
    out['plate_masses'][si] = pm0[None, :] * np.clip(1.0 + _anti_normal(0.012, (n_mc, 12)), 0.96, 1.04)
    out['rayleigh_beta'][si] = np.clip(FIXED_RAYLEIGH_BETA * (1.0 + _anti_normal(0.08, (n_mc,))), 0.00025, 0.0009)
    out['servo_neutral_deg'][si] = np.clip(x_nom[9] + _anti_normal(0.40, (n_mc,)), 90.2, 130.0)
    out['tendon_slack_m'][si] = np.clip(V2_FIXED_TENDON_SLACK_M + _anti_normal(0.00018, (n_mc,)), -0.0008, 0.0008)
    out['capstan_mt'][si] = _anti_uniform(0.16, 0.20, (n_mc,))

    out['yaw_kp'][si] = np.clip(x_nom[5] * (1.0 + _anti_normal(0.014, (n_mc,))), 6.0, 44.0)
    out['yaw_kd'][si] = np.clip(x_nom[6] * (1.0 + _anti_normal(0.020, (n_mc,))), 0.02, 0.45)
    out['yaw_tlim'][si] = np.clip(x_nom[7] * (1.0 + _anti_normal(0.010, (n_mc,))), 0.45, 2.30)
    out['yaw_slim'][si] = np.clip(x_nom[8] * (1.0 + _anti_normal(0.012, (n_mc,))), 3.0, 12.5)
    out['yaw_sf_nm'][si] = np.clip(FIXED_YAW_SF_NM + _anti_normal(0.005, (n_mc,)), 0.018, 0.052)
    out['servo_db_deg'][si] = _anti_uniform(0.35, 0.65, (n_mc,))
    out['tau_s'][si] = _anti_uniform(0.027, 0.033, (n_mc,))

    out['bias_jitter_deg'][si] = _anti_normal(0.14, (n_mc, 1)) + _anti_normal(0.05, (n_mc, 5))
    out['amp_mult'][si] = np.clip(1.0 + _anti_normal(0.007, (n_mc, 5)), 0.96, 1.04)
    out['phase_jitter_deg'][si] = _anti_normal(0.8, (n_mc, 5))
    out['init_yaw_deg'][si] = _anti_normal(1.6, (n_mc,))
    out['init_rplay_frac'][si] = _anti_uniform(0.0, 1.0, (n_mc,))
    return out


def rollout_mc_gait_v2(
    gait: str,
    cal: dict[str, Any],
    noise_stats: dict[str, Any],
    seed: int,
    *,
    n_mc: int = 64,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, Any]:
    """Run 1 exact nominal + n_mc centered stochastic trials on 6-seg ``integrated_head_v2``."""
    t0 = time.perf_counter()
    manifest, _ = _load_v2_assets()
    B = 1 + int(n_mc)
    x_nom = np.asarray(cal['params15'], dtype=np.float64)
    cmd = build_v2_openloop_command_params(
        gait, float(x_nom[11]), float(x_nom[12]), float(x_nom[13]), float(x_nom[14]),
    )
    hw_nom = make_v2_wood_base_hw(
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
        manifest=manifest,
    )
    hc_k = hw_nom.ground_hc_k

    core = GPUCore(
        count=6, batch=B, dt=V2_SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', inputs_dir=V2_MESH_DIR,
        hardware=hw_nom, elements_per_strip=V2_ELS,
    )
    configure_v2_wood_core(core, manifest, hw_nom)
    _reset_v2_core_state(core, math.radians(float(x_nom[9])))
    base_pm = core.plate_masses[0].detach().cpu().numpy().copy()
    mc = sample_v2_mc_params(cal, n_mc=n_mc, seed=seed, base_plate_masses=base_pm)

    dev, dtp = core.device, core.dtype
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
    neu_t = torch.deg2rad(torch.as_tensor(mc['servo_neutral_deg'], device=dev, dtype=dtp))[:, None].expand(B, 12)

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
    core.wheel_pivot_mu = float(x_nom[0])

    gg = torch.zeros((B, 5), device=dev, dtype=dtp)
    gg[:, 0] = torch.as_tensor(mc['slope_x'], device=dev, dtype=dtp)
    gg[:, 1] = torch.as_tensor(mc['slope_y'], device=dev, dtype=dtp)
    gg[:, 2] = torch.as_tensor(mc['wave_amp'], device=dev, dtype=dtp)
    gg[:, 3] = torch.as_tensor(mc['wave_kx'], device=dev, dtype=dtp)
    gg[:, 4] = torch.as_tensor(mc['wave_ky'], device=dev, dtype=dtp)
    core.ground_geom.copy_(gg)

    core.use_plate_terrain.fill_(True)
    pterr = torch.zeros((B, 12, 9), device=dev, dtype=dtp)
    pterr[:, :, 0] = rr_t[:, None]
    pterr[:, :, 1] = float(hc_k)
    pterr[:, :, 2] = 1.0
    pterr[:, :, 4] = lat_t[:, None]
    pterr[:, :, 5] = (w_mu_t[:, None] * grain_t).clamp_min(0.15)
    pterr[:, :, 6] = gg[:, 2:3]
    pterr[:, :, 7] = gg[:, 3:4]
    pterr[:, :, 8] = gg[:, 4:5]
    core.plate_terrain.copy_(pterr)

    th_init = torch.deg2rad(torch.as_tensor(mc['init_yaw_deg'], device=dev, dtype=dtp))
    qz = torch.zeros((B, 1, 4), device=dev, dtype=dtp)
    qz[:, 0, 2] = torch.sin(0.5 * th_init)
    qz[:, 0, 3] = torch.cos(0.5 * th_init)
    qz_exp = qz.expand(-1, core.D, -1)
    com0 = core.x[:, :12, :3].mean(dim=1, keepdim=True)
    core.x[..., :3].copy_(rotate(qz_exp, core.x[..., :3] - com0) + com0)
    core.x[..., 3:].copy_(mul(qz_exp, core.x[..., 3:]))

    dx_env = mc['wave_phase_x'] / np.maximum(mc['wave_kx'], 1e-6)
    dy_env = mc['wave_phase_y'] / np.maximum(mc['wave_ky'], 1e-6)
    shift_xy = np.stack([dx_env, dy_env], axis=1)
    shift_t = torch.as_tensor(shift_xy, device=dev, dtype=dtp)
    core.x[..., 0].add_(shift_t[:, 0:1])
    core.x[..., 1].add_(shift_t[:, 1:2])

    rplay_t = bl_t[:, None] * torch.as_tensor(mc['init_rplay_frac'], device=dev, dtype=dtp)[:, None]
    core.ratchet_play.copy_(rplay_t.unsqueeze(-1).expand(-1, core.P, 2))

    core.advance_steps(int(round(0.25 / V2_SIM_DT)))
    P_rest = core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy() - shift_xy[:, None, :]

    dphi_deg = np.array([0.0, 60.0, 120.0, 180.0, 240.0], dtype=np.float64)[None, :]
    amp_mat = float(cmd['amp_deg']) * mc['amp_mult']
    phi_mat = mc['phi_start_deg'][:, None] + dphi_deg + mc['phase_jitter_deg']
    bias_mat = cmd['bias5_deg'][None, :] + mc['bias_jitter_deg']

    amp_t = torch.deg2rad(torch.as_tensor(amp_mat, device=dev, dtype=dtp))
    phi_t = torch.deg2rad(torch.as_tensor(phi_mat, device=dev, dtype=dtp))
    bias_t = torch.deg2rad(torch.as_tensor(bias_mat, device=dev, dtype=dtp))
    tau_t = torch.as_tensor(mc['tau_s'], device=dev, dtype=dtp)
    servo = _BusServoChainV2(B, dev, dtp, core.yaw_kp, core.yaw_kd, tau_s=tau_t)

    k_start = int(round(warmup_s / ENV_DT))
    record_frames = int(round(record_s / ENV_DT))
    total_frames = k_start + record_frames
    Pr: list[np.ndarray] = []
    WZr: list[np.ndarray] = []
    w = 2.0 * math.pi * GAIT_FREQ_HZ

    for k in range(total_frames):
        core.yaw.copy_(servo.step(amp_t * torch.sin(w * (k * ENV_DT) + phi_t) + bias_t))
        core.advance_steps(V2_SUBSTEPS_PER_FRAME)
        Pr.append(core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy() - shift_xy[:, None, :])
        WZr.append(core.v[:, V2_IMU_PLATE_OFFSET:12:2, 5].cpu().numpy())

    if bool(core.failed.item()):
        core.failed.zero_()
    del core
    torch.cuda.empty_cache()

    P_full = np.concatenate([P_rest[None], np.stack(Pr, 0)], axis=0)
    WZ_all = np.stack(WZr, 0)
    m = _batch_metrics_v2(P_full, WZ_all, k_start, ENV_DT)

    valid_all = np.all(np.isfinite(P_full), axis=(0, 2, 3)) & np.all(np.isfinite(WZ_all), axis=(0, 2))
    if not bool(valid_all[0]):
        raise RuntimeError(f'Nominal env 0 failed during V2 MC rollout for gait {gait}!')
    mc_valid_idx = np.where(valid_all[1:])[0] + 1
    if len(mc_valid_idx) == 0:
        raise RuntimeError(f'All V2 MC draws failed for gait {gait}!')

    rng_n = np.random.default_rng(seed + 99991)
    gyr_med = noise_stats.get('gyr_std_radps_median', [0.0118, 0.03975, 0.02274])
    gyro_noise_std = float(gyr_med[1])
    wz_act = WZ_all[k_start:]  # [record_frames, B, 6]
    wz_noisy = wz_act.copy()
    wz_noisy[:, mc_valid_idx, :] += rng_n.normal(0.0, gyro_noise_std, size=(record_frames, len(mc_valid_idx), 6))
    mc_wz6_rms = np.sqrt(np.mean(wz_noisy[:, mc_valid_idx, :] ** 2, axis=0))

    print(
        f"[V2 Wood MC {gait}] {len(mc_valid_idx)}/{n_mc} valid in {time.perf_counter() - t0:.1f}s | "
        f"nom v={m['v_fwd'][0]:.3f} mc={m['v_fwd'][mc_valid_idx].mean():.3f}±{m['v_fwd'][mc_valid_idx].std():.3f} | "
        f"vl={m['v_lat_rms'][mc_valid_idx].mean():.3f} yr={m['yaw_rate'][mc_valid_idx].mean():+.2f}±{m['yaw_rate'][mc_valid_idx].std():.2f} | "
        f"h1={m['hdg_1f_deg'][mc_valid_idx].mean():.2f} w3S3={m['w3_S3'][mc_valid_idx].mean():.2f} "
        f"wz6={np.round(mc_wz6_rms.mean(axis=0), 2).tolist()}",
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
        'nom_wz6_rms': m['wz6_rms'][0],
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
        'mc_wz5_rms': mc_wz6_rms[:, :5],
        'mc_wz6_rms': mc_wz6_rms,
        'mc_v_fwd': m['v_fwd'][mc_valid_idx],
        'mc_v_lat': m['v_lat_rms'][mc_valid_idx],
        'mc_yr': m['yaw_rate'][mc_valid_idx],
        'mc_hdg_1f': m['hdg_1f_deg'][mc_valid_idx],
        'mc_hdg_0': m['hdg_0_deg'][mc_valid_idx],
        'mc_phi0': m['phi0_deg'][mc_valid_idx],
        'mc_w3_S3': m['w3_S3'][mc_valid_idx],
        'mc_j_delta3': m['j_delta3'][mc_valid_idx],
    }


def run_v2_mc_suite(
    data: dict[str, Any],
    cal: dict[str, Any],
    *,
    n_mc: int = 64,
    seed: int = 202612226,
    warmup_s: float = 1.0,
    record_s: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Run centered antithetic FP64 MC ensembles across all 4 gaits on ``integrated_head_v2``."""
    out: dict[str, dict[str, Any]] = {}
    for gi, g in enumerate(GAIT_ORDER):
        out[g] = rollout_mc_gait_v2(
            g, cal, data['imu_static_noise'], seed + 1000 * (gi + 1),
            n_mc=n_mc, warmup_s=warmup_s, record_s=record_s,
        )
    return out
