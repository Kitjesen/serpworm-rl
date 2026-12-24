"""Single source of truth for the 6-segment 17-DoF integrated-head LiDAR robot (integrated_head_v2)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

import torch

from flexgraph.engine.integrated_head_v2 import (
    V2_MESH_DIR,
    _load_v2_assets,
    _make_v2_hardware,
)
from serpworm.config import HardwareConfig

__all__ = [
    'V2_MESH_DIR',
    'V2_THESIS_TERRAIN_NAMES',
    'V2_THESIS_TERRAIN_LABELS_ZH',
    'V2_THESIS_TERRAIN_PROFILES',
    'V2_REGIME_NAMES',
    'V2RobotSpec',
    'V2ImuNoiseConfig',
    'V2ThesisTaskConfig',
    'load_v2_robot_spec',
    'make_v2_thesis_hardware',
    'make_v2_wood_calibrated_hardware',
    'build_v2_pipe_tables',
    'build_v2_terrain_table',
]

# Canonical 5-terrain ARPC proxy profiles aligned with the 4 high-fidelity continuum/DEM beds + hard floor
V2_THESIS_TERRAIN_NAMES: tuple[str, ...] = ('hard', 'sand', 'soil', 'gravel', 'grass')
V2_THESIS_TERRAIN_LABELS_ZH: dict[str, str] = {
    'hard': '刚性硬地',
    'sand': '干燥松散沙地',
    'soil': '湿润黏性土壤',
    'gravel': '三维离散砾石',
    'grass': '弹性植被草地',
}

# Columns: [wheel_rolling, hc_k, soil_unload_ratio, rut_lat_k, mu_lat_ratio, wheel_mu, wave_amp_m, wave_kx, wave_ky]
V2_THESIS_TERRAIN_PROFILES: dict[str, tuple[float, ...]] = {
    'hard':   (0.030, 1.6e5, 1.00,   0.0, 1.00, 0.85, 0.0000, 10.0, 10.0),
    'sand':   (0.065, 1.6e4, 4.00, 180.0, 1.05, 0.68, 0.0015, 14.0, 10.0),
    'soil':   (0.085, 1.9e4, 3.60, 620.0, 1.12, 0.74, 0.0020, 11.0, 12.0),
    'gravel': (0.115, 3.5e4, 1.80,  70.0, 1.10, 0.66, 0.0065, 30.0, 26.0),
    'grass':  (0.028, 2.8e4, 1.15, 260.0, 1.10, 0.94, 0.0016, 12.0, 12.0),
}

# 10 regimes covering open hard floor, all 8 analytical confined pipes, and deformable terrains
V2_REGIME_NAMES: tuple[str, ...] = (
    'open_hard',
    'straight_pipe',
    'bend90_pipe',
    'scurve_pipe',
    'right_angle_L',
    'u_turn_180',
    'taper_reducer',
    'double_L_Z',
    'triple_wave',
    'deformable_terrain',
)


@dataclass(frozen=True)
class V2RobotSpec:
    """Frozen CAD & mechanical specification for the 6-segment 17-DoF LiDAR robot."""

    name: str
    count: int
    num_plates: int
    num_tendons: int
    num_yaw: int
    action_size: int
    num_strips: int
    elements_per_strip: int
    intra_spacing_m: float
    inter_gap_m: float
    strip_outer_mid_r_m: float
    stress_free_bow_m: float
    wheel_bot_z_rel_plate_m: float
    front_caster_bot_z_rel_plate_m: float
    wheel_track_half_y_m: float
    front_casters_rel_p11_m: tuple[tuple[float, float, float], ...]
    plate_masses_kg: tuple[float, ...]
    nominal_total_mass_kg: float
    nominal_weight_n: float
    manifest: dict[str, Any]
    params: dict[str, Any]


@dataclass(frozen=True)
class V2ImuNoiseConfig:
    """6-segment 50 Hz MEMS IMU noise model aligned with Thesis Ch.2 Allan-variance parameters."""

    gyro_noise_std_rad_s: float = 0.008
    gyro_bias_std_rad_s: float = 0.0015
    accel_noise_std_m_s2: float = 0.06
    accel_bias_std_m_s2: float = 0.04
    gravity_m_s2: float = 9.81
    stance_speed_thresh_m_s: float = 0.015


@dataclass(frozen=True)
class V2ThesisTaskConfig:
    """Unified task & ablation configuration for all thesis experiments on integrated_head_v2."""

    policy_dt_s: float = 0.06
    sensor_dt_s: float = 0.02
    physics_dt_s: float = 0.001
    elements_per_strip: int = 8
    episode_seconds: float = 20.0
    history_len: int = 24

    # Observation ablation switches
    include_q_err: bool = True
    include_path_obs: bool = False

    # Command sampling limits
    vx_min_mm_s: float = 40.0
    vx_max_mm_s: float = 240.0
    wz_max_rad_s: float = 0.28
    stop_fraction: float = 0.08
    straight_fraction: float = 0.40
    command_switch_s: float = 5.0

    # Curriculum stage: 1=straight+stop, 2=bidirectional turning, 3=full 10 regimes + 5-axis DR
    stage: int = 1
    action_mode: str = 'delta'
    delta_step_scale: float = 0.45
    yaw_action_limit_deg: float = 29.0

    # Default regime mixture (used in stage 3 when forced_regime is None)
    regime_probs: tuple[float, ...] = (
        0.10, 0.08, 0.08, 0.08, 0.08, 0.08, 0.07, 0.08, 0.07, 0.28,
    )
    # Pipe geometry ranges calibrated for the 6-segment LiDAR envelope
    pipe_entry_ahead_range_m: tuple[float, float] = (0.08, 0.28)
    pipe_k_wall_range: tuple[float, float] = (2800.0, 3800.0)
    pipe_z_center_m: float = 0.125
    pipe_duct_height_m: float = 0.260

    # Path-guided training fractions (when include_path_obs=True)
    path_guided_pipe_prob: float = 0.75
    path_guided_open_prob: float = 0.65
    path_reward_weight: float = 0.45

    # Domain randomization master scale (0.0 disables, 1.0 full Stage-3 DR)
    dr_scale: float = 1.0
    domain_rand: bool = True
    noise: bool = True
    rigid_only: bool = False
    reward_mode: str = 'min_cot'
    collect_imu_6seg: bool = False
    wood_calibrated: bool = False


def load_v2_robot_spec(elements_per_strip: int = 8) -> V2RobotSpec:
    """Load canonical CAD dimensions and masses for ``integrated_head_v2``."""
    manifest, params = _load_v2_assets()
    hw = _make_v2_hardware(manifest)
    plate_masses = tuple(float(m) for m in hw.plate_masses_kg[:12])
    total_mass = float(sum(plate_masses))
    casters_raw = manifest.get(
        'front_casters_rel_p11_m',
        [[-0.11120, 0.03000, -0.070607], [-0.11120, -0.03000, -0.070607]],
    )
    casters = tuple(tuple(float(v) for v in pt) for pt in casters_raw)
    return V2RobotSpec(
        name='integrated_head_v2',
        count=6,
        num_plates=12,
        num_tendons=12,
        num_yaw=5,
        action_size=17,
        num_strips=48,
        elements_per_strip=int(elements_per_strip),
        intra_spacing_m=float(manifest.get('intra_spacing_m', 0.0860)),
        inter_gap_m=float(manifest.get('inter_gap_m', 0.0745)),
        strip_outer_mid_r_m=float(manifest.get('strip_outer_mid_r_m', 0.0722)),
        stress_free_bow_m=float(manifest.get('stress_free_bow_m', 0.0237)),
        wheel_bot_z_rel_plate_m=float(manifest.get('wheel_bot_z_rel_plate_m', -0.07823)),
        front_caster_bot_z_rel_plate_m=float(
            manifest.get('front_caster_bot_z_rel_plate_m', manifest.get('wheel_bot_z_rel_plate_m', -0.07823))
        ),
        wheel_track_half_y_m=float(manifest.get('wheel_track_half_y_m', 0.02748)),
        front_casters_rel_p11_m=casters,
        plate_masses_kg=plate_masses,
        nominal_total_mass_kg=total_mass,
        nominal_weight_n=total_mass * 9.81,
        manifest=manifest,
        params=params,
    )


def make_v2_thesis_hardware(
    spec: V2RobotSpec | None = None,
    *,
    yaw_action_limit_deg: float = 29.0,
) -> HardwareConfig:
    """Return canonical ``HardwareConfig`` for ``integrated_head_v2`` thesis experiments."""
    if spec is None:
        manifest, _ = _load_v2_assets()
    else:
        manifest = spec.manifest
    base_hw = _make_v2_hardware(manifest)
    return replace(
        base_hw,
        contact_model='arpc_soft_soil',
        implicit_contact=True,
        servo_slew_rad_s=6.0,
        servo_filter_tau_s=0.045,
        yaw_slew_rad_s=5.0,
        yaw_filter_tau_s=0.050,
        yaw_action_limit_deg=float(yaw_action_limit_deg),
    )


def make_v2_wood_calibrated_hardware(
    spec: V2RobotSpec | None = None,
    *,
    report_path: str | Path | None = None,
) -> HardwareConfig:
    """Return wood-board calibrated ``HardwareConfig`` for 6-segment ``integrated_head_v2``."""
    params: dict[str, Any] = {
        'wheel_mu': 0.385100,
        'wheel_mu_lat_ratio': 0.949904,
        'wheel_rolling': 0.035444,
        'wheel_clutch_drag_nm': 0.000778,
        'wheel_patch_radius_m': 0.003200,
        'yaw_kp': 17.833624,
        'yaw_kd': 0.058975,
        'yaw_torque_limit_nm': 1.115886,
        'yaw_speed_limit_rad_s': 6.766687,
        'servo_neutral_deg': 104.702740,
    }
    rp = Path(report_path) if report_path is not None else (
        Path(__file__).resolve().parents[3] / 'runs' / 'v2_wood_sim2real' / 'calibration_report_v2_wood.json'
    )
    if rp.is_file():
        loaded = json.loads(rp.read_text(encoding='utf-8'))
        cal = loaded.get('calibrated_params', loaded)
        for key in tuple(params.keys()):
            if key in cal:
                params[key] = float(cal[key])

    manifest = _load_v2_assets()[0] if spec is None else spec.manifest
    base_hw = _make_v2_hardware(manifest)
    mu = float(params['wheel_mu'])
    return replace(
        base_hw,
        name='integrated_head_v2_wood_calibrated',
        contact_model='arpc_soft_soil',
        implicit_contact=True,
        ground_hc_k=1.6e5,
        ground_soil_unload_ratio=1.0,
        ground_rut_lat_k=0.0,
        wheel_mu=mu,
        wheel_pivot_mu=mu,
        wheel_mu_lat_ratio=float(params['wheel_mu_lat_ratio']),
        wheel_rolling=float(params['wheel_rolling']),
        wheel_clutch_drag_nm=float(params['wheel_clutch_drag_nm']),
        wheel_patch_radius_m=float(params['wheel_patch_radius_m']),
        yaw_kp_nm_rad=float(params['yaw_kp']),
        yaw_kd_nms_rad=float(params['yaw_kd']),
        yaw_torque_limit_nm=float(params['yaw_torque_limit_nm']),
        yaw_speed_limit_rad_s=float(params['yaw_speed_limit_rad_s']),
        servo_neutral_deg=float(params['servo_neutral_deg']),
        tendon_neutral_ref_rad=math.radians(90.0),
        tendon_slack_m=0.0,
        rayleigh_beta=0.0005,
        ratchet_backlash_rad=math.radians(1.8),
        wheel_static_mu_ratio=1.15,
        yaw_static_friction_nm=0.035,
        tendon_capstan_mu_theta=0.18,
        servo_deadband_rad=math.radians(0.50),
        yaw_filter_tau_s=0.030,
        yaw_slew_rad_s=14.0,
        yaw_hard_limit_deg=55.0,
        yaw_action_limit_deg=50.0,
    )


def build_v2_terrain_table(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return ``[5, 9]`` ARPC terrain profile matrix in canonical order."""
    return torch.tensor(
        [V2_THESIS_TERRAIN_PROFILES[k] for k in V2_THESIS_TERRAIN_NAMES],
        device=device,
        dtype=dtype,
    )


def build_v2_pipe_tables(
    device: torch.device,
    dtype: torch.dtype,
    *,
    z_center_m: float = 0.125,
    duct_height_m: float = 0.260,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pipe regime parameter tables ``[10, 7]`` sized for the 6-segment LiDAR robot.

    Columns of ``lo`` / ``span``:
      ``[r_in_or_hw, lead_len_m, R_bend_or_Ltaper_or_Lmid, bend_angle_rad, L_exit_m, z_center_or_H, r_fillet_or_rout]``
    """
    zc = float(z_center_m)
    dh = float(duct_height_m)
    ptype = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0], device=device, dtype=dtype)
    pipe_lo = torch.tensor([
        [1e6,   0.00, 0.55, 0.0,                0.95, zc,  0.008],  # 0: open_hard
        [0.118, 1.25, 0.55, 0.0,                0.95, zc,  0.008],  # 1: straight_pipe
        [0.122, 0.26, 0.52, 0.5 * math.pi,      0.95, zc,  0.008],  # 2: bend90_pipe
        [0.122, 0.24, 0.54, math.radians(50.0), 0.90, zc,  0.008],  # 3: scurve_pipe
        [0.128, 0.36, 0.00, 0.5 * math.pi,      1.00, dh - 0.015, 0.006],  # 4: right_angle_L
        [0.124, 0.24, 0.54, math.pi,            1.00, zc,  0.008],  # 5: u_turn_180
        [0.138, 0.24, 0.58, 0.0,                0.90, zc,  0.114],  # 6: taper_reducer
        [0.128, 0.32, 0.64, 0.5 * math.pi,      0.95, dh - 0.010, 0.006],  # 7: double_L_Z
        [0.124, 0.22, 0.56, math.radians(50.0), 0.85, zc,  0.008],  # 8: triple_wave
        [1e6,   0.00, 0.55, 0.0,                0.95, zc,  0.008],  # 9: deformable_terrain
    ], device=device, dtype=dtype)
    pipe_span = torch.tensor([
        [0.0,   0.00, 0.00, 0.0,                0.00, 0.000, 0.000],
        [0.030, 0.95, 0.00, 0.0,                0.00, 0.000, 0.000],
        [0.026, 0.22, 0.22, 0.0,                0.45, 0.000, 0.000],
        [0.026, 0.20, 0.20, math.radians(22.0), 0.45, 0.000, 0.000],
        [0.020, 0.26, 0.00, 0.0,                0.45, 0.030, 0.010],
        [0.024, 0.20, 0.18, 0.0,                0.45, 0.000, 0.000],
        [0.016, 0.20, 0.30, 0.0,                0.45, 0.000, 0.010],
        [0.020, 0.22, 0.24, 0.0,                0.40, 0.025, 0.010],
        [0.024, 0.18, 0.16, math.radians(12.0), 0.40, 0.000, 0.000],
        [0.0,   0.00, 0.00, 0.0,                0.00, 0.000, 0.000],
    ], device=device, dtype=dtype)
    return ptype, pipe_lo, pipe_span
