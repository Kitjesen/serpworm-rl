"""Pure-Proprioceptive 6-Segment Multi-Terrain Adaptive RL Environment & PPO+EstNet Trainer.

Trains an end-to-end 17-DOF policy (12 independent tendon servos + 5 inter-segment yaw
servos, zero gait templates) for the CAD-calibrated ``integrated_head_v2`` robot across
5 distinct physical ground regimes (Dry Sand, Cohesive Wet Soil, Wet Mud, 3D Gravel, Living Grass).
Uses causal pure-proprioceptive history (71D/frame x 24 = 1.44 s) plus online EstNet
terrain-drag / slip state estimation so the robot identifies terrain transitions from motion
and switches gait frequency, stroke amplitude, and inter-segment coordination online.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from flexgraph.engine.integrated_head_v2 import (
    V2_CASTER_RADIUS_M,
    V2_MESH_DIR,
    V2_OVERHANG_COM_X_M,
    _apply_overhang_gravity_torques,
    _load_v2_assets,
    _make_v2_hardware,
    compute_tendon_takeup,
    compute_v2_plate_inertia_diag,
    safe_core_gravity_z,
)
from flexgraph.sensors.v2_lidar_heightmap import V2Mid360HeightmapSensor
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.physics.rom_hyper import RomHyperCore
from serpworm.rl.models import (
    ProprioceptiveEstimatorActorCritic,
    ProprioceptiveExteroceptiveActorCritic,
)
from serpworm.rl.ppo import advantages, write_json

__all__ = [
    'V2_TERRAIN_NAMES',
    'V2_TERRAIN_NAMES_4',
    'V2_TERRAIN_LABELS_ZH',
    'V2_TERRAIN_PROFILES',
    'RIGID_FLOOR_PROFILE',
    'V2RLTrainConfig',
    'V2MultiTerrainRLEnv',
    'mirror_v2_batch',
    'extract_est_latent',
    'compute_gait_metrics',
    'evaluate_v2_4terrains',
    'evaluate_v2_dissertation_suite',
    'evaluate_v2_compound_suite',
    'evaluate_v2_tracking_and_paths',
    'benchmark_rom_vs_fullfem',
    'train_v2_multiterrain_rl',
]

V2_TERRAIN_NAMES: tuple[str, ...] = ('sand', 'soil', 'mud', 'gravel', 'grass')
V2_TERRAIN_NAMES_4: tuple[str, ...] = ('sand', 'soil', 'gravel', 'grass')
RIGID_FLOOR_PROFILE: tuple[float, ...] = (0.04, 1.8e5, 1.0, 0.0, 1.0, 0.92, 0.0, 10.0, 10.0)
V2_TERRAIN_LABELS_ZH: dict[str, str] = {
    'sand': '干燥松散沙地',
    'soil': '湿润黏性土地',
    'mud': '饱和泥巴地',
    'gravel': '离散3D石子地',
    'grass': '弹性草地',
}

# Columns: [wheel_rolling, hc_k, soil_unload_ratio, rut_lat_k, mu_lat_ratio, wheel_mu, wave_amp_m, wave_kx, wave_ky]
# Unified with V2_TERRAIN_ANISO_MU (integrated_head_v2.py) and Rust v2_coupled_gpu.rs:
# wheel_rolling = C_rr_tire (T_0 clutch drag added inside ARPC separately); ALL mu_lat_ratio >= 1.0.
V2_TERRAIN_PROFILES: dict[str, tuple[float, ...]] = {
    'sand':   (0.065, 1.6e4, 4.00, 180.0, 1.05, 0.68, 0.0015, 14.0, 10.0),
    'soil':   (0.085, 1.9e4, 3.60, 620.0, 1.12, 0.74, 0.0020, 11.0, 12.0),
    'mud':    (0.115, 9.5e3, 4.40, 420.0, 1.05, 0.56, 0.0022,  9.0, 11.0),
    'gravel': (0.115, 3.5e4, 1.80,  70.0, 1.10, 0.66, 0.0065, 30.0, 26.0),
    'grass':  (0.028, 2.8e4, 1.15, 260.0, 1.10, 0.94, 0.0016, 12.0, 12.0),
}

# Exact left<->right tendon swap indices within 12 tendons (6 segments x [L, R])
_V2_TENDON_SWAP_12 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
_V2_MIRROR_CACHE: dict[tuple[torch.device, int, int, int, int], tuple[torch.Tensor, ...]] = {}


def _get_v2_mirror_tables(
    dev: torch.device,
    n_terrains: int = len(V2_TERRAIN_NAMES),
    est_size: int = 7,
    extra_priv: int = 0,
    frame_size: int = 71,
) -> tuple[torch.Tensor, ...]:
    key = (dev, int(n_terrains), int(est_size), int(extra_priv), int(frame_size))
    cached = _V2_MIRROR_CACHE.get(key)
    if cached is not None:
        return cached

    # Frame layout (71D straight-line OR 72D SE(2) tracking):
    #   0..11:  q_tendon (12)      -> swap pairs
    #   12..23: dq_tendon (12)     -> swap pairs
    #   24..35: q_err (12)         -> swap pairs
    #   36..40: q_yaw (5)          -> sign -1
    #   41..45: dq_yaw (5)         -> sign -1
    #   46..48: head_gyro (3)      -> signs (-1, +1, -1)
    #   49..51: head_proj_g (3)    -> signs (+1, -1, +1)
    #   52..63: prev_act_ten (12)  -> swap pairs
    #   64..68: prev_act_yaw (5)   -> sign -1
    #   71D cmd 69..70: [v_cmd, y_err]               -> signs (+1, -1)
    #   72D cmd 69..71: [vx_cmd, wz_cmd, stop_flag]  -> signs (+1, -1, +1)
    f_dim = int(frame_size)
    if f_dim not in (71, 72):
        raise ValueError(f'Expected frame_size 71 or 72, got {f_dim}')
    obs_p = list(range(f_dim))
    obs_s = [1.0] * f_dim
    for base in (0, 12, 24, 52):
        for i, j in enumerate(_V2_TENDON_SWAP_12):
            obs_p[base + i] = base + j
    for base, count in ((36, 5), (41, 5), (64, 5)):
        for k in range(count):
            obs_s[base + k] = -1.0
    obs_s[46] = -1.0  # wx
    obs_s[48] = -1.0  # wz
    obs_s[50] = -1.0  # proj_g_y
    obs_s[70] = -1.0  # y_err (71D) or wz_cmd (72D)

    # 17D action/latent layout: 0..11 tendon pairs, 12..16 yaw signs
    lat_p = list(_V2_TENDON_SWAP_12) + [12, 13, 14, 15, 16]
    lat_s = [1.0] * 12 + [-1.0] * 5

    # 7D est_target layout: [vx, vy, wz, rut, yaw_head_or_mean_q_yaw, rolling, slip]
    # 11D adds even-symmetric [roll_front, roll_rear, slip_front, slip_rear]
    est_base = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]
    est_s = est_base + [1.0] * max(0, int(est_size) - 7)

    # Privileged layout (20 + n_terrains [+ extra_priv even front/rear features]):
    #   0..6: est_base (7)                -> est_base
    #   7..(7+n_t-1): terrain_weights     -> +1
    #   ..(+5): physical scalars (5)      -> +1
    #   ..(+4): [vx, vy, y_com, yaw] or [vx_err, vy, wz_err, long_wz] -> (+1, -1, -1, -1)
    #   ..(+4): [rut, tension, up_z, fz]  -> +1
    #   ..(+extra_priv): front/rear feats -> +1
    priv_s = est_base + [1.0] * (5 + int(n_terrains)) + [1.0, -1.0, -1.0, -1.0] + [1.0] * (4 + max(0, int(extra_priv)))

    tbl = (
        torch.tensor(obs_p, device=dev, dtype=torch.long),
        torch.tensor(obs_s, device=dev, dtype=torch.float32),
        torch.tensor(priv_s, device=dev, dtype=torch.float32),
        torch.tensor(est_s, device=dev, dtype=torch.float32),
        torch.tensor(lat_p, device=dev, dtype=torch.long),
        torch.tensor(lat_s, device=dev, dtype=torch.float32),
    )
    _V2_MIRROR_CACHE[key] = tbl
    return tbl


def mirror_v2_batch(
    obs: torch.Tensor,
    priv: torch.Tensor,
    est_tgt: torch.Tensor,
    latent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact left-right Z2 reflection for 71D/72D v2 actor observations and 7D/11D est targets."""
    est_size = int(est_tgt.shape[-1])
    extra_priv = 10 if est_size == 11 else 0
    n_terrains = max(1, int(priv.shape[-1]) - 20 - extra_priv)
    obs_p, obs_s, priv_s, est_s, lat_p, lat_s = _get_v2_mirror_tables(
        obs.device,
        n_terrains=n_terrains,
        est_size=est_size,
        extra_priv=extra_priv,
        frame_size=int(obs.shape[-1]),
    )
    m_obs = obs.index_select(-1, obs_p) * obs_s.to(dtype=obs.dtype)
    m_priv = priv * priv_s.to(dtype=priv.dtype)
    m_est = est_tgt * est_s.to(dtype=est_tgt.dtype)
    m_lat = latent.index_select(-1, lat_p) * lat_s.to(dtype=latent.dtype)
    return m_obs, m_priv, m_est, m_lat


def extract_est_latent(model: ProprioceptiveEstimatorActorCritic, obs_seq: torch.Tensor) -> torch.Tensor:
    """Return 128D penultimate EstNet hidden features for terrain latent analysis."""
    seq_n = model.obs_norm(obs_seq)
    enc = model._encode_seq(seq_n, model.est_tcn)
    x = enc
    for layer in list(model.est_mlp.children())[:-1]:
        x = layer(x)
    return x


def compute_gait_metrics(q_tendon_deg: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Compute dominant peristaltic frequency (Hz) and mean half-stroke amplitude (deg)."""
    if q_tendon_deg.shape[0] < 8:
        return 0.0, 0.0
    sig = q_tendon_deg - q_tendon_deg.mean(axis=0, keepdims=True)
    amp_deg = float(np.sqrt(2.0 * np.mean(sig * sig)))
    spec = np.abs(np.fft.rfft(sig, axis=0)).mean(axis=1)
    freqs = np.fft.rfftfreq(sig.shape[0], d=float(dt_s))
    valid = freqs >= 0.25
    if not np.any(valid):
        return 0.0, amp_deg
    idx = int(np.argmax(spec[valid]))
    dom_freq = float(freqs[valid][idx])
    return dom_freq, amp_deg


class V2MultiTerrainRLEnv:
    """Batch-parallel GPU environment for 6-segment ``integrated_head_v2`` across 5 terrains."""

    frame_size: int = 71
    history_len: int = 24
    action_size: int = 17
    est_size: int = 7
    privileged_size: int = 25

    def __init__(
        self,
        n: int = 256,
        *,
        device: str | torch.device = 'cuda',
        episode_seconds: float = 16.0,
        policy_dt_s: float = 0.06,
        sensor_dt_s: float = 0.02,
        physics_dt_s: float = 0.001,
        action_mode: str = 'delta',
        delta_step_scale: float = 0.45,
        yaw_action_limit_deg: float = 29.0,
        reward_mode: str = 'min_cot',
        terrain_names: tuple[str, ...] | None = None,
        rigid_only: bool = False,
        domain_rand: bool = True,
        noise: bool = True,
        seed: int = 2026,
        dr_mode: str | None = None,
        dr_cfg: DomainRandConfig | None = None,
        heterogeneous_train: bool = False,
        per_plate_spatial: bool = True,
        segmented_est: bool = False,
        physics_backend: str = 'gpu_core',
        use_lidar: bool = False,
        compound_obstacles: bool = False,
        lidar_grid_shape: tuple[int, int] = (12, 8),
        tracking_mode: bool = False,
        vx_min_m_s: float = 0.06,
        vx_max_m_s: float = 0.25,
        wz_max_rad_s: float = 0.32,
        stop_fraction: float = 0.16,
        straight_fraction: float = 0.30,
        cmd_switch_s: float = 4.0,
    ) -> None:
        if physics_backend not in ('gpu_core', 'rom_hyper'):
            raise ValueError(f"physics_backend must be 'gpu_core' or 'rom_hyper', got {physics_backend!r}")
        self.physics_backend = str(physics_backend)
        self.n = int(n)
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.physics_backend == 'rom_hyper' else torch.float64
        self.use_lidar = bool(use_lidar)
        self.compound_obstacles = bool(compound_obstacles)
        self.lidar_grid_shape: tuple[int, int] = (int(lidar_grid_shape[0]), int(lidar_grid_shape[1]))
        self.tracking_mode = bool(tracking_mode)
        self.frame_size = 72 if self.tracking_mode else 71
        self.vx_min_m_s = float(vx_min_m_s)
        self.vx_max_m_s = float(vx_max_m_s)
        self.wz_max_rad_s = float(wz_max_rad_s)
        self.vx_scale = max(0.05, self.vx_max_m_s) if self.tracking_mode else 0.25
        self.wz_scale = max(0.10, self.wz_max_rad_s) if self.tracking_mode else 0.50
        self.stop_fraction = float(stop_fraction)
        self.straight_fraction = float(straight_fraction)
        self.cmd_switch_s = float(cmd_switch_s)
        self.policy_dt = float(policy_dt_s)
        self.sensor_dt = float(sensor_dt_s)
        self.physics_dt = float(physics_dt_s)
        self.action_mode = str(action_mode)
        self.delta_step_scale = float(delta_step_scale)
        self.yaw_action_limit_deg = float(yaw_action_limit_deg)
        self.reward_mode = str(reward_mode)
        self.terrain_names: tuple[str, ...] = tuple(V2_TERRAIN_NAMES if terrain_names is None else terrain_names)
        self.n_terrains: int = len(self.terrain_names)
        self.segmented_est = bool(segmented_est)
        self.est_size = 11 if self.segmented_est else 7
        self.privileged_size = (30 if self.segmented_est else 20) + self.n_terrains
        self.rigid_only = bool(rigid_only)
        self.heterogeneous_train = bool(heterogeneous_train)
        self.per_plate_spatial = bool(per_plate_spatial)
        if dr_mode is None:
            self.dr_mode = 'terrain_only' if domain_rand else 'none'
        else:
            if dr_mode not in ('none', 'terrain_only', 'full'):
                raise ValueError(f"dr_mode must be 'none', 'terrain_only', or 'full', got {dr_mode!r}")
            self.dr_mode = str(dr_mode)
        self.domain_rand = (self.dr_mode != 'none')
        self.dr_cfg: DomainRandConfig = (
            DomainRandConfig.v9_needle_clutch(enabled=(self.dr_mode == 'full'))
            if dr_cfg is None else dr_cfg
        )
        self._dr_scale: float = 1.0
        self.steps_per_tick = max(1, round(self.sensor_dt / self.physics_dt))
        self.ticks_per_action = max(1, round(self.policy_dt / self.sensor_dt))
        self.episode_steps = max(1, round(float(episode_seconds) / self.policy_dt))
        self._sw_lo = max(10, round(3.0 / self.policy_dt))
        self._sw_hi = max(self._sw_lo + 2, round(4.5 / self.policy_dt))
        self.noise = bool(noise)

        manifest, _ = _load_v2_assets()
        self.manifest = manifest
        base_hw = _make_v2_hardware(manifest)
        self.hw: HardwareConfig = replace(
            base_hw,
            contact_model='arpc_soft_soil',
            implicit_contact=True,
            servo_slew_rad_s=6.0,
            servo_filter_tau_s=0.045,
            yaw_slew_rad_s=5.0,
            yaw_filter_tau_s=0.050,
            yaw_action_limit_deg=self.yaw_action_limit_deg,
        )

        if self.physics_backend == 'rom_hyper':
            self.core = RomHyperCore(
                count=6,
                batch=self.n,
                dt=self.physics_dt,
                device=self.device,
                dtype=torch.float32,
                ground_contact=True,
                inputs_dir=V2_MESH_DIR,
                hardware=self.hw,
                tangent_interval=4,
            )
        else:
            self.core = GPUCore(
                count=6,
                batch=self.n,
                dt=self.physics_dt,
                device=self.device,
                dtype=self.dtype,
                ground_contact=True,
                plate_solver='fused_cuda' if self.device.type == 'cuda' else 'segment_lu',
                inputs_dir=V2_MESH_DIR,
                hardware=self.hw,
                elements_per_strip=8,
            )
        self._active_plates_t = torch.tensor((0, 2, 4, 6, 8, 10, 11), device=self.device, dtype=torch.long)
        self._front_plates_t = torch.tensor((8, 10, 11), device=self.device, dtype=torch.long)
        self._rear_plates_t = torch.tensor((0, 2, 4), device=self.device, dtype=torch.long)
        self._align_cad_mounts_and_rest(manifest)

        self.lidar_sensor: V2Mid360HeightmapSensor | None = None
        self.last_heightmap: torch.Tensor | None = None
        if self.use_lidar:
            self.lidar_sensor = V2Mid360HeightmapSensor(
                grid_shape=self.lidar_grid_shape,
                x_range=(0.12, 1.44),
                y_half=0.42,
                wheel_bot_z_rel_plate_m=float(manifest['wheel_bot_z_rel_plate_m']),
                device=self.device,
                dtype=torch.float32,
            )
            self.last_heightmap = torch.zeros(
                (self.n, 1, self.lidar_grid_shape[0], self.lidar_grid_shape[1]),
                device=self.device,
                dtype=torch.float32,
            )

        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.profile_mat = torch.tensor(
            [V2_TERRAIN_PROFILES[k] for k in self.terrain_names],
            device=self.device,
            dtype=self.dtype,
        )  # [n_terrains, 9]
        self.rigid_profile = torch.tensor(RIGID_FLOOR_PROFILE, device=self.device, dtype=self.dtype)

        # Actuator mapping scales
        self.ten_neutral = float(self.hw.servo_neutral_deg) * math.pi / 180.0
        self.ten_span = math.radians(64.0)
        self.ten_lo = math.radians(max(float(self.hw.servo_min_deg), 4.0))
        self.ten_hi = math.radians(min(float(self.hw.servo_max_deg), 176.0))
        self.yaw_span = math.radians(float(self.hw.yaw_action_limit_deg))

        self.servo_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.servo_filter_tau_s, 1e-4))
        self.servo_slew = self.hw.servo_slew_rad_s * self.sensor_dt
        self.yaw_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.yaw_filter_tau_s, 1e-4))
        self.yaw_slew = self.hw.yaw_slew_rad_s * self.sensor_dt

        # Cached nominal actuator limits for full DR ramping
        self._base_servo_tlim = float(self.hw.servo_torque_limit_nm)
        self._base_servo_slim = float(self.hw.servo_speed_limit_rad_s)
        self._base_yaw_tlim = float(self.hw.yaw_torque_limit_nm)
        self._base_yaw_slim = float(self.hw.yaw_speed_limit_rad_s)
        self._base_yaw_kp = float(self.hw.yaw_kp_nm_rad)
        self._base_yaw_kd = float(self.hw.yaw_kd_nms_rad)

        # Per-env actuator filter/slew, latency ring buffer, sensor/IMU biases & push cadence
        self.servo_gain_env = torch.full((self.n, 1), self.servo_gain, device=self.device, dtype=self.dtype)
        self.servo_slew_env = torch.full((self.n, 1), self.servo_slew, device=self.device, dtype=self.dtype)
        self.yaw_gain_env = torch.full((self.n, 1), self.yaw_gain, device=self.device, dtype=self.dtype)
        self.yaw_slew_env = torch.full((self.n, 1), self.yaw_slew, device=self.device, dtype=self.dtype)

        self._delay_slots = max(1, int(self.dr_cfg.max_action_delay_ticks)) + 1
        self._ten_delay_buf = torch.full((self.n, self._delay_slots, 12), self.ten_neutral, device=self.device, dtype=self.dtype)
        self._yaw_delay_buf = torch.zeros((self.n, self._delay_slots, 5), device=self.device, dtype=self.dtype)
        self._action_delay_ticks = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self._env_arange = torch.arange(self.n, device=self.device, dtype=torch.long)
        self._delay_ptr = 0

        self._ten_bias = torch.zeros((self.n, 12), device=self.device, dtype=self.dtype)
        self._yaw_bias = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        self._gyro_bias = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self._imu_tilt_R = torch.eye(3, device=self.device, dtype=self.dtype).unsqueeze(0).repeat(self.n, 1, 1)
        self._push_steps = max(1, round(self.dr_cfg.push_interval_s / self.policy_dt)) if self.dr_cfg.push_interval_s > 0 else 0

        # Mode & terrain switch scheduling (incl. per-plate spatial crossing curriculum)
        self.terrain_id = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.terrain_weights = torch.zeros((self.n, self.n_terrains), device=self.device, dtype=self.dtype)
        self.terrain_weights[:, 0] = 1.0
        self.plate_terrain_weights = torch.zeros((self.n, 12, self.n_terrains), device=self.device, dtype=self.dtype)
        self.plate_terrain_weights[:, :, 0] = 1.0
        self.switch_env = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.next_switch_step = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.spatial_cross_env = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self._sc_tids = torch.zeros((self.n, 3), device=self.device, dtype=torch.long)
        self._sc_bounds = torch.zeros((self.n, 2), device=self.device, dtype=self.dtype)
        self.dr_terr_scale = torch.ones((self.n, 9), device=self.device, dtype=self.dtype)
        self.spatial_zone_bounds: tuple[float, ...] | None = None
        self.forced_terrain_id: int | None = None

        # Telemetry & stateful filters
        self.step_count = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.prev_action = torch.zeros((self.n, self.action_size), device=self.device, dtype=self.dtype)
        self.prev_ten = torch.full((self.n, 12), self.ten_neutral, device=self.device, dtype=self.dtype)
        self.prev_yaw = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        self.dq_ten = torch.zeros((self.n, 12), device=self.device, dtype=self.dtype)
        self.dq_yaw = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        self.servo_des = torch.full((self.n, 12), self.ten_neutral, device=self.device, dtype=self.dtype)
        self.yaw_des = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        self.prev_com = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.filt_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.last_vx = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_vy = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_slip_ratio = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_slip_front = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_slip_rear = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_roll_front = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_roll_rear = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_rut_m = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_power_w = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.v_cmd = torch.full((self.n,), 0.22, device=self.device, dtype=self.dtype)
        self.cmd = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.cmd[:, 0] = 0.18
        self.cmd_switch_step = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self._cmd_lo = max(4, round((0.8 * self.cmd_switch_s) / self.policy_dt))
        self._cmd_hi = max(self._cmd_lo + 2, round((1.2 * self.cmd_switch_s) / self.policy_dt))
        self.forced_cmd: torch.Tensor | None = None
        self._cmd_target = self.cmd.clone()
        self._smooth_cmd_env = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.long_filt_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.long_mean_yaw = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        self._track_ramp: float = 1.0
        self.history = torch.zeros((self.n, self.history_len, self.frame_size), device=self.device, dtype=torch.float32)
        self._hist_tmp = torch.zeros_like(self.history)
        self._branchless_done_reset = False

        self.reset()

    def _align_cad_mounts_and_rest(self, manifest: dict[str, Any]) -> None:
        c = self.core
        inter_gap = float(manifest.get('inter_gap_m', 0.0745))
        c.connector_arm = c.tensor([-inter_gap, 0.0, 0.0])
        c.anchors[:, 0] = -0.004
        c.guides[:, 0] = 0.0
        c.env_dynamics[:, 4] = float(self.hw.tendon_slack_m)

        # Match exact CAD wheel contact bottom (-0.07823 m) with calibrated wheel_radius_m (0.0115 m).
        # [P1-4] Architectural note: RL env rigidly mounts the 12 wheels on even plates (omitting spring-steel
        # mid-node vertical suspension present in integrated_head_v2.py) to preserve fused_cuda CUDA Graph throughput;
        # lateral position uses symmetric mean wheel_track_half_y_m=0.02748 vs CAD L/R dy=1.847 mm, dz=0.766 mm.
        wheel_r = float(self.hw.wheel_radius_m)
        caster_r = float(manifest.get('front_caster_radius_m', V2_CASTER_RADIUS_M))
        z_mount = float(manifest['wheel_bot_z_rel_plate_m']) + wheel_r
        y_half = float(manifest.get('wheel_track_half_y_m', 0.02748))
        new_mounts = torch.zeros((12, 2, 3), device=self.device, dtype=self.dtype)
        for p in range(11):
            if p % 2 == 0:
                new_mounts[p, 0] = c.tensor([-0.0425, +y_half, z_mount])
                new_mounts[p, 1] = c.tensor([-0.0425, -y_half, z_mount])
            else:
                # Park unused odd-plate mounts above ground so only the 12 real wheels + 2 casters contact
                new_mounts[p, 0] = c.tensor([0.0, +y_half, 0.50])
                new_mounts[p, 1] = c.tensor([0.0, -y_half, 0.50])
        # Head PA12 integrated bracket twin CY-15A omni ball casters (p=11, r=0.0079375 m)
        casters = manifest.get(
            'front_casters_rel_p11_m',
            [[-0.11120, 0.03000, -0.070607], [-0.11120, -0.03000, -0.070607]],
        )
        bot_front = float(manifest.get('front_caster_bot_z_rel_plate_m', manifest['wheel_bot_z_rel_plate_m']))
        use_per_plate_overrides = (
            self.physics_backend != 'rom_hyper'
            and hasattr(c, 'caster_plate_mask')
        )
        if use_per_plate_overrides:
            # Exact caster sphere radius (0.0079375 m), bidirectional free rolling (clutch exemption,
            # rolling=0.005 < mu=0.015), parked odd-plate wheel masking, and exact 6x6 spatial CoM inertia
            # (alpha==0 in free fall) across both segment_lu and fused_cuda V3 73/36 ABI.
            z_front = bot_front + caster_r
            c.caster_plate_mask.zero_()
            c.caster_plate_mask[11] = True
            c.caster_radius = caster_r
            radii = torch.full((12,), wheel_r, device=self.device, dtype=self.dtype)
            radii[11] = caster_r
            c.plate_wheel_radii = radii
            c.plate_inertia_per_plate = compute_v2_plate_inertia_diag(c.plate_masses_base[None], c.plate_inertia_diag)[0]
            com_off = torch.zeros((12, 3), device=self.device, dtype=self.dtype)
            com_off[0, 0] = V2_OVERHANG_COM_X_M[0]
            com_off[11, 0] = V2_OVERHANG_COM_X_M[1]
            c.plate_com_offsets = com_off
            has_wh = torch.zeros((12,), device=self.device, dtype=torch.bool)
            has_wh[[0, 2, 4, 6, 8, 10, 11]] = True
            c.plate_has_wheel = has_wh
        else:
            # Scalar wheel_radius backend (rom_hyper) keeps contact bottom at exact -0.078545 m.
            z_front = bot_front + wheel_r
        new_mounts[11, 0] = c.tensor([float(casters[0][0]), float(casters[0][1]), z_front])
        new_mounts[11, 1] = c.tensor([float(casters[1][0]), float(casters[1][1]), z_front])
        c.mounts.copy_(new_mounts)
        self._horn_r = float(getattr(c, 'horn_radius', 0.0250))
        self._guide_d = float(getattr(c, 'guide_dist', 0.0360))
        self._crank_mode = bool(getattr(c, 'tendon_crank_mode', True))
        self._neutral_ref_rad = float(getattr(c, 'tendon_neutral_ref_rad', 0.0))
        if self.physics_backend == 'rom_hyper':
            # Lumped-mass ROM plate_masses already include the segment spring-steel strip mass!
            self._strip_mass_kg = 0.0
        elif hasattr(c, 'lengths') and hasattr(c, 'parameters'):
            area_s = float(c.parameters['strip_width_m']) * float(c.parameters['strip_thickness_m'])
            self._strip_mass_kg = float(c.lengths.sum().item()) * area_s * float(c.parameters['steel_density_kg_m3'])
        else:
            # Exact nominal V2 48-strip steel mass fallback (kg)
            self._strip_mass_kg = 0.167363
        if hasattr(c, '_mounts_c'):
            c._mounts_c = c.mounts.contiguous()
            c._anchors_c = c.anchors.contiguous()
            c._guides_c = c.guides.contiguous()
        if hasattr(c, 'refresh_static_consts'):
            c.refresh_static_consts()

        # Shift rest elevation so wheels rest cleanly on z = 0 without initial drop shock
        rest_bot_z = float(c.rest[0, 0, 2].item()) + float(manifest['wheel_bot_z_rel_plate_m'])
        c.rest[..., 2].add_(-rest_bot_z)
        c.x.copy_(c.rest)

        # Neutral tendon pre-tension settle for clean initial posture.
        # On CPU, PyTorch OpenMP spin-waits thrash ~38x slower on tiny batched 6x6 inv_ex solves.
        c.target.fill_(math.radians(float(self.hw.servo_neutral_deg)))
        c.servo.copy_(c.target)
        _prev_threads = torch.get_num_threads() if self.device.type == 'cpu' else 0
        if _prev_threads > 1:
            torch.set_num_threads(1)
        try:
            for _ in range(80):
                if self.physics_backend == 'rom_hyper':
                    c.advance_steps(self.steps_per_tick, flat_no_pipe=False)
                else:
                    c.advance_steps(self.steps_per_tick)
                _apply_overhang_gravity_torques(c, self.sensor_dt)
        finally:
            if _prev_threads > 1:
                torch.set_num_threads(_prev_threads)
        c.v.zero_()
        c.spin.zero_()
        c.angle.zero_()
        c.memory.zero_()
        c.ratchet_play.zero_()
        c.soil_sinkage.zero_()
        # Store single settled template centered at (0, 0) in XY with wheel_bot ~ 0
        self._settled_x0 = c.x[0].clone()
        self._x_ref0 = float(self._settled_x0[:, 0].mean().item())
        self._settled_ten0 = c.tension[0].clone()
        if self.device.type == 'cuda' and c.plate_solver == 'fused_cuda':
            c.capture(self.steps_per_tick)

    @property
    def env_weight_n(self) -> torch.Tensor:
        """Live per-env total robot weight (N), tracking plate_masses, mass_scale, strip mass, and gravity_z."""
        c = self.core
        g_abs = abs(safe_core_gravity_z(c))
        m_plates = (c.plate_masses * c.mass_scale[:, None]).sum(dim=-1)
        return ((m_plates + self._strip_mass_kg) * max(g_abs, 1e-6)).clamp_min(1e-4)

    def set_dr_scale(self, alpha: float) -> None:
        """Set linear DR curriculum ramp factor in [0.0, 1.0]."""
        self._dr_scale = max(0.0, min(1.0, float(alpha)))

    def set_track_ramp(self, alpha: float) -> None:
        """Set linear tracking curriculum ramp factor in [0.0, 1.0]."""
        self._track_ramp = max(0.0, min(1.0, float(alpha)))

    def set_command(
        self,
        vx_cmd: float | torch.Tensor,
        wz_cmd: float | torch.Tensor,
        stop_flag: float | torch.Tensor = 0.0,
    ) -> None:
        """Pin deterministic ``[vx_cmd, wz_cmd, stop_flag]`` commands for evaluation or path following."""
        vx_t = torch.as_tensor(vx_cmd, device=self.device, dtype=self.dtype)
        wz_t = torch.as_tensor(wz_cmd, device=self.device, dtype=self.dtype)
        st_t = torch.as_tensor(stop_flag, device=self.device, dtype=self.dtype)
        if vx_t.ndim == 0:
            vx_t = vx_t.expand(self.n)
        if wz_t.ndim == 0:
            wz_t = wz_t.expand(self.n)
        if st_t.ndim == 0:
            st_t = st_t.expand(self.n)
        cmd = torch.stack((vx_t, wz_t, st_t), dim=-1).clone()
        self.forced_cmd = cmd
        self.cmd.copy_(cmd)
        self._cmd_target.copy_(cmd)
        self._smooth_cmd_env.fill_(False)

    def clear_forced_command(self) -> None:
        self.forced_cmd = None

    def _sample_commands(self, mask: torch.Tensor) -> None:
        if self.forced_cmd is not None:
            self.cmd.copy_(torch.where(mask[:, None], self.forced_cmd, self.cmd))
            self._cmd_target.copy_(self.cmd)
            self._smooth_cmd_env.fill_(False)
            return
        if not self.tracking_mode:
            return
        ramp = float(self._track_ramp)
        wz_lim = 0.10 + (self.wz_max_rad_s - 0.10) * ramp
        stop_p = self.stop_fraction

        is_stop = torch.rand((self.n,), generator=self.rng, device=self.device) < stop_p
        vx = self._rand_u((self.n,), self.vx_min_m_s, self.vx_max_m_s)
        vx = torch.where(is_stop, torch.zeros_like(vx), vx)
        straight = torch.rand((self.n,), generator=self.rng, device=self.device) < self.straight_fraction
        raw_wz = self._rand_u((self.n,), -wz_lim, wz_lim)
        max_feas_wz = torch.minimum(torch.full_like(vx, wz_lim), 2.5 * vx)
        raw_wz = torch.clamp(raw_wz, -max_feas_wz, max_feas_wz)
        wz = torch.where(is_stop | straight, torch.zeros_like(raw_wz), raw_wz)
        new_cmd = torch.stack((vx, wz, is_stop.to(self.dtype)), dim=-1)

        is_smooth = (~is_stop) & (torch.rand((self.n,), generator=self.rng, device=self.device) < 0.35)
        self._smooth_cmd_env.copy_(torch.where(mask, is_smooth, self._smooth_cmd_env))
        self._cmd_target.copy_(torch.where(mask[:, None], new_cmd, self._cmd_target))
        snap_mask = mask & ((~is_smooth) | (self.step_count == 0) | (self.cmd[:, 2] > 0.5))
        self.cmd.copy_(torch.where(snap_mask[:, None], new_cmd, self.cmd))

        sw_gap_step = torch.randint(self._cmd_lo, self._cmd_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
        sm_lo = max(4, round(1.4 / self.policy_dt))
        sm_hi = max(sm_lo + 2, round(2.4 / self.policy_dt))
        sw_gap_sm = torch.randint(sm_lo, sm_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
        sw_gap = torch.where(is_smooth, sw_gap_sm, sw_gap_step)
        self.cmd_switch_step.copy_(torch.where(mask, self.step_count + sw_gap, self.cmd_switch_step))

    @staticmethod
    def _compute_body_velocity(x_before: torch.Tensor, x_after: torch.Tensor, dt: float) -> torch.Tensor:
        """SE(2)-invariant body-frame velocity ``[vx_body, vy_body, wz_body]`` from plate poses."""
        axis0 = x_before[:, 11, :2] - x_before[:, 0, :2]
        axis1 = x_after[:, 11, :2] - x_after[:, 0, :2]
        axis0 = axis0 / axis0.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        axis1 = axis1 / axis1.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        fwd = axis0 + axis1
        fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        left = torch.stack((-fwd[:, 1], fwd[:, 0]), dim=-1)
        vel_xy = (x_after[:, :12, :2].mean(dim=1) - x_before[:, :12, :2].mean(dim=1)) / dt
        vx_body = (vel_xy * fwd).sum(dim=-1)
        vy_body = (vel_xy * left).sum(dim=-1)
        wz_body = torch.atan2(
            axis0[:, 0] * axis1[:, 1] - axis0[:, 1] * axis1[:, 0],
            (axis0 * axis1).sum(dim=-1),
        ) / dt
        return torch.stack((vx_body, vy_body, wz_body), dim=-1)

    def set_spatial_zones(self, zone_bounds_x: tuple[float, ...] | None) -> None:
        """Enable deterministic X-axis spatial zones (3 bounds for 4-zone, or 4 bounds for 5-zone)."""
        self.spatial_zone_bounds = zone_bounds_x

    def set_forced_terrain(self, terrain_name: str | None) -> None:
        if terrain_name is None:
            self.forced_terrain_id = None
        else:
            self.forced_terrain_id = self.terrain_names.index(terrain_name)

    def get_heightmap(self) -> torch.Tensor:
        if self.last_heightmap is None:
            return torch.zeros(
                (self.n, 1, self.lidar_grid_shape[0], self.lidar_grid_shape[1]),
                device=self.device,
                dtype=torch.float32,
            )
        return self.last_heightmap.clone()

    def _update_heightmap(self) -> None:
        if self.lidar_sensor is not None and self.last_heightmap is not None:
            hm = self.lidar_sensor.sense(
                self.core.x[:, 11, :7],
                self.core.ground_geom,
                self.core.obs_field,
                noise=self.noise,
                rng=self.rng,
            )
            self.last_heightmap.copy_(hm)

    def set_deterministic_compound_course(self) -> None:
        """Set reproducible geometric curb + staggered boulders + pothole ahead of the settled head."""
        x_h0 = float(self._settled_x0[11, 0].item())
        obs = torch.zeros((self.n, 16), device=self.device, dtype=self.dtype)
        # Slot 0: low plateau/curb (+2.6 cm)
        obs[:, 0] = 0.026
        obs[:, 1] = x_h0 - 0.55
        obs[:, 2] = x_h0 - 1.35
        obs[:, 3] = 24.0
        # Slot 1: boulder mound (+3.8 cm) slightly left
        r1 = 0.13
        obs[:, 4] = 0.038
        obs[:, 5] = x_h0 - 0.85
        obs[:, 6] = 0.10
        obs[:, 7] = 0.5 / (r1 * r1)
        # Slot 2: boulder mound (+3.6 cm) staggered right
        r2 = 0.13
        obs[:, 8] = 0.036
        obs[:, 9] = x_h0 - 1.55
        obs[:, 10] = -0.11
        obs[:, 11] = 0.5 / (r2 * r2)
        # Slot 3: shallow pothole (-2.2 cm)
        r3 = 0.14
        obs[:, 12] = -0.022
        obs[:, 13] = x_h0 - 2.00
        obs[:, 14] = 0.05
        obs[:, 15] = 0.5 / (r3 * r3)
        self.core.obs_field.copy_(obs)
        self._update_heightmap()

    def _sample_obs_field(self, mask: torch.Tensor) -> None:
        m2 = mask[:, None]
        if self.compound_obstacles and (not self.rigid_only):
            x_h0 = float(self._settled_x0[11, 0].item())
            obs_new = torch.zeros((self.n, 16), device=self.device, dtype=self.dtype)
            # Slot 0: plateau/curb
            obs_new[:, 0] = self._rand_u((self.n,), 0.020, 0.036)
            xs0 = x_h0 - self._rand_u((self.n,), 0.45, 0.85)
            xe0 = xs0 - self._rand_u((self.n,), 0.55, 0.90)
            obs_new[:, 1] = xs0
            obs_new[:, 2] = xe0
            obs_new[:, 3] = 24.0
            # Slot 1: boulder 1
            r1 = self._rand_u((self.n,), 0.10, 0.16)
            cy1 = self._rand_u((self.n,), -0.22, 0.22)
            obs_new[:, 4] = self._rand_u((self.n,), 0.025, 0.045)
            obs_new[:, 5] = x_h0 - self._rand_u((self.n,), 0.55, 1.15)
            obs_new[:, 6] = cy1
            obs_new[:, 7] = 0.5 / (r1 * r1)
            # Slot 2: boulder 2 (staggered opposite side)
            r2 = self._rand_u((self.n,), 0.10, 0.16)
            sgn1 = torch.where(cy1 >= 0.0, torch.ones_like(cy1), -torch.ones_like(cy1))
            obs_new[:, 8] = self._rand_u((self.n,), 0.025, 0.045)
            obs_new[:, 9] = x_h0 - self._rand_u((self.n,), 1.20, 1.95)
            obs_new[:, 10] = -sgn1 * self._rand_u((self.n,), 0.06, 0.22)
            obs_new[:, 11] = 0.5 / (r2 * r2)
            # Slot 3: pothole or mound 3
            r3 = self._rand_u((self.n,), 0.11, 0.17)
            obs_new[:, 12] = self._rand_u((self.n,), -0.026, 0.036)
            obs_new[:, 13] = x_h0 - self._rand_u((self.n,), 1.65, 2.35)
            obs_new[:, 14] = self._rand_u((self.n,), -0.20, 0.20)
            obs_new[:, 15] = 0.5 / (r3 * r3)
            self.core.obs_field.copy_(torch.where(m2, obs_new, self.core.obs_field))
        else:
            self.core.obs_field.masked_fill_(m2, 0.0)

    def _clamp_profile_9(self, p: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            p[..., 0].clamp(0.005, 0.42),
            p[..., 1].clamp(3.5e3, 2.5e5),
            p[..., 2].clamp(1.0, 7.0),
            p[..., 3].clamp(0.0, 1200.0),
            p[..., 4].clamp(0.02, 1.65),
            p[..., 5].clamp(0.20, 1.05),
            p[..., 6].clamp(0.0, 0.010),
            p[..., 7].clamp(4.0, 40.0),
            p[..., 8].clamp(4.0, 40.0),
        ), dim=-1)

    def _apply_front_caster_override(self, p_plate: torch.Tensor) -> torch.Tensor:
        """Override plate 11 (twin front CY-15A ball casters) to low isotropic friction."""
        out = p_plate.clone()
        out[:, 11, 0] = 0.015  # rolling resistance
        out[:, 11, 3] = 0.0    # rut_lat_k
        out[:, 11, 4] = 1.0    # mu_lat_ratio (isotropic)
        out[:, 11, 5] = 0.015  # Coulomb mu
        return out

    def _apply_terrain_profile(self, weights: torch.Tensor, env_mask: torch.Tensor | None = None) -> None:
        """Apply homogeneous convex terrain mixture ``[B, n_terrains]`` (or ideal rigid floor when ``rigid_only``)."""
        if self.rigid_only:
            p = self.rigid_profile[None, :].expand(self.n, -1)
        else:
            p = weights @ self.profile_mat
            if self.domain_rand:
                p = p * self.dr_terr_scale
        p_c = self._clamp_profile_9(p)
        p_b = self._apply_front_caster_override(p_c[:, None, :].expand(-1, 12, -1))
        w_b = weights[:, None, :].expand(-1, 12, -1)
        if env_mask is None:
            self.terrain_weights.copy_(weights)
            self.plate_terrain_weights.copy_(w_b)
            self.core.plate_terrain.copy_(p_b)
            self.core.use_plate_terrain.fill_(True)
            self.core.env_terrain.copy_(p_c[:, 0:5])
            self.core.wheel_mu[:, 0, 0].copy_(p_c[:, 5])
            self.core.ground_geom[:, 2:5].copy_(p_c[:, 6:9])
            self.last_roll_front.copy_(p_c[:, 0])
            self.last_roll_rear.copy_(p_c[:, 0])
        else:
            m2 = env_mask[:, None]
            m3 = env_mask[:, None, None]
            self.terrain_weights.copy_(torch.where(m2, weights, self.terrain_weights))
            self.plate_terrain_weights.copy_(torch.where(m3, w_b, self.plate_terrain_weights))
            self.core.plate_terrain.copy_(torch.where(m3, p_b, self.core.plate_terrain))
            self.core.use_plate_terrain.masked_fill_(env_mask, True)
            self.core.env_terrain.copy_(torch.where(m2, p_c[:, 0:5], self.core.env_terrain))
            self.core.wheel_mu[:, 0, 0].copy_(torch.where(env_mask, p_c[:, 5], self.core.wheel_mu[:, 0, 0]))
            self.core.ground_geom[:, 2:5].copy_(torch.where(m2, p_c[:, 6:9], self.core.ground_geom[:, 2:5]))
            self.last_roll_front.copy_(torch.where(env_mask, p_c[:, 0], self.last_roll_front))
            self.last_roll_rear.copy_(torch.where(env_mask, p_c[:, 0], self.last_roll_rear))

    def _apply_plate_terrain_profile(self, plate_weights: torch.Tensor, env_mask: torch.Tensor | None = None) -> None:
        """Apply true per-plate heterogeneous terrain mixture ``[B, 12, n_terrains]``."""
        if self.rigid_only:
            p_plate = self.rigid_profile[None, None, :].expand(self.n, 12, -1)
        else:
            p_plate = torch.einsum('bpk,kd->bpd', plate_weights, self.profile_mat)
            if self.domain_rand:
                p_plate = p_plate * self.dr_terr_scale[:, None, :]
        p_c = self._clamp_profile_9(p_plate)
        p_mean = p_c[:, :11, :].mean(dim=1)
        w_mean = plate_weights.mean(dim=1)
        roll_f = p_c[:, 8:11, 0].mean(dim=1)
        roll_r = p_c[:, 0:4, 0].mean(dim=1)
        p_c_eff = self._apply_front_caster_override(p_c)
        if env_mask is None:
            self.plate_terrain_weights.copy_(plate_weights)
            self.terrain_weights.copy_(w_mean)
            self.core.plate_terrain.copy_(p_c_eff)
            self.core.use_plate_terrain.fill_(True)
            self.core.env_terrain.copy_(p_mean[:, 0:5])
            self.core.wheel_mu[:, 0, 0].copy_(p_mean[:, 5])
            self.core.ground_geom[:, 2:5].copy_(p_mean[:, 6:9])
            self.last_roll_front.copy_(roll_f)
            self.last_roll_rear.copy_(roll_r)
        else:
            m2 = env_mask[:, None]
            m3 = env_mask[:, None, None]
            self.plate_terrain_weights.copy_(torch.where(m3, plate_weights, self.plate_terrain_weights))
            self.terrain_weights.copy_(torch.where(m2, w_mean, self.terrain_weights))
            self.core.plate_terrain.copy_(torch.where(m3, p_c_eff, self.core.plate_terrain))
            self.core.use_plate_terrain.masked_fill_(env_mask, True)
            self.core.env_terrain.copy_(torch.where(m2, p_mean[:, 0:5], self.core.env_terrain))
            self.core.wheel_mu[:, 0, 0].copy_(torch.where(env_mask, p_mean[:, 5], self.core.wheel_mu[:, 0, 0]))
            self.core.ground_geom[:, 2:5].copy_(torch.where(m2, p_mean[:, 6:9], self.core.ground_geom[:, 2:5]))
            self.last_roll_front.copy_(torch.where(env_mask, roll_f, self.last_roll_front))
            self.last_roll_rear.copy_(torch.where(env_mask, roll_r, self.last_roll_rear))

    def _update_training_spatial_plate_terrain(self) -> None:
        """Branchlessly assign per-plate X-axis (or radial in tracking mode) crossing terrains."""
        if self.tracking_mode:
            px = -torch.hypot(self.core.x[:, :12, 0] - self._x_ref0, self.core.x[:, :12, 1])
        else:
            px = self.core.x[:, :12, 0]
        hw_b = 0.04
        xb1 = self._sc_bounds[:, 0:1]
        xb2 = self._sc_bounds[:, 1:2]
        w0 = torch.clamp((px - (xb1 - hw_b)) / (2.0 * hw_b), 0.0, 1.0)
        w2 = torch.clamp(((xb2 + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
        w1 = (1.0 - w0 - w2).clamp_min(0.0)
        oh0 = F.one_hot(self._sc_tids[:, 0], num_classes=self.n_terrains).to(dtype=self.dtype)[:, None, :]
        oh1 = F.one_hot(self._sc_tids[:, 1], num_classes=self.n_terrains).to(dtype=self.dtype)[:, None, :]
        oh2 = F.one_hot(self._sc_tids[:, 2], num_classes=self.n_terrains).to(dtype=self.dtype)[:, None, :]
        plate_w = w0[..., None] * oh0 + w1[..., None] * oh1 + w2[..., None] * oh2
        plate_w = plate_w / plate_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self._apply_plate_terrain_profile(plate_w, env_mask=self.spatial_cross_env)
        new_tid = plate_w.mean(dim=1).argmax(dim=-1)
        self.terrain_id.copy_(torch.where(self.spatial_cross_env, new_tid, self.terrain_id))

    def _update_spatial_zone_weights(self) -> None:
        assert self.spatial_zone_bounds is not None
        px = self.core.x[:, :12, 0]  # [B, 12], moving from 0 toward -X
        hw_b = 0.04 if self.per_plate_spatial else 0.06
        if len(self.spatial_zone_bounds) == 3:
            xb1, xb2, xb3 = (float(v) for v in self.spatial_zone_bounds)
            w_sand = torch.clamp((px - (xb1 - hw_b)) / (2.0 * hw_b), 0.0, 1.0)
            w_grass = torch.clamp(((xb3 + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
            w_soil = torch.clamp((px - (xb2 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand)
            w_grav = (1.0 - w_sand - w_soil - w_grass).clamp_min(0.0)
            if self.n_terrains == 4:
                plate_w = torch.stack((w_sand, w_soil, w_grav, w_grass), dim=-1)
            else:
                w_mud = torch.zeros_like(w_sand)
                plate_w = torch.stack((w_sand, w_soil, w_mud, w_grav, w_grass), dim=-1)
        elif len(self.spatial_zone_bounds) == 4 and self.n_terrains == 5:
            xb1, xb2, xb3, xb4 = (float(v) for v in self.spatial_zone_bounds)
            w_sand = torch.clamp((px - (xb1 - hw_b)) / (2.0 * hw_b), 0.0, 1.0)
            w_grass = torch.clamp(((xb4 + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
            w_soil = torch.clamp((px - (xb2 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand)
            w_mud = torch.clamp((px - (xb3 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand - w_soil).clamp_min(0.0)
            w_grav = (1.0 - w_sand - w_soil - w_mud - w_grass).clamp_min(0.0)
            plate_w = torch.stack((w_sand, w_soil, w_mud, w_grav, w_grass), dim=-1)
        else:
            raise ValueError(
                f'Expected 3 (or 4 for 5 terrains) spatial zone boundaries, got {len(self.spatial_zone_bounds)}'
            )
        plate_w = plate_w / plate_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        if self.per_plate_spatial:
            self._apply_plate_terrain_profile(plate_w)
            self.terrain_id.copy_(plate_w.mean(dim=1).argmax(dim=-1))
        else:
            weights = plate_w.mean(dim=1)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            self._apply_terrain_profile(weights)
            self.terrain_id.copy_(weights.argmax(dim=-1))

    def _rand_u(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def _lerp_u(self, nom: float, lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
        u = self._rand_u(shape, lo, hi)
        return nom + self._dr_scale * (u - nom)

    def _zero_reset(self, mask: torch.Tensor) -> None:
        c = self.core
        m3 = mask[:, None, None]
        m2 = mask[:, None]
        c.x.copy_(torch.where(m3, self._settled_x0[None].expand(self.n, -1, -1), c.x))
        c.v.copy_(torch.where(m3, torch.zeros_like(c.v), c.v))
        c.servo.copy_(torch.where(m2, self.ten_neutral, c.servo))
        c.target.copy_(torch.where(m2, self.ten_neutral, c.target))
        c.yaw.copy_(torch.where(m2, torch.zeros_like(c.yaw), c.yaw))
        c.spin.copy_(torch.where(m3, torch.zeros_like(c.spin), c.spin))
        c.angle.copy_(torch.where(m3, torch.zeros_like(c.angle), c.angle))
        c.memory.copy_(torch.where(mask[:, None, None, None], torch.zeros_like(c.memory), c.memory))
        c.ratchet_play.copy_(torch.where(m3, torch.zeros_like(c.ratchet_play), c.ratchet_play))
        c.soil_sinkage.copy_(torch.where(m3, torch.zeros_like(c.soil_sinkage), c.soil_sinkage))
        c.tension.copy_(torch.where(m3, self._settled_ten0[None].expand(self.n, -1, -1), c.tension))
        c.support.copy_(torch.where(m3, torch.zeros_like(c.support), c.support))
        if c.failed.ndim == 0:
            if bool(mask.any()):
                c.failed.fill_(False)
        else:
            c.failed.masked_fill_(mask, False)

        # Reset latency ring buffers to neutral for done envs
        self._ten_delay_buf.copy_(torch.where(m3, self.ten_neutral, self._ten_delay_buf))
        self._yaw_delay_buf.copy_(torch.where(m3, torch.zeros_like(self._yaw_delay_buf), self._yaw_delay_buf))

        alpha = float(self._dr_scale)
        if self.domain_rand and alpha > 0.0:
            jitter = 1.0 + (0.12 * alpha) * (2.0 * torch.rand((self.n, 9), generator=self.rng, device=self.device, dtype=self.dtype) - 1.0)
            if self.dr_mode == 'full':
                wr_lo = 1.0 + (0.80 - 1.0) * alpha
                wr_hi = 1.0 + (1.45 - 1.0) * alpha
                jitter[:, 0] = self._rand_u((self.n,), wr_lo, wr_hi)
                ml_lo = 1.0 + (0.55 - 1.0) * alpha
                ml_hi = 1.0 + (1.12 - 1.0) * alpha
                jitter[:, 4] = self._rand_u((self.n,), ml_lo, ml_hi)
                mu_lo = 1.0 + (0.80 - 1.0) * alpha
                mu_hi = 1.0 + (1.15 - 1.0) * alpha
                jitter[:, 5] = self._rand_u((self.n,), mu_lo, mu_hi)
            self.dr_terr_scale.copy_(torch.where(m2, jitter, self.dr_terr_scale))
            if self.dr_mode == 'full':
                lo_m, hi_m = self.dr_cfg.mass_scale_range
                m_jit = self._lerp_u(1.0, lo_m, hi_m, (self.n,))
            else:
                m_jit = 1.0 + (0.08 * alpha) * (2.0 * torch.rand((self.n,), generator=self.rng, device=self.device, dtype=self.dtype) - 1.0)
            c.mass_scale.copy_(torch.where(mask, m_jit, c.mass_scale))
        else:
            self.dr_terr_scale.copy_(torch.where(m2, torch.ones_like(self.dr_terr_scale), self.dr_terr_scale))
            c.mass_scale.copy_(torch.where(mask, torch.ones_like(c.mass_scale), c.mass_scale))

        # Reset / randomize all 8 env_dynamics hardware non-idealities, actuator dynamics, delay, biases & slopes
        if self.dr_mode == 'full' and alpha > 0.0:
            dr = self.dr_cfg
            deg2rad = math.pi / 180.0
            bl_r = self._lerp_u(float(c.ratchet_backlash), dr.ratchet_backlash_deg_range[0] * deg2rad, dr.ratchet_backlash_deg_range[1] * deg2rad, (self.n,))
            sm_r = self._lerp_u(float(c.wheel_static_mu_ratio), dr.wheel_static_mu_ratio_range[0], dr.wheel_static_mu_ratio_range[1], (self.n,))
            pr_r = self._lerp_u(float(c.wheel_patch_radius), dr.wheel_patch_radius_range[0], dr.wheel_patch_radius_range[1], (self.n,))
            cp_r = self._lerp_u(float(c.tendon_capstan_mu_theta), dr.capstan_mu_theta_range[0], dr.capstan_mu_theta_range[1], (self.n,))
            sl_base = float(self.hw.tendon_slack_m)
            sl_r = self._lerp_u(sl_base, sl_base - dr.tendon_slack_jitter_m, sl_base + dr.tendon_slack_jitter_m, (self.n,))
            ys_r = self._lerp_u(float(c.yaw_static_friction), dr.yaw_static_friction_range[0], dr.yaw_static_friction_range[1], (self.n,))
            db_r = self._lerp_u(float(c.servo_deadband), dr.servo_deadband_deg_range[0] * deg2rad, dr.servo_deadband_deg_range[1] * deg2rad, (self.n,))
            cd_r = self._lerp_u(float(c.wheel_clutch_drag_nm), dr.clutch_drag_nm_range[0], dr.clutch_drag_nm_range[1], (self.n,))
            dyn_new = torch.stack((bl_r, sm_r, pr_r, cp_r, sl_r, ys_r, db_r, cd_r), dim=-1)
            c.env_dynamics.copy_(torch.where(m2, dyn_new, c.env_dynamics))

            pm_jit = 1.0 + (dr.plate_mass_jitter * alpha) * (2.0 * torch.rand((self.n, 12), generator=self.rng, device=self.device, dtype=self.dtype) - 1.0)
            c.plate_masses.copy_(torch.where(m2, c.plate_masses_base[None, :] * pm_jit, c.plate_masses))
            rb_new = self._lerp_u(float(c.rayleigh_beta), dr.rayleigh_beta_range[0], dr.rayleigh_beta_range[1], (self.n,))
            c.rayleigh_beta_env.copy_(torch.where(mask, rb_new, c.rayleigh_beta_env))

            tq_sc = self._lerp_u(1.0, dr.torque_scale_range[0], dr.torque_scale_range[1], (self.n,))
            sp_sc = self._lerp_u(1.0, dr.speed_scale_range[0], dr.speed_scale_range[1], (self.n,))
            kp_sc = self._lerp_u(1.0, dr.yaw_kp_scale_range[0], dr.yaw_kp_scale_range[1], (self.n,))
            kd_sc = self._lerp_u(1.0, dr.yaw_kd_scale_range[0], dr.yaw_kd_scale_range[1], (self.n,))
            tau_sv_sc = self._lerp_u(1.0, dr.filter_tau_scale_range[0], dr.filter_tau_scale_range[1], (self.n,))
            tau_yw_sc = self._lerp_u(1.0, dr.filter_tau_scale_range[0], dr.filter_tau_scale_range[1], (self.n,))

            c.servo_torque_limit.copy_(torch.where(mask, self._base_servo_tlim * tq_sc, c.servo_torque_limit))
            c.yaw_torque_limit.copy_(torch.where(mask, self._base_yaw_tlim * tq_sc, c.yaw_torque_limit))
            c.servo_speed_limit.copy_(torch.where(mask, self._base_servo_slim * sp_sc, c.servo_speed_limit))
            c.yaw_speed_limit.copy_(torch.where(mask, self._base_yaw_slim * sp_sc, c.yaw_speed_limit))
            c.yaw_kp.copy_(torch.where(mask, self._base_yaw_kp * kp_sc, c.yaw_kp))
            c.yaw_kd.copy_(torch.where(mask, self._base_yaw_kd * kd_sc, c.yaw_kd))

            sv_gain_new = (1.0 - torch.exp(-self.sensor_dt / (self.hw.servo_filter_tau_s * tau_sv_sc).clamp_min(1e-4)))[:, None]
            yw_gain_new = (1.0 - torch.exp(-self.sensor_dt / (self.hw.yaw_filter_tau_s * tau_yw_sc).clamp_min(1e-4)))[:, None]
            self.servo_gain_env.copy_(torch.where(m2, sv_gain_new, self.servo_gain_env))
            self.yaw_gain_env.copy_(torch.where(m2, yw_gain_new, self.yaw_gain_env))
            self.servo_slew_env.copy_(torch.where(m2, (self.servo_slew * sp_sc)[:, None], self.servo_slew_env))
            self.yaw_slew_env.copy_(torch.where(m2, (self.yaw_slew * sp_sc)[:, None], self.yaw_slew_env))

            max_dt = max(1, int(dr.max_action_delay_ticks))
            has_del = torch.rand((self.n,), generator=self.rng, device=self.device) < (dr.action_delay_prob * alpha)
            del_val = torch.randint(1, max_dt + 1, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            self._action_delay_ticks.copy_(torch.where(mask, torch.where(has_del, del_val, torch.zeros_like(del_val)), self._action_delay_ticks))

            jb = dr.joint_bias_deg * deg2rad * alpha
            self._ten_bias.copy_(torch.where(m2, self._rand_u((self.n, 12), -jb, jb), self._ten_bias))
            self._yaw_bias.copy_(torch.where(m2, self._rand_u((self.n, 5), -jb, jb), self._yaw_bias))
            gb = dr.gyro_bias_rad_s * alpha
            self._gyro_bias.copy_(torch.where(m2, self._rand_u((self.n, 3), -gb, gb), self._gyro_bias))
            tb = dr.gravity_tilt_bias_deg * deg2rad * alpha
            r_ang = self._rand_u((self.n,), -tb, tb)
            p_ang = self._rand_u((self.n,), -tb, tb)
            cr, sr = torch.cos(r_ang), torch.sin(r_ang)
            cp, sp = torch.cos(p_ang), torch.sin(p_ang)
            z0 = torch.zeros_like(cr)
            R_tilt = torch.stack((
                torch.stack((cp, z0, sp), dim=-1),
                torch.stack((sr * sp, cr, -sr * cp), dim=-1),
                torch.stack((-cr * sp, sr, cr * cp), dim=-1),
            ), dim=-2)
            self._imu_tilt_R.copy_(torch.where(m3, R_tilt, self._imu_tilt_R))

            if (self.spatial_zone_bounds is None) and (self.forced_terrain_id is None) and (not self.rigid_only):
                sl_rad = math.radians(min(float(dr.ground_slope_deg_max), 2.0) * alpha)
                s_lim = math.tan(sl_rad)
                slopes = self._rand_u((self.n, 2), -s_lim, s_lim)
                c.ground_geom[:, 0:2].copy_(torch.where(m2, slopes, c.ground_geom[:, 0:2]))
            else:
                c.ground_geom[:, 0:2].copy_(torch.where(m2, torch.zeros_like(c.ground_geom[:, 0:2]), c.ground_geom[:, 0:2]))
        else:
            dyn_nom = c.tensor([
                c.ratchet_backlash, c.wheel_static_mu_ratio, c.wheel_patch_radius,
                c.tendon_capstan_mu_theta, float(self.hw.tendon_slack_m),
                c.yaw_static_friction, c.servo_deadband, c.wheel_clutch_drag_nm,
            ])[None, :].expand(self.n, -1)
            c.env_dynamics.copy_(torch.where(m2, dyn_nom, c.env_dynamics))
            c.plate_masses.copy_(torch.where(m2, c.plate_masses_base[None, :].expand(self.n, -1), c.plate_masses))
            c.rayleigh_beta_env.copy_(torch.where(mask, torch.full_like(c.rayleigh_beta_env, float(c.rayleigh_beta)), c.rayleigh_beta_env))
            c.servo_torque_limit.copy_(torch.where(mask, torch.full_like(c.servo_torque_limit, self._base_servo_tlim), c.servo_torque_limit))
            c.yaw_torque_limit.copy_(torch.where(mask, torch.full_like(c.yaw_torque_limit, self._base_yaw_tlim), c.yaw_torque_limit))
            c.servo_speed_limit.copy_(torch.where(mask, torch.full_like(c.servo_speed_limit, self._base_servo_slim), c.servo_speed_limit))
            c.yaw_speed_limit.copy_(torch.where(mask, torch.full_like(c.yaw_speed_limit, self._base_yaw_slim), c.yaw_speed_limit))
            c.yaw_kp.copy_(torch.where(mask, torch.full_like(c.yaw_kp, self._base_yaw_kp), c.yaw_kp))
            c.yaw_kd.copy_(torch.where(mask, torch.full_like(c.yaw_kd, self._base_yaw_kd), c.yaw_kd))
            self.servo_gain_env.copy_(torch.where(m2, torch.full_like(self.servo_gain_env, self.servo_gain), self.servo_gain_env))
            self.yaw_gain_env.copy_(torch.where(m2, torch.full_like(self.yaw_gain_env, self.yaw_gain), self.yaw_gain_env))
            self.servo_slew_env.copy_(torch.where(m2, torch.full_like(self.servo_slew_env, self.servo_slew), self.servo_slew_env))
            self.yaw_slew_env.copy_(torch.where(m2, torch.full_like(self.yaw_slew_env, self.yaw_slew), self.yaw_slew_env))
            self._action_delay_ticks.masked_fill_(mask, 0)
            self._ten_bias.masked_fill_(m2, 0.0)
            self._yaw_bias.masked_fill_(m2, 0.0)
            self._gyro_bias.masked_fill_(m2, 0.0)
            eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None, :, :].expand(self.n, -1, -1)
            self._imu_tilt_R.copy_(torch.where(m3, eye3, self._imu_tilt_R))
            c.ground_geom[:, 0:2].copy_(torch.where(m2, torch.zeros_like(c.ground_geom[:, 0:2]), c.ground_geom[:, 0:2]))

        if self.forced_terrain_id is not None:
            new_tid = torch.full((self.n,), int(self.forced_terrain_id), device=self.device, dtype=torch.long)
            self.switch_env.fill_(False)
            self.spatial_cross_env.fill_(False)
        elif self.heterogeneous_train and (self.spatial_zone_bounds is None) and (not self.rigid_only):
            # 3-way curriculum: 45% per-plate spatial crossing, 25% abrupt switch, 30% homogeneous
            u_mode = torch.rand((self.n,), generator=self.rng, device=self.device)
            sc_new = u_mode < 0.45
            sw_new = (u_mode >= 0.45) & (u_mode < 0.70)
            self.spatial_cross_env.copy_(torch.where(mask, sc_new, self.spatial_cross_env))
            self.switch_env.copy_(torch.where(mask, sw_new, self.switch_env))
            sw_gap = torch.randint(self._sw_lo, self._sw_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            self.next_switch_step.copy_(torch.where(mask, sw_gap, self.next_switch_step))

            new_tid = torch.randint(0, self.n_terrains, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            off1 = torch.randint(1, self.n_terrains, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            off2 = torch.randint(1, self.n_terrains, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            tid1 = (new_tid + off1) % self.n_terrains
            tid2 = (tid1 + off2) % self.n_terrains
            sc_tids_new = torch.stack((new_tid, tid1, tid2), dim=-1)
            self._sc_tids.copy_(torch.where(m2, sc_tids_new, self._sc_tids))
            xb1 = -self._rand_u((self.n,), 0.35, 0.75)
            xb2 = xb1 - self._rand_u((self.n,), 0.65, 1.15)
            self._sc_bounds.copy_(torch.where(m2, torch.stack((xb1, xb2), dim=-1), self._sc_bounds))
        else:
            new_tid = torch.randint(0, self.n_terrains, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            sw_new = (torch.rand((self.n,), generator=self.rng, device=self.device) < 0.55) & (not self.rigid_only)
            self.switch_env.copy_(torch.where(mask, sw_new, self.switch_env))
            self.spatial_cross_env.copy_(torch.where(mask, torch.zeros_like(self.spatial_cross_env), self.spatial_cross_env))
            sw_gap = torch.randint(self._sw_lo, self._sw_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            self.next_switch_step.copy_(torch.where(mask, sw_gap, self.next_switch_step))
        self.terrain_id.copy_(torch.where(mask, new_tid, self.terrain_id))

        if self.spatial_zone_bounds is not None:
            self._update_spatial_zone_weights()
        else:
            non_sc_mask = mask & (~self.spatial_cross_env)
            w = F.one_hot(self.terrain_id, num_classes=self.n_terrains).to(dtype=self.dtype)
            self._apply_terrain_profile(w, env_mask=non_sc_mask)
            if self.heterogeneous_train and (self.forced_terrain_id is None) and (not self.rigid_only):
                self._update_training_spatial_plate_terrain()
        self._sample_obs_field(mask)
        if self.dr_mode == 'full' and alpha > 0.0 and (self.spatial_zone_bounds is None) and (self.forced_terrain_id is None) and (not self.rigid_only):
            c.align_pose_to_ground(mask)

        self.step_count.masked_fill_(mask, 0)
        self.prev_action.masked_fill_(m2, 0.0)
        self.prev_ten.copy_(torch.where(m2, self.ten_neutral + self._ten_bias, self.prev_ten))
        self.prev_yaw.copy_(torch.where(m2, self._yaw_bias, self.prev_yaw))
        self.dq_ten.masked_fill_(m2, 0.0)
        self.dq_yaw.masked_fill_(m2, 0.0)
        self.servo_des.copy_(torch.where(m2, self.ten_neutral, self.servo_des))
        self.yaw_des.masked_fill_(m2, 0.0)
        com_now = c.x[:, :12, :3].mean(dim=1)
        self.prev_com.copy_(torch.where(m2, com_now, self.prev_com))
        self.filt_vel.masked_fill_(m2, 0.0)
        self.long_filt_vel.masked_fill_(m2, 0.0)
        self.long_mean_yaw.masked_fill_(m2, 0.0)
        self.last_vx.masked_fill_(mask, 0.0)
        self.last_vy.masked_fill_(mask, 0.0)
        self.last_slip_ratio.masked_fill_(mask, 0.0)
        self.last_slip_front.masked_fill_(mask, 0.0)
        self.last_slip_rear.masked_fill_(mask, 0.0)
        self.last_rut_m.masked_fill_(mask, 0.0)
        self.last_power_w.masked_fill_(mask, 0.0)
        self._sample_commands(mask)

    def map_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map normalized policy output in [-1, 1] into tendon & yaw targets + effective command u."""
        a = action.to(device=self.device, dtype=self.dtype).clamp(-1.0, 1.0)
        if self.action_mode == 'delta':
            u = (self.prev_action + a * self.delta_step_scale).clamp(-1.0, 1.0)
        else:
            u = a
        ten_des = (self.ten_neutral + u[:, :12] * self.ten_span).clamp(self.ten_lo, self.ten_hi)
        yaw_des = (u[:, 12:17] * self.yaw_span).clamp(-self.yaw_span, self.yaw_span)
        return ten_des, yaw_des, u

    def _step_actuator_tick(self, ten_des: torch.Tensor, yaw_des: torch.Tensor) -> None:
        """Apply ring-buffer comms latency, first-order servo filter gain, then slew rate limit."""
        ptr = self._delay_ptr
        self._ten_delay_buf[:, ptr].copy_(ten_des)
        self._yaw_delay_buf[:, ptr].copy_(yaw_des)
        read_idx = (ptr - self._action_delay_ticks) % self._delay_slots
        ten_eff = self._ten_delay_buf[self._env_arange, read_idx]
        yaw_eff = self._yaw_delay_buf[self._env_arange, read_idx]
        self._delay_ptr = (ptr + 1) % self._delay_slots

        d_t = (self.servo_gain_env * (ten_eff - self.core.target)).clamp(-self.servo_slew_env, self.servo_slew_env)
        self.core.target.add_(d_t).clamp_(self.ten_lo, self.ten_hi)
        d_y = (self.yaw_gain_env * (yaw_eff - self.core.yaw)).clamp(-self.yaw_slew_env, self.yaw_slew_env)
        self.core.yaw.add_(d_y).clamp_(-self.yaw_span, self.yaw_span)

    def _measure_joints_and_update_dq(
        self,
        *,
        update_dq: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.core
        R = matrix(c.x[:, :12, 3:7])  # [B, 12, 3, 3]
        # Relative yaw between odd->even inter-segment plates (pairs 1-2, 3-4, 5-6, 7-8, 9-10)
        rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
        q_yaw = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])  # [B, 5]
        q_ten = c.servo  # [B, 12]

        q_ten_b = q_ten + self._ten_bias
        q_yaw_b = q_yaw + self._yaw_bias
        if self.noise:
            q_ten_n = q_ten_b + 0.002 * torch.randn(q_ten.shape, generator=self.rng, device=self.device, dtype=self.dtype)
            q_yaw_n = q_yaw_b + 0.002 * torch.randn(q_yaw.shape, generator=self.rng, device=self.device, dtype=self.dtype)
            if self.dr_mode == 'full' and self._dr_scale > 0.0:
                q_step = math.radians(0.1)
                q_ten_n = torch.round((q_ten_n - self.ten_neutral) / q_step) * q_step + self.ten_neutral
                q_yaw_n = torch.round(q_yaw_n / q_step) * q_step
        else:
            q_ten_n, q_yaw_n = q_ten_b, q_yaw_b

        if update_dq:
            self.dq_ten.mul_(0.65).add_(0.35 * (q_ten_n - self.prev_ten) / self.sensor_dt)
            self.dq_yaw.mul_(0.65).add_(0.35 * (q_yaw_n - self.prev_yaw) / self.sensor_dt)
            self.prev_ten.copy_(q_ten_n)
            self.prev_yaw.copy_(q_yaw_n)
        return R, q_yaw, q_ten_n, q_yaw_n, q_ten

    def _update_dq_only(self) -> None:
        self._measure_joints_and_update_dq(update_dq=True)

    def _compute_sensors_and_targets(self, *, update_dq: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.core
        R, q_yaw, q_ten_n, q_yaw_n, _ = self._measure_joints_and_update_dq(update_dq=update_dq)

        # Head IMU frame (plate 11, body local -X is robot forward)
        R_h = R[:, 11]
        gyro = torch.einsum('bij,bj->bi', R_h.transpose(-1, -2), c.v[:, 11, 3:6])
        proj_g = -R_h[:, 2, :]

        gyro_b = torch.einsum('bij,bj->bi', self._imu_tilt_R, gyro) + self._gyro_bias
        proj_gb = torch.einsum('bij,bj->bi', self._imu_tilt_R, proj_g)

        if self.noise:
            gyro_sig = 0.014 if (self.dr_mode == 'full' and self._dr_scale > 0.0) else 0.010
            proj_sig = 0.008 if (self.dr_mode == 'full' and self._dr_scale > 0.0) else 0.005
            gyro_n = gyro_b + gyro_sig * torch.randn(gyro.shape, generator=self.rng, device=self.device, dtype=self.dtype)
            proj_gn = proj_gb + proj_sig * torch.randn(proj_g.shape, generator=self.rng, device=self.device, dtype=self.dtype)
        else:
            gyro_n, proj_gn = gyro_b, proj_gb

        q_ten_norm = (q_ten_n - self.ten_neutral) / self.ten_span
        dq_ten_norm = (self.dq_ten / 3.5).clamp(-3.0, 3.0)
        q_err = ((self.servo_des - q_ten_n) / self.ten_span).clamp(-2.0, 2.0)
        q_yaw_norm = (q_yaw_n / self.yaw_span).clamp(-2.0, 2.0)
        dq_yaw_norm = (self.dq_yaw / 2.5).clamp(-3.0, 3.0)

        com = c.x[:, :12, :3].mean(dim=1)
        if self.tracking_mode:
            cmd = torch.stack((
                self.cmd[:, 0] / self.vx_scale,
                self.cmd[:, 1] / self.wz_scale,
                self.cmd[:, 2],
            ), dim=-1)
        else:
            y_err = (-com[:, 1] / 0.15).clamp(-2.0, 2.0)
            cmd = torch.stack((self.v_cmd / 0.25, y_err), dim=-1)

        frame = torch.cat((
            q_ten_norm, dq_ten_norm, q_err, q_yaw_norm, dq_yaw_norm,
            gyro_n, proj_gn, self.prev_action, cmd,
        ), dim=-1).float()  # [B, 71] or [B, 72]

        # Ground-truth proprioceptive estimator supervision [7] or segmented [11] matching _est_post activations
        yaw_head = torch.atan2(-R[:, 11, 1, 0], -R[:, 11, 0, 0])
        est_yaw_slot = (q_yaw.mean(dim=-1) / self.yaw_span).clamp(-1.0, 1.0) if self.tracking_mode else (yaw_head / 0.50).clamp(-1.0, 1.0)
        est_base = torch.stack((
            (self.filt_vel[:, 0] / self.vx_scale).clamp(-2.0, 2.0),
            (self.filt_vel[:, 1] / 0.15).clamp(-2.0, 2.0),
            (self.filt_vel[:, 2] / self.wz_scale).clamp(-2.0, 2.0),
            (self.last_rut_m / 0.006).clamp(0.0, 1.0),
            est_yaw_slot,
            (c.env_terrain[:, 0] / 0.30).clamp(0.0, 1.0),
            (self.last_slip_ratio / 1.20).clamp(0.0, 1.0),
        ), dim=-1).float()
        if self.segmented_est:
            est_seg = torch.stack((
                (self.last_roll_front / 0.30).clamp(0.0, 1.0),
                (self.last_roll_rear / 0.30).clamp(0.0, 1.0),
                (self.last_slip_front / 1.20).clamp(0.0, 1.0),
                (self.last_slip_rear / 1.20).clamp(0.0, 1.0),
            ), dim=-1).float()
            est_tgt = torch.cat((est_base, est_seg), dim=-1)
        else:
            est_tgt = est_base

        up_z = R[:, :, 2, 2].mean(dim=-1)
        fz_norm = c.support.sum(dim=(1, 2)) / 36.8
        ten_mean = c.tension.mean(dim=(1, 2)) / 40.0
        if self.tracking_mode:
            priv_mid = (
                ((self.filt_vel[:, 0] - self.cmd[:, 0]) / self.vx_scale).float().unsqueeze(-1),
                (self.last_vy / 0.15).float().unsqueeze(-1),
                ((self.filt_vel[:, 2] - self.cmd[:, 1]) / self.wz_scale).float().unsqueeze(-1),
                (self.long_filt_vel[:, 2] / self.wz_scale).float().unsqueeze(-1),
            )
        else:
            priv_mid = (
                (self.last_vx / 0.25).float().unsqueeze(-1),
                (self.last_vy / 0.15).float().unsqueeze(-1),
                (com[:, 1] / 0.25).float().unsqueeze(-1),
                yaw_head.float().unsqueeze(-1),
            )
        priv = torch.cat((
            est_base,
            self.terrain_weights.float(),
            (c.wheel_mu[:, 0, 0] / 1.0).float().unsqueeze(-1),
            (c.env_terrain[:, 0] / 0.35).float().unsqueeze(-1),
            (torch.log10(c.env_terrain[:, 1].clamp_min(1.0)) / 6.0).float().unsqueeze(-1),
            (c.env_terrain[:, 2] / 5.0).float().unsqueeze(-1),
            (c.ground_geom[:, 2] / 0.01).float().unsqueeze(-1),
            *priv_mid,
            (self.last_rut_m / 0.010).float().unsqueeze(-1),
            ten_mean.float().unsqueeze(-1),
            up_z.float().unsqueeze(-1),
            fz_norm.float().unsqueeze(-1),
        ), dim=-1)
        if self.segmented_est:
            mu_f = (c.plate_terrain[:, 8:11, 5].mean(dim=1) / 1.0).float()
            mu_r = (c.plate_terrain[:, 0:4, 5].mean(dim=1) / 1.0).float()
            hck_f = (torch.log10(c.plate_terrain[:, 8:11, 1].mean(dim=1).clamp_min(1.0)) / 6.0).float()
            hck_r = (torch.log10(c.plate_terrain[:, 0:4, 1].mean(dim=1).clamp_min(1.0)) / 6.0).float()
            rut_f = (c.soil_sinkage.index_select(1, self._front_plates_t).mean(dim=(1, 2)) / 0.010).float()
            rut_r = (c.soil_sinkage.index_select(1, self._rear_plates_t).mean(dim=(1, 2)) / 0.010).float()
            priv_seg = torch.cat((
                est_seg,
                torch.stack((mu_f, mu_r, hck_f, hck_r, rut_f, rut_r), dim=-1),
            ), dim=-1)  # 10D -> total 30 + n_terrains
            priv = torch.cat((priv, priv_seg), dim=-1)
        return frame, priv, est_tgt, com

    def reset(self, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = torch.ones(self.n, device=self.device, dtype=torch.bool)
            self._zero_reset(mask)
            frame, priv, est_tgt, _ = self._compute_sensors_and_targets(update_dq=False)
            self._update_heightmap()
            self.history.copy_(frame[:, None, :].expand(-1, self.history_len, -1))
            return self.history.clone(), priv, est_tgt
        self._zero_reset(mask)
        frame, priv, est_tgt, _ = self._compute_sensors_and_targets(update_dq=False)
        self._update_heightmap()
        self.history.copy_(torch.where(mask[:, None, None], frame[:, None, :], self.history))
        return self.history.clone(), priv, est_tgt

    def step_with_targets(
        self,
        ten_des_rad: torch.Tensor,
        yaw_des_rad: torch.Tensor,
        *,
        action_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one 0.10 s policy step driven by explicit desired servo & yaw targets."""
        c = self.core
        prev_act = self.prev_action.clone()
        ten_des = ten_des_rad.to(device=self.device, dtype=self.dtype).clamp(self.ten_lo, self.ten_hi)
        yaw_des = yaw_des_rad.to(device=self.device, dtype=self.dtype).clamp(-self.yaw_span, self.yaw_span)
        if action_raw is None:
            a_eff = torch.cat(((ten_des - self.ten_neutral) / self.ten_span, yaw_des / self.yaw_span), dim=-1)
        else:
            a_eff = action_raw.to(device=self.device, dtype=self.dtype).clamp(-1.0, 1.0)
        self.servo_des.copy_(ten_des)
        self.yaw_des.copy_(yaw_des)
        self.prev_action.copy_(a_eff)

        x_before = c.x[:, :12, :3].clone()
        com_before = x_before.mean(dim=1)
        slip_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        slip_f_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        slip_r_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        power_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)

        for _ in range(self.ticks_per_action):
            if self.spatial_zone_bounds is not None:
                self._update_spatial_zone_weights()
            elif self.heterogeneous_train and (self.forced_terrain_id is None) and (not self.rigid_only):
                self._update_training_spatial_plate_terrain()
            self._step_actuator_tick(ten_des, yaw_des)

            # Snapshot true physical servo & relative-yaw angles BEFORE advancing (no stale filtered EMA in power/work)
            sv_before = c.servo.clone()
            R_bef = matrix(c.x[:, :12, 3:7])
            rel_bef = R_bef[:, 1:10:2].transpose(-1, -2) @ R_bef[:, 2:11:2]
            yw_before = torch.atan2(rel_bef[..., 1, 0], rel_bef[..., 0, 0])

            if self.physics_backend == 'rom_hyper':
                c.advance_steps(self.steps_per_tick, flat_no_pipe=False)
            else:
                c.advance_steps(self.steps_per_tick)
            _apply_overhang_gravity_torques(c, self.sensor_dt)

            slip_plate = torch.linalg.vector_norm(c.last_slip, dim=-1)  # [B, 12, 2]
            slip_acc.add_(slip_plate.index_select(1, self._active_plates_t).mean(dim=(1, 2)))
            slip_f_acc.add_(slip_plate.index_select(1, self._front_plates_t).mean(dim=(1, 2)))
            slip_r_acc.add_(slip_plate.index_select(1, self._rear_plates_t).mean(dim=(1, 2)))

            R_aft = matrix(c.x[:, :12, 3:7])
            rel_aft = R_aft[:, 1:10:2].transpose(-1, -2) @ R_aft[:, 2:11:2]
            yw_after = torch.atan2(rel_aft[..., 1, 0], rel_aft[..., 0, 0])
            d_yw = torch.atan2(torch.sin(yw_after - yw_before), torch.cos(yw_after - yw_before))
            d_tu = (
                compute_tendon_takeup(
                    c.servo, self._horn_r, self._guide_d,
                    crank_mode=self._crank_mode, neutral_ref_rad=self._neutral_ref_rad,
                )
                - compute_tendon_takeup(
                    sv_before, self._horn_r, self._guide_d,
                    crank_mode=self._crank_mode, neutral_ref_rad=self._neutral_ref_rad,
                )
            ).clamp_min(0.0)
            ten_p = (c.tension.reshape(self.n, 12, 2).sum(dim=-1) * d_tu / self.sensor_dt).sum(dim=-1)
            # Signed yaw power (positive motor work only; braking dissipation does not inflate CoT)
            yaw_p = (c.last_yaw_torque * d_yw / self.sensor_dt).clamp_min(0.0).sum(dim=-1)
            power_acc.add_(ten_p + yaw_p)

            self._update_dq_only()

        com_after = c.x[:, :12, :3].mean(dim=1)
        if self.tracking_mode:
            vel_inst = self._compute_body_velocity(x_before, c.x, self.policy_dt)
            vx_fwd = vel_inst[:, 0]
            vy_lat = vel_inst[:, 1]
            wz_body = vel_inst[:, 2]
            self.last_vx.copy_(vx_fwd)
            self.last_vy.copy_(vy_lat)
            alpha_s = 1.0 - math.exp(-self.policy_dt / 0.18)
            alpha_l = 1.0 - math.exp(-self.policy_dt / 0.90)
            alpha_y = 1.0 - math.exp(-self.policy_dt / 1.20)
            self.filt_vel.mul_(1.0 - alpha_s).add_(alpha_s * vel_inst)
            self.long_filt_vel.mul_(1.0 - alpha_l).add_(alpha_l * vel_inst)
            self.long_mean_yaw.mul_(1.0 - alpha_y).add_(alpha_y * self.prev_yaw)
        else:
            vx_fwd = -(com_after[:, 0] - com_before[:, 0]) / self.policy_dt
            vy_lat = (com_after[:, 1] - com_before[:, 1]) / self.policy_dt
            wz_body = c.v[:, 11, 5]
            self.last_vx.copy_(vx_fwd)
            self.last_vy.copy_(vy_lat)
            vel_inst = torch.stack((vx_fwd, vy_lat, wz_body), dim=-1)
            self.filt_vel.mul_(0.60).add_(0.40 * vel_inst)

        inv_ticks = 1.0 / float(self.ticks_per_action)
        inv_denom = vx_fwd.abs() + 0.06
        mean_slip = slip_acc * inv_ticks
        slip_ratio = (mean_slip / inv_denom).clamp(0.0, 2.5)
        slip_f_ratio = ((slip_f_acc * inv_ticks) / inv_denom).clamp(0.0, 2.5)
        slip_r_ratio = ((slip_r_acc * inv_ticks) / inv_denom).clamp(0.0, 2.5)
        rut_m = c.soil_sinkage.index_select(1, self._active_plates_t).mean(dim=(1, 2))
        power_w = power_acc * inv_ticks
        self.last_slip_ratio.copy_(slip_ratio)
        self.last_slip_front.copy_(slip_f_ratio)
        self.last_slip_rear.copy_(slip_r_ratio)
        self.last_rut_m.copy_(rut_m)
        self.last_power_w.copy_(power_w)

        R_h = matrix(c.x[:, :12, 3:7])
        up_z = R_h[:, :, 2, 2].mean(dim=-1)
        yaw_head = torch.atan2(-R_h[:, 11, 1, 0], -R_h[:, 11, 0, 0])
        y_com = com_after[:, 1]
        act_delta_sq = (a_eff - prev_act).square().mean(dim=-1)

        if self.tracking_mode:
            vx_cmd = self.cmd[:, 0]
            wz_cmd = self.cmd[:, 1]
            is_stop = self.cmd[:, 2] > 0.5
            is_turning = (~is_stop) & (wz_cmd.abs() > 0.015)
            vx_eff = self.filt_vel[:, 0]
            filt_wz = self.filt_vel[:, 2]
            long_wz = self.long_filt_vel[:, 2]
            long_vy = self.long_filt_vel[:, 1]

            wz_eff = torch.where(is_turning, 0.65 * filt_wz + 0.35 * long_wz, long_wz)
            sigma_wz = (0.35 * wz_cmd.abs()).clamp_min(0.055)
            wz_err = wz_eff - wz_cmd
            wz_gauss = (
                0.70 * torch.exp(-(wz_err / sigma_wz).square())
                + 0.30 * torch.exp(-(wz_err / (2.2 * sigma_wz)).square())
            )
            progress_gate = (vx_eff / vx_cmd.clamp_min(0.06)).clamp(0.0, 1.0)
            wz_dir_prog = torch.where(
                is_turning,
                (wz_eff * wz_cmd.sign() / wz_cmd.abs().clamp_min(0.06)).clamp(-1.0, 1.0),
                torch.zeros_like(wz_eff),
            )
            r_wz = (
                (0.35 + 0.65 * progress_gate) * (3.00 * wz_gauss + 0.75 * wz_dir_prog)
                - 1.40 * (wz_err / 0.16).square().clamp_max(2.5)
            )

            sigma_vx = (0.22 * vx_cmd.abs()).clamp_min(0.025)
            vx_err = vx_eff - vx_cmd
            vx_gauss = (
                0.65 * torch.exp(-(vx_err / sigma_vx).square())
                + 0.35 * torch.exp(-(vx_err / (2.5 * sigma_vx)).square())
            )
            vx_over = vx_err.clamp_min(0.0)
            turn_comp = torch.where(
                is_turning,
                0.55 + 0.45 * wz_dir_prog.clamp(0.0, 1.0),
                torch.ones_like(vx_eff),
            )
            r_vx = (
                turn_comp * (3.20 * vx_gauss + 1.20 * (vx_eff / vx_cmd.clamp_min(0.06)).clamp(-0.5, 1.0))
                - 8.0 * vx_err.abs().clamp_max(0.25)
                - 10.0 * vx_over.clamp_max(0.20)
            )
            straight_yaw_pen = torch.where(
                (~is_stop) & (~is_turning),
                -0.25 * (self.long_mean_yaw / self.yaw_span).square().mean(dim=-1),
                torch.zeros_like(vx_eff),
            )

            dq_ten_mag = (self.dq_ten.abs() / 3.5).mean(dim=-1).clamp_max(2.0)
            dq_yaw_mag = (self.dq_yaw.abs() / 2.5).mean(dim=-1).clamp_max(2.0)
            stop_vx_g = 0.60 * torch.exp(-(vx_eff / 0.015).square()) + 0.40 * torch.exp(-(vx_eff / 0.060).square())
            stop_wz_g = 0.60 * torch.exp(-(filt_wz / 0.04).square()) + 0.40 * torch.exp(-(filt_wz / 0.15).square())
            r_stop = (
                3.60 * stop_vx_g * stop_wz_g
                - 14.0 * vx_eff.abs().clamp_max(0.25)
                - 4.0 * filt_wz.abs().clamp_max(0.50)
                - 2.20 * (dq_ten_mag + dq_yaw_mag)
                - 1.20 * act_delta_sq
                - 0.40 * (self.prev_yaw / self.yaw_span).square().mean(dim=-1)
                - 0.55 * a_eff.square().mean(dim=-1)
            )
            r_task = torch.where(is_stop, r_stop, r_vx + r_wz + straight_yaw_pen)

            r_vy = -1.20 * (long_vy / 0.06).square().clamp_max(2.0)
            vx_for_cot = torch.minimum(vx_eff, vx_cmd).clamp_min(0.04)
            cot_inst = (power_w / (self.env_weight_n * vx_for_cot)).clamp(0.0, 12.0)
            p_clamped = power_w.clamp(0.0, 45.0)
            cot_gate = ((vx_eff - 0.035) / 0.065).clamp(0.0, 1.0)
            r_cot = torch.where(
                is_stop,
                -0.020 * p_clamped,
                -0.22 * cot_gate * cot_inst - (0.001 + 0.005 * cot_gate) * p_clamped,
            )
            r_slip = torch.where(is_stop, torch.zeros_like(slip_ratio), -0.35 * slip_ratio)
            ten_act = a_eff[:, :12]
            ten_slack_pen = (0.14 - ten_act.mean(dim=-1)).clamp_min(0.0).square()
            ten_mod_bonus = torch.where(
                vx_cmd > 0.05,
                ten_act.std(dim=-1).clamp_max(0.45),
                torch.zeros_like(vx_cmd),
            )
            r_syn = torch.where(
                is_stop,
                torch.zeros_like(vx_eff),
                -0.65 * ten_slack_pen + 0.35 * ten_mod_bonus,
            )
            sat_ex = ((a_eff.abs() - 0.85) / 0.15).clamp_min(0.0)
            sat_pen = sat_ex.square().mean(dim=-1) + 0.35 * sat_ex.square().max(dim=-1).values
            min_up_z = R_h[:, :, 2, 2].min(dim=-1).values
            r_reg = (
                -0.14 * act_delta_sq
                - 1.20 * sat_pen
                - 2.80 * (1.0 - up_z).clamp_min(0.0)
                - 0.80 * (1.0 - min_up_z).clamp_min(0.0)
            )
            reward = (0.25 * (r_task + r_vy + r_cot + r_slip + r_syn + r_reg + 0.20)).float()
        elif self.reward_mode == 'min_cot':
            cot_inst = (power_w / (self.env_weight_n * vx_fwd.clamp_min(0.05))).clamp(0.0, 12.0)
            cot_pen = torch.where(vx_fwd > 0.03, cot_inst, torch.full_like(cot_inst, 6.0))
            sat_pen = (a_eff.abs() - 0.84).clamp_min(0.0).square().mean(dim=-1)
            reward = (0.25 * (
                16.5 * vx_fwd.clamp(-0.06, 0.26)
                + 0.25
                - 0.45 * cot_pen
                - 0.015 * power_w.clamp(0.0, 45.0)
                - 0.45 * slip_ratio
                - 0.80 * y_com.abs().clamp_max(0.5)
                - 0.40 * yaw_head.abs().clamp_max(1.0)
                - 0.14 * act_delta_sq
                - 2.00 * sat_pen
                - 0.60 * (1.0 - up_z).clamp_min(0.0)
            )).float()
        else:
            reward = (0.25 * (
                18.0 * vx_fwd.clamp(-0.06, 0.28)
                + 0.15
                - 0.80 * y_com.abs().clamp_max(0.5)
                - 0.45 * yaw_head.abs().clamp_max(1.0)
                - 0.16 * slip_ratio
                - 0.009 * power_w.clamp(0.0, 30.0)
                - 0.05 * act_delta_sq
                - 0.60 * (1.0 - up_z).clamp_min(0.0)
            )).float()

        self.step_count += 1
        if c.failed.ndim == 0:
            failed_flag = torch.full((self.n,), bool(c.failed.item()), device=self.device, dtype=torch.bool)
        else:
            failed_flag = c.failed.reshape(self.n).bool()
        non_finite = (~torch.isfinite(c.x).all(dim=(1, 2))) | (~torch.isfinite(c.v).all(dim=(1, 2))) | failed_flag
        fallen = (up_z < 0.72) | (com_after[:, 2] < 0.01) | (com_after[:, 2] > 0.35)
        terminated = non_finite | fallen
        truncated = (self.step_count >= self.episode_steps) & (~terminated)

        # Periodic external velocity push disturbances under full DR (branchless GPU update)
        if (self.dr_mode == 'full') and (self._push_steps > 0) and (self._dr_scale > 0.0):
            push_due = (self.step_count > 0) & ((self.step_count % self._push_steps) == 0) & (~(terminated | truncated))
            push_hit = push_due & (torch.rand((self.n,), generator=self.rng, device=self.device) < self.dr_cfg.push_prob)
            dv_xy_max = float(self.dr_cfg.push_xy_vel_max) * self._dr_scale
            dw_max = float(self.dr_cfg.push_yaw_vel_max) * self._dr_scale
            dv_xy = self._rand_u((self.n, 2), -dv_xy_max, dv_xy_max)
            dw_z = self._rand_u((self.n,), -dw_max, dw_max)
            c.v[:, :12, 0:2].add_(torch.where(push_hit[:, None, None], dv_xy[:, None, :], 0.0))
            c.v[:, :12, 5].add_(torch.where(push_hit[:, None], dw_z[:, None], 0.0))

        # Mid-episode terrain switching (branchless GPU update, excludes spatial crossing envs)
        if (self.spatial_zone_bounds is None) and (self.forced_terrain_id is None) and (not self.rigid_only):
            due_sw = self.switch_env & (~self.spatial_cross_env) & (self.step_count >= self.next_switch_step) & (~(terminated | truncated))
            n_t = self.n_terrains
            offset = torch.randint(1, n_t, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            switched = (self.terrain_id + offset) % n_t
            self.terrain_id.copy_(torch.where(due_sw, switched, self.terrain_id))
            sw_gap = torch.randint(self._sw_lo, self._sw_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            self.next_switch_step.copy_(torch.where(due_sw, self.step_count + sw_gap, self.next_switch_step))
            w_sw = F.one_hot(self.terrain_id, num_classes=n_t).to(dtype=self.dtype)
            self._apply_terrain_profile(w_sw, env_mask=due_sw)

        if self.tracking_mode and (self.forced_cmd is None):
            due_cmd = (self.step_count >= self.cmd_switch_step) & (~(terminated | truncated))
            if bool(due_cmd.any()):
                self._sample_commands(due_cmd)
            active_smooth = self._smooth_cmd_env & (self._cmd_target[:, 2] < 0.5) & (~(terminated | truncated))
            if bool(active_smooth.any()):
                alpha_cmd = 1.0 - math.exp(-self.policy_dt / 0.80)
                slewed = self.cmd[:, :2] + alpha_cmd * (self._cmd_target[:, :2] - self.cmd[:, :2])
                self.cmd[:, :2].copy_(torch.where(active_smooth[:, None], slewed, self.cmd[:, :2]))
                self.cmd[:, 2].copy_(torch.where(active_smooth, torch.zeros_like(self.cmd[:, 2]), self.cmd[:, 2]))

        reward = torch.where(terminated, torch.full_like(reward, -3.0), reward)
        done_mask = terminated | truncated
        last_frame, priv, est_tgt, _ = self._compute_sensors_and_targets(update_dq=False)
        self._hist_tmp[:, :-1].copy_(self.history[:, 1:])
        self._hist_tmp[:, -1].copy_(last_frame)
        self.history, self._hist_tmp = self._hist_tmp, self.history

        has_trunc = bool(truncated.any())
        terminal_obs = self.history.clone() if has_trunc else None
        terminal_priv = priv.clone() if has_trunc else None
        terminal_hm: torch.Tensor | None = None
        if has_trunc and self.use_lidar:
            self._update_heightmap()
            if self.last_heightmap is not None:
                terminal_hm = self.last_heightmap.clone()

        if self._branchless_done_reset:
            self._zero_reset(done_mask)
            frame_r, priv_r, est_r, _ = self._compute_sensors_and_targets(update_dq=False)
            self.history.copy_(torch.where(done_mask[:, None, None], frame_r[:, None, :], self.history))
            priv = torch.where(done_mask[:, None], priv_r, priv)
            est_tgt = torch.where(done_mask[:, None], est_r, est_tgt)
        elif bool(done_mask.any()):
            self._zero_reset(done_mask)
            frame_r, priv_r, est_r, _ = self._compute_sensors_and_targets(update_dq=False)
            self.history.copy_(torch.where(done_mask[:, None, None], frame_r[:, None, :], self.history))
            priv = torch.where(done_mask[:, None], priv_r, priv)
            est_tgt = torch.where(done_mask[:, None], est_r, est_tgt)
        obs_next = self.history.clone()
        self._update_heightmap()

        info = {
            'vx_fwd': vx_fwd.detach(),
            'vy_lat': vy_lat.detach(),
            'wz_body': wz_body.detach(),
            'cmd': self.cmd.detach().clone(),
            'slip_ratio': slip_ratio.detach(),
            'rut_m': rut_m.detach(),
            'power_w': power_w.detach(),
            'up_z': up_z.detach(),
            'terrain_id': self.terrain_id.detach(),
            'terrain_weights': self.terrain_weights.detach(),
            'y_com': y_com.detach(),
        }
        if terminal_obs is not None and terminal_priv is not None:
            info['terminal_obs'] = terminal_obs
            info['terminal_priv'] = terminal_priv
            if terminal_hm is not None:
                info['terminal_heightmap'] = terminal_hm
        if self.use_lidar and self.last_heightmap is not None:
            info['heightmap'] = self.last_heightmap.clone()
        return obs_next, priv, est_tgt, reward, terminated, truncated, info

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        ten_des, yaw_des, u_eff = self.map_action(action)
        return self.step_with_targets(ten_des, yaw_des, action_raw=u_eff)


@dataclass
class V2RLTrainConfig:
    out_dir: str = 'runs/v2_rl_multiterrain'
    envs: int = 512
    horizon: int = 64
    rollouts: int = 180
    epochs: int = 5
    minibatches: int = 16
    lr: float = 5.0e-4
    min_lr: float = 1.2e-4
    max_lr: float = 1.0e-3
    target_kl: float = 0.015
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    est_coef: float = 1.5
    entropy_coef: float = 0.004
    max_grad_norm: float = 0.8
    initial_std: float = 0.50
    mean_bound: float = 2.5
    seed: int = 2026
    eval_every: int = 20
    resume: str = ''
    init_weights: str = ''
    yaw_action_limit_deg: float = 29.0
    reward_mode: str = 'min_cot'
    rigid_only: bool = False
    terrain_count: int = 5
    dr_mode: str = 'terrain_only'
    dr_ramp_rollouts: int = 20
    heterogeneous_train: bool = False
    segmented_est: bool = False
    physics_backend: str = 'gpu_core'
    use_lidar: bool = False
    compound_obstacles: bool = False
    modality_mode: str = 'gated_fusion'
    tracking_mode: bool = False
    vx_max_m_s: float = 0.25
    wz_max_rad_s: float = 0.32
    track_ramp_rollouts: int = 25
    bc_warmup_steps: int = 0


def _policy_action(model: nn.Module, obs: torch.Tensor, hm: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(model, ProprioceptiveExteroceptiveActorCritic):
        return model.action(obs, hm)
    return model.action(obs)


@torch.no_grad()
def evaluate_v2_compound_suite(
    model: nn.Module,
    *,
    device: str | torch.device = 'cuda',
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES_4,
    yaw_action_limit_deg: float = 29.0,
    reward_mode: str = 'min_cot',
    segmented_est: bool = True,
    eval_seconds: float = 12.0,
    physics_backend: str = 'gpu_core',
) -> dict[str, Any]:
    """Evaluate proprioceptive or gated-fusion policy on flat heterogeneous crossing vs compound obstacles."""
    model.eval()
    t_names = tuple(terrain_names)
    bounds_x = (-0.55, -1.15, -1.75) if len(t_names) == 4 else (-0.45, -0.90, -1.35, -1.80)
    use_lidar = isinstance(model, ProprioceptiveExteroceptiveActorCritic)
    results: dict[str, Any] = {}
    for label, with_obs in (('flat_heterogeneous', False), ('compound_obstacles', True)):
        ev = V2MultiTerrainRLEnv(
            n=1, device=device, episode_seconds=eval_seconds + 2.0,
            yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
            terrain_names=t_names, dr_mode='none', per_plate_spatial=True,
            segmented_est=segmented_est, noise=False, seed=99,
            physics_backend=physics_backend, use_lidar=use_lidar,
            compound_obstacles=False,
        )
        ev.set_spatial_zones(bounds_x)
        obs, _, _ = ev.reset()
        if with_obs:
            ev.set_deterministic_compound_course()
        hm = ev.get_heightmap() if use_lidar else None
        steps = round(float(eval_seconds) / ev.policy_dt)
        warmup = max(1, round(1.0 / ev.policy_dt))
        vx_sum = 0.0
        pow_sum = 0.0
        gate_sum = 0.0
        gate_cnt = 0
        alive = True
        x0 = float(ev.core.x[0, :12, 0].mean().item())
        for st in range(steps):
            if hasattr(model, 'action_with_diagnostics'):
                act, _, g_m = model.action_with_diagnostics(obs, hm)
                if st >= warmup:
                    gate_sum += float(g_m.mean().item())
                    gate_cnt += 1
            else:
                act = _policy_action(model, obs, hm)
            obs, _, _, _, term, _, info = ev.step(act)
            if use_lidar:
                hm = info['heightmap']
            if st >= warmup:
                vx_sum += float(info['vx_fwd'].item())
                pow_sum += float(info['power_w'].item())
            if bool(term[0].item()):
                alive = False
                break
        x1 = float(ev.core.x[0, :12, 0].mean().item())
        n_s = max(1, st + 1 - warmup)
        vx_m = vx_sum / n_s
        pow_m = pow_sum / n_s
        entry: dict[str, Any] = {
            'dist_m': round(-(x1 - x0), 4),
            'vx_cm_s': round(vx_m * 100.0, 2),
            'cot': round(pow_m / max(float(ev.env_weight_n[0].item()) * max(vx_m, 0.01), 1e-4), 3),
            'survival': alive,
        }
        if gate_cnt > 0:
            entry['gate_mean'] = round(gate_sum / gate_cnt, 4)
        results[label] = entry
    model.train()
    return results


@torch.no_grad()
def benchmark_rom_vs_fullfem(
    model: nn.Module | None = None,
    *,
    device: str | torch.device = 'cuda',
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES,
    eval_seconds: float = 8.0,
    batch_sizes: tuple[int, ...] = (256, 512),
    segmented_est: bool = False,
) -> dict[str, Any]:
    """Compare 6-segment ``RomHyperCore`` (FP32) vs ``GPUCore`` (FP64) accuracy and throughput Pareto."""
    dev = torch.device(device)
    t_names = tuple(terrain_names)
    n_t = len(t_names)
    use_lidar = model is not None and isinstance(model, ProprioceptiveExteroceptiveActorCritic)
    if model is not None:
        model.eval()

    def _run_accuracy(backend: str) -> dict[str, Any]:
        ev = V2MultiTerrainRLEnv(
            n=n_t, device=dev, episode_seconds=eval_seconds + 2.0,
            terrain_names=t_names, dr_mode='none', noise=False,
            segmented_est=segmented_est, physics_backend=backend,
            use_lidar=use_lidar, seed=99,
        )
        ev.terrain_id.copy_(torch.arange(n_t, device=dev, dtype=torch.long))
        obs, _, _ = ev.reset()
        ev.terrain_id.copy_(torch.arange(n_t, device=dev, dtype=torch.long))
        ev.switch_env.fill_(False)
        ev._apply_terrain_profile(F.one_hot(ev.terrain_id, num_classes=n_t).to(dtype=ev.dtype))
        hm = ev.get_heightmap() if use_lidar else None

        steps = round(float(eval_seconds) / ev.policy_dt)
        warmup = max(1, round(1.5 / ev.policy_dt))
        n_eval = max(1, steps - warmup)
        vx_sum = torch.zeros(n_t, device=dev)
        pow_sum = torch.zeros(n_t, device=dev)
        rut_sum = torch.zeros(n_t, device=dev)
        x0 = ev.core.x[:, :12, 0].mean(dim=1).clone()
        seg_phases = torch.arange(6, device=dev, dtype=torch.float32) * (math.pi / 3.0)

        for st in range(steps):
            if model is not None:
                act = _policy_action(model, obs, hm)
                obs, _, _, _, _, _, info = ev.step(act)
            else:
                ph = 2.0 * math.pi * (st * ev.policy_dt) / 2.0
                wave = 0.72 * torch.sin(ph + seg_phases)
                ten = wave.repeat_interleave(2)[None, :].expand(n_t, 12)
                yaw = torch.zeros((n_t, 5), device=dev, dtype=torch.float32)
                act = torch.cat((ten, yaw), dim=-1)
                ten_des = (ev.ten_neutral + ten.to(dtype=ev.dtype) * ev.ten_span).clamp(ev.ten_lo, ev.ten_hi)
                yaw_des = yaw.to(dtype=ev.dtype)
                obs, _, _, _, _, _, info = ev.step_with_targets(ten_des, yaw_des, action_raw=act)
            if use_lidar:
                hm = info['heightmap']
            if st >= warmup:
                vx_sum += info['vx_fwd'].float()
                pow_sum += info['power_w'].float()
                rut_sum += info['rut_m'].float()
        x1 = ev.core.x[:, :12, 0].mean(dim=1)
        per_t: dict[str, Any] = {}
        for i, name in enumerate(t_names):
            vx_i = float(vx_sum[i].item() / n_eval)
            pow_i = float(pow_sum[i].item() / n_eval)
            rut_mm = float(rut_sum[i].item() / n_eval) * 1000.0
            per_t[name] = {
                'vx_cm_s': round(vx_i * 100.0, 2),
                'dist_m': round(float(-(x1[i] - x0[i]).item()), 4),
                'cot': round(pow_i / max(float(ev.env_weight_n[i].item()) * max(vx_i, 0.01), 1e-4), 3),
                'rut_mm': round(rut_mm, 3),
            }
        # Spatial per-plate crossing check
        ev_sp = V2MultiTerrainRLEnv(
            n=1, device=dev, episode_seconds=eval_seconds + 2.0,
            terrain_names=V2_TERRAIN_NAMES_4, dr_mode='none', noise=False,
            per_plate_spatial=True, segmented_est=segmented_est,
            physics_backend=backend, use_lidar=use_lidar, seed=99,
        )
        ev_sp.set_spatial_zones((-0.45, -0.90, -1.35))
        obs_sp, _, _ = ev_sp.reset()
        hm_sp = ev_sp.get_heightmap() if use_lidar else None
        x0_sp = float(ev_sp.core.x[0, :12, 0].mean().item())
        vx_sp = 0.0
        for st in range(steps):
            if model is not None:
                act_sp = _policy_action(model, obs_sp, hm_sp)
                obs_sp, _, _, _, term_sp, _, info_sp = ev_sp.step(act_sp)
            else:
                ph = 2.0 * math.pi * (st * ev_sp.policy_dt) / 2.0
                wave = 0.72 * torch.sin(ph + seg_phases)
                ten = wave.repeat_interleave(2)[None, :]
                yaw = torch.zeros((1, 5), device=dev, dtype=torch.float32)
                act_sp = torch.cat((ten, yaw), dim=-1)
                ten_des = (ev_sp.ten_neutral + ten.to(dtype=ev_sp.dtype) * ev_sp.ten_span).clamp(ev_sp.ten_lo, ev_sp.ten_hi)
                obs_sp, _, _, _, term_sp, _, info_sp = ev_sp.step_with_targets(ten_des, yaw.to(dtype=ev_sp.dtype), action_raw=act_sp)
            if use_lidar:
                hm_sp = info_sp['heightmap']
            if st >= warmup:
                vx_sp += float(info_sp['vx_fwd'].item())
            if bool(term_sp[0].item()):
                break
        x1_sp = float(ev_sp.core.x[0, :12, 0].mean().item())
        return {
            'per_terrain': per_t,
            'spatial_dist_m': round(-(x1_sp - x0_sp), 4),
            'spatial_vx_cm_s': round((vx_sp / max(1, st + 1 - warmup)) * 100.0, 2),
        }

    acc_fem = _run_accuracy('gpu_core')
    acc_rom = _run_accuracy('rom_hyper')

    parity: dict[str, Any] = {}
    for name in t_names:
        f_vx = acc_fem['per_terrain'][name]['vx_cm_s']
        r_vx = acc_rom['per_terrain'][name]['vx_cm_s']
        f_rut = acc_fem['per_terrain'][name]['rut_mm']
        r_rut = acc_rom['per_terrain'][name]['rut_mm']
        parity[name] = {
            'dvx_cm_s': round(r_vx - f_vx, 2),
            'vx_rel_err_pct': round(abs(r_vx - f_vx) / max(abs(f_vx), 1.0) * 100.0, 2),
            'drut_mm': round(r_rut - f_rut, 3),
        }

    throughput: dict[str, Any] = {}
    for B in batch_sizes:
        row: dict[str, Any] = {}
        for backend in ('gpu_core', 'rom_hyper'):
            ev = V2MultiTerrainRLEnv(
                n=int(B), device=dev, terrain_names=t_names,
                dr_mode='full', heterogeneous_train=True, per_plate_spatial=True,
                segmented_est=True, physics_backend=backend, seed=2026,
            )
            ev.reset()
            act = torch.zeros((int(B), ev.action_size), device=dev, dtype=torch.float32)
            for _ in range(3):
                ev.step(act)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_bench = 10
            for _ in range(n_bench):
                ev.step(act)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / n_bench
            # Also raw physics advance_steps timing (60 substeps = 1 policy step)
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            for _ in range(n_bench):
                if backend == 'rom_hyper':
                    ev.core.advance_steps(ev.steps_per_tick * ev.ticks_per_action, flat_no_pipe=False)
                else:
                    for _ in range(ev.ticks_per_action):
                        ev.core.advance_steps(ev.steps_per_tick)
            torch.cuda.synchronize()
            phys_ms = (time.perf_counter() - tp0) * 1000.0 / n_bench
            row[backend] = {
                'step_ms': round(ms, 2),
                'phys_ms': round(phys_ms, 2),
                'env_steps_per_s': round(float(B) * 1000.0 / max(ms, 1e-4), 1),
            }
            del ev
            torch.cuda.empty_cache()
        row['e2e_speedup'] = round(row['gpu_core']['step_ms'] / max(row['rom_hyper']['step_ms'], 1e-4), 2)
        row['phys_speedup'] = round(row['gpu_core']['phys_ms'] / max(row['rom_hyper']['phys_ms'], 1e-4), 2)
        throughput[f'B={B}'] = row

    return {
        'mode': 'policy' if model is not None else 'open_loop_gait',
        'accuracy_gpu_core_fp64': acc_fem,
        'accuracy_rom_hyper_fp32': acc_rom,
        'parity': parity,
        'throughput': throughput,
    }


@torch.no_grad()
def evaluate_v2_tracking_and_paths(
    model: nn.Module,
    *,
    device: str | torch.device = 'cuda',
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES,
    yaw_action_limit_deg: float = 29.0,
    vx_max_m_s: float = 0.25,
    wz_max_rad_s: float = 0.32,
    physics_backend: str = 'gpu_core',
    cmd_eval_env: V2MultiTerrainRLEnv | None = None,
    path_eval_env: V2MultiTerrainRLEnv | None = None,
) -> dict[str, Any]:
    """Evaluate 5-terrain velocity/yaw/stop command tracking AND closed-loop PathTracker following."""
    from serpworm.control.path_tracker import (
        BatchPathTracker,
        make_circle_path,
        make_figure8_path,
        make_scurve_path,
        make_uturn_path,
        make_v2_tracker_config,
        robot_pose_2d,
    )

    model.eval()
    dev = torch.device(device)
    t_names = tuple(terrain_names)
    n_t = len(t_names)
    use_lidar = isinstance(model, ProprioceptiveExteroceptiveActorCritic)

    # 1. Command tracking matrix: all terrains x 5 commands (slow, fast, left, right, stop)
    cmd_specs = (
        ('slow_straight', 0.10, 0.00, 0.0),
        ('fast_straight', 0.20, 0.00, 0.0),
        ('turn_left', 0.16, +0.24, 0.0),
        ('turn_right', 0.16, -0.24, 0.0),
        ('stop', 0.00, 0.00, 1.0),
    )
    n_c = len(cmd_specs)
    n_cmd_envs = n_t * n_c
    ev_c = cmd_eval_env if cmd_eval_env is not None else V2MultiTerrainRLEnv(
        n=n_cmd_envs, device=dev, episode_seconds=12.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode='min_cot',
        terrain_names=t_names, domain_rand=False, dr_mode='none',
        physics_backend=physics_backend, use_lidar=use_lidar,
        tracking_mode=True, vx_max_m_s=vx_max_m_s, wz_max_rad_s=wz_max_rad_s,
        noise=False, seed=101,
    )
    tid_c = torch.arange(n_t, device=dev, dtype=torch.long).repeat_interleave(n_c)
    vx_c = torch.tensor([s[1] for s in cmd_specs] * n_t, device=dev, dtype=ev_c.dtype)
    wz_c = torch.tensor([s[2] for s in cmd_specs] * n_t, device=dev, dtype=ev_c.dtype)
    st_c = torch.tensor([s[3] for s in cmd_specs] * n_t, device=dev, dtype=ev_c.dtype)
    # Run stop envs forward during warmup (0..1.5 s) then assert stop_flag at t=1.5 s to test braking+hold
    stop_mask_c = st_c > 0.5
    vx_init = torch.where(stop_mask_c, torch.full_like(vx_c, 0.18), vx_c)
    wz_init = torch.where(stop_mask_c, torch.zeros_like(wz_c), wz_c)
    st_init = torch.zeros_like(st_c)

    ev_c.set_command(vx_init, wz_init, st_init)
    obs_c, _, _ = ev_c.reset()
    ev_c.terrain_id.copy_(tid_c)
    ev_c.switch_env.fill_(False)
    ev_c._apply_terrain_profile(F.one_hot(tid_c, num_classes=n_t).to(dtype=ev_c.dtype))
    hm_c = ev_c.get_heightmap() if use_lidar else None

    cmd_steps = round(10.0 / ev_c.policy_dt)
    cmd_warm = max(1, round(1.5 / ev_c.policy_dt))
    stop_settle = max(cmd_warm + 1, round(3.0 / ev_c.policy_dt))
    vx_sum = torch.zeros(n_cmd_envs, device=dev)
    wz_sum = torch.zeros(n_cmd_envs, device=dev)
    pow_sum = torch.zeros(n_cmd_envs, device=dev)
    sat_sum = torch.zeros(n_cmd_envs, device=dev)
    sat_ten_sum = torch.zeros(n_cmd_envs, device=dev)
    sat_yaw_sum = torch.zeros(n_cmd_envs, device=dev)
    cnt_sum = torch.zeros(n_cmd_envs, device=dev)

    for st in range(cmd_steps):
        if st == cmd_warm:
            ev_c.set_command(vx_c, wz_c, st_c)
            ev_c.history[:, -1, 69] = (vx_c / ev_c.vx_scale).float()
            ev_c.history[:, -1, 70] = (wz_c / ev_c.wz_scale).float()
            ev_c.history[:, -1, 71] = st_c.float()
            obs_c[:, -1, 69:72].copy_(ev_c.history[:, -1, 69:72])
        act_c = _policy_action(model, obs_c, hm_c)
        obs_c, _, _, _, _, _, info_c = ev_c.step(act_c)
        if use_lidar:
            hm_c = info_c['heightmap']
        vx_use = ev_c.filt_vel[:, 0].float()
        wz_use = ev_c.filt_vel[:, 2].float()
        measure_nonstop = (st >= cmd_warm) & (~stop_mask_c)
        measure_stop = (st >= stop_settle) & stop_mask_c
        m_f = (measure_nonstop | measure_stop).float()
        vx_sum += vx_use * m_f
        wz_sum += wz_use * m_f
        pow_sum += info_c['power_w'].float() * m_f
        sat_int = (ev_c.prev_action.abs() > 0.94).float()
        sat_sum += sat_int.mean(dim=-1) * m_f
        sat_ten_sum += sat_int[:, :12].mean(dim=-1) * m_f
        sat_yaw_sum += sat_int[:, 12:17].mean(dim=-1) * m_f
        cnt_sum += m_f

    denom_c = cnt_sum.clamp_min(1.0)
    vx_mean_c = (vx_sum / denom_c).cpu().numpy()
    wz_mean_c = (wz_sum / denom_c).cpu().numpy()
    pow_mean_c = (pow_sum / denom_c).cpu().numpy()
    sat_mean_c = (sat_sum / denom_c).cpu().numpy()
    sat_ten_mean_c = (sat_ten_sum / denom_c).cpu().numpy()
    sat_yaw_mean_c = (sat_yaw_sum / denom_c).cpu().numpy()

    move_vx_errs: list[float] = []
    move_wz_errs: list[float] = []
    left_wzs: list[float] = []
    right_wzs: list[float] = []
    stop_vxs: list[float] = []
    cots_move: list[float] = []
    per_t_cmd: dict[str, Any] = {}
    for ti, tname in enumerate(t_names):
        t_dict: dict[str, Any] = {}
        for ci, (cname, vx_t, wz_t, st_t) in enumerate(cmd_specs):
            idx = ti * n_c + ci
            v_i = float(vx_mean_c[idx])
            w_i = float(wz_mean_c[idx])
            p_i = float(pow_mean_c[idx])
            cot_i = p_i / max(float(ev_c.env_weight_n[idx].item()) * max(v_i, 0.01), 1e-4)
            t_dict[cname] = {
                'vx_cm_s': round(v_i * 100.0, 2),
                'wz_rad_s': round(w_i, 4),
                'power_w': round(p_i, 3),
                'cot': round(cot_i, 3),
                'sat_pct': round(float(sat_mean_c[idx]) * 100.0, 2),
                'sat_ten_pct': round(float(sat_ten_mean_c[idx]) * 100.0, 2),
                'sat_yaw_pct': round(float(sat_yaw_mean_c[idx]) * 100.0, 2),
            }
            if st_t > 0.5:
                stop_vxs.append(abs(v_i) * 100.0)
            else:
                move_vx_errs.append(abs(v_i - vx_t) * 100.0)
                move_wz_errs.append(abs(w_i - wz_t))
                cots_move.append(cot_i)
                if wz_t > 0.05:
                    left_wzs.append(w_i)
                elif wz_t < -0.05:
                    right_wzs.append(w_i)
        per_t_cmd[tname] = t_dict

    cmd_summary = {
        'vx_mae_cm_s': round(float(np.mean(move_vx_errs)), 2),
        'wz_mae_rad_s': round(float(np.mean(move_wz_errs)), 4),
        'turn_left_wz': round(float(np.mean(left_wzs)) if left_wzs else 0.0, 4),
        'turn_right_wz': round(float(np.mean(right_wzs)) if right_wzs else 0.0, 4),
        'stop_vx_cm_s': round(float(np.mean(stop_vxs)) if stop_vxs else 0.0, 2),
        'mean_cot': round(float(np.mean(cots_move)) if cots_move else 0.0, 3),
        'sat_pct': round(float(np.mean(sat_mean_c)) * 100.0, 2),
        'sat_ten_pct': round(float(np.mean(sat_ten_mean_c)) * 100.0, 2),
        'sat_yaw_pct': round(float(np.mean(sat_yaw_mean_c)) * 100.0, 2),
        'per_terrain': per_t_cmd,
    }

    # 2. Closed-loop PathTracker benchmark across trajectories & all active terrains
    path_cases: list[tuple[str, str]] = [
        ('sand', 'scurve'),
        ('sand', 'uturn'),
        ('sand', 'circle'),
        ('sand', 'figure8'),
    ] + [(tn, 'scurve') for tn in t_names if tn != 'sand']
    n_p = len(path_cases)
    ev_p = path_eval_env if path_eval_env is not None else V2MultiTerrainRLEnv(
        n=n_p, device=dev, episode_seconds=26.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode='min_cot',
        terrain_names=t_names, domain_rand=False, dr_mode='none',
        physics_backend=physics_backend, use_lidar=use_lidar,
        tracking_mode=True, vx_max_m_s=vx_max_m_s, wz_max_rad_s=wz_max_rad_s,
        noise=False, seed=102,
    )
    ev_p.set_command(0.16, 0.0, 0.0)
    obs_p, _, _ = ev_p.reset()
    tid_p = torch.tensor([t_names.index(tn) for tn, _ in path_cases], device=dev, dtype=torch.long)
    ev_p.terrain_id.copy_(tid_p)
    ev_p.switch_env.fill_(False)
    ev_p._apply_terrain_profile(F.one_hot(tid_p, num_classes=n_t).to(dtype=ev_p.dtype))
    pos0, _ = robot_pose_2d(
        ev_p.core.x[0, :12, :3],
        head_weight=0.0,
        num_plates=12,
        front_heading_weight=0.0,
    )
    start_x = float(pos0[0])

    wz_tr = min(float(wz_max_rad_s), 0.30)
    paths = []
    cfgs = []
    for _, kind in path_cases:
        if kind == 'scurve':
            paths.append(make_scurve_path(length_m=2.6, amplitude_m=0.35, cycles=1.0, start_x=start_x))
            cfgs.append(make_v2_tracker_config(vx_nom_m_s=0.16, vx_min_m_s=0.10, wz_max_rad_s=wz_tr, lookahead_m=0.28))
        elif kind == 'uturn':
            paths.append(make_uturn_path(straight_m=0.65, radius_m=0.65, turn_sgn=+1.0, start_x=start_x))
            cfgs.append(make_v2_tracker_config(vx_nom_m_s=0.16, vx_min_m_s=0.10, wz_max_rad_s=wz_tr, lookahead_m=0.28))
        elif kind == 'circle':
            paths.append(make_circle_path(radius_m=0.70, turn_sgn=-1.0, start_x=start_x))
            cfg_c = make_v2_tracker_config(vx_nom_m_s=0.16, vx_min_m_s=0.10, wz_max_rad_s=wz_tr, lookahead_m=0.28)
            cfg_c.stop_at_goal = False
            cfgs.append(cfg_c)
        else:
            paths.append(make_figure8_path(radius_m=0.65, start_x=start_x))
            cfg_f = make_v2_tracker_config(vx_nom_m_s=0.16, vx_min_m_s=0.10, wz_max_rad_s=wz_tr, lookahead_m=0.28)
            cfg_f.stop_at_goal = False
            cfgs.append(cfg_f)

    tracker = BatchPathTracker(paths, cfgs)
    tracker.reset()
    hm_p = ev_p.get_heightmap() if use_lidar else None
    path_steps = round(24.0 / ev_p.policy_dt)
    path_warm = max(1, round(0.8 / ev_p.policy_dt))

    cte_hist = np.zeros((path_steps - path_warm, n_p), dtype=np.float64)
    herr_hist = np.zeros((path_steps - path_warm, n_p), dtype=np.float64)
    vx_acc_p = np.zeros(n_p, dtype=np.float64)
    pow_acc_p = np.zeros(n_p, dtype=np.float64)
    last_prog = np.zeros(n_p, dtype=np.float64)

    for st in range(path_steps):
        cmd_t, diag = tracker.step_from_plates(
            ev_p.core.x[:, :12, :3],
            device=dev,
            dtype=ev_p.dtype,
            num_plates=12,
            dt_s=ev_p.policy_dt,
        )
        ev_p.set_command(cmd_t[:, 0], cmd_t[:, 1], cmd_t[:, 2])
        cmd_norm = torch.stack((
            (cmd_t[:, 0] / ev_p.vx_scale).float(),
            (cmd_t[:, 1] / ev_p.wz_scale).float(),
            cmd_t[:, 2].float(),
        ), dim=-1)
        if st == 0:
            ev_p.history[:, :, 69:72].copy_(cmd_norm[:, None, :])
            obs_p[:, :, 69:72].copy_(cmd_norm[:, None, :])
        else:
            ev_p.history[:, -1, 69:72].copy_(cmd_norm)
            obs_p[:, -1, 69:72].copy_(cmd_norm)
        act_p = _policy_action(model, obs_p, hm_p)
        obs_p, _, _, _, _, _, info_p = ev_p.step(act_p)
        if use_lidar:
            hm_p = info_p['heightmap']
        if st >= path_warm:
            k = st - path_warm
            cte_hist[k] = np.abs(diag['cte_m']) * 100.0
            herr_hist[k] = np.abs(np.degrees(diag['heading_err_rad']))
            vx_acc_p += info_p['vx_fwd'].cpu().numpy()
            pow_acc_p += info_p['power_w'].cpu().numpy()
            last_prog = diag['progress_pct']

    n_pe = max(1, path_steps - path_warm)
    per_path: dict[str, Any] = {}
    for pi, (tn, pk) in enumerate(path_cases):
        vx_pi = float(vx_acc_p[pi] / n_pe)
        pw_pi = float(pow_acc_p[pi] / n_pe)
        cot_pi = pw_pi / max(float(ev_p.env_weight_n[pi].item()) * max(vx_pi, 0.01), 1e-4)
        per_path[f'{tn}_{pk}'] = {
            'cte_mean_cm': round(float(cte_hist[:, pi].mean()), 2),
            'cte_p95_cm': round(float(np.percentile(cte_hist[:, pi], 95)), 2),
            'heading_err_deg': round(float(herr_hist[:, pi].mean()), 2),
            'progress_pct': round(float(last_prog[pi]), 1),
            'cot': round(cot_pi, 3),
        }

    path_summary = {
        'mean_cte_cm': round(float(cte_hist.mean()), 2),
        'p95_cte_cm': round(float(np.percentile(cte_hist, 95)), 2),
        'mean_heading_err_deg': round(float(herr_hist.mean()), 2),
        'mean_progress_pct': round(float(last_prog.mean()), 1),
        'mean_cot': round(float(np.mean([v['cot'] for v in per_path.values()])), 3),
        'cases': per_path,
    }

    model.train()
    return {
        'cmd_tracking': cmd_summary,
        'path_tracking': path_summary,
    }


@torch.no_grad()
def evaluate_v2_dissertation_suite(
    model: nn.Module,
    *,
    device: str | torch.device = 'cuda',
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES_4,
    yaw_action_limit_deg: float = 29.0,
    reward_mode: str = 'min_cot',
    segmented_est: bool = False,
    stress_envs: int = 32,
    eval_seconds: float = 10.0,
    physics_backend: str = 'gpu_core',
) -> dict[str, Any]:
    """Run 3-part dissertation benchmark: isolated nominal, true per-plate spatial crossing, and full-DR stress."""
    model.eval()
    t_names = tuple(terrain_names)
    use_lidar = isinstance(model, ProprioceptiveExteroceptiveActorCritic)
    iso = evaluate_v2_4terrains(
        model, device=device, eval_seconds=eval_seconds,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
        terrain_names=t_names, physics_backend=physics_backend,
    )

    # 2. True per-plate 4-terrain spatial boundary crossing (-0.55, -1.15, -1.75)
    ev_sp = V2MultiTerrainRLEnv(
        n=1, device=device, episode_seconds=17.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
        terrain_names=t_names, domain_rand=False, noise=False,
        dr_mode='none', per_plate_spatial=True, segmented_est=segmented_est,
        physics_backend=physics_backend, use_lidar=use_lidar, seed=99,
    )
    bounds_x = (-0.55, -1.15, -1.75) if len(t_names) == 4 else (-0.45, -0.90, -1.35, -1.80)
    ev_sp.set_spatial_zones(bounds_x)
    obs_sp, _, _ = ev_sp.reset()
    hm_sp = ev_sp.get_heightmap() if use_lidar else None
    sp_steps = round(15.0 / ev_sp.policy_dt)
    sp_warmup = max(1, round(1.0 / ev_sp.policy_dt))
    sp_vx_sum = 0.0
    sp_pow_sum = 0.0
    sp_max_fr_diff = 0.0
    zones_seen: set[int] = set()
    x0 = float(ev_sp.core.x[0, :12, 0].mean().item())
    for st in range(sp_steps):
        act_sp = _policy_action(model, obs_sp, hm_sp)
        obs_sp, _, _, _, term_sp, _, info_sp = ev_sp.step(act_sp)
        if use_lidar:
            hm_sp = info_sp['heightmap']
        com_x = float(ev_sp.core.x[0, :12, 0].mean().item())
        z_idx = int(sum(com_x < b for b in bounds_x))
        zones_seen.add(z_idx)
        fr_diff = float((ev_sp.last_roll_front[0] - ev_sp.last_roll_rear[0]).abs().item())
        if fr_diff > sp_max_fr_diff:
            sp_max_fr_diff = fr_diff
        if st >= sp_warmup:
            sp_vx_sum += float(info_sp['vx_fwd'].item())
            sp_pow_sum += float(info_sp['power_w'].item())
        if bool(term_sp[0].item()):
            break
    x1 = float(ev_sp.core.x[0, :12, 0].mean().item())
    n_sp = max(1, st + 1 - sp_warmup)
    sp_vx_mean = sp_vx_sum / n_sp
    sp_pow_mean = sp_pow_sum / n_sp
    spatial_res = {
        'dist_m': round(-(x1 - x0), 4),
        'vx_cm_s': round(sp_vx_mean * 100.0, 2),
        'cot': round(sp_pow_mean / max(float(ev_sp.env_weight_n[0].item()) * max(sp_vx_mean, 0.01), 1e-4), 3),
        'zones_reached': len(zones_seen),
        'max_front_rear_roll_diff': round(sp_max_fr_diff, 4),
    }

    # 3. Full hardware non-idealities + 20-40 ms delay + biases + push stress test
    n_s = max(1, int(stress_envs))
    ev_st = V2MultiTerrainRLEnv(
        n=n_s, device=device, episode_seconds=eval_seconds + 2.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
        terrain_names=t_names, dr_mode='full', heterogeneous_train=True,
        per_plate_spatial=True, segmented_est=segmented_est, noise=True,
        physics_backend=physics_backend, use_lidar=use_lidar, seed=2027,
    )
    obs_st, _, _ = ev_st.reset()
    hm_st = ev_st.get_heightmap() if use_lidar else None
    st_steps = round(float(eval_seconds) / ev_st.policy_dt)
    alive = torch.ones(n_s, device=ev_st.device, dtype=torch.bool)
    vx_acc = torch.zeros(n_s, device=ev_st.device, dtype=torch.float32)
    pow_acc = torch.zeros(n_s, device=ev_st.device, dtype=torch.float32)
    work_acc = torch.zeros(n_s, device=ev_st.device, dtype=torch.float64)
    wdist_acc = torch.zeros(n_s, device=ev_st.device, dtype=torch.float64)
    slip_acc = torch.zeros(n_s, device=ev_st.device, dtype=torch.float32)
    cnt_acc = torch.zeros(n_s, device=ev_st.device, dtype=torch.float32)
    dt_p = float(ev_st.policy_dt)
    for st in range(st_steps):
        # Capture live per-env weights BEFORE step() auto-resets terminated/truncated envs!
        w_env_pre = ev_st.env_weight_n.to(torch.float64).clone()
        act_st = _policy_action(model, obs_st, hm_st)
        obs_st, _, _, _, term_st, _, info_st = ev_st.step(act_st)
        if use_lidar:
            hm_st = info_st['heightmap']
        if st >= sp_warmup:
            af = alive.float()
            af64 = alive.to(torch.float64)
            vx_step = info_st['vx_fwd'].to(torch.float64)
            pw_step = info_st['power_w'].to(torch.float64)
            vx_acc += vx_step.float() * af
            pow_acc += pw_step.float() * af
            work_acc += pw_step * dt_p * af64
            wdist_acc += w_env_pre * vx_step.clamp_min(0.01) * dt_p * af64
            slip_acc += info_st['slip_ratio'].float() * af
            cnt_acc += af
        alive &= (~term_st)
    denom = cnt_acc.clamp_min(1.0)
    vx_per = vx_acc / denom
    slip_per = slip_acc / denom
    valid_cot = cnt_acc > 0.0
    cot_per = work_acc / wdist_acc.clamp_min(1e-4)
    mean_cot_val = float(cot_per[valid_cot].mean().item()) if bool(valid_cot.any()) else 0.0
    st_vx_mean = float(vx_per.mean().item())
    stress_res = {
        'envs': n_s,
        'survival_pct': round(float(alive.float().mean().item()) * 100.0, 2),
        'mean_vx_cm_s': round(st_vx_mean * 100.0, 2),
        'mean_cot': round(mean_cot_val, 3),
        'mean_slip_pct': round(float(slip_per.mean().item()) * 100.0, 2),
    }

    model.train()
    return {
        'isolated': iso,
        'spatial_crossing': spatial_res,
        'stress_full_dr': stress_res,
    }


@torch.no_grad()
def evaluate_v2_4terrains(
    model: nn.Module,
    *,
    device: str | torch.device = 'cuda',
    eval_seconds: float = 10.0,
    yaw_action_limit_deg: float = 29.0,
    reward_mode: str = 'min_cot',
    terrain_names: tuple[str, ...] | None = None,
    include_rigid_eval: bool = False,
    eval_env: V2MultiTerrainRLEnv | None = None,
    physics_backend: str = 'gpu_core',
) -> dict[str, Any]:
    """Deterministic single-terrain benchmarks comparing RL policy across all active terrains."""
    model.eval()
    t_names = tuple(V2_TERRAIN_NAMES if terrain_names is None else terrain_names)
    n_t = len(t_names)
    use_lidar = isinstance(model, ProprioceptiveExteroceptiveActorCritic)
    ev = eval_env if eval_env is not None else V2MultiTerrainRLEnv(
        n=n_t, device=device, episode_seconds=eval_seconds + 2.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
        terrain_names=t_names, domain_rand=False, noise=False,
        physics_backend=physics_backend, use_lidar=use_lidar, seed=99,
    )
    ev.terrain_id.copy_(torch.arange(n_t, device=ev.device, dtype=torch.long))
    obs, _, _ = ev.reset()
    ev.terrain_id.copy_(torch.arange(n_t, device=ev.device, dtype=torch.long))
    ev.switch_env.fill_(False)
    ev._apply_terrain_profile(F.one_hot(ev.terrain_id, num_classes=n_t).to(dtype=ev.dtype))
    hm = ev.get_heightmap() if use_lidar else None

    steps = round(float(eval_seconds) / ev.policy_dt)
    warmup = max(1, round(1.5 / ev.policy_dt))
    n_eval = max(1, steps - warmup)
    ten_buf = torch.empty((n_eval, n_t, 12), device=ev.device, dtype=torch.float32)
    vx_sum = torch.zeros(n_t, device=ev.device)
    slip_sum = torch.zeros(n_t, device=ev.device)
    pow_sum = torch.zeros(n_t, device=ev.device)
    t_sum = torch.zeros(n_t, device=ev.device)
    yaw_sq_sum = torch.zeros(n_t, device=ev.device)
    x_start = ev.core.x[:, :12, 0].mean(dim=1).clone()

    rad2deg = 180.0 / math.pi
    for st in range(steps):
        act = _policy_action(model, obs, hm)
        obs, _, _, _, _, _, info = ev.step(act)
        if use_lidar:
            hm = info['heightmap']
        if st >= warmup:
            ten_buf[st - warmup].copy_(ev.core.servo * rad2deg)
            vx_sum += info['vx_fwd'].float()
            slip_sum += info['slip_ratio'].float()
            pow_sum += info['power_w'].float()
            t_sum += ev.core.tension.abs().mean(dim=(1, 2)).float()
            yaw_sq_sum += (ev.core.yaw * rad2deg).square().mean(dim=-1).float()

    x_end = ev.core.x[:, :12, 0].mean(dim=1)
    ten_arr = ten_buf.detach().cpu().numpy()  # [T, n_t, 12]
    per_t: dict[str, Any] = {}
    mean_vx = 0.0
    mean_cot = 0.0
    min_vx_cm_s = 1e9
    for i, name in enumerate(t_names):
        vx_i = float(vx_sum[i].item() / n_eval)
        dist_i = float(-(x_end[i] - x_start[i]).item())
        pow_i = float(pow_sum[i].item() / n_eval)
        mg = float(ev.env_weight_n[i].item())
        cot_i = pow_i / max(mg * max(vx_i, 0.01), 1e-4)
        freq_i, amp_i = compute_gait_metrics(ten_arr[:, i, :], ev.policy_dt)
        yaw_rms_i = math.sqrt(float(yaw_sq_sum[i].item() / n_eval))
        per_t[name] = {
            'vx_cm_s': round(vx_i * 100.0, 2),
            'dist_m': round(dist_i, 4),
            'slip_pct': round(float(slip_sum[i].item() / n_eval) * 100.0, 2),
            'power_w': round(pow_i, 3),
            'cot': round(cot_i, 3),
            'dom_freq_hz': round(freq_i, 3),
            'stroke_amp_deg': round(amp_i, 2),
            'yaw_rms_deg': round(yaw_rms_i, 2),
            'mean_tension_n': round(float(t_sum[i].item() / n_eval), 2),
        }
        mean_vx += vx_i
        mean_cot += cot_i
        min_vx_cm_s = min(min_vx_cm_s, vx_i * 100.0)

    out_eval: dict[str, Any] = {
        'mean_vx_cm_s': round((mean_vx / n_t) * 100.0, 2),
        'mean_cot': round(mean_cot / n_t, 3),
        'min_vx_cm_s': round(min_vx_cm_s, 2),
        'per_terrain': per_t,
    }

    if include_rigid_eval:
        ev_r = V2MultiTerrainRLEnv(
            n=1, device=device, episode_seconds=eval_seconds + 2.0,
            yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
            terrain_names=t_names, rigid_only=True, domain_rand=False, noise=False,
            physics_backend=physics_backend, use_lidar=use_lidar, seed=99,
        )
        obs_r, _, _ = ev_r.reset()
        hm_r = ev_r.get_heightmap() if use_lidar else None
        vx_r_acc = 0.0
        pow_r_acc = 0.0
        for st in range(steps):
            act_r = _policy_action(model, obs_r, hm_r)
            obs_r, _, _, _, _, _, info_r = ev_r.step(act_r)
            if use_lidar:
                hm_r = info_r['heightmap']
            if st >= warmup:
                vx_r_acc += float(info_r['vx_fwd'].item())
                pow_r_acc += float(info_r['power_w'].item())
        vx_r_mean = vx_r_acc / float(n_eval)
        pow_r_mean = pow_r_acc / float(n_eval)
        out_eval['rigid_floor_vx_cm_s'] = round(vx_r_mean * 100.0, 2)
        out_eval['rigid_floor_cot'] = round(pow_r_mean / max(float(ev_r.env_weight_n[0].item()) * max(vx_r_mean, 0.01), 1e-4), 3)

    model.train()
    return out_eval


def _pretrain_v2_tracking_cpg_bc(
    model: ProprioceptiveEstimatorActorCritic,
    env: V2MultiTerrainRLEnv,
    cfg: V2RLTrainConfig,
    obs_p_t: torch.Tensor,
    obs_s_t: torch.Tensor,
    priv_s_t: torch.Tensor,
    out_dir: Path,
) -> dict[str, Any]:
    """Closed-loop behavioral cloning warm-start on a command-conditioned +seg CPG teacher."""
    dev = env.device
    t_bc = int(cfg.bc_warmup_steps)
    n_env = int(cfg.envs)
    t_start = time.perf_counter()

    env.set_dr_scale(0.5 if cfg.dr_mode == 'full' else 0.0)
    env.set_track_ramp(1.0)
    obs, priv, est_tgt = env.reset()

    bc_obs = torch.empty((t_bc, n_env, env.history_len, env.frame_size), device=dev, dtype=torch.float32)
    bc_priv = torch.empty((t_bc, n_env, env.privileged_size), device=dev, dtype=torch.float32)
    bc_est = torch.empty((t_bc, n_env, env.est_size), device=dev, dtype=torch.float32)
    bc_act = torch.empty((t_bc, n_env, env.action_size), device=dev, dtype=torch.float32)
    bc_rew = torch.empty((t_bc, n_env), device=dev, dtype=torch.float32)
    bc_done = torch.empty((t_bc, n_env), device=dev, dtype=torch.float32)

    phi = torch.zeros(n_env, device=dev, dtype=env.dtype)
    seg_phases = torch.arange(6, device=dev, dtype=env.dtype) * (math.pi / 3.0)
    yaw_phases = torch.arange(5, device=dev, dtype=env.dtype) * (2.0 * math.pi / 5.0)
    yaw_amp_rad = math.radians(24.0)
    inv_delta = 1.0 / max(float(env.delta_step_scale), 1e-4)

    with torch.no_grad():
        for t in range(t_bc):
            vx_cmd = env.cmd[:, 0]
            wz_cmd = env.cmd[:, 1]
            is_stop = env.cmd[:, 2] > 0.5
            v_ratio = (vx_cmd / 0.16).clamp(0.35, 1.25)
            freq_hz = 1.10 + 1.00 * v_ratio
            amp_s = (vx_cmd / 0.16).clamp(0.45, 1.05)
            dphi = (2.0 * math.pi * env.policy_dt) * torch.where(is_stop, torch.zeros_like(freq_hz), freq_hz)
            phi = phi + dphi

            u_des = torch.zeros((n_env, env.action_size), device=dev, dtype=env.dtype)
            deg_s = 90.0 + amp_s[:, None] * (28.0 + 32.0 * torch.sin(phi[:, None] + seg_phases[None, :]))
            u_t = ((deg_s - 90.0) / 64.0).clamp(-0.92, 0.92)
            u_des[:, 0:12:2] = u_t
            u_des[:, 1:12:2] = u_t

            y_rad = (
                amp_s[:, None] * yaw_amp_rad * torch.sin(phi[:, None] + yaw_phases[None, :])
                + 1.15 * wz_cmd[:, None]
            )
            u_des[:, 12:17] = (y_rad / env.yaw_span).clamp(-0.92, 0.92)
            u_des = torch.where(is_stop[:, None], torch.zeros_like(u_des), u_des)

            a_tgt = ((u_des - env.prev_action) * inv_delta).clamp(-0.92, 0.92).float()
            noise_a = torch.where(is_stop[:, None], torch.zeros_like(a_tgt), 0.05 * torch.randn_like(a_tgt))
            a_exec = (a_tgt + noise_a).clamp(-0.98, 0.98)

            obs_last = obs[:, -1, :]
            m_obs_last = obs_last.index_select(-1, obs_p_t) * obs_s_t
            m_priv_cur = priv * priv_s_t
            model.obs_norm.update(torch.cat((obs_last, m_obs_last), dim=0))
            model.priv_norm.update(torch.cat((priv, m_priv_cur), dim=0))

            bc_obs[t].copy_(obs)
            bc_priv[t].copy_(priv)
            bc_est[t].copy_(est_tgt)
            bc_act[t].copy_(a_tgt)

            obs, priv, est_tgt, rew, term, trunc, _ = env.step(a_exec)
            done_b = term | trunc
            bc_rew[t].copy_(rew)
            bc_done[t].copy_(done_b.float())
            phi = torch.where(done_b, torch.zeros_like(phi), phi)

    gamma = float(cfg.gamma)
    bc_ret = torch.empty_like(bc_rew)
    running = (bc_rew[-1] / max(1.0 - gamma, 1e-4)).clamp(-15.0, 35.0)
    for t in range(t_bc - 1, -1, -1):
        running = bc_rew[t] + gamma * (1.0 - bc_done[t]) * running
        bc_ret[t].copy_(running)

    f_obs = bc_obs.reshape(-1, env.history_len, env.frame_size)
    f_priv = bc_priv.reshape(-1, env.privileged_size)
    f_est = bc_est.reshape(-1, env.est_size)
    f_act = bc_act.reshape(-1, env.action_size)
    f_ret = bc_ret.reshape(-1)
    m_obs, m_priv, m_est, m_act = mirror_v2_batch(f_obs, f_priv, f_est, f_act)

    all_obs = torch.cat((f_obs, m_obs), dim=0)
    all_priv = torch.cat((f_priv, m_priv), dim=0)
    all_est = torch.cat((f_est, m_est), dim=0)
    all_act = torch.cat((f_act, m_act), dim=0)
    all_ret = torch.cat((f_ret, f_ret), dim=0)

    bc_epochs = 30
    bc_mb = 2048
    m_tot = int(all_obs.shape[0])
    bc_opt = torch.optim.Adam(model.parameters(), lr=1.0e-3, eps=1e-5, fused=(dev.type == 'cuda'))
    bc_sched = torch.optim.lr_scheduler.CosineAnnealingLR(bc_opt, T_max=bc_epochs, eta_min=1.0e-4)
    model.train()
    last_l_act = 0.0
    last_l_est = 0.0
    for _ in range(bc_epochs):
        perm = torch.randperm(m_tot, device=dev)
        acc_act = 0.0
        acc_est = 0.0
        n_b = 0
        for s0 in range(0, m_tot, bc_mb):
            idx = perm[s0 : s0 + bc_mb]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                act_p, est_p = model.action_with_estimate(all_obs[idx])
                val_p = model.value(all_obs[idx], all_priv[idx])
                l_act = F.mse_loss(act_p, all_act[idx])
                l_est = F.mse_loss(est_p, all_est[idx])
                l_val = F.huber_loss(val_p, all_ret[idx], delta=5.0)
                loss = l_act + 1.5 * l_est + 0.10 * l_val
            bc_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            bc_opt.step()
            acc_act += float(l_act.detach().item())
            acc_est += float(l_est.detach().item())
            n_b += 1
        bc_sched.step()
        last_l_act = acc_act / max(n_b, 1)
        last_l_est = acc_est / max(n_b, 1)

    model.logstd.data.fill_(math.log(0.26))
    wall_s = time.perf_counter() - t_start
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'rollout': 0,
            'bc_warmup_steps': t_bc,
            'bc_loss_act': last_l_act,
            'bc_loss_est': last_l_est,
            'frame_size': env.frame_size,
            'history_len': env.history_len,
            'privileged_size': env.privileged_size,
            'est_size': env.est_size,
            'action_size': env.action_size,
            'mean_bound': cfg.mean_bound,
            'policy_dt_s': env.policy_dt,
            'action_mode': env.action_mode,
            'delta_step_scale': env.delta_step_scale,
            'yaw_action_limit_deg': float(cfg.yaw_action_limit_deg),
            'servo_filter_tau_s': float(env.hw.servo_filter_tau_s),
            'servo_slew_rad_s': float(env.hw.servo_slew_rad_s),
            'yaw_filter_tau_s': float(env.hw.yaw_filter_tau_s),
            'yaw_slew_rad_s': float(env.hw.yaw_slew_rad_s),
            'reward_mode': str(cfg.reward_mode),
            'rigid_only': bool(cfg.rigid_only),
            'terrain_names': list(env.terrain_names),
            'dr_mode': str(cfg.dr_mode),
            'heterogeneous_train': bool(cfg.heterogeneous_train),
            'segmented_est': bool(cfg.segmented_est),
            'physics_backend': str(cfg.physics_backend),
            'use_lidar': False,
            'compound_obstacles': bool(cfg.compound_obstacles),
            'modality_mode': str(cfg.modality_mode),
            'lidar_grid_shape': list(env.lidar_grid_shape),
            'tracking_mode': bool(cfg.tracking_mode),
            'vx_max_m_s': float(cfg.vx_max_m_s),
            'wz_max_rad_s': float(cfg.wz_max_rad_s),
        },
        out_dir / 'bc_init.pt',
    )
    print(f'[BC Warmup] loss_act={last_l_act:.5f} loss_est={last_l_est:.5f} wall_s={wall_s:.1f}s', flush=True)
    return {'loss_act': round(last_l_act, 6), 'loss_est': round(last_l_est, 6), 'wall_s': round(wall_s, 1)}


def train_v2_multiterrain_rl(cfg: V2RLTrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    torch.manual_seed(cfg.seed)

    t_names = V2_TERRAIN_NAMES_4 if int(cfg.terrain_count) == 4 else V2_TERRAIN_NAMES
    use_lidar = bool(cfg.use_lidar)
    env = V2MultiTerrainRLEnv(
        n=cfg.envs, device=dev,
        yaw_action_limit_deg=cfg.yaw_action_limit_deg,
        reward_mode=cfg.reward_mode,
        terrain_names=t_names,
        rigid_only=bool(cfg.rigid_only),
        domain_rand=(cfg.dr_mode != 'none'),
        dr_mode=cfg.dr_mode,
        heterogeneous_train=bool(cfg.heterogeneous_train),
        segmented_est=bool(cfg.segmented_est),
        physics_backend=str(cfg.physics_backend),
        use_lidar=use_lidar,
        compound_obstacles=bool(cfg.compound_obstacles),
        tracking_mode=bool(cfg.tracking_mode),
        vx_max_m_s=float(cfg.vx_max_m_s),
        wz_max_rad_s=float(cfg.wz_max_rad_s),
        noise=True, seed=cfg.seed,
    )
    if cfg.dr_mode == 'full' and cfg.dr_ramp_rollouts > 0:
        env.set_dr_scale(1.0 / max(1, int(cfg.dr_ramp_rollouts)))
    if cfg.tracking_mode and cfg.track_ramp_rollouts > 0:
        env.set_track_ramp(1.0 / max(1, int(cfg.track_ramp_rollouts)))
    if use_lidar:
        model: nn.Module = ProprioceptiveExteroceptiveActorCritic(
            frame_size=env.frame_size,
            history_len=env.history_len,
            privileged_size=env.privileged_size,
            est_size=env.est_size,
            action_size=env.action_size,
            map_shape=env.lidar_grid_shape,
            modality_mode=str(cfg.modality_mode),
            initial_std=cfg.initial_std,
            mean_bound=cfg.mean_bound,
        ).to(dev)
    else:
        model = ProprioceptiveEstimatorActorCritic(
            frame_size=env.frame_size,
            history_len=env.history_len,
            privileged_size=env.privileged_size,
            est_size=env.est_size,
            action_size=env.action_size,
            initial_std=cfg.initial_std,
            mean_bound=cfg.mean_bound,
        ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5, fused=(dev.type == 'cuda'))
    eval_env_cache: V2MultiTerrainRLEnv | None = None
    cmd_eval_cache: V2MultiTerrainRLEnv | None = None
    path_eval_cache: V2MultiTerrainRLEnv | None = None

    lr_cur = float(cfg.lr)
    best_score = -1e9
    start_rollout = 0
    history_log: list[dict[str, Any]] = []
    prog_path = out_dir / 'train_progress.json'
    if cfg.resume and Path(cfg.resume).is_file():
        ckpt = torch.load(cfg.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        if 'optimizer_state_dict' in ckpt:
            opt.load_state_dict(ckpt['optimizer_state_dict'])
            lr_cur = float(opt.param_groups[0]['lr'])
        start_rollout = int(ckpt.get('rollout', 0))
        best_score = float(ckpt.get('best_score', -1e9))
        if prog_path.is_file():
            try:
                old_p = json.loads(prog_path.read_text(encoding='utf-8'))
                history_log = list(old_p.get('history', []))[:start_rollout]
            except Exception:
                pass
        print(f'[Resume] Loaded {cfg.resume} at rollout {start_rollout}/{cfg.rollouts} (best={best_score:.2f} cm/s)', flush=True)
    elif cfg.init_weights and Path(cfg.init_weights).is_file():
        ckpt = torch.load(cfg.init_weights, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        model.logstd.data.clamp_min_(math.log(0.32))
        print(f'[InitWeights] Warm-started from {cfg.init_weights} (logstd >= log(0.32))', flush=True)

    obs_p_t, obs_s_t, priv_s_t, _, _, _ = _get_v2_mirror_tables(
        dev,
        n_terrains=env.n_terrains,
        est_size=env.est_size,
        extra_priv=10 if env.est_size == 11 else 0,
        frame_size=env.frame_size,
    )
    obs_s_t = obs_s_t.to(dtype=torch.float32)
    priv_s_t = priv_s_t.to(dtype=torch.float32)

    if (
        int(cfg.bc_warmup_steps) > 0
        and cfg.tracking_mode
        and (not use_lidar)
        and (not cfg.resume)
        and (not cfg.init_weights)
        and isinstance(model, ProprioceptiveEstimatorActorCritic)
    ):
        bc_stats = _pretrain_v2_tracking_cpg_bc(model, env, cfg, obs_p_t, obs_s_t, priv_s_t, out_dir)
        if cmd_eval_cache is None:
            cmd_eval_cache = V2MultiTerrainRLEnv(
                n=len(t_names) * 5, device=dev, episode_seconds=12.0,
                yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                reward_mode=cfg.reward_mode, terrain_names=t_names,
                domain_rand=False, dr_mode='none',
                segmented_est=bool(cfg.segmented_est),
                physics_backend='gpu_core', use_lidar=use_lidar,
                tracking_mode=True, vx_max_m_s=float(cfg.vx_max_m_s),
                wz_max_rad_s=float(cfg.wz_max_rad_s),
                noise=False, seed=101,
            )
        if path_eval_cache is None:
            path_eval_cache = V2MultiTerrainRLEnv(
                n=3 + len(t_names), device=dev, episode_seconds=26.0,
                yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                reward_mode=cfg.reward_mode, terrain_names=t_names,
                domain_rand=False, dr_mode='none',
                segmented_est=bool(cfg.segmented_est),
                physics_backend='gpu_core', use_lidar=use_lidar,
                tracking_mode=True, vx_max_m_s=float(cfg.vx_max_m_s),
                wz_max_rad_s=float(cfg.wz_max_rad_s),
                noise=False, seed=102,
            )
        ev_bc = evaluate_v2_tracking_and_paths(
            model, device=dev, terrain_names=t_names,
            yaw_action_limit_deg=cfg.yaw_action_limit_deg,
            vx_max_m_s=float(cfg.vx_max_m_s),
            wz_max_rad_s=float(cfg.wz_max_rad_s),
            physics_backend='gpu_core',
            cmd_eval_env=cmd_eval_cache,
            path_eval_env=path_eval_cache,
        )
        cmd_s = ev_bc['cmd_tracking']
        path_s = ev_bc['path_tracking']
        turn_sep = float(cmd_s['turn_left_wz']) - float(cmd_s['turn_right_wz'])
        score_bc = (
            float(path_s['mean_progress_pct'])
            - 3.5 * float(cmd_s['vx_mae_cm_s'])
            - 60.0 * float(cmd_s['wz_mae_rad_s'])
            - 2.0 * float(cmd_s['stop_vx_cm_s'])
            - 1.5 * float(path_s['mean_cte_cm'])
            - 8.0 * max(0.0, float(cmd_s['mean_cot']) - 0.8)
        )
        if turn_sep < 0.08:
            score_bc -= 50.0
        print(
            f"[BC Eval] vxMAE={cmd_s['vx_mae_cm_s']:.2f} wzMAE={cmd_s['wz_mae_rad_s']:.3f} "
            f"L/R=({cmd_s['turn_left_wz']:+.2f},{cmd_s['turn_right_wz']:+.2f}) "
            f"stop={cmd_s['stop_vx_cm_s']:.2f} CoT={cmd_s['mean_cot']:.2f} "
            f"sat={cmd_s['sat_pct']:.1f}%(T{cmd_s['sat_ten_pct']:.0f}/Y{cmd_s['sat_yaw_pct']:.0f}) | "
            f"Path prog={path_s['mean_progress_pct']:.1f}% cte={path_s['mean_cte_cm']:.2f}cm "
            f"(score={score_bc:6.2f})",
            flush=True,
        )
        history_log.append({
            'rollout': 0,
            'bc_stats': bc_stats,
            'score': round(score_bc, 3),
            'eval': ev_bc,
        })
        if score_bc >= best_score:
            best_score = score_bc
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'rollout': 0,
                    'best_score': best_score,
                    'eval': ev_bc,
                    'frame_size': env.frame_size,
                    'history_len': env.history_len,
                    'privileged_size': env.privileged_size,
                    'est_size': env.est_size,
                    'action_size': env.action_size,
                    'mean_bound': cfg.mean_bound,
                    'policy_dt_s': env.policy_dt,
                    'action_mode': env.action_mode,
                    'delta_step_scale': env.delta_step_scale,
                    'yaw_action_limit_deg': float(cfg.yaw_action_limit_deg),
                    'servo_filter_tau_s': float(env.hw.servo_filter_tau_s),
                    'servo_slew_rad_s': float(env.hw.servo_slew_rad_s),
                    'yaw_filter_tau_s': float(env.hw.yaw_filter_tau_s),
                    'yaw_slew_rad_s': float(env.hw.yaw_slew_rad_s),
                    'reward_mode': str(cfg.reward_mode),
                    'rigid_only': bool(cfg.rigid_only),
                    'terrain_names': list(t_names),
                    'dr_mode': str(cfg.dr_mode),
                    'heterogeneous_train': bool(cfg.heterogeneous_train),
                    'segmented_est': bool(cfg.segmented_est),
                    'physics_backend': str(cfg.physics_backend),
                    'use_lidar': use_lidar,
                    'compound_obstacles': bool(cfg.compound_obstacles),
                    'modality_mode': str(cfg.modality_mode),
                    'lidar_grid_shape': list(env.lidar_grid_shape),
                    'tracking_mode': bool(cfg.tracking_mode),
                    'vx_max_m_s': float(cfg.vx_max_m_s),
                    'wz_max_rad_s': float(cfg.wz_max_rad_s),
                },
                out_dir / 'best.pt',
            )
        write_json(prog_path, {'best_score': best_score, 'best_mean_vx_cm_s': float(cmd_s['vx_mae_cm_s']), 'history': history_log})

    obs, priv, est_tgt = env.reset()
    hmap = env.get_heightmap() if use_lidar else None
    t0 = time.perf_counter()

    # Rollout storage
    T, N = int(cfg.horizon), int(cfg.envs)
    b_obs = torch.empty((T, N, env.history_len, env.frame_size), device=dev, dtype=torch.float32)
    b_priv = torch.empty((T, N, env.privileged_size), device=dev, dtype=torch.float32)
    b_est_t = torch.empty((T, N, env.est_size), device=dev, dtype=torch.float32)
    b_hmap = (
        torch.empty((T, N, 1, env.lidar_grid_shape[0], env.lidar_grid_shape[1]), device=dev, dtype=torch.float32)
        if use_lidar else None
    )
    b_lat = torch.empty((T, N, env.action_size), device=dev, dtype=torch.float32)
    b_logp = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_val = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_next_val = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_rew = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_term = torch.empty((T, N), device=dev, dtype=torch.bool)
    b_trunc = torch.empty((T, N), device=dev, dtype=torch.bool)

    obs_s_t = obs_s_t.to(dtype=obs.dtype)
    priv_s_t = priv_s_t.to(dtype=priv.dtype)

    for r in range(start_rollout + 1, cfg.rollouts + 1):
        if cfg.dr_mode == 'full' and cfg.dr_ramp_rollouts > 0:
            env.set_dr_scale(min(1.0, float(r) / float(max(1, int(cfg.dr_ramp_rollouts)))))
        if cfg.tracking_mode and cfg.track_ramp_rollouts > 0:
            env.set_track_ramp(min(1.0, float(r) / float(max(1, int(cfg.track_ramp_rollouts)))))
        model.eval()
        with torch.no_grad():
            vx_acc_t = torch.zeros((), device=dev, dtype=torch.float32)
            for t in range(T):
                obs_last = obs[:, -1, :]
                m_obs_last = obs_last.index_select(-1, obs_p_t) * obs_s_t
                m_priv_cur = priv * priv_s_t
                if use_lidar and hmap is not None:
                    m_hmap_cur = V2Mid360HeightmapSensor.mirror_heightmap(hmap)
                    model.update_norms(
                        torch.cat((obs_last, m_obs_last), dim=0),
                        torch.cat((priv, m_priv_cur), dim=0),
                        torch.cat((hmap, m_hmap_cur), dim=0),
                    )
                    act, lat, logp, val = model.sample(obs, priv, hmap)
                    b_hmap[t].copy_(hmap)
                else:
                    model.obs_norm.update(torch.cat((obs_last, m_obs_last), dim=0))
                    model.priv_norm.update(torch.cat((priv, m_priv_cur), dim=0))
                    act, lat, logp, val = model.sample(obs, priv)
                b_obs[t].copy_(obs)
                b_priv[t].copy_(priv)
                b_est_t[t].copy_(est_tgt)
                b_lat[t].copy_(lat)
                b_logp[t].copy_(logp)
                b_val[t].copy_(val)

                obs, priv, est_tgt, rew, term, trunc, info = env.step(act)
                b_rew[t].copy_(rew)
                b_term[t].copy_(term)
                b_trunc[t].copy_(trunc)
                obs_nv = info.get('terminal_obs', obs)
                priv_nv = info.get('terminal_priv', priv)
                if use_lidar:
                    hmap = info['heightmap']
                    hm_nv = info.get('terminal_heightmap', hmap)
                    b_next_val[t].copy_(model.value(obs_nv, priv_nv, hm_nv))
                else:
                    b_next_val[t].copy_(model.value(obs_nv, priv_nv))
                vx_acc_t.add_(info['vx_fwd'].float().mean())

        adv, ret = advantages(b_rew, b_val, b_next_val, b_term, b_trunc, gamma=cfg.gamma, lam=cfg.gae_lambda)
        # Flatten + Z2 mirror augmentation (exact 2x symmetric batch)
        f_obs = b_obs.reshape(-1, env.history_len, env.frame_size)
        f_priv = b_priv.reshape(-1, env.privileged_size)
        f_est_t = b_est_t.reshape(-1, env.est_size)
        f_lat = b_lat.reshape(-1, env.action_size)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)

        m_obs, m_priv, m_est, m_lat = mirror_v2_batch(f_obs, f_priv, f_est_t, f_lat)
        all_obs = torch.cat((f_obs, m_obs), dim=0)
        all_priv = torch.cat((f_priv, m_priv), dim=0)
        all_est_t = torch.cat((f_est_t, m_est), dim=0)
        all_lat = torch.cat((f_lat, m_lat), dim=0)
        if use_lidar and b_hmap is not None:
            f_hmap = b_hmap.reshape(-1, 1, env.lidar_grid_shape[0], env.lidar_grid_shape[1])
            m_hmap = V2Mid360HeightmapSensor.mirror_heightmap(f_hmap)
            all_hmap: torch.Tensor | None = torch.cat((f_hmap, m_hmap), dim=0)
        else:
            all_hmap = None
        M_tot = int(all_obs.shape[0])
        mb_sz = max(64, M_tot // cfg.minibatches)
        all_logp = torch.empty((M_tot,), device=dev, dtype=torch.float32)
        with torch.no_grad():
            for s0 in range(0, M_tot, mb_sz):
                s1 = min(M_tot, s0 + mb_sz)
                if use_lidar and all_hmap is not None:
                    lp_s, _, _, _, _ = model.evaluate_full(all_obs[s0:s1], all_priv[s0:s1], all_lat[s0:s1], all_hmap[s0:s1])
                else:
                    lp_s, _, _, _, _ = model.evaluate_full(all_obs[s0:s1], all_priv[s0:s1], all_lat[s0:s1])
                all_logp[s0:s1].copy_(lp_s)
        all_adv = torch.cat((f_adv, f_adv), dim=0)
        all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
        all_ret = torch.cat((f_ret, f_ret), dim=0)
        model.train()
        kl_acc_t = torch.zeros((), device=dev, dtype=torch.float32)
        est_loss_t = torch.zeros((), device=dev, dtype=torch.float32)
        n_upd = 0

        for _ in range(cfg.epochs):
            perm = torch.randperm(M_tot, device=dev)
            for s0 in range(0, M_tot, mb_sz):
                idx = perm[s0 : s0 + mb_sz]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    if use_lidar and all_hmap is not None:
                        new_logp, ent, val_p, _, est_p = model.evaluate_full(
                            all_obs[idx], all_priv[idx], all_lat[idx], all_hmap[idx],
                        )
                    else:
                        new_logp, ent, val_p, _, est_p = model.evaluate_full(
                            all_obs[idx], all_priv[idx], all_lat[idx],
                        )
                    ratio = (new_logp - all_logp[idx]).exp()
                    pg1 = -all_adv[idx] * ratio
                    pg2 = -all_adv[idx] * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    v_loss = F.huber_loss(val_p, all_ret[idx], delta=5.0)
                    est_loss = F.mse_loss(est_p, all_est_t[idx])
                    loss = pg_loss + cfg.value_coef * v_loss + cfg.est_coef * est_loss - cfg.entropy_coef * ent.mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

                with torch.no_grad():
                    kl_acc_t.add_((all_logp[idx] - new_logp).mean().abs().float())
                    est_loss_t.add_(est_loss.detach().float())
                    n_upd += 1

        mean_kl = float(kl_acc_t.item()) / max(n_upd, 1)
        mean_est_loss = float(est_loss_t.item()) / max(n_upd, 1)
        if mean_kl > 1.5 * cfg.target_kl:
            lr_cur = max(cfg.min_lr, lr_cur / 1.35)
        elif mean_kl < 0.5 * cfg.target_kl:
            lr_cur = min(cfg.max_lr, lr_cur * 1.25)
        for pg in opt.param_groups:
            pg['lr'] = lr_cur

        mean_rew = float(b_rew.mean().item())
        mean_vx_cm = (float(vx_acc_t.item()) / float(T)) * 100.0
        entry: dict[str, Any] = {
            'rollout': r,
            'mean_reward': round(mean_rew, 4),
            'mean_vx_cm_s': round(mean_vx_cm, 2),
            'est_mse': round(mean_est_loss, 5),
            'kl': round(mean_kl, 5),
            'lr': round(lr_cur, 7),
            'wall_s': round(time.perf_counter() - t0, 1),
        }

        if (r % cfg.eval_every == 0) or (r == cfg.rollouts):
            # Always zero-shot verify on full FP64 GPUCore!
            if cfg.tracking_mode:
                if cmd_eval_cache is None:
                    cmd_eval_cache = V2MultiTerrainRLEnv(
                        n=len(t_names) * 5, device=dev, episode_seconds=12.0,
                        yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                        reward_mode=cfg.reward_mode, terrain_names=t_names,
                        domain_rand=False, dr_mode='none',
                        segmented_est=bool(cfg.segmented_est),
                        physics_backend='gpu_core', use_lidar=use_lidar,
                        tracking_mode=True, vx_max_m_s=float(cfg.vx_max_m_s),
                        wz_max_rad_s=float(cfg.wz_max_rad_s),
                        noise=False, seed=101,
                    )
                if path_eval_cache is None:
                    n_p_cases = 3 + len(t_names)
                    path_eval_cache = V2MultiTerrainRLEnv(
                        n=n_p_cases, device=dev, episode_seconds=26.0,
                        yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                        reward_mode=cfg.reward_mode, terrain_names=t_names,
                        domain_rand=False, dr_mode='none',
                        segmented_est=bool(cfg.segmented_est),
                        physics_backend='gpu_core', use_lidar=use_lidar,
                        tracking_mode=True, vx_max_m_s=float(cfg.vx_max_m_s),
                        wz_max_rad_s=float(cfg.wz_max_rad_s),
                        noise=False, seed=102,
                    )
                ev_res = evaluate_v2_tracking_and_paths(
                    model, device=dev, terrain_names=t_names,
                    yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                    vx_max_m_s=float(cfg.vx_max_m_s),
                    wz_max_rad_s=float(cfg.wz_max_rad_s),
                    physics_backend='gpu_core',
                    cmd_eval_env=cmd_eval_cache,
                    path_eval_env=path_eval_cache,
                )
                cmd_s = ev_res['cmd_tracking']
                path_s = ev_res['path_tracking']
                mean_vx_ev = float(cmd_s['vx_mae_cm_s'])
                mean_cot_ev = float(cmd_s['mean_cot'])
                turn_sep = float(cmd_s['turn_left_wz']) - float(cmd_s['turn_right_wz'])
                score = (
                    float(path_s['mean_progress_pct'])
                    - 3.5 * float(cmd_s['vx_mae_cm_s'])
                    - 60.0 * float(cmd_s['wz_mae_rad_s'])
                    - 2.0 * float(cmd_s['stop_vx_cm_s'])
                    - 1.5 * float(path_s['mean_cte_cm'])
                    - 8.0 * max(0.0, mean_cot_ev - 0.8)
                )
                if turn_sep < 0.08:
                    score -= 50.0
            else:
                if eval_env_cache is None:
                    eval_env_cache = V2MultiTerrainRLEnv(
                        n=len(t_names), device=dev, episode_seconds=12.0,
                        yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                        reward_mode=cfg.reward_mode,
                        terrain_names=t_names, domain_rand=False, dr_mode='none',
                        segmented_est=bool(cfg.segmented_est),
                        physics_backend='gpu_core', use_lidar=use_lidar,
                        noise=False, seed=99,
                    )
                ev_res = evaluate_v2_4terrains(
                    model, device=dev, eval_seconds=10.0,
                    yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                    reward_mode=cfg.reward_mode,
                    terrain_names=t_names,
                    include_rigid_eval=bool(cfg.rigid_only),
                    eval_env=eval_env_cache,
                    physics_backend='gpu_core',
                )
                mean_vx_ev = float(ev_res['mean_vx_cm_s'])
                mean_cot_ev = max(float(ev_res.get('mean_cot', 2.0)), 0.25)
                min_vx_ev = float(ev_res.get('min_vx_cm_s', 0.0))
                if cfg.rigid_only:
                    score = float(ev_res['rigid_floor_vx_cm_s'])
                elif cfg.reward_mode == 'min_cot':
                    score = mean_vx_ev / mean_cot_ev
                    if min_vx_ev < 6.0:
                        score *= 0.2
                else:
                    score = mean_vx_ev

            entry['eval'] = ev_res
            is_best = score >= best_score
            if is_best:
                best_score = score
            ckpt_payload = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': opt.state_dict(),
                'rollout': r,
                'best_score': best_score,
                'eval': ev_res,
                'frame_size': env.frame_size,
                'history_len': env.history_len,
                'privileged_size': env.privileged_size,
                'est_size': env.est_size,
                'action_size': env.action_size,
                'mean_bound': cfg.mean_bound,
                'policy_dt_s': env.policy_dt,
                'action_mode': env.action_mode,
                'delta_step_scale': env.delta_step_scale,
                'yaw_action_limit_deg': float(cfg.yaw_action_limit_deg),
                'servo_filter_tau_s': float(env.hw.servo_filter_tau_s),
                'servo_slew_rad_s': float(env.hw.servo_slew_rad_s),
                'yaw_filter_tau_s': float(env.hw.yaw_filter_tau_s),
                'yaw_slew_rad_s': float(env.hw.yaw_slew_rad_s),
                'reward_mode': str(cfg.reward_mode),
                'rigid_only': bool(cfg.rigid_only),
                'terrain_names': list(t_names),
                'dr_mode': str(cfg.dr_mode),
                'heterogeneous_train': bool(cfg.heterogeneous_train),
                'segmented_est': bool(cfg.segmented_est),
                'physics_backend': str(cfg.physics_backend),
                'use_lidar': use_lidar,
                'compound_obstacles': bool(cfg.compound_obstacles),
                'modality_mode': str(cfg.modality_mode),
                'lidar_grid_shape': list(env.lidar_grid_shape),
                'tracking_mode': bool(cfg.tracking_mode),
                'vx_max_m_s': float(cfg.vx_max_m_s),
                'wz_max_rad_s': float(cfg.wz_max_rad_s),
            }
            torch.save(ckpt_payload, out_dir / 'latest.pt')
            if is_best:
                torch.save(ckpt_payload, out_dir / 'best.pt')
            history_log.append(entry)
            write_json(prog_path, {'best_score': best_score, 'best_mean_vx_cm_s': mean_vx_ev, 'history': history_log})
            if cfg.tracking_mode:
                cmd_s = ev_res['cmd_tracking']
                path_s = ev_res['path_tracking']
                print(
                    f"[Rollout {r:3d}/{cfg.rollouts}] t={entry['wall_s']:5.1f}s "
                    f"rew={mean_rew:6.3f} vx={mean_vx_cm:5.2f}cm/s est={entry['est_mse']:.4f} "
                    f"vxMAE={cmd_s['vx_mae_cm_s']:.2f} wzMAE={cmd_s['wz_mae_rad_s']:.3f} "
                    f"L/R=({cmd_s['turn_left_wz']:+.2f},{cmd_s['turn_right_wz']:+.2f}) "
                    f"stop={cmd_s['stop_vx_cm_s']:.2f} CoT={cmd_s['mean_cot']:.2f} "
                    f"sat={cmd_s['sat_pct']:.1f}%(T{cmd_s['sat_ten_pct']:.0f}/Y{cmd_s['sat_yaw_pct']:.0f}) | "
                    f"Path prog={path_s['mean_progress_pct']:.1f}% cte={path_s['mean_cte_cm']:.2f}cm "
                    f"(score={score:6.2f})",
                    flush=True,
                )
            else:
                rigid_msg = f" rigid={ev_res['rigid_floor_vx_cm_s']:.2f}cm/s" if cfg.rigid_only else ""
                print(
                    f"[Rollout {r:3d}/{cfg.rollouts}] t={entry['wall_s']:5.1f}s "
                    f"rew={mean_rew:6.3f} vx={mean_vx_cm:5.2f}cm/s est={entry['est_mse']:.4f}"
                    f"{rigid_msg} eval={mean_vx_ev:5.2f}cm/s CoT={mean_cot_ev:.3f} (score={score:5.2f}) -> "
                    + ' | '.join(
                        f"{k}:{v['vx_cm_s']:.1f}/CoT{v['cot']:.2f}/y{v['yaw_rms_deg']:.0f}"
                        for k, v in ev_res['per_terrain'].items()
                    ),
                    flush=True,
                )
            continue
        elif r % 10 == 0:
            print(
                f"[Rollout {r:3d}/{cfg.rollouts}] t={entry['wall_s']:5.1f}s "
                f"rew={mean_rew:6.3f} vx={mean_vx_cm:5.2f} cm/s est={entry['est_mse']:.4f}",
                flush=True,
            )
        history_log.append(entry)

    final_summary = {
        'best_score': best_score,
        'history': history_log,
    }
    write_json(prog_path, final_summary)
    return final_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=str, default='runs/v2_rl_multiterrain_cot')
    ap.add_argument('--envs', type=int, default=512)
    ap.add_argument('--rollouts', type=int, default=180)
    ap.add_argument('--lr', type=float, default=5.0e-4)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--resume', type=str, default='')
    ap.add_argument('--init-weights', type=str, default='')
    ap.add_argument('--yaw-limit-deg', type=float, default=29.0)
    ap.add_argument('--reward-mode', choices=('min_cot', 'speed'), default='min_cot')
    ap.add_argument('--terrains', type=int, choices=(4, 5), default=5)
    ap.add_argument('--rigid-only', action='store_true')
    ap.add_argument('--dr-mode', choices=('none', 'terrain_only', 'full'), default='terrain_only')
    ap.add_argument('--dr-ramp-rollouts', type=int, default=20)
    ap.add_argument('--heterogeneous-train', action='store_true')
    ap.add_argument('--segmented-est', action='store_true')
    ap.add_argument('--physics-backend', choices=('gpu_core', 'rom_hyper'), default='gpu_core')
    ap.add_argument('--use-lidar', action='store_true')
    ap.add_argument('--compound-obstacles', action='store_true')
    ap.add_argument('--modality-mode', choices=('gated_fusion', 'proprio_only', 'lidar_only'), default='gated_fusion')
    ap.add_argument('--tracking-mode', action='store_true')
    ap.add_argument('--vx-max-m-s', type=float, default=0.25)
    ap.add_argument('--wz-max-rad-s', type=float, default=0.32)
    ap.add_argument('--track-ramp-rollouts', type=int, default=25)
    ap.add_argument('--bc-warmup-steps', type=int, default=0)
    ap.add_argument('--eval-every', type=int, default=20)
    args = ap.parse_args()
    cfg = V2RLTrainConfig(
        out_dir=args.out_dir,
        envs=args.envs,
        rollouts=args.rollouts,
        lr=args.lr,
        seed=args.seed,
        eval_every=int(args.eval_every),
        resume=args.resume,
        init_weights=args.init_weights,
        yaw_action_limit_deg=args.yaw_limit_deg,
        reward_mode=args.reward_mode,
        rigid_only=bool(args.rigid_only),
        terrain_count=int(args.terrains),
        dr_mode=args.dr_mode,
        dr_ramp_rollouts=int(args.dr_ramp_rollouts),
        heterogeneous_train=bool(args.heterogeneous_train),
        segmented_est=bool(args.segmented_est),
        physics_backend=args.physics_backend,
        use_lidar=bool(args.use_lidar),
        compound_obstacles=bool(args.compound_obstacles),
        modality_mode=args.modality_mode,
        tracking_mode=bool(args.tracking_mode),
        vx_max_m_s=float(args.vx_max_m_s),
        wz_max_rad_s=float(args.wz_max_rad_s),
        track_ramp_rollouts=int(args.track_ramp_rollouts),
        bc_warmup_steps=int(args.bc_warmup_steps),
    )
    train_v2_multiterrain_rl(cfg)


if __name__ == '__main__':
    main()
