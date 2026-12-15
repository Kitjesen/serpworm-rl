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
    V2_MESH_DIR,
    _apply_overhang_gravity_torques,
    _load_v2_assets,
    _make_v2_hardware,
)
from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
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
V2_TERRAIN_PROFILES: dict[str, tuple[float, ...]] = {
    'sand':   (0.14,  1.2e4, 4.20,   0.0, 0.04, 0.80, 0.0015, 14.0, 10.0),
    'soil':   (0.18,  1.8e4, 3.60, 750.0, 1.35, 0.80, 0.0020, 11.0, 12.0),
    'mud':    (0.20,  1.1e4, 4.50, 480.0, 1.15, 0.68, 0.0022,  9.0, 11.0),
    'gravel': (0.16,  3.8e4, 1.80,   0.0, 0.04, 0.82, 0.0070, 30.0, 26.0),
    'grass':  (0.065, 2.4e4, 1.15, 240.0, 1.30, 0.88, 0.0016, 12.0, 12.0),
}

# Exact left<->right tendon swap indices within 12 tendons (6 segments x [L, R])
_V2_TENDON_SWAP_12 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
_V2_MIRROR_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, ...]] = {}


def _get_v2_mirror_tables(dev: torch.device, n_terrains: int = len(V2_TERRAIN_NAMES)) -> tuple[torch.Tensor, ...]:
    key = (dev, int(n_terrains))
    cached = _V2_MIRROR_CACHE.get(key)
    if cached is not None:
        return cached

    # Frame layout (71D):
    #   0..11:  q_tendon (12)      -> swap pairs
    #   12..23: dq_tendon (12)     -> swap pairs
    #   24..35: q_err (12)         -> swap pairs
    #   36..40: q_yaw (5)          -> sign -1
    #   41..45: dq_yaw (5)         -> sign -1
    #   46..48: head_gyro (3)      -> signs (-1, +1, -1)
    #   49..51: head_proj_g (3)    -> signs (+1, -1, +1)
    #   52..63: prev_act_ten (12)  -> swap pairs
    #   64..68: prev_act_yaw (5)   -> sign -1
    #   69..70: cmd [v_cmd, y_err] -> signs (+1, -1)
    obs_p = list(range(71))
    obs_s = [1.0] * 71
    for base in (0, 12, 24, 52):
        for i, j in enumerate(_V2_TENDON_SWAP_12):
            obs_p[base + i] = base + j
    for base, count in ((36, 5), (41, 5), (64, 5)):
        for k in range(count):
            obs_s[base + k] = -1.0
    obs_s[46] = -1.0  # wx
    obs_s[48] = -1.0  # wz
    obs_s[50] = -1.0  # proj_g_y
    obs_s[70] = -1.0  # y_err

    # 17D action/latent layout: 0..11 tendon pairs, 12..16 yaw signs
    lat_p = list(_V2_TENDON_SWAP_12) + [12, 13, 14, 15, 16]
    lat_s = [1.0] * 12 + [-1.0] * 5

    # 7D est_target layout: [vx, vy, wz, rut, yaw_head, rolling, slip]
    est_s = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]

    # Privileged layout (20 + n_terrains):
    #   0..6: est_target (7)              -> est_s
    #   7..(7+n_t-1): terrain_weights     -> +1
    #   ..(+5): physical scalars (5)      -> +1
    #   ..(+4): [vx, vy, y_com, yaw]      -> (+1, -1, -1, -1)
    #   ..(+4): [rut, tension, up_z, fz]  -> +1
    priv_s = est_s + [1.0] * (5 + int(n_terrains)) + [1.0, -1.0, -1.0, -1.0] + [1.0] * 4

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
    """Exact left-right Z2 reflection for 71D/17D v2 actor observations and targets."""
    n_terrains = max(1, int(priv.shape[-1]) - 20)
    obs_p, obs_s, priv_s, est_s, lat_p, lat_s = _get_v2_mirror_tables(obs.device, n_terrains=n_terrains)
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
    ) -> None:
        self.n = int(n)
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.policy_dt = float(policy_dt_s)
        self.sensor_dt = float(sensor_dt_s)
        self.physics_dt = float(physics_dt_s)
        self.action_mode = str(action_mode)
        self.delta_step_scale = float(delta_step_scale)
        self.yaw_action_limit_deg = float(yaw_action_limit_deg)
        self.reward_mode = str(reward_mode)
        self.terrain_names: tuple[str, ...] = tuple(V2_TERRAIN_NAMES if terrain_names is None else terrain_names)
        self.n_terrains: int = len(self.terrain_names)
        self.privileged_size = 20 + self.n_terrains
        self.rigid_only = bool(rigid_only)
        self.steps_per_tick = max(1, round(self.sensor_dt / self.physics_dt))
        self.ticks_per_action = max(1, round(self.policy_dt / self.sensor_dt))
        self.episode_steps = max(1, round(float(episode_seconds) / self.policy_dt))
        self._sw_lo = max(10, round(3.0 / self.policy_dt))
        self._sw_hi = max(self._sw_lo + 2, round(4.5 / self.policy_dt))
        self.noise = bool(noise)
        self.domain_rand = bool(domain_rand)

        manifest, _ = _load_v2_assets()
        self.manifest = manifest
        base_hw = _make_v2_hardware(manifest)
        self.hw: HardwareConfig = replace(
            base_hw,
            contact_model='arpc_soft_soil',
            implicit_contact=True,
            servo_slew_rad_s=10.5,
            servo_filter_tau_s=0.025,
            yaw_slew_rad_s=7.5,
            yaw_filter_tau_s=0.035,
            yaw_action_limit_deg=self.yaw_action_limit_deg,
        )

        self.core = GPUCore(
            count=6,
            batch=self.n,
            dt=self.physics_dt,
            device=self.device,
            dtype=self.dtype,
            ground_contact=True,
            plate_solver='fused_cuda',
            inputs_dir=V2_MESH_DIR,
            hardware=self.hw,
            elements_per_strip=8,
        )
        self._align_cad_mounts_and_rest(manifest)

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
        self.ten_lo = math.radians(max(float(self.hw.servo_min_deg) + 4.0, 4.0))
        self.ten_hi = math.radians(min(float(self.hw.servo_max_deg) - 4.0, 176.0))
        self.yaw_span = math.radians(float(self.hw.yaw_action_limit_deg))

        self.servo_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.servo_filter_tau_s, 1e-4))
        self.servo_slew = self.hw.servo_slew_rad_s * self.sensor_dt
        self.yaw_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.yaw_filter_tau_s, 1e-4))
        self.yaw_slew = self.hw.yaw_slew_rad_s * self.sensor_dt

        # Mode & terrain switch scheduling
        self.terrain_id = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.terrain_weights = torch.zeros((self.n, self.n_terrains), device=self.device, dtype=self.dtype)
        self.terrain_weights[:, 0] = 1.0
        self.switch_env = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.next_switch_step = torch.zeros(self.n, device=self.device, dtype=torch.long)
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
        self.last_rut_m = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_power_w = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.v_cmd = torch.full((self.n,), 0.22, device=self.device, dtype=self.dtype)
        self.history = torch.zeros((self.n, self.history_len, self.frame_size), device=self.device, dtype=torch.float32)

        self.reset()

    def _align_cad_mounts_and_rest(self, manifest: dict[str, Any]) -> None:
        c = self.core
        inter_gap = float(manifest.get('inter_gap_m', 0.0745))
        c.connector_arm = c.tensor([-inter_gap, 0.0, 0.0])
        c.anchors[:, 0] = -0.004
        c.guides[:, 0] = 0.0
        c.env_dynamics[:, 4] = float(self.hw.tendon_slack_m)

        # Match exact CAD wheel contact bottom (-0.07823 m) with GPUCore 0.018 m wheel radius
        z_mount = float(manifest['wheel_bot_z_rel_plate_m']) + 0.018  # -0.06023 m
        y_half = float(manifest.get('wheel_track_half_y_m', 0.02748))
        new_mounts = torch.zeros((12, 2, 3), device=self.device, dtype=self.dtype)
        for p in range(11):
            new_mounts[p, 0] = c.tensor([-0.0425 if (p % 2 == 0) else 0.0425, +y_half, z_mount])
            new_mounts[p, 1] = c.tensor([-0.0425 if (p % 2 == 0) else 0.0425, -y_half, z_mount])
        # Head PA12 integrated bracket twin CY-15A omni ball casters (p=11)
        casters = manifest.get(
            'front_casters_rel_p11_m',
            [[-0.11120, 0.03000, -0.070607], [-0.11120, -0.03000, -0.070607]],
        )
        z_front = float(manifest.get('front_caster_bot_z_rel_plate_m', manifest['wheel_bot_z_rel_plate_m'])) + 0.018
        new_mounts[11, 0] = c.tensor([float(casters[0][0]), float(casters[0][1]), z_front])
        new_mounts[11, 1] = c.tensor([float(casters[1][0]), float(casters[1][1]), z_front])
        c.mounts.copy_(new_mounts)
        c._mounts_c = c.mounts.contiguous()
        c._anchors_c = c.anchors.contiguous()
        c._guides_c = c.guides.contiguous()

        # Shift rest elevation so wheels rest cleanly on z = 0 without initial drop shock
        rest_bot_z = float(c.rest[0, 0, 2].item()) + float(manifest['wheel_bot_z_rel_plate_m'])
        c.rest[..., 2].add_(-rest_bot_z)
        c.x.copy_(c.rest)

        # Neutral tendon pre-tension settle for clean initial posture
        c.target.fill_(math.radians(float(self.hw.servo_neutral_deg)))
        c.servo.copy_(c.target)
        for _ in range(80):
            c.advance_steps(self.steps_per_tick)
            _apply_overhang_gravity_torques(c, self.sensor_dt)
        c.v.zero_()
        c.spin.zero_()
        c.angle.zero_()
        c.memory.zero_()
        c.ratchet_play.zero_()
        c.soil_sinkage.zero_()
        # Store single settled template centered at (0, 0) in XY with wheel_bot ~ 0
        self._settled_x0 = c.x[0].clone()
        self._settled_ten0 = c.tension[0].clone()

    def set_spatial_zones(self, zone_bounds_x: tuple[float, ...] | None) -> None:
        """Enable deterministic X-axis spatial zones (3 bounds for 4-zone, or 4 bounds for 5-zone)."""
        self.spatial_zone_bounds = zone_bounds_x

    def set_forced_terrain(self, terrain_name: str | None) -> None:
        if terrain_name is None:
            self.forced_terrain_id = None
        else:
            self.forced_terrain_id = self.terrain_names.index(terrain_name)

    def _apply_terrain_profile(self, weights: torch.Tensor) -> None:
        """Apply convex terrain mixture ``[B, n_terrains]`` (or ideal rigid floor when ``rigid_only``)."""
        self.terrain_weights.copy_(weights)
        if self.rigid_only:
            p = self.rigid_profile[None, :].expand(self.n, -1)
        else:
            p = weights @ self.profile_mat
            if self.domain_rand:
                p = p * self.dr_terr_scale
        self.core.env_terrain[:, 0] = p[:, 0].clamp(0.02, 0.42)
        self.core.env_terrain[:, 1] = p[:, 1].clamp(3.5e3, 2.5e5)
        self.core.env_terrain[:, 2] = p[:, 2].clamp(1.0, 7.0)
        self.core.env_terrain[:, 3] = p[:, 3].clamp(0.0, 1200.0)
        self.core.env_terrain[:, 4] = p[:, 4].clamp(0.02, 1.65)
        self.core.wheel_mu[:, 0, 0] = p[:, 5].clamp(0.20, 1.05)
        self.core.ground_geom[:, 0:2] = 0.0
        self.core.ground_geom[:, 2] = p[:, 6].clamp(0.0, 0.010)
        self.core.ground_geom[:, 3] = p[:, 7].clamp(4.0, 40.0)
        self.core.ground_geom[:, 4] = p[:, 8].clamp(4.0, 40.0)

    def _update_spatial_zone_weights(self) -> None:
        assert self.spatial_zone_bounds is not None
        px = self.core.x[:, :12, 0]  # [B, 12], moving from 0 toward -X
        hw_b = 0.06
        if len(self.spatial_zone_bounds) == 3:
            xb1, xb2, xb3 = (float(v) for v in self.spatial_zone_bounds)
            w_sand = torch.clamp((px - (xb1 - hw_b)) / (2.0 * hw_b), 0.0, 1.0)
            w_grass = torch.clamp(((xb3 + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
            w_soil = torch.clamp((px - (xb2 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand)
            w_grav = (1.0 - w_sand - w_soil - w_grass).clamp_min(0.0)
            if self.n_terrains == 4:
                weights = torch.stack((w_sand, w_soil, w_grav, w_grass), dim=-1).mean(dim=1)
            else:
                w_mud = torch.zeros_like(w_sand)
                weights = torch.stack((w_sand, w_soil, w_mud, w_grav, w_grass), dim=-1).mean(dim=1)
        elif len(self.spatial_zone_bounds) == 4 and self.n_terrains == 5:
            xb1, xb2, xb3, xb4 = (float(v) for v in self.spatial_zone_bounds)
            w_sand = torch.clamp((px - (xb1 - hw_b)) / (2.0 * hw_b), 0.0, 1.0)
            w_grass = torch.clamp(((xb4 + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
            w_soil = torch.clamp((px - (xb2 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand)
            w_mud = torch.clamp((px - (xb3 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand - w_soil).clamp_min(0.0)
            w_grav = (1.0 - w_sand - w_soil - w_mud - w_grass).clamp_min(0.0)
            weights = torch.stack((w_sand, w_soil, w_mud, w_grav, w_grass), dim=-1).mean(dim=1)
        else:
            raise ValueError(
                f'Expected 3 (or 4 for 5 terrains) spatial zone boundaries, got {len(self.spatial_zone_bounds)}'
            )
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self._apply_terrain_profile(weights)
        self.terrain_id.copy_(weights.argmax(dim=-1))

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
        c.failed.fill_(False)

        if self.domain_rand:
            jitter = 1.0 + 0.12 * (2.0 * torch.rand((self.n, 9), generator=self.rng, device=self.device, dtype=self.dtype) - 1.0)
            self.dr_terr_scale.copy_(torch.where(m2, jitter, self.dr_terr_scale))
            m_jit = 1.0 + 0.08 * (2.0 * torch.rand((self.n,), generator=self.rng, device=self.device, dtype=self.dtype) - 1.0)
            c.mass_scale.copy_(torch.where(mask, m_jit, c.mass_scale))
        else:
            self.dr_terr_scale.fill_(1.0)
            c.mass_scale.fill_(1.0)

        if self.forced_terrain_id is not None:
            new_tid = torch.full((self.n,), int(self.forced_terrain_id), device=self.device, dtype=torch.long)
            self.switch_env.fill_(False)
        else:
            new_tid = torch.randint(0, self.n_terrains, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            sw_new = (torch.rand((self.n,), generator=self.rng, device=self.device) < 0.55) & (not self.rigid_only)
            self.switch_env.copy_(torch.where(mask, sw_new, self.switch_env))
            sw_gap = torch.randint(self._sw_lo, self._sw_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
            self.next_switch_step.copy_(torch.where(mask, sw_gap, self.next_switch_step))
        self.terrain_id.copy_(torch.where(mask, new_tid, self.terrain_id))

        if self.spatial_zone_bounds is not None:
            self._update_spatial_zone_weights()
        else:
            w = F.one_hot(self.terrain_id, num_classes=self.n_terrains).to(dtype=self.dtype)
            self._apply_terrain_profile(w)

        self.step_count.masked_fill_(mask, 0)
        self.prev_action.masked_fill_(m2, 0.0)
        self.prev_ten.copy_(torch.where(m2, self.ten_neutral, self.prev_ten))
        self.prev_yaw.masked_fill_(m2, 0.0)
        self.dq_ten.masked_fill_(m2, 0.0)
        self.dq_yaw.masked_fill_(m2, 0.0)
        self.servo_des.copy_(torch.where(m2, self.ten_neutral, self.servo_des))
        self.yaw_des.masked_fill_(m2, 0.0)
        com_now = c.x[:, :12, :3].mean(dim=1)
        self.prev_com.copy_(torch.where(m2, com_now, self.prev_com))
        self.filt_vel.masked_fill_(m2, 0.0)
        self.last_vx.masked_fill_(mask, 0.0)
        self.last_vy.masked_fill_(mask, 0.0)
        self.last_slip_ratio.masked_fill_(mask, 0.0)
        self.last_rut_m.masked_fill_(mask, 0.0)
        self.last_power_w.masked_fill_(mask, 0.0)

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
        """Apply first-order servo filter gain FIRST, then enforce angular slew rate limit."""
        d_t = (self.servo_gain * (ten_des - self.core.target)).clamp(-self.servo_slew, self.servo_slew)
        self.core.target.add_(d_t).clamp_(self.ten_lo, self.ten_hi)
        d_y = (self.yaw_gain * (yaw_des - self.core.yaw)).clamp(-self.yaw_slew, self.yaw_slew)
        self.core.yaw.add_(d_y).clamp_(-self.yaw_span, self.yaw_span)

    def _compute_sensors_and_targets(self, *, update_dq: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.core
        R = matrix(c.x[:, :12, 3:7])  # [B, 12, 3, 3]
        # Relative yaw between odd->even inter-segment plates (pairs 1-2, 3-4, 5-6, 7-8, 9-10)
        rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
        q_yaw = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])  # [B, 5]
        q_ten = c.servo  # [B, 12]

        if update_dq:
            self.dq_ten.mul_(0.65).add_(0.35 * (q_ten - self.prev_ten) / self.sensor_dt)
            self.dq_yaw.mul_(0.65).add_(0.35 * (q_yaw - self.prev_yaw) / self.sensor_dt)
            self.prev_ten.copy_(q_ten)
            self.prev_yaw.copy_(q_yaw)

        # Head IMU frame (plate 11, body local -X is robot forward)
        R_h = R[:, 11]
        gyro = torch.einsum('bij,bj->bi', R_h.transpose(-1, -2), c.v[:, 11, 3:6])
        proj_g = -R_h[:, 2, :]

        if self.noise:
            q_ten_n = q_ten + 0.002 * torch.randn(q_ten.shape, generator=self.rng, device=self.device, dtype=self.dtype)
            q_yaw_n = q_yaw + 0.002 * torch.randn(q_yaw.shape, generator=self.rng, device=self.device, dtype=self.dtype)
            gyro_n = gyro + 0.010 * torch.randn(gyro.shape, generator=self.rng, device=self.device, dtype=self.dtype)
            proj_gn = proj_g + 0.005 * torch.randn(proj_g.shape, generator=self.rng, device=self.device, dtype=self.dtype)
        else:
            q_ten_n, q_yaw_n, gyro_n, proj_gn = q_ten, q_yaw, gyro, proj_g

        q_ten_norm = (q_ten_n - self.ten_neutral) / self.ten_span
        dq_ten_norm = (self.dq_ten / 3.5).clamp(-3.0, 3.0)
        q_err = ((self.servo_des - q_ten_n) / self.ten_span).clamp(-2.0, 2.0)
        q_yaw_norm = (q_yaw_n / self.yaw_span).clamp(-2.0, 2.0)
        dq_yaw_norm = (self.dq_yaw / 2.5).clamp(-3.0, 3.0)

        com = c.x[:, :12, :3].mean(dim=1)
        y_err = (-com[:, 1] / 0.15).clamp(-2.0, 2.0)
        cmd = torch.stack((self.v_cmd / 0.25, y_err), dim=-1)

        frame = torch.cat((
            q_ten_norm, dq_ten_norm, q_err, q_yaw_norm, dq_yaw_norm,
            gyro_n, proj_gn, self.prev_action, cmd,
        ), dim=-1).float()  # [B, 71]

        # Ground-truth proprioceptive estimator supervision [7] matching _est_post activations
        yaw_head = torch.atan2(-R[:, 11, 1, 0], -R[:, 11, 0, 0])
        est_tgt = torch.stack((
            (self.filt_vel[:, 0] / 0.25).clamp(-2.0, 2.0),
            (self.filt_vel[:, 1] / 0.15).clamp(-2.0, 2.0),
            (self.filt_vel[:, 2] / 0.50).clamp(-2.0, 2.0),
            (self.last_rut_m / 0.006).clamp(0.0, 1.0),
            (yaw_head / 0.50).clamp(-1.0, 1.0),
            (c.env_terrain[:, 0] / 0.30).clamp(0.0, 1.0),
            (self.last_slip_ratio / 1.20).clamp(0.0, 1.0),
        ), dim=-1).float()

        up_z = R[:, :, 2, 2].mean(dim=-1)
        fz_norm = c.support.sum(dim=(1, 2)) / 36.8
        ten_mean = c.tension.mean(dim=(1, 2)) / 40.0
        priv = torch.cat((
            est_tgt,
            self.terrain_weights.float(),
            (c.wheel_mu[:, 0, 0] / 1.0).float().unsqueeze(-1),
            (c.env_terrain[:, 0] / 0.35).float().unsqueeze(-1),
            (torch.log10(c.env_terrain[:, 1].clamp_min(1.0)) / 6.0).float().unsqueeze(-1),
            (c.env_terrain[:, 2] / 5.0).float().unsqueeze(-1),
            (c.ground_geom[:, 2] / 0.01).float().unsqueeze(-1),
            (self.last_vx / 0.25).float().unsqueeze(-1),
            (self.last_vy / 0.15).float().unsqueeze(-1),
            (com[:, 1] / 0.25).float().unsqueeze(-1),
            yaw_head.float().unsqueeze(-1),
            (self.last_rut_m / 0.010).float().unsqueeze(-1),
            ten_mean.float().unsqueeze(-1),
            up_z.float().unsqueeze(-1),
            fz_norm.float().unsqueeze(-1),
        ), dim=-1)  # [B, 24]
        return frame, priv, est_tgt, com

    def reset(self, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = torch.ones(self.n, device=self.device, dtype=torch.bool)
        if bool(mask.any()):
            self._zero_reset(mask)
        frame, priv, est_tgt, _ = self._compute_sensors_and_targets()
        if mask.all():
            self.history.copy_(frame[:, None, :].expand(-1, self.history_len, -1))
        elif bool(mask.any()):
            self.history[mask] = frame[mask][:, None, :].expand(-1, self.history_len, -1)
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

        com_before = c.x[:, :12, :3].mean(dim=1).clone()
        slip_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        power_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        last_frame = None

        for _ in range(self.ticks_per_action):
            if self.spatial_zone_bounds is not None:
                self._update_spatial_zone_weights()
            self._step_actuator_tick(ten_des, yaw_des)

            c.advance_steps(self.steps_per_tick)
            _apply_overhang_gravity_torques(c, self.sensor_dt)

            slip_mag = torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2))
            slip_acc.add_(slip_mag)
            ten_p = (c.tension.reshape(self.n, 12, 2).mean(dim=-1) * self.dq_ten.abs() * 0.0235).sum(dim=-1)
            yaw_p = (c.last_yaw_torque.abs() * self.dq_yaw.abs()).sum(dim=-1)
            power_acc.add_(ten_p + yaw_p)

            self._compute_sensors_and_targets(update_dq=True)

        com_after = c.x[:, :12, :3].mean(dim=1)
        vx_fwd = -(com_after[:, 0] - com_before[:, 0]) / self.policy_dt
        vy_lat = (com_after[:, 1] - com_before[:, 1]) / self.policy_dt
        self.last_vx.copy_(vx_fwd)
        self.last_vy.copy_(vy_lat)
        wz_head = c.v[:, 11, 5]
        vel_inst = torch.stack((vx_fwd, vy_lat, wz_head), dim=-1)
        self.filt_vel.mul_(0.60).add_(0.40 * vel_inst)

        mean_slip = slip_acc / float(self.ticks_per_action)
        slip_ratio = (mean_slip / (vx_fwd.abs() + 0.06)).clamp(0.0, 2.5)
        rut_m = c.soil_sinkage.mean(dim=(1, 2))
        power_w = power_acc / float(self.ticks_per_action)
        self.last_slip_ratio.copy_(slip_ratio)
        self.last_rut_m.copy_(rut_m)
        self.last_power_w.copy_(power_w)

        R_h = matrix(c.x[:, :12, 3:7])
        up_z = R_h[:, :, 2, 2].mean(dim=-1)
        yaw_head = torch.atan2(-R_h[:, 11, 1, 0], -R_h[:, 11, 0, 0])
        y_com = com_after[:, 1]
        act_delta_sq = (a_eff - prev_act).square().mean(dim=-1)

        if self.reward_mode == 'min_cot':
            cot_inst = (power_w / (36.76 * vx_fwd.clamp_min(0.05))).clamp(0.0, 8.0)
            cot_pen = torch.where(vx_fwd > 0.03, cot_inst, torch.full_like(cot_inst, 4.0))
            reward = (0.25 * (
                16.5 * vx_fwd.clamp(-0.06, 0.26)
                + 0.25
                - 0.75 * cot_pen
                - 0.025 * power_w.clamp(0.0, 30.0)
                - 0.45 * slip_ratio
                - 0.80 * y_com.abs().clamp_max(0.5)
                - 0.40 * yaw_head.abs().clamp_max(1.0)
                - 0.14 * act_delta_sq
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
        non_finite = (~torch.isfinite(c.x).all(dim=(1, 2))) | (~torch.isfinite(c.v).all(dim=(1, 2))) | c.failed
        fallen = (up_z < 0.72) | (com_after[:, 2] < 0.01) | (com_after[:, 2] > 0.35)
        terminated = non_finite | fallen
        truncated = (self.step_count >= self.episode_steps) & (~terminated)

        # Mid-episode terrain switching (forces fast <0.4 s online adaptation during training)
        if (self.spatial_zone_bounds is None) and (self.forced_terrain_id is None) and (not self.rigid_only):
            due_sw = self.switch_env & (self.step_count >= self.next_switch_step) & (~(terminated | truncated))
            if bool(due_sw.any()):
                n_t = self.n_terrains
                offset = torch.randint(1, n_t, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
                switched = (self.terrain_id + offset) % n_t
                self.terrain_id.copy_(torch.where(due_sw, switched, self.terrain_id))
                sw_gap = torch.randint(self._sw_lo, self._sw_hi, (self.n,), generator=self.rng, device=self.device, dtype=torch.long)
                self.next_switch_step.copy_(torch.where(due_sw, self.step_count + sw_gap, self.next_switch_step))
                w_sw = F.one_hot(self.terrain_id, num_classes=n_t).to(dtype=self.dtype)
                self._apply_terrain_profile(w_sw)

        reward = torch.where(terminated, torch.full_like(reward, -3.0), reward)
        done_mask = terminated | truncated
        last_frame, priv, est_tgt, _ = self._compute_sensors_and_targets(update_dq=False)
        self.history[:, :-1].copy_(self.history[:, 1:].clone())
        self.history[:, -1].copy_(last_frame)
        if bool(done_mask.any()):
            _, priv_r, est_r = self.reset(done_mask)
            priv = torch.where(done_mask[:, None], priv_r, priv)
            est_tgt = torch.where(done_mask[:, None], est_r, est_tgt)
        obs_next = self.history.clone()

        info = {
            'vx_fwd': vx_fwd.detach(),
            'vy_lat': vy_lat.detach(),
            'slip_ratio': slip_ratio.detach(),
            'rut_m': rut_m.detach(),
            'power_w': power_w.detach(),
            'up_z': up_z.detach(),
            'terrain_id': self.terrain_id.detach(),
            'terrain_weights': self.terrain_weights.detach(),
            'y_com': y_com.detach(),
        }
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


@torch.no_grad()
def evaluate_v2_4terrains(
    model: ProprioceptiveEstimatorActorCritic,
    *,
    device: str | torch.device = 'cuda',
    eval_seconds: float = 10.0,
    yaw_action_limit_deg: float = 29.0,
    reward_mode: str = 'min_cot',
    terrain_names: tuple[str, ...] | None = None,
    include_rigid_eval: bool = False,
) -> dict[str, Any]:
    """Deterministic single-terrain benchmarks comparing RL policy across all active terrains."""
    model.eval()
    t_names = tuple(V2_TERRAIN_NAMES if terrain_names is None else terrain_names)
    n_t = len(t_names)
    ev = V2MultiTerrainRLEnv(
        n=n_t, device=device, episode_seconds=eval_seconds + 2.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
        terrain_names=t_names, domain_rand=False, noise=False, seed=99,
    )
    ev.terrain_id.copy_(torch.arange(n_t, device=ev.device, dtype=torch.long))
    obs, _, _ = ev.reset()
    for tid in range(n_t):
        ev.terrain_id[tid] = tid
    ev._apply_terrain_profile(F.one_hot(ev.terrain_id, num_classes=n_t).to(dtype=ev.dtype))

    steps = round(float(eval_seconds) / ev.policy_dt)
    warmup = max(1, round(1.5 / ev.policy_dt))
    ten_hist = []
    vx_sum = torch.zeros(n_t, device=ev.device)
    slip_sum = torch.zeros(n_t, device=ev.device)
    pow_sum = torch.zeros(n_t, device=ev.device)
    t_sum = torch.zeros(n_t, device=ev.device)
    yaw_sq_sum = torch.zeros(n_t, device=ev.device)
    x_start = ev.core.x[:, :12, 0].mean(dim=1).clone()

    for st in range(steps):
        act = model.action(obs)
        obs, _, _, _, _, _, info = ev.step(act)
        ten_deg = (ev.core.servo * 180.0 / math.pi).detach().cpu().numpy()
        if st >= warmup:
            ten_hist.append(ten_deg)
            vx_sum += info['vx_fwd'].float()
            slip_sum += info['slip_ratio'].float()
            pow_sum += info['power_w'].float()
            t_sum += ev.core.tension.abs().mean(dim=(1, 2)).float()
            yaw_sq_sum += (ev.core.yaw * (180.0 / math.pi)).square().mean(dim=-1).float()

    x_end = ev.core.x[:, :12, 0].mean(dim=1)
    n_eval = max(1, steps - warmup)
    ten_arr = np.stack(ten_hist, axis=0)  # [T, n_t, 12]
    per_t: dict[str, Any] = {}
    mean_vx = 0.0
    mean_cot = 0.0
    min_vx_cm_s = 1e9
    for i, name in enumerate(t_names):
        vx_i = float(vx_sum[i].item() / n_eval)
        dist_i = float(-(x_end[i] - x_start[i]).item())
        pow_i = float(pow_sum[i].item() / n_eval)
        mg = 36.76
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
            terrain_names=t_names, rigid_only=True, domain_rand=False, noise=False, seed=99,
        )
        obs_r, _, _ = ev_r.reset()
        vx_r_acc = 0.0
        pow_r_acc = 0.0
        for st in range(steps):
            act_r = model.action(obs_r)
            obs_r, _, _, _, _, _, info_r = ev_r.step(act_r)
            if st >= warmup:
                vx_r_acc += float(info_r['vx_fwd'].item())
                pow_r_acc += float(info_r['power_w'].item())
        vx_r_mean = vx_r_acc / float(n_eval)
        pow_r_mean = pow_r_acc / float(n_eval)
        out_eval['rigid_floor_vx_cm_s'] = round(vx_r_mean * 100.0, 2)
        out_eval['rigid_floor_cot'] = round(pow_r_mean / max(36.76 * max(vx_r_mean, 0.01), 1e-4), 3)

    model.train()
    return out_eval


def train_v2_multiterrain_rl(cfg: V2RLTrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    torch.manual_seed(cfg.seed)

    t_names = V2_TERRAIN_NAMES_4 if int(cfg.terrain_count) == 4 else V2_TERRAIN_NAMES
    env = V2MultiTerrainRLEnv(
        n=cfg.envs, device=dev,
        yaw_action_limit_deg=cfg.yaw_action_limit_deg,
        reward_mode=cfg.reward_mode,
        terrain_names=t_names,
        rigid_only=bool(cfg.rigid_only),
        domain_rand=True, noise=True, seed=cfg.seed,
    )
    model = ProprioceptiveEstimatorActorCritic(
        frame_size=env.frame_size,
        history_len=env.history_len,
        privileged_size=env.privileged_size,
        est_size=env.est_size,
        action_size=env.action_size,
        initial_std=cfg.initial_std,
        mean_bound=cfg.mean_bound,
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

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

    obs, priv, est_tgt = env.reset()
    t0 = time.perf_counter()

    # Rollout storage
    T, N = int(cfg.horizon), int(cfg.envs)
    b_obs = torch.empty((T, N, env.history_len, env.frame_size), device=dev, dtype=torch.float32)
    b_priv = torch.empty((T, N, env.privileged_size), device=dev, dtype=torch.float32)
    b_est_t = torch.empty((T, N, env.est_size), device=dev, dtype=torch.float32)
    b_lat = torch.empty((T, N, env.action_size), device=dev, dtype=torch.float32)
    b_logp = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_val = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_next_val = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_rew = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_term = torch.empty((T, N), device=dev, dtype=torch.bool)
    b_trunc = torch.empty((T, N), device=dev, dtype=torch.bool)

    for r in range(start_rollout + 1, cfg.rollouts + 1):
        model.eval()
        with torch.no_grad():
            vx_acc = 0.0
            for t in range(T):
                model.obs_norm.update(obs[:, -1, :])
                model.priv_norm.update(priv)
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
                b_next_val[t].copy_(model.value(obs, priv))
                vx_acc += float(info['vx_fwd'].mean().item())

        adv, ret = advantages(b_rew, b_val, b_next_val, b_term, b_trunc, gamma=cfg.gamma, lam=cfg.gae_lambda)
        # Flatten + Z2 mirror augmentation (exact 2x symmetric batch)
        f_obs = b_obs.reshape(-1, env.history_len, env.frame_size)
        f_priv = b_priv.reshape(-1, env.privileged_size)
        f_est_t = b_est_t.reshape(-1, env.est_size)
        f_lat = b_lat.reshape(-1, env.action_size)
        f_logp = b_logp.reshape(-1)
        f_adv = adv.reshape(-1)
        f_ret = ret.reshape(-1)

        m_obs, m_priv, m_est, m_lat = mirror_v2_batch(f_obs, f_priv, f_est_t, f_lat)
        all_obs = torch.cat((f_obs, m_obs), dim=0)
        all_priv = torch.cat((f_priv, m_priv), dim=0)
        all_est_t = torch.cat((f_est_t, m_est), dim=0)
        all_lat = torch.cat((f_lat, m_lat), dim=0)
        all_logp = torch.cat((f_logp, f_logp), dim=0)
        all_adv = torch.cat((f_adv, f_adv), dim=0)
        all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
        all_ret = torch.cat((f_ret, f_ret), dim=0)

        M_tot = int(all_obs.shape[0])
        mb_sz = max(64, M_tot // cfg.minibatches)
        model.train()
        kl_acc = 0.0
        est_loss_acc = 0.0
        n_upd = 0

        for _ in range(cfg.epochs):
            perm = torch.randperm(M_tot, device=dev)
            for s0 in range(0, M_tot, mb_sz):
                idx = perm[s0 : s0 + mb_sz]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    new_logp, ent, val_p, _, est_p = model.evaluate_full(all_obs[idx], all_priv[idx], all_lat[idx])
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
                    kl = float((all_logp[idx] - new_logp).mean().abs().item())
                    kl_acc += kl
                    est_loss_acc += float(est_loss.item())
                    n_upd += 1

        mean_kl = kl_acc / max(n_upd, 1)
        if mean_kl > 1.5 * cfg.target_kl:
            lr_cur = max(cfg.min_lr, lr_cur / 1.35)
        elif mean_kl < 0.5 * cfg.target_kl:
            lr_cur = min(cfg.max_lr, lr_cur * 1.25)
        for pg in opt.param_groups:
            pg['lr'] = lr_cur

        mean_rew = float(b_rew.mean().item())
        mean_vx_cm = (vx_acc / float(T)) * 100.0
        entry: dict[str, Any] = {
            'rollout': r,
            'mean_reward': round(mean_rew, 4),
            'mean_vx_cm_s': round(mean_vx_cm, 2),
            'est_mse': round(est_loss_acc / max(n_upd, 1), 5),
            'kl': round(mean_kl, 5),
            'lr': round(lr_cur, 7),
            'wall_s': round(time.perf_counter() - t0, 1),
        }

        if (r % cfg.eval_every == 0) or (r == cfg.rollouts):
            ev_res = evaluate_v2_4terrains(
                model, device=dev, eval_seconds=10.0,
                yaw_action_limit_deg=cfg.yaw_action_limit_deg,
                reward_mode=cfg.reward_mode,
                terrain_names=t_names,
                include_rigid_eval=bool(cfg.rigid_only),
            )
            entry['eval'] = ev_res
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
                'reward_mode': str(cfg.reward_mode),
                'rigid_only': bool(cfg.rigid_only),
                'terrain_names': list(t_names),
            }
            torch.save(ckpt_payload, out_dir / 'latest.pt')
            if is_best:
                torch.save(ckpt_payload, out_dir / 'best.pt')
            history_log.append(entry)
            write_json(prog_path, {'best_score': best_score, 'best_mean_vx_cm_s': mean_vx_ev, 'history': history_log})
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
    args = ap.parse_args()
    cfg = V2RLTrainConfig(
        out_dir=args.out_dir,
        envs=args.envs,
        rollouts=args.rollouts,
        lr=args.lr,
        seed=args.seed,
        resume=args.resume,
        init_weights=args.init_weights,
        yaw_action_limit_deg=args.yaw_limit_deg,
        reward_mode=args.reward_mode,
        rigid_only=bool(args.rigid_only),
        terrain_count=int(args.terrains),
    )
    train_v2_multiterrain_rl(cfg)


if __name__ == '__main__':
    main()
