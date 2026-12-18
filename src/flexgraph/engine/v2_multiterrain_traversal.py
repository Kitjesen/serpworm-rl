"""15-Second Continuous 4-Terrain Traversal Evaluation & 3D Ground Deformation Packager.

Runs head-to-head comparisons between our trained pure-proprioceptive adaptive RL policy
and the Fixed Open-Loop Peristaltic Gait baseline for the 6-segment ``integrated_head_v2``:
  1. 10.0 s isolated per-terrain benchmarks (Sand, Soil, Gravel, Grass).
  2. 15.0 s (450 frames @ 30 fps) continuous 4-terrain traversal (Sand -> Soil -> Gravel -> Grass)
     recording 17-DOF joint waveforms, tendon tensions, velocities, slip, EstNet online estimates,
     128D latent terrain embeddings, and full 610-node flexible strip trajectories.
  3. Offline two-way physical 3D ground replay driving GPU DEM cobbles (Zone 3) and GPU
     Cosserat grass blades (Zone 4) plus elasto-plastic Sand/Soil ruts (Zones 1 & 2) from
     the authentic RL trajectory for cinema-grade PBR multi-terrain video rendering.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from flexgraph.continuum.granular_gpu import GranularDemGpuSolver
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver, make_grass_meadow_layout
from flexgraph.engine.integrated_head_v2 import (
    _apply_overhang_gravity_torques,
    _build_live_strip_capsules,
    _compute_v2_gait_with_heading,
    _compute_wheel_poses_and_boxes,
    _init_v2_rig,
    _make_v2_gravel_bed,
    _make_walled_bed_sdf,
    V2GravelCfg,
)
from flexgraph.engine.v2_rl_terrain_env import (
    V2_TERRAIN_NAMES,
    V2_TERRAIN_NAMES_4,
    V2MultiTerrainRLEnv,
    compute_gait_metrics,
    extract_est_latent,
)
from flexgraph.math3d import quat_rotate, quat_to_mat
from serpworm.physics.gpu_core import GPUCore
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import write_json


_V2_4TERRAIN_BENCH_PROFILES: dict[str, tuple[float, ...]] = {
    'sand':   (0.16,  9.0e3, 4.50, 420.0, 1.25, 0.40, 0.0015, 14.0, 10.0),
    'soil':   (0.24,  1.5e4, 3.80, 850.0, 1.40, 0.78, 0.0020, 11.0, 12.0),
    'gravel': (0.14,  4.2e4, 2.00, 160.0, 0.85, 0.46, 0.0075, 30.0, 26.0),
    'grass':  (0.065, 2.4e4, 1.15, 220.0, 1.30, 0.88, 0.0016, 12.0, 12.0),
}


def _pin_4terrain_bench_profiles(ev: V2MultiTerrainRLEnv) -> None:
    """Isolate 4-terrain evaluation physics from concurrent 5-terrain training edits."""
    if all(k in _V2_4TERRAIN_BENCH_PROFILES for k in ev.terrain_names):
        ev.profile_mat.copy_(
            torch.tensor(
                [_V2_4TERRAIN_BENCH_PROFILES[k] for k in ev.terrain_names],
                device=ev.device,
                dtype=ev.dtype,
            )
        )


@torch.no_grad()
def _evaluate_rl_policy_4terrains(
    model: ProprioceptiveEstimatorActorCritic,
    *,
    device: str | torch.device = 'cuda',
    eval_seconds: float = 10.0,
    yaw_action_limit_deg: float = 24.0,
    reward_mode: str = 'speed',
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES_4,
    include_rigid_eval: bool = False,
) -> dict[str, Any]:
    """Deterministic single-terrain benchmarks with pinned 4-terrain ground physics."""
    model.eval()
    n_t = len(terrain_names)
    ev = V2MultiTerrainRLEnv(
        n=n_t, device=device, episode_seconds=eval_seconds + 2.0,
        yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
        terrain_names=terrain_names, domain_rand=False, noise=False, seed=99,
    )
    _pin_4terrain_bench_profiles(ev)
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
    out_eval = _summarize_isolated_eval(
        terrain_names, np.stack(ten_hist, axis=0), ev.policy_dt,
        vx_sum, slip_sum, pow_sum, t_sum, yaw_sq_sum, x_start, x_end, n_eval,
    )
    out_eval['min_vx_cm_s'] = round(min(v['vx_cm_s'] for v in out_eval['per_terrain'].values()), 2)

    if include_rigid_eval:
        ev_r = V2MultiTerrainRLEnv(
            n=1, device=device, episode_seconds=eval_seconds + 2.0,
            yaw_action_limit_deg=yaw_action_limit_deg, reward_mode=reward_mode,
            terrain_names=terrain_names, rigid_only=True, domain_rand=False, noise=False, seed=99,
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


def _load_policy_with_meta(
    ckpt_path: Path, device: torch.device
) -> tuple[ProprioceptiveEstimatorActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    priv_sz = int(ckpt.get('privileged_size', 24))
    model = ProprioceptiveEstimatorActorCritic(
        frame_size=int(ckpt.get('frame_size', 71)),
        history_len=int(ckpt.get('history_len', 24)),
        privileged_size=priv_sz,
        est_size=int(ckpt.get('est_size', 7)),
        action_size=int(ckpt.get('action_size', 17)),
        mean_bound=float(ckpt.get('mean_bound', 2.5)),
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    raw_names = ckpt.get('terrain_names')
    if raw_names is None:
        t_names = V2_TERRAIN_NAMES_4 if priv_sz == 24 else V2_TERRAIN_NAMES
    else:
        t_names = tuple(raw_names)
    meta = {
        'terrain_names': t_names,
        'yaw_action_limit_deg': float(ckpt.get('yaw_action_limit_deg') or 24.0),
        'reward_mode': str(ckpt.get('reward_mode') or 'speed'),
        'rigid_only': bool(ckpt.get('rigid_only', False)),
    }
    return model, meta


def _load_policy(ckpt_path: Path, device: torch.device) -> ProprioceptiveEstimatorActorCritic:
    return _load_policy_with_meta(ckpt_path, device)[0]


class NonRLAdaptiveCPGController:
    """Pure proprioceptive rule-based adaptive CPG controller (zero RL / zero terrain labels)."""

    def __init__(self, batch: int, device: torch.device, dtype: torch.dtype) -> None:
        self.batch = int(batch)
        self.device = device
        self.dtype = dtype
        self.phase = torch.zeros(self.batch, device=device, dtype=dtype)
        self.f_hz = torch.full((self.batch,), 1.40, device=device, dtype=dtype)
        self.amp_deg = torch.full((self.batch,), 61.0, device=device, dtype=dtype)
        self.sh = torch.full((self.batch,), 1.40, device=device, dtype=dtype)
        self.slip_ema = torch.zeros(self.batch, device=device, dtype=dtype)
        self.load_ema = torch.zeros(self.batch, device=device, dtype=dtype)
        self.rough_ema = torch.zeros(self.batch, device=device, dtype=dtype)
        self.vx_ema = torch.full((self.batch,), 0.12, device=device, dtype=dtype)
        self._seg_ph = torch.tensor([s * math.radians(45.0) for s in range(6)], device=device, dtype=dtype)

    def step(
        self,
        core: GPUCore,
        hw: Any,
        filt_vel: torch.Tensor,
        last_slip_ratio: torch.Tensor,
        servo_des: torch.Tensor,
        gyro_rms: torch.Tensor,
        dt_pol: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        load_sig = (servo_des - core.servo).abs().mean(dim=-1)
        slip_sig = last_slip_ratio.clamp(0.0, 2.5)
        rough_sig = gyro_rms.clamp(0.0, 3.0)
        vx_sig = filt_vel[:, 0].clamp(-0.2, 0.5)

        a_s = 0.20
        self.load_ema.lerp_(load_sig, a_s)
        self.slip_ema.lerp_(slip_sig, a_s)
        self.rough_ema.lerp_(rough_sig, a_s)
        self.vx_ema.lerp_(vx_sig, a_s)

        slow_sig = ((0.125 - self.vx_ema) / 0.055).clamp(0.0, 1.0)
        f_des = (
            1.58
            - 0.34 * slow_sig
            + 0.08 * (self.rough_ema / 0.6).clamp(0.0, 1.0)
        ).clamp(1.22, 1.62)
        sh_des = (1.05 + 1.15 * slow_sig).clamp(1.0, 2.2)
        amp_des = (60.5 + 2.0 * (self.slip_ema / 0.6).clamp(0.0, 1.0)).clamp(60.0, 62.5)

        a_g = 0.15
        self.f_hz.lerp_(f_des, a_g)
        self.sh.lerp_(sh_des, a_g)
        self.amp_deg.lerp_(amp_des, a_g)
        self.phase.add_(2.0 * math.pi * self.f_hz * float(dt_pol))

        sv_mid = float(hw.servo_neutral_deg)
        sv_lo = float(hw.servo_min_deg) + 2.0
        sv_hi = float(hw.servo_max_deg) - 2.0
        max_amp = min(sv_hi - sv_mid, sv_mid - sv_lo)
        amp_eff = self.amp_deg.clamp_max(max_amp)

        ph_s = self.phase[:, None] + self._seg_ph[None, :]
        w_raw = torch.sin(ph_s)
        sh_col = self.sh[:, None]
        w_sh = torch.where(sh_col > 1.08, torch.tanh(sh_col * w_raw) / torch.tanh(sh_col), w_raw)
        seg_deg = (sv_mid + amp_eff[:, None] * w_sh).clamp(sv_lo, sv_hi)
        ten_des = torch.deg2rad(seg_deg).repeat_interleave(2, dim=1)

        seg_mid = core.x[:, :12, :3].reshape(self.batch, 6, 2, 3).mean(dim=2)
        y_err = seg_mid[:, :, 1].mean(dim=1)
        dx_ht = (seg_mid[:, 0, 0] - seg_mid[:, 5, 0]).clamp_min(0.25)
        dy_ht = seg_mid[:, 5, 1] - seg_mid[:, 0, 1]
        psi = torch.atan2(dy_ht, dx_ht)
        steer = (3.2 * y_err + 1.6 * psi).clamp(-0.14, 0.14)
        yaw_span = math.radians(float(hw.yaw_action_limit_deg))
        yaw_des = steer[:, None].expand(self.batch, 5).clamp(-yaw_span, yaw_span).contiguous()
        return ten_des, yaw_des


def _summarize_isolated_eval(
    t_names: tuple[str, ...],
    ten_arr: np.ndarray,
    policy_dt: float,
    vx_sum: torch.Tensor,
    slip_sum: torch.Tensor,
    pow_sum: torch.Tensor,
    t_sum: torch.Tensor,
    yaw_sq_sum: torch.Tensor,
    x_start: torch.Tensor,
    x_end: torch.Tensor,
    n_eval: int,
) -> dict[str, Any]:
    n_t = len(t_names)
    per_t: dict[str, Any] = {}
    mean_vx = 0.0
    mean_cot = 0.0
    for i, name in enumerate(t_names):
        vx_i = float(vx_sum[i].item() / n_eval)
        dist_i = float(-(x_end[i] - x_start[i]).item())
        pow_i = float(pow_sum[i].item() / n_eval)
        cot_i = pow_i / max(36.76 * max(vx_i, 0.01), 1e-4)
        freq_i, amp_i = compute_gait_metrics(ten_arr[:, i, :], policy_dt)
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
    return {
        'mean_vx_cm_s': round((mean_vx / n_t) * 100.0, 2),
        'mean_cot': round(mean_cot / n_t, 3),
        'per_terrain': per_t,
    }


@torch.no_grad()
def evaluate_nonrl_adaptive_4terrains(
    *,
    device: torch.device,
    eval_seconds: float = 10.0,
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES_4,
    yaw_action_limit_deg: float = 24.0,
) -> dict[str, Any]:
    """Run closed-loop Non-RL Adaptive CPG baseline across all active isolated terrains."""
    n_t = len(terrain_names)
    ev = V2MultiTerrainRLEnv(
        n=n_t, device=device, episode_seconds=eval_seconds + 2.0,
        terrain_names=terrain_names, yaw_action_limit_deg=yaw_action_limit_deg,
        domain_rand=False, noise=False, seed=99,
    )
    _pin_4terrain_bench_profiles(ev)
    obs, _, _ = ev.reset()
    for tid in range(n_t):
        ev.terrain_id[tid] = tid
    ev._apply_terrain_profile(F.one_hot(ev.terrain_id, num_classes=n_t).to(dtype=ev.dtype))

    ctrl = NonRLAdaptiveCPGController(n_t, device, ev.dtype)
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
        gyro = obs[:, -1, 46:49].to(dtype=ev.dtype)
        gyro_rms = torch.linalg.vector_norm(gyro, dim=-1) / math.sqrt(3.0)
        ten_des, yw_des = ctrl.step(
            ev.core, ev.hw, ev.filt_vel, ev.last_slip_ratio, ev.servo_des, gyro_rms, ev.policy_dt,
        )
        obs, _, _, _, _, _, info = ev.step_with_targets(ten_des, yw_des)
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
    return _summarize_isolated_eval(
        terrain_names, np.stack(ten_hist, axis=0), ev.policy_dt,
        vx_sum, slip_sum, pow_sum, t_sum, yaw_sq_sum, x_start, x_end, n_eval,
    )


@torch.no_grad()
def evaluate_fixed_gait_4terrains(
    *,
    device: torch.device,
    eval_seconds: float = 10.0,
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES_4,
    yaw_action_limit_deg: float = 24.0,
) -> dict[str, Any]:
    """Run exact Fixed Open-Loop Peristaltic Gait baseline across all isolated terrains."""
    n_t = len(terrain_names)
    ev = V2MultiTerrainRLEnv(
        n=n_t, device=device, episode_seconds=eval_seconds + 2.0,
        terrain_names=terrain_names, yaw_action_limit_deg=yaw_action_limit_deg,
        domain_rand=False, noise=False, seed=99,
    )
    _pin_4terrain_bench_profiles(ev)
    obs, _, _ = ev.reset()
    _ = obs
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
        sim_t = float(st) * ev.policy_dt
        w_pos = ev.core.x[:, :12, :3].reshape(n_t, 6, 2, 3)  # plate proxy matches body Y alignment
        ten_des, yw_des = _compute_v2_gait_with_heading(
            ev.core, ev.hw, w_pos.reshape(n_t, 12, 3), sim_t,
            settle_s=0.0, ramp_s=0.25,
            rope_amp_deg=54.0, yaw_amp_deg=0.0, period_s=0.60,
            rope_phase_deg=60.0, heading_kp_y=3.2, heading_kp_psi=1.6,
        )
        _, _, _, _, _, _, info = ev.step_with_targets(ten_des, yw_des)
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
    return _summarize_isolated_eval(
        terrain_names, np.stack(ten_hist, axis=0), ev.policy_dt,
        vx_sum, slip_sum, pow_sum, t_sum, yaw_sq_sum, x_start, x_end, n_eval,
    )


@torch.no_grad()
def _run_spatial_traversal(
    *,
    mode: str,
    model: ProprioceptiveEstimatorActorCritic | None,
    zone_bounds: tuple[float, ...],
    duration_s: float,
    device: torch.device,
    terrain_names: tuple[str, ...] = V2_TERRAIN_NAMES_4,
    yaw_action_limit_deg: float = 24.0,
) -> dict[str, np.ndarray]:
    """Run deterministic 50 Hz rollout collecting full joint/node/est/latent telemetry."""
    ev = V2MultiTerrainRLEnv(
        n=1, device=device, episode_seconds=duration_s + 5.0,
        terrain_names=terrain_names, yaw_action_limit_deg=yaw_action_limit_deg,
        domain_rand=False, noise=False, seed=7,
    )
    _pin_4terrain_bench_profiles(ev)
    rig_aux = _init_v2_rig(
        device, 1, ev.physics_dt, ev.sensor_dt,
        (0.0220, 0.0160, 0.0360), (0.010, 0.96, 0.92), 0.004,
    )
    ev.set_spatial_zones(zone_bounds)
    obs, _, _ = ev.reset()
    nonrl_ctrl = NonRLAdaptiveCPGController(1, device, ev.dtype) if mode == 'nonrl_adaptive' else None

    n_pol = round(float(duration_s) / ev.policy_dt)
    rec: dict[str, list[np.ndarray]] = {
        't': [],
        'x_nodes': [],
        'wheel_poses': [],
        'q_tendon': [],
        'q_target': [],
        'q_yaw': [],
        'yaw_target': [],
        'tension': [],
        'yaw_torque': [],
        'action': [],
        'vx_fwd': [],
        'x_head': [],
        'x_com': [],
        'slip_ratio': [],
        'rut_mm': [],
        'power_w': [],
        'terrain_weights': [],
        'terrain_id': [],
        'est_pred': [],
        'est_target': [],
        'latent_z': [],
    }

    t_cur = 0.0
    for st in range(n_pol):
        if mode in ('rl', 'rigid_rl'):
            assert model is not None
            act_eff, est_p = model.action_with_estimate(obs)
            lat_z = extract_est_latent(model, obs)
            ten_des, yaw_des, a_cmd = ev.map_action(act_eff)
        elif mode == 'nonrl_adaptive':
            assert nonrl_ctrl is not None
            gyro = obs[:, -1, 46:49].to(dtype=ev.dtype)
            gyro_rms = torch.linalg.vector_norm(gyro, dim=-1) / math.sqrt(3.0)
            ten_des, yaw_des = nonrl_ctrl.step(
                ev.core, ev.hw, ev.filt_vel, ev.last_slip_ratio, ev.servo_des, gyro_rms, ev.policy_dt,
            )
            a_cmd = torch.cat(((ten_des - ev.ten_neutral) / ev.ten_span, yaw_des / ev.yaw_span), dim=-1).clamp(-1.0, 1.0)
            est_p = torch.zeros((1, ev.est_size), device=device, dtype=torch.float32)
            lat_z = torch.zeros((1, 128), device=device, dtype=torch.float32)
        else:
            w_p, _, _ = _compute_wheel_poses_and_boxes(ev.core, rig_aux)
            ten_des, yaw_des = _compute_v2_gait_with_heading(
                ev.core, ev.hw, w_p[:, :, :3], t_cur,
                settle_s=0.0, ramp_s=0.25,
                rope_amp_deg=54.0, yaw_amp_deg=0.0, period_s=0.60,
                rope_phase_deg=60.0, heading_kp_y=3.2, heading_kp_psi=1.6,
            )
            a_cmd = torch.cat(((ten_des - ev.ten_neutral) / ev.ten_span, yaw_des / ev.yaw_span), dim=-1).clamp(-1.0, 1.0)
            est_p = torch.zeros((1, ev.est_size), device=device, dtype=torch.float32)
            lat_z = torch.zeros((1, 128), device=device, dtype=torch.float32)

        ev.servo_des.copy_(ten_des)
        ev.yaw_des.copy_(yaw_des)
        ev.prev_action.copy_(a_cmd)
        slip_tick_sum = 0.0
        com_before = ev.core.x[0, :12, :3].mean(dim=0).clone()

        for _ in range(ev.ticks_per_action):
            if ev.spatial_zone_bounds is not None:
                ev._update_spatial_zone_weights()
            ev._step_actuator_tick(ten_des, yaw_des)

            ev.core.advance_steps(ev.steps_per_tick)
            _apply_overhang_gravity_torques(ev.core, ev.sensor_dt)
            t_cur += ev.sensor_dt

            # Compute tick telemetry
            com_now = ev.core.x[0, :12, :3].mean(dim=0)
            vx_inst = float(-ev.core.v[0, :12, 0].mean().item())
            vy_inst = float(ev.core.v[0, :12, 1].mean().item())
            wz_head = float(ev.core.v[0, 11, 5].item())
            ev.filt_vel[0, 0] = 0.70 * ev.filt_vel[0, 0] + 0.30 * vx_inst
            ev.filt_vel[0, 1] = 0.70 * ev.filt_vel[0, 1] + 0.30 * vy_inst
            ev.filt_vel[0, 2] = 0.70 * ev.filt_vel[0, 2] + 0.30 * wz_head
            slip_m = float(torch.linalg.vector_norm(ev.core.last_slip, dim=-1).mean().item())
            slip_tick_sum += slip_m
            slip_r = min(2.5, slip_m / (abs(vx_inst) + 0.06))
            rut_m = float(ev.core.soil_sinkage.mean().item())
            ev.last_slip_ratio.fill_(slip_r)
            ev.last_rut_m.fill_(rut_m)

            last_frame, _, est_tgt, _ = ev._compute_sensors_and_targets(update_dq=True)

            # Compute exact 12 live wheel poses with rig geometry
            rig_aux['core'] = ev.core
            w_poses, _, _ = _compute_wheel_poses_and_boxes(ev.core, rig_aux)

            ten_p = float((ev.core.tension.reshape(1, 12, 2).mean(dim=-1) * ev.dq_ten.abs() * 0.0235).sum().item())
            yaw_p = float((ev.core.last_yaw_torque.abs() * ev.dq_yaw.abs()).sum().item())

            rec['t'].append(np.float32(t_cur))
            rec['x_nodes'].append(ev.core.x[0].detach().cpu().numpy().astype(np.float32))
            rec['wheel_poses'].append(w_poses[0].detach().cpu().numpy().astype(np.float32))
            rec['q_tendon'].append((ev.core.servo[0] * 180.0 / math.pi).detach().cpu().numpy().astype(np.float32))
            rec['q_target'].append((ten_des[0] * 180.0 / math.pi).detach().cpu().numpy().astype(np.float32))
            q_y_rad = last_frame[0, 36:41].detach().cpu().numpy() * float(ev.yaw_span * 180.0 / math.pi)
            rec['q_yaw'].append(q_y_rad.astype(np.float32))
            rec['yaw_target'].append((yaw_des[0] * 180.0 / math.pi).detach().cpu().numpy().astype(np.float32))
            rec['tension'].append(ev.core.tension[0].detach().cpu().numpy().astype(np.float32))
            rec['yaw_torque'].append(ev.core.last_yaw_torque[0].detach().cpu().numpy().astype(np.float32))
            rec['action'].append(a_cmd[0].detach().cpu().numpy().astype(np.float32))
            rec['vx_fwd'].append(np.float32(ev.filt_vel[0, 0].item()))
            rec['x_head'].append(np.float32(ev.core.x[0, 11, 0].item()))
            rec['x_com'].append(np.float32(com_now[0].item()))
            rec['slip_ratio'].append(np.float32(slip_r))
            rec['rut_mm'].append(np.float32(rut_m * 1000.0))
            rec['power_w'].append(np.float32(ten_p + yaw_p))
            rec['terrain_weights'].append(ev.terrain_weights[0].detach().cpu().numpy().astype(np.float32))
            rec['terrain_id'].append(np.int32(ev.terrain_id[0].item()))
            rec['est_pred'].append(est_p[0].detach().cpu().numpy().astype(np.float32))
            rec['est_target'].append(est_tgt[0].detach().cpu().numpy().astype(np.float32))
            rec['latent_z'].append(lat_z[0].detach().cpu().numpy().astype(np.float32))

        # Shift causal history ONCE per policy step (0.06 s) for exact training parity
        com_after = ev.core.x[0, :12, :3].mean(dim=0)
        vx_pol = float(-(com_after[0] - com_before[0]).item() / ev.policy_dt)
        vy_pol = float((com_after[1] - com_before[1]).item() / ev.policy_dt)
        ev.filt_vel[0, 0] = vx_pol
        ev.filt_vel[0, 1] = vy_pol
        ev.last_slip_ratio.fill_(min(2.5, (slip_tick_sum / float(ev.ticks_per_action)) / (abs(vx_pol) + 0.06)))
        last_frame, _, _, _ = ev._compute_sensors_and_targets(update_dq=False)
        ev.history[:, :-1].copy_(ev.history[:, 1:].clone())
        ev.history[:, -1].copy_(last_frame)
        obs = ev.history.clone()

    out: dict[str, np.ndarray] = {}
    for k, v in rec.items():
        out[k] = np.stack(v, axis=0)
    return out


def _resample_50hz_to_30fps(traj: dict[str, np.ndarray], duration_s: float, fps: int = 30) -> dict[str, np.ndarray]:
    """Resample 50 Hz rollout telemetry cleanly onto exact 30 fps frame timestamps."""
    T_out = int(round(float(duration_s) * int(fps)))
    t_src = traj['t'].astype(np.float64)
    t_dst = (np.arange(T_out, dtype=np.float64) + 1.0) / float(fps)
    idx_near = np.clip(np.searchsorted(t_src, t_dst), 0, len(t_src) - 1)

    res: dict[str, np.ndarray] = {'t': t_dst.astype(np.float32)}
    for k, arr in traj.items():
        if k == 't':
            continue
        if arr.dtype == np.int32 or k in ('terrain_id',):
            res[k] = arr[idx_near]
            continue
        # Linear interpolation on scalar/vector fields & x_nodes positions
        i0 = np.clip(np.searchsorted(t_src, t_dst, side='right') - 1, 0, len(t_src) - 1)
        i1 = np.clip(i0 + 1, 0, len(t_src) - 1)
        dt = np.maximum(t_src[i1] - t_src[i0], 1e-8)
        alpha = np.clip((t_dst - t_src[i0]) / dt, 0.0, 1.0)
        sh = (T_out,) + (1,) * (arr.ndim - 1)
        a_exp = alpha.reshape(sh).astype(np.float32)
        val = (1.0 - a_exp) * arr[i0].astype(np.float32) + a_exp * arr[i1].astype(np.float32)
        if k in ('x_nodes', 'wheel_poses'):
            # Re-normalize interpolated quaternions [..., 3:7] with shortest-path dot check
            q0 = arr[i0, ..., 3:7].astype(np.float32)
            q1 = arr[i1, ..., 3:7].astype(np.float32)
            dot = np.sum(q0 * q1, axis=-1, keepdims=True)
            q1s = np.where(dot < 0.0, -q1, q1)
            qb = (1.0 - a_exp) * q0 + a_exp * q1s
            qb /= np.maximum(np.linalg.norm(qb, axis=-1, keepdims=True), 1e-8)
            val[..., 3:7] = qb
        res[k] = val.astype(np.float32)
    return res


def _build_ground_deformations_30fps(
    traj30: dict[str, np.ndarray],
    zone_bounds: tuple[float, float, float],
    rig: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Generate authentic 3D wheel-rut heightfields (Sand/Soil), DEM cobbles (Gravel), & Cosserat Grass."""
    xb1, xb2, xb3 = (float(v) for v in zone_bounds)
    x_610 = traj30['x_nodes']       # [T, 610, 7]
    w_pos = traj30['wheel_poses']   # [T, 12, 7]
    rut_mm = traj30['rut_mm']       # [T]
    T = int(x_610.shape[0])

    x_head_min = float(x_610[:, :12, 0].min())
    x_tail_max = float(x_610[:, :12, 0].max())
    px_min = x_610[:, :12, 0].min(axis=1)
    px_max = x_610[:, :12, 0].max(axis=1)
    py_min = x_610[:, :12, 1].min(axis=1)
    py_max = x_610[:, :12, 1].max(axis=1)
    y_rob_min = float(py_min.min())
    y_rob_max = float(py_max.max())

    m_ss = px_max >= (xb2 - 0.35)
    m_grv = (px_min <= (xb2 + 0.25)) & (px_max >= (xb3 - 0.25))
    m_grs = px_min <= (xb3 + 0.25)

    ss_y0 = min(-0.46, math.floor((float(py_min[m_ss].min() if np.any(m_ss) else y_rob_min) - 0.32) * 20.0) / 20.0)
    ss_y1 = max(+0.46, math.ceil((float(py_max[m_ss].max() if np.any(m_ss) else y_rob_max) + 0.32) * 20.0) / 20.0)
    y_g_min = float(py_min[m_grv].min() if np.any(m_grv) else y_rob_min)
    y_g_max = float(py_max[m_grv].max() if np.any(m_grv) else y_rob_max)
    g_y0 = min(-0.46, math.floor((y_g_min - 0.34) * 20.0) / 20.0)
    g_y1 = max(+0.46, math.ceil((y_g_max + 0.34) * 20.0) / 20.0)
    gr_y0 = min(-0.46, math.floor((float(py_min[m_grs].min() if np.any(m_grs) else y_rob_min) - 0.34) * 20.0) / 20.0)
    gr_y1 = max(+0.46, math.ceil((float(py_max[m_grs].max() if np.any(m_grs) else y_rob_max) + 0.34) * 20.0) / 20.0)

    # --- 1. Unified Sand + Soil Elasto-Plastic Heightfield [xb2 - 0.14 .. x_tail_max + 0.18] ---
    hf_x0 = xb2 - 0.14
    hf_x1 = x_tail_max + 0.18
    hf_y0, hf_y1 = ss_y0, ss_y1
    nx_hf = max(180, int(round((hf_x1 - hf_x0) / 0.010)))
    ny_hf = max(128, int(round((ss_y1 - ss_y0) / 0.008)))
    hf_xs = np.linspace(hf_x0, hf_x1, nx_hf, dtype=np.float32)
    hf_ys = np.linspace(hf_y0, hf_y1, ny_hf, dtype=np.float32)
    gx, gy = np.meshgrid(hf_xs, hf_ys, indexing='ij')

    # Zone mask: 0=Sand (x >= xb1), 1=Soil (x < xb1) with smooth wavy edge
    xb1_wavy = xb1 + 0.018 * np.sin(gy * 11.0)
    is_soil_w = 1.0 / (1.0 + np.exp((gx - xb1_wavy) / 0.025))
    sand_soil_hf = np.zeros((T, nx_hf, ny_hf), dtype=np.float32)
    cur_groove = np.zeros((nx_hf, ny_hf), dtype=np.float32)
    cur_berm = np.zeros((nx_hf, ny_hf), dtype=np.float32)
    front_pts_xy = np.empty((T, 2, 2), dtype=np.float32)

    for fi in range(T):
        # Collect 12 strip wheel contacts + 2 front support wheels
        pts_w = w_pos[fi, :, :2]  # [12, 2]
        p11 = x_610[fi, 11]
        # Front wheel offsets rotated in plate 11 yaw
        yaw11 = math.atan2(
            2.0 * (p11[6] * p11[5] + p11[3] * p11[4]),
            1.0 - 2.0 * (p11[4] ** 2 + p11[5] ** 2),
        )
        ca, sa = math.cos(yaw11), math.sin(yaw11)
        fw0 = np.array([p11[0] - 0.1112 * ca - 0.030 * sa, p11[1] - 0.1112 * sa + 0.030 * ca], dtype=np.float32)
        fw1 = np.array([p11[0] - 0.1112 * ca + 0.030 * sa, p11[1] - 0.1112 * sa - 0.030 * ca], dtype=np.float32)
        front_pts_xy[fi, 0] = fw0
        front_pts_xy[fi, 1] = fw1
        all_xy = np.vstack([pts_w, fw0[None], fw1[None]])  # [14, 2]

        in_zone = (all_xy[:, 0] >= hf_x0 - 0.03) & (all_xy[:, 0] <= hf_x1 + 0.03)
        if np.any(in_zone):
            active_xy = all_xy[in_zone]
            d2 = (gx[..., None] - active_xy[None, None, :, 0]) ** 2 + (gy[..., None] - active_xy[None, None, :, 1]) ** 2
            min_d = np.sqrt(np.min(d2, axis=-1))
            depth_scale = np.clip(float(rut_mm[fi]) / 1000.0, 0.0022, 0.0052)
            # Crisp parabolic tire trough + extruded lateral ridge in loose sand
            trough = depth_scale * np.clip(1.0 - (min_d / 0.017) ** 2, 0.0, 1.0)
            ridge = 0.28 * depth_scale * np.exp(-((min_d - 0.023) / 0.008) ** 2) * (1.0 - 0.45 * is_soil_w)
            cur_groove = np.maximum(cur_groove, trough)
            cur_berm = np.maximum(cur_berm, ridge)
        sand_soil_hf[fi] = np.clip(cur_berm - cur_groove, -0.0065, 0.0025)

    # --- 2. Zone 3 Real 3D DEM Gravel Cobbles [xb3 - 0.10 .. xb2 + 0.10] ---
    g_x0, g_x1 = xb3 - 0.10, xb2 + 0.10
    g_cfg = V2GravelCfg(
        bed_x_range=(g_x0, g_x1),
        bed_y_range=(g_y0, g_y1),
        bed_z_bottom=-0.022,
        n_layers=2,
        xy_spacing_m=0.0172,
        z_spacing_m=0.0138,
        radius_range_m=(0.0062, 0.0082),
        youngs_modulus=1.4e6,
        mu=0.88,
        mu_roll=0.65,
        mu_wall=0.92,
        linear_damp=2.2,
        angular_damp=3.2,
        settle_dem_ticks=160,
        device=str(device),
    )
    pts_g, rad_g = _make_v2_gravel_bed(g_cfg)
    sdf_g = _make_walled_bed_sdf(g_cfg.bed_x_range, g_cfg.bed_y_range, g_cfg.bed_z_bottom, 0.04)
    dem = GranularDemGpuSolver(
        pts_g, sdf_g, batch=1, dt=0.005, substeps=12, radii=rad_g,
        density=g_cfg.density, youngs_modulus=g_cfg.youngs_modulus, poisson_ratio=g_cfg.poisson_ratio,
        restitution=g_cfg.restitution, mu=g_cfg.mu, mu_roll=g_cfg.mu_roll, mu_wall=g_cfg.mu_wall,
        linear_damp=g_cfg.linear_damp, angular_damp=g_cfg.angular_damp, quaternion_seed=2039,
        device=device, dtype=torch.float32,
    )
    for _ in range(g_cfg.settle_dem_ticks):
        dem.step()
    dem.v.zero_()
    dem.omega.zero_()

    # Shift DEM stone height + synchronize GPU SDF floor BEFORE pass-2 equilibrium settle
    z_med_g = float(torch.median(dem.x[0, :, 2]).item())
    z_top_g = float(torch.median(dem.x[0, dem.x[0, :, 2] >= z_med_g, 2]).item())
    dem_z_shift = -z_top_g - 0.004  # cobble upper centers at -4 mm, crests at ~ +3 mm (exact v2 bed)
    new_z_bottom = g_cfg.bed_z_bottom + dem_z_shift
    dem.x[:, :, 2].add_(dem_z_shift)
    sdf_g2 = _make_walled_bed_sdf(g_cfg.bed_x_range, g_cfg.bed_y_range, new_z_bottom, 0.04)
    dem.update_world(sdf_g2)
    for _ in range(100):
        dem.step(dt=0.005, substeps=12)
    dem.put_all_to_sleep(sleep_v=0.012, sleep_w=0.50, wake_v=0.095, calm_ticks=24)

    # Pre-upload replay trajectory to GPU for fast zero-host-copy CFL-stable substeps
    zero_mass_24 = torch.full((1, 24), 1.0, device=device, dtype=torch.float32)
    zero_rad_24 = torch.zeros((1, 24), device=device, dtype=torch.float32)
    box_half_14 = rig['box_half']
    box_owner_14 = rig['box_owner']
    box_local_off = rig['box_local_off']
    front_box_off = rig['front_box_off']
    sc_r, sc_oa, sc_ob, sc_u0, sc_u1 = rig['sc_r'], rig['sc_oa'], rig['sc_ob'], rig['sc_u0'], rig['sc_u1']
    strip_knots_t = rig['strip_knot_ids_t']

    x610_t = torch.from_numpy(x_610).to(device=device, dtype=torch.float32)
    wpos_t = torch.from_numpy(w_pos).to(device=device, dtype=torch.float32)
    vx_plate_all = torch.zeros((T, 12, 3), device=device, dtype=torch.float32)
    vx_wheel_all = torch.zeros((T, 12, 3), device=device, dtype=torch.float32)
    if T > 1:
        vx_plate_all[1:] = (x610_t[1:, :12, :3] - x610_t[:-1, :12, :3]) * 30.0
        vx_wheel_all[1:] = (wpos_t[1:, :12, :3] - wpos_t[:-1, :12, :3]) * 30.0

    gravel_pos_list = []
    gravel_quat_list = []
    for fi in range(T):
        xt = x610_t[fi : fi + 1]
        wt = wpos_t[fi : fi + 1]
        vx_f = torch.zeros((1, 24, 6), device=device, dtype=torch.float32)
        vx_f[0, :12, :3] = vx_plate_all[fi]
        vx_f[0, 12:24, :3] = vx_wheel_all[fi]
        bx_24 = torch.cat((xt[:, :12, :3], wt[:, :, :3]), dim=1).contiguous()
        bp_12 = wt[:, :, :3] + quat_rotate(wt[:, :, 3:7], box_local_off[None])
        p11_t = xt[:, 11, :3]
        q11_t = xt[:, 11, 3:7][:, None, :].expand(1, 2, 4).contiguous()
        bp_f = p11_t[:, None, :] + quat_rotate(q11_t, front_box_off[None])
        bp_14 = torch.cat((bp_12, bp_f), dim=1).contiguous()
        bq_14 = torch.cat((wt[:, :, 3:7], q11_t), dim=1).contiguous()
        knots = xt[:, strip_knots_t, :3]
        sc_a = knots[:, :, :-1, :].reshape(1, 192, 3).contiguous()
        sc_b = knots[:, :, 1:, :].reshape(1, 192, 3).contiguous()

        dem.step(
            dt=1.0 / 30.0, substeps=32,
            body_x=bx_24, body_v=vx_f, body_radii=zero_rad_24, body_mass=zero_mass_24,
            boxes=(bp_14, bq_14, box_half_14, box_owner_14),
            strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1),
            body_mu=0.65,
        )
        gravel_pos_list.append(dem.x[0].detach().cpu().numpy().astype(np.float32))
        gravel_quat_list.append(dem.q[0].detach().cpu().numpy().astype(np.float32))

    # --- 3. Zone 4 Real Living Cosserat Grass [x_head_min - 0.35 .. xb3 + 0.12] ---
    gr_x0, gr_x1 = min(x_head_min - 0.35, xb3 - 1.15), xb3 + 0.12
    ny_grass = max(128, int(round((gr_y1 - gr_y0) / 0.008)))
    n_blades = max(4800, min(14000, int(round(4200.0 * (gr_x1 - gr_x0) * (gr_y1 - gr_y0)))))
    meadow = make_grass_meadow_layout(
        (gr_x0 + 0.008, gr_x1 - 0.008), (gr_y0 + 0.008, gr_y1 - 0.008),
        num_blades=n_blades, num_segments=4,
        length_range_m=(0.056, 0.092), width_range_m=(0.0035, 0.0050),
        ei_range_nm2=(3.2e-6, 6.0e-6), seed=2026, dtype=torch.float32,
    )
    grass = GrassTurfGpuSolver(
        meadow['root_xy'], meadow['blade_len'], meadow['blade_width'], meadow['blade_ei'],
        blade_yaw=meadow['blade_yaw'], dpsi_nat=meadow['dpsi_nat'],
        num_segments=4, batch=1, dt=1.0 / 30.0, substeps=32,
        soil_x_range=(gr_x0, gr_x1), soil_y_range=(gr_y0, gr_y1),
        soil_grid_dims=(max(160, int(round((gr_x1 - gr_x0) / 0.010))), ny_grass), soil_z0=0.0,
        bw_k=1.6e6, bw_n=0.85, soil_damp=3.2e4, blade_radius=0.0032,
        k_contact=18.0, c_contact=0.14, mu_stem=0.44,
        device=device, dtype=torch.float32,
    )
    grass.reset()
    for _ in range(20):
        grass.step(dt=0.005, substeps=4)
    blade_dpsi_list = []
    grass_hf_list = []
    for fi in range(T):
        xt = x610_t[fi : fi + 1]
        wt = wpos_t[fi : fi + 1]
        vx_f = torch.zeros((1, 24, 6), device=device, dtype=torch.float32)
        vx_f[0, :12, :3] = vx_plate_all[fi]
        vx_f[0, 12:24, :3] = vx_wheel_all[fi]
        bx_24 = torch.cat((xt[:, :12, :3], wt[:, :, :3]), dim=1).contiguous()
        bp_12 = wt[:, :, :3] + quat_rotate(wt[:, :, 3:7], box_local_off[None])
        p11_t = xt[:, 11, :3]
        q11_t = xt[:, 11, 3:7][:, None, :].expand(1, 2, 4).contiguous()
        bp_f = p11_t[:, None, :] + quat_rotate(q11_t, front_box_off[None])
        bp_14 = torch.cat((bp_12, bp_f), dim=1).contiguous()
        bq_14 = torch.cat((wt[:, :, 3:7], q11_t), dim=1).contiguous()
        knots = xt[:, strip_knots_t, :3]
        sc_a = knots[:, :, :-1, :].reshape(1, 192, 3).contiguous()
        sc_b = knots[:, :, 1:, :].reshape(1, 192, 3).contiguous()

        grass.step(
            dt=1.0 / 30.0, substeps=32,
            body_x=bx_24, body_v=vx_f, body_radii=zero_rad_24, body_mass=zero_mass_24,
            boxes=(bp_14, bq_14, box_half_14, box_owner_14),
            strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1),
            strip_mu=0.35,
        )
        blade_dpsi_list.append(grass.dpsi[0].detach().cpu().numpy().astype(np.float32))
        grass_hf_list.append(grass.soil_z[0].detach().cpu().numpy().astype(np.float32))

    gravel_pos_arr = np.stack(gravel_pos_list, axis=0)
    gravel_quat_arr = np.stack(gravel_quat_list, axis=0)
    grass_dpsi_arr = np.stack(blade_dpsi_list, axis=0)
    assert np.isfinite(gravel_pos_arr).all(), 'Non-finite gravel DEM coordinates detected'
    assert np.isfinite(grass_dpsi_arr).all(), 'Non-finite grass blade angles detected'

    # --- 4. Automated Ground-Fidelity Verification (Unvisited vs Visited Motion) ---
    all_rob_xy_np = np.concatenate((x_610[:, :12, :2], w_pos[:, :, :2], front_pts_xy), axis=1)  # [T, 26, 2]
    all_rob_xy_t = torch.from_numpy(all_rob_xy_np.reshape(-1, 2)).to(device=device, dtype=torch.float32)
    g0_xy_t = torch.from_numpy(gravel_pos_arr[0, :, :2]).to(device=device, dtype=torch.float32)
    min_d_g_chunks = [
        torch.cdist(g0_xy_t, all_rob_xy_t[i0 : i0 + 4096]).min(dim=1).values
        for i0 in range(0, int(all_rob_xy_t.shape[0]), 4096)
    ]
    min_d_g = torch.stack(min_d_g_chunks, dim=1).min(dim=1).values.cpu().numpy()

    g_disp_max_t = np.linalg.norm(gravel_pos_arr - gravel_pos_arr[0:1], axis=-1).max(axis=0) * 1000.0
    g_disp_end = np.linalg.norm(gravel_pos_arr[-1] - gravel_pos_arr[0], axis=-1) * 1000.0
    f_early = min(29, T - 1)
    early_rob_xy_t = torch.from_numpy(all_rob_xy_np[: f_early + 1].reshape(-1, 2)).to(device=device, dtype=torch.float32)
    d_early_g = torch.cdist(g0_xy_t, early_rob_xy_t).min(dim=1).values.cpu().numpy()
    early_far_g = d_early_g > 0.15
    g_early_disp = np.linalg.norm(gravel_pos_arr[f_early] - gravel_pos_arr[0], axis=-1) * 1000.0
    gravel_early_max_mm = float(g_early_disp[early_far_g].max()) if np.any(early_far_g) else 0.0

    unvis_g = min_d_g > 0.12
    vis_g = min_d_g < 0.06
    gravel_unvis_mean = float(g_disp_end[unvis_g].mean()) if np.any(unvis_g) else 0.0
    gravel_unvis_p95 = float(np.percentile(g_disp_end[unvis_g], 95)) if np.any(unvis_g) else 0.0
    gravel_unvis_max = float(g_disp_end[unvis_g].max()) if np.any(unvis_g) else 0.0
    gravel_vis_mean = float(g_disp_max_t[vis_g].mean()) if np.any(vis_g) else 0.0
    gravel_vis_max = float(g_disp_max_t[vis_g].max()) if np.any(vis_g) else 0.0

    gr_tilt_all = np.degrees(np.linalg.norm(grass_dpsi_arr - grass_dpsi_arr[0:1], axis=-1).sum(axis=-1))
    grass_early_max_deg = float(gr_tilt_all[f_early].max())
    grass_vis_max_deg = float(gr_tilt_all.max())

    fidelity = {
        'gravel_early_max_drift_mm': round(gravel_early_max_mm, 4),
        'gravel_unvisited_mean_mm': round(gravel_unvis_mean, 4),
        'gravel_unvisited_p95_mm': round(gravel_unvis_p95, 4),
        'gravel_unvisited_max_mm': round(gravel_unvis_max, 4),
        'gravel_visited_mean_mm': round(gravel_vis_mean, 2),
        'gravel_visited_max_mm': round(gravel_vis_max, 2),
        'grass_early_max_tilt_deg': round(grass_early_max_deg, 4),
        'grass_visited_max_tilt_deg': round(grass_vis_max_deg, 2),
        'gravel_bed_y_range_m': [round(g_y0, 3), round(g_y1, 3)],
        'grass_bed_y_range_m': [round(gr_y0, 3), round(gr_y1, 3)],
        'robot_gravel_y_range_m': [round(y_g_min, 3), round(y_g_max, 3)],
        'robot_y_range_m': [round(y_rob_min, 3), round(y_rob_max, 3)],
    }
    print(f'[Ground Fidelity Audit] {json.dumps(fidelity, ensure_ascii=False)}', flush=True)

    return {
        'sand_soil_hf': sand_soil_hf,
        'sand_soil_hf_x': hf_xs,
        'sand_soil_hf_y': hf_ys,
        'gravel_pos': gravel_pos_arr,
        'gravel_quat': gravel_quat_arr,
        'gravel_radii': dem.radii.detach().cpu().numpy().astype(np.float32),
        'gravel_bounds': np.asarray([g_x0, g_x1, g_y0, g_y1, new_z_bottom, 0.0], dtype=np.float32),
        'grass_blade_dpsi': grass_dpsi_arr,
        'grass_soil_hf': np.stack(grass_hf_list, axis=0),
        'grass_root_xy': meadow['root_xy'].detach().cpu().numpy().astype(np.float32),
        'grass_blade_len': meadow['blade_len'].detach().cpu().numpy().astype(np.float32),
        'grass_blade_width': meadow['blade_width'].detach().cpu().numpy().astype(np.float32),
        'grass_blade_yaw': meadow['blade_yaw'].detach().cpu().numpy().astype(np.float32),
        'grass_bounds': np.asarray([gr_x0, gr_x1, gr_y0, gr_y1, -0.05, 0.0], dtype=np.float32),
        'grass_num_segments': np.int32(4),
        'ground_fidelity': fidelity,
    }


def _zone_stats_from_traj(
    traj30: dict[str, np.ndarray],
    pure_bench: dict[str, Any],
    t_names: tuple[str, ...],
    fps: int,
) -> dict[str, Any]:
    zone_stats: dict[str, Any] = {}
    for zi, zname in enumerate(t_names):
        mask = traj30['terrain_id'] == zi
        if int(mask.sum()) >= 12:
            f_z, a_z = compute_gait_metrics(traj30['q_tendon'][mask], 1.0 / float(fps))
            vx_z = float(np.mean(traj30['vx_fwd'][mask]) * 100.0)
            sl_z = float(np.mean(traj30['slip_ratio'][mask]) * 100.0)
        else:
            f_z = float(pure_bench['per_terrain'][zname]['dom_freq_hz'])
            a_z = float(pure_bench['per_terrain'][zname]['stroke_amp_deg'])
            vx_z = float(pure_bench['per_terrain'][zname]['vx_cm_s'])
            sl_z = float(pure_bench['per_terrain'][zname]['slip_pct'])
        zone_stats[zname] = {
            'n_frames': int(mask.sum()),
            'rl_vx_cm_s': round(vx_z, 2),
            'rl_slip_pct': round(sl_z, 2),
            'rl_freq_hz': round(f_z, 3),
            'rl_amp_deg': round(a_z, 2),
        }
    return zone_stats


def run_traversal_evaluation(
    *,
    ckpt_path: Path,
    rigid_ckpt_path: Path | None = None,
    out_dir: Path,
    duration_s: float = 32.0,
    fps: int = 30,
    device_str: str = 'cuda',
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device_str)
    model, rl_meta = _load_policy_with_meta(ckpt_path, dev)
    t_names: tuple[str, ...] = rl_meta['terrain_names']
    yaw_lim = float(rl_meta['yaw_action_limit_deg'])

    rigid_model = None
    rigid_meta: dict[str, Any] = {}
    if rigid_ckpt_path is not None and rigid_ckpt_path.is_file():
        rigid_model, rigid_meta = _load_policy_with_meta(rigid_ckpt_path, dev)

    t0 = time.perf_counter()
    print('[1/5] Evaluating 10s Pure-Terrain Benchmarks (Full-RL vs Non-RL Adaptive vs Rigid-RL vs Fixed)...', flush=True)
    rl_bench = _evaluate_rl_policy_4terrains(
        model, device=dev, eval_seconds=10.0,
        yaw_action_limit_deg=yaw_lim, reward_mode=rl_meta['reward_mode'], terrain_names=t_names,
    )
    nonrl_bench = evaluate_nonrl_adaptive_4terrains(
        device=dev, eval_seconds=10.0, terrain_names=t_names, yaw_action_limit_deg=yaw_lim,
    )
    fixed_bench = evaluate_fixed_gait_4terrains(
        device=dev, eval_seconds=10.0, terrain_names=t_names, yaw_action_limit_deg=yaw_lim,
    )
    rigid_bench = None
    if rigid_model is not None:
        rigid_bench = _evaluate_rl_policy_4terrains(
            rigid_model, device=dev, eval_seconds=10.0,
            yaw_action_limit_deg=float(rigid_meta.get('yaw_action_limit_deg', yaw_lim)),
            reward_mode=str(rigid_meta.get('reward_mode', 'speed')),
            terrain_names=t_names, include_rigid_eval=True,
        )

    print(f'[2/5] Running {duration_s:.1f}s Continuous Wide 4-Terrain Traversal (Soil=1.75 m, Gravel=1.65 m)...', flush=True)
    xb1 = -1.65
    w_soil = 1.75
    w_gravel = 1.65
    xb2 = xb1 - w_soil
    xb3 = xb2 - w_gravel
    zone_bounds = (xb1, xb2, xb3)
    raw_rl = _run_spatial_traversal(
        mode='rl', model=model, zone_bounds=zone_bounds, duration_s=duration_s,
        device=dev, terrain_names=t_names, yaw_action_limit_deg=yaw_lim,
    )
    t_total_rl = max(1, len(raw_rl['terrain_id']))
    counts = [int((raw_rl['terrain_id'] == z).sum()) for z in range(len(t_names))]
    if counts[-1] < int(0.16 * t_total_rl):
        need_frac = max(0.0, 0.20 - float(counts[-1]) / float(t_total_rl))
        trim = min(0.45, need_frac * 2.5)
        w_soil = max(1.50, w_soil - 0.55 * trim)
        w_gravel = max(1.45, w_gravel - 0.45 * trim)
        xb2 = xb1 - w_soil
        xb3 = xb2 - w_gravel
        zone_bounds = (xb1, xb2, xb3)
        raw_rl = _run_spatial_traversal(
            mode='rl', model=model, zone_bounds=zone_bounds, duration_s=duration_s,
            device=dev, terrain_names=t_names, yaw_action_limit_deg=yaw_lim,
        )
        counts = [int((raw_rl['terrain_id'] == z).sum()) for z in range(len(t_names))]
    print(
        f'      Zone bounds X (Sand > Soil > Gravel > Grass): {[round(v, 3) for v in zone_bounds]} '
        f'(w_soil={w_soil:.2f} m, w_gravel={w_gravel:.2f} m, 50Hz counts={counts})',
        flush=True,
    )

    print('[3/5] Running Non-RL Adaptive CPG, Dynamics-Free Rigid-RL, & Fixed Baselines on identical bounds...', flush=True)
    raw_nonrl = _run_spatial_traversal(
        mode='nonrl_adaptive', model=None, zone_bounds=zone_bounds, duration_s=duration_s,
        device=dev, terrain_names=t_names, yaw_action_limit_deg=yaw_lim,
    )
    raw_fx = _run_spatial_traversal(
        mode='fixed', model=None, zone_bounds=zone_bounds, duration_s=duration_s,
        device=dev, terrain_names=t_names, yaw_action_limit_deg=yaw_lim,
    )
    raw_rigid = None
    if rigid_model is not None:
        raw_rigid = _run_spatial_traversal(
            mode='rigid_rl', model=rigid_model, zone_bounds=zone_bounds, duration_s=duration_s,
            device=dev, terrain_names=t_names, yaw_action_limit_deg=float(rigid_meta.get('yaw_action_limit_deg', yaw_lim)),
        )

    rl_30 = _resample_50hz_to_30fps(raw_rl, duration_s=duration_s, fps=fps)
    nonrl_30 = _resample_50hz_to_30fps(raw_nonrl, duration_s=duration_s, fps=fps)
    fx_30 = _resample_50hz_to_30fps(raw_fx, duration_s=duration_s, fps=fps)
    rigid_30 = _resample_50hz_to_30fps(raw_rigid, duration_s=duration_s, fps=fps) if raw_rigid is not None else None

    # Compute EstNet R2 / MAE + per-zone summary
    ep = rl_30['est_pred']
    et = rl_30['est_target']
    mae_vx = float(np.mean(np.abs(ep[:, 0] - et[:, 0]) * 25.0))
    mae_drag = float(np.mean(np.abs(ep[:, 5] - et[:, 5]) * 0.30))
    mae_slip = float(np.mean(np.abs(ep[:, 6] - et[:, 6]) * 120.0))
    zone_stats = _zone_stats_from_traj(rl_30, rl_bench, t_names, fps)
    transition_times: list[dict[str, Any]] = []
    tid_rl = rl_30['terrain_id']
    t_rl = rl_30['t']
    for k_t in range(len(t_names)):
        idx_c = np.flatnonzero(tid_rl >= k_t + 1)
        if len(idx_c) > 0:
            i_c = int(idx_c[0])
            if i_c > 0:
                transition_times.append({
                    'from': t_names[int(tid_rl[i_c - 1])],
                    'to': t_names[int(tid_rl[i_c])],
                    't_s': round(float(t_rl[i_c]), 3),
                    'frame': i_c,
                })

    rig_pack = _init_v2_rig(
        dev, 1, 0.001, 0.02,
        (0.0220, 0.0160, 0.0360), (0.010, 0.96, 0.92), 0.004,
    )
    ground_keys = (
        'sand_soil_hf', 'sand_soil_hf_x', 'sand_soil_hf_y',
        'gravel_pos', 'gravel_quat', 'gravel_radii', 'gravel_bounds',
        'grass_blade_dpsi', 'grass_soil_hf', 'grass_root_xy',
        'grass_blade_len', 'grass_blade_width', 'grass_blade_yaw',
        'grass_bounds', 'grass_num_segments',
    )
    prev_npz_p = out_dir / 'v2_rl_traversal_traj.npz'
    prev_sum_p = out_dir / 'v2_rl_adaptation_summary.json'
    ground_deform: dict[str, Any] | None = None
    ground_fidelity: dict[str, Any] | None = None
    if prev_npz_p.is_file() and prev_sum_p.is_file():
        try:
            prev_sum = json.loads(prev_sum_p.read_text(encoding='utf-8'))
            with np.load(prev_npz_p) as prev_npz:
                if (
                    'ground_fidelity' in prev_sum
                    and 'x_610' in prev_npz
                    and 'zone_bounds_x' in prev_npz
                    and prev_npz['x_610'].shape == rl_30['x_nodes'].shape
                    and np.allclose(prev_npz['x_610'], rl_30['x_nodes'], atol=1e-5)
                    and np.allclose(prev_npz['zone_bounds_x'], np.asarray(zone_bounds, dtype=np.float32), atol=1e-5)
                    and all(k in prev_npz for k in ground_keys)
                ):
                    print(f'[4/5] Reusing exact-match verified 3D ground deformations ({rl_30["t"].shape[0]} frames)...', flush=True)
                    ground_deform = {k: np.array(prev_npz[k], copy=True) for k in ground_keys}
                    ground_fidelity = dict(prev_sum['ground_fidelity'])
        except Exception:
            ground_deform = None
            ground_fidelity = None
    if ground_deform is None or ground_fidelity is None:
        print(f'[4/5] Simulating 3D GPU DEM Gravel + Living Cosserat Grass + Sand/Soil Ruts ({rl_30["t"].shape[0]} frames)...', flush=True)
        ground_deform = _build_ground_deformations_30fps(rl_30, zone_bounds, rig_pack, dev)
        ground_fidelity = ground_deform.pop('ground_fidelity')
    assert ground_fidelity['gravel_early_max_drift_mm'] < 0.5, f"Early gravel drift too large: {ground_fidelity}"
    assert ground_fidelity['gravel_unvisited_p95_mm'] < 0.5, f"Unvisited gravel drift too large: {ground_fidelity}"
    assert ground_fidelity['gravel_visited_max_mm'] > 15.0, f"Visited gravel motion too small: {ground_fidelity}"
    assert ground_fidelity['grass_early_max_tilt_deg'] < 0.1, f"Early grass drift too large: {ground_fidelity}"
    assert ground_fidelity['grass_visited_max_tilt_deg'] > 35.0, f"Visited grass tilt too small: {ground_fidelity}"

    print('[5/5] Packaging 4-controller trajectories & adaptation summary JSON...', flush=True)
    rig_core = rig_pack['core']
    common_meta = {
        'robot_model': np.asarray('integrated_head_v2'),
        'num_robot_segments': np.int32(6),
        'num_plates': np.int32(12),
        'fps': np.float32(fps),
        'duration_s': np.float32(duration_s),
        'zone_bounds_x': np.asarray(zone_bounds, dtype=np.float32),
        'strip_nodes': rig_pack['strip_nodes_np'],
        'transforms': rig_core.transforms.detach().cpu().numpy().astype(np.float32),
        'anchors': rig_core.anchors.detach().cpu().numpy().astype(np.float32),
        'guides': rig_core.guides.detach().cpu().numpy().astype(np.float32),
        'wheel_mounts': rig_pack['wheel_mounts_rel'],
        'x_610': rl_30['x_nodes'],
    }
    np.savez_compressed(out_dir / 'v2_rl_traversal_traj.npz', **common_meta, **rl_30, **ground_deform)

    for fname, t30 in (
        ('v2_nonrl_adaptive_traversal_traj.npz', nonrl_30),
        ('v2_fixed_traversal_traj.npz', fx_30),
        ('v2_rigid_rl_traversal_traj.npz', rigid_30),
    ):
        if t30 is not None:
            meta_t = dict(common_meta)
            meta_t['x_610'] = t30['x_nodes']
            np.savez_compressed(out_dir / fname, **meta_t, **t30)

    summary = {
        'robot_model': 'integrated_head_v2',
        'ckpt_path': str(ckpt_path),
        'rigid_ckpt_path': str(rigid_ckpt_path) if rigid_ckpt_path is not None else None,
        'terrain_names': list(t_names),
        'duration_s': float(duration_s),
        'n_frames': int(rl_30['t'].shape[0]),
        'fps': int(fps),
        'zone_bounds_x': [round(float(v), 4) for v in zone_bounds],
        'zone_widths_m': {'soil': round(w_soil, 3), 'gravel': round(w_gravel, 3)},
        'transition_times_s': transition_times,
        'rl_traversal_dist_m': round(float(rl_30['x_com'][0] - rl_30['x_com'][-1]), 4),
        'nonrl_adaptive_traversal_dist_m': round(float(nonrl_30['x_com'][0] - nonrl_30['x_com'][-1]), 4),
        'rigid_rl_traversal_dist_m': round(float(rigid_30['x_com'][0] - rigid_30['x_com'][-1]), 4) if rigid_30 is not None else None,
        'fixed_traversal_dist_m': round(float(fx_30['x_com'][0] - fx_30['x_com'][-1]), 4),
        'rl_pure_4terrain': rl_bench,
        'nonrl_adaptive_pure_4terrain': nonrl_bench,
        'rigid_rl_pure_4terrain': rigid_bench,
        'fixed_pure_4terrain': fixed_bench,
        'traversal_zones': zone_stats,
        'ground_fidelity': ground_fidelity,
        'estnet_accuracy': {
            'mae_vx_cm_s': round(mae_vx, 2),
            'mae_drag_coeff': round(mae_drag, 4),
            'mae_slip_pct': round(mae_slip, 2),
        },
        'wall_time_s': round(time.perf_counter() - t0, 1),
    }
    write_json(out_dir / 'v2_rl_adaptation_summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default='runs/v2_rl_multiterrain/best.pt')
    ap.add_argument('--rigid-ckpt', type=str, default='runs/v2_rl_rigid_only/best.pt')
    ap.add_argument('--out-dir', type=str, default='runs/demos/rl_multiterrain')
    ap.add_argument('--duration', type=float, default=32.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()
    rigid_p = Path(args.rigid_ckpt) if args.rigid_ckpt else None
    run_traversal_evaluation(
        ckpt_path=Path(args.ckpt),
        rigid_ckpt_path=rigid_p,
        out_dir=Path(args.out_dir),
        duration_s=float(args.duration),
        fps=int(args.fps),
        device_str=args.device,
    )


if __name__ == '__main__':
    main()
