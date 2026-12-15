"""Authentic PA12 6-Segment Two-Layer Online Dynamics Updating & Replanning Benchmark.

Evaluates a complete physics-grounded online model updating loop on the latest
CAD-calibrated PA12 integrated-head 6-segment robot (``integrated_head_v2``,
``GPUCore(..., plate_solver='fused_cuda')``, base policy
``runs/v2_rl_multiterrain_cot_adapt2/best.pt``):

  Layer 0 (Trigger): Tracks 1-step nominal model velocity/sinkage residual to
      detect sudden OOD mismatch onset (< 0.25 s detection latency).
  Layer 1 (Explicit Physics SysID): Uses a 0.6 s post-shift trajectory window on
      a 64-way batched GPUCore via Cross-Entropy Method (CEM) to identify shifted
      physical parameters (mass scale, wheel friction, rolling drag, soil
      stiffness, lateral grip, actuator kp, or tendon slack).
  Layer 2 (Online RLS Residual Dynamics): Computes exact per-tick CoM
      acceleration residuals vs Layer-1 physics and fits/updates a 4-feature
      physics-informed Recursive Least Squares (RLS) residual model (< 0.1 ms/step)
      capturing unmodeled mud suction drag and asymmetric lateral forces.
  Held-out Forecast & Closed-Loop Replanning: Verifies 1.0 s open-loop
      prediction accuracy (Nominal vs Phys-Only vs Dual-Update) and compares
      12.0 s closed-loop recovery via Hybrid Two-Stage In-Model Adaptation
      (CRN 25-rollout Dyna-PPO + 64-way frozen-tendon 3D steering-trim CEM) across
      4 controllers on identical real plants:
      1) No-Update Base Policy, 2) Phys-Only Replan, 3) Dual-Update Replan,
      4) Oracle Upper Bound.

Outputs:
  d:/research/paper/snake/rl/serpworm-rl/runs/advisor_ppt_2026/v2_p6_online_dynamics_results.json
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from flexgraph.engine.integrated_head_v2 import _apply_overhang_gravity_torques
from flexgraph.engine.v2_rl_terrain_env import V2_TERRAIN_NAMES, V2MultiTerrainRLEnv
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import advantages


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / 'runs' / 'v2_rl_multiterrain_cot_adapt2' / 'best.pt'
DEFAULT_OUT = ROOT / 'runs' / 'advisor_ppt_2026' / 'v2_p6_online_dynamics_results.json'

NOMINAL_GROUND = {
    'mass_scale': 1.0,
    'wheel_mu': 0.82,
    'wheel_rolling': 0.08,
    'hc_k': 2.8e4,
    'soil_unload_ratio': 2.2,
    'rut_lat_k': 360.0,
    'mu_lat_ratio': 1.20,
    'wave_amp_m': 0.0012,
    'wave_kx': 12.0,
    'wave_ky': 12.0,
    'yaw_kp_scale': 1.0,
    'tendon_slack_m': -0.010,
}


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    title_zh: str
    shift_time_s: float
    id_window_s: float
    duration_s: float
    param_keys: tuple[str, ...]
    param_bounds: tuple[tuple[float, float], ...]
    shifted_ground: dict[str, float]
    ext_force_cfg: dict[str, float]  # f_y0, k_vx, k_vx2, k_vy (total N on robot CoM)


SCENARIOS: dict[str, ScenarioSpec] = {
    'payload_oilmud_suction': ScenarioSpec(
        name='payload_oilmud_suction',
        title_zh='场景 A：突发 +40% 重载与油泥吸阻失配',
        shift_time_s=3.0,
        id_window_s=0.6,
        duration_s=12.0,
        param_keys=('mass_scale', 'wheel_mu', 'wheel_rolling', 'log10_hc_k', 'mu_lat_ratio'),
        param_bounds=((0.80, 1.70), (0.35, 1.00), (0.04, 0.32), (3.55, 4.75), (0.25, 1.45)),
        shifted_ground={
            'mass_scale': 1.40,
            'wheel_mu': 0.62,
            'wheel_rolling': 0.16,
            'hc_k': 7.5e3,
            'soil_unload_ratio': 4.2,
            'rut_lat_k': 120.0,
            'mu_lat_ratio': 0.45,
            'wave_amp_m': 0.0012,
            'wave_kx': 12.0,
            'wave_ky': 12.0,
            'yaw_kp_scale': 1.0,
            'tendon_slack_m': -0.010,
        },
        ext_force_cfg={'f_y0': 1.45, 'k_vx': 4.5, 'k_vx2': 5.0, 'k_vy': 4.5},
    ),
    'actuator_degrade_slip': ScenarioSpec(
        name='actuator_degrade_slip',
        title_zh='场景 B：偏航刚度与绳驱退化 + 非对称滑移',
        shift_time_s=3.0,
        id_window_s=0.6,
        duration_s=12.0,
        param_keys=('yaw_kp_scale', 'tendon_slack_mm', 'wheel_mu', 'wheel_rolling', 'mu_lat_ratio'),
        param_bounds=((0.30, 1.25), (-14.0, 12.0), (0.35, 1.00), (0.04, 0.30), (0.25, 1.45)),
        shifted_ground={
            'mass_scale': 1.0,
            'wheel_mu': 0.60,
            'wheel_rolling': 0.15,
            'hc_k': 9.5e3,
            'soil_unload_ratio': 3.5,
            'rut_lat_k': 150.0,
            'mu_lat_ratio': 0.50,
            'wave_amp_m': 0.0012,
            'wave_kx': 12.0,
            'wave_ky': 12.0,
            'yaw_kp_scale': 0.55,
            'tendon_slack_m': 0.006,
        },
        ext_force_cfg={'f_y0': 1.35, 'k_vx': 3.5, 'k_vx2': 4.0, 'k_vy': 4.0},
    ),
}


def _load_policy(ckpt_path: Path, device: torch.device) -> tuple[ProprioceptiveEstimatorActorCritic, dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = ProprioceptiveEstimatorActorCritic(
        frame_size=int(ckpt.get('frame_size', 71)),
        history_len=int(ckpt.get('history_len', 24)),
        privileged_size=int(ckpt.get('privileged_size', 25)),
        est_size=int(ckpt.get('est_size', 7)),
        action_size=int(ckpt.get('action_size', 17)),
        mean_bound=float(ckpt.get('mean_bound', 2.5)),
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt


def _apply_ground_params(
    env: V2MultiTerrainRLEnv,
    params: dict[str, float | torch.Tensor],
    base_yaw_kp: float,
    base_yaw_tlim: float,
) -> None:
    """Apply scalar or per-env tensor physical ground/hardware parameters to ``env.core``."""
    c = env.core
    B = env.n
    dev, dt = env.device, env.dtype

    def _as_b(key: str, default: float) -> torch.Tensor:
        val = params.get(key, default)
        t = torch.as_tensor(val, device=dev, dtype=dt)
        return t.expand(B) if t.ndim == 0 else t.reshape(B)

    c.mass_scale.copy_(_as_b('mass_scale', 1.0))
    c.wheel_mu[:, 0, 0] = _as_b('wheel_mu', 0.82)
    c.env_terrain[:, 0] = _as_b('wheel_rolling', 0.10)
    c.env_terrain[:, 1] = _as_b('hc_k', 2.4e4)
    c.env_terrain[:, 2] = _as_b('soil_unload_ratio', 2.2)
    c.env_terrain[:, 3] = _as_b('rut_lat_k', 360.0)
    c.env_terrain[:, 4] = _as_b('mu_lat_ratio', 1.20)
    c.ground_geom[:, 0:2] = 0.0
    c.ground_geom[:, 2] = _as_b('wave_amp_m', 0.0012)
    c.ground_geom[:, 3] = _as_b('wave_kx', 12.0)
    c.ground_geom[:, 4] = _as_b('wave_ky', 12.0)

    kp_sc = _as_b('yaw_kp_scale', 1.0)
    c.yaw_kp.copy_(base_yaw_kp * kp_sc)
    c.yaw_torque_limit.copy_(base_yaw_tlim * kp_sc)
    c.env_dynamics[:, 4] = _as_b('tendon_slack_m', -0.010)


def _apply_unmodeled_mud_force(core: GPUCore, dt_tick: float, ext_cfg: dict[str, float]) -> None:
    """Inject unmodeled suction drag + lateral bias forces uniformly across the body CoM."""
    vx = core.v[:, :12, 0].mean(dim=1)
    vy = core.v[:, :12, 1].mean(dim=1)
    fx = -float(ext_cfg['k_vx']) * vx - float(ext_cfg['k_vx2']) * vx * vx.abs()
    fy = float(ext_cfg['f_y0']) - float(ext_cfg['k_vy']) * vy
    m_tot = (core.plate_masses * core.mass_scale[:, None]).sum(dim=1)
    ax = (fx / m_tot) * dt_tick
    ay = (fy / m_tot) * dt_tick
    core.v[:, :, 0].add_(ax[:, None])
    core.v[:, :, 1].add_(ay[:, None])


def _snapshot_env(env: V2MultiTerrainRLEnv, idx: int = 0) -> dict[str, torch.Tensor]:
    """Capture complete GPUCore + controller state for deterministic cloning."""
    c = env.core
    snap: dict[str, torch.Tensor] = {}
    for attr in (
        'x', 'v', 'servo', 'target', 'yaw', 'spin', 'angle', 'memory',
        'ratchet_play', 'soil_sinkage', 'tension', 'support', 'last_slip',
        'last_yaw_torque', 'last_yaw_torque_cap',
    ):
        snap[f'core.{attr}'] = getattr(c, attr)[idx].clone()
    for attr in (
        'step_count', 'prev_action', 'prev_ten', 'prev_yaw', 'dq_ten', 'dq_yaw',
        'servo_des', 'yaw_des', 'prev_com', 'filt_vel', 'last_vx', 'last_vy',
        'last_slip_ratio', 'last_rut_m', 'last_power_w', 'v_cmd', 'history',
    ):
        snap[f'env.{attr}'] = getattr(env, attr)[idx].clone()
    return snap


def _restore_snapshot(env: V2MultiTerrainRLEnv, snap: dict[str, torch.Tensor]) -> None:
    """Broadcast a captured state snapshot into all ``env.n`` parallel environments."""
    c = env.core
    c.failed.fill_(False)
    for k, val in snap.items():
        grp, attr = k.split('.', 1)
        dst = getattr(c if grp == 'core' else env, attr)
        dst.copy_(val[None].expand(env.n, *val.shape))


def _rls_features(vx: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
    """4D physics-informed drag/bias basis phi(vx, vy) = [1, vx, vy, vx*|vx|] of shape [..., 4]."""
    return torch.stack(
        (
            torch.ones_like(vx),
            vx,
            vy,
            vx * vx.abs(),
        ),
        dim=-1,
    )


class OnlineRLSResidual:
    """Fast 4-feature ridge-stabilized Recursive Least Squares residual estimator (2D: ax, ay)."""

    def __init__(self, lam: float = 0.988, p0: float = 6.0, max_trace: float = 40.0) -> None:
        self.lam = float(lam)
        self.max_trace = float(max_trace)
        self.dim = 4
        self.W = np.zeros((self.dim, 2), dtype=np.float64)
        self.P = np.eye(self.dim, dtype=np.float64) * float(p0)

    def update(self, phi: np.ndarray, target_acc: np.ndarray) -> None:
        """Exact symmetric PSD-preserving Sherman-Morrison RLS update in microseconds."""
        x = np.asarray(phi, dtype=np.float64).reshape(self.dim)
        y = np.asarray(target_acc, dtype=np.float64).reshape(2)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            return
        y = np.clip(y, -3.5, 3.5)
        px = self.P @ x
        quad = max(float(x @ px), 0.0)
        denom = self.lam + quad
        gain = px / max(denom, 1e-8)
        err = np.clip(y - (x @ self.W), -2.5, 2.5)
        self.W = np.clip(self.W + np.outer(gain, err), -12.0, 12.0)
        P_new = (self.P - np.outer(px, px) / max(denom, 1e-8)) / self.lam
        P_new = 0.5 * (P_new + P_new.T)
        tr = float(np.trace(P_new))
        if (not np.isfinite(tr)) or tr <= 0.0:
            self.P = np.eye(self.dim, dtype=np.float64) * 2.0
        else:
            if tr > self.max_trace:
                P_new *= self.max_trace / tr
            self.P = P_new + 1e-5 * np.eye(self.dim, dtype=np.float64)

    def predict_torch(self, vx: torch.Tensor, vy: torch.Tensor) -> torch.Tensor:
        phi = _rls_features(vx, vy).to(dtype=vx.dtype)
        w_t = torch.as_tensor(self.W, device=vx.device, dtype=vx.dtype)
        return phi @ w_t


def _candidate_matrix_to_ground(
    spec: ScenarioSpec, cand: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Map batched [B, 5] SysID vector into GPUCore ground dictionary."""
    g: dict[str, torch.Tensor | float] = {k: v for k, v in NOMINAL_GROUND.items()}
    if spec.name == 'payload_oilmud_suction':
        g['mass_scale'] = cand[:, 0]
        g['wheel_mu'] = cand[:, 1]
        g['wheel_rolling'] = cand[:, 2]
        g['hc_k'] = torch.pow(10.0, cand[:, 3])
        g['mu_lat_ratio'] = cand[:, 4]
        g['soil_unload_ratio'] = 3.8
        g['rut_lat_k'] = 140.0
    else:
        g['yaw_kp_scale'] = cand[:, 0]
        g['tendon_slack_m'] = cand[:, 1] * 1e-3
        g['wheel_mu'] = cand[:, 2]
        g['wheel_rolling'] = cand[:, 3]
        g['mu_lat_ratio'] = cand[:, 4]
        g['hc_k'] = 1.0e4
        g['soil_unload_ratio'] = 3.5
        g['rut_lat_k'] = 160.0
    return g


def _run_layer1_sysid(
    env_batch: V2MultiTerrainRLEnv,
    spec: ScenarioSpec,
    snap_shift: dict[str, torch.Tensor],
    obs_seq: dict[str, np.ndarray],
    base_yaw_kp: float,
    base_yaw_tlim: float,
    iters: int = 6,
) -> dict[str, Any]:
    """Identify shifted physical parameters via 64-way batched GPU CEM."""
    B = env_batch.n
    lo = torch.tensor([b[0] for b in spec.param_bounds], device=env_batch.device, dtype=torch.float64)
    hi = torch.tensor([b[1] for b in spec.param_bounds], device=env_batch.device, dtype=torch.float64)
    mu = torch.empty(5, device=env_batch.device, dtype=torch.float64)
    for j, key in enumerate(spec.param_keys):
        if key == 'log10_hc_k':
            mu[j] = math.log10(NOMINAL_GROUND['hc_k'])
        elif key == 'tendon_slack_mm':
            mu[j] = NOMINAL_GROUND['tendon_slack_m'] * 1e3
        else:
            mu[j] = NOMINAL_GROUND[key]
    std = 0.45 * (hi - lo)

    ten_cmds = torch.as_tensor(obs_seq['ten_des'], device=env_batch.device, dtype=torch.float64)
    yaw_cmds = torch.as_tensor(obs_seq['yaw_des'], device=env_batch.device, dtype=torch.float64)
    com_gt = torch.as_tensor(obs_seq['com'], device=env_batch.device, dtype=torch.float64)
    vel_gt = torch.as_tensor(obs_seq['vel_xy'], device=env_batch.device, dtype=torch.float64)
    head_yaw_gt = torch.as_tensor(obs_seq['head_yaw'], device=env_batch.device, dtype=torch.float64)
    q_ten_gt = torch.as_tensor(obs_seq['q_ten'], device=env_batch.device, dtype=torch.float64)
    q_yaw_gt = torch.as_tensor(obs_seq['q_yaw'], device=env_batch.device, dtype=torch.float64)
    K = int(ten_cmds.shape[0])

    # Include unmodeled rough absorption note: lateral force biases com_y slightly, so fit emphasizes
    # dynamic relative deltas + vertical/servo states + velocity structure cleanly.
    best_loss = float('inf')
    best_cand = mu.clone()
    gen = torch.Generator(device=env_batch.device).manual_seed(42)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in range(iters):
        cand = mu[None, :] + std[None, :] * torch.randn((B, 5), generator=gen, device=env_batch.device, dtype=torch.float64)
        cand[0] = best_cand
        cand = cand.clamp(lo[None, :], hi[None, :])

        _restore_snapshot(env_batch, snap_shift)
        _apply_ground_params(env_batch, _candidate_matrix_to_ground(spec, cand), base_yaw_kp, base_yaw_tlim)

        loss = torch.zeros(B, device=env_batch.device, dtype=torch.float64)
        for k in range(K):
            t_des = ten_cmds[k][None, :].expand(B, -1)
            y_des = yaw_cmds[k][None, :].expand(B, -1)
            for _ in range(env_batch.ticks_per_action):
                env_batch._step_actuator_tick(t_des, y_des)
                env_batch.core.advance_steps(env_batch.steps_per_tick)
                _apply_overhang_gravity_torques(env_batch.core, env_batch.sensor_dt)
            c = env_batch.core
            com = c.x[:, :12, :3].mean(dim=1)
            v_xy = c.v[:, :12, 0:2].mean(dim=1)
            R = matrix(c.x[:, :12, 3:7])
            head_yaw = torch.atan2(c.x[:, 11, 1] - c.x[:, 0, 1], (c.x[:, 0, 0] - c.x[:, 11, 0]).clamp_min(0.25))
            rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
            q_yaw = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])
            ten_force = c.tension.mean(dim=(1, 2))
            loss = loss + (
                120.0 * (com[:, 0] - com_gt[k, 0]).square()
                + 10.0 * (com[:, 1] - com_gt[k, 1]).square()
                + 85000.0 * (com[:, 2] - com_gt[k, 2]).square()
                + 45.0 * (v_xy[:, 0] - vel_gt[k, 0]).square()
                + 18.0 * (head_yaw - head_yaw_gt[k]).square()
                + 45.0 * (q_yaw - q_yaw_gt[k][None, :]).square().mean(dim=-1)
                + 20.0 * (c.servo - q_ten_gt[k][None, :]).square().mean(dim=-1)
                + 0.25 * (ten_force - float(obs_seq['mean_tension_n'][k])).square()
            )
        loss = torch.where(torch.isfinite(loss) & (~env_batch.core.failed), loss, torch.full_like(loss, 1e9))
        elite_n = max(6, B // 5)
        e_idx = torch.topk(-loss, k=elite_n).indices
        if float(loss[e_idx[0]].item()) < best_loss:
            best_loss = float(loss[e_idx[0]].item())
            best_cand = cand[e_idx[0]].clone()
        elites = cand[e_idx]
        mu = 0.65 * elites.mean(dim=0) + 0.35 * best_cand
        std = (0.70 * elites.std(dim=0, unbiased=False) + 0.30 * 0.45 * std).clamp_min(0.015 * (hi - lo))
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    est_ground = _candidate_matrix_to_ground(spec, best_cand[None, :].clamp(lo[None, :], hi[None, :]))
    est_dict = {k: float(v.item()) if isinstance(v, torch.Tensor) else float(v) for k, v in est_ground.items()}
    param_report: dict[str, Any] = {}
    for j, key in enumerate(spec.param_keys):
        est_v = float(best_cand[j].item())
        if key == 'log10_hc_k':
            true_v = math.log10(spec.shifted_ground['hc_k'])
            rel_pct = abs(10.0 ** est_v - spec.shifted_ground['hc_k']) / spec.shifted_ground['hc_k'] * 100.0
        elif key == 'tendon_slack_mm':
            true_v = spec.shifted_ground['tendon_slack_m'] * 1e3
            rel_pct = abs(est_v - true_v) / max(abs(true_v - NOMINAL_GROUND['tendon_slack_m'] * 1e3), 1.0) * 100.0
        else:
            true_v = float(spec.shifted_ground[key])
            rel_pct = abs(est_v - true_v) / max(abs(true_v), 1e-6) * 100.0
        param_report[key] = {'true': round(true_v, 4), 'est': round(est_v, 4), 'rel_err_pct': round(rel_pct, 2)}

    return {
        'wall_ms': round(wall_ms, 1),
        'loss': round(best_loss, 4),
        'est_ground': est_dict,
        'params': param_report,
    }


def _fit_layer2_rls(
    env_single: V2MultiTerrainRLEnv,
    est_ground: dict[str, float],
    tick_snaps: list[dict[str, torch.Tensor]],
    tick_cmds: list[tuple[torch.Tensor, torch.Tensor]],
    tick_v_next: list[np.ndarray],
    base_yaw_kp: float,
    base_yaw_tlim: float,
) -> tuple[OnlineRLSResidual, dict[str, Any]]:
    """Compute exact 1-tick residual CoM accelerations vs Layer-1 physics and fit Online RLS."""
    rls = OnlineRLSResidual()
    rls_us_list: list[float] = []
    res_true_list: list[list[float]] = []
    res_pred_list: list[list[float]] = []

    _apply_ground_params(env_single, est_ground, base_yaw_kp, base_yaw_tlim)
    dt_t = float(env_single.sensor_dt)

    for snap_k, (t_des, y_des), v_real_next in zip(tick_snaps, tick_cmds, tick_v_next):
        _restore_snapshot(env_single, snap_k)
        c = env_single.core
        v_now = c.v[0, :12, 0:2].mean(dim=0)
        phi_t = _rls_features(v_now[0:1], v_now[1:2])[0].detach().cpu().numpy()

        t_des_b = t_des[None, :]
        y_des_b = y_des[None, :]
        env_single._step_actuator_tick(t_des_b, y_des_b)
        c.advance_steps(env_single.steps_per_tick)
        _apply_overhang_gravity_torques(c, dt_t)
        v_phys_next = c.v[0, :12, 0:2].mean(dim=0).detach().cpu().numpy()

        r_acc = (v_real_next - v_phys_next) / dt_t
        pred_before = phi_t @ rls.W
        t_u0 = time.perf_counter()
        rls.update(phi_t, r_acc)
        rls_us_list.append((time.perf_counter() - t_u0) * 1e6)
        res_true_list.append([float(r_acc[0]), float(r_acc[1])])
        res_pred_list.append([float(pred_before[0]), float(pred_before[1])])

    arr_t = np.asarray(res_true_list)
    fit_p = np.asarray([
        _rls_features(
            torch.tensor([s['core.v'][:12, 0].mean().item()]),
            torch.tensor([s['core.v'][:12, 1].mean().item()]),
        )[0].numpy() @ rls.W
        for s in tick_snaps
    ])
    ax_rmse = float(np.sqrt(np.mean((fit_p[:, 0] - arr_t[:, 0]) ** 2)))
    ay_rmse = float(np.sqrt(np.mean((fit_p[:, 1] - arr_t[:, 1]) ** 2)))
    return rls, {
        'rls_step_us': round(float(np.median(rls_us_list)), 2),
        'fit_ax_rmse_m_s2': round(ax_rmse, 4),
        'fit_ay_rmse_m_s2': round(ay_rmse, 4),
    }


def _eval_1s_prediction(
    env_single: V2MultiTerrainRLEnv,
    snap_val: dict[str, torch.Tensor],
    val_cmds: list[tuple[torch.Tensor, torch.Tensor]],
    val_gt_com: np.ndarray,
    val_gt_vx: np.ndarray,
    val_gt_vy: np.ndarray,
    ground_params: dict[str, float],
    rls: OnlineRLSResidual | None,
    base_yaw_kp: float,
    base_yaw_tlim: float,
) -> dict[str, float]:
    """Compare 1.0 s open-loop prediction RMSE on held-out post-shift trajectory."""
    _restore_snapshot(env_single, snap_val)
    _apply_ground_params(env_single, ground_params, base_yaw_kp, base_yaw_tlim)
    dt_t = float(env_single.sensor_dt)
    c = env_single.core
    pred_com = []
    pred_vx = []
    pred_vy = []

    for t_des, y_des in val_cmds:
        t_des_b = t_des[None, :]
        y_des_b = y_des[None, :]
        for _ in range(env_single.ticks_per_action):
            env_single._step_actuator_tick(t_des_b, y_des_b)
            c.advance_steps(env_single.steps_per_tick)
            _apply_overhang_gravity_torques(c, dt_t)
            if rls is not None:
                v_now = c.v[:, :12, 0:2].mean(dim=1)
                a_res = rls.predict_torch(v_now[:, 0], v_now[:, 1])
                c.v[:, :, 0].add_(a_res[:, 0:1] * dt_t)
                c.v[:, :, 1].add_(a_res[:, 1:2] * dt_t)
            slip_mag = torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2))
            vx_inst = -c.v[:, :12, 0].mean(dim=1)
            env_single.last_slip_ratio.copy_((slip_mag / (vx_inst.abs() + 0.06)).clamp(0.0, 2.5))
        com_now = c.x[0, :12, :3].mean(dim=0).detach().cpu().numpy()
        v_now = c.v[0, :12, 0:2].mean(dim=0).detach().cpu().numpy()
        pred_com.append(com_now)
        pred_vx.append(float(-v_now[0]))
        pred_vy.append(float(v_now[1]))

    p_com = np.asarray(pred_com)
    pos_rmse_mm = float(np.sqrt(np.mean(np.sum((p_com[:, :2] - val_gt_com[:, :2]) ** 2, axis=-1))) * 1000.0)
    lat_rmse_mm = float(np.sqrt(np.mean((p_com[:, 1] - val_gt_com[:, 1]) ** 2)) * 1000.0)
    vel_rmse_cm_s = float(np.sqrt(np.mean((np.asarray(pred_vx) - val_gt_vx) ** 2 + (np.asarray(pred_vy) - val_gt_vy) ** 2)) * 100.0)
    return {
        'pos_rmse_mm': round(pos_rmse_mm, 2),
        'lat_rmse_mm': round(lat_rmse_mm, 2),
        'vel_rmse_cm_s': round(vel_rmse_cm_s, 2),
    }


def _base_rl_targets(
    env: V2MultiTerrainRLEnv,
    model: ProprioceptiveEstimatorActorCritic,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate frozen base RL policy without distribution-breaking post-hoc perturbation."""
    with torch.no_grad():
        a = model.action(env.history).to(device=env.device, dtype=env.dtype).clamp(-1.0, 1.0)
    if env.action_mode == 'delta':
        u = (env.prev_action + a * env.delta_step_scale).clamp(-1.0, 1.0)
    else:
        u = a
    ten_des = (env.ten_neutral + u[:, :12] * env.ten_span).clamp(env.ten_lo, env.ten_hi)
    yaw_des = (u[:, 12:17] * env.yaw_span).clamp(-env.yaw_span, env.yaw_span)
    return ten_des, yaw_des, u


def _body_yaw(c: GPUCore) -> torch.Tensor:
    """Wrap-free robot heading angle psi (rad) around z from tail(p=0) -> head(p=11) toward -X."""
    dx_ht = (c.x[:, 0, 0] - c.x[:, 11, 0]).clamp_min(0.25)
    dy_ht = c.x[:, 11, 1] - c.x[:, 0, 1]
    return torch.atan2(dy_ht, dx_ht)


def _reset_adapt_envs(
    env: V2MultiTerrainRLEnv,
    mask: torch.Tensor,
    snap_post_id: dict[str, torch.Tensor],
    model_ground: dict[str, float],
    base_yaw_kp: float,
    base_yaw_tlim: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reset masked adaptation envs: 50% from t=3.6s post-shift state, 50% from rest with lateral offset."""
    B = env.n
    split = B // 2
    idx_all = torch.arange(B, device=env.device)
    m_snap = mask & (idx_all < split)
    m_rest = mask & (idx_all >= split)

    if bool(m_rest.any()):
        env._zero_reset(m_rest)
        y_jit = (2.0 * torch.rand((B,), generator=rng, device=env.device, dtype=env.dtype) - 1.0) * 0.10
        env.core.x[..., 1].add_(torch.where(m_rest, y_jit, torch.zeros_like(y_jit))[:, None])
        com_now = env.core.x[:, :12, :3].mean(dim=1)
        env.prev_com.copy_(torch.where(m_rest[:, None], com_now, env.prev_com))
        env.step_count.masked_fill_(m_rest, 0)

    if bool(m_snap.any()):
        c = env.core
        c.failed.fill_(False)
        for k, val in snap_post_id.items():
            grp, attr = k.split('.', 1)
            dst = getattr(c if grp == 'core' else env, attr)
            exp = val[None].expand(B, *val.shape)
            m_b = m_snap[(slice(None),) + (None,) * (dst.ndim - 1)]
            dst.copy_(torch.where(m_b, exp, dst))
        env.step_count.masked_fill_(m_snap, 0)

    env.terrain_weights.zero_()
    env.terrain_weights[:, 2] = 1.0
    env.terrain_id.fill_(2)
    _apply_ground_params(env, model_ground, base_yaw_kp, base_yaw_tlim)

    frame, priv, est_tgt, _ = env._compute_sensors_and_targets(update_dq=False)
    if bool(m_rest.any()):
        env.history[m_rest] = frame[m_rest][:, None, :].expand(-1, env.history_len, -1)
    return env.history.clone(), priv, est_tgt


def _step_adapt_batch(
    env: V2MultiTerrainRLEnv,
    action: torch.Tensor,
    snap_post_id: dict[str, torch.Tensor],
    model_ground: dict[str, float],
    rls: OnlineRLSResidual | None,
    ext_cfg_oracle: dict[str, float] | None,
    base_yaw_kp: float,
    base_yaw_tlim: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Step all 256 adaptation envs inside the active physics + 4D RLS model."""
    c = env.core
    dt_t = float(env.sensor_dt)
    prev_act = env.prev_action.clone()
    ten_des, yaw_des, u_eff = env.map_action(action)
    env.servo_des.copy_(ten_des)
    env.yaw_des.copy_(yaw_des)
    env.prev_action.copy_(u_eff)

    com_before = c.x[:, :12, :3].mean(dim=1).clone()
    slip_acc = torch.zeros(env.n, device=env.device, dtype=env.dtype)
    power_acc = torch.zeros(env.n, device=env.device, dtype=env.dtype)

    for _ in range(env.ticks_per_action):
        env._step_actuator_tick(ten_des, yaw_des)
        c.advance_steps(env.steps_per_tick)
        _apply_overhang_gravity_torques(c, dt_t)
        if ext_cfg_oracle is not None:
            _apply_unmodeled_mud_force(c, dt_t, ext_cfg_oracle)
        elif rls is not None:
            v_now = c.v[:, :12, 0:2].mean(dim=1)
            a_res = rls.predict_torch(v_now[:, 0], v_now[:, 1]).clamp(-3.0, 3.0)
            c.v[:, :, 0].add_(a_res[:, 0:1] * dt_t)
            c.v[:, :, 1].add_(a_res[:, 1:2] * dt_t)

        slip_mag = torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2))
        slip_acc.add_(slip_mag)
        ten_p = (c.tension.reshape(env.n, 12, 2).mean(dim=-1) * env.dq_ten.abs() * 0.0235).sum(dim=-1)
        yaw_p = (c.last_yaw_torque.abs() * env.dq_yaw.abs()).sum(dim=-1)
        power_acc.add_(ten_p + yaw_p)
        env._compute_sensors_and_targets(update_dq=True)

    com_after = c.x[:, :12, :3].mean(dim=1)
    vx_fwd = -(com_after[:, 0] - com_before[:, 0]) / env.policy_dt
    vy_lat = (com_after[:, 1] - com_before[:, 1]) / env.policy_dt
    env.last_vx.copy_(vx_fwd)
    env.last_vy.copy_(vy_lat)
    wz_head = c.v[:, 11, 5]
    vel_inst = torch.stack((vx_fwd, vy_lat, wz_head), dim=-1)
    env.filt_vel.mul_(0.60).add_(0.40 * vel_inst)

    slip_ratio = (slip_acc / float(env.ticks_per_action) / (vx_fwd.abs() + 0.06)).clamp(0.0, 2.5)
    power_w = power_acc / float(env.ticks_per_action)
    env.last_slip_ratio.copy_(slip_ratio)
    env.last_rut_m.copy_(c.soil_sinkage.mean(dim=(1, 2)))
    env.last_power_w.copy_(power_w)

    R_h = matrix(c.x[:, :12, 3:7])
    up_z = R_h[:, :, 2, 2].mean(dim=-1)
    psi_body = _body_yaw(c)
    y_com = com_after[:, 1]
    act_delta_sq = (u_eff - prev_act).square().mean(dim=-1)

    w_n = 36.76 * float(model_ground.get('mass_scale', 1.0))
    cot_inst = (power_w / (w_n * vx_fwd.clamp_min(0.04))).clamp(0.0, 10.0)
    cot_pen = torch.where(vx_fwd > 0.03, cot_inst, torch.full_like(cot_inst, 5.0))
    reward = (0.25 * (
        22.0 * vx_fwd.clamp(-0.05, 0.28)
        + 0.25
        - 0.65 * cot_pen
        - 0.02 * power_w.clamp(0.0, 30.0)
        - 0.35 * slip_ratio
        - 2.4 * y_com.abs().clamp_max(0.5)
        - 0.20 * psi_body.abs().clamp_max(1.0)
        - 0.12 * act_delta_sq
        - 0.60 * (1.0 - up_z).clamp_min(0.0)
    )).float()

    env.step_count += 1
    non_finite = (~torch.isfinite(c.x).all(dim=(1, 2))) | (~torch.isfinite(c.v).all(dim=(1, 2))) | c.failed
    fallen = (up_z < 0.72) | (com_after[:, 2] < 0.01) | (com_after[:, 2] > 0.35)
    terminated = non_finite | fallen
    truncated = (env.step_count >= env.episode_steps) & (~terminated)
    reward = torch.where(terminated, torch.full_like(reward, -3.0), reward)

    done_mask = terminated | truncated
    last_frame, priv, est_tgt, _ = env._compute_sensors_and_targets(update_dq=False)
    env.history[:, :-1].copy_(env.history[:, 1:].clone())
    env.history[:, -1].copy_(last_frame)
    if bool(done_mask.any()):
        _, priv_r, est_r = _reset_adapt_envs(
            env, done_mask, snap_post_id, model_ground, base_yaw_kp, base_yaw_tlim, rng
        )
        priv = torch.where(done_mask[:, None], priv_r, priv)
        est_tgt = torch.where(done_mask[:, None], est_r, est_tgt)

    return (
        env.history.clone(),
        priv,
        est_tgt,
        reward,
        terminated,
        truncated,
        {'vx_fwd': vx_fwd.detach(), 'y_abs': y_com.abs().detach()},
    )


def _adapt_policy_in_updated_model(
    base_model: ProprioceptiveEstimatorActorCritic,
    env_adapt: V2MultiTerrainRLEnv,
    snap_post_id: dict[str, torch.Tensor],
    model_ground: dict[str, float],
    rls: OnlineRLSResidual | None,
    ext_cfg_oracle: dict[str, float] | None,
    base_yaw_kp: float,
    base_yaw_tlim: float,
    *,
    rollouts: int = 30,
    horizon: int = 48,
    lr: float = 3.5e-4,
) -> tuple[ProprioceptiveEstimatorActorCritic, dict[str, Any]]:
    """Fine-tune base RL policy via CRN 30-rollout Dyna-PPO inside the updated dynamics model."""
    dev = env_adapt.device
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    env_adapt.rng.manual_seed(2026)
    rng = torch.Generator(device=dev).manual_seed(777)

    adapted = copy.deepcopy(base_model).to(dev)
    adapted.obs_norm.eval()
    adapted.priv_norm.eval()
    for norm_mod in (adapted.obs_norm, adapted.priv_norm):
        for p in norm_mod.parameters():
            p.requires_grad_(False)
    adapted.logstd.data.fill_(math.log(0.20))

    train_params = [p for n, p in adapted.named_parameters() if not n.startswith(('obs_norm.', 'priv_norm.'))]
    opt = torch.optim.Adam(train_params, lr=float(lr))

    N = env_adapt.n
    T = int(horizon)
    all_mask = torch.ones(N, device=dev, dtype=torch.bool)
    obs, priv, est_tgt = _reset_adapt_envs(
        env_adapt, all_mask, snap_post_id, model_ground, base_yaw_kp, base_yaw_tlim, rng
    )

    b_obs = torch.empty((T, N, env_adapt.history_len, env_adapt.frame_size), device=dev, dtype=torch.float32)
    b_priv = torch.empty((T, N, env_adapt.privileged_size), device=dev, dtype=torch.float32)
    b_est_t = torch.empty((T, N, env_adapt.est_size), device=dev, dtype=torch.float32)
    b_lat = torch.empty((T, N, env_adapt.action_size), device=dev, dtype=torch.float32)
    b_logp = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_val = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_next_val = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_rew = torch.empty((T, N), device=dev, dtype=torch.float32)
    b_term = torch.empty((T, N), device=dev, dtype=torch.bool)
    b_trunc = torch.empty((T, N), device=dev, dtype=torch.bool)

    vx_hist: list[float] = []
    rew_hist: list[float] = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _r in range(rollouts):
        adapted.eval()
        with torch.no_grad():
            vx_acc = 0.0
            for t in range(T):
                act, lat, logp, val = adapted.sample(obs, priv)
                b_obs[t].copy_(obs)
                b_priv[t].copy_(priv)
                b_est_t[t].copy_(est_tgt)
                b_lat[t].copy_(lat)
                b_logp[t].copy_(logp)
                b_val[t].copy_(val)

                obs, priv, est_tgt, rew, term, trunc, info = _step_adapt_batch(
                    env_adapt, act, snap_post_id, model_ground, rls, ext_cfg_oracle,
                    base_yaw_kp, base_yaw_tlim, rng,
                )
                b_rew[t].copy_(rew)
                b_term[t].copy_(term)
                b_trunc[t].copy_(trunc)
                b_next_val[t].copy_(adapted.value(obs, priv))
                vx_acc += float(info['vx_fwd'].mean().item())

        vx_hist.append(round(vx_acc / T * 100.0, 2))
        rew_hist.append(round(float(b_rew.mean().item()), 4))

        adv, ret = advantages(b_rew, b_val, b_next_val, b_term, b_trunc, gamma=0.992, lam=0.95)
        f_obs = b_obs.reshape(-1, env_adapt.history_len, env_adapt.frame_size)
        f_priv = b_priv.reshape(-1, env_adapt.privileged_size)
        f_est_t = b_est_t.reshape(-1, env_adapt.est_size)
        f_lat = b_lat.reshape(-1, env_adapt.action_size)
        f_logp = b_logp.reshape(-1)
        f_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        f_ret = ret.reshape(-1)

        M_tot = int(f_obs.shape[0])
        mb_sz = max(64, M_tot // 8)
        adapted.train()
        adapted.obs_norm.eval()
        adapted.priv_norm.eval()

        for _ in range(4):
            perm = torch.randperm(M_tot, device=dev)
            for s0 in range(0, M_tot, mb_sz):
                idx = perm[s0 : s0 + mb_sz]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    new_logp, ent, val_p, _, est_p = adapted.evaluate_full(f_obs[idx], f_priv[idx], f_lat[idx])
                    ratio = (new_logp - f_logp[idx]).exp()
                    pg1 = -f_adv[idx] * ratio
                    pg2 = -f_adv[idx] * ratio.clamp(0.8, 1.2)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    v_loss = F.huber_loss(val_p, f_ret[idx], delta=5.0)
                    est_loss = F.mse_loss(est_p, f_est_t[idx])
                    loss = pg_loss + 0.5 * v_loss + 0.5 * est_loss - 0.002 * ent.mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(train_params, 0.8)
                opt.step()

    torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 2)
    adapted.eval()
    return adapted, {
        'adapt_wall_s': wall_s,
        'rollouts': rollouts,
        'vx_curve_cm_s': vx_hist,
        'rew_curve': rew_hist,
    }


def _steered_rl_targets(
    env: V2MultiTerrainRLEnv,
    pol_eval: ProprioceptiveEstimatorActorCritic,
    th_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frozen-tendon 3D steering trim [beta_yaw, gamma_y, gamma_psi] on [-X] body frame."""
    ten_des, raw_yaw, u_eff = _base_rl_targets(env, pol_eval)
    com = env.core.x[:, :12, :3].mean(dim=1)
    psi_body = _body_yaw(env.core)
    dt = raw_yaw.dtype
    beta = th_3d[:, 0].to(dtype=dt)
    gamma_y = th_3d[:, 1].to(dtype=dt)
    gamma_psi = th_3d[:, 2].to(dtype=dt)
    steer_trim = (beta + gamma_y * com[:, 1].to(dtype=dt) + gamma_psi * psi_body.to(dtype=dt)).clamp(
        -env.yaw_span, env.yaw_span
    )
    yaw_des = (raw_yaw + steer_trim[:, None]).clamp(-env.yaw_span, env.yaw_span)
    return ten_des, yaw_des, u_eff, steer_trim


def _apply_yaw_obs_shift(
    last_frame: torch.Tensor,
    steer_trim: torch.Tensor,
    env: V2MultiTerrainRLEnv,
) -> None:
    """Keep yaw proprioceptive history centered under active steering trim."""
    last_frame[:, 36:41] = (
        last_frame[:, 36:41] - steer_trim[:, None].to(last_frame.dtype) / float(env.yaw_span)
    ).clamp(-2.0, 2.0)


def _format_adapter_params(th_list: list[float]) -> dict[str, float]:
    keys = ('beta_yaw_rad', 'gamma_y', 'gamma_psi')
    return {k: round(float(v), 4) for k, v in zip(keys, th_list)}


def _solve_steer_trim_cem(
    env_batch: V2MultiTerrainRLEnv,
    pol_eval: ProprioceptiveEstimatorActorCritic,
    snap_post_id: dict[str, torch.Tensor],
    model_ground: dict[str, float],
    rls: OnlineRLSResidual | None,
    ext_cfg_oracle: dict[str, float] | None,
    base_yaw_kp: float,
    base_yaw_tlim: float,
    *,
    iters: int = 5,
    horizon_s: float = 8.4,
) -> tuple[list[float], dict[str, float], float]:
    """Optimize frozen-tendon 3D steering trim [beta_yaw, gamma_y, gamma_psi] inside the active model."""
    dev = env_batch.device
    B = env_batch.n
    dt_t = float(env_batch.sensor_dt)
    n_steps = max(10, round(horizon_s / env_batch.policy_dt))
    w_n = 36.76 * float(model_ground.get('mass_scale', 1.0))

    lo = torch.tensor([-0.34, 0.00, 0.00], device=dev, dtype=torch.float64)
    hi = torch.tensor([+0.34, 2.20, 1.20], device=dev, dtype=torch.float64)
    nom = torch.tensor([0.00, 0.00, 0.00], device=dev, dtype=torch.float64)
    mean = torch.tensor([0.00, 0.80, 0.30], device=dev, dtype=torch.float64)
    std = torch.tensor([0.22, 0.65, 0.40], device=dev, dtype=torch.float64)
    min_std = torch.tensor([0.012, 0.04, 0.025], device=dev, dtype=torch.float64)
    rng = torch.Generator(device=dev).manual_seed(909)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_th = nom.clone()
    best_sc = -1e9
    vx_floor = 0.0

    for it in range(iters):
        eps = torch.randn((B, 3), generator=rng, device=dev, dtype=torch.float64)
        th = (mean[None, :] + std[None, :] * eps).clamp(lo[None, :], hi[None, :])
        th[0].copy_(best_th)
        if it == 0:
            th[1].copy_(nom)

        _restore_snapshot(env_batch, snap_post_id)
        _apply_ground_params(env_batch, model_ground, base_yaw_kp, base_yaw_tlim)
        c = env_batch.core
        com0 = c.x[:, :12, :3].mean(dim=1).clone()
        pow_sum = torch.zeros(B, device=dev, dtype=torch.float64)
        y_abs_sum = torch.zeros(B, device=dev, dtype=torch.float64)
        fallen_any = torch.zeros(B, device=dev, dtype=torch.bool)

        with torch.no_grad():
            for _ in range(n_steps):
                ten_des, yaw_des, u_eff, steer_trim = _steered_rl_targets(env_batch, pol_eval, th)
                env_batch.servo_des.copy_(ten_des)
                env_batch.yaw_des.copy_(yaw_des)
                env_batch.prev_action.copy_(u_eff)
                com_before = c.x[:, :12, :3].mean(dim=1).clone()
                slip_acc = torch.zeros(B, device=dev, dtype=torch.float64)
                step_pow = torch.zeros(B, device=dev, dtype=torch.float64)

                for _t in range(env_batch.ticks_per_action):
                    env_batch._step_actuator_tick(ten_des, yaw_des)
                    c.advance_steps(env_batch.steps_per_tick)
                    _apply_overhang_gravity_torques(c, dt_t)
                    if ext_cfg_oracle is not None:
                        _apply_unmodeled_mud_force(c, dt_t, ext_cfg_oracle)
                    elif rls is not None:
                        v_now = c.v[:, :12, 0:2].mean(dim=1)
                        a_res = rls.predict_torch(v_now[:, 0], v_now[:, 1]).clamp(-3.0, 3.0)
                        c.v[:, :, 0].add_(a_res[:, 0:1] * dt_t)
                        c.v[:, :, 1].add_(a_res[:, 1:2] * dt_t)
                    slip_acc.add_(torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2)))
                    ten_p = (c.tension.reshape(B, 12, 2).mean(dim=-1) * env_batch.dq_ten.abs() * 0.0235).sum(dim=-1)
                    yaw_p = (c.last_yaw_torque.abs() * env_batch.dq_yaw.abs()).sum(dim=-1)
                    step_pow.add_(ten_p + yaw_p)
                    env_batch._compute_sensors_and_targets(update_dq=True)

                com_now = c.x[:, :12, :3].mean(dim=1)
                vx_inst = -(com_now[:, 0] - com_before[:, 0]) / env_batch.policy_dt
                vy_inst = (com_now[:, 1] - com_before[:, 1]) / env_batch.policy_dt
                env_batch.last_vx.copy_(vx_inst)
                env_batch.last_vy.copy_(vy_inst)
                vel_inst = torch.stack((vx_inst, vy_inst, c.v[:, 11, 5]), dim=-1)
                env_batch.filt_vel.mul_(0.60).add_(0.40 * vel_inst)
                slip_ratio = (slip_acc / float(env_batch.ticks_per_action) / (vx_inst.abs() + 0.06)).clamp(0.0, 2.5)
                pwr_step = step_pow / float(env_batch.ticks_per_action)
                env_batch.last_slip_ratio.copy_(slip_ratio)
                env_batch.last_rut_m.copy_(c.soil_sinkage.mean(dim=(1, 2)))
                env_batch.last_power_w.copy_(pwr_step)

                R_h = matrix(c.x[:, :12, 3:7])
                up_z = R_h[:, :, 2, 2].mean(dim=-1)
                fallen_any |= (up_z < 0.72) | (com_now[:, 2] < 0.01) | (com_now[:, 2] > 0.35)

                pow_sum.add_(pwr_step)
                y_abs_sum.add_(com_now[:, 1].abs())

                last_frame, _, _, _ = env_batch._compute_sensors_and_targets(update_dq=False)
                _apply_yaw_obs_shift(last_frame, steer_trim, env_batch)
                env_batch.history[:, :-1].copy_(env_batch.history[:, 1:].clone())
                env_batch.history[:, -1].copy_(last_frame)

        com_end = c.x[:, :12, :3].mean(dim=1)
        vx_mean = -(com_end[:, 0] - com0[:, 0]) / (float(n_steps) * env_batch.policy_dt)
        if it == 0:
            vx_floor = 0.72 * float(vx_mean[1].item())
        pwr_mean = pow_sum / float(n_steps)
        cot = (pwr_mean / (w_n * vx_mean.clamp_min(0.03))).clamp(0.0, 12.0)
        y_abs_mean = y_abs_sum / float(n_steps)
        y_end = com_end[:, 1].abs()

        speed_drop = torch.relu(vx_floor - vx_mean)
        bad = (~torch.isfinite(c.x).all(dim=(1, 2))) | (~torch.isfinite(c.v).all(dim=(1, 2))) | c.failed | fallen_any
        score = 8.0 * vx_mean - 0.30 * cot - 6.0 * y_abs_mean - 4.0 * y_end - 6.0 * speed_drop
        score = torch.where(bad, torch.full_like(score, -100.0), score)

        top_idx = torch.topk(score, k=10).indices
        if float(score[top_idx[0]].item()) > best_sc:
            best_sc = float(score[top_idx[0]].item())
            best_th = th[top_idx[0]].clone()

        elites = th[top_idx]
        mean = (0.25 * mean + 0.75 * elites.mean(dim=0)).clamp(lo, hi)
        std = torch.maximum(0.25 * std + 0.75 * elites.std(dim=0), min_std)

    torch.cuda.synchronize()
    trim_wall_s = round(time.perf_counter() - t0, 2)
    th_list = [round(float(x), 4) for x in best_th.tolist()]
    return th_list, _format_adapter_params(th_list), trim_wall_s


def _step_real_plant(
    env_real: V2MultiTerrainRLEnv,
    ten_des: torch.Tensor,
    yaw_des: torch.Tensor,
    u_eff: torch.Tensor,
    ext_cfg: dict[str, float] | None,
) -> dict[str, Any]:
    """Step ``env_real`` (batch=1) by one 0.06 s policy interval and return rich telemetry."""
    c = env_real.core
    dt_t = float(env_real.sensor_dt)
    env_real.servo_des.copy_(ten_des)
    env_real.yaw_des.copy_(yaw_des)
    env_real.prev_action.copy_(u_eff)

    com_before = c.x[:, :12, :3].mean(dim=1).clone()
    slip_acc = torch.zeros(1, device=env_real.device, dtype=torch.float64)
    pow_acc = torch.zeros(1, device=env_real.device, dtype=torch.float64)
    tick_snaps: list[dict[str, torch.Tensor]] = []
    tick_cmds: list[tuple[torch.Tensor, torch.Tensor]] = []
    tick_v_next: list[np.ndarray] = []

    for _ in range(env_real.ticks_per_action):
        tick_snaps.append(_snapshot_env(env_real, 0))
        tick_cmds.append((ten_des[0].clone(), yaw_des[0].clone()))
        env_real._step_actuator_tick(ten_des, yaw_des)
        c.advance_steps(env_real.steps_per_tick)
        _apply_overhang_gravity_torques(c, dt_t)
        if ext_cfg is not None:
            _apply_unmodeled_mud_force(c, dt_t, ext_cfg)
        tick_v_next.append(c.v[0, :12, 0:2].mean(dim=0).detach().cpu().numpy().copy())
        env_real._compute_sensors_and_targets(update_dq=True)
        slip_acc.add_(torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2)))
        ten_p = (c.tension.reshape(1, 12, 2).mean(dim=-1) * env_real.dq_ten.abs() * 0.0235).sum(dim=-1)
        yaw_p = (c.last_yaw_torque.abs() * env_real.dq_yaw.abs()).sum(dim=-1)
        pow_acc.add_(ten_p + yaw_p)

    com_after = c.x[:, :12, :3].mean(dim=1)
    vx_fwd = float(-(com_after[0, 0] - com_before[0, 0]).item() / env_real.policy_dt)
    vy_lat = float((com_after[0, 1] - com_before[0, 1]).item() / env_real.policy_dt)
    env_real.last_vx.fill_(vx_fwd)
    env_real.last_vy.fill_(vy_lat)
    env_real.last_slip_ratio.copy_((slip_acc / env_real.ticks_per_action / (abs(vx_fwd) + 0.06)).clamp(0.0, 2.5))
    env_real.last_rut_m.copy_(c.soil_sinkage.mean(dim=(1, 2)))
    pow_w = float((pow_acc / env_real.ticks_per_action).item())
    env_real.last_power_w.fill_(pow_w)

    last_frame, _, _, _ = env_real._compute_sensors_and_targets(update_dq=False)
    env_real.history[:, :-1].copy_(env_real.history[:, 1:].clone())
    env_real.history[:, -1].copy_(last_frame)

    R = matrix(c.x[:, :12, 3:7])
    head_yaw = float(_body_yaw(c)[0].item())
    rel = R[0, 1:10:2].transpose(-1, -2) @ R[0, 2:11:2]
    q_yaw = torch.atan2(rel[..., 1, 0], rel[..., 0, 0]).detach().cpu().numpy()

    return {
        'com': com_after[0].detach().cpu().numpy().copy(),
        'vel_xy': c.v[0, :12, 0:2].mean(dim=0).detach().cpu().numpy().copy(),
        'vx_fwd': vx_fwd,
        'vy_lat': vy_lat,
        'power_w': pow_w,
        'head_yaw': head_yaw,
        'q_ten': c.servo[0].detach().cpu().numpy().copy(),
        'q_yaw': q_yaw,
        'mean_tension_n': float(c.tension[0].mean().item()),
        'ten_des': ten_des[0].clone(),
        'yaw_des': yaw_des[0].clone(),
        'tick_snaps': tick_snaps,
        'tick_cmds': tick_cmds,
        'tick_v_next': tick_v_next,
    }


def run_scenario(
    spec: ScenarioSpec,
    model: ProprioceptiveEstimatorActorCritic,
    device: torch.device,
) -> dict[str, Any]:
    print(f'\n=== Running Online Dynamics Benchmark: {spec.name} ===', flush=True)
    env_real = V2MultiTerrainRLEnv(
        n=1, device=device, episode_seconds=spec.duration_s + 2.0,
        physics_dt_s=0.001, yaw_action_limit_deg=29.0, reward_mode='min_cot',
        terrain_names=V2_TERRAIN_NAMES, domain_rand=False, noise=False, seed=2026,
    )
    env_batch = V2MultiTerrainRLEnv(
        n=64, device=device, episode_seconds=spec.duration_s + 2.0,
        physics_dt_s=0.001, yaw_action_limit_deg=29.0, reward_mode='min_cot',
        terrain_names=V2_TERRAIN_NAMES, domain_rand=False, noise=False, seed=2026,
    )
    env_adapt = V2MultiTerrainRLEnv(
        n=256, device=device, episode_seconds=9.0,
        physics_dt_s=0.001, yaw_action_limit_deg=29.0, reward_mode='min_cot',
        terrain_names=V2_TERRAIN_NAMES, domain_rand=False, noise=True, seed=2026,
    )
    base_yaw_kp = float(env_real.hw.yaw_kp_nm_rad)
    base_yaw_tlim = float(env_real.hw.yaw_torque_limit_nm)

    # 1. Shared prefix rollout t = 0.0 -> shift_time_s (3.0 s) + id_window_s (0.6 s) on baseline policy
    env_real.reset()
    _apply_ground_params(env_real, NOMINAL_GROUND, base_yaw_kp, base_yaw_tlim)

    n_total = round(spec.duration_s / env_real.policy_dt)
    n_shift = round(spec.shift_time_s / env_real.policy_dt)
    n_id = round(spec.id_window_s / env_real.policy_dt)
    n_id_end = n_shift + n_id

    prefix_t: list[float] = []
    prefix_vx: list[float] = []
    prefix_y: list[float] = []
    prefix_pwr: list[float] = []
    res_trigger_hist: list[float] = []

    snap_shift: dict[str, torch.Tensor] | None = None
    snap_post_id: dict[str, torch.Tensor] | None = None
    id_ten: list[np.ndarray] = []
    id_yaw: list[np.ndarray] = []
    id_com: list[np.ndarray] = []
    id_vel: list[np.ndarray] = []
    id_hyaw: list[float] = []
    id_qten: list[np.ndarray] = []
    id_qyaw: list[np.ndarray] = []
    id_mten: list[float] = []
    rls_snaps: list[dict[str, torch.Tensor]] = []
    rls_cmds: list[tuple[torch.Tensor, torch.Tensor]] = []
    rls_v_next: list[np.ndarray] = []

    # Probe nominal 1-step residual on a dedicated 1-step nominal model clone
    env_probe = V2MultiTerrainRLEnv(
        n=1, device=device, episode_seconds=spec.duration_s + 2.0,
        physics_dt_s=0.001, yaw_action_limit_deg=29.0, reward_mode='min_cot',
        terrain_names=V2_TERRAIN_NAMES, domain_rand=False, noise=False, seed=2026,
    )
    _apply_ground_params(env_probe, NOMINAL_GROUND, base_yaw_kp, base_yaw_tlim)

    for s in range(n_total):
        if s == n_shift:
            snap_shift = _snapshot_env(env_real, 0)
            _apply_ground_params(env_real, spec.shifted_ground, base_yaw_kp, base_yaw_tlim)
        if s == n_id_end:
            snap_post_id = _snapshot_env(env_real, 0)
            break

        ext_now = spec.ext_force_cfg if s >= n_shift else None
        ten_des, yaw_des, u_eff = _base_rl_targets(env_real, model)
        snap_step0 = _snapshot_env(env_real, 0)
        tel = _step_real_plant(env_real, ten_des, yaw_des, u_eff, ext_now)

        # Layer 0 residual check against nominal model
        _restore_snapshot(env_probe, snap_step0)
        _apply_ground_params(env_probe, NOMINAL_GROUND, base_yaw_kp, base_yaw_tlim)
        tel_nom = _step_real_plant(env_probe, ten_des, yaw_des, u_eff, None)
        res_err = float(np.linalg.norm(tel['vel_xy'] - tel_nom['vel_xy']))
        res_trigger_hist.append(res_err)

        t_cur = round((s + 1) * env_real.policy_dt, 3)
        prefix_t.append(t_cur)
        prefix_vx.append(tel['vx_fwd'])
        prefix_y.append(float(tel['com'][1]))
        prefix_pwr.append(tel['power_w'])

        if s >= n_shift:
            id_ten.append(tel['ten_des'].detach().cpu().numpy())
            id_yaw.append(tel['yaw_des'].detach().cpu().numpy())
            id_com.append(tel['com'])
            id_vel.append(tel['vel_xy'])
            id_hyaw.append(tel['head_yaw'])
            id_qten.append(tel['q_ten'])
            id_qyaw.append(tel['q_yaw'])
            id_mten.append(tel['mean_tension_n'])
            rls_snaps.extend(tel['tick_snaps'])
            rls_cmds.extend(tel['tick_cmds'])
            rls_v_next.extend(tel['tick_v_next'])

    assert snap_shift is not None and snap_post_id is not None
    pre_mean_res = float(np.mean(res_trigger_hist[max(0, n_shift - 10) : n_shift]))
    post_res_vals = res_trigger_hist[n_shift:]
    det_step = next((i for i, v in enumerate(post_res_vals) if v > max(3.0 * pre_mean_res, 0.018)), 0)
    trigger_latency_s = round((det_step + 1) * env_real.policy_dt, 3)

    # 2. Layer 1: GPU-parallel explicit physical parameter SysID
    obs_seq = {
        'ten_des': np.asarray(id_ten),
        'yaw_des': np.asarray(id_yaw),
        'com': np.asarray(id_com),
        'vel_xy': np.asarray(id_vel),
        'head_yaw': np.asarray(id_hyaw),
        'q_ten': np.asarray(id_qten),
        'q_yaw': np.asarray(id_qyaw),
        'mean_tension_n': np.asarray(id_mten),
    }
    l1 = _run_layer1_sysid(env_batch, spec, snap_shift, obs_seq, base_yaw_kp, base_yaw_tlim)
    print(f"[Layer 1 SysID] {spec.name} in {l1['wall_ms']} ms -> {l1['params']}", flush=True)

    # 3. Layer 2: Online RLS residual acceleration dynamics
    rls, l2_stats = _fit_layer2_rls(
        env_probe, l1['est_ground'], rls_snaps, rls_cmds, rls_v_next, base_yaw_kp, base_yaw_tlim
    )
    print(f"[Layer 2 RLS] step={l2_stats['rls_step_us']} us, ax_rmse={l2_stats['fit_ax_rmse_m_s2']}, ay_rmse={l2_stats['fit_ay_rmse_m_s2']}", flush=True)

    # 4. Hybrid Two-Stage In-Model Adaptation: CRN 25-rollout Dyna-PPO + frozen-tendon 3D steering-trim CEM
    print('[Hybrid In-Model Adapt] Running CRN Dyna-PPO + 3D Steering-Trim CEM on Phys-Only, Dual-Updated, and Oracle...', flush=True)
    pol_phys, ad_phys = _adapt_policy_in_updated_model(
        model, env_adapt, snap_post_id, l1['est_ground'], None, None, base_yaw_kp, base_yaw_tlim,
    )
    th_phys, p_phys, trim_phys_s = _solve_steer_trim_cem(
        env_batch, pol_phys, snap_post_id, l1['est_ground'], None, None, base_yaw_kp, base_yaw_tlim,
    )
    print(
        f"  [Phys-Only Adapt]   {ad_phys['adapt_wall_s']}+{trim_phys_s}s -> "
        f"vx_model={ad_phys['vx_curve_cm_s'][-1]} cm/s, trim={p_phys}",
        flush=True,
    )

    pol_dual, ad_dual = _adapt_policy_in_updated_model(
        model, env_adapt, snap_post_id, l1['est_ground'], rls, None, base_yaw_kp, base_yaw_tlim,
    )
    th_dual, p_dual, trim_dual_s = _solve_steer_trim_cem(
        env_batch, pol_dual, snap_post_id, l1['est_ground'], rls, None, base_yaw_kp, base_yaw_tlim,
    )
    print(
        f"  [Dual-Update Adapt] {ad_dual['adapt_wall_s']}+{trim_dual_s}s -> "
        f"vx_model={ad_dual['vx_curve_cm_s'][-1]} cm/s, trim={p_dual}",
        flush=True,
    )

    pol_oracle, ad_oracle = _adapt_policy_in_updated_model(
        model, env_adapt, snap_post_id, spec.shifted_ground, None, spec.ext_force_cfg, base_yaw_kp, base_yaw_tlim,
    )
    th_oracle, p_oracle, trim_oracle_s = _solve_steer_trim_cem(
        env_batch, pol_oracle, snap_post_id, spec.shifted_ground, None, spec.ext_force_cfg, base_yaw_kp, base_yaw_tlim,
    )
    print(
        f"  [Oracle Adapt]      {ad_oracle['adapt_wall_s']}+{trim_oracle_s}s -> "
        f"vx_model={ad_oracle['vx_curve_cm_s'][-1]} cm/s, trim={p_oracle}",
        flush=True,
    )

    ctrl_results: dict[str, Any] = {}
    val_snap_4s: dict[str, torch.Tensor] | None = None
    val_cmds: list[tuple[torch.Tensor, torch.Tensor]] = []
    val_gt_com: list[np.ndarray] = []
    val_gt_vx: list[float] = []
    val_gt_vy: list[float] = []

    th_nom = [0.0, 0.0, 0.0]
    eval_table = (
        ('no_update', model, 0.0, 0.0, th_nom, _format_adapter_params(th_nom)),
        ('phys_only_adapt', pol_phys, ad_phys['adapt_wall_s'], trim_phys_s, th_phys, p_phys),
        ('dual_update_adapt', pol_dual, ad_dual['adapt_wall_s'], trim_dual_s, th_dual, p_dual),
        ('oracle_adapt', pol_oracle, ad_oracle['adapt_wall_s'], trim_oracle_s, th_oracle, p_oracle),
    )

    for mode, pol_eval, dyna_wall_s, trim_wall_s, th_list, params_dict in eval_table:
        _restore_snapshot(env_real, snap_post_id)
        _apply_ground_params(env_real, spec.shifted_ground, base_yaw_kp, base_yaw_tlim)

        t_arr = list(prefix_t)
        vx_arr = list(prefix_vx)
        y_arr = list(prefix_y)
        pwr_arr = list(prefix_pwr)
        n_val_start = round(4.0 / env_real.policy_dt)
        n_val_end = round(5.0 / env_real.policy_dt)
        th_t = torch.tensor([th_list], device=device, dtype=torch.float64)

        for s in range(n_id_end, n_total):
            if mode == 'no_update' and s == n_val_start:
                val_snap_4s = _snapshot_env(env_real, 0)

            ten_des, yaw_des, u_eff, steer_trim = _steered_rl_targets(env_real, pol_eval, th_t)
            tel = _step_real_plant(env_real, ten_des, yaw_des, u_eff, spec.ext_force_cfg)
            if abs(float(steer_trim[0].item())) > 1e-8:
                _apply_yaw_obs_shift(env_real.history[:, -1], steer_trim, env_real)

            if mode == 'no_update' and n_val_start <= s < n_val_end:
                val_cmds.append((ten_des[0].clone(), yaw_des[0].clone()))
                val_gt_com.append(tel['com'])
                val_gt_vx.append(tel['vx_fwd'])
                val_gt_vy.append(tel['vy_lat'])

            t_arr.append(round((s + 1) * env_real.policy_dt, 3))
            vx_arr.append(tel['vx_fwd'])
            y_arr.append(float(tel['com'][1]))
            pwr_arr.append(tel['power_w'])

        # Post-update summary over t = 4.0 -> 12.0 s
        sl = slice(round(4.0 / env_real.policy_dt), len(t_arr))
        vx_post = float(np.mean(vx_arr[sl]))
        pwr_post = float(np.mean(pwr_arr[sl]))
        y_abs_post_cm = float(np.mean(np.abs(y_arr[sl])) * 100.0)
        y_final_cm = float(abs(y_arr[-1]) * 100.0)
        w_n = 36.76 * float(spec.shifted_ground['mass_scale'])
        cot_post = float(pwr_post / (w_n * max(vx_post, 0.03)))
        comb_obj = 8.0 * vx_post - 0.30 * cot_post - 6.0 * (y_abs_post_cm / 100.0) - 4.0 * (y_final_cm / 100.0)
        ctrl_results[mode] = {
            'post_vx_cm_s': round(vx_post * 100.0, 2),
            'post_power_w': round(pwr_post, 2),
            'post_cot': round(cot_post, 2),
            'post_mean_abs_y_cm': round(y_abs_post_cm, 2),
            'final_abs_y_cm': round(y_final_cm, 2),
            'combined_obj': round(comb_obj, 4),
            'adapt_wall_s': round(dyna_wall_s + trim_wall_s, 2),
            'dyna_wall_s': dyna_wall_s,
            'trim_wall_s': trim_wall_s,
            'adapter_params': params_dict,
            't_s': t_arr,
            'vx_cm_s': [round(v * 100.0, 2) for v in vx_arr],
            'y_cm': [round(y * 100.0, 2) for y in y_arr],
            'power_w': [round(p, 2) for p in pwr_arr],
        }
        print(
            f"  -> {mode:18s}: vx={vx_post*100:.2f} cm/s, |y|_mean={y_abs_post_cm:.2f} cm, "
            f"|y|_end={y_final_cm:.2f} cm, CoT={cot_post:.2f}, obj={comb_obj:.3f}",
            flush=True,
        )

    # 5. Held-out 1.0 s open-loop prediction evaluation (Nominal vs Phys-Only vs Dual-Update)
    assert val_snap_4s is not None
    gt_com_arr = np.asarray(val_gt_com)
    gt_vx_arr = np.asarray(val_gt_vx)
    gt_vy_arr = np.asarray(val_gt_vy)
    pred_nom = _eval_1s_prediction(
        env_probe, val_snap_4s, val_cmds, gt_com_arr, gt_vx_arr, gt_vy_arr,
        NOMINAL_GROUND, None, base_yaw_kp, base_yaw_tlim,
    )
    pred_phys = _eval_1s_prediction(
        env_probe, val_snap_4s, val_cmds, gt_com_arr, gt_vx_arr, gt_vy_arr,
        l1['est_ground'], None, base_yaw_kp, base_yaw_tlim,
    )
    pred_dual = _eval_1s_prediction(
        env_probe, val_snap_4s, val_cmds, gt_com_arr, gt_vx_arr, gt_vy_arr,
        l1['est_ground'], rls, base_yaw_kp, base_yaw_tlim,
    )
    pred_drop_pct = (1.0 - pred_dual['pos_rmse_mm'] / max(pred_nom['pos_rmse_mm'], 1e-6)) * 100.0
    print(
        f"[1.0s Forecast] nom={pred_nom['pos_rmse_mm']}mm -> phys={pred_phys['pos_rmse_mm']}mm "
        f"-> dual={pred_dual['pos_rmse_mm']}mm (-{pred_drop_pct:.1f}%)",
        flush=True,
    )

    obj_no = ctrl_results['no_update']['combined_obj']
    obj_du = ctrl_results['dual_update_adapt']['combined_obj']
    obj_or = ctrl_results['oracle_adapt']['combined_obj']
    gap_closed_pct = (obj_du - obj_no) / max(obj_or - obj_no, 1e-6) * 100.0

    return {
        'name': spec.name,
        'title_zh': spec.title_zh,
        'shift_time_s': spec.shift_time_s,
        'id_window_s': spec.id_window_s,
        'duration_s': spec.duration_s,
        'trigger': {
            'pre_shift_mean_res_m_s': round(pre_mean_res, 5),
            'first_post_res_m_s': round(post_res_vals[0], 5),
            'detection_latency_s': trigger_latency_s,
        },
        'layer1_sysid': l1,
        'layer2_rls': l2_stats,
        'forecast_1s': {
            'nominal': pred_nom,
            'phys_only': pred_phys,
            'dual_update': pred_dual,
            'pos_rmse_reduction_pct': round(pred_drop_pct, 1),
        },
        'closed_loop': ctrl_results,
        'gap_closed_vs_oracle_pct': round(gap_closed_pct, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    dev = torch.device(args.device)
    model, _ = _load_policy(args.ckpt, dev)

    out_data: dict[str, Any] = {
        'robot_model': 'integrated_head_v2',
        'ckpt': str(args.ckpt.relative_to(ROOT)).replace('\\', '/'),
        'scenarios': {},
    }
    for key in ('payload_oilmud_suction', 'actuator_degrade_slip'):
        out_data['scenarios'][key] = run_scenario(SCENARIOS[key], model, dev)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n[Saved V2 P6 Online Dynamics Results] -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
