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
    V2MultiTerrainRLEnv,
    compute_gait_metrics,
    evaluate_v2_4terrains,
    extract_est_latent,
)
from serpworm.physics.gpu_core import GPUCore
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import write_json


def _load_policy(ckpt_path: Path, device: torch.device) -> ProprioceptiveEstimatorActorCritic:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ProprioceptiveEstimatorActorCritic(
        frame_size=int(ckpt.get('frame_size', 71)),
        history_len=int(ckpt.get('history_len', 24)),
        privileged_size=int(ckpt.get('privileged_size', 24)),
        est_size=int(ckpt.get('est_size', 7)),
        action_size=int(ckpt.get('action_size', 17)),
        mean_bound=float(ckpt.get('mean_bound', 2.5)),
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


@torch.no_grad()
def evaluate_fixed_gait_4terrains(
    *,
    device: torch.device,
    eval_seconds: float = 10.0,
) -> dict[str, Any]:
    """Run exact Fixed Open-Loop Peristaltic Gait baseline across all 4 isolated terrains."""
    n_t = len(V2_TERRAIN_NAMES)
    ev = V2MultiTerrainRLEnv(n=n_t, device=device, episode_seconds=eval_seconds + 2.0, domain_rand=False, noise=False, seed=99)
    obs, _, _ = ev.reset()
    _ = obs
    for tid in range(n_t):
        ev.terrain_id[tid] = tid
    ev._apply_terrain_profile(F.one_hot(ev.terrain_id, num_classes=4).to(dtype=ev.dtype))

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
    ten_arr = np.stack(ten_hist, axis=0)
    per_t: dict[str, Any] = {}
    mean_vx = 0.0
    for i, name in enumerate(V2_TERRAIN_NAMES):
        vx_i = float(vx_sum[i].item() / n_eval)
        dist_i = float(-(x_end[i] - x_start[i]).item())
        pow_i = float(pow_sum[i].item() / n_eval)
        cot_i = pow_i / max(36.76 * max(vx_i, 0.01), 1e-4)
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
    return {'mean_vx_cm_s': round((mean_vx / n_t) * 100.0, 2), 'per_terrain': per_t}


@torch.no_grad()
def _run_spatial_traversal(
    *,
    mode: str,
    model: ProprioceptiveEstimatorActorCritic | None,
    zone_bounds: tuple[float, float, float] | None,
    duration_s: float,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run deterministic 50 Hz rollout collecting full joint/node/est/latent telemetry."""
    ev = V2MultiTerrainRLEnv(n=1, device=device, episode_seconds=duration_s + 5.0, domain_rand=False, noise=False, seed=7)
    rig_aux = _init_v2_rig(
        device, 1, ev.physics_dt, ev.sensor_dt,
        (0.0220, 0.0160, 0.0360), (0.010, 0.96, 0.92), 0.004,
    )
    if zone_bounds is not None:
        ev.set_spatial_zones(zone_bounds)
    obs, _, _ = ev.reset()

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
        if mode == 'rl':
            assert model is not None
            act_eff, est_p = model.action_with_estimate(obs)
            lat_z = extract_est_latent(model, obs)
            ten_des, yaw_des, a_cmd = ev.map_action(act_eff)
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

    # --- 1. Unified Sand + Soil Elasto-Plastic Heightfield [xb2 - 0.14 .. x_tail_max + 0.16] ---
    hf_x0 = xb2 - 0.14
    hf_x1 = x_tail_max + 0.18
    hf_y0, hf_y1 = -0.38, 0.38
    nx_hf = max(160, int(round((hf_x1 - hf_x0) / 0.010)))
    ny_hf = 96
    hf_xs = np.linspace(hf_x0, hf_x1, nx_hf, dtype=np.float32)
    hf_ys = np.linspace(hf_y0, hf_y1, ny_hf, dtype=np.float32)
    gx, gy = np.meshgrid(hf_xs, hf_ys, indexing='ij')

    # Zone mask: 0=Sand (x >= xb1), 1=Soil (x < xb1) with smooth wavy edge
    xb1_wavy = xb1 + 0.018 * np.sin(gy * 11.0)
    is_soil_w = 1.0 / (1.0 + np.exp((gx - xb1_wavy) / 0.025))
    sand_soil_hf = np.zeros((T, nx_hf, ny_hf), dtype=np.float32)
    cur_groove = np.zeros((nx_hf, ny_hf), dtype=np.float32)
    cur_berm = np.zeros((nx_hf, ny_hf), dtype=np.float32)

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
        fw0 = np.array([p11[0] - 0.068 * ca - 0.040 * sa, p11[1] - 0.068 * sa + 0.040 * ca], dtype=np.float32)
        fw1 = np.array([p11[0] - 0.068 * ca + 0.040 * sa, p11[1] - 0.068 * sa - 0.040 * ca], dtype=np.float32)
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
    g_y0, g_y1 = -0.38, 0.38
    g_cfg = V2GravelCfg(
        bed_x_range=(g_x0, g_x1),
        bed_y_range=(g_y0, g_y1),
        bed_z_bottom=-0.022,
        n_layers=2,
        xy_spacing_m=0.0168,
        z_spacing_m=0.0138,
        radius_range_m=(0.0062, 0.0082),
        settle_dem_ticks=140,
        device=str(device),
    )
    pts_g, rad_g = _make_v2_gravel_bed(g_cfg)
    sdf_g = _make_walled_bed_sdf(g_cfg.bed_x_range, g_cfg.bed_y_range, g_cfg.bed_z_bottom, 0.04)
    dem = GranularDemGpuSolver(
        pts_g, sdf_g, batch=1, dt=1.0 / 30.0, substeps=12, radii=rad_g,
        density=g_cfg.density, youngs_modulus=g_cfg.youngs_modulus, poisson_ratio=g_cfg.poisson_ratio,
        restitution=g_cfg.restitution, mu=g_cfg.mu, mu_roll=g_cfg.mu_roll, mu_wall=g_cfg.mu_wall,
        linear_damp=g_cfg.linear_damp, angular_damp=g_cfg.angular_damp, quaternion_seed=2039,
        device=device, dtype=torch.float32,
    )
    for _ in range(g_cfg.settle_dem_ticks):
        dem.step()
    dem.v.zero_()
    dem.omega.zero_()

    # Shift DEM stone height subtly so cobble top sits cleanly at z = 0
    z_med_g = float(torch.median(dem.x[0, :, 2]).item())
    z_top_g = float(torch.median(dem.x[0, dem.x[0, :, 2] >= z_med_g, 2]).item())
    dem_z_shift = -z_top_g - 0.004  # cobble upper centers at -4 mm, crests at ~ +3 mm (exact v2 bed)
    dem.x[:, :, 2].add_(dem_z_shift)
    dem._init_pos.copy_(dem.x)
    sdf_g2 = _make_walled_bed_sdf(g_cfg.bed_x_range, g_cfg.bed_y_range, g_cfg.bed_z_bottom + dem_z_shift, 0.04)
    dem.world = sdf_g2

    # Replay recorded RL bodies through live DEM
    zero_mass_24 = torch.full((1, 24), 1.0, device=device, dtype=torch.float32)
    zero_rad_24 = torch.zeros((1, 24), device=device, dtype=torch.float32)
    box_half_14 = rig['box_half']
    box_owner_14 = rig['box_owner']
    box_local_off = rig['box_local_off']
    front_box_off = rig['front_box_off']
    sc_r, sc_oa, sc_ob, sc_u0, sc_u1 = rig['sc_r'], rig['sc_oa'], rig['sc_ob'], rig['sc_u0'], rig['sc_u1']
    strip_knots_t = rig['strip_knot_ids_t']

    gravel_pos_list = []
    gravel_quat_list = []
    for fi in range(T):
        xt = torch.from_numpy(x_610[fi]).to(device=device, dtype=torch.float32)[None]
        wt = torch.from_numpy(w_pos[fi]).to(device=device, dtype=torch.float32)[None]
        vx_f = torch.zeros((1, 24, 6), device=device, dtype=torch.float32)
        if fi > 0:
            vx_f[0, :12, :3] = torch.from_numpy((x_610[fi, :12, :3] - x_610[fi - 1, :12, :3]) * 30.0).to(device)
            vx_f[0, 12:24, :3] = torch.from_numpy((w_pos[fi, :12, :3] - w_pos[fi - 1, :12, :3]) * 30.0).to(device)
        bx_24 = torch.cat((xt[:, :12, :3], wt[:, :, :3]), dim=1).contiguous()
        from flexgraph.math3d import quat_rotate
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
            dt=1.0 / 30.0, substeps=8,
            body_x=bx_24, body_v=vx_f, body_radii=zero_rad_24, body_mass=zero_mass_24,
            boxes=(bp_14, bq_14, box_half_14, box_owner_14),
            strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1),
            body_mu=0.65,
        )
        gravel_pos_list.append(dem.x[0].detach().cpu().numpy().astype(np.float32))
        gravel_quat_list.append(dem.q[0].detach().cpu().numpy().astype(np.float32))

    # --- 3. Zone 4 Real Living Cosserat Grass [x_head_min - 0.35 .. xb3 + 0.12] ---
    gr_x0, gr_x1 = min(x_head_min - 0.35, xb3 - 0.85), xb3 + 0.12
    gr_y0, gr_y1 = -0.38, 0.38
    n_blades = max(3600, int(round(4200.0 * (gr_x1 - gr_x0) * (gr_y1 - gr_y0))))
    meadow = make_grass_meadow_layout(
        (gr_x0 + 0.008, gr_x1 - 0.008), (gr_y0 + 0.008, gr_y1 - 0.008),
        num_blades=n_blades, num_segments=4,
        length_range_m=(0.056, 0.092), width_range_m=(0.0035, 0.0050),
        ei_range_nm2=(3.2e-6, 6.0e-6), seed=2026, dtype=torch.float32,
    )
    grass = GrassTurfGpuSolver(
        meadow['root_xy'], meadow['blade_len'], meadow['blade_width'], meadow['blade_ei'],
        blade_yaw=meadow['blade_yaw'], dpsi_nat=meadow['dpsi_nat'],
        num_segments=4, batch=1, dt=1.0 / 30.0, substeps=6,
        soil_x_range=(gr_x0, gr_x1), soil_y_range=(gr_y0, gr_y1),
        soil_grid_dims=(max(120, int(round((gr_x1 - gr_x0) / 0.010))), 96), soil_z0=0.0,
        bw_k=1.6e6, bw_n=0.85, soil_damp=3.2e4, blade_radius=0.0032, mu_stem=0.44,
        device=device, dtype=torch.float32,
    )
    grass.reset()
    blade_dpsi_list = []
    grass_hf_list = []
    from flexgraph.math3d import quat_rotate
    for fi in range(T):
        xt = torch.from_numpy(x_610[fi]).to(device=device, dtype=torch.float32)[None]
        wt = torch.from_numpy(w_pos[fi]).to(device=device, dtype=torch.float32)[None]
        vx_f = torch.zeros((1, 24, 6), device=device, dtype=torch.float32)
        if fi > 0:
            vx_f[0, :12, :3] = torch.from_numpy((x_610[fi, :12, :3] - x_610[fi - 1, :12, :3]) * 30.0).to(device)
            vx_f[0, 12:24, :3] = torch.from_numpy((w_pos[fi, :12, :3] - w_pos[fi - 1, :12, :3]) * 30.0).to(device)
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
            dt=1.0 / 30.0, substeps=6,
            body_x=bx_24, body_v=vx_f, body_radii=zero_rad_24, body_mass=zero_mass_24,
            boxes=(bp_14, bq_14, box_half_14, box_owner_14),
            strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1),
            strip_mu=0.35,
        )
        blade_dpsi_list.append(grass.dpsi[0].detach().cpu().numpy().astype(np.float32))
        grass_hf_list.append(grass.soil_z[0].detach().cpu().numpy().astype(np.float32))

    return {
        'sand_soil_hf': sand_soil_hf,
        'sand_soil_hf_x': hf_xs,
        'sand_soil_hf_y': hf_ys,
        'gravel_pos': np.stack(gravel_pos_list, axis=0),
        'gravel_quat': np.stack(gravel_quat_list, axis=0),
        'gravel_radii': dem.radii.detach().cpu().numpy().astype(np.float32),
        'gravel_bounds': np.asarray([g_x0, g_x1, g_y0, g_y1, g_cfg.bed_z_bottom + dem_z_shift, 0.0], dtype=np.float32),
        'grass_blade_dpsi': np.stack(blade_dpsi_list, axis=0),
        'grass_soil_hf': np.stack(grass_hf_list, axis=0),
        'grass_root_xy': meadow['root_xy'].detach().cpu().numpy().astype(np.float32),
        'grass_blade_len': meadow['blade_len'].detach().cpu().numpy().astype(np.float32),
        'grass_blade_width': meadow['blade_width'].detach().cpu().numpy().astype(np.float32),
        'grass_blade_yaw': meadow['blade_yaw'].detach().cpu().numpy().astype(np.float32),
        'grass_bounds': np.asarray([gr_x0, gr_x1, gr_y0, gr_y1, -0.05, 0.0], dtype=np.float32),
        'grass_num_segments': np.int32(4),
    }


def run_traversal_evaluation(
    *,
    ckpt_path: Path,
    out_dir: Path,
    duration_s: float = 24.0,
    fps: int = 30,
    device_str: str = 'cuda',
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device_str)
    model = _load_policy(ckpt_path, dev)

    t0 = time.perf_counter()
    print('[1/4] Evaluating 10s Pure-Terrain Benchmarks (RL vs Fixed Open-Loop Gait)...', flush=True)
    rl_bench = evaluate_v2_4terrains(model, device=dev, eval_seconds=10.0)
    fixed_bench = evaluate_fixed_gait_4terrains(device=dev, eval_seconds=10.0)

    print(f'[2/4] Running {duration_s:.1f}s Continuous 4-Terrain Traversal (Wide Soil & Gravel > 1.05 m)...', flush=True)
    xb1 = -1.18
    w_soil = 1.16
    w_gravel = 1.08
    xb2 = xb1 - w_soil
    xb3 = xb2 - w_gravel
    zone_bounds = (xb1, xb2, xb3)
    raw_rl = _run_spatial_traversal(mode='rl', model=model, zone_bounds=zone_bounds, duration_s=duration_s, device=dev)
    t_total_rl = max(1, len(raw_rl['terrain_id']))
    counts = [int((raw_rl['terrain_id'] == z).sum()) for z in range(4)]
    if counts[3] < int(0.18 * t_total_rl):
        # Proportionally trim middle widths toward >= 1.10 m Soil / >= 1.05 m Gravel so Grass has >= 18% dwell
        need_frac = max(0.0, 0.22 - float(counts[3]) / float(t_total_rl))
        trim = min(0.24, need_frac * 2.2)
        w_soil = max(1.10, w_soil - 0.55 * trim)
        w_gravel = max(1.05, w_gravel - 0.45 * trim)
        xb2 = xb1 - w_soil
        xb3 = xb2 - w_gravel
        zone_bounds = (xb1, xb2, xb3)
        raw_rl = _run_spatial_traversal(mode='rl', model=model, zone_bounds=zone_bounds, duration_s=duration_s, device=dev)
        counts = [int((raw_rl['terrain_id'] == z).sum()) for z in range(4)]
    print(
        f'      Zone bounds X (Sand > Soil > Gravel > Grass): {[round(v, 3) for v in zone_bounds]} '
        f'(w_soil={w_soil:.2f} m, w_gravel={w_gravel:.2f} m, 50Hz counts={counts})',
        flush=True,
    )

    print('[3/4] Running Fixed Open-Loop Baseline on identical wide 4-terrain bounds...', flush=True)
    raw_fx = _run_spatial_traversal(mode='fixed', model=None, zone_bounds=zone_bounds, duration_s=duration_s, device=dev)
    rl_30 = _resample_50hz_to_30fps(raw_rl, duration_s=duration_s, fps=fps)
    fx_30 = _resample_50hz_to_30fps(raw_fx, duration_s=duration_s, fps=fps)

    # Compute EstNet R2 / MAE + per-zone summary
    ep = rl_30['est_pred']
    et = rl_30['est_target']
    mae_vx = float(np.mean(np.abs(ep[:, 0] - et[:, 0]) * 25.0))
    mae_drag = float(np.mean(np.abs(ep[:, 5] - et[:, 5]) * 0.30))
    mae_slip = float(np.mean(np.abs(ep[:, 6] - et[:, 6]) * 120.0))

    zone_stats: dict[str, Any] = {}
    for zi, zname in enumerate(V2_TERRAIN_NAMES):
        mask = rl_30['terrain_id'] == zi
        if int(mask.sum()) >= 12:
            f_rl, a_rl = compute_gait_metrics(rl_30['q_tendon'][mask], 1.0 / float(fps))
            vx_rl = float(np.mean(rl_30['vx_fwd'][mask]) * 100.0)
            sl_rl = float(np.mean(rl_30['slip_ratio'][mask]) * 100.0)
        else:
            f_rl = float(rl_bench['per_terrain'][zname]['dom_freq_hz'])
            a_rl = float(rl_bench['per_terrain'][zname]['stroke_amp_deg'])
            vx_rl = float(rl_bench['per_terrain'][zname]['vx_cm_s'])
            sl_rl = float(rl_bench['per_terrain'][zname]['slip_pct'])
        zone_stats[zname] = {
            'n_frames': int(mask.sum()),
            'rl_vx_cm_s': round(vx_rl, 2),
            'rl_slip_pct': round(sl_rl, 2),
            'rl_freq_hz': round(f_rl, 3),
            'rl_amp_deg': round(a_rl, 2),
        }

    print(f'[4/4] Simulating 3D GPU DEM Gravel + Living Cosserat Grass + Sand/Soil Ruts ({rl_30["t"].shape[0]} frames)...', flush=True)
    rig_pack = _init_v2_rig(
        dev, 1, 0.001, 0.02,
        (0.0220, 0.0160, 0.0360), (0.010, 0.96, 0.92), 0.004,
    )
    ground_deform = _build_ground_deformations_30fps(rl_30, zone_bounds, rig_pack, dev)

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

    fx_meta = dict(common_meta)
    fx_meta['x_610'] = fx_30['x_nodes']
    np.savez_compressed(out_dir / 'v2_fixed_traversal_traj.npz', **fx_meta, **fx_30)

    summary = {
        'robot_model': 'integrated_head_v2',
        'ckpt_path': str(ckpt_path),
        'duration_s': float(duration_s),
        'n_frames': int(rl_30['t'].shape[0]),
        'fps': int(fps),
        'zone_bounds_x': [round(float(v), 4) for v in zone_bounds],
        'rl_traversal_dist_m': round(float(rl_30['x_com'][0] - rl_30['x_com'][-1]), 4),
        'fixed_traversal_dist_m': round(float(fx_30['x_com'][0] - fx_30['x_com'][-1]), 4),
        'rl_pure_4terrain': rl_bench,
        'fixed_pure_4terrain': fixed_bench,
        'traversal_zones': zone_stats,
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
    ap.add_argument('--out-dir', type=str, default='runs/demos/rl_multiterrain')
    ap.add_argument('--duration', type=float, default=24.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()
    run_traversal_evaluation(
        ckpt_path=Path(args.ckpt),
        out_dir=Path(args.out_dir),
        duration_s=float(args.duration),
        fps=int(args.fps),
        device_str=args.device,
    )


if __name__ == '__main__':
    main()
