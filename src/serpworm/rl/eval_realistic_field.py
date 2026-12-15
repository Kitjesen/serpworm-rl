"""Realistic industrial-inspection & outdoor-terrain field benchmark for SerpWorm-RL.

Evaluates trained policies (65D Plan A or 69D Plan B) under realistic sim-to-real disturbances:
  1. ``noisy_delay_scurve``   : Open concrete floor S-curve with realistic vision localization
                                noise (sigma_xy=12 mm, sigma_psi=3 deg) and 100 ms latency.
  2. ``noisy_delay_uturn``    : Open concrete floor 180-deg U-turn under the same localization noise/delay.
  3. ``blackout_Z2L_off15mm`` : Off-center (+15 mm) industrial Z-duct with vision/GPS BLACKOUT
                                inside the opaque pipe -> automatic fallback to pure-proprioceptive
                                blind mode (path_active=0, wz_cmd=0) and vision recovery at exit.
  4. ``oil_slick_bend90``     : 90-deg industrial pipe containing a mid-bend oil-slick zone
                                where wheel friction abruptly drops (mu: 0.68 -> 0.25) and recovers.
  5. ``uphill_6deg_pipe``     : +6-deg uphill inclined straight industrial pipe (gravity climb load).
  6. ``pipe_to_gravel_soil``  : Seamless industrial-to-outdoor mission: concrete approach -> pipe
                                traversal -> exit directly onto undulating loose gravel/soil terrain.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import fields as dc_fields
import json
import math
from pathlib import Path
import numpy as np
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.control.path_tracker import (
    PathTracker,
    PathTrackerConfig,
    PresetPath,
    make_scurve_path,
    make_uturn_path,
    path_from_pipe_cfg,
    robot_pose_2d,
)
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import (
    make_bend90_pipe,
    make_off_pipe,
    make_straight_pipe,
    make_z_duct,
    pipe_arc_progress_np,
)
from serpworm.rl.world_model import build_autonomous_model_from_ckpt

__all__ = ['FIELD_SCENARIOS', 'evaluate_realistic_field', 'main']

FIELD_SCENARIOS = (
    'noisy_delay_scurve',
    'noisy_delay_uturn',
    'blackout_Z2L_off15mm',
    'oil_slick_bend90',
    'uphill_6deg_ramp',
    'pipe_to_gravel_soil',
)


def evaluate_realistic_field(
    ckpt_path: Path,
    out_dir: Path,
    *,
    seconds: float = 34.0,
    plate_solver: str = 'rom_cuda',
    rom_tangent_interval: int = 4,
    loc_sigma_xy_m: float = 0.012,
    loc_sigma_psi_deg: float = 3.0,
    loc_delay_steps: int = 1,
    oil_mu: float = 0.25,
    uphill_deg: float = 6.0,
    seed: int = 42,
    save_traj: bool = False,
) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hw_fields = {f.name for f in dc_fields(HardwareConfig)}
    hw = HardwareConfig(**{k: v for k, v in ckpt['hardware'].items() if k in hw_fields})
    hw.strip_node_contact = True
    t_fields = {f.name for f in dc_fields(AutonomousTaskConfig)}
    td = {k: v for k, v in ckpt['task'].items() if k in t_fields}
    td['episode_seconds'] = seconds + 5.0
    td['command_switch_s'] = 1e6
    td['diverse_v8'] = True
    td['include_path_obs'] = bool(ckpt.get('include_path_obs', td.get('include_path_obs', False)))
    task = AutonomousTaskConfig(**td)

    n = len(FIELD_SCENARIOS)
    eff_solver = plate_solver if (device == 'cuda' or plate_solver in ('rom_torch', 'rom_rust', 'segment_lu')) else 'segment_lu'
    env = AutonomousPhaseEnv(
        n=n, hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
        device=device, plate_solver=eff_solver,
        noise=True, forced_regime=0, rom_tangent_interval=rom_tangent_interval,
    )
    model = build_autonomous_model_from_ckpt(ckpt, device=device)

    vx_nom = min(0.125, 0.92 * task.vx_max_mm_s * 1e-3)
    wz_max = float(task.wz_max_rad_s)
    open_tcfg = PathTrackerConfig(
        vx_nom_m_s=vx_nom, vx_min_m_s=max(0.055, 0.48 * vx_nom), wz_max_rad_s=wz_max,
    )
    pipe_tcfg = PathTrackerConfig(
        vx_nom_m_s=vx_nom, vx_min_m_s=max(0.065, 0.55 * vx_nom), wz_max_rad_s=wz_max,
        lookahead_m=0.34, k_psi=0.95, k_cte=0.80, k_ff=0.85, k_curv_slow=0.12,
        head_weight=0.68, stop_at_goal=False,
    )

    off = make_off_pipe()
    sp_z_off = make_z_duct(x_entry=-1.00, x_corner=-1.42, L_mid=0.70, width=0.264, height=0.250, bend_sgn=+1.0, L_exit=0.95, r_fillet=0.008)
    sp_z_off[1] = +0.015
    sp_oil = make_bend90_pipe(x_entry=-1.00, x_bend=-1.35, R_bend=0.56, r_in=0.124, bend_sgn=+1.0, L_exit=1.10)
    sp_grv = make_straight_pipe(x_entry=-0.95, x_exit=-2.05, r_in=0.124)

    from serpworm.control.path_tracker import path_from_waypoints
    pipe_specs = [off, off, sp_z_off, sp_oil, off, sp_grv]
    paths: list[PresetPath] = [
        make_scurve_path(length_m=3.0, amplitude_m=0.45, cycles=1.0, name='noisy_delay_scurve'),
        make_uturn_path(straight_m=0.80, radius_m=0.65, turn_sgn=+1.0, name='noisy_delay_uturn'),
        path_from_pipe_cfg(sp_z_off, name='blackout_Z2L_off15mm'),
        path_from_pipe_cfg(sp_oil, name='oil_slick_bend90'),
        path_from_waypoints([(-0.45, 0.0), (-3.10, 0.0)], name='uphill_6deg_ramp'),
        path_from_pipe_cfg(sp_grv, name='pipe_to_gravel_soil'),
    ]
    ramp_tcfg = PathTrackerConfig(
        vx_nom_m_s=vx_nom, vx_min_m_s=max(0.060, 0.50 * vx_nom), wz_max_rad_s=wz_max, stop_at_goal=False,
    )
    trackers = [
        PathTracker(paths[0], open_tcfg),
        PathTracker(paths[1], open_tcfg),
        PathTracker(paths[2], pipe_tcfg),
        PathTracker(paths[3], pipe_tcfg),
        PathTracker(paths[4], ramp_tcfg),
        PathTracker(paths[5], pipe_tcfg),
    ]
    regime_ids = [0, 0, 7, 2, 0, 1]

    env.c.wall_cfg.zero_()
    env.c.wall_cfg[:, 1:3] = 1e6
    env.c.wall_cfg[:, 3] = -1e6
    env.post_pipe_soil.zero_()
    env.post_pipe_soil[5] = True  # Scenario 5 exits straight onto outdoor rough gravel!
    env.c.ground_geom.zero_()
    for i in range(n):
        env.c.pipe_cfg[i] = torch.tensor(pipe_specs[i], device=device, dtype=env.dtype)
        env.regime_id[i] = regime_ids[i]

    # Scenario 4: +uphill_deg slope along -X travel direction -> z_g = -tan(theta) * x (climbing as x decreases!)
    slope_tan = math.tan(math.radians(float(uphill_deg)))
    env.c.ground_geom[4, 0] = -slope_tan
    m_up = torch.zeros(n, device=device, dtype=torch.bool)
    m_up[4] = True
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(torch.ones(n, device=device, dtype=torch.bool))
    env.c.align_pose_to_ground(m_up)

    if env.include_path_obs:
        env.path_active.fill_(False)
        env.path_history.zero_()

    rng = np.random.default_rng(int(seed))
    delay_q = [deque(maxlen=max(1, int(loc_delay_steps) + 1)) for _ in range(n)]
    nom_mu = float(env.c.wheel_mu[3, 0, 0].item())

    # Initial tracker step
    inv_hp = 2.0 / math.pi
    for i in range(n):
        pos0, psi0 = robot_pose_2d(env.c.x[i, :10], head_weight=trackers[i].cfg.head_weight)
        for _ in range(delay_q[i].maxlen):
            delay_q[i].append((pos0.copy(), float(psi0)))
        cmd0, d0 = trackers[i].step(pos0, float(psi0))
        env.cmd[i] = torch.from_numpy(cmd0).to(device=device, dtype=env.dtype)
        if env.include_path_obs:
            env.path_history[i] = torch.tensor(
                [
                    max(-2.0, min(2.0, d0['cte_m'] / 0.15)),
                    max(-2.0, min(2.0, d0['heading_err_rad'] * inv_hp)),
                    max(-2.0, min(2.0, d0['lookahead_heading_err_rad'] * inv_hp)),
                    1.0,
                ],
                device=device, dtype=torch.float32,
            )[None, :]

    _, _, _, _, pkt = env._read_sensors(torch.ones(n, device=device, dtype=torch.bool))
    env.history.copy_(env._build_frame(pkt)[:, None, :])
    obs = env._pack_obs(env.history.clone())

    steps = round(seconds / task.policy_dt_s)
    cte_hist = np.empty((steps, n), dtype=np.float64)
    herr_hist = np.empty((steps, n), dtype=np.float64)
    prog_hist = np.empty((steps, n), dtype=np.float64)
    vx_hist = np.empty((steps, n), dtype=np.float64)
    est_vx_hist = np.empty((steps, n), dtype=np.float64)
    wall_hist = np.empty((steps, n), dtype=np.float64)
    slip_hist = np.empty((steps, n), dtype=np.float64)
    mu_hist = np.full((steps, n), nom_mu, dtype=np.float64)
    blackout_hist = np.zeros((steps, n), dtype=np.bool_)
    in_pipe_hist = np.zeros((steps, n), dtype=np.bool_)
    failed = np.zeros(n, dtype=np.bool_)
    x_rec = torch.empty((steps, n, env.c.D, 7), device=device, dtype=torch.float32) if save_traj else None

    vx_sc = max(0.05, task.vx_max_mm_s * 1e-3)
    wz_sc = max(0.10, task.wz_max_rad_s)
    vx_scale_mm = max(50.0, task.vx_max_mm_s)
    gravel_applied = False

    with torch.no_grad():
        for k in range(steps):
            if x_rec is not None:
                x_rec[k].copy_(env.c.x.float())

            # Scenario 3: Oil-slick friction drop inside mid-bend arc s in [0.55, 1.35] m
            head_oil = env.c.x[3, 9, :2].cpu().numpy()
            s_oil, _ = pipe_arc_progress_np(head_oil, sp_oil)
            in_oil = (0.55 <= s_oil <= 1.35)
            cur_mu_oil = float(oil_mu) if in_oil else nom_mu
            env.c.wheel_mu[3].fill_(cur_mu_oil)
            if hasattr(env.c, 'sync_env_params'):
                m_oil = torch.zeros(n, device=device, dtype=torch.bool)
                m_oil[3] = True
                env.c.sync_env_params(m_oil)
            mu_hist[k, 3] = cur_mu_oil

            # Scenario 5: Switch terrain to rough outdoor gravel + surface undulations once exited pipe!
            if (not gravel_applied) and bool(env.has_exited_pipe[5].item()):
                m_g = torch.zeros(n, device=device, dtype=torch.bool)
                m_g[5] = True
                env._apply_terrain_ids(m_g, torch.full((n,), 3, device=device, dtype=torch.long))  # gravel
                env.c.ground_geom[5] = torch.tensor([0.025, -0.020, 0.010, 22.0, 22.0], device=device, dtype=env.dtype)
                if hasattr(env.c, 'sync_env_params'):
                    env.c.sync_env_params(m_g)
                gravel_applied = True

            # Compute tracker commands & localization degradation per scenario
            for i in range(n):
                pos_true, psi_true = robot_pose_2d(env.c.x[i, :10], head_weight=trackers[i].cfg.head_weight)

                # Always evaluate true CTE/progress on true pose for honest ground-truth logging
                # (we update tracker using measured pose, then compute true cte against nearest waypoint)
                if i in (0, 1):
                    # Noisy + delayed external localization
                    pos_meas = pos_true + rng.normal(0.0, loc_sigma_xy_m, size=2)
                    psi_meas = float(psi_true + rng.normal(0.0, math.radians(loc_sigma_psi_deg)))
                    delay_q[i].append((pos_meas, psi_meas))
                    pos_in, psi_in = delay_q[i][0]
                    cmd_i, d_i = trackers[i].step(pos_in, psi_in)
                    path_act_i = 1.0 if cmd_i[2] < 0.5 else 0.0
                elif i == 2:
                    # Blackout handover: external localization available in approach & exit, LOST inside opaque Z-duct!
                    head_z = env.c.x[2, 9, :2].cpu().numpy()
                    s_z, s_z_tot = pipe_arc_progress_np(head_z, sp_z_off)
                    is_blackout = (0.18 <= s_z <= s_z_tot - 0.15)
                    blackout_hist[k, 2] = is_blackout
                    cmd_i, d_i = trackers[2].step(pos_true, float(psi_true))
                    if is_blackout:
                        # Vision/localization lost -> graceful handover to pure-proprioceptive blind mode!
                        cmd_i = np.array([min(vx_nom, 0.115), 0.0, 0.0], dtype=np.float32)
                        path_act_i = 0.0
                    else:
                        path_act_i = 1.0
                else:
                    # Scenarios 3, 4, 5: pipe centerline guidance (with mild 5 mm sensor noise)
                    pos_meas = pos_true + rng.normal(0.0, 0.005, size=2)
                    psi_meas = float(psi_true + rng.normal(0.0, math.radians(1.2)))
                    cmd_i, d_i = trackers[i].step(pos_meas, psi_meas)
                    path_act_i = 1.0

                # Compute exact ground-truth CTE against path for honest metrics
                wp = paths[i].waypoints
                d2 = np.sum((wp - pos_true[None, :]) ** 2, axis=1)
                idx_t = int(np.argmin(d2))
                tn = paths[i].tangents[idx_t]
                cte_true = float(tn[0] * (pos_true[1] - wp[idx_t, 1]) - tn[1] * (pos_true[0] - wp[idx_t, 0]))
                psi_t = math.atan2(float(tn[1]), float(tn[0]))
                herr_true = (psi_t - float(psi_true) + math.pi) % (2.0 * math.pi) - math.pi

                cte_hist[k, i] = cte_true
                herr_hist[k, i] = herr_true
                prog_hist[k, i] = d_i['progress_pct']

                env.cmd[i] = torch.from_numpy(cmd_i).to(device=device, dtype=env.dtype)
                if env.include_path_obs:
                    obs[i, -1, -7] = float(cmd_i[0] / vx_sc)
                    obs[i, -1, -6] = float(cmd_i[1] / wz_sc)
                    obs[i, -1, -5] = float(cmd_i[2])
                    pf_i = torch.tensor(
                        [
                            max(-2.0, min(2.0, d_i['cte_m'] / 0.15)) * path_act_i,
                            max(-2.0, min(2.0, d_i['heading_err_rad'] * inv_hp)) * path_act_i,
                            max(-2.0, min(2.0, d_i['lookahead_heading_err_rad'] * inv_hp)) * path_act_i,
                            path_act_i,
                        ],
                        device=device, dtype=torch.float32,
                    )
                    obs[i, -1, -4:] = pf_i
                    env.path_history[i, -1, :].copy_(pf_i)
                else:
                    obs[i, -1, -3] = float(cmd_i[0] / vx_sc)
                    obs[i, -1, -2] = float(cmd_i[1] / wz_sc)
                    obs[i, -1, -1] = float(cmd_i[2])

            act, est_p = model.action_with_estimate(obs)
            obs, _, _, _, term, _, _, _, info = env.step(act)
            failed |= term.cpu().numpy()

            vx_hist[k] = info['body_vel'][:, 0].cpu().numpy() * 1000.0
            est_vx_hist[k] = est_p[:, 0].cpu().numpy() * vx_scale_mm
            wall_hist[k] = info['wall_mean_n'].cpu().numpy()
            slip_hist[k] = info['slip'].cpu().numpy() * 1000.0
            in_pipe_hist[k] = info['in_pipe'].cpu().numpy()

    p_end = env.c.x[:, :10, :3].cpu().numpy()
    results = []
    for i, nm in enumerate(FIELD_SCENARIOS):
        row = {
            'track': nm,
            'failed': bool(failed[i]),
            'progress_pct': round(float(prog_hist[-1, i]), 1),
            'mean_cte_mm': round(float(np.abs(cte_hist[:, i]).mean() * 1000.0), 1),
            'max_cte_mm': round(float(np.abs(cte_hist[:, i]).max() * 1000.0), 1),
            'mean_heading_err_deg': round(float(np.abs(herr_hist[:, i]).mean() * (180.0 / math.pi)), 1),
            'mean_vx_mm_s': round(float(vx_hist[steps // 8:, i].mean()), 1),
            'est_vx_mae_mm_s': round(float(np.abs(est_vx_hist[steps // 8:, i] - vx_hist[steps // 8:, i]).mean()), 1),
            'mean_wall_n': round(float(wall_hist[steps // 8:, i].mean()), 2),
            'mean_slip_mm_s': round(float(slip_hist[steps // 8:, i].mean()), 1),
        }
        if int(round(pipe_specs[i][0])) > 0:
            s_h, s_t = pipe_arc_progress_np(p_end[i, 9, :2], pipe_specs[i])
            row['pipe_head_arc_pct'] = round(100.0 * s_h / max(s_t, 1e-6), 1)
        if i == 2:
            row['blackout_pct'] = round(float(blackout_hist[:, 2].mean() * 100.0), 1)
        if i == 3:
            oil_m = mu_hist[:, 3] < (nom_mu - 0.1)
            row['oil_zone_vx_mm_s'] = round(float(vx_hist[oil_m, 3].mean()), 1) if oil_m.any() else None
            row['oil_zone_slip_mm_s'] = round(float(slip_hist[oil_m, 3].mean()), 1) if oil_m.any() else None
        if i == 4:
            row['climb_height_mm'] = round(float((p_end[4, :, 2].mean() - 0.133) * 1000.0), 1)
        if i == 5:
            pst = (~in_pipe_hist[:, 5]) & (np.arange(steps) > steps // 3)
            row['post_pipe_gravel_vx_mm_s'] = round(float(vx_hist[pst, 5].mean()), 1) if pst.any() else None
        results.append(row)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'checkpoint': str(ckpt_path),
        'rollout': int(ckpt.get('rollout', -1)),
        'include_path_obs': bool(env.include_path_obs),
        'seconds': seconds,
        'loc_sigma_xy_mm': round(loc_sigma_xy_m * 1000.0, 1),
        'loc_sigma_psi_deg': loc_sigma_psi_deg,
        'loc_delay_ms': round(loc_delay_steps * task.policy_dt_s * 1000.0, 1),
        'oil_mu': oil_mu,
        'uphill_deg': uphill_deg,
        'results': results,
    }
    (out_dir / 'eval_field_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if x_rec is not None:
        max_wp = max(p.waypoints.shape[0] for p in paths)
        wp_pad = np.zeros((n, max_wp, 2), dtype=np.float32)
        wp_len = np.zeros((n,), dtype=np.int32)
        for i, p in enumerate(paths):
            m_i = p.waypoints.shape[0]
            wp_pad[i, :m_i] = p.waypoints.astype(np.float32)
            wp_len[i] = m_i
        np.savez_compressed(
            out_dir / 'eval_field_traj.npz',
            x=x_rec.cpu().numpy(),
            cte_m=cte_hist,
            heading_err_rad=herr_hist,
            progress_pct=prog_hist,
            vx_mm_s=vx_hist,
            est_vx_mm_s=est_vx_hist,
            wall_n=wall_hist,
            slip_mm_s=slip_hist,
            mu_eff=mu_hist,
            blackout=blackout_hist,
            in_pipe=in_pipe_hist,
            path_waypoints=wp_pad,
            path_lengths=wp_len,
            pipe_specs=np.asarray(pipe_specs, dtype=np.float32),
            ground_geom=env.c.ground_geom.cpu().numpy(),
            track_names=np.asarray(FIELD_SCENARIOS),
            mounts=env.c.mounts.cpu().numpy(),
            anchors=env.c.anchors.cpu().numpy(),
            guides=env.c.guides.cpu().numpy(),
            fps=round(1.0 / task.policy_dt_s),
            uphill_deg=float(uphill_deg),
        )
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Realistic industrial + outdoor field stress-test evaluator')
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=34.0)
    p.add_argument('--plate-solver', choices=('rom_cuda', 'rom_torch', 'rom_rust', 'fused_cuda', 'segment_lu'), default='rom_cuda')
    p.add_argument('--loc-sigma-xy-mm', type=float, default=12.0)
    p.add_argument('--loc-sigma-psi-deg', type=float, default=3.0)
    p.add_argument('--loc-delay-steps', type=int, default=1)
    p.add_argument('--oil-mu', type=float, default=0.25)
    p.add_argument('--uphill-deg', type=float, default=6.0)
    p.add_argument('--save-traj', action='store_true')
    args = p.parse_args(argv)
    res = evaluate_realistic_field(
        args.checkpoint, args.out, seconds=args.seconds, plate_solver=args.plate_solver,
        loc_sigma_xy_m=args.loc_sigma_xy_mm * 1e-3, loc_sigma_psi_deg=args.loc_sigma_psi_deg,
        loc_delay_steps=args.loc_delay_steps, oil_mu=args.oil_mu, uphill_deg=args.uphill_deg,
        save_traj=args.save_traj,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
