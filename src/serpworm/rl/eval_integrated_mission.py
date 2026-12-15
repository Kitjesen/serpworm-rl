"""Continuous 5-stage (~8.9 m) integrated industrial-to-outdoor mission benchmark.

Single uninterrupted closed-loop rollout (zero teleport / zero reset) chaining:
  Stage 1 : Industrial concrete workshop S-curve obstacle slalom (noisy + 100 ms delayed vision)
  Stage 2 : Pipe #1 — Industrial 60-deg S-curve bend with mid-pipe oil-slick friction drop (mu: 0.68 -> 0.25)
  Stage 3 : Outdoor undulating grass inspection corridor (seamless terrain switch after Pipe #1 exit)
  Stage 4 : Pipe #2 — Off-center (+15 mm) industrial Z-duct with vision BLACKOUT pure-proprioceptive handover
  Stage 5 : Outdoor undulating rough gravel yard -> precise automatic stop lock at final goal pad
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
    path_from_pipe_cfg,
    path_from_waypoints,
    robot_pose_2d,
)
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import (
    make_scurve_pipe,
    make_z_duct,
    pipe_arc_progress_np,
)
from serpworm.rl.world_model import build_autonomous_model_from_ckpt

__all__ = ['STAGE_NAMES', 'build_mission_geometry', 'evaluate_integrated_mission', 'main']

STAGE_NAMES = (
    '1_workshop_slalom',
    '2_oil_scurve_pipe',
    '3_outdoor_grass',
    '4_blackout_z_duct',
    '5_outdoor_gravel_goal',
)


def build_mission_geometry() -> dict:
    """Return exact continuous 5-stage geometry (pipes, obstacles, combined PresetPath, stage boundaries)."""
    # Pipe 1: S-curve industrial bend entering at (-2.40, 0.0), exiting at (-4.240, +0.560) along -X
    pipe1 = make_scurve_pipe(
        x_entry=-2.40, x_bend=-2.65, R_bend=0.56, bend_angle_deg=60.0,
        r_in=0.125, bend_sgn=+1.0, L_exit=0.62, y0=0.0,
    )
    phi1 = math.radians(60.0)
    dx1 = 0.56 * math.sin(phi1)
    dy1 = 0.56 * (1.0 - math.cos(phi1))
    p1_exit_x = -2.65 - 2.0 * dx1 - 0.62        # -4.2399 m
    p1_exit_y = 2.0 * dy1                        # +0.5600 m

    # Pipe 2: Off-center (+15 mm) industrial Z-duct entering at (-5.65, +0.575), exiting at (-6.83, +1.255) along -X
    p2_y0 = p1_exit_y + 0.015
    pipe2 = make_z_duct(
        x_entry=-5.65, x_corner=-6.05, L_mid=0.68, width=0.264, height=0.250,
        bend_sgn=+1.0, L_exit=0.78, y0=p2_y0, r_fillet=0.008,
    )
    p2_exit_x = -6.05 - 0.78                     # -6.8300 m
    p2_exit_y = p2_y0 + 0.68                     # +1.2550 m

    # Build exact C1 piecewise path chaining all 5 stages seamlessly
    p_s1 = path_from_waypoints(
        [(-0.45, 0.0), (-0.82, 0.0), (-1.25, +0.34), (-1.62, +0.34), (-2.06, 0.0), (-2.40, 0.0)],
        corner_radius=0.22, ds=0.01,
    )
    p_p1 = path_from_pipe_cfg(pipe1, start_xy=None, exit_extend_m=0.0, ds=0.01)
    p_s3 = path_from_waypoints(
        [(p1_exit_x, p1_exit_y), (-4.70, p1_exit_y + 0.08), (-5.20, p1_exit_y - 0.04), (-5.58, p2_y0), (-5.65, p2_y0)],
        corner_radius=0.20, ds=0.01,
    )
    p_p2 = path_from_pipe_cfg(pipe2, start_xy=None, exit_extend_m=0.0, ds=0.01)
    p_s5 = path_from_waypoints(
        [(p2_exit_x, p2_exit_y), (-7.28, p2_exit_y), (-7.72, p2_exit_y - 0.24), (-8.25, p2_exit_y - 0.24)],
        corner_radius=0.22, ds=0.01,
    )

    all_pts = np.vstack((p_s1.waypoints, p_p1.waypoints[1:], p_s3.waypoints[1:], p_p2.waypoints[1:], p_s5.waypoints[1:]))
    mission_path: PresetPath = path_from_waypoints(all_pts, name='integrated_mission', ds=0.01, smooth_kappa_window=11)

    # Physical/visual workshop & outdoor obstacles (placed cleanly outside worm envelope, dramatic slalom clearance!)
    obstacles = [
        # (name, kind, x, y, rx, ry, h)
        ('obs_crate_1', 'crate', -1.18, -0.04, 0.11, 0.11, 0.26),
        ('obs_bollard_2', 'bollard', -1.90, +0.36, 0.10, 0.10, 0.34),
        ('obs_stack_3', 'crate', -4.92, p1_exit_y - 0.32, 0.14, 0.12, 0.24),
        ('obs_rock_4', 'boulder', -7.48, p2_exit_y + 0.24, 0.14, 0.12, 0.20),
        ('obs_rock_5', 'boulder', -7.85, p2_exit_y - 0.56, 0.13, 0.11, 0.18),
    ]

    return {
        'pipe1': pipe1,
        'pipe2': pipe2,
        'p1_exit': (p1_exit_x, p1_exit_y),
        'p2_exit': (p2_exit_x, p2_exit_y),
        'mission_path': mission_path,
        'obstacles': obstacles,
    }


def evaluate_integrated_mission(
    ckpt_path: Path,
    out_dir: Path,
    *,
    seconds: float = 115.0,
    plate_solver: str = 'rom_cuda',
    rom_tangent_interval: int = 4,
    loc_sigma_xy_m: float = 0.010,
    loc_sigma_psi_deg: float = 2.5,
    loc_delay_steps: int = 1,
    oil_mu: float = 0.25,
    seed: int = 42,
    save_traj: bool = True,
) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hw_fields = {f.name for f in dc_fields(HardwareConfig)}
    hw = HardwareConfig(**{k: v for k, v in ckpt['hardware'].items() if k in hw_fields})
    hw.strip_node_contact = True
    t_fields = {f.name for f in dc_fields(AutonomousTaskConfig)}
    td = {k: v for k, v in ckpt['task'].items() if k in t_fields}
    td['episode_seconds'] = seconds + 10.0
    td['command_switch_s'] = 1e6
    td['diverse_v8'] = True
    td['include_path_obs'] = bool(ckpt.get('include_path_obs', td.get('include_path_obs', False)))
    task = AutonomousTaskConfig(**td)

    geom = build_mission_geometry()
    pipe1, pipe2 = geom['pipe1'], geom['pipe2']
    p1_ex_x, p1_ex_y = geom['p1_exit']
    p2_ex_x, p2_ex_y = geom['p2_exit']
    mpath: PresetPath = geom['mission_path']

    eff_solver = plate_solver if (device == 'cuda' or plate_solver in ('rom_torch', 'rom_rust', 'segment_lu')) else 'segment_lu'
    env = AutonomousPhaseEnv(
        n=1, hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
        device=device, plate_solver=eff_solver,
        noise=True, forced_regime=0, rom_tangent_interval=rom_tangent_interval,
    )
    model = build_autonomous_model_from_ckpt(ckpt, device=device)

    env.c.wall_cfg.zero_()
    env.c.wall_cfg[:, 1:3] = 1e6
    env.c.wall_cfg[:, 3] = -1e6
    env.post_pipe_soil.zero_()
    env.c.ground_geom.zero_()
    # Start with Pipe #1 active
    env.c.pipe_cfg[0] = torch.tensor(pipe1, device=device, dtype=env.dtype)
    env.regime_id[0] = 3
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(torch.ones(1, device=device, dtype=torch.bool))
    if env.include_path_obs:
        env.path_active.fill_(False)
        env.path_history.zero_()

    vx_nom = min(0.125, 0.92 * task.vx_max_mm_s * 1e-3)
    wz_max = float(task.wz_max_rad_s)
    tcfg = PathTrackerConfig(
        vx_nom_m_s=vx_nom,
        vx_min_m_s=max(0.060, 0.50 * vx_nom),
        wz_max_rad_s=wz_max,
        lookahead_m=0.28,
        k_psi=1.05,
        k_cte=1.05,
        k_ff=0.90,
        k_curv_slow=0.12,
        head_weight=0.52,
        goal_tol_m=0.09,
        stop_at_goal=True,
    )
    tracker = PathTracker(mpath, tcfg)

    rng = np.random.default_rng(int(seed))
    delay_q = deque(maxlen=max(1, int(loc_delay_steps) + 1))
    nom_mu = float(env.c.wheel_mu[0, 0, 0].item())

    pos0, psi0 = robot_pose_2d(env.c.x[0, :10], head_weight=tcfg.head_weight)
    for _ in range(delay_q.maxlen):
        delay_q.append((pos0.copy(), float(psi0)))
    cmd0, d0 = tracker.step(pos0, float(psi0))
    env.cmd[0] = torch.from_numpy(cmd0).to(device=device, dtype=env.dtype)
    inv_hp = 2.0 / math.pi
    if env.include_path_obs:
        env.path_history[0] = torch.tensor(
            [
                max(-2.0, min(2.0, d0['cte_m'] / 0.15)),
                max(-2.0, min(2.0, d0['heading_err_rad'] * inv_hp)),
                max(-2.0, min(2.0, d0['lookahead_heading_err_rad'] * inv_hp)),
                1.0,
            ],
            device=device, dtype=torch.float32,
        )[None, :]

    _, _, _, _, pkt = env._read_sensors(torch.ones(1, device=device, dtype=torch.bool))
    env.history.copy_(env._build_frame(pkt)[:, None, :])
    obs = env._pack_obs(env.history.clone())

    steps = round(seconds / task.policy_dt_s)
    x_rec = torch.empty((steps, env.c.D, 7), device=device, dtype=torch.float32) if save_traj else None
    stage_hist = np.zeros(steps, dtype=np.int32)
    cte_hist = np.zeros(steps, dtype=np.float64)
    herr_hist = np.zeros(steps, dtype=np.float64)
    prog_hist = np.zeros(steps, dtype=np.float64)
    vx_hist = np.zeros(steps, dtype=np.float64)
    est_vx_hist = np.zeros(steps, dtype=np.float64)
    wall_hist = np.zeros(steps, dtype=np.float64)
    slip_hist = np.zeros(steps, dtype=np.float64)
    mu_hist = np.full(steps, nom_mu, dtype=np.float64)
    blackout_hist = np.zeros(steps, dtype=np.bool_)
    active_pipe_id = 1
    terrain_state = 'hard'
    failed = False
    arrive_step = -1

    vx_sc = max(0.05, task.vx_max_mm_s * 1e-3)
    wz_sc = max(0.10, task.wz_max_rad_s)
    vx_scale_mm = max(50.0, task.vx_max_mm_s)
    m_all = torch.ones(1, device=device, dtype=torch.bool)

    with torch.no_grad():
        for k in range(steps):
            if x_rec is not None:
                x_rec[k].copy_(env.c.x[0].float())

            p_head = env.c.x[0, 9, :2].cpu().numpy()
            p_tail = env.c.x[0, 0, :2].cpu().numpy()
            p_mid = env.c.x[0, 4:6, :2].mean(dim=0).cpu().numpy()
            hx, tx = float(p_head[0]), float(p_tail[0])

            # Seamless hot-swap from Pipe #1 -> Pipe #2 once tail fully clears Pipe #1 exit!
            if active_pipe_id == 1 and tx < (p1_ex_x - 0.08):
                env.c.pipe_cfg[0] = torch.tensor(pipe2, device=device, dtype=env.dtype)
                env.regime_id[0] = 7
                active_pipe_id = 2
                if hasattr(env.c, 'sync_env_params'):
                    env.c.sync_env_params(torch.ones(1, device=device, dtype=torch.bool))

            # Determine active mission stage & physical terrain / oil slick / vision blackout
            if hx > -2.38:
                stg = 0  # Stage 1: Workshop slalom
            elif active_pipe_id == 1 and tx >= (p1_ex_x - 0.06):
                stg = 1  # Stage 2: Pipe #1 (S-curve + oil slick)
            elif hx > -5.60:
                stg = 2  # Stage 3: Outdoor undulating grass corridor
            elif tx >= (p2_ex_x - 0.06):
                stg = 3  # Stage 4: Pipe #2 (Off-center Z-duct + vision blackout)
            else:
                stg = 4  # Stage 5: Outdoor rough gravel yard -> goal pad
            stage_hist[k] = stg

            # Terrain transitions (strictly flat inside pipes so pipe walls align cleanly!)
            want_terr = 'hard'
            if stg == 2 and hx > -5.18:
                want_terr = 'grass'
            elif stg == 4:
                want_terr = 'gravel'
            if want_terr != terrain_state:
                if want_terr == 'hard':
                    env._apply_terrain_ids(m_all, torch.tensor([0], device=device, dtype=torch.long))
                    env.c.ground_geom[0].zero_()
                elif want_terr == 'grass':
                    env._apply_terrain_ids(m_all, torch.tensor([4], device=device, dtype=torch.long))
                    env.c.ground_geom[0] = torch.tensor([0.0, 0.0, 0.008, 12.0, 12.0], device=device, dtype=env.dtype)
                elif want_terr == 'gravel':
                    env._apply_terrain_ids(m_all, torch.tensor([3], device=device, dtype=torch.long))
                    env.c.ground_geom[0] = torch.tensor([0.012, -0.010, 0.009, 20.0, 20.0], device=device, dtype=env.dtype)
                if hasattr(env.c, 'sync_env_params'):
                    env.c.sync_env_params(m_all)
                terrain_state = want_terr

            # Oil-slick friction drop inside Pipe #1 mid-section
            cur_mu = float(env.c.wheel_mu[0, 0, 0].item())
            if stg == 1:
                s1, _ = pipe_arc_progress_np(p_head, pipe1)
                cur_mu = float(oil_mu) if (0.65 <= s1 <= 1.35) else nom_mu
                env.c.wheel_mu[0].fill_(cur_mu)
                if hasattr(env.c, 'sync_env_params'):
                    env.c.sync_env_params(m_all)
            elif terrain_state == 'hard':
                env.c.wheel_mu[0].fill_(nom_mu)
                cur_mu = nom_mu
                if hasattr(env.c, 'sync_env_params'):
                    env.c.sync_env_params(m_all)
            mu_hist[k] = cur_mu

            # Pose measurement & localization mode per stage
            pos_true, psi_true = robot_pose_2d(env.c.x[0, :10], head_weight=tcfg.head_weight)
            is_blackout = False
            if stg == 3:
                s2, s2_tot = pipe_arc_progress_np(p_head, pipe2)
                is_blackout = (0.18 <= s2 <= s2_tot - 0.14)
            blackout_hist[k] = is_blackout

            if stg == 0:
                pos_m = pos_true + rng.normal(0.0, loc_sigma_xy_m, size=2)
                psi_m = float(psi_true + rng.normal(0.0, math.radians(loc_sigma_psi_deg)))
                delay_q.append((pos_m, psi_m))
                pos_in, psi_in = delay_q[0]
            else:
                pos_in = pos_true + rng.normal(0.0, 0.005, size=2)
                psi_in = float(psi_true + rng.normal(0.0, math.radians(1.2)))
                delay_q.append((pos_in, psi_in))

            cmd_i, d_i = tracker.step(pos_in, psi_in)
            if tracker.arrived and arrive_step < 0:
                arrive_step = k

            if is_blackout:
                cmd_i = np.array([min(vx_nom, 0.115), 0.0, 0.0], dtype=np.float32)
                path_act = 0.0
            else:
                path_act = 1.0 if cmd_i[2] < 0.5 else 0.0

            # Honest ground-truth CTE against combined mission path
            d2 = np.sum((mpath.waypoints - pos_true[None, :]) ** 2, axis=1)
            idx_t = int(np.argmin(d2))
            tn = mpath.tangents[idx_t]
            cte_true = float(tn[0] * (pos_true[1] - mpath.waypoints[idx_t, 1]) - tn[1] * (pos_true[0] - mpath.waypoints[idx_t, 0]))
            psi_t = math.atan2(float(tn[1]), float(tn[0]))
            herr_true = (psi_t - float(psi_true) + math.pi) % (2.0 * math.pi) - math.pi

            cte_hist[k] = cte_true
            herr_hist[k] = herr_true
            prog_hist[k] = d_i['progress_pct']

            env.cmd[0] = torch.from_numpy(cmd_i).to(device=device, dtype=env.dtype)
            if env.include_path_obs:
                obs[0, -1, -7] = float(cmd_i[0] / vx_sc)
                obs[0, -1, -6] = float(cmd_i[1] / wz_sc)
                obs[0, -1, -5] = float(cmd_i[2])
                pf_i = torch.tensor(
                    [
                        max(-2.0, min(2.0, d_i['cte_m'] / 0.15)) * path_act,
                        max(-2.0, min(2.0, d_i['heading_err_rad'] * inv_hp)) * path_act,
                        max(-2.0, min(2.0, d_i['lookahead_heading_err_rad'] * inv_hp)) * path_act,
                        path_act,
                    ],
                    device=device, dtype=torch.float32,
                )
                obs[0, -1, -4:] = pf_i
                env.path_history[0, -1, :].copy_(pf_i)
            else:
                obs[0, -1, -3] = float(cmd_i[0] / vx_sc)
                obs[0, -1, -2] = float(cmd_i[1] / wz_sc)
                obs[0, -1, -1] = float(cmd_i[2])

            act, est_p = model.action_with_estimate(obs)
            obs, _, _, _, term, _, _, _, info = env.step(act)
            if bool(term[0].item()):
                failed = True

            vx_hist[k] = float(info['body_vel'][0, 0].item() * 1000.0)
            est_vx_hist[k] = float(est_p[0, 0].item() * vx_scale_mm)
            wall_hist[k] = float(info['wall_mean_n'][0].item())
            slip_hist[k] = float(info['slip'][0].item() * 1000.0)

    # Summarize per-stage metrics
    stage_rows = []
    for sid, sname in enumerate(STAGE_NAMES):
        m = (stage_hist == sid)
        if sid == 4 and arrive_step > 0:
            m_move = m & (np.arange(steps) <= arrive_step)
        else:
            m_move = m
        if not m.any():
            continue
        ts_idx = np.where(m)[0]
        stage_rows.append({
            'stage_id': sid + 1,
            'stage': sname,
            't_start_s': round(float(ts_idx[0] * task.policy_dt_s), 1),
            't_end_s': round(float(ts_idx[-1] * task.policy_dt_s), 1),
            'duration_s': round(float((ts_idx[-1] - ts_idx[0] + 1) * task.policy_dt_s), 1),
            'mean_vx_mm_s': round(float(vx_hist[m_move].mean()), 1) if m_move.any() else 0.0,
            'est_vx_mae_mm_s': round(float(np.abs(est_vx_hist[m_move] - vx_hist[m_move]).mean()), 1) if m_move.any() else 0.0,
            'mean_cte_mm': round(float(np.abs(cte_hist[m_move]).mean() * 1000.0), 1) if m_move.any() else 0.0,
            'max_cte_mm': round(float(np.abs(cte_hist[m_move]).max() * 1000.0), 1) if m_move.any() else 0.0,
            'mean_wall_n': round(float(wall_hist[m_move].mean()), 2) if m_move.any() else 0.0,
            'mean_slip_mm_s': round(float(slip_hist[m_move].mean()), 1) if m_move.any() else 0.0,
            'blackout_pct': round(float(blackout_hist[m].mean() * 100.0), 1),
        })

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'checkpoint': str(ckpt_path),
        'rollout': int(ckpt.get('rollout', -1)),
        'include_path_obs': bool(env.include_path_obs),
        'total_path_len_m': round(mpath.total_length_m, 3),
        'seconds': seconds,
        'arrived': bool(tracker.arrived),
        'arrive_time_s': round(float(arrive_step * task.policy_dt_s), 1) if arrive_step >= 0 else None,
        'progress_pct': round(float(prog_hist[-1]), 1),
        'failed': bool(failed),
        'overall_mean_cte_mm': round(float(np.abs(cte_hist[: arrive_step if arrive_step > 0 else steps]).mean() * 1000.0), 1),
        'overall_mean_vx_mm_s': round(float(vx_hist[: arrive_step if arrive_step > 0 else steps].mean()), 1),
        'stages': stage_rows,
    }
    (out_dir / 'integrated_mission_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if x_rec is not None:
        np.savez_compressed(
            out_dir / 'integrated_mission_traj.npz',
            x=x_rec.cpu().numpy(),
            stage=stage_hist,
            cte_m=cte_hist,
            heading_err_rad=herr_hist,
            progress_pct=prog_hist,
            vx_mm_s=vx_hist,
            est_vx_mm_s=est_vx_hist,
            wall_n=wall_hist,
            slip_mm_s=slip_hist,
            mu_eff=mu_hist,
            blackout=blackout_hist,
            path_waypoints=mpath.waypoints.astype(np.float32),
            pipe1=np.asarray(pipe1, dtype=np.float32),
            pipe2=np.asarray(pipe2, dtype=np.float32),
            p1_exit=np.asarray(geom['p1_exit'], dtype=np.float32),
            p2_exit=np.asarray(geom['p2_exit'], dtype=np.float32),
            mounts=env.c.mounts.cpu().numpy(),
            anchors=env.c.anchors.cpu().numpy(),
            guides=env.c.guides.cpu().numpy(),
            fps=round(1.0 / task.policy_dt_s),
            arrive_step=int(arrive_step),
        )
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Continuous 5-stage 8.9m integrated industrial-to-outdoor mission')
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=115.0)
    p.add_argument('--plate-solver', choices=('rom_cuda', 'rom_torch', 'rom_rust', 'fused_cuda', 'segment_lu'), default='rom_cuda')
    p.add_argument('--save-traj', action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    res = evaluate_integrated_mission(
        args.checkpoint, args.out, seconds=args.seconds,
        plate_solver=args.plate_solver, save_traj=args.save_traj,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
