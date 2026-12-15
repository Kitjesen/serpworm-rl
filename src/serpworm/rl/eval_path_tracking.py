"""Preset-path & trajectory tracking benchmark for trained autonomous SerpWorm-RL policies.

Plugs the high-level ``BatchPathTracker`` (Pure-Pursuit + Stanley + curvature feedforward)
directly on top of any trained low-level velocity-tracking checkpoint (EstNet or FlexWM),
evaluating both open-floor preset trajectories (S-curve, U-turn, Z-path, figure-8) and
path-guided pipes (L90 left/right, Z2L left/right/off-center, 180-deg U-turn).
"""
from __future__ import annotations

import argparse
from dataclasses import fields as dc_fields
import json
import math
from pathlib import Path
import numpy as np
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.control.path_tracker import (
    BatchPathTracker,
    PathTrackerConfig,
    PresetPath,
    make_figure8_path,
    make_scurve_path,
    make_uturn_path,
    make_z_path,
    path_from_pipe_cfg,
)
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import (
    make_off_pipe,
    make_right_angle_duct,
    make_uturn_pipe,
    make_z_duct,
    pipe_arc_progress_np,
)
from serpworm.rl.world_model import build_autonomous_model_from_ckpt

__all__ = ['evaluate_path_tracking', 'main']


def _build_path_scenarios(
    vx_nom: float,
    wz_max: float,
    suite: str = 'all',
) -> list[tuple[str, PresetPath, list[float], int, PathTrackerConfig]]:
    """Build deterministic preset-path scenarios: ``(name, path, pipe_cfg, regime_id, tracker_cfg)``."""
    base_cfg = PathTrackerConfig(
        vx_nom_m_s=vx_nom,
        vx_min_m_s=max(0.055, 0.48 * vx_nom),
        wz_max_rad_s=wz_max,
    )
    pipe_cfg_tr = PathTrackerConfig(
        vx_nom_m_s=vx_nom,
        vx_min_m_s=max(0.065, 0.55 * vx_nom),
        wz_max_rad_s=wz_max,
        lookahead_m=0.34,
        k_psi=0.95,
        k_cte=0.80,
        k_ff=0.85,
        k_curv_slow=0.12,
        head_weight=0.68,
        stop_at_goal=False,
    )
    off = make_off_pipe()

    open_scens = [
        ('open_scurve', make_scurve_path(length_m=3.0, amplitude_m=0.45, cycles=1.0), off, 0, base_cfg),
        ('open_uturn', make_uturn_path(straight_m=0.80, radius_m=0.65, turn_sgn=+1.0), off, 0, base_cfg),
        ('open_z_path', make_z_path(arm_in_m=0.80, mid_m=0.90, arm_out_m=0.95, turn_sgn=+1.0, corner_radius=0.25), off, 0, base_cfg),
        ('open_figure8', make_figure8_path(radius_m=0.80), off, 0, PathTrackerConfig(
            vx_nom_m_s=vx_nom, vx_min_m_s=max(0.045, 0.42 * vx_nom), wz_max_rad_s=wz_max, stop_at_goal=False
        )),
    ]

    sp_l_l = make_right_angle_duct(x_entry=-1.00, x_corner=-1.45, width=0.256, height=0.245, bend_sgn=+1.0, L_exit=1.10, r_fillet=0.008)
    sp_l_r = make_right_angle_duct(x_entry=-1.00, x_corner=-1.45, width=0.256, height=0.245, bend_sgn=-1.0, L_exit=1.10, r_fillet=0.008)
    sp_z_l = make_z_duct(x_entry=-1.00, x_corner=-1.42, L_mid=0.70, width=0.264, height=0.250, bend_sgn=+1.0, L_exit=0.95, r_fillet=0.008)
    sp_z_r = make_z_duct(x_entry=-1.00, x_corner=-1.42, L_mid=0.70, width=0.264, height=0.250, bend_sgn=-1.0, L_exit=0.95, r_fillet=0.008)
    sp_z_off = list(sp_z_l); sp_z_off[1] = +0.015
    sp_u = make_uturn_pipe(x_entry=-1.00, x_bend=-1.32, R_bend=0.54, r_in=0.126, bend_sgn=+1.0, L_exit=1.05)

    pipe_scens = [
        ('guided_L90_left', path_from_pipe_cfg(sp_l_l, name='guided_L90_left'), sp_l_l, 4, pipe_cfg_tr),
        ('guided_L90_right', path_from_pipe_cfg(sp_l_r, name='guided_L90_right'), sp_l_r, 4, pipe_cfg_tr),
        ('guided_Z2L_left', path_from_pipe_cfg(sp_z_l, name='guided_Z2L_left'), sp_z_l, 7, pipe_cfg_tr),
        ('guided_Z2L_right', path_from_pipe_cfg(sp_z_r, name='guided_Z2L_right'), sp_z_r, 7, pipe_cfg_tr),
        ('guided_Z2L_off15mm', path_from_pipe_cfg(sp_z_off, name='guided_Z2L_off15mm'), sp_z_off, 7, pipe_cfg_tr),
        ('guided_uturn_180', path_from_pipe_cfg(sp_u, name='guided_uturn_180'), sp_u, 5, pipe_cfg_tr),
    ]
    if suite == 'open':
        return open_scens
    if suite == 'pipes':
        return pipe_scens
    return open_scens + pipe_scens


def evaluate_path_tracking(
    ckpt_path: Path,
    out_dir: Path,
    *,
    seconds: float = 28.0,
    suite: str = 'all',
    plate_solver: str = 'rom_cuda',
    rom_tangent_interval: int = 4,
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

    vx_nom = min(0.125, 0.92 * task.vx_max_mm_s * 1e-3)
    scenarios = _build_path_scenarios(vx_nom=vx_nom, wz_max=float(task.wz_max_rad_s), suite=suite)
    n = len(scenarios)

    eff_solver = plate_solver if (device == 'cuda' or plate_solver in ('rom_torch', 'rom_rust', 'segment_lu')) else 'segment_lu'
    env = AutonomousPhaseEnv(
        n=n, hardware=hw, task=task, dr=DomainRandConfig(enabled=False),
        device=device, plate_solver=eff_solver,
        noise=False, forced_regime=0, rom_tangent_interval=rom_tangent_interval,
    )
    model = build_autonomous_model_from_ckpt(ckpt, device=device)

    env.c.wall_cfg.zero_()
    env.c.wall_cfg[:, 1:3] = 1e6
    env.c.wall_cfg[:, 3] = -1e6
    env.post_pipe_soil.zero_()
    for i, (_nm, _path, pspec, rid, _tcfg) in enumerate(scenarios):
        env.c.pipe_cfg[i] = torch.tensor(pspec, device=device, dtype=env.dtype)
        env.regime_id[i] = rid
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(torch.ones(n, device=device, dtype=torch.bool))

    tracker = BatchPathTracker([s[1] for s in scenarios], [s[4] for s in scenarios])
    cmd0, d0 = tracker.step_from_plates(env.c.x[:, :10], device=device, dtype=env.dtype)
    env.cmd.copy_(cmd0)
    if env.include_path_obs:
        env.path_active.fill_(False)
        inv_hp = 2.0 / math.pi
        pf0 = torch.tensor(
            np.stack((
                np.clip(d0['cte_m'] / 0.15, -2.0, 2.0),
                np.clip(d0['heading_err_rad'] * inv_hp, -2.0, 2.0),
                np.clip(d0['lookahead_heading_err_rad'] * inv_hp, -2.0, 2.0),
                np.ones(n, dtype=np.float64),
            ), axis=-1),
            device=device, dtype=torch.float32,
        )
        env.path_history.copy_(pf0[:, None, :])
    _, _, _, _, pkt = env._read_sensors(torch.ones(n, device=device, dtype=torch.bool))
    env.history.copy_(env._build_frame(pkt)[:, None, :])
    obs = env._pack_obs(env.history.clone())

    steps = round(seconds / task.policy_dt_s)
    cte_hist = np.empty((steps, n), dtype=np.float64)
    herr_hist = np.empty((steps, n), dtype=np.float64)
    prog_hist = np.empty((steps, n), dtype=np.float64)
    cmd_hist = np.empty((steps, n, 3), dtype=np.float32)
    vx_hist = np.empty((steps, n), dtype=np.float64)
    wall_hist = np.empty((steps, n), dtype=np.float64)
    failed = np.zeros(n, dtype=np.bool_)
    x_rec = torch.empty((steps, n, env.c.D, 7), device=device, dtype=torch.float32) if save_traj else None

    with torch.no_grad():
        for k in range(steps):
            if x_rec is not None:
                x_rec[k].copy_(env.c.x.float())
            cmd_k, diag_k = tracker.step_from_plates(env.c.x[:, :10], device=device, dtype=env.dtype)
            env.cmd.copy_(cmd_k)
            # Update latest frame's command (and optional 4D Plan-B path-lookahead) slot immediately!
            vx_sc = max(0.05, task.vx_max_mm_s * 1e-3)
            wz_sc = max(0.10, task.wz_max_rad_s)
            if env.include_path_obs:
                obs[:, -1, -7] = (cmd_k[:, 0] / vx_sc).float()
                obs[:, -1, -6] = (cmd_k[:, 1] / wz_sc).float()
                obs[:, -1, -5] = cmd_k[:, 2].float()
                inv_hp = 2.0 / math.pi
                pf_k = torch.tensor(
                    np.stack((
                        np.clip(diag_k['cte_m'] / 0.15, -2.0, 2.0),
                        np.clip(diag_k['heading_err_rad'] * inv_hp, -2.0, 2.0),
                        np.clip(diag_k['lookahead_heading_err_rad'] * inv_hp, -2.0, 2.0),
                        np.where(cmd_k[:, 2].cpu().numpy() < 0.5, 1.0, 0.0),
                    ), axis=-1),
                    device=device, dtype=torch.float32,
                )
                obs[:, -1, -4:] = pf_k
                env.path_history[:, -1, :].copy_(pf_k)
            else:
                obs[:, -1, -3] = (cmd_k[:, 0] / vx_sc).float()
                obs[:, -1, -2] = (cmd_k[:, 1] / wz_sc).float()
                obs[:, -1, -1] = cmd_k[:, 2].float()

            act = model.action(obs)
            obs, _, _, _, term, _, _, _, info = env.step(act)
            failed |= term.cpu().numpy()

            cte_hist[k] = diag_k['cte_m']
            herr_hist[k] = diag_k['heading_err_rad']
            prog_hist[k] = diag_k['progress_pct']
            cmd_hist[k] = cmd_k.cpu().numpy()
            vx_hist[k] = info['body_vel'][:, 0].cpu().numpy() * 1000.0
            wall_hist[k] = info['wall_mean_n'].cpu().numpy()

    p_end = env.c.x[:, :10, :3].cpu().numpy()
    results = []
    for i, (nm, pth, pspec, _rid, _tcfg) in enumerate(scenarios):
        row = {
            'track': nm,
            'failed': bool(failed[i]),
            'path_len_mm': round(pth.total_length_m * 1000.0, 1),
            'progress_pct': round(float(prog_hist[-1, i]), 1),
            'arrived': bool(tracker.trackers[i].arrived),
            'mean_cte_mm': round(float(np.abs(cte_hist[:, i]).mean() * 1000.0), 1),
            'max_cte_mm': round(float(np.abs(cte_hist[:, i]).max() * 1000.0), 1),
            'mean_heading_err_deg': round(float(np.abs(herr_hist[:, i]).mean() * (180.0 / math.pi)), 1),
            'mean_vx_mm_s': round(float(vx_hist[steps // 8:, i].mean()), 1),
            'mean_wall_n': round(float(wall_hist[steps // 8:, i].mean()), 2),
        }
        if int(round(pspec[0])) > 0:
            s_h, s_t = pipe_arc_progress_np(p_end[i, 9, :2], pspec)
            row['pipe_head_arc_pct'] = round(100.0 * s_h / max(s_t, 1e-6), 1)
        results.append(row)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'checkpoint': str(ckpt_path),
        'suite': suite,
        'seconds': seconds,
        'plate_solver': plate_solver,
        'results': results,
    }
    (out_dir / 'eval_path_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if x_rec is not None:
        max_wp = max(s[1].waypoints.shape[0] for s in scenarios)
        wp_pad = np.zeros((n, max_wp, 2), dtype=np.float32)
        wp_len = np.zeros((n,), dtype=np.int32)
        for i, s in enumerate(scenarios):
            m_i = s[1].waypoints.shape[0]
            wp_pad[i, :m_i] = s[1].waypoints.astype(np.float32)
            wp_len[i] = m_i
        payload = {
            'x': x_rec.cpu().numpy(),
            'cte_m': cte_hist,
            'heading_err_rad': herr_hist,
            'progress_pct': prog_hist,
            'cmd': cmd_hist,
            'vx_mm_s': vx_hist,
            'wall_n': wall_hist,
            'path_waypoints': wp_pad,
            'path_lengths': wp_len,
            'pipe_specs': np.asarray([s[2] for s in scenarios], dtype=np.float32),
            'track_names': np.asarray([s[0] for s in scenarios]),
            'mounts': env.c.mounts.cpu().numpy(),
            'anchors': env.c.anchors.cpu().numpy(),
            'guides': env.c.guides.cpu().numpy(),
            'fps': round(1.0 / task.policy_dt_s),
        }
        if hasattr(env.c, 'nodes'):
            payload['strip_nodes'] = env.c.nodes.cpu().numpy()
        if hasattr(env.c, 'transforms'):
            payload['transforms'] = env.c.transforms.cpu().numpy()
        np.savez_compressed(out_dir / 'eval_path_traj.npz', **payload)
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Evaluate trained policy under high-level preset path tracking')
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=28.0)
    p.add_argument('--suite', choices=('all', 'open', 'pipes'), default='all')
    p.add_argument('--plate-solver', choices=('rom_cuda', 'rom_torch', 'rom_rust', 'fused_cuda', 'segment_lu'), default='rom_cuda')
    p.add_argument('--rom-tangent-interval', type=int, default=4)
    p.add_argument('--save-traj', action='store_true')
    args = p.parse_args(argv)
    res = evaluate_path_tracking(
        args.checkpoint, args.out, seconds=args.seconds, suite=args.suite,
        plate_solver=args.plate_solver, rom_tangent_interval=args.rom_tangent_interval,
        save_traj=args.save_traj,
    )
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
