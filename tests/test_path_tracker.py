"""Unit tests for the high-level preset trajectory & path tracker."""
from __future__ import annotations

import math
import numpy as np
import torch

from serpworm.control.path_tracker import (
    BatchPathTracker,
    PathTracker,
    PathTrackerConfig,
    make_circle_path,
    make_figure8_path,
    make_scurve_path,
    make_uturn_path,
    make_z_path,
    path_from_pipe_cfg,
    path_from_waypoints,
    robot_pose_2d,
)
from serpworm.physics.pipe_geometry import (
    eval_pipe_membership_torch,
    make_bend90_pipe,
    make_right_angle_duct,
    make_scurve_pipe,
    make_straight_pipe,
    make_taper_pipe,
    make_triple_wave_pipe,
    make_uturn_pipe,
    make_z_duct,
)


def test_right_handed_turn_sign_convention():
    """Facing -X (psi=pi): turning toward +Y requires wz < 0 (CW); toward -Y requires wz > 0 (CCW)."""
    cfg = PathTrackerConfig(vx_nom_m_s=0.12, wz_max_rad_s=0.26, lookahead_m=0.35)
    # Path bends toward +Y (left in pipe_geometry bend_sgn=+1)
    p_pos_y = path_from_waypoints([(0.0, 0.0), (-0.5, 0.0), (-0.5, +1.0)], corner_radius=0.15)
    tr_pos = PathTracker(p_pos_y, cfg)
    cmd_pos, _ = tr_pos.step(np.array([-0.40, 0.0]), math.pi)
    assert cmd_pos[1] < -0.05, f'Expected wz < 0 to turn from -X toward +Y, got {cmd_pos[1]}'

    # Path bends toward -Y (bend_sgn=-1)
    p_neg_y = path_from_waypoints([(0.0, 0.0), (-0.5, 0.0), (-0.5, -1.0)], corner_radius=0.15)
    tr_neg = PathTracker(p_neg_y, cfg)
    cmd_neg, _ = tr_neg.step(np.array([-0.40, 0.0]), math.pi)
    assert cmd_neg[1] > +0.05, f'Expected wz > 0 to turn from -X toward -Y, got {cmd_neg[1]}'
    assert abs(cmd_pos[1] + cmd_neg[1]) < 1e-4


def test_all_eight_pipe_centerlines_stay_inside_pipes():
    """Every generated pipe centerline must stay strictly centered inside its analytical pipe."""
    pipes = [
        make_straight_pipe(x_entry=-1.0, x_exit=-2.4, r_in=0.115),
        make_bend90_pipe(x_entry=-1.0, x_bend=-1.35, R_bend=0.56, r_in=0.124, bend_sgn=+1.0, L_exit=1.0),
        make_scurve_pipe(x_entry=-1.0, x_bend=-1.30, R_bend=0.56, bend_angle_deg=65.0, r_in=0.124, bend_sgn=-1.0, L_exit=0.9),
        make_right_angle_duct(x_entry=-1.0, x_corner=-1.45, width=0.256, height=0.245, bend_sgn=+1.0, L_exit=1.0),
        make_uturn_pipe(x_entry=-1.0, x_bend=-1.32, R_bend=0.54, r_in=0.126, bend_sgn=+1.0, L_exit=1.0),
        make_taper_pipe(x_entry=-1.0, x_taper_start=-1.32, L_taper=0.68, r_in=0.154, r_out=0.110, L_exit=0.9),
        make_z_duct(x_entry=-1.0, x_corner=-1.42, L_mid=0.70, width=0.264, height=0.250, bend_sgn=-1.0, L_exit=0.9),
        make_triple_wave_pipe(x_entry=-1.0, x_bend=-1.26, R_bend=0.54, bend_angle_deg=56.0, r_in=0.126, bend_sgn=+1.0, L_exit=0.9),
    ]
    for pspec in pipes:
        pth = path_from_pipe_cfg(pspec, start_xy=None, exit_extend_m=0.0, ds=0.02)
        assert pth.total_length_m > 0.8
        # Check interior centerline waypoints stay well inside pipe bounds
        wp = torch.tensor(pth.waypoints[2:-2], dtype=torch.float64)[None, :, :]
        pc = torch.tensor(pspec, dtype=torch.float64)[None, :]
        in_p, lat = eval_pipe_membership_torch(wp, pc)
        assert bool(in_p.all()), f'Centerline escaped pipe type {pspec[0]}'
        max_lat = float(lat.abs().max().item())
        # Smooth corner radius in L/Z ducts shifts corner interior by ~0.04m < r_in=0.128m; curved pipes < 5mm
        limit = 0.06 if int(round(pspec[0])) in (4, 7) else 0.01
        assert max_lat < limit, f'Pipe type {pspec[0]} max centerline lat={max_lat:.4f}m > {limit}m'


def test_figure8_monotonic_progress_and_goal_stop():
    """Closed figure-8 must advance smoothly past the crossing; open path must assert stop_flag at goal."""
    f8 = make_figure8_path(radius_m=0.75, ds=0.01)
    tr8 = PathTracker(f8, PathTrackerConfig(stop_at_goal=False))
    # Walk a kinematic unicycle around the figure-8 crossing
    prev_idx = -1
    for step_i in range(0, len(f8.waypoints), 8):
        xy = f8.waypoints[step_i]
        psi = math.atan2(float(f8.tangents[step_i, 1]), float(f8.tangents[step_i, 0]))
        cmd, diag = tr8.step(xy, psi)
        assert cmd[2] == 0.0
        assert abs(diag['cte_m']) < 0.05
        if prev_idx >= 0 and prev_idx < len(f8.waypoints) - 20:
            assert tr8._idx >= prev_idx - 2
        prev_idx = tr8._idx

    # Open path arrival -> stop_flag = 1.0
    p_open = make_z_path(corner_radius=0.20)
    tr_open = PathTracker(p_open, PathTrackerConfig(goal_tol_m=0.08, stop_at_goal=True))
    # Advance near goal
    tr_open._idx = len(p_open.waypoints) - 3
    tr_open._initialized = True
    cmd_end, diag_end = tr_open.step(p_open.waypoints[-1], math.pi)
    assert cmd_end[0] == 0.0 and cmd_end[1] == 0.0 and cmd_end[2] == 1.0
    assert diag_end['arrived'] == 1.0 and diag_end['progress_pct'] == 100.0

    # stop_at_goal=False past path end must extrapolate straight forward (no 180-deg U-turn!)
    p_str = path_from_waypoints([(0.0, 0.0), (-2.0, 0.0)])
    tr_cont = PathTracker(p_str, PathTrackerConfig(stop_at_goal=False))
    cmd_past, diag_past = tr_cont.step(np.array([-2.8, 0.0]), math.pi)
    assert abs(cmd_past[1]) < 1e-4 and cmd_past[0] > 0.08 and cmd_past[2] == 0.0
    assert abs(diag_past['cte_m']) < 1e-5


def test_batch_tracker_and_robot_pose_extraction():
    """BatchPathTracker must output correctly shaped GPU/CPU tensors from [B, 10, 7] plate poses."""
    paths = [make_scurve_path(), make_uturn_path(), make_circle_path()]
    btr = BatchPathTracker(paths)
    x = torch.zeros((3, 10, 7), dtype=torch.float32)
    # Place tail (plate 0) at +0.45 and head (plate 9) at -0.45 -> facing -X
    xs = torch.linspace(0.45, -0.45, 10)
    x[:, :, 0] = xs[None, :]
    x[:, :, 6] = 1.0
    pos, psi = robot_pose_2d(x)
    assert pos.shape == (3, 2) and psi.shape == (3,)
    assert np.allclose(np.abs(psi), math.pi, atol=1e-5)

    cmd, diag = btr.step_from_plates(x)
    assert cmd.shape == (3, 3) and cmd.dtype == torch.float32
    assert bool(torch.isfinite(cmd).all())
    assert diag['cte_m'].shape == (3,)
    assert diag['lookahead_heading_err_rad'].shape == (3,)


def test_gpu_pipe_path_features_and_z2_mirror_equivariance():
    """Analytical GPU pipe centerline features & 69D path-conditioned Z2 mirrors must be exact."""
    from serpworm.envs.autonomous_env import mirror_autonomous_batch
    from serpworm.physics.pipe_geometry import eval_pipe_path_features_torch
    from serpworm.rl.world_model import mirror_world_model_chunks

    pipes_l = torch.tensor([
        make_straight_pipe(x_entry=-1.0, x_exit=-2.4, r_in=0.115),
        make_bend90_pipe(x_entry=-1.0, x_bend=-1.35, R_bend=0.56, r_in=0.124, bend_sgn=+1.0, L_exit=1.0),
        make_scurve_pipe(x_entry=-1.0, x_bend=-1.30, R_bend=0.56, bend_angle_deg=65.0, r_in=0.124, bend_sgn=+1.0, L_exit=0.9),
        make_right_angle_duct(x_entry=-1.0, x_corner=-1.45, width=0.256, height=0.245, bend_sgn=+1.0, L_exit=1.0),
        make_uturn_pipe(x_entry=-1.0, x_bend=-1.32, R_bend=0.54, r_in=0.126, bend_sgn=+1.0, L_exit=1.0),
        make_taper_pipe(x_entry=-1.0, x_taper_start=-1.32, L_taper=0.68, r_in=0.154, r_out=0.110, L_exit=0.9),
        make_z_duct(x_entry=-1.0, x_corner=-1.42, L_mid=0.70, width=0.264, height=0.250, bend_sgn=+1.0, L_exit=0.9),
        make_triple_wave_pipe(x_entry=-1.0, x_bend=-1.26, R_bend=0.54, bend_angle_deg=56.0, r_in=0.126, bend_sgn=+1.0, L_exit=0.9),
    ], dtype=torch.float64)
    pipes_r = pipes_l.clone()
    pipes_r[:, 1] = -pipes_r[:, 1]
    pipes_r[:, 7] = -pipes_r[:, 7]

    pos_l = torch.tensor([[-1.25, +0.03]] * 8, dtype=torch.float64)
    pos_r = torch.tensor([[-1.25, -0.03]] * 8, dtype=torch.float64)
    psi_l = torch.full((8,), math.pi - 0.12, dtype=torch.float64)
    psi_r = torch.full((8,), -math.pi + 0.12, dtype=torch.float64)

    cte_l, h_l, lh_l, k_l = eval_pipe_path_features_torch(pos_l, psi_l, pipes_l, lookahead_m=0.35)
    cte_r, h_r, lh_r, k_r = eval_pipe_path_features_torch(pos_r, psi_r, pipes_r, lookahead_m=0.35)
    assert torch.allclose(cte_l, -cte_r, atol=1e-6)
    assert torch.allclose(h_l, -h_r, atol=1e-6)
    assert torch.allclose(lh_l, -lh_r, atol=1e-6)
    assert torch.allclose(k_l, -k_r, atol=1e-6)
    # Curved/L/Z pipes bending toward +Y (sgn=+1) must predict negative (CW) lookahead turn!
    assert float(lh_l[3].item()) < -0.25 and float(lh_l[6].item()) < -0.25

    # Check 69D mirror tables (double mirror = identity; path_active preserved, cte/herr/lherr negated)
    obs69 = torch.randn(4, 16, 69)
    obs69[:, :, -1] = 1.0
    priv = torch.randn(4, 109)
    est = torch.randn(4, 7)
    lat = torch.randn(4, 14)
    mo, mp, me, ml = mirror_autonomous_batch(obs69, priv, est, lat, include_q_err=True, include_path_obs=True)
    assert torch.allclose(mo[:, :, -4:-1], -obs69[:, :, -4:-1])
    assert torch.allclose(mo[:, :, -1], obs69[:, :, -1])
    mo2, _, _, _ = mirror_autonomous_batch(mo, mp, me, ml, include_q_err=True, include_path_obs=True)
    assert torch.allclose(mo2, obs69)

    chunks = {
        'obs_seq_chunks': torch.randn(2, 5, 16, 69),
        'actions': torch.randn(2, 4, 14),
        'est_targets': torch.randn(2, 5, 7),
    }
    mc = mirror_world_model_chunks(chunks, include_q_err=True, include_path_obs=True)
    assert torch.allclose(mc['obs_seq_chunks'][..., -4:-1], -chunks['obs_seq_chunks'][..., -4:-1])
    assert torch.allclose(mc['obs_seq_chunks'][..., -1], chunks['obs_seq_chunks'][..., -1])
