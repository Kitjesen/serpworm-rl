"""Observation, privileged state, EstNet target, path-guidance, and Z2-mirror utilities for AutonomousPhaseEnv."""
from __future__ import annotations

import math
import torch

from serpworm.physics.pipe_geometry import (
    eval_pipe_arc_progress_torch,
    eval_pipe_membership_torch,
    eval_pipe_path_features_torch,
)

__all__ = [
    '_PAIR_SWAP_10',
    '_TENSION_SWAP_20',
    '_SUPPORT_SWAP_20',
    '_get_mirror_tables',
    'mirror_autonomous_batch',
    'eval_pipe_membership',
    'eval_pipe_arc_body',
    'build_actor_frame',
    'build_est_target',
    'build_privileged_obs',
    'eval_gpu_path_guidance',
    'pack_rom_post_cfg',
]

_PAIR_SWAP_10 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8)
_TENSION_SWAP_20 = tuple(4 * s + k for s in range(5) for k in (2, 3, 0, 1))
_SUPPORT_SWAP_20 = tuple(2 * p + k for p in range(10) for k in (1, 0))

_MIRROR_CACHE: dict[tuple[torch.device, bool, bool, int], tuple[torch.Tensor, ...]] = {}


def _get_mirror_tables(
    dev: torch.device,
    include_q_err: bool,
    priv_dim: int,
    include_path_obs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (dev, bool(include_q_err), bool(include_path_obs), int(priv_dim))
    cached = _MIRROR_CACHE.get(key)
    if cached is not None:
        return cached

    f_dim = 51 + (14 if include_q_err else 0) + (4 if include_path_obs else 0)
    obs_p = list(range(f_dim))
    obs_s = [1.0] * f_dim
    # q (0:14), dq (14:28)
    for base in (0, 14):
        for i, p in enumerate(_PAIR_SWAP_10):
            obs_p[base + i] = base + p
        for j in range(10, 14):
            obs_s[base + j] = -1.0
    off = 28
    if include_q_err:
        for i, p in enumerate(_PAIR_SWAP_10):
            obs_p[off + i] = off + p
        for j in range(10, 14):
            obs_s[off + j] = -1.0
        off += 14
    # Gyro (wx, wy, wz) -> (-wx, +wy, -wz); Projected gravity -> (+gx, -gy, +gz)
    obs_s[off + 0] = -1.0
    obs_s[off + 2] = -1.0
    obs_s[off + 4] = -1.0
    off += 6
    # Previous 14D action
    for i, p in enumerate(_PAIR_SWAP_10):
        obs_p[off + i] = off + p
    for j in range(10, 14):
        obs_s[off + j] = -1.0
    off += 14
    # Command [vx, wz, stop] -> [+vx, -wz, +stop]
    obs_s[off + 1] = -1.0
    off += 3
    if include_path_obs:
        # Path features [cte, herr, look_herr, active] -> [-cte, -herr, -look_herr, +active]
        obs_s[off + 0] = -1.0
        obs_s[off + 1] = -1.0
        obs_s[off + 2] = -1.0

    lat_p = list(_PAIR_SWAP_10) + [10, 11, 12, 13]
    lat_s = [1.0] * 10 + [-1.0] * 4
    est_s = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]

    priv_p = list(range(priv_dim))
    priv_s = [1.0] * priv_dim
    for base in (0, 3, 6, 90):
        priv_s[base + 1] = -1.0
        priv_s[base + 2] = -1.0
    for i, p in enumerate(_TENSION_SWAP_20):
        priv_p[34 + i] = 34 + p
    for i, p in enumerate(_SUPPORT_SWAP_20):
        priv_p[54 + i] = 54 + p
    priv_s[95] = -1.0
    priv_s[101] = -1.0
    if priv_dim > 107:
        priv_s[107] = -1.0

    tbl = (
        torch.tensor(obs_p, device=dev, dtype=torch.long),
        torch.tensor(obs_s, device=dev, dtype=torch.float32),
        torch.tensor(priv_p, device=dev, dtype=torch.long),
        torch.tensor(priv_s, device=dev, dtype=torch.float32),
        torch.tensor(est_s, device=dev, dtype=torch.float32),
        torch.tensor(lat_p, device=dev, dtype=torch.long),
        torch.tensor(lat_s, device=dev, dtype=torch.float32),
    )
    _MIRROR_CACHE[key] = tbl
    return tbl


def mirror_autonomous_batch(
    obs: torch.Tensor,
    priv: torch.Tensor,
    est_tgt: torch.Tensor,
    latent: torch.Tensor,
    include_q_err: bool = False,
    include_path_obs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact y -> -y left-right reflection of v6 observations, privileged state, EstNet targets, and 14D latents."""
    obs_p, obs_s, priv_p, priv_s, est_s, lat_p, lat_s = _get_mirror_tables(
        obs.device, include_q_err, priv.shape[-1], include_path_obs=include_path_obs
    )
    m_obs = obs.index_select(-1, obs_p) * obs_s.to(dtype=obs.dtype)
    m_priv = priv.index_select(-1, priv_p) * priv_s.to(dtype=priv.dtype)
    m_est = est_tgt * est_s.to(dtype=est_tgt.dtype)
    m_lat = latent.index_select(-1, lat_p) * lat_s.to(dtype=latent.dtype)
    return m_obs, m_priv, m_est, m_lat


def eval_pipe_membership(env, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(in_pipe_plates [B, 10], signed_lat_offset [B, 10])`` across both pipe_cfg & legacy wall_cfg."""
    w = env.c.wall_cfg
    px = x[:, :, 0]
    active_w = (w[:, 4:5] > 0.0) & (w[:, 1:2] < 10.0)
    in_w = active_w & (px <= w[:, 2:3] + 0.08) & (px >= w[:, 3:4])
    lat_w = x[:, :, 1] - w[:, 0:1]

    use_pc = (env.c.pipe_cfg[:, 0] > 0.5) & (env.c.pipe_cfg[:, 10] > 0.0)
    if not bool(use_pc.any()):
        return in_w, lat_w
    in_p, lat_p = eval_pipe_membership_torch(x[:, :, :2], env.c.pipe_cfg)
    return torch.where(use_pc[:, None], in_p, in_w), torch.where(use_pc[:, None], lat_p, lat_w)


def eval_pipe_arc_body(env, x: torch.Tensor) -> torch.Tensor:
    s_plates = eval_pipe_arc_progress_torch(x[:, :10, :2], env.c.pipe_cfg)
    return 0.65 * s_plates.mean(-1) + 0.35 * s_plates[:, 7:10].mean(-1)


def build_actor_frame(env, packet: torch.Tensor) -> torch.Tensor:
    vx_scale = max(0.05, env.task.vx_max_mm_s * 1e-3)
    wz_scale = max(0.10, env.task.wz_max_rad_s)
    cmd_norm = torch.stack((env.cmd[:, 0] / vx_scale, env.cmd[:, 1] / wz_scale, env.cmd[:, 2]), -1)
    ang_norm = packet[:, :14] / env.angle_scale
    dq_norm = (env.dq / 3.0).clamp(-3.0, 3.0)
    parts = [ang_norm, dq_norm]
    if env.include_q_err:
        tgt_all = torch.cat((env.servo_targets, env.yaw_targets), -1)
        q_err = ((tgt_all - packet[:, :14]) / env.angle_scale).clamp(-2.0, 2.0)
        parts.append(q_err)
    parts.extend((packet[:, 14:20], env.prev_action, cmd_norm))
    return torch.cat(parts, -1).float()


def build_est_target(env) -> torch.Tensor:
    vx_scale = max(0.05, env.task.vx_max_mm_s * 1e-3)
    wz_scale = max(0.10, env.task.wz_max_rad_s)
    free_heading = (env.c.pipe_cfg[:, 0] > 1.5) & (env.c.pipe_cfg[:, 10] > 0.0) & env.last_in_pipe
    vx_est = torch.where(free_heading, env.filtered_v_arc, env.filtered_vel[:, 0])
    vel_n = torch.stack((
        vx_est / vx_scale,
        env.filtered_vel[:, 1] / 0.04,
        env.filtered_vel[:, 2] / wz_scale,
    ), -1).clamp(-3.0, 3.0)
    wall_conf = (env.wall_ema / 4.0).clamp(0.0, 1.0)
    wall_side = (env.wall_signed_ema / 4.0).clamp(-1.0, 1.0)
    if env._has_clutch_drag:
        # Effective dimensionless rolling drag: tire C_rr + needle-clutch drag T_0 / (N_nom * r_wheel)
        # N_nom * r_wheel = (2.757 kg * 9.81 / 20) * 0.018 m ~= 0.0243 N*m
        c_eff = env.c.env_terrain[:, 0] + env.c.env_dynamics[:, 7] / 0.0243
        terr_drag = ((c_eff - 0.055) / 0.25).clamp(0.0, 1.0)
    else:
        drag_denom = max(0.22 - env._hard_rolling_nom, 0.05) if env._use_gpipe_mode else 0.20
        terr_drag = ((env.c.env_terrain[:, 0] - env._hard_rolling_nom) / drag_denom).clamp(0.0, 1.0)
    slip_n = (env.last_slip_scalar / 0.08).clamp(0.0, 1.0)
    return torch.cat((vel_n, wall_conf[:, None], wall_side[:, None], terr_drag[:, None], slip_n[:, None]), -1).float()


def build_privileged_obs(
    env,
    x: torch.Tensor,
    R: torch.Tensor,
    *,
    pipe_info: tuple[torch.Tensor, torch.Tensor] | None = None,
    z_g_plates: torch.Tensor | None = None,
) -> torch.Tensor:
    vscale = env._vscale
    cmd_vel = torch.stack((env.cmd[:, 0], torch.zeros_like(env.cmd[:, 0]), env.cmd[:, 1]), -1)
    vel_err = (env.filtered_vel - cmd_vel) / vscale
    gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(-1)
    slip_mag = env.c.last_slip.norm(dim=-1).mean(-1)
    yaw_trq_rms = env.c.last_yaw_torque.square().mean(-1, keepdim=True).sqrt() / max(env.hw.yaw_torque_limit_nm, 0.1)

    in_p_mat, lat_off = eval_pipe_membership(env, x) if pipe_info is None else pipe_info
    in_pipe = in_p_mat.any(dim=-1)
    w = env.c.wall_cfg
    wall_active_frac = in_p_mat.to(env.dtype).mean(-1)
    use_pc = (env.c.pipe_cfg[:, 0] > 0.5) & (env.c.pipe_cfg[:, 10] > 0.0)
    y_allow_w = torch.where(w[:, 4] > 0.0, (w[:, 1] / 0.05).clamp(0.0, 2.0), torch.full_like(w[:, 1], 2.0))
    y_allow_p = ((env.c.pipe_cfg[:, 2] - 0.095) / 0.05).clamp(0.0, 2.0)
    y_allow_n = torch.where(use_pc, y_allow_p, y_allow_w)
    dy_center = torch.where(in_pipe, (lat_off.mean(-1) / 0.05).clamp(-2.0, 2.0), torch.zeros_like(w[:, 0]))

    if z_g_plates is None:
        z_g_plates, _ = env.c.ground_height_and_normal(x[:, :, :2])
    parts = (
        env.last_body_vel / vscale,                     # 0..2
        env.filtered_vel / vscale,                      # 3..5
        vel_err,                                        # 6..8
        (x[:, :, 2] - z_g_plates - 0.133) / 0.05,       # 9..18
        R[:, :, 2, 2],                                  # 19..28
        (gap - 0.100) / 0.03,                           # 29..33
        env.c.tension.reshape(env.n, 20) / 15.0,        # 34..53
        env.c.support.reshape(env.n, 20) / 5.0,         # 54..73
        slip_mag / 0.05,                                # 74..83
        (env.last_clearance[:, None] - 0.01) / 0.01,    # 84
        yaw_trq_rms,                                    # 85
        env.dr_params,                                  # 86..89
        env.long_filtered_vel / vscale,                 # 90..92
        (env.last_wall_max[:, None] / 10.0).clamp(0.0, 3.0),     # 93
        (env.wall_ema[:, None] / 10.0).clamp(0.0, 3.0),          # 94
        (env.wall_signed_ema[:, None] / 10.0).clamp(-3.0, 3.0),  # 95
        wall_active_frac[:, None],                               # 96
        y_allow_n[:, None],                                      # 97
        (env.c.env_terrain[:, 0:1] / 0.25),                      # 98 rolling
        (env.c.env_terrain[:, 3:4] / 800.0),                     # 99 rut_lat_k
        in_pipe.to(env.dtype)[:, None],                          # 100
        dy_center[:, None],                                      # 101
        env.c.env_dynamics[:, 0:1] / 0.30,                       # 102 ratchet_backlash
        env.c.env_dynamics[:, 3:4] / 0.35,                       # 103 capstan_mu_theta
        env.c.env_dynamics[:, 5:6] / 0.20,                       # 104 yaw_static_friction
        (env.c.rayleigh_beta_env[:, None] - 0.0005) / 0.001,     # 105 rayleigh_beta
        env.c.ground_geom[:, 0:1] / 0.10,                        # 106 slope_x
        env.c.ground_geom[:, 1:2] / 0.10,                        # 107 slope_y
    )
    if env._has_clutch_drag:
        parts = parts + (env.c.env_dynamics[:, 7:8] / 0.004,)    # 108 clutch_drag_nm
    return torch.cat(parts, -1).float()


def eval_gpu_path_guidance(
    env,
    mask_cmd_update: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute GPU batched ego-frame path features ``[cte/0.15, herr/(pi/2), look_herr/(pi/2), active]``."""
    p_xy = env.c.x[:, :10, :2]
    p_head = p_xy[:, 9]
    p_mid = p_xy[:, 4:6].mean(dim=1)
    is_pipe = (env.c.pipe_cfg[:, 0] > 0.5) & (env.c.pipe_cfg[:, 10] > 0.0)
    hw_w = torch.where(is_pipe, 0.65, 0.35)[:, None]
    pos = hw_w * p_head + (1.0 - hw_w) * p_mid

    fwd_f = p_xy[:, 9] - p_xy[:, 6]
    fwd_b = p_xy[:, 9] - p_xy[:, 0]
    fwd_f = fwd_f / fwd_f.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    fwd_b = fwd_b / fwd_b.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    fwd = 0.55 * fwd_f + 0.45 * fwd_b
    psi = torch.atan2(fwd[:, 1], fwd[:, 0])

    # Pipe analytical centerline path features
    p_cte, p_herr, p_lherr, p_kff = eval_pipe_path_features_torch(pos, psi, env.c.pipe_cfg, lookahead_m=0.35)

    # Open-floor / natural-terrain analytical straight or circular arc reference path
    ox0 = env.open_path_cfg[:, 0]
    oy0 = env.open_path_cfg[:, 1]
    ok = env.open_path_cfg[:, 2]
    is_curved = ok.abs() > 1e-3
    ok_safe = torch.where(is_curved, ok, torch.ones_like(ok))
    R_o = 1.0 / ok_safe.abs()
    sgn_o = torch.where(ok >= 0.0, 1.0, -1.0)
    cy_o = oy0 - sgn_o * R_o
    rx = pos[:, 0] - ox0
    ry = pos[:, 1] - cy_o
    dist_o = torch.hypot(rx, ry).clamp_min(1e-6)
    o_cte_c = (R_o - dist_o) * sgn_o
    o_psit_c = torch.atan2(sgn_o * rx, -sgn_o * ry)
    o_psil_c = o_psit_c + ok * 0.24
    # Straight line along -X through (ox0, oy0)
    o_cte_s = oy0 - pos[:, 1]
    pi_t = torch.full_like(psi, math.pi)
    o_cte = torch.where(is_curved, o_cte_c, o_cte_s)
    o_psit = torch.where(is_curved, o_psit_c, pi_t)
    o_psil = torch.where(is_curved, o_psil_c, pi_t)
    o_herr = torch.atan2(torch.sin(o_psit - psi), torch.cos(o_psit - psi))
    o_lherr = torch.atan2(torch.sin(o_psil - psi), torch.cos(o_psil - psi))
    o_kff = torch.where(is_curved, ok, torch.zeros_like(ok))

    cte = torch.where(is_pipe, p_cte, o_cte)
    herr = torch.where(is_pipe, p_herr, o_herr)
    lherr = torch.where(is_pipe, p_lherr, o_lherr)
    kff = torch.where(is_pipe, p_kff, o_kff)

    active = env.path_active & (env.cmd[:, 2] < 0.5)
    active_f = active.to(dtype=env.dtype)

    # Smooth Stanley + curvature feedforward yaw command matching PathTracker semantics
    k_cte_v = torch.where(is_pipe, 0.85, 1.35)
    k_psi_v = torch.where(is_pipe, 0.95, 1.25)
    k_ff_v = torch.where(is_pipe, 0.85, 0.95)
    stanley = torch.atan2(-k_cte_v * cte, env.cmd[:, 0].clamp_min(0.05))
    e_blend = 0.60 * (herr + stanley) + 0.40 * lherr
    wz_ref = (k_psi_v * e_blend + k_ff_v * env.cmd[:, 0] * kff).clamp(
        -env.task.wz_max_rad_s, env.task.wz_max_rad_s
    )
    upd_m = active if mask_cmd_update is None else (active & mask_cmd_update)
    env.cmd[:, 1] = torch.where(upd_m, wz_ref, env.cmd[:, 1])

    inv_half_pi = 2.0 / math.pi
    cte = torch.nan_to_num(cte, nan=0.0, posinf=0.0, neginf=0.0)
    herr = torch.nan_to_num(herr, nan=0.0, posinf=0.0, neginf=0.0)
    lherr = torch.nan_to_num(lherr, nan=0.0, posinf=0.0, neginf=0.0)
    env.cmd[:, 1] = torch.nan_to_num(env.cmd[:, 1], nan=0.0, posinf=0.0, neginf=0.0)
    pf = torch.stack((
        (cte / 0.15).clamp(-2.0, 2.0) * active_f,
        (herr * inv_half_pi).clamp(-2.0, 2.0) * active_f,
        (lherr * inv_half_pi).clamp(-2.0, 2.0) * active_f,
        active_f,
    ), dim=-1).float()
    return torch.nan_to_num(pf, nan=0.0, posinf=0.0, neginf=0.0), cte, herr


def pack_rom_post_cfg(env) -> torch.Tensor:
    """Pack reward, hardware, and task constants into the 63-float CUDA post_step config vector."""
    rc = env.reward_config
    drag_denom = max(0.22 - env._hard_rolling_nom, 0.05) if env._use_gpipe_mode else 0.20
    return torch.tensor(
        [
            rc.vx_sigma_ratio, rc.vx_sigma_min_m_s, rc.vx_track_weight, rc.vx_progress_weight,
            rc.vx_overshoot_weight, rc.vx_progress_min_cmd_m_s, rc.vx_progress_clip_m_s[0],
            rc.vx_progress_clip_m_s[1], rc.stop_vx_sigma_m_s, rc.stop_wz_sigma_rad_s,
            rc.stop_lock_weight, rc.stop_creep_weight, rc.stop_act_weight, rc.stop_edge_sat_weight,
            rc.stop_posture_weight,
            rc.wz_sigma_ratio, rc.wz_sigma_min_rad_s, rc.wz_track_weight, rc.wz_progress_weight,
            rc.wz_quad_weight, rc.wz_turn_short_blend,
            rc.vy_penalty_weight, rc.vy_scale_m_s, rc.wall_force_scale_n, rc.wall_quad_weight,
            rc.wall_lin_weight, rc.curved_wall_force_scale_n, rc.curved_wall_quad_weight,
            rc.curved_wall_lin_weight,
            rc.slip_eff_weight, rc.slip_eff_v0_m_s, rc.work_weight, rc.work_clamp_w,
            rc.upright_weight, rc.contact_weight, rc.barrier_weight, rc.stop_shock_weight,
            rc.stop_shock_thresh_n,
            rc.edge_sat_weight, rc.straight_yaw_sym_weight, rc.rate_weight_move, rc.rate_weight_stop,
            rc.acc_weight_move, rc.acc_weight_stop, rc.alive_bonus, rc.failure_penalty,
            env.policy_dt, float(env.steps_per_action),
            env.hw.wheel_clearance_min_m, env.hw.wheel_clearance_soft_m,
            max(env.hw.servo_max_rad - env.hw.servo_min_rad, 1e-3),
            max(env.hw.yaw_action_limit_rad, 1e-3),
            env.hw.yaw_hard_limit_rad, env.hw.min_upright_cos, env.hw.min_plate_height_m,
            env.hw.plate_stop_gap_m,
            max(0.05, env.task.vx_max_mm_s * 1e-3), max(0.10, env.task.wz_max_rad_s),
            env.hw.yaw_torque_limit_nm,
            env._hard_rolling_nom, drag_denom, env.hw.servo_neutral_rad,
            1.0 if env._has_clutch_drag else 0.0,
        ],
        device=env.device, dtype=torch.float32,
    ).contiguous()
