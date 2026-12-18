"""Exact Z2-equivariant observations (60D/77D/81D), privileged state (128D), and 6-segment IMU telemetry."""
from __future__ import annotations

import math
from typing import Any

import torch

from serpworm.physics.gpu_core import matrix
from serpworm.physics.pipe_geometry import eval_pipe_path_features_torch
from serpworm.thesis_v2.spec import V2ImuNoiseConfig

__all__ = [
    'PRIVILEGED_DIM',
    'EST_DIM',
    'ACTION_DIM',
    'get_frame_dim',
    'get_v2_thesis_mirror_tables',
    'mirror_v2_thesis_batch',
    'build_v2_thesis_actor_frame',
    'build_v2_thesis_est_target',
    'build_v2_thesis_privileged_obs',
    'eval_v2_path_guidance',
    'extract_six_segment_imu',
]

PRIVILEGED_DIM: int = 128
EST_DIM: int = 7
ACTION_DIM: int = 17

_V2_TENDON_SWAP_12 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
_V2_TENSION_SWAP_24 = tuple(4 * s + k for s in range(6) for k in (2, 3, 0, 1))
_V2_SUPPORT_SWAP_24 = tuple(2 * p + k for p in range(12) for k in (1, 0))

_MIRROR_CACHE: dict[tuple[torch.device, bool, bool, int], tuple[torch.Tensor, ...]] = {}


def get_frame_dim(*, include_q_err: bool = True, include_path_obs: bool = False) -> int:
    """Return actor observation dimension per frame (60D, 77D, or 81D)."""
    return 60 + (17 if include_q_err else 0) + (4 if include_path_obs else 0)


def get_v2_thesis_mirror_tables(
    dev: torch.device,
    *,
    include_q_err: bool = True,
    include_path_obs: bool = False,
    priv_dim: int = PRIVILEGED_DIM,
) -> tuple[torch.Tensor, ...]:
    """Return cached exact left-right Z2 reflection permutation & sign tensors."""
    key = (dev, bool(include_q_err), bool(include_path_obs), int(priv_dim))
    cached = _MIRROR_CACHE.get(key)
    if cached is not None:
        return cached

    f_dim = get_frame_dim(include_q_err=include_q_err, include_path_obs=include_path_obs)
    obs_p = list(range(f_dim))
    obs_s = [1.0] * f_dim

    def _mirror_17(offset: int) -> None:
        for i, j in enumerate(_V2_TENDON_SWAP_12):
            obs_p[offset + i] = offset + j
        for k in range(12, 17):
            obs_s[offset + k] = -1.0

    # q(17), dq(17)
    _mirror_17(0)
    _mirror_17(17)
    off = 34
    # optional q_err(17)
    if include_q_err:
        _mirror_17(off)
        off += 17
    # head IMU: gyro(wx, wy, wz) -> (-, +, -), proj_g(gx, gy, gz) -> (+, -, +)
    obs_s[off + 0] = -1.0
    obs_s[off + 2] = -1.0
    obs_s[off + 4] = -1.0
    off += 6
    # prev_action(17)
    _mirror_17(off)
    off += 17
    # cmd: [vx_cmd, wz_cmd, stop_flag] -> (+, -, +)
    obs_s[off + 1] = -1.0
    off += 3
    # optional path lookahead: [cte, herr, look_herr, active] -> (-, -, -, +)
    if include_path_obs:
        obs_s[off + 0] = -1.0
        obs_s[off + 1] = -1.0
        obs_s[off + 2] = -1.0

    # 17D action / latent
    lat_p = list(_V2_TENDON_SWAP_12) + [12, 13, 14, 15, 16]
    lat_s = [1.0] * 12 + [-1.0] * 5

    # 7D est target: [vx, vy, wz, wall_conf, wall_side, terrain_drag, slip]
    est_s = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0]

    # 128D privileged critic state
    priv_p = list(range(priv_dim))
    priv_s = [1.0] * priv_dim
    # 0..2: last_body_vel, 3..5: filt_vel, 6..8: vel_err
    for base in (0, 3, 6):
        priv_s[base + 1] = -1.0
        priv_s[base + 2] = -1.0
    # 9..20: plate_h (12), 21..32: plate_up_z (12), 33..38: seg_gaps (6) -> +1
    # 39..62: rope tensions (24) -> swap pairs
    for i, j in enumerate(_V2_TENSION_SWAP_24):
        priv_p[39 + i] = 39 + j
    # 63..86: wheel supports (24) -> swap L/R
    for i, j in enumerate(_V2_SUPPORT_SWAP_24):
        priv_p[63 + i] = 63 + j
    # 87..98: plate slip mag (12), 99..103: yaw torque rms (5) -> +1
    # 104..109: pipe/wall scalars [in_pipe_frac, y_allow_n, dy_center, wall_max, wall_mean, strip_wall_mean]
    priv_s[106] = -1.0  # dy_center flips sign
    # 110..114: terrain_weights (5) -> +1
    # 115..127: 13 physical/DR scalars; index 126 is wall_signed_ema (-1), index 127 is slope_y (-1)
    if priv_dim > 126:
        priv_s[126] = -1.0
    if priv_dim > 127:
        priv_s[127] = -1.0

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


def mirror_v2_thesis_batch(
    obs: torch.Tensor,
    priv: torch.Tensor,
    est_tgt: torch.Tensor,
    latent: torch.Tensor,
    *,
    include_q_err: bool = True,
    include_path_obs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact left-right Z2 reflection to (obs, priv, est_tgt, action/latent)."""
    obs_p, obs_s, priv_p, priv_s, est_s, lat_p, lat_s = get_v2_thesis_mirror_tables(
        obs.device,
        include_q_err=include_q_err,
        include_path_obs=include_path_obs,
        priv_dim=int(priv.shape[-1]),
    )
    m_obs = obs.index_select(-1, obs_p) * obs_s.to(dtype=obs.dtype)
    m_priv = priv.index_select(-1, priv_p) * priv_s.to(dtype=priv.dtype)
    m_est = est_tgt * est_s.to(dtype=est_tgt.dtype)
    m_lat = latent.index_select(-1, lat_p) * lat_s.to(dtype=latent.dtype)
    return m_obs, m_priv, m_est, m_lat


def build_v2_thesis_actor_frame(
    q_ten_n: torch.Tensor,
    q_yaw_n: torch.Tensor,
    dq_ten: torch.Tensor,
    dq_yaw: torch.Tensor,
    q_err_ten: torch.Tensor | None,
    q_err_yaw: torch.Tensor | None,
    gyro_n: torch.Tensor,
    proj_gn: torch.Tensor,
    prev_action: torch.Tensor,
    cmd_norm: torch.Tensor,
    *,
    ten_neutral: float,
    ten_span: float,
    yaw_span: float,
    include_q_err: bool = True,
    path_feat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build single actor observation frame (60D, 77D, or 81D)."""
    q_norm = torch.cat(
        ((q_ten_n - ten_neutral) / ten_span, (q_yaw_n / yaw_span).clamp(-2.0, 2.0)),
        dim=-1,
    )
    dq_norm = torch.cat(
        ((dq_ten / 3.5).clamp(-3.0, 3.0), (dq_yaw / 2.5).clamp(-3.0, 3.0)),
        dim=-1,
    )
    parts: list[torch.Tensor] = [q_norm, dq_norm]
    if include_q_err:
        assert q_err_ten is not None and q_err_yaw is not None
        q_err = torch.cat((q_err_ten, q_err_yaw), dim=-1).clamp(-2.0, 2.0)
        parts.append(q_err)
    parts.extend((gyro_n, proj_gn, prev_action, cmd_norm))
    if path_feat is not None:
        parts.append(path_feat.to(dtype=q_norm.dtype))
    return torch.cat(parts, dim=-1).float()


def build_v2_thesis_est_target(env: Any) -> torch.Tensor:
    """Build 7D EstNet supervision targets ``[vx, vy, wz, wall_conf, wall_side, terrain_drag, slip]``."""
    vx_scale = max(0.05, float(env.task.vx_max_mm_s) * 1e-3)
    wz_scale = max(0.10, float(env.task.wz_max_rad_s))
    free_heading = (env.core.pipe_cfg[:, 0] > 1.5) & (env.core.pipe_cfg[:, 10] > 0.0) & env.last_in_pipe
    vx_est = torch.where(free_heading, env.filtered_v_arc, env.filt_vel[:, 0])
    vel_n = torch.stack((
        vx_est / vx_scale,
        env.filt_vel[:, 1] / 0.04,
        env.filt_vel[:, 2] / wz_scale,
    ), dim=-1).clamp(-3.0, 3.0)
    wall_conf = (env.wall_ema / 4.0).clamp(0.0, 1.0)
    wall_side = (env.wall_signed_ema / 4.0).clamp(-1.0, 1.0)
    terr_drag = ((env.core.env_terrain[:, 0] - 0.030) / 0.220).clamp(0.0, 1.0)
    slip_n = (env.last_slip_ratio / 1.20).clamp(0.0, 1.0)
    return torch.cat(
        (vel_n, wall_conf[:, None], wall_side[:, None], terr_drag[:, None], slip_n[:, None]),
        dim=-1,
    ).float()


def build_v2_thesis_privileged_obs(
    env: Any,
    x: torch.Tensor,
    R: torch.Tensor,
    in_p_mat: torch.Tensor,
    lat_off: torch.Tensor,
    z_g_plates: torch.Tensor,
) -> torch.Tensor:
    """Build exact 128D privileged Critic state for ``integrated_head_v2``."""
    c = env.core
    vscale = env._vscale
    cmd_vel = torch.stack((env.cmd[:, 0], torch.zeros_like(env.cmd[:, 0]), env.cmd[:, 1]), dim=-1)
    vel_err = (env.filt_vel - cmd_vel) / vscale
    gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(dim=-1)  # [B, 6]
    slip_mag = c.last_slip.norm(dim=-1).mean(dim=-1)  # [B, 12]
    yaw_trq = c.last_yaw_torque.abs() / max(float(env.hw.yaw_torque_limit_nm), 0.1)  # [B, 5]

    in_pipe = in_p_mat.any(dim=-1)
    in_pipe_frac = in_p_mat.to(env.dtype).mean(dim=-1)
    use_pc = (c.pipe_cfg[:, 0] > 0.5) & (c.pipe_cfg[:, 10] > 0.0)
    y_allow_n = torch.where(
        use_pc,
        ((c.pipe_cfg[:, 2] - 0.095) / 0.05).clamp(0.0, 2.0),
        torch.full_like(in_pipe_frac, 2.0),
    )
    dy_center = torch.where(
        in_pipe,
        (lat_off.mean(dim=-1) / 0.05).clamp(-2.0, 2.0),
        torch.zeros_like(in_pipe_frac),
    )

    priv = torch.cat((
        env.last_body_vel / vscale,                                         # 0..2   (3)
        env.filt_vel / vscale,                                              # 3..5   (3)
        vel_err,                                                            # 6..8   (3)
        (x[:, :, 2] - z_g_plates - 0.078) / 0.05,                           # 9..20  (12)
        R[:, :, 2, 2],                                                      # 21..32 (12)
        (gap - 0.086) / 0.03,                                               # 33..38 (6)
        c.tension.reshape(env.n, 24) / 25.0,                                # 39..62 (24)
        c.support.reshape(env.n, 24) / 8.0,                                 # 63..86 (24)
        slip_mag / 0.05,                                                    # 87..98 (12)
        yaw_trq,                                                            # 99..103 (5)
        in_pipe_frac[:, None],                                              # 104
        y_allow_n[:, None],                                                 # 105
        dy_center[:, None],                                                 # 106 (-1)
        (env.last_wall_max[:, None] / 10.0).clamp(0.0, 3.0),                # 107
        (env.last_wall_mean[:, None] / 10.0).clamp(0.0, 3.0),               # 108
        (env.last_strip_wall_mean[:, None] / 10.0).clamp(0.0, 3.0),         # 109
        env.terrain_weights,                                                # 110..114 (5)
        c.wheel_mu[:, 0, 0:1],                                              # 115
        c.env_terrain[:, 0:1] / 0.30,                                       # 116
        torch.log10(c.env_terrain[:, 1:2].clamp_min(1.0)) / 6.0,            # 117
        c.env_terrain[:, 2:3] / 5.0,                                        # 118
        c.env_terrain[:, 3:4] / 800.0,                                      # 119
        c.env_terrain[:, 4:5] / 1.5,                                        # 120
        c.ground_geom[:, 2:3] / 0.01,                                       # 121
        c.mass_scale[:, None],                                              # 122
        (c.rayleigh_beta_env[:, None] - 0.0005) / 0.001,                    # 123
        c.env_dynamics[:, 3:4] / 0.35,                                      # 124 capstan_mu_theta
        c.env_dynamics[:, 5:6] / 0.20,                                      # 125 yaw_static_friction
        (env.wall_signed_ema[:, None] / 4.0).clamp(-1.0, 1.0),              # 126 (-1)
        c.ground_geom[:, 1:2] / 0.10,                                       # 127 slope_y (-1)
    ), dim=-1)
    assert priv.shape[-1] == PRIVILEGED_DIM, f'Expected {PRIVILEGED_DIM}, got {priv.shape[-1]}'
    return torch.nan_to_num(priv.float(), nan=0.0, posinf=0.0, neginf=0.0)


def eval_v2_path_guidance(
    env: Any,
    *,
    mask_cmd_update: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ego-frame path features ``[cte/0.15, herr/(pi/2), look_herr/(pi/2), active]`` for 12 plates."""
    p_xy = env.core.x[:, :12, :2]
    p_head = p_xy[:, 11]
    p_mid = p_xy[:, 5:7].mean(dim=1)
    is_pipe = (env.core.pipe_cfg[:, 0] > 0.5) & (env.core.pipe_cfg[:, 10] > 0.0)
    hw_w = torch.where(is_pipe, 0.65, 0.35)[:, None]
    pos = hw_w * p_head + (1.0 - hw_w) * p_mid

    fwd_f = p_xy[:, 11] - p_xy[:, 7]
    fwd_b = p_xy[:, 11] - p_xy[:, 0]
    fwd_f = fwd_f / fwd_f.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    fwd_b = fwd_b / fwd_b.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    fwd = 0.55 * fwd_f + 0.45 * fwd_b
    psi = torch.atan2(fwd[:, 1], fwd[:, 0])

    p_cte, p_herr, p_lherr, p_kff = eval_pipe_path_features_torch(pos, psi, env.core.pipe_cfg, lookahead_m=0.35)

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


def extract_six_segment_imu(
    core: Any,
    prev_lin_vel: torch.Tensor,
    dt_s: float,
    gyro_bias: torch.Tensor,
    accel_bias: torch.Tensor,
    noise_cfg: V2ImuNoiseConfig,
    rng: torch.Generator | None = None,
    *,
    noisy: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract 6-segment 50 Hz MEMS IMU telemetry ordered head-to-tail (S1=head .. S6=tail).

    Matches Thesis Ch.2-5 IMU conventions: ``accel_body = R^T (a_world - g_world)`` so
    at static equilibrium ``||accel_body|| == 9.81 m/s^2``.
    """
    # core plates: 0..1 = seg 0 (tail), ..., 10..11 = seg 5 (head)
    x_p = core.x[:, :12, :3]
    q_p = core.x[:, :12, 3:7]
    v_lin_p = core.v[:, :12, :3]
    w_ang_p = core.v[:, :12, 3:6]

    # Segment centers ordered S1 (head, core seg 5) -> S6 (tail, core seg 0)
    pos_list, vel_list, quat_list, w_list = [], [], [], []
    for s_thesis in range(6):
        s_core = 5 - s_thesis
        pb, pf = 2 * s_core, 2 * s_core + 1
        pos_list.append(0.5 * (x_p[:, pb] + x_p[:, pf]))
        vel_list.append(0.5 * (v_lin_p[:, pb] + v_lin_p[:, pf]))
        quat_list.append(q_p[:, pf])
        w_list.append(w_ang_p[:, pf])

    pos_w = torch.stack(pos_list, dim=1)    # [B, 6, 3]
    vel_w = torch.stack(vel_list, dim=1)    # [B, 6, 3]
    quat_w = torch.stack(quat_list, dim=1)  # [B, 6, 4]
    w_world = torch.stack(w_list, dim=1)    # [B, 6, 3]

    a_world = (vel_w - prev_lin_vel) / max(float(dt_s), 1e-6)
    g_world = torch.zeros_like(a_world)
    g_world[..., 2] = -float(noise_cfg.gravity_m_s2)
    spec_force_w = a_world - g_world

    R = matrix(quat_w)  # [B, 6, 3, 3]
    accel_body = torch.einsum('bsji,bsj->bsi', R, spec_force_w)
    gyro_body = torch.einsum('bsji,bsj->bsi', R, w_world)

    if noisy:
        accel_body = accel_body + accel_bias + float(noise_cfg.accel_noise_std_m_s2) * torch.randn(
            accel_body.shape, generator=rng, device=accel_body.device, dtype=accel_body.dtype
        )
        gyro_body = gyro_body + gyro_bias + float(noise_cfg.gyro_noise_std_rad_s) * torch.randn(
            gyro_body.shape, generator=rng, device=gyro_body.device, dtype=gyro_body.dtype
        )

    speed_norm = torch.linalg.vector_norm(vel_w, dim=-1)  # [B, 6]
    stance_gt = speed_norm < float(noise_cfg.stance_speed_thresh_m_s)
    return {
        'accel_body': accel_body.float(),
        'gyro_body': gyro_body.float(),
        'pos_world': pos_w.float(),
        'vel_world': vel_w.float(),
        'quat_world': quat_w.float(),
        'speed_norm': speed_norm.float(),
        'stance_gt': stance_gt,
    }
