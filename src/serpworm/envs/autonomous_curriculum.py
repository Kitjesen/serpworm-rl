"""Regime, terrain, pipe geometry, domain randomization, and command curriculum for AutonomousPhaseEnv."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_obs import eval_gpu_path_guidance

__all__ = [
    'REGIME_NAMES',
    'REGIME_NAMES_V7',
    'REGIME_NAMES_V8',
    'TERRAIN_NAMES',
    'TERRAIN_PROFILES',
    'TERRAIN_PROFILES_V9_NEEDLE',
    'AutonomousTaskConfig',
    'build_v8_pipe_tables',
    'build_terrain_table',
    'pack_rom_reset_cfg',
    'apply_terrain_ids',
    'sample_regimes_and_geometry',
    'sample_commands',
    'apply_domain_rand',
    'sample_path_state',
]

REGIME_NAMES = ('open_hard', 'pipe_entry_exit', 'pipe_direct_exit', 'soft_terrain')
REGIME_NAMES_V7 = ('open_hard', 'straight_pipe', 'bend90_pipe', 'scurve_pipe', 'right_angle_L', 'soft_terrain')
REGIME_NAMES_V8 = (
    'open_hard', 'straight_pipe', 'bend90_pipe', 'scurve_pipe', 'right_angle_L',
    'u_turn_180', 'taper_reducer', 'double_L_Z', 'triple_wave', 'natural_terrain',
)
TERRAIN_NAMES = ('hard', 'carpet', 'soft_soil', 'gravel', 'grass')

# [wheel_rolling, ground_hc_k, ground_soil_unload_ratio, ground_rut_lat_k, wheel_mu_lat_ratio, wheel_mu]
TERRAIN_PROFILES = {
    'hard':      (0.025, 1.6e5, 1.00,   0.0, 1.05, 0.80),
    'carpet':    (0.140, 1.8e4, 1.00,   0.0, 1.20, 0.90),
    'soft_soil': (0.220, 1.2e4, 3.50, 650.0, 1.35, 0.70),
    'gravel':    (0.175, 3.2e4, 2.00, 280.0, 0.92, 0.62),  # loose crushed pebbles + micro-bumps
    'grass':     (0.195, 1.5e4, 1.35, 140.0, 1.25, 0.68),  # compliant turf + blade rolling drag
}

# Option-1 metal needle-clutch tire-only terrain profiles (constant bearing drag T_0 lives in env_dynamics[:, 7])
TERRAIN_PROFILES_V9_NEEDLE = {
    'hard':      (0.030, 1.6e5, 1.00,   0.0, 1.00, 0.68),
    'carpet':    (0.110, 1.8e4, 1.00,   0.0, 1.15, 0.85),
    'soft_soil': (0.190, 1.2e4, 3.50, 650.0, 1.30, 0.65),
    'gravel':    (0.150, 3.2e4, 2.00, 280.0, 0.92, 0.60),
    'grass':     (0.170, 1.5e4, 1.35, 140.0, 1.20, 0.65),
}

_LEGACY_DR_DEFAULTS = DomainRandConfig()


@dataclass
class AutonomousTaskConfig:
    """Task & multi-regime configuration for mode-free v6 autonomous phase-transition RL."""

    policy_dt_s: float = 0.10
    sensor_dt_s: float = 0.02
    physics_dt_s: float = 0.001     # 1 kHz FP64 implicit ARPC + implicit wall contact
    elements_per_strip: int = 16
    episode_seconds: float = 24.0   # long enough for approach -> pipe traversal -> exit recovery
    history_len: int = 16           # 1.6 s causal history (covers >1 full gait + probing cycle)

    include_q_err: bool = False     # Ablation switch: False=51D pure obs, True=65D (+software q_target-q)
    include_path_obs: bool = False  # Plan B: append 4D ego-frame path lookahead [cte,herr,look_herr,active] -> 69D
    path_guided_pipe_prob: float = 0.75   # Fraction of pipe envs trained with live centerline guidance (25% blind fallback)
    path_guided_open_prob: float = 0.65   # Fraction of open/terrain envs trained with curved/straight path guidance
    path_reward_weight: float = 0.45      # Bounded CTE + heading tracking bonus when path_active=1

    vx_min_mm_s: float = 35.0
    vx_max_mm_s: float = 175.0
    wz_max_rad_s: float = 0.26
    stop_fraction: float = 0.08
    straight_fraction: float = 0.45
    command_switch_s: float = 6.0

    # Regime mixture: (open_hard, pipe_entry_exit, pipe_direct_exit, soft_terrain)
    regime_probs: tuple[float, float, float, float] = (0.25, 0.35, 0.15, 0.25)

    # v7 curved & right-angle transparent pipe mode (uses unified pipe_cfg[B, 12] + 600-node strip contact)
    curved_pipes: bool = False
    curved_regime_probs: tuple[float, float, float, float, float, float] = (0.15, 0.15, 0.20, 0.20, 0.15, 0.15)

    # v8 expanded 10-regime diverse mode: 8 long/wide-diameter pipe types + gravel & grass natural terrains (no steps)
    diverse_v8: bool = False
    diverse_v8_probs: tuple[float, ...] = (0.07, 0.09, 0.10, 0.10, 0.11, 0.12, 0.11, 0.11, 0.09, 0.10)

    # Pipe geometry ranges (allowable plate-center |y| around 200 mm outer steel arch -> ID 230-250 mm)
    pipe_y_allow_range_m: tuple[float, float] = (0.015, 0.025)
    pipe_entry_ahead_range_m: tuple[float, float] = (0.28, 0.60)
    pipe_length_range_m: tuple[float, float] = (0.70, 1.15)
    pipe_direct_exit_range_m: tuple[float, float] = (0.50, 0.95)
    pipe_k_wall_range: tuple[float, float] = (2800.0, 3800.0)

    action_mode: str = 'delta'
    delta_step_scale: float = 0.50
    stage: int = 1


def build_v8_pipe_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precomputed diverse_v8 pipe regime parameter tables [10 regimes, 7 cols]."""
    v8_ptype = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0], device=device, dtype=dtype)
    v8_pipe_lo = torch.tensor([
        [1e6,    0.00, 0.52, 0.0,                  0.90, 0.118, 0.008],
        [0.108,  1.10, 0.52, 0.0,                  0.90, 0.118, 0.008],
        [0.119,  0.22, 0.46, 0.5 * math.pi,        0.90, 0.118, 0.008],
        [0.119,  0.20, 0.48, math.radians(50.0),   0.85, 0.118, 0.008],
        [0.128,  0.32, 0.00, 0.5 * math.pi,        0.95, 0.235, 0.006],
        [0.121,  0.22, 0.48, math.pi,              0.90, 0.118, 0.008],
        [0.1425, 0.22, 0.50, 0.0,                  0.80, 0.118, 0.108],
        [0.129,  0.30, 0.58, 0.5 * math.pi,        0.85, 0.240, 0.006],
        [0.121,  0.20, 0.50, math.radians(50.0),   0.80, 0.118, 0.008],
        [1e6,    0.00, 0.52, 0.0,                  0.90, 0.118, 0.008],
    ], device=device, dtype=dtype)
    v8_pipe_span = torch.tensor([
        [0.0,    0.00, 0.00, 0.0,                  0.00, 0.000, 0.000],
        [0.047,  1.00, 0.00, 0.0,                  0.00, 0.000, 0.000],
        [0.0235, 0.20, 0.22, 0.0,                  0.50, 0.000, 0.000],
        [0.0235, 0.18, 0.20, math.radians(25.0),   0.50, 0.000, 0.000],
        [0.022,  0.26, 0.00, 0.0,                  0.50, 0.040, 0.012],
        [0.0215, 0.18, 0.17, 0.0,                  0.50, 0.000, 0.000],
        [0.020,  0.18, 0.35, 0.0,                  0.45, 0.000, 0.009],
        [0.019,  0.20, 0.24, 0.0,                  0.40, 0.035, 0.010],
        [0.0215, 0.16, 0.16, math.radians(12.0),   0.45, 0.000, 0.000],
        [0.0,    0.00, 0.00, 0.0,                  0.00, 0.000, 0.000],
    ], device=device, dtype=dtype)
    return v8_ptype, v8_pipe_lo, v8_pipe_span


def build_terrain_table(
    hw: HardwareConfig,
    use_gpipe_mode: bool,
    has_clutch_drag: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, torch.Tensor]:
    """Prebuild [5, 6] ARPC terrain profile table (hard, carpet, soft_soil, gravel, grass)."""
    terr_src = TERRAIN_PROFILES_V9_NEEDLE if has_clutch_drag else TERRAIN_PROFILES
    hard_rolling_nom = (
        float(hw.wheel_rolling)
        if (use_gpipe_mode or has_clutch_drag)
        else float(terr_src['hard'][0])
    )
    hard_prof = (
        hard_rolling_nom,
        terr_src['hard'][1],
        terr_src['hard'][2],
        terr_src['hard'][3],
        float(hw.wheel_mu_lat_ratio) if has_clutch_drag else terr_src['hard'][4],
        float(hw.wheel_mu) if has_clutch_drag else terr_src['hard'][5],
    )
    table = torch.tensor(
        [
            hard_prof,
            terr_src['carpet'],
            terr_src['soft_soil'],
            terr_src['gravel'],
            terr_src['grass'],
        ],
        device=device, dtype=dtype,
    )
    return hard_rolling_nom, table


def pack_rom_reset_cfg(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack current stage/DR/command bounds into compact GPU vectors for fused CUDA reset & post-step kernels."""
    scale = float(env.dr_scale) if env.dr.enabled else 0.0
    vx_lo = env.task.vx_min_mm_s * 1e-3
    vx_hi = env.task.vx_max_mm_s * 1e-3
    if env._has_clutch_drag:
        pipe_lo = min(0.055, 0.50 * vx_hi)
        pipe_hi = max(pipe_lo + 1e-3, 0.80 * vx_hi)
    else:
        pipe_lo = min(0.070, vx_hi)
        pipe_hi = vx_hi
    rom_hw_nom = torch.tensor(
        [
            env.hw.rayleigh_beta,
            env.hw.yaw_kp_nm_rad,
            env.hw.yaw_kd_nms_rad,
            env.hw.yaw_torque_limit_nm,
            env.hw.servo_torque_limit_nm,
            env.hw.yaw_speed_limit_rad_s,
            env.hw.servo_speed_limit_rad_s,
            env.servo_gain,
            env.yaw_gain,
            env.servo_slew,
            env.yaw_slew,
            env.sensor_dt,
            max(env.hw.servo_filter_tau_s, 1e-4),
            max(env.hw.yaw_filter_tau_s, 1e-4),
            vx_lo, vx_hi, pipe_lo, pipe_hi,
            env.task.stop_fraction, env.task.wz_max_rad_s, env.task.straight_fraction,
            0.0, 0.0, 0.0,
        ],
        device=env.device, dtype=torch.float32,
    ).contiguous()

    def _interp(lo: float, hi: float, nom: float) -> tuple[float, float]:
        return nom + scale * (lo - nom), nom + scale * (hi - nom)

    def _dr_range(name: str, v9_default: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
        val = getattr(env.dr, name, fallback)
        if env._has_clutch_drag and val == getattr(_LEGACY_DR_DEFAULTS, name):
            return v9_default
        return val

    if env._has_clutch_drag:
        mu_lo, mu_hi = _dr_range('wheel_mu_range', (0.45, 0.95), (0.45, 0.95))
        r_lo_abs, r_hi_abs = _dr_range('wheel_rolling_range', (0.015, 0.050), (0.015, 0.050))
        lat_lo_abs, lat_hi_abs = _dr_range('wheel_mu_lat_ratio_range', (0.90, 1.15), (0.90, 1.15))
        hard_mu_nom = max(float(env._terrain_table[0, 5]), 1e-6)
        hard_roll_nom = max(float(env._terrain_table[0, 0]), 1e-6)
        hard_lat_nom = max(float(env._terrain_table[0, 4]), 1e-6)
        mu_b = _interp(mu_lo / hard_mu_nom, mu_hi / hard_mu_nom, 1.0)
        roll_lo, roll_hi = r_lo_abs / hard_roll_nom, r_hi_abs / hard_roll_nom
        lat_lo, lat_hi = lat_lo_abs / hard_lat_nom, lat_hi_abs / hard_lat_nom
    else:
        mu_b = _interp(0.70, 1.25, 1.0)
        roll_lo, roll_hi = (0.42, 1.65) if env._use_gpipe_mode else (0.75, 1.35)
        lat_lo, lat_hi = 0.85, 1.20

    bl_lo, bl_hi = _dr_range('ratchet_backlash_deg_range', (0.5, 3.0), (4.0, 18.0))
    smr_lo, smr_hi = _dr_range('wheel_static_mu_ratio_range', (1.00, 1.30), (1.00, 1.35))
    if env.hw.wheel_patch_radius_m > 0.0:
        pr_lo, pr_hi = _dr_range('wheel_patch_radius_range', (0.0025, 0.0065), (0.004, 0.013))
        pr_b = _interp(pr_lo, pr_hi, env.hw.wheel_patch_radius_m)
    else:
        pr_b = (0.0, 0.0)
    cap_b = _interp(*getattr(env.dr, 'capstan_mu_theta_range', (0.04, 0.36)), env.hw.tendon_capstan_mu_theta)
    slack_jit = float(getattr(env.dr, 'tendon_slack_jitter_m', 0.0)) * scale
    slack_b = (env.hw.tendon_slack_m - slack_jit, env.hw.tendon_slack_m + slack_jit)
    ysf_b = _interp(*getattr(env.dr, 'yaw_static_friction_range', (0.0, 0.18)), env.hw.yaw_static_friction_nm)
    db_lo, db_hi = getattr(env.dr, 'servo_deadband_deg_range', (0.0, 1.8))
    db_b = _interp(math.radians(db_lo), math.radians(db_hi), env.hw.servo_deadband_rad)
    if env._has_clutch_drag:
        cd_lo, cd_hi = getattr(env.dr, 'clutch_drag_nm_range', (0.0006, 0.0040))
        cd_b = _interp(cd_lo, cd_hi, env.hw.wheel_clutch_drag_nm)
    else:
        cd_b = (0.0, 0.0)
    ms_b = _interp(*env.dr.mass_scale_range, 1.0)
    pm_jit = float(getattr(env.dr, 'plate_mass_jitter', 0.0)) * scale
    rb_lo, rb_hi = getattr(env.dr, 'rayleigh_beta_range', (0.0002, 0.0018))
    rb_b = _interp(rb_lo, rb_hi, env.hw.rayleigh_beta)
    slope_max = math.tan(math.radians(float(getattr(env.dr, 'ground_slope_deg_max', 0.0)) * scale))
    wave_max = float(getattr(env.dr, 'ground_wave_amp_max_m', 0.0)) * scale
    wk_lo, wk_hi = getattr(env.dr, 'ground_wave_k_range', (6.0, 14.0))
    kp_b = _interp(*env.dr.yaw_kp_scale_range, 1.0)
    kd_b = _interp(*getattr(env.dr, 'yaw_kd_scale_range', (0.70, 1.30)), 1.0)
    ts_b = _interp(*env.dr.torque_scale_range, 1.0)
    ss_b = _interp(*env.dr.speed_scale_range, 1.0)
    tau_b = _interp(*getattr(env.dr, 'filter_tau_scale_range', (0.70, 1.45)), 1.0)
    jb_rad = scale * math.radians(float(getattr(env.dr, 'joint_bias_deg', 0.0)))
    gb_rad_s = scale * float(getattr(env.dr, 'gyro_bias_rad_s', 0.0))
    gt_rad = scale * math.radians(float(getattr(env.dr, 'gravity_tilt_bias_deg', 0.0)))
    kw_lo, kw_hi = env.task.pipe_k_wall_range

    bounds = [
        mu_b,
        _interp(roll_lo, roll_hi, 1.0),
        _interp(0.65, 1.45, 1.0),
        _interp(0.75, 1.30, 1.0),
        _interp(0.60, 1.40, 1.0),
        _interp(lat_lo, lat_hi, 1.0),
        _interp(math.radians(bl_lo), math.radians(bl_hi), env.hw.ratchet_backlash_rad),
        _interp(smr_lo, smr_hi, env.hw.wheel_static_mu_ratio),
        pr_b, cap_b, slack_b, ysf_b, db_b, cd_b,
        ms_b, (-pm_jit, pm_jit), rb_b,
        (-slope_max, slope_max), (0.0, wave_max), (wk_lo, wk_hi),
        kp_b, kd_b, ts_b, ss_b, tau_b,
        (-jb_rad, jb_rad), (-gb_rad_s, gb_rad_s), (-gt_rad, gt_rad),
        (kw_lo, kw_hi),
    ]
    rom_dr_lo = torch.tensor([b[0] for b in bounds], device=env.device, dtype=torch.float32).contiguous()
    rom_dr_hi = torch.tensor([b[1] for b in bounds], device=env.device, dtype=torch.float32).contiguous()
    return rom_hw_nom, rom_dr_lo, rom_dr_hi


def apply_terrain_ids(env, mask: torch.Tensor, terr_ids: torch.Tensor) -> None:
    """Write per-env ARPC terrain tensors in-place (zero CUDA graph recapture)."""
    prof = env._terrain_table[terr_ids]  # [B, 6]
    env.terrain_id.copy_(torch.where(mask, terr_ids, env.terrain_id))
    terr_eff = prof[:, :5] * env.dr_terr_scale
    if env._has_clutch_drag:
        terr_eff[:, 0] = terr_eff[:, 0].clamp(0.012, 0.280)
    elif env._use_gpipe_mode:
        terr_eff[:, 0] = terr_eff[:, 0].clamp(0.020, 0.280)
    terr_eff[:, 2] = torch.where(prof[:, 2] <= 1.0 + 1e-6, prof[:, 2], terr_eff[:, 2].clamp_min(1.05))
    env.c.env_terrain.copy_(torch.where(mask[:, None], terr_eff, env.c.env_terrain))
    env.base_wheel_mu.copy_(torch.where(mask, prof[:, 5], env.base_wheel_mu))
    eff_mu = (env.base_wheel_mu * env.dr_mu_scale).clamp(0.35, 1.25)
    env.c.wheel_mu.copy_(torch.where(mask[:, None, None], eff_mu[:, None, None], env.c.wheel_mu))
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(mask)


def sample_regimes_and_geometry(env, mask: torch.Tensor) -> None:
    if env.task.diverse_v8:
        U = env._rand(env.n, 13)
        if env.forced_regime is not None:
            reg = torch.full((env.n,), int(env.forced_regime), device=env.device, dtype=torch.long)
        else:
            reg = torch.searchsorted(env.regime_cdf, U[:, 0].contiguous()).clamp_max(len(env.regime_cdf) - 1)
        env.regime_id.copy_(torch.where(mask, reg, env.regime_id))

        u_nat = U[:, 1]
        nat_pick = torch.where(
            u_nat < 0.35, 3,
            torch.where(u_nat < 0.70, 4, torch.where(u_nat < 0.90, 2, 1)),
        )
        terr = torch.where(reg == 9, nat_pick, 0)
        apply_terrain_ids(env, mask, terr)
        p_soil = torch.where((reg == 1) | (reg == 6), 0.55, 0.35)
        env.post_pipe_soil.copy_(torch.where(mask, U[:, 2] < p_soil, env.post_pipe_soil))

        env.c.wall_cfg.copy_(torch.where(mask[:, None], env._wall_off_row, env.c.wall_cfg))

        head_x = env.c.x[:, 9, 0]
        y0 = env.c.x[:, :10, 1].mean(-1)
        sgn = torch.where(U[:, 3] < 0.5, 1.0, -1.0)
        ahead = 0.04 + 0.22 * U[:, 4]
        lo_k, hi_k = env.task.pipe_k_wall_range
        kw = lo_k + (hi_k - lo_k) * U[:, 5]

        is_pipe = (reg >= 1) & (reg <= 8)
        p_vals = env._v8_pipe_lo[reg] + env._v8_pipe_span[reg] * U[:, 6:13]
        x_en = torch.where(is_pipe, head_x - ahead, 1e6)
        x_b = torch.where(is_pipe, (head_x - ahead) - p_vals[:, 1], -1e6)
        pcfg = torch.stack((
            env._v8_ptype[reg],
            torch.where(is_pipe, y0, 0.0),
            p_vals[:, 0],
            x_en,
            x_b,
            p_vals[:, 2],
            p_vals[:, 3],
            sgn,
            p_vals[:, 4],
            p_vals[:, 5],
            torch.where(is_pipe, kw, 0.0),
            p_vals[:, 6],
        ), dim=-1)

        env.c.pipe_cfg.copy_(torch.where(mask[:, None], pcfg, env.c.pipe_cfg))
        env.has_entered_pipe.copy_(torch.where(mask, False, env.has_entered_pipe))
        env.has_exited_pipe.copy_(torch.where(mask, False, env.has_exited_pipe))
        if hasattr(env.c, 'sync_env_params'):
            env.c.sync_env_params(mask)
        return

    if env.task.curved_pipes:
        if env.forced_regime is not None:
            reg = torch.full((env.n,), int(env.forced_regime), device=env.device, dtype=torch.long)
        else:
            u = env._rand(env.n)
            reg = torch.zeros(env.n, device=env.device, dtype=torch.long)
            for rid in range(1, len(env.regime_cdf)):
                reg = torch.where(u >= env.regime_cdf[rid - 1], torch.full_like(reg, rid), reg)
        env.regime_id.copy_(torch.where(mask, reg, env.regime_id))

        soil_pick = torch.where(env._rand(env.n) < 0.40, torch.ones_like(reg), torch.full_like(reg, 2))
        terr = torch.where(reg == 5, soil_pick, torch.zeros_like(reg))
        apply_terrain_ids(env, mask, terr)
        p_soil = torch.where(reg == 1, 0.50, 0.35)
        env.post_pipe_soil.copy_(torch.where(mask, env._rand(env.n) < p_soil, env.post_pipe_soil))

        wcfg = torch.zeros((env.n, 5), device=env.device, dtype=env.dtype)
        wcfg[:, 1] = 1e6
        wcfg[:, 2] = 1e6
        wcfg[:, 3] = -1e6
        env.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, env.c.wall_cfg))

        head_x = env.c.x[:, 9, 0]
        y0 = env.c.x[:, :10, 1].mean(-1)
        sgn = torch.where(env._rand(env.n) < 0.5, 1.0, -1.0)
        ahead = 0.04 + 0.22 * env._rand(env.n)
        lo_k, hi_k = env.task.pipe_k_wall_range
        kw = lo_k + (hi_k - lo_k) * env._rand(env.n)

        pcfg = torch.zeros((env.n, 12), device=env.device, dtype=env.dtype)
        pcfg[:, 2] = 1e6
        pcfg[:, 3] = 1e6
        pcfg[:, 4] = -1e6
        pcfg[:, 5] = 0.50
        pcfg[:, 7] = sgn
        pcfg[:, 8] = 0.75
        pcfg[:, 9] = 0.118
        pcfg[:, 11] = 0.008

        m1 = reg == 1
        x_en1 = head_x - ahead
        x_ex1 = x_en1 - (0.75 + 0.35 * env._rand(env.n))
        r1 = 0.116 + 0.008 * env._rand(env.n)
        pcfg[:, 0] = torch.where(m1, 1.0, pcfg[:, 0])
        pcfg[:, 1] = torch.where(m1, y0, pcfg[:, 1])
        pcfg[:, 2] = torch.where(m1, r1, pcfg[:, 2])
        pcfg[:, 3] = torch.where(m1, x_en1, pcfg[:, 3])
        pcfg[:, 4] = torch.where(m1, x_ex1, pcfg[:, 4])
        pcfg[:, 10] = torch.where(m1, kw, pcfg[:, 10])

        m2 = reg == 2
        x_en2 = head_x - ahead
        x_b2 = x_en2 - (0.18 + 0.14 * env._rand(env.n))
        R2 = 0.48 + 0.08 * env._rand(env.n)
        r2 = 0.122 + 0.006 * env._rand(env.n)
        lex2 = 0.60 + 0.20 * env._rand(env.n)
        pcfg[:, 0] = torch.where(m2, 2.0, pcfg[:, 0])
        pcfg[:, 1] = torch.where(m2, y0, pcfg[:, 1])
        pcfg[:, 2] = torch.where(m2, r2, pcfg[:, 2])
        pcfg[:, 3] = torch.where(m2, x_en2, pcfg[:, 3])
        pcfg[:, 4] = torch.where(m2, x_b2, pcfg[:, 4])
        pcfg[:, 5] = torch.where(m2, R2, pcfg[:, 5])
        pcfg[:, 6] = torch.where(m2, 0.5 * math.pi, pcfg[:, 6])
        pcfg[:, 8] = torch.where(m2, lex2, pcfg[:, 8])
        pcfg[:, 10] = torch.where(m2, kw, pcfg[:, 10])

        m3 = reg == 3
        x_en3 = head_x - ahead
        x_b3 = x_en3 - (0.16 + 0.14 * env._rand(env.n))
        R3 = 0.50 + 0.08 * env._rand(env.n)
        ang3 = math.radians(55.0) + math.radians(10.0) * env._rand(env.n)
        r3 = 0.122 + 0.006 * env._rand(env.n)
        lex3 = 0.55 + 0.20 * env._rand(env.n)
        pcfg[:, 0] = torch.where(m3, 3.0, pcfg[:, 0])
        pcfg[:, 1] = torch.where(m3, y0, pcfg[:, 1])
        pcfg[:, 2] = torch.where(m3, r3, pcfg[:, 2])
        pcfg[:, 3] = torch.where(m3, x_en3, pcfg[:, 3])
        pcfg[:, 4] = torch.where(m3, x_b3, pcfg[:, 4])
        pcfg[:, 5] = torch.where(m3, R3, pcfg[:, 5])
        pcfg[:, 6] = torch.where(m3, ang3, pcfg[:, 6])
        pcfg[:, 8] = torch.where(m3, lex3, pcfg[:, 8])
        pcfg[:, 10] = torch.where(m3, kw, pcfg[:, 10])

        m4 = reg == 4
        x_en4 = head_x - ahead
        x_b4 = x_en4 - (0.28 + 0.14 * env._rand(env.n))
        hw4 = 0.128 + 0.006 * env._rand(env.n)
        lex4 = 0.65 + 0.20 * env._rand(env.n)
        pcfg[:, 0] = torch.where(m4, 4.0, pcfg[:, 0])
        pcfg[:, 1] = torch.where(m4, y0, pcfg[:, 1])
        pcfg[:, 2] = torch.where(m4, hw4, pcfg[:, 2])
        pcfg[:, 3] = torch.where(m4, x_en4, pcfg[:, 3])
        pcfg[:, 4] = torch.where(m4, x_b4, pcfg[:, 4])
        pcfg[:, 5] = torch.where(m4, 0.0, pcfg[:, 5])
        pcfg[:, 6] = torch.where(m4, 0.5 * math.pi, pcfg[:, 6])
        pcfg[:, 8] = torch.where(m4, lex4, pcfg[:, 8])
        pcfg[:, 9] = torch.where(m4, 0.245, pcfg[:, 9])
        pcfg[:, 10] = torch.where(m4, kw, pcfg[:, 10])
        pcfg[:, 11] = torch.where(m4, 0.008, pcfg[:, 11])

        env.c.pipe_cfg.copy_(torch.where(mask[:, None], pcfg, env.c.pipe_cfg))
        env.has_entered_pipe.copy_(torch.where(mask, torch.zeros_like(mask), env.has_entered_pipe))
        env.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), env.has_exited_pipe))
        if hasattr(env.c, 'sync_env_params'):
            env.c.sync_env_params(mask)
        return

    if env.forced_regime is not None:
        reg = torch.full((env.n,), int(env.forced_regime), device=env.device, dtype=torch.long)
    else:
        u = env._rand(env.n)
        reg = torch.zeros(env.n, device=env.device, dtype=torch.long)
        reg = torch.where(u >= env.regime_cdf[0], torch.ones_like(reg), reg)
        reg = torch.where(u >= env.regime_cdf[1], torch.full_like(reg, 2), reg)
        reg = torch.where(u >= env.regime_cdf[2], torch.full_like(reg, 3), reg)
    env.regime_id.copy_(torch.where(mask, reg, env.regime_id))

    soil_pick = torch.where(env._rand(env.n) < 0.40, torch.ones_like(reg), torch.full_like(reg, 2))
    terr = torch.where(reg == 3, soil_pick, torch.zeros_like(reg))
    apply_terrain_ids(env, mask, terr)
    env.post_pipe_soil.copy_(torch.where(mask, env._rand(env.n) < 0.50, env.post_pipe_soil))

    head_x = env.c.x[:, 9, 0]
    lo_y, hi_y = env.task.pipe_y_allow_range_m
    y_allow = lo_y + (hi_y - lo_y) * env._rand(env.n)
    lo_a, hi_a = env.task.pipe_entry_ahead_range_m
    ahead = lo_a + (hi_a - lo_a) * env._rand(env.n)
    lo_l, hi_l = env.task.pipe_length_range_m
    plen = lo_l + (hi_l - lo_l) * env._rand(env.n)
    lo_d, hi_d = env.task.pipe_direct_exit_range_m
    dlen = lo_d + (hi_d - lo_d) * env._rand(env.n)
    lo_k, hi_k = env.task.pipe_k_wall_range
    kw = lo_k + (hi_k - lo_k) * env._rand(env.n)

    wcfg = torch.zeros((env.n, 5), device=env.device, dtype=env.dtype)
    wcfg[:, 1] = 1e6
    wcfg[:, 2] = 1e6
    wcfg[:, 3] = -1e6
    wcfg[:, 4] = 0.0

    is_r1 = reg == 1
    wcfg[:, 0] = torch.where(is_r1, env.c.x[:, :10, 1].mean(-1), wcfg[:, 0])
    wcfg[:, 1] = torch.where(is_r1, y_allow, wcfg[:, 1])
    wcfg[:, 2] = torch.where(is_r1, head_x - ahead, wcfg[:, 2])
    wcfg[:, 3] = torch.where(is_r1, head_x - ahead - plen, wcfg[:, 3])
    wcfg[:, 4] = torch.where(is_r1, kw, wcfg[:, 4])

    is_r2 = reg == 2
    wcfg[:, 0] = torch.where(is_r2, env.c.x[:, :10, 1].mean(-1), wcfg[:, 0])
    wcfg[:, 1] = torch.where(is_r2, y_allow, wcfg[:, 1])
    wcfg[:, 2] = torch.where(is_r2, torch.full_like(head_x, 10.0), wcfg[:, 2])
    wcfg[:, 3] = torch.where(is_r2, head_x - dlen, wcfg[:, 3])
    wcfg[:, 4] = torch.where(is_r2, kw, wcfg[:, 4])

    env.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, env.c.wall_cfg))
    env.has_entered_pipe.copy_(torch.where(mask, is_r2, env.has_entered_pipe))
    env.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), env.has_exited_pipe))
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(mask)


def sample_commands(env, in_or_before_pipe: torch.Tensor) -> torch.Tensor:
    vx_lo = env.task.vx_min_mm_s * 1e-3
    vx_hi = env.task.vx_max_mm_s * 1e-3
    vx = vx_lo + (vx_hi - vx_lo) * env._rand(env.n)
    if env._has_clutch_drag:
        pipe_lo = min(0.055, 0.50 * vx_hi)
        pipe_hi = max(pipe_lo + 1e-3, 0.80 * vx_hi)
        vx_pipe = pipe_lo + (pipe_hi - pipe_lo) * env._rand(env.n)
    else:
        pipe_lo = min(0.070, vx_hi)
        vx_pipe = pipe_lo + (vx_hi - pipe_lo) * env._rand(env.n)
    vx = torch.where(in_or_before_pipe, vx_pipe, vx)

    is_stop = (env._rand(env.n) < env.task.stop_fraction) & (~in_or_before_pipe)
    vx = torch.where(is_stop, torch.zeros_like(vx), vx)

    wz = torch.zeros_like(vx)
    if env.stage >= 2:
        raw_wz = (2.0 * env._rand(env.n) - 1.0) * env.task.wz_max_rad_s
        straight = env._rand(env.n) < env.task.straight_fraction
        can_steer = (~is_stop) & (~straight) & (~in_or_before_pipe)
        wz = torch.where(can_steer, raw_wz, wz)

    return torch.stack((vx, wz, is_stop.to(env.dtype)), dim=-1)


def apply_domain_rand(env, mask: torch.Tensor) -> None:
    scale = float(env.dr_scale) if env.dr.enabled else 0.0
    eye3 = env._eye3
    nom_dyn = env._nom_dyn
    if (not env.dr.enabled) or scale <= 1e-6:
        env.dr_mu_scale.copy_(torch.where(mask, 1.0, env.dr_mu_scale))
        env.dr_terr_scale.copy_(torch.where(mask[:, None], 1.0, env.dr_terr_scale))
        env.c.env_dynamics.copy_(torch.where(mask[:, None], nom_dyn, env.c.env_dynamics))
        env.c.rayleigh_beta_env.copy_(torch.where(mask, env.hw.rayleigh_beta, env.c.rayleigh_beta_env))
        env.c.ground_geom.copy_(torch.where(mask[:, None], 0.0, env.c.ground_geom))
        env.c.mass_scale.copy_(torch.where(mask, 1.0, env.c.mass_scale))
        env.c.plate_masses.copy_(torch.where(mask[:, None], env.c.plate_masses_base[None, :], env.c.plate_masses))
        env.c.yaw_kp.copy_(torch.where(mask, env.hw.yaw_kp_nm_rad, env.c.yaw_kp))
        env.c.yaw_kd.copy_(torch.where(mask, env.hw.yaw_kd_nms_rad, env.c.yaw_kd))
        env.c.yaw_torque_limit.copy_(torch.where(mask, env.hw.yaw_torque_limit_nm, env.c.yaw_torque_limit))
        env.c.servo_torque_limit.copy_(torch.where(mask, env.hw.servo_torque_limit_nm, env.c.servo_torque_limit))
        env.c.yaw_speed_limit.copy_(torch.where(mask, env.hw.yaw_speed_limit_rad_s, env.c.yaw_speed_limit))
        env.c.servo_speed_limit.copy_(torch.where(mask, env.hw.servo_speed_limit_rad_s, env.c.servo_speed_limit))
        env.servo_gain_env.copy_(torch.where(mask[:, None], env.servo_gain, env.servo_gain_env))
        env.yaw_gain_env.copy_(torch.where(mask[:, None], env.yaw_gain, env.yaw_gain_env))
        env.servo_slew_env.copy_(torch.where(mask[:, None], env.servo_slew, env.servo_slew_env))
        env.yaw_slew_env.copy_(torch.where(mask[:, None], env.yaw_slew, env.yaw_slew_env))
        env.joint_bias.copy_(torch.where(mask[:, None], 0.0, env.joint_bias))
        env.gyro_bias.copy_(torch.where(mask[:, None], 0.0, env.gyro_bias))
        env.gravity_rot.copy_(torch.where(mask[:, None, None], eye3, env.gravity_rot))
        env.dr_params.copy_(torch.where(mask[:, None], 0.0, env.dr_params))
        if hasattr(env.c, 'sync_env_params'):
            env.c.sync_env_params(mask)
        return

    U_dr = env._rand(env.n, 30)
    u_col = [0]

    def _interp(lo: float, hi: float, nom: float) -> tuple[float, float]:
        return nom + scale * (lo - nom), nom + scale * (hi - nom)

    def _sample(lo: float, hi: float) -> torch.Tensor:
        c_idx = u_col[0]
        u_col[0] = c_idx + 1
        return lo + (hi - lo) * U_dr[:, c_idx]

    def _dr_range(name: str, v9_default: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
        val = getattr(env.dr, name, fallback)
        if env._has_clutch_drag and val == getattr(_LEGACY_DR_DEFAULTS, name):
            return v9_default
        return val

    if env._has_clutch_drag:
        mu_lo, mu_hi = _dr_range('wheel_mu_range', (0.45, 0.95), (0.45, 0.95))
        r_lo_abs, r_hi_abs = _dr_range('wheel_rolling_range', (0.015, 0.050), (0.015, 0.050))
        lat_lo_abs, lat_hi_abs = _dr_range('wheel_mu_lat_ratio_range', (0.90, 1.15), (0.90, 1.15))
        hard_mu_nom = max(float(env._terrain_table[0, 5]), 1e-6)
        hard_roll_nom = max(float(env._terrain_table[0, 0]), 1e-6)
        hard_lat_nom = max(float(env._terrain_table[0, 4]), 1e-6)
        mus = _sample(*_interp(mu_lo / hard_mu_nom, mu_hi / hard_mu_nom, 1.0))
        roll_lo, roll_hi = r_lo_abs / hard_roll_nom, r_hi_abs / hard_roll_nom
        lat_lo, lat_hi = lat_lo_abs / hard_lat_nom, lat_hi_abs / hard_lat_nom
    else:
        mus = _sample(*_interp(0.70, 1.25, 1.0))
        roll_lo, roll_hi = (0.42, 1.65) if env._use_gpipe_mode else (0.75, 1.35)
        lat_lo, lat_hi = 0.85, 1.20
    terr_s = torch.stack(
        (
            _sample(*_interp(roll_lo, roll_hi, 1.0)),
            _sample(*_interp(0.65, 1.45, 1.0)),
            _sample(*_interp(0.75, 1.30, 1.0)),
            _sample(*_interp(0.60, 1.40, 1.0)),
            _sample(*_interp(lat_lo, lat_hi, 1.0)),
        ),
        dim=-1,
    )

    bl_lo, bl_hi = _dr_range('ratchet_backlash_deg_range', (0.5, 3.0), (4.0, 18.0))
    backlash = _sample(*_interp(math.radians(bl_lo), math.radians(bl_hi), env.hw.ratchet_backlash_rad)).clamp_min(0.0)
    smr_lo, smr_hi = _dr_range('wheel_static_mu_ratio_range', (1.00, 1.30), (1.00, 1.35))
    static_mu_r = _sample(*_interp(smr_lo, smr_hi, env.hw.wheel_static_mu_ratio)).clamp_min(1.0)
    if env.hw.wheel_patch_radius_m > 0.0:
        pr_lo, pr_hi = _dr_range('wheel_patch_radius_range', (0.0025, 0.0065), (0.004, 0.013))
        patch_r = _sample(*_interp(pr_lo, pr_hi, env.hw.wheel_patch_radius_m)).clamp_min(0.0)
    else:
        patch_r = torch.zeros(env.n, device=env.device, dtype=env.dtype)
    cap_mt = _sample(*_interp(*getattr(env.dr, 'capstan_mu_theta_range', (0.04, 0.36)), env.hw.tendon_capstan_mu_theta)).clamp(0.0, 0.6)
    slack_jit = float(getattr(env.dr, 'tendon_slack_jitter_m', 0.0)) * scale
    slack_new = (env.hw.tendon_slack_m + _sample(-slack_jit, slack_jit)).clamp_min(0.0)
    yaw_sf = _sample(*_interp(*getattr(env.dr, 'yaw_static_friction_range', (0.0, 0.18)), env.hw.yaw_static_friction_nm)).clamp_min(0.0)
    db_lo, db_hi = getattr(env.dr, 'servo_deadband_deg_range', (0.0, 1.8))
    sv_db = _sample(*_interp(math.radians(db_lo), math.radians(db_hi), env.hw.servo_deadband_rad)).clamp_min(0.0)
    if env._has_clutch_drag:
        cd_lo, cd_hi = getattr(env.dr, 'clutch_drag_nm_range', (0.0006, 0.0040))
        clutch_drag = _sample(*_interp(cd_lo, cd_hi, env.hw.wheel_clutch_drag_nm)).clamp_min(0.0)
    else:
        clutch_drag = torch.zeros(env.n, device=env.device, dtype=env.dtype)
    dyn_new = torch.stack((backlash, static_mu_r, patch_r, cap_mt, slack_new, yaw_sf, sv_db, clutch_drag), dim=-1)

    ms = _sample(*_interp(*env.dr.mass_scale_range, 1.0))
    pm_jit = float(getattr(env.dr, 'plate_mass_jitter', 0.0)) * scale
    if pm_jit > 0.0:
        pm_mult = 1.0 + (2.0 * env._rand(env.n, env.c.P) - 1.0) * pm_jit
        pm_new = (env.c.plate_masses_base[None, :] * pm_mult).clamp_min(0.08)
    else:
        pm_new = env.c.plate_masses_base[None, :].expand(env.n, -1)
    rb_lo, rb_hi = getattr(env.dr, 'rayleigh_beta_range', (0.0002, 0.0018))
    rb_new = _sample(*_interp(rb_lo, rb_hi, env.hw.rayleigh_beta)).clamp(1e-5, 0.005)

    slope_max = math.tan(math.radians(float(getattr(env.dr, 'ground_slope_deg_max', 0.0)) * scale))
    wave_max = float(getattr(env.dr, 'ground_wave_amp_max_m', 0.0)) * scale
    wk_lo, wk_hi = getattr(env.dr, 'ground_wave_k_range', (6.0, 14.0))
    gg_new = torch.stack(
        (
            _sample(-slope_max, slope_max),
            _sample(-slope_max, slope_max),
            _sample(0.0, wave_max),
            _sample(wk_lo, wk_hi),
            _sample(wk_lo, wk_hi),
        ),
        dim=-1,
    )

    kps = _sample(*_interp(*env.dr.yaw_kp_scale_range, 1.0))
    kds = _sample(*_interp(*getattr(env.dr, 'yaw_kd_scale_range', (0.70, 1.30)), 1.0))
    ts = _sample(*_interp(*env.dr.torque_scale_range, 1.0))
    ss = _sample(*_interp(*env.dr.speed_scale_range, 1.0))
    tau_s = _sample(*_interp(*getattr(env.dr, 'filter_tau_scale_range', (0.70, 1.45)), 1.0)).clamp_min(0.25)
    sg_new = (1.0 - torch.exp(-env.sensor_dt / (max(env.hw.servo_filter_tau_s, 1e-4) * tau_s)))[:, None]
    yg_new = (1.0 - torch.exp(-env.sensor_dt / (max(env.hw.yaw_filter_tau_s, 1e-4) * tau_s)))[:, None]

    env.dr_mu_scale.copy_(torch.where(mask, mus, env.dr_mu_scale))
    env.dr_terr_scale.copy_(torch.where(mask[:, None], terr_s, env.dr_terr_scale))
    env.c.env_dynamics.copy_(torch.where(mask[:, None], dyn_new, env.c.env_dynamics))
    env.c.rayleigh_beta_env.copy_(torch.where(mask, rb_new, env.c.rayleigh_beta_env))
    env.c.ground_geom.copy_(torch.where(mask[:, None], gg_new, env.c.ground_geom))
    env.c.mass_scale.copy_(torch.where(mask, ms, env.c.mass_scale))
    env.c.plate_masses.copy_(torch.where(mask[:, None], pm_new, env.c.plate_masses))
    env.c.yaw_kp.copy_(torch.where(mask, env.hw.yaw_kp_nm_rad * kps, env.c.yaw_kp))
    env.c.yaw_kd.copy_(torch.where(mask, env.hw.yaw_kd_nms_rad * kds, env.c.yaw_kd))
    env.c.yaw_torque_limit.copy_(torch.where(mask, env.hw.yaw_torque_limit_nm * ts, env.c.yaw_torque_limit))
    env.c.servo_torque_limit.copy_(torch.where(mask, env.hw.servo_torque_limit_nm * ts, env.c.servo_torque_limit))
    if env.hw.yaw_speed_limit_rad_s > 0:
        env.c.yaw_speed_limit.copy_(torch.where(mask, env.hw.yaw_speed_limit_rad_s * ss, env.c.yaw_speed_limit))
    env.c.servo_speed_limit.copy_(torch.where(mask, env.hw.servo_speed_limit_rad_s * ss, env.c.servo_speed_limit))
    env.servo_gain_env.copy_(torch.where(mask[:, None], sg_new, env.servo_gain_env))
    env.yaw_gain_env.copy_(torch.where(mask[:, None], yg_new, env.yaw_gain_env))
    ss_col = ss[:, None]
    env.servo_slew_env.copy_(torch.where(mask[:, None], env.servo_slew * ss_col, env.servo_slew_env))
    env.yaw_slew_env.copy_(torch.where(mask[:, None], env.yaw_slew * ss_col, env.yaw_slew_env))

    jb_rad = scale * math.radians(float(getattr(env.dr, 'joint_bias_deg', 0.0)))
    gb_rad_s = scale * float(getattr(env.dr, 'gyro_bias_rad_s', 0.0))
    gt_rad = scale * math.radians(float(getattr(env.dr, 'gravity_tilt_bias_deg', 0.0)))
    if jb_rad > 0.0:
        jb = (2.0 * env._rand(env.n, 14) - 1.0) * jb_rad
        env.joint_bias.copy_(torch.where(mask[:, None], jb, env.joint_bias))
    else:
        env.joint_bias.copy_(torch.where(mask[:, None], 0.0, env.joint_bias))
    if gb_rad_s > 0.0:
        gb = (2.0 * env._rand(env.n, 3) - 1.0) * gb_rad_s
        env.gyro_bias.copy_(torch.where(mask[:, None], gb, env.gyro_bias))
    else:
        env.gyro_bias.copy_(torch.where(mask[:, None], 0.0, env.gyro_bias))
    if gt_rad > 0.0:
        rx = _sample(-gt_rad, gt_rad)
        ry = _sample(-gt_rad, gt_rad)
        cx, sx = torch.cos(rx), torch.sin(rx)
        cy, sy = torch.cos(ry), torch.sin(ry)
        R_tilt = torch.zeros((env.n, 3, 3), device=env.device, dtype=env.dtype)
        R_tilt[:, 0, 0] = cy; R_tilt[:, 0, 1] = sx * sy; R_tilt[:, 0, 2] = cx * sy
        R_tilt[:, 1, 1] = cx; R_tilt[:, 1, 2] = -sx
        R_tilt[:, 2, 0] = -sy; R_tilt[:, 2, 1] = sx * cy; R_tilt[:, 2, 2] = cx * cy
        env.gravity_rot.copy_(torch.where(mask[:, None, None], R_tilt, env.gravity_rot))
    else:
        env.gravity_rot.copy_(torch.where(mask[:, None, None], eye3, env.gravity_rot))

    dr_vec = torch.stack(((mus - 1.0) / 0.25, (ms - 1.0) / 0.1, (ts - 1.0) / 0.15, (kps - 1.0) / 0.15), -1)
    env.dr_params.copy_(torch.where(mask[:, None], dr_vec, env.dr_params))
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(mask)


def sample_path_state(env, mask: torch.Tensor) -> torch.Tensor:
    """Sample path-active flag & open-floor reference arcs on ``mask`` and return initial ``path_feat [B, 4]``."""
    is_pipe = (env.c.pipe_cfg[:, 0] > 0.5) & (env.c.pipe_cfg[:, 10] > 0.0)
    p_prob = torch.where(
        is_pipe,
        torch.full((env.n,), float(env.task.path_guided_pipe_prob), device=env.device, dtype=env.dtype),
        torch.full((env.n,), float(env.task.path_guided_open_prob), device=env.device, dtype=env.dtype),
    )
    new_active = env._rand(env.n) < p_prob
    env.path_active.copy_(torch.where(mask, new_active, env.path_active))

    p_xy = env.c.x[:, :10, :2]
    pos0 = 0.35 * p_xy[:, 9] + 0.65 * p_xy[:, 4:6].mean(dim=1)
    u_curve = env._rand(env.n)
    k_rand = (2.0 * env._rand(env.n) - 1.0) * 1.55
    k_rand = torch.where(k_rand.abs() < 0.35, torch.where(k_rand >= 0.0, 0.35, -0.35), k_rand)
    kappa_new = torch.where(u_curve < 0.65, k_rand, torch.zeros_like(k_rand))
    cfg_new = torch.stack((pos0[:, 0], pos0[:, 1], kappa_new), dim=-1)
    env.open_path_cfg.copy_(torch.where(mask[:, None], cfg_new, env.open_path_cfg))
    pf0, _, _ = eval_gpu_path_guidance(env, mask_cmd_update=mask)
    return pf0
