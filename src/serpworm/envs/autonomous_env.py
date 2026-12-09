"""Mode-free Pure-Proprioceptive Autonomous Phase-Transition GPU Environment (v6).

Key design principles (100% deployable on FashionStar UART servos + single 6-axis IMU):
- ZERO mode_id, ZERO gait templates, ZERO action masks: full 14D actuation (10 independent
  tendons + 4 inter-segment yaw servos) is always open.
- Actor observation strictly excludes linear accelerometer, global position, velocity, slip,
  wall force, and terrain labels. Supports exact ablation switch:
    * include_q_err=False -> 51D/frame: [q(14), dq(14), gyro(3), proj_g(3), prev_action(14), cmd(3)]
    * include_q_err=True  -> 65D/frame: adds pure-software q_err = (q_target - q_meas)/scale (14D)
- Returns 7D EstNet supervision targets [vx, vy, wz, wall_confine, wall_side, terrain_drag, slip]
  for joint training of the pure-proprioceptive state/contact estimator.
- Runs all 4 physical regimes (open hard floor, pipe entry->traverse->exit, direct pipe->exit,
  carpet & soft soil with mid-episode transitions) simultaneously inside one captured CUDA Graph.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from serpworm.config import DomainRandConfig, HardwareConfig, TaskConfig
from serpworm.envs.rewards import AutonomousRewardConfig, autonomous_phase_reward
from serpworm.envs.unified_env import STATE_KEYS, UnifiedSerpWormEnv
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.physics.pipe_geometry import (
    eval_pipe_arc_progress_torch,
    eval_pipe_membership_torch,
    eval_pipe_path_features_torch,
)
from serpworm.physics.wheel_envelope import active_pair_indices, certified_clearance

__all__ = [
    'REGIME_NAMES',
    'REGIME_NAMES_V7',
    'REGIME_NAMES_V8',
    'TERRAIN_NAMES',
    'TERRAIN_PROFILES',
    'TERRAIN_PROFILES_V9_NEEDLE',
    'AutonomousTaskConfig',
    'AutonomousPhaseEnv',
    'mirror_autonomous_batch',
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

_PAIR_SWAP_10 = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8)
_TENSION_SWAP_20 = tuple(4 * s + k for s in range(5) for k in (2, 3, 0, 1))
_SUPPORT_SWAP_20 = tuple(2 * p + k for p in range(10) for k in (1, 0))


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


class AutonomousPhaseEnv:
    """Batch-parallel GPU environment for v6 mode-free pure-proprioceptive phase transitions."""

    def __init__(
        self,
        n: int = 1024,
        hardware: HardwareConfig | None = None,
        task: AutonomousTaskConfig | None = None,
        dr: DomainRandConfig | None = None,
        reward_config: AutonomousRewardConfig | None = None,
        device: str = 'cuda',
        plate_solver: str = 'fused_cuda',
        seed: int = 7,
        noise: bool = True,
        forced_regime: int | None = None,
        settle_ticks: int = 120,
        rom_tangent_interval: int = 4,
    ):
        self.n = int(n)
        if hardware is None:
            hardware = HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard')
        if hardware.tendon_pairing != 'independent_10d':
            raise ValueError('AutonomousPhaseEnv requires 14D independent_10d hardware')
        self.hw = hardware
        self.task = task or AutonomousTaskConfig()
        self.dr = dr or DomainRandConfig()
        self.reward_config = reward_config or AutonomousRewardConfig()
        self.noise = bool(noise)
        self.forced_regime = forced_regime
        self.stage = int(self.task.stage)
        self.include_q_err = bool(self.task.include_q_err)
        self.include_path_obs = bool(getattr(self.task, 'include_path_obs', False))
        self.rom_tangent_interval = max(1, int(rom_tangent_interval))
        self._rom_rng_seed = ((int(seed) * 0x9E3779B97F4A7C15 + 1) & 0x7FFFFFFFFFFFFFFF)

        self.sensor_dt = float(self.task.sensor_dt_s)
        self.policy_dt = float(self.task.policy_dt_s)
        self.physics_dt = float(self.task.physics_dt_s)
        self.elements_per_strip = int(self.task.elements_per_strip)
        self.steps_per_action = round(self.policy_dt / self.sensor_dt)
        self.substeps_per_sensor = round(self.sensor_dt / self.physics_dt)
        self.episode_policy_steps = round(self.task.episode_seconds / self.policy_dt)
        self.command_switch_steps = max(1, round(self.task.command_switch_s / self.policy_dt))
        self.history_len = int(self.task.history_len)
        self.action_size = 14
        self.est_size = 7

        self.yaw_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.yaw_filter_tau_s, 1e-4))
        self.yaw_slew = self.hw.yaw_slew_rad_s * self.sensor_dt
        self.servo_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.servo_filter_tau_s, 1e-4))
        self.servo_slew = self.hw.servo_slew_rad_s * self.sensor_dt

        if device != 'cuda':
            solver = 'segment_lu'
        elif plate_solver == 'rom_cuda':
            from serpworm.physics.rom_cuda import is_available as rom_ok
            solver = 'rom_cuda' if rom_ok() else 'segment_lu'
        elif plate_solver == 'fused_cuda':
            from serpworm.physics.fused_cuda import is_available as fused_ok
            solver = 'fused_cuda' if fused_ok() else 'segment_lu'
        else:
            solver = plate_solver
        self._is_rom = (solver == 'rom_cuda')

        graph_steps = self.substeps_per_sensor if solver == 'fused_cuda' else 1
        if solver not in ('fused_cuda', 'rom_cuda'):
            for cand in (8, 5, 4, 2):
                if self.substeps_per_sensor % cand == 0 and cand <= 8:
                    graph_steps = cand
                    break

        # 1. Single-instance neutral settling on open hard floor
        if self._is_rom:
            from serpworm.physics.rom_core import RomCore
            settler = RomCore(
                5, 1, dt=self.physics_dt, device=device, hardware=self.hw,
                tangent_interval=self.rom_tangent_interval,
            )
        else:
            settler = GPUCore(
                5, 1, dt=self.physics_dt, device=device, plate_solver=solver,
                hardware=self.hw, elements_per_strip=self.elements_per_strip, tangent_interval=1,
            )
            if device == 'cuda':
                settler.capture(graph_steps)
        pre_ticks = min(20, max(1, int(settle_ticks) // 6))
        post_ticks = max(1, int(settle_ticks) - pre_ticks)
        for _ in range(pre_ticks):
            settler.advance_steps(self.substeps_per_sensor)
        settler.target.fill_(self.hw.servo_neutral_rad)
        for _ in range(post_ticks):
            settler.advance_steps(self.substeps_per_sensor)
        if bool(settler.failed) or not bool(torch.isfinite(settler.x).all()):
            raise RuntimeError('Neutral settling failed for AutonomousPhaseEnv')
        settled_single = {k: getattr(settler, k).clone() for k in STATE_KEYS}
        rom_model = settler.rom if self._is_rom else None
        del settler

        if self._is_rom:
            from serpworm.physics.rom_core import RomCore
            self.c = RomCore(
                5, self.n, dt=self.physics_dt, device=device, hardware=self.hw,
                rom=rom_model, tangent_interval=self.rom_tangent_interval,
            )
        else:
            self.c = GPUCore(
                5, self.n, dt=self.physics_dt, device=device, plate_solver=solver,
                hardware=self.hw, elements_per_strip=self.elements_per_strip, tangent_interval=1,
            )
        for k, val in settled_single.items():
            getattr(self.c, k).copy_(val.expand(self.n, *val.shape[1:]))
        if device == 'cuda' and not self._is_rom:
            self.c.capture(graph_steps)
        self.initial = {k: getattr(self.c, k).clone() for k in STATE_KEYS}
        self._init_single = {k: val[0].contiguous() for k, val in settled_single.items()}

        self.device, self.dtype = self.c.device, self.c.dtype
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))

        # Control & state buffers
        self.servo_neutral = torch.full((self.n, 10), self.hw.servo_neutral_rad, device=self.device, dtype=self.dtype)
        self.servo_targets = self.servo_neutral.clone()
        self.yaw_targets = torch.zeros((self.n, 4), device=self.device, dtype=self.dtype)
        self.prev_action = torch.zeros((self.n, 14), device=self.device, dtype=self.dtype)
        self.prev_action_delta = torch.zeros((self.n, 14), device=self.device, dtype=self.dtype)
        self.cmd = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.step_count = torch.zeros(self.n, device=self.device, dtype=torch.long)

        # Regime & dynamic terrain tracking (ONLY for environment simulation, Critic, & logging)
        self.regime_id = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.terrain_id = torch.zeros(self.n, device=self.device, dtype=torch.long)  # 0=hard, 1=carpet, 2=soft_soil
        self.post_pipe_soil = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.has_entered_pipe = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.has_exited_pipe = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.last_in_pipe = torch.zeros(self.n, device=self.device, dtype=torch.bool)

        # Sensing & kinematics buffers
        self.prev_angles = torch.zeros((self.n, 14), device=self.device, dtype=self.dtype)
        self.dq = torch.zeros((self.n, 14), device=self.device, dtype=self.dtype)
        self.delayed_raw = torch.zeros((self.n, 20), device=self.device, dtype=self.dtype)
        self.filtered_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.long_filtered_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.long_mean_yaw = torch.zeros((self.n, 4), device=self.device, dtype=self.dtype)
        self.last_body_vel = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.last_clearance = torch.full((self.n,), 0.03, device=self.device, dtype=self.dtype)
        self.wall_ema = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.wall_signed_ema = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_wall_max = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_wall_mean = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_strip_wall_mean = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_min_strip_z = torch.full((self.n,), 0.05, device=self.device, dtype=self.dtype)
        self.prev_pipe_arc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.filtered_v_arc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_v_arc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_slip_scalar = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.last_guard_reasons: dict[str, torch.Tensor] = {}
        self.last_reward_terms: dict[str, torch.Tensor] = {}

        # DR & sensor bias state
        self.dr_params = torch.zeros((self.n, 4), device=self.device, dtype=self.dtype)
        self.dr_scale = 1.0 if self.dr.enabled else 0.0
        self.joint_bias = torch.zeros((self.n, 14), device=self.device, dtype=self.dtype)
        self.gyro_bias = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.gravity_rot = torch.eye(3, device=self.device, dtype=self.dtype)[None].repeat(self.n, 1, 1)
        self.servo_gain_env = torch.full((self.n, 1), self.servo_gain, device=self.device, dtype=self.dtype)
        self.yaw_gain_env = torch.full((self.n, 1), self.yaw_gain, device=self.device, dtype=self.dtype)
        self.servo_slew_env = torch.full((self.n, 1), self.servo_slew, device=self.device, dtype=self.dtype)
        self.yaw_slew_env = torch.full((self.n, 1), self.yaw_slew, device=self.device, dtype=self.dtype)
        self.base_wheel_mu = torch.full((self.n,), self.hw.wheel_mu, device=self.device, dtype=self.dtype)
        self.dr_mu_scale = torch.ones((self.n,), device=self.device, dtype=self.dtype)
        self.dr_terr_scale = torch.ones((self.n, 5), device=self.device, dtype=self.dtype)
        self._push_interval_steps = (
            max(1, round(float(getattr(self.dr, 'push_interval_s', 0.0)) / self.policy_dt))
            if float(getattr(self.dr, 'push_interval_s', 0.0)) > 0.0 else 0
        )

        # Frame size:
        # 51D = 14 q + 14 dq + 3 gyro + 3 proj_g + 14 prev_act + 3 cmd
        # 65D = 51D + 14 q_err (pure software target - encoder)
        # 69D = 65D + 4 path_feat [cte, herr, look_herr, path_active] (Plan B)
        self._base_frame_size = 51 + (14 if self.include_q_err else 0)
        self.frame_size = self._base_frame_size + (4 if self.include_path_obs else 0)
        self._has_clutch_drag = bool(self.hw.wheel_clutch_drag_nm > 0.0)
        # 108 legacy (102 core v6 + 6 DR/physics); +1 clutch_drag_nm when Option-1 needle clutch is active
        self.privileged_size = 109 if self._has_clutch_drag else 108
        self.history = torch.zeros((self.n, self.history_len, self._base_frame_size), device=self.device, dtype=torch.float32)
        self.path_history = torch.zeros((self.n, self.history_len, 4), device=self.device, dtype=torch.float32)
        self.path_active = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.open_path_cfg = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)  # [x0, y0, kappa]

        self.angle_scale = torch.tensor(
            [max(self.hw.servo_max_rad, 1e-3)] * 10 + [max(self.hw.yaw_action_limit_rad, 1e-3)] * 4,
            device=self.device, dtype=self.dtype,
        )
        self.noise_scale = torch.tensor(
            [0.002] * 14 + [0.01] * 3 + [0.005] * 3, device=self.device, dtype=self.dtype,
        )
        self._vscale = torch.tensor(
            [max(0.05, self.task.vx_max_mm_s * 1e-3), 0.02, max(0.10, self.task.wz_max_rad_s)],
            device=self.device, dtype=self.dtype,
        )
        self._last_q = torch.zeros((self.n, 4), device=self.device, dtype=self.dtype)
        self._eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None]
        self._wall_off_row = torch.tensor([0.0, 1e6, 1e6, -1e6, 0.0], device=self.device, dtype=self.dtype)[None]
        self._nom_dyn = torch.tensor(
            [
                self.hw.ratchet_backlash_rad,
                self.hw.wheel_static_mu_ratio,
                self.hw.wheel_patch_radius_m,
                self.hw.tendon_capstan_mu_theta,
                self.hw.tendon_slack_m,
                self.hw.yaw_static_friction_nm,
                self.hw.servo_deadband_rad,
                self.hw.wheel_clutch_drag_nm,
            ],
            device=self.device, dtype=self.dtype,
        )[None]
        # Precomputed diverse_v8 pipe regime parameter tables [10 regimes, 7 cols: r_in, d_xb, R_b, ang, L_ex, z_c, r_fil]
        self._v8_ptype = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0], device=self.device, dtype=self.dtype)
        self._v8_pipe_lo = torch.tensor([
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
        ], device=self.device, dtype=self.dtype)
        self._v8_pipe_span = torch.tensor([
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
        ], device=self.device, dtype=self.dtype)
        self.frame_flip = torch.tensor([-1.0, -1.0, 1.0], device=self.device, dtype=self.dtype)
        self.no_reset = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        owners = torch.arange(10, device=self.device).repeat_interleave(2)
        self.wheel_pair = owners[:, None] != owners[None, :]
        self.wheel_pair_indices = active_pair_indices(self.wheel_pair)
        if self.task.diverse_v8:
            probs = self.task.diverse_v8_probs
        elif self.task.curved_pipes:
            probs = self.task.curved_regime_probs
        else:
            probs = self.task.regime_probs
        self.regime_cdf = torch.tensor(probs, device=self.device, dtype=self.dtype).cumsum(0)
        self.regime_cdf = self.regime_cdf / self.regime_cdf[-1]

        # Prebuild terrain table [5, 6] on device (hard, carpet, soft_soil, gravel, grass)
        self._use_gpipe_mode = bool(self.task.curved_pipes or self.task.diverse_v8)
        terr_src = TERRAIN_PROFILES_V9_NEEDLE if self._has_clutch_drag else TERRAIN_PROFILES
        self._hard_rolling_nom = (
            float(self.hw.wheel_rolling)
            if (self._use_gpipe_mode or self._has_clutch_drag)
            else float(terr_src['hard'][0])
        )
        hard_prof = (
            self._hard_rolling_nom,
            terr_src['hard'][1],
            terr_src['hard'][2],
            terr_src['hard'][3],
            float(self.hw.wheel_mu_lat_ratio) if self._has_clutch_drag else terr_src['hard'][4],
            float(self.hw.wheel_mu) if self._has_clutch_drag else terr_src['hard'][5],
        )
        self._terrain_table = torch.tensor(
            [
                hard_prof,
                terr_src['carpet'],
                terr_src['soft_soil'],
                terr_src['gravel'],
                terr_src['grass'],
            ],
            device=self.device, dtype=self.dtype,
        )
        if self._is_rom:
            rc = self.reward_config
            drag_denom = max(0.22 - self._hard_rolling_nom, 0.05) if self._use_gpipe_mode else 0.20
            self._rom_post_cfg = torch.tensor(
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
                    self.policy_dt, float(self.steps_per_action),
                    self.hw.wheel_clearance_min_m, self.hw.wheel_clearance_soft_m,
                    max(self.hw.servo_max_rad - self.hw.servo_min_rad, 1e-3),
                    max(self.hw.yaw_action_limit_rad, 1e-3),
                    self.hw.yaw_hard_limit_rad, self.hw.min_upright_cos, self.hw.min_plate_height_m,
                    self.hw.plate_stop_gap_m,
                    max(0.05, self.task.vx_max_mm_s * 1e-3), max(0.10, self.task.wz_max_rad_s),
                    self.hw.yaw_torque_limit_nm,
                    self._hard_rolling_nom, drag_denom, self.hw.servo_neutral_rad,
                    1.0 if self._has_clutch_drag else 0.0,
                ],
                device=self.device, dtype=torch.float32,
            ).contiguous()
            self._rom_flags = torch.zeros(2, device=self.device, dtype=torch.int32)
            self._rom_info_scalars = torch.empty((self.n, 6), device=self.device, dtype=torch.float32)
            self._rom_guards = torch.empty((self.n, 5), device=self.device, dtype=torch.bool)
            self._rom_reward = torch.empty((self.n,), device=self.device, dtype=torch.float32)
            self._rom_term = torch.empty((self.n,), device=self.device, dtype=torch.bool)
            self._rom_trunc = torch.empty((self.n,), device=self.device, dtype=torch.bool)
            self._rom_tobs = torch.empty((self.n, self.history_len, self._base_frame_size), device=self.device, dtype=torch.float32)
            self._rom_tpriv = torch.empty((self.n, self.privileged_size), device=self.device, dtype=torch.float32)
            self._rom_test = torch.empty((self.n, self.est_size), device=self.device, dtype=torch.float32)
            self._rom_rst_obs = torch.zeros((self.n, self.history_len, self._base_frame_size), device=self.device, dtype=torch.float32)
            self._rom_rst_priv = torch.zeros((self.n, self.privileged_size), device=self.device, dtype=torch.float32)
            self._rom_rst_est = torch.zeros((self.n, self.est_size), device=self.device, dtype=torch.float32)
            if self.task.diverse_v8:
                self._sync_rom_reset_cfg()

        self.obs, self.critic_obs, self.est_target = self.reset(torch.ones(self.n, device=self.device, dtype=torch.bool))

    def _sync_rom_reset_cfg(self) -> None:
        """Pack current stage/DR/command bounds into compact GPU vectors for fused rom_reset_sample_v8."""
        scale = float(self.dr_scale) if self.dr.enabled else 0.0
        vx_lo = self.task.vx_min_mm_s * 1e-3
        vx_hi = self.task.vx_max_mm_s * 1e-3
        if self._has_clutch_drag:
            pipe_lo = min(0.055, 0.50 * vx_hi)
            pipe_hi = max(pipe_lo + 1e-3, 0.80 * vx_hi)
        else:
            pipe_lo = min(0.070, vx_hi)
            pipe_hi = vx_hi
        self._rom_hw_nom = torch.tensor(
            [
                self.hw.rayleigh_beta,
                self.hw.yaw_kp_nm_rad,
                self.hw.yaw_kd_nms_rad,
                self.hw.yaw_torque_limit_nm,
                self.hw.servo_torque_limit_nm,
                self.hw.yaw_speed_limit_rad_s,
                self.hw.servo_speed_limit_rad_s,
                self.servo_gain,
                self.yaw_gain,
                self.servo_slew,
                self.yaw_slew,
                self.sensor_dt,
                max(self.hw.servo_filter_tau_s, 1e-4),
                max(self.hw.yaw_filter_tau_s, 1e-4),
                vx_lo, vx_hi, pipe_lo, pipe_hi,
                self.task.stop_fraction, self.task.wz_max_rad_s, self.task.straight_fraction,
                0.0, 0.0, 0.0,
            ],
            device=self.device, dtype=torch.float32,
        ).contiguous()

        def _interp(lo: float, hi: float, nom: float) -> tuple[float, float]:
            return nom + scale * (lo - nom), nom + scale * (hi - nom)

        def _dr_range(name: str, v9_default: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
            val = getattr(self.dr, name, fallback)
            if self._has_clutch_drag and val == getattr(_LEGACY_DR_DEFAULTS, name):
                return v9_default
            return val

        if self._has_clutch_drag:
            mu_lo, mu_hi = _dr_range('wheel_mu_range', (0.45, 0.95), (0.45, 0.95))
            r_lo_abs, r_hi_abs = _dr_range('wheel_rolling_range', (0.015, 0.050), (0.015, 0.050))
            lat_lo_abs, lat_hi_abs = _dr_range('wheel_mu_lat_ratio_range', (0.90, 1.15), (0.90, 1.15))
            hard_mu_nom = max(float(self._terrain_table[0, 5]), 1e-6)
            hard_roll_nom = max(float(self._terrain_table[0, 0]), 1e-6)
            hard_lat_nom = max(float(self._terrain_table[0, 4]), 1e-6)
            mu_b = _interp(mu_lo / hard_mu_nom, mu_hi / hard_mu_nom, 1.0)
            roll_lo, roll_hi = r_lo_abs / hard_roll_nom, r_hi_abs / hard_roll_nom
            lat_lo, lat_hi = lat_lo_abs / hard_lat_nom, lat_hi_abs / hard_lat_nom
        else:
            mu_b = _interp(0.70, 1.25, 1.0)
            roll_lo, roll_hi = (0.42, 1.65) if self._use_gpipe_mode else (0.75, 1.35)
            lat_lo, lat_hi = 0.85, 1.20

        bl_lo, bl_hi = _dr_range('ratchet_backlash_deg_range', (0.5, 3.0), (4.0, 18.0))
        smr_lo, smr_hi = _dr_range('wheel_static_mu_ratio_range', (1.00, 1.30), (1.00, 1.35))
        if self.hw.wheel_patch_radius_m > 0.0:
            pr_lo, pr_hi = _dr_range('wheel_patch_radius_range', (0.0025, 0.0065), (0.004, 0.013))
            pr_b = _interp(pr_lo, pr_hi, self.hw.wheel_patch_radius_m)
        else:
            pr_b = (0.0, 0.0)
        cap_b = _interp(*getattr(self.dr, 'capstan_mu_theta_range', (0.04, 0.36)), self.hw.tendon_capstan_mu_theta)
        slack_jit = float(getattr(self.dr, 'tendon_slack_jitter_m', 0.0)) * scale
        slack_b = (self.hw.tendon_slack_m - slack_jit, self.hw.tendon_slack_m + slack_jit)
        ysf_b = _interp(*getattr(self.dr, 'yaw_static_friction_range', (0.0, 0.18)), self.hw.yaw_static_friction_nm)
        db_lo, db_hi = getattr(self.dr, 'servo_deadband_deg_range', (0.0, 1.8))
        db_b = _interp(math.radians(db_lo), math.radians(db_hi), self.hw.servo_deadband_rad)
        if self._has_clutch_drag:
            cd_lo, cd_hi = getattr(self.dr, 'clutch_drag_nm_range', (0.0006, 0.0040))
            cd_b = _interp(cd_lo, cd_hi, self.hw.wheel_clutch_drag_nm)
        else:
            cd_b = (0.0, 0.0)
        ms_b = _interp(*self.dr.mass_scale_range, 1.0)
        pm_jit = float(getattr(self.dr, 'plate_mass_jitter', 0.0)) * scale
        rb_lo, rb_hi = getattr(self.dr, 'rayleigh_beta_range', (0.0002, 0.0018))
        rb_b = _interp(rb_lo, rb_hi, self.hw.rayleigh_beta)
        slope_max = math.tan(math.radians(float(getattr(self.dr, 'ground_slope_deg_max', 0.0)) * scale))
        wave_max = float(getattr(self.dr, 'ground_wave_amp_max_m', 0.0)) * scale
        wk_lo, wk_hi = getattr(self.dr, 'ground_wave_k_range', (6.0, 14.0))
        kp_b = _interp(*self.dr.yaw_kp_scale_range, 1.0)
        kd_b = _interp(*getattr(self.dr, 'yaw_kd_scale_range', (0.70, 1.30)), 1.0)
        ts_b = _interp(*self.dr.torque_scale_range, 1.0)
        ss_b = _interp(*self.dr.speed_scale_range, 1.0)
        tau_b = _interp(*getattr(self.dr, 'filter_tau_scale_range', (0.70, 1.45)), 1.0)
        jb_rad = scale * math.radians(float(getattr(self.dr, 'joint_bias_deg', 0.0)))
        gb_rad_s = scale * float(getattr(self.dr, 'gyro_bias_rad_s', 0.0))
        gt_rad = scale * math.radians(float(getattr(self.dr, 'gravity_tilt_bias_deg', 0.0)))
        kw_lo, kw_hi = self.task.pipe_k_wall_range

        bounds = [
            mu_b,
            _interp(roll_lo, roll_hi, 1.0),
            _interp(0.65, 1.45, 1.0),
            _interp(0.75, 1.30, 1.0),
            _interp(0.60, 1.40, 1.0),
            _interp(lat_lo, lat_hi, 1.0),
            _interp(math.radians(bl_lo), math.radians(bl_hi), self.hw.ratchet_backlash_rad),
            _interp(smr_lo, smr_hi, self.hw.wheel_static_mu_ratio),
            pr_b, cap_b, slack_b, ysf_b, db_b, cd_b,
            ms_b, (-pm_jit, pm_jit), rb_b,
            (-slope_max, slope_max), (0.0, wave_max), (wk_lo, wk_hi),
            kp_b, kd_b, ts_b, ss_b, tau_b,
            (-jb_rad, jb_rad), (-gb_rad_s, gb_rad_s), (-gt_rad, gt_rad),
            (kw_lo, kw_hi),
        ]
        self._rom_dr_lo = torch.tensor([b[0] for b in bounds], device=self.device, dtype=torch.float32).contiguous()
        self._rom_dr_hi = torch.tensor([b[1] for b in bounds], device=self.device, dtype=torch.float32).contiguous()

    def set_stage(self, stage: int, dr_scale: float | None = None) -> None:
        self.stage = int(stage)
        if self.stage >= 3:
            self.dr.enabled = True
            if dr_scale is not None:
                self.dr_scale = float(max(0.0, min(1.0, dr_scale)))
            elif self.dr_scale <= 0.0:
                self.dr_scale = 1.0
        if self._is_rom and self.task.diverse_v8:
            self._sync_rom_reset_cfg()

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(max(0.0, min(1.0, scale)))
        if self._is_rom and self.task.diverse_v8:
            self._sync_rom_reset_cfg()

    def _rand(self, *shape):
        return torch.rand(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def _randn(self, *shape):
        return torch.randn(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def _is_pipe_regime(self) -> torch.Tensor:
        if self.task.diverse_v8:
            return (self.regime_id >= 1) & (self.regime_id <= 8)
        if self.task.curved_pipes:
            return (self.regime_id >= 1) & (self.regime_id <= 4)
        return (self.regime_id == 1) | (self.regime_id == 2)

    def _is_soil_regime(self) -> torch.Tensor:
        if self.task.diverse_v8:
            return self.regime_id == 9
        return (self.regime_id == 5) if self.task.curved_pipes else (self.regime_id == 3)

    def _apply_terrain_ids(self, mask: torch.Tensor, terr_ids: torch.Tensor) -> None:
        """Write per-env ARPC terrain tensors in-place (zero CUDA graph recapture)."""
        prof = self._terrain_table[terr_ids]  # [B, 6]
        self.terrain_id.copy_(torch.where(mask, terr_ids, self.terrain_id))
        terr_eff = prof[:, :5] * self.dr_terr_scale
        if self._has_clutch_drag:
            terr_eff[:, 0] = terr_eff[:, 0].clamp(0.012, 0.280)
        elif self._use_gpipe_mode:
            terr_eff[:, 0] = terr_eff[:, 0].clamp(0.020, 0.280)
        terr_eff[:, 2] = torch.where(prof[:, 2] <= 1.0 + 1e-6, prof[:, 2], terr_eff[:, 2].clamp_min(1.05))
        self.c.env_terrain.copy_(torch.where(mask[:, None], terr_eff, self.c.env_terrain))
        self.base_wheel_mu.copy_(torch.where(mask, prof[:, 5], self.base_wheel_mu))
        eff_mu = (self.base_wheel_mu * self.dr_mu_scale).clamp(0.35, 1.25)
        self.c.wheel_mu.copy_(torch.where(mask[:, None, None], eff_mu[:, None, None], self.c.wheel_mu))

    def _sample_regimes_and_geometry(self, mask: torch.Tensor) -> None:
        if self.task.diverse_v8:
            # Draw all scalar random numbers in 1 single GPU kernel instead of 40 separate launches!
            U = self._rand(self.n, 13)
            if self.forced_regime is not None:
                reg = torch.full((self.n,), int(self.forced_regime), device=self.device, dtype=torch.long)
            else:
                reg = torch.searchsorted(self.regime_cdf, U[:, 0].contiguous()).clamp_max(len(self.regime_cdf) - 1)
            self.regime_id.copy_(torch.where(mask, reg, self.regime_id))

            # Natural outdoor terrain regime (reg=9): 35% gravel, 35% grass, 20% soft_soil, 10% carpet (ZERO steps!)
            u_nat = U[:, 1]
            nat_pick = torch.where(
                u_nat < 0.35, 3,
                torch.where(u_nat < 0.70, 4, torch.where(u_nat < 0.90, 2, 1)),
            )
            terr = torch.where(reg == 9, nat_pick, 0)
            self._apply_terrain_ids(mask, terr)
            p_soil = torch.where((reg == 1) | (reg == 6), 0.55, 0.35)
            self.post_pipe_soil.copy_(torch.where(mask, U[:, 2] < p_soil, self.post_pipe_soil))

            # Disable legacy straight wall_cfg; populate unified pipe_cfg[B, 12] via vectorized table lookup
            self.c.wall_cfg.copy_(torch.where(mask[:, None], self._wall_off_row, self.c.wall_cfg))

            head_x = self.c.x[:, 9, 0]
            y0 = self.c.x[:, :10, 1].mean(-1)
            sgn = torch.where(U[:, 3] < 0.5, 1.0, -1.0)
            ahead = 0.04 + 0.22 * U[:, 4]
            lo_k, hi_k = self.task.pipe_k_wall_range
            kw = lo_k + (hi_k - lo_k) * U[:, 5]

            is_pipe = (reg >= 1) & (reg <= 8)
            p_vals = self._v8_pipe_lo[reg] + self._v8_pipe_span[reg] * U[:, 6:13]
            x_en = torch.where(is_pipe, head_x - ahead, 1e6)
            x_b = torch.where(is_pipe, (head_x - ahead) - p_vals[:, 1], -1e6)
            pcfg = torch.stack((
                self._v8_ptype[reg],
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

            self.c.pipe_cfg.copy_(torch.where(mask[:, None], pcfg, self.c.pipe_cfg))
            self.has_entered_pipe.copy_(torch.where(mask, False, self.has_entered_pipe))
            self.has_exited_pipe.copy_(torch.where(mask, False, self.has_exited_pipe))
            return

        if self.task.curved_pipes:
            if self.forced_regime is not None:
                reg = torch.full((self.n,), int(self.forced_regime), device=self.device, dtype=torch.long)
            else:
                u = self._rand(self.n)
                reg = torch.zeros(self.n, device=self.device, dtype=torch.long)
                for rid in range(1, len(self.regime_cdf)):
                    reg = torch.where(u >= self.regime_cdf[rid - 1], torch.full_like(reg, rid), reg)
            self.regime_id.copy_(torch.where(mask, reg, self.regime_id))

            soil_pick = torch.where(self._rand(self.n) < 0.40, torch.ones_like(reg), torch.full_like(reg, 2))
            terr = torch.where(reg == 5, soil_pick, torch.zeros_like(reg))
            self._apply_terrain_ids(mask, terr)
            p_soil = torch.where(reg == 1, 0.50, 0.35)
            self.post_pipe_soil.copy_(torch.where(mask, self._rand(self.n) < p_soil, self.post_pipe_soil))

            # Disable legacy straight wall_cfg; populate unified pipe_cfg[B, 12]
            wcfg = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
            wcfg[:, 1] = 1e6
            wcfg[:, 2] = 1e6
            wcfg[:, 3] = -1e6
            self.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, self.c.wall_cfg))

            head_x = self.c.x[:, 9, 0]
            y0 = self.c.x[:, :10, 1].mean(-1)
            sgn = torch.where(self._rand(self.n) < 0.5, 1.0, -1.0)
            ahead = 0.04 + 0.22 * self._rand(self.n)
            lo_k, hi_k = self.task.pipe_k_wall_range
            kw = lo_k + (hi_k - lo_k) * self._rand(self.n)

            pcfg = torch.zeros((self.n, 12), device=self.device, dtype=self.dtype)
            pcfg[:, 2] = 1e6
            pcfg[:, 3] = 1e6
            pcfg[:, 4] = -1e6
            pcfg[:, 5] = 0.50
            pcfg[:, 7] = sgn
            pcfg[:, 8] = 0.75
            pcfg[:, 9] = 0.118
            pcfg[:, 11] = 0.008

            # Regime 1: straight transparent cylinder (ID 232-248 mm)
            m1 = reg == 1
            x_en1 = head_x - ahead
            x_ex1 = x_en1 - (0.75 + 0.35 * self._rand(self.n))
            r1 = 0.116 + 0.008 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m1, 1.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m1, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m1, r1, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m1, x_en1, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m1, x_ex1, pcfg[:, 4])
            pcfg[:, 10] = torch.where(m1, kw, pcfg[:, 10])

            # Regime 2: 90-deg smooth circular arc pipe (ID 244-256 mm, R=0.48-0.56 m)
            m2 = reg == 2
            x_en2 = head_x - ahead
            x_b2 = x_en2 - (0.18 + 0.14 * self._rand(self.n))
            R2 = 0.48 + 0.08 * self._rand(self.n)
            r2 = 0.122 + 0.006 * self._rand(self.n)
            lex2 = 0.60 + 0.20 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m2, 2.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m2, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m2, r2, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m2, x_en2, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m2, x_b2, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m2, R2, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m2, 0.5 * math.pi, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m2, lex2, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m2, kw, pcfg[:, 10])

            # Regime 3: S-curve double-arc pipe (ID 244-256 mm, R=0.50-0.58 m, +/-55..65 deg)
            m3 = reg == 3
            x_en3 = head_x - ahead
            x_b3 = x_en3 - (0.16 + 0.14 * self._rand(self.n))
            R3 = 0.50 + 0.08 * self._rand(self.n)
            ang3 = math.radians(55.0) + math.radians(10.0) * self._rand(self.n)
            r3 = 0.122 + 0.006 * self._rand(self.n)
            lex3 = 0.55 + 0.20 * self._rand(self.n)
            pcfg[:, 0] = torch.where(m3, 3.0, pcfg[:, 0])
            pcfg[:, 1] = torch.where(m3, y0, pcfg[:, 1])
            pcfg[:, 2] = torch.where(m3, r3, pcfg[:, 2])
            pcfg[:, 3] = torch.where(m3, x_en3, pcfg[:, 3])
            pcfg[:, 4] = torch.where(m3, x_b3, pcfg[:, 4])
            pcfg[:, 5] = torch.where(m3, R3, pcfg[:, 5])
            pcfg[:, 6] = torch.where(m3, ang3, pcfg[:, 6])
            pcfg[:, 8] = torch.where(m3, lex3, pcfg[:, 8])
            pcfg[:, 10] = torch.where(m3, kw, pcfg[:, 10])

            # Regime 4: Sharp 90-deg right-angle transparent square L-duct (W=256-268 mm, H=245 mm, r_fillet=8 mm)
            m4 = reg == 4
            x_en4 = head_x - ahead
            x_b4 = x_en4 - (0.28 + 0.14 * self._rand(self.n))
            hw4 = 0.128 + 0.006 * self._rand(self.n)
            lex4 = 0.65 + 0.20 * self._rand(self.n)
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

            self.c.pipe_cfg.copy_(torch.where(mask[:, None], pcfg, self.c.pipe_cfg))
            self.has_entered_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_entered_pipe))
            self.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_exited_pipe))
            return

        if self.forced_regime is not None:
            reg = torch.full((self.n,), int(self.forced_regime), device=self.device, dtype=torch.long)
        else:
            u = self._rand(self.n)
            reg = torch.zeros(self.n, device=self.device, dtype=torch.long)
            reg = torch.where(u >= self.regime_cdf[0], torch.ones_like(reg), reg)
            reg = torch.where(u >= self.regime_cdf[1], torch.full_like(reg, 2), reg)
            reg = torch.where(u >= self.regime_cdf[2], torch.full_like(reg, 3), reg)
        self.regime_id.copy_(torch.where(mask, reg, self.regime_id))

        # Initial terrain per regime: 0,1,2 start on hard; 3 starts on carpet (40%) or soft_soil (60%)
        soil_pick = torch.where(self._rand(self.n) < 0.40, torch.ones_like(reg), torch.full_like(reg, 2))
        terr = torch.where(reg == 3, soil_pick, torch.zeros_like(reg))
        self._apply_terrain_ids(mask, terr)
        self.post_pipe_soil.copy_(torch.where(mask, self._rand(self.n) < 0.50, self.post_pipe_soil))

        # Pipe wall geometry: [y_center, y_allow, x_entry, x_exit, k_wall]
        head_x = self.c.x[:, 9, 0]  # ~ -0.83 m
        lo_y, hi_y = self.task.pipe_y_allow_range_m
        y_allow = lo_y + (hi_y - lo_y) * self._rand(self.n)
        lo_a, hi_a = self.task.pipe_entry_ahead_range_m
        ahead = lo_a + (hi_a - lo_a) * self._rand(self.n)
        lo_l, hi_l = self.task.pipe_length_range_m
        plen = lo_l + (hi_l - lo_l) * self._rand(self.n)
        lo_d, hi_d = self.task.pipe_direct_exit_range_m
        dlen = lo_d + (hi_d - lo_d) * self._rand(self.n)
        lo_k, hi_k = self.task.pipe_k_wall_range
        kw = lo_k + (hi_k - lo_k) * self._rand(self.n)

        wcfg = torch.zeros((self.n, 5), device=self.device, dtype=self.dtype)
        wcfg[:, 1] = 1e6
        wcfg[:, 2] = 1e6
        wcfg[:, 3] = -1e6
        wcfg[:, 4] = 0.0

        # Regime 1: approach -> pipe entry -> pipe exit
        is_r1 = reg == 1
        wcfg[:, 0] = torch.where(is_r1, self.c.x[:, :10, 1].mean(-1), wcfg[:, 0])
        wcfg[:, 1] = torch.where(is_r1, y_allow, wcfg[:, 1])
        wcfg[:, 2] = torch.where(is_r1, head_x - ahead, wcfg[:, 2])
        wcfg[:, 3] = torch.where(is_r1, head_x - ahead - plen, wcfg[:, 3])
        wcfg[:, 4] = torch.where(is_r1, kw, wcfg[:, 4])

        # Regime 2: starts directly inside narrow pipe -> finite exit
        is_r2 = reg == 2
        wcfg[:, 0] = torch.where(is_r2, self.c.x[:, :10, 1].mean(-1), wcfg[:, 0])
        wcfg[:, 1] = torch.where(is_r2, y_allow, wcfg[:, 1])
        wcfg[:, 2] = torch.where(is_r2, torch.full_like(head_x, 10.0), wcfg[:, 2])
        wcfg[:, 3] = torch.where(is_r2, head_x - dlen, wcfg[:, 3])
        wcfg[:, 4] = torch.where(is_r2, kw, wcfg[:, 4])

        self.c.wall_cfg.copy_(torch.where(mask[:, None], wcfg, self.c.wall_cfg))
        self.has_entered_pipe.copy_(torch.where(mask, is_r2, self.has_entered_pipe))
        self.has_exited_pipe.copy_(torch.where(mask, torch.zeros_like(mask), self.has_exited_pipe))

    def _sample_commands(self, in_or_before_pipe: torch.Tensor) -> torch.Tensor:
        vx_lo = self.task.vx_min_mm_s * 1e-3
        vx_hi = self.task.vx_max_mm_s * 1e-3
        vx = vx_lo + (vx_hi - vx_lo) * self._rand(self.n)
        if self._has_clutch_drag:
            # Physically attainable pipe speed envelope under needle-clutch drag (e.g. 55..108 mm/s at vx_hi=135)
            pipe_lo = min(0.055, 0.50 * vx_hi)
            pipe_hi = max(pipe_lo + 1e-3, 0.80 * vx_hi)
            vx_pipe = pipe_lo + (pipe_hi - pipe_lo) * self._rand(self.n)
        else:
            # Legacy v5-v8: brisk pipe episodes (70..vx_hi) that reward post-exit speed recovery
            pipe_lo = min(0.070, vx_hi)
            vx_pipe = pipe_lo + (vx_hi - pipe_lo) * self._rand(self.n)
        vx = torch.where(in_or_before_pipe, vx_pipe, vx)

        is_stop = (self._rand(self.n) < self.task.stop_fraction) & (~in_or_before_pipe)
        vx = torch.where(is_stop, torch.zeros_like(vx), vx)

        wz = torch.zeros_like(vx)
        if self.stage >= 2:
            raw_wz = (2.0 * self._rand(self.n) - 1.0) * self.task.wz_max_rad_s
            straight = self._rand(self.n) < self.task.straight_fraction
            can_steer = (~is_stop) & (~straight) & (~in_or_before_pipe)
            wz = torch.where(can_steer, raw_wz, wz)

        return torch.stack((vx, wz, is_stop.to(self.dtype)), dim=-1)

    def _apply_domain_rand(self, mask: torch.Tensor) -> None:
        scale = float(self.dr_scale) if self.dr.enabled else 0.0
        eye3 = self._eye3
        nom_dyn = self._nom_dyn
        if (not self.dr.enabled) or scale <= 1e-6:
            self.dr_mu_scale.copy_(torch.where(mask, 1.0, self.dr_mu_scale))
            self.dr_terr_scale.copy_(torch.where(mask[:, None], 1.0, self.dr_terr_scale))
            self.c.env_dynamics.copy_(torch.where(mask[:, None], nom_dyn, self.c.env_dynamics))
            self.c.rayleigh_beta_env.copy_(torch.where(mask, self.hw.rayleigh_beta, self.c.rayleigh_beta_env))
            self.c.ground_geom.copy_(torch.where(mask[:, None], 0.0, self.c.ground_geom))
            self.c.mass_scale.copy_(torch.where(mask, 1.0, self.c.mass_scale))
            self.c.plate_masses.copy_(torch.where(mask[:, None], self.c.plate_masses_base[None, :], self.c.plate_masses))
            self.c.yaw_kp.copy_(torch.where(mask, self.hw.yaw_kp_nm_rad, self.c.yaw_kp))
            self.c.yaw_kd.copy_(torch.where(mask, self.hw.yaw_kd_nms_rad, self.c.yaw_kd))
            self.c.yaw_torque_limit.copy_(torch.where(mask, self.hw.yaw_torque_limit_nm, self.c.yaw_torque_limit))
            self.c.servo_torque_limit.copy_(torch.where(mask, self.hw.servo_torque_limit_nm, self.c.servo_torque_limit))
            self.c.yaw_speed_limit.copy_(torch.where(mask, self.hw.yaw_speed_limit_rad_s, self.c.yaw_speed_limit))
            self.c.servo_speed_limit.copy_(torch.where(mask, self.hw.servo_speed_limit_rad_s, self.c.servo_speed_limit))
            self.servo_gain_env.copy_(torch.where(mask[:, None], self.servo_gain, self.servo_gain_env))
            self.yaw_gain_env.copy_(torch.where(mask[:, None], self.yaw_gain, self.yaw_gain_env))
            self.servo_slew_env.copy_(torch.where(mask[:, None], self.servo_slew, self.servo_slew_env))
            self.yaw_slew_env.copy_(torch.where(mask[:, None], self.yaw_slew, self.yaw_slew_env))
            self.joint_bias.copy_(torch.where(mask[:, None], 0.0, self.joint_bias))
            self.gyro_bias.copy_(torch.where(mask[:, None], 0.0, self.gyro_bias))
            self.gravity_rot.copy_(torch.where(mask[:, None, None], eye3, self.gravity_rot))
            self.dr_params.copy_(torch.where(mask[:, None], 0.0, self.dr_params))
            return

        U_dr = self._rand(self.n, 30)
        u_col = [0]

        def _interp(lo: float, hi: float, nom: float) -> tuple[float, float]:
            return nom + scale * (lo - nom), nom + scale * (hi - nom)

        def _sample(lo: float, hi: float) -> torch.Tensor:
            c_idx = u_col[0]
            u_col[0] = c_idx + 1
            return lo + (hi - lo) * U_dr[:, c_idx]

        def _dr_range(name: str, v9_default: tuple[float, float], fallback: tuple[float, float]) -> tuple[float, float]:
            val = getattr(self.dr, name, fallback)
            if self._has_clutch_drag and val == getattr(_LEGACY_DR_DEFAULTS, name):
                return v9_default
            return val

        if self._has_clutch_drag:
            mu_lo, mu_hi = _dr_range('wheel_mu_range', (0.45, 0.95), (0.45, 0.95))
            r_lo_abs, r_hi_abs = _dr_range('wheel_rolling_range', (0.015, 0.050), (0.015, 0.050))
            lat_lo_abs, lat_hi_abs = _dr_range('wheel_mu_lat_ratio_range', (0.90, 1.15), (0.90, 1.15))
            hard_mu_nom = max(float(self._terrain_table[0, 5]), 1e-6)
            hard_roll_nom = max(float(self._terrain_table[0, 0]), 1e-6)
            hard_lat_nom = max(float(self._terrain_table[0, 4]), 1e-6)
            mus = _sample(*_interp(mu_lo / hard_mu_nom, mu_hi / hard_mu_nom, 1.0))
            roll_lo, roll_hi = r_lo_abs / hard_roll_nom, r_hi_abs / hard_roll_nom
            lat_lo, lat_hi = lat_lo_abs / hard_lat_nom, lat_hi_abs / hard_lat_nom
        else:
            mus = _sample(*_interp(0.70, 1.25, 1.0))
            roll_lo, roll_hi = (0.42, 1.65) if self._use_gpipe_mode else (0.75, 1.35)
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
        backlash = _sample(*_interp(math.radians(bl_lo), math.radians(bl_hi), self.hw.ratchet_backlash_rad)).clamp_min(0.0)
        smr_lo, smr_hi = _dr_range('wheel_static_mu_ratio_range', (1.00, 1.30), (1.00, 1.35))
        static_mu_r = _sample(*_interp(smr_lo, smr_hi, self.hw.wheel_static_mu_ratio)).clamp_min(1.0)
        if self.hw.wheel_patch_radius_m > 0.0:
            pr_lo, pr_hi = _dr_range('wheel_patch_radius_range', (0.0025, 0.0065), (0.004, 0.013))
            patch_r = _sample(*_interp(pr_lo, pr_hi, self.hw.wheel_patch_radius_m)).clamp_min(0.0)
        else:
            patch_r = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        cap_mt = _sample(*_interp(*getattr(self.dr, 'capstan_mu_theta_range', (0.04, 0.36)), self.hw.tendon_capstan_mu_theta)).clamp(0.0, 0.6)
        slack_jit = float(getattr(self.dr, 'tendon_slack_jitter_m', 0.0)) * scale
        slack_new = (self.hw.tendon_slack_m + _sample(-slack_jit, slack_jit)).clamp_min(0.0)
        yaw_sf = _sample(*_interp(*getattr(self.dr, 'yaw_static_friction_range', (0.0, 0.18)), self.hw.yaw_static_friction_nm)).clamp_min(0.0)
        db_lo, db_hi = getattr(self.dr, 'servo_deadband_deg_range', (0.0, 1.8))
        sv_db = _sample(*_interp(math.radians(db_lo), math.radians(db_hi), self.hw.servo_deadband_rad)).clamp_min(0.0)
        if self._has_clutch_drag:
            cd_lo, cd_hi = getattr(self.dr, 'clutch_drag_nm_range', (0.0006, 0.0040))
            clutch_drag = _sample(*_interp(cd_lo, cd_hi, self.hw.wheel_clutch_drag_nm)).clamp_min(0.0)
        else:
            clutch_drag = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        dyn_new = torch.stack((backlash, static_mu_r, patch_r, cap_mt, slack_new, yaw_sf, sv_db, clutch_drag), dim=-1)

        ms = _sample(*_interp(*self.dr.mass_scale_range, 1.0))
        pm_jit = float(getattr(self.dr, 'plate_mass_jitter', 0.0)) * scale
        if pm_jit > 0.0:
            pm_mult = 1.0 + (2.0 * self._rand(self.n, self.c.P) - 1.0) * pm_jit
            pm_new = (self.c.plate_masses_base[None, :] * pm_mult).clamp_min(0.08)
        else:
            pm_new = self.c.plate_masses_base[None, :].expand(self.n, -1)
        rb_lo, rb_hi = getattr(self.dr, 'rayleigh_beta_range', (0.0002, 0.0018))
        rb_new = _sample(*_interp(rb_lo, rb_hi, self.hw.rayleigh_beta)).clamp(1e-5, 0.005)

        slope_max = math.tan(math.radians(float(getattr(self.dr, 'ground_slope_deg_max', 0.0)) * scale))
        wave_max = float(getattr(self.dr, 'ground_wave_amp_max_m', 0.0)) * scale
        wk_lo, wk_hi = getattr(self.dr, 'ground_wave_k_range', (6.0, 14.0))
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

        kps = _sample(*_interp(*self.dr.yaw_kp_scale_range, 1.0))
        kds = _sample(*_interp(*getattr(self.dr, 'yaw_kd_scale_range', (0.70, 1.30)), 1.0))
        ts = _sample(*_interp(*self.dr.torque_scale_range, 1.0))
        ss = _sample(*_interp(*self.dr.speed_scale_range, 1.0))
        tau_s = _sample(*_interp(*getattr(self.dr, 'filter_tau_scale_range', (0.70, 1.45)), 1.0)).clamp_min(0.25)
        sg_new = (1.0 - torch.exp(-self.sensor_dt / (max(self.hw.servo_filter_tau_s, 1e-4) * tau_s)))[:, None]
        yg_new = (1.0 - torch.exp(-self.sensor_dt / (max(self.hw.yaw_filter_tau_s, 1e-4) * tau_s)))[:, None]

        self.dr_mu_scale.copy_(torch.where(mask, mus, self.dr_mu_scale))
        self.dr_terr_scale.copy_(torch.where(mask[:, None], terr_s, self.dr_terr_scale))
        self.c.env_dynamics.copy_(torch.where(mask[:, None], dyn_new, self.c.env_dynamics))
        self.c.rayleigh_beta_env.copy_(torch.where(mask, rb_new, self.c.rayleigh_beta_env))
        self.c.ground_geom.copy_(torch.where(mask[:, None], gg_new, self.c.ground_geom))
        self.c.mass_scale.copy_(torch.where(mask, ms, self.c.mass_scale))
        self.c.plate_masses.copy_(torch.where(mask[:, None], pm_new, self.c.plate_masses))
        self.c.yaw_kp.copy_(torch.where(mask, self.hw.yaw_kp_nm_rad * kps, self.c.yaw_kp))
        self.c.yaw_kd.copy_(torch.where(mask, self.hw.yaw_kd_nms_rad * kds, self.c.yaw_kd))
        self.c.yaw_torque_limit.copy_(torch.where(mask, self.hw.yaw_torque_limit_nm * ts, self.c.yaw_torque_limit))
        self.c.servo_torque_limit.copy_(torch.where(mask, self.hw.servo_torque_limit_nm * ts, self.c.servo_torque_limit))
        if self.hw.yaw_speed_limit_rad_s > 0:
            self.c.yaw_speed_limit.copy_(torch.where(mask, self.hw.yaw_speed_limit_rad_s * ss, self.c.yaw_speed_limit))
        self.c.servo_speed_limit.copy_(torch.where(mask, self.hw.servo_speed_limit_rad_s * ss, self.c.servo_speed_limit))
        self.servo_gain_env.copy_(torch.where(mask[:, None], sg_new, self.servo_gain_env))
        self.yaw_gain_env.copy_(torch.where(mask[:, None], yg_new, self.yaw_gain_env))
        ss_col = ss[:, None]
        self.servo_slew_env.copy_(torch.where(mask[:, None], self.servo_slew * ss_col, self.servo_slew_env))
        self.yaw_slew_env.copy_(torch.where(mask[:, None], self.yaw_slew * ss_col, self.yaw_slew_env))

        jb_rad = scale * math.radians(float(getattr(self.dr, 'joint_bias_deg', 0.0)))
        gb_rad_s = scale * float(getattr(self.dr, 'gyro_bias_rad_s', 0.0))
        gt_rad = scale * math.radians(float(getattr(self.dr, 'gravity_tilt_bias_deg', 0.0)))
        if jb_rad > 0.0:
            jb = (2.0 * self._rand(self.n, 14) - 1.0) * jb_rad
            self.joint_bias.copy_(torch.where(mask[:, None], jb, self.joint_bias))
        else:
            self.joint_bias.copy_(torch.where(mask[:, None], 0.0, self.joint_bias))
        if gb_rad_s > 0.0:
            gb = (2.0 * self._rand(self.n, 3) - 1.0) * gb_rad_s
            self.gyro_bias.copy_(torch.where(mask[:, None], gb, self.gyro_bias))
        else:
            self.gyro_bias.copy_(torch.where(mask[:, None], 0.0, self.gyro_bias))
        if gt_rad > 0.0:
            rx = _sample(-gt_rad, gt_rad)
            ry = _sample(-gt_rad, gt_rad)
            cx, sx = torch.cos(rx), torch.sin(rx)
            cy, sy = torch.cos(ry), torch.sin(ry)
            R_tilt = torch.zeros((self.n, 3, 3), device=self.device, dtype=self.dtype)
            R_tilt[:, 0, 0] = cy; R_tilt[:, 0, 1] = sx * sy; R_tilt[:, 0, 2] = cx * sy
            R_tilt[:, 1, 1] = cx; R_tilt[:, 1, 2] = -sx
            R_tilt[:, 2, 0] = -sy; R_tilt[:, 2, 1] = sx * cy; R_tilt[:, 2, 2] = cx * cy
            self.gravity_rot.copy_(torch.where(mask[:, None, None], R_tilt, self.gravity_rot))
        else:
            self.gravity_rot.copy_(torch.where(mask[:, None, None], eye3, self.gravity_rot))

        dr_vec = torch.stack(((mus - 1.0) / 0.25, (ms - 1.0) / 0.1, (ts - 1.0) / 0.15, (kps - 1.0) / 0.15), -1)
        self.dr_params.copy_(torch.where(mask[:, None], dr_vec, self.dr_params))

    def _apply_velocity_push(self) -> None:
        if (not self.dr.enabled) or self.dr_scale <= 1e-6 or self._push_interval_steps <= 0:
            return
        push_p = float(getattr(self.dr, 'push_prob', 0.0)) * float(self.dr_scale)
        xy_max = float(getattr(self.dr, 'push_xy_vel_max', 0.0)) * float(self.dr_scale)
        wz_max = float(getattr(self.dr, 'push_yaw_vel_max', 0.0)) * float(self.dr_scale)
        if push_p <= 0.0 or (xy_max <= 0.0 and wz_max <= 0.0):
            return
        due = (self.step_count > 0) & (self.step_count.remainder(self._push_interval_steps) == 0)
        if not bool(due.any()):
            return
        fire = due & (self._rand(self.n) < push_p)
        if not bool(fire.any()):
            return
        dvx = (2.0 * self._rand(self.n) - 1.0) * xy_max
        dvy = (2.0 * self._rand(self.n) - 1.0) * xy_max
        dwz = (2.0 * self._rand(self.n) - 1.0) * wz_max
        com = self.c.x[:, :10, :2].mean(dim=1, keepdim=True)
        rx = self.c.x[:, :, 0] - com[:, :, 0]
        ry = self.c.x[:, :, 1] - com[:, :, 1]
        fm = fire[:, None].to(self.dtype)
        self.c.v[:, :, 0].add_(fm * (dvx[:, None] - dwz[:, None] * ry))
        self.c.v[:, :, 1].add_(fm * (dvy[:, None] + dwz[:, None] * rx))
        self.c.v[:, :, 5].add_(fm * dwz[:, None])

    def _geometry(self):
        x, v = self.c.x[:, :10], self.c.v[:, :10]
        R = matrix(x[..., 3:])
        rel = R[:, 1:9:2].transpose(-1, -2) @ R[:, 2:10:2]
        q = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])
        return x, v, R, q

    def _read_sensors(self, reset_mask: torch.Tensor):
        x, v, R, q = self._geometry()
        angles = torch.cat((self.c.servo, q), -1) + self.joint_bias
        gyro = torch.einsum('bij,bj->bi', R[:, 4].transpose(-1, -2), v[:, 4, 3:]) * self.frame_flip + self.gyro_bias
        proj_g = torch.einsum('bij,bj->bi', self.gravity_rot, -R[:, 4, 2, :] * self.frame_flip)
        raw = torch.cat((angles, gyro, proj_g), -1)
        if self.noise:
            raw = raw + self._randn(*raw.shape) * (self.noise_scale * self.dr.obs_noise_scale)
        packet = torch.where(reset_mask[:, None], raw, self.delayed_raw)
        self.delayed_raw.copy_(raw)
        prev = torch.where(reset_mask[:, None], raw[:, :14], self.prev_angles)
        old_dq = torch.where(reset_mask[:, None], 0.0, self.dq)
        self.dq.copy_(old_dq + 0.35 * ((packet[:, :14] - prev) / self.sensor_dt - old_dq))
        self.prev_angles.copy_(packet[:, :14])
        self._last_q.copy_(torch.where(reset_mask[:, None], q, self._last_q))
        return x, v, R, q, packet

    def _build_frame(self, packet: torch.Tensor) -> torch.Tensor:
        vx_scale = max(0.05, self.task.vx_max_mm_s * 1e-3)
        wz_scale = max(0.10, self.task.wz_max_rad_s)
        cmd_norm = torch.stack((self.cmd[:, 0] / vx_scale, self.cmd[:, 1] / wz_scale, self.cmd[:, 2]), -1)
        ang_norm = packet[:, :14] / self.angle_scale
        dq_norm = (self.dq / 3.0).clamp(-3.0, 3.0)
        parts = [ang_norm, dq_norm]
        if self.include_q_err:
            tgt_all = torch.cat((self.servo_targets, self.yaw_targets), -1)
            q_err = ((tgt_all - packet[:, :14]) / self.angle_scale).clamp(-2.0, 2.0)
            parts.append(q_err)
        parts.extend((packet[:, 14:20], self.prev_action, cmd_norm))
        return torch.cat(parts, -1).float()

    def _pipe_membership(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(in_pipe_plates [B, 10], signed_lat_offset [B, 10])`` across both pipe_cfg & legacy wall_cfg."""
        w = self.c.wall_cfg
        px = x[:, :, 0]
        active_w = (w[:, 4:5] > 0.0) & (w[:, 1:2] < 10.0)
        in_w = active_w & (px <= w[:, 2:3] + 0.08) & (px >= w[:, 3:4])
        lat_w = x[:, :, 1] - w[:, 0:1]

        use_pc = (self.c.pipe_cfg[:, 0] > 0.5) & (self.c.pipe_cfg[:, 10] > 0.0)
        if not bool(use_pc.any()):
            return in_w, lat_w
        in_p, lat_p = eval_pipe_membership_torch(x[:, :, :2], self.c.pipe_cfg)
        return torch.where(use_pc[:, None], in_p, in_w), torch.where(use_pc[:, None], lat_p, lat_w)

    def _in_pipe_mask(self, x: torch.Tensor) -> torch.Tensor:
        return self._pipe_membership(x)[0].any(dim=-1)

    def _pipe_arc_body(self, x: torch.Tensor) -> torch.Tensor:
        s_plates = eval_pipe_arc_progress_torch(x[:, :10, :2], self.c.pipe_cfg)
        return 0.65 * s_plates.mean(-1) + 0.35 * s_plates[:, 7:10].mean(-1)

    def _build_est_target(self) -> torch.Tensor:
        vx_scale = max(0.05, self.task.vx_max_mm_s * 1e-3)
        wz_scale = max(0.10, self.task.wz_max_rad_s)
        free_heading = (self.c.pipe_cfg[:, 0] > 1.5) & (self.c.pipe_cfg[:, 10] > 0.0) & self.last_in_pipe
        vx_est = torch.where(free_heading, self.filtered_v_arc, self.filtered_vel[:, 0])
        vel_n = torch.stack((
            vx_est / vx_scale,
            self.filtered_vel[:, 1] / 0.04,
            self.filtered_vel[:, 2] / wz_scale,
        ), -1).clamp(-3.0, 3.0)
        wall_conf = (self.wall_ema / 4.0).clamp(0.0, 1.0)
        wall_side = (self.wall_signed_ema / 4.0).clamp(-1.0, 1.0)
        if self._has_clutch_drag:
            # Effective dimensionless rolling drag: tire C_rr + needle-clutch drag T_0 / (N_nom * r_wheel)
            # N_nom * r_wheel = (2.757 kg * 9.81 / 20) * 0.018 m ~= 0.0243 N*m
            c_eff = self.c.env_terrain[:, 0] + self.c.env_dynamics[:, 7] / 0.0243
            terr_drag = ((c_eff - 0.055) / 0.25).clamp(0.0, 1.0)
        else:
            drag_denom = max(0.22 - self._hard_rolling_nom, 0.05) if self._use_gpipe_mode else 0.20
            terr_drag = ((self.c.env_terrain[:, 0] - self._hard_rolling_nom) / drag_denom).clamp(0.0, 1.0)
        slip_n = (self.last_slip_scalar / 0.08).clamp(0.0, 1.0)
        return torch.cat((vel_n, wall_conf[:, None], wall_side[:, None], terr_drag[:, None], slip_n[:, None]), -1).float()

    def _build_privileged(
        self,
        x: torch.Tensor,
        R: torch.Tensor,
        *,
        pipe_info: tuple[torch.Tensor, torch.Tensor] | None = None,
        z_g_plates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vscale = self._vscale
        cmd_vel = torch.stack((self.cmd[:, 0], torch.zeros_like(self.cmd[:, 0]), self.cmd[:, 1]), -1)
        vel_err = (self.filtered_vel - cmd_vel) / vscale
        gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(-1)
        slip_mag = self.c.last_slip.norm(dim=-1).mean(-1)
        yaw_trq_rms = self.c.last_yaw_torque.square().mean(-1, keepdim=True).sqrt() / max(self.hw.yaw_torque_limit_nm, 0.1)

        in_p_mat, lat_off = self._pipe_membership(x) if pipe_info is None else pipe_info
        in_pipe = in_p_mat.any(dim=-1)
        w = self.c.wall_cfg
        wall_active_frac = in_p_mat.to(self.dtype).mean(-1)
        use_pc = (self.c.pipe_cfg[:, 0] > 0.5) & (self.c.pipe_cfg[:, 10] > 0.0)
        y_allow_w = torch.where(w[:, 4] > 0.0, (w[:, 1] / 0.05).clamp(0.0, 2.0), torch.full_like(w[:, 1], 2.0))
        y_allow_p = ((self.c.pipe_cfg[:, 2] - 0.095) / 0.05).clamp(0.0, 2.0)
        y_allow_n = torch.where(use_pc, y_allow_p, y_allow_w)
        dy_center = torch.where(in_pipe, (lat_off.mean(-1) / 0.05).clamp(-2.0, 2.0), torch.zeros_like(w[:, 0]))

        if z_g_plates is None:
            z_g_plates, _ = self.c.ground_height_and_normal(x[:, :, :2])
        parts = (
            self.last_body_vel / vscale,                     # 0..2
            self.filtered_vel / vscale,                      # 3..5
            vel_err,                                         # 6..8
            (x[:, :, 2] - z_g_plates - 0.133) / 0.05,        # 9..18
            R[:, :, 2, 2],                                   # 19..28
            (gap - 0.100) / 0.03,                            # 29..33
            self.c.tension.reshape(self.n, 20) / 15.0,       # 34..53
            self.c.support.reshape(self.n, 20) / 5.0,        # 54..73
            slip_mag / 0.05,                                 # 74..83
            (self.last_clearance[:, None] - 0.01) / 0.01,    # 84
            yaw_trq_rms,                                     # 85
            self.dr_params,                                  # 86..89
            self.long_filtered_vel / vscale,                 # 90..92
            (self.last_wall_max[:, None] / 10.0).clamp(0.0, 3.0),     # 93
            (self.wall_ema[:, None] / 10.0).clamp(0.0, 3.0),          # 94
            (self.wall_signed_ema[:, None] / 10.0).clamp(-3.0, 3.0),  # 95
            wall_active_frac[:, None],                                # 96
            y_allow_n[:, None],                                       # 97
            (self.c.env_terrain[:, 0:1] / 0.25),                      # 98 rolling
            (self.c.env_terrain[:, 3:4] / 800.0),                     # 99 rut_lat_k
            in_pipe.to(self.dtype)[:, None],                          # 100
            dy_center[:, None],                                       # 101
            self.c.env_dynamics[:, 0:1] / 0.30,                       # 102 ratchet_backlash
            self.c.env_dynamics[:, 3:4] / 0.35,                       # 103 capstan_mu_theta
            self.c.env_dynamics[:, 5:6] / 0.20,                       # 104 yaw_static_friction
            (self.c.rayleigh_beta_env[:, None] - 0.0005) / 0.001,     # 105 rayleigh_beta
            self.c.ground_geom[:, 0:1] / 0.10,                        # 106 slope_x
            self.c.ground_geom[:, 1:2] / 0.10,                        # 107 slope_y
        )
        if self._has_clutch_drag:
            parts = parts + (self.c.env_dynamics[:, 7:8] / 0.004,)    # 108 clutch_drag_nm
        return torch.cat(parts, -1).float()

    def map_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mode-free 14D action mapping: ALL 10 tendons + 4 yaw servos always open."""
        a = action.to(dtype=self.dtype).clamp(-1.0, 1.0)
        if self.task.action_mode == 'delta':
            u = (self.prev_action + a * float(self.task.delta_step_scale)).clamp(-1.0, 1.0)
        else:
            u = a
        t_act = u[:, :10]
        y_act = u[:, 10:14]
        pos_span = self.hw.servo_max_rad - self.hw.servo_neutral_rad
        neg_span = self.hw.servo_neutral_rad - self.hw.servo_min_rad
        servo_des = (self.servo_neutral + t_act.clamp_min(0.0) * pos_span + t_act.clamp_max(0.0) * neg_span).clamp(
            self.hw.servo_min_rad, self.hw.servo_max_rad
        )
        yaw_des = y_act * self.hw.yaw_action_limit_rad
        return servo_des, yaw_des, u

    def _pack_obs(self, base_obs: torch.Tensor, path_hist: torch.Tensor | None = None) -> torch.Tensor:
        if not self.include_path_obs:
            return base_obs
        ph = self.path_history if path_hist is None else path_hist
        return torch.cat((base_obs, ph), dim=-1)

    def _eval_gpu_path_guidance(
        self,
        mask_cmd_update: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute GPU batched ego-frame path features ``[cte/0.15, herr/(pi/2), look_herr/(pi/2), active]``.

        Pipes use exact analytical centerlines (``pipe_cfg``); open/terrain envs use sampled smooth arcs
        (``open_path_cfg``). Updates ``self.cmd[:, 1]`` on path-active moving envs so low-level policy
        and high-level ``PathTracker`` share identical command & observation semantics.
        """
        p_xy = self.c.x[:, :10, :2]
        p_head = p_xy[:, 9]
        p_mid = p_xy[:, 4:6].mean(dim=1)
        is_pipe = (self.c.pipe_cfg[:, 0] > 0.5) & (self.c.pipe_cfg[:, 10] > 0.0)
        hw_w = torch.where(is_pipe, 0.65, 0.35)[:, None]
        pos = hw_w * p_head + (1.0 - hw_w) * p_mid

        fwd_f = p_xy[:, 9] - p_xy[:, 6]
        fwd_b = p_xy[:, 9] - p_xy[:, 0]
        fwd_f = fwd_f / fwd_f.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        fwd_b = fwd_b / fwd_b.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        fwd = 0.55 * fwd_f + 0.45 * fwd_b
        psi = torch.atan2(fwd[:, 1], fwd[:, 0])

        # Pipe analytical centerline path features
        p_cte, p_herr, p_lherr, p_kff = eval_pipe_path_features_torch(pos, psi, self.c.pipe_cfg, lookahead_m=0.35)

        # Open-floor / natural-terrain analytical straight or circular arc reference path
        ox0 = self.open_path_cfg[:, 0]
        oy0 = self.open_path_cfg[:, 1]
        ok = self.open_path_cfg[:, 2]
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

        active = self.path_active & (self.cmd[:, 2] < 0.5)
        active_f = active.to(dtype=self.dtype)

        # Smooth Stanley + curvature feedforward yaw command matching PathTracker semantics
        k_cte_v = torch.where(is_pipe, 0.85, 1.35)
        k_psi_v = torch.where(is_pipe, 0.95, 1.25)
        k_ff_v = torch.where(is_pipe, 0.85, 0.95)
        stanley = torch.atan2(-k_cte_v * cte, self.cmd[:, 0].clamp_min(0.05))
        e_blend = 0.60 * (herr + stanley) + 0.40 * lherr
        wz_ref = (k_psi_v * e_blend + k_ff_v * self.cmd[:, 0] * kff).clamp(
            -self.task.wz_max_rad_s, self.task.wz_max_rad_s
        )
        upd_m = active if mask_cmd_update is None else (active & mask_cmd_update)
        self.cmd[:, 1] = torch.where(upd_m, wz_ref, self.cmd[:, 1])

        inv_half_pi = 2.0 / math.pi
        cte = torch.nan_to_num(cte, nan=0.0, posinf=0.0, neginf=0.0)
        herr = torch.nan_to_num(herr, nan=0.0, posinf=0.0, neginf=0.0)
        lherr = torch.nan_to_num(lherr, nan=0.0, posinf=0.0, neginf=0.0)
        self.cmd[:, 1] = torch.nan_to_num(self.cmd[:, 1], nan=0.0, posinf=0.0, neginf=0.0)
        pf = torch.stack((
            (cte / 0.15).clamp(-2.0, 2.0) * active_f,
            (herr * inv_half_pi).clamp(-2.0, 2.0) * active_f,
            (lherr * inv_half_pi).clamp(-2.0, 2.0) * active_f,
            active_f,
        ), dim=-1).float()
        return torch.nan_to_num(pf, nan=0.0, posinf=0.0, neginf=0.0), cte, herr

    def _sample_path_state(self, mask: torch.Tensor) -> torch.Tensor:
        """Sample path-active flag & open-floor reference arcs on ``mask`` and return initial ``path_feat [B, 4]``."""
        is_pipe = (self.c.pipe_cfg[:, 0] > 0.5) & (self.c.pipe_cfg[:, 10] > 0.0)
        p_prob = torch.where(
            is_pipe,
            torch.full((self.n,), float(self.task.path_guided_pipe_prob), device=self.device, dtype=self.dtype),
            torch.full((self.n,), float(self.task.path_guided_open_prob), device=self.device, dtype=self.dtype),
        )
        new_active = self._rand(self.n) < p_prob
        self.path_active.copy_(torch.where(mask, new_active, self.path_active))

        # Anchor open path at initial body-weighted pose (with random curved arc 65% of time, straight 35%)
        p_xy = self.c.x[:, :10, :2]
        pos0 = 0.35 * p_xy[:, 9] + 0.65 * p_xy[:, 4:6].mean(dim=1)
        u_curve = self._rand(self.n)
        k_rand = (2.0 * self._rand(self.n) - 1.0) * 1.55
        # Keep non-trivial curvature |k| >= 0.35 when curved
        k_rand = torch.where(k_rand.abs() < 0.35, torch.where(k_rand >= 0.0, 0.35, -0.35), k_rand)
        kappa_new = torch.where(u_curve < 0.65, k_rand, torch.zeros_like(k_rand))
        cfg_new = torch.stack((pos0[:, 0], pos0[:, 1], kappa_new), dim=-1)
        self.open_path_cfg.copy_(torch.where(mask[:, None], cfg_new, self.open_path_cfg))
        pf0, _, _ = self._eval_gpu_path_guidance(mask_cmd_update=mask)
        return pf0

    def reset(self, mask: torch.Tensor, *, _prepopulated: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._is_rom:
            # 1 single CUDA kernel resets all 12 STATE_KEYS + 5 telemetry + 15 tracking buffers (~0.02 ms!)
            isg = self._init_single
            self.c._rom_ext.reset_state(
                self.hw.servo_neutral_rad, mask,
                isg['x'], isg['v'], isg['servo'], isg['spin'], isg['angle'], isg['memory'],
                isg['ratchet_play'], isg['soil_sinkage'], isg['tension'], isg['support'],
                self.c.x, self.c.v, self.c.servo, self.c.target, self.c.yaw,
                self.c.spin, self.c.angle, self.c.memory, self.c.ratchet_play, self.c.soil_sinkage,
                self.c.tension, self.c.support,
                self.c.last_wall_force, self.c.last_strip_wall_force, self.c.last_strip_min_z,
                self.c.last_slip, self.c.last_yaw_torque,
                self.servo_targets, self.yaw_targets, self.prev_action, self.prev_action_delta,
                self.filtered_vel, self.long_filtered_vel, self.long_mean_yaw, self.last_body_vel,
                self.wall_ema, self.wall_signed_ema, self.last_wall_max, self.last_wall_mean,
                self.last_strip_wall_mean, self.last_slip_scalar, self.filtered_v_arc, self.last_v_arc,
                self.last_min_strip_z, self.last_clearance, self.step_count,
            )
            if self.task.diverse_v8:
                # 1 single fused CUDA kernel samples DR + regime + pipe + terrain + gravel/grass + cmd (~0.03 ms!)
                self._rom_rng_seed = (self._rom_rng_seed + 1) & 0x7FFFFFFFFFFFFFFF
                dr_active = bool(self.dr.enabled and float(self.dr_scale) > 1e-6)
                self.c._rom_ext.reset_sample_v8(
                    self._rom_rng_seed, dr_active, self.stage,
                    -1 if self.forced_regime is None else int(self.forced_regime),
                    self._has_clutch_drag, self._use_gpipe_mode,
                    mask,
                    self._rom_dr_lo, self._rom_dr_hi, self._rom_hw_nom,
                    self._nom_dyn, self.c.plate_masses_base,
                    self.regime_cdf, self._terrain_table,
                    self._v8_ptype, self._v8_pipe_lo, self._v8_pipe_span,
                    self.c.x,
                    self.dr_mu_scale, self.dr_terr_scale,
                    self.c.env_dynamics, self.c.rayleigh_beta_env, self.c.ground_geom,
                    self.c.mass_scale, self.c.plate_masses,
                    self.c.yaw_kp, self.c.yaw_kd, self.c.yaw_torque_limit, self.c.servo_torque_limit,
                    self.c.yaw_speed_limit, self.c.servo_speed_limit,
                    self.servo_gain_env, self.yaw_gain_env,
                    self.servo_slew_env, self.yaw_slew_env,
                    self.joint_bias, self.gyro_bias, self.gravity_rot,
                    self.dr_params,
                    self.regime_id, self.terrain_id, self.post_pipe_soil,
                    self.c.env_terrain, self.base_wheel_mu, self.c.wheel_mu,
                    self.c.wall_cfg, self.c.pipe_cfg,
                    self.has_entered_pipe, self.has_exited_pipe,
                    self.cmd,
                )
                pf0 = self._sample_path_state(mask) if self.include_path_obs else None
                if _prepopulated:
                    out_obs = self._rom_tobs.clone()
                    out_priv = self._rom_tpriv.clone()
                    out_est = self._rom_test.clone()
                elif hasattr(self, 'obs'):
                    out_obs = self.history.clone()
                    out_priv = self.critic_obs.clone()
                    out_est = self.est_target.clone()
                else:
                    out_obs = torch.zeros_like(self._rom_rst_obs)
                    out_priv = torch.zeros_like(self._rom_rst_priv)
                    out_est = torch.zeros_like(self._rom_rst_est)
                rst_noise = (
                    self._randn(self.n, 20) * (self.noise_scale * self.dr.obs_noise_scale)
                    if self.noise else None
                )
                self.c._rom_ext.reset_finalize(
                    self.history_len, self._base_frame_size, self.privileged_size,
                    self.include_q_err, self._has_clutch_drag,
                    self._rom_post_cfg, self.angle_scale,
                    mask, rst_noise,
                    self.c.x, self.c.v, self.c.servo,
                    self.servo_targets, self.yaw_targets,
                    self.c.tension, self.c.support,
                    self.cmd, self.dr_params,
                    self.c.pipe_cfg, self.c.wall_cfg,
                    self.c.env_terrain, self.c.env_dynamics,
                    self.c.rayleigh_beta_env, self.c.ground_geom,
                    self.joint_bias, self.gyro_bias, self.gravity_rot,
                    self.prev_pipe_arc, self.last_in_pipe,
                    self.delayed_raw, self.prev_angles, self.dq, self._last_q,
                    self.history, out_obs, out_priv, out_est,
                )
                if self.include_path_obs and pf0 is not None:
                    self.path_history.copy_(torch.where(mask[:, None, None], pf0[:, None, :], self.path_history))
                return self._pack_obs(out_obs), out_priv, out_est
        else:
            for name in STATE_KEYS:
                val = getattr(self.c, name)
                val.copy_(torch.where(mask.reshape(self.n, *([1] * (val.ndim - 1))), self.initial[name], val))
            self.c.last_wall_force.copy_(torch.where(mask[:, None], 0.0, self.c.last_wall_force))
            self.c.last_strip_wall_force.copy_(torch.where(mask[:, None], 0.0, self.c.last_strip_wall_force))
            self.c.last_strip_min_z.copy_(torch.where(mask[:, None], 1.0, self.c.last_strip_min_z))
            self.c.last_slip.copy_(torch.where(mask[:, None, None, None], 0.0, self.c.last_slip))
            self.c.last_yaw_torque.copy_(torch.where(mask[:, None], 0.0, self.c.last_yaw_torque))
        self._apply_domain_rand(mask)
        self._sample_regimes_and_geometry(mask)
        # Keep pipe regimes strictly flat so walls stay aligned; apply gravel pebble bumps / grass turf undulations / slope DR on open terrains
        pipe_flat = mask & self._is_pipe_regime()
        self.c.ground_geom.copy_(torch.where(pipe_flat[:, None], 0.0, self.c.ground_geom))
        if self.task.diverse_v8:
            is_grv = mask & (~self._is_pipe_regime()) & (self.terrain_id == 3)
            if bool(is_grv.any()):
                sl_g = math.tan(math.radians(3.5))
                u_g = self._rand(self.n, 5)
                gg_grv = torch.stack((
                    (2.0 * u_g[:, 0] - 1.0) * sl_g,
                    (2.0 * u_g[:, 1] - 1.0) * sl_g,
                    0.006 + 0.007 * u_g[:, 2],
                    18.0 + 14.0 * u_g[:, 3],
                    18.0 + 14.0 * u_g[:, 4],
                ), dim=-1)
                self.c.ground_geom.copy_(torch.where(is_grv[:, None], gg_grv, self.c.ground_geom))
            is_grs = mask & (~self._is_pipe_regime()) & (self.terrain_id == 4)
            if bool(is_grs.any()):
                sl_r = math.tan(math.radians(4.5))
                u_r = self._rand(self.n, 5)
                gg_grs = torch.stack((
                    (2.0 * u_r[:, 0] - 1.0) * sl_r,
                    (2.0 * u_r[:, 1] - 1.0) * sl_r,
                    0.008 + 0.009 * u_r[:, 2],
                    7.0 + 7.0 * u_r[:, 3],
                    7.0 + 7.0 * u_r[:, 4],
                ), dim=-1)
                self.c.ground_geom.copy_(torch.where(is_grs[:, None], gg_grs, self.c.ground_geom))
        if self._is_rom:
            if (not _prepopulated) and hasattr(self, 'obs'):
                self._rom_rst_obs.copy_(self.history)
                self._rom_rst_priv.copy_(self.critic_obs)
                self._rom_rst_est.copy_(self.est_target)
            in_or_pre_pipe = self._is_pipe_regime()
            new_cmds = self._sample_commands(in_or_pre_pipe)
            self.cmd.copy_(torch.where(mask[:, None], new_cmds, self.cmd))
            pf0 = self._sample_path_state(mask) if self.include_path_obs else None
            rst_noise = (
                self._randn(self.n, 20) * (self.noise_scale * self.dr.obs_noise_scale)
                if self.noise else None
            )
            self.c._rom_ext.reset_finalize(
                self.history_len, self._base_frame_size, self.privileged_size,
                self.include_q_err, self._has_clutch_drag,
                self._rom_post_cfg, self.angle_scale,
                mask, rst_noise,
                self.c.x, self.c.v, self.c.servo,
                self.servo_targets, self.yaw_targets,
                self.c.tension, self.c.support,
                self.cmd, self.dr_params,
                self.c.pipe_cfg, self.c.wall_cfg,
                self.c.env_terrain, self.c.env_dynamics,
                self.c.rayleigh_beta_env, self.c.ground_geom,
                self.joint_bias, self.gyro_bias, self.gravity_rot,
                self.prev_pipe_arc, self.last_in_pipe,
                self.delayed_raw, self.prev_angles, self.dq, self._last_q,
                self.history, self._rom_rst_obs, self._rom_rst_priv, self._rom_rst_est,
            )
            if self.include_path_obs and pf0 is not None:
                self.path_history.copy_(torch.where(mask[:, None, None], pf0[:, None, :], self.path_history))
            return self._pack_obs(self._rom_rst_obs.clone()), self._rom_rst_priv.clone(), self._rom_rst_est.clone()

        self.c.align_pose_to_ground(mask)

        if not self._is_rom:
            self.servo_targets.copy_(torch.where(mask[:, None], self.servo_neutral, self.servo_targets))
            self.c.target.copy_(torch.where(mask[:, None], self.servo_neutral, self.c.target))
            self.c.yaw.copy_(torch.where(mask[:, None], 0.0, self.c.yaw))
            for buf in (self.yaw_targets, self.prev_action, self.prev_action_delta,
                        self.filtered_vel, self.long_filtered_vel, self.long_mean_yaw, self.last_body_vel):
                buf.copy_(torch.where(mask[:, None], 0.0, buf))
            for buf1 in (self.wall_ema, self.wall_signed_ema, self.last_wall_max, self.last_wall_mean,
                         self.last_strip_wall_mean, self.last_slip_scalar, self.filtered_v_arc, self.last_v_arc):
                buf1.copy_(torch.where(mask, 0.0, buf1))
            self.last_min_strip_z.copy_(torch.where(mask, 0.05, self.last_min_strip_z))
            self.step_count.copy_(torch.where(mask, 0, self.step_count))
            self.last_clearance.copy_(torch.where(mask, 0.03, self.last_clearance))
        arc0 = self._pipe_arc_body(self.c.x[:, :10])
        in_p0, lat0 = self._pipe_membership(self.c.x[:, :10])
        in_pipe0 = in_p0.any(dim=-1)
        zg0 = None
        self.prev_pipe_arc.copy_(torch.where(mask, arc0, self.prev_pipe_arc))
        self.last_in_pipe.copy_(torch.where(mask, in_pipe0, self.last_in_pipe))

        in_or_pre_pipe = self._is_pipe_regime()
        new_cmds = self._sample_commands(in_or_pre_pipe)
        self.cmd.copy_(torch.where(mask[:, None], new_cmds, self.cmd))
        pf0 = self._sample_path_state(mask) if self.include_path_obs else None

        saved = (self.delayed_raw.clone(), self.prev_angles.clone(), self.dq.clone())
        x, _, R, q_rst, packet = self._read_sensors(mask)
        self._last_q.copy_(torch.where(mask[:, None], q_rst, self._last_q))
        for cur, old in zip((self.delayed_raw, self.prev_angles, self.dq), saved):
            cur.copy_(torch.where(mask[:, None], cur, old))

        frame = self._build_frame(packet)
        self.history.copy_(torch.where(mask[:, None, None], frame[:, None, :], self.history))
        if self.include_path_obs and pf0 is not None:
            self.path_history.copy_(torch.where(mask[:, None, None], pf0[:, None, :], self.path_history))
        return self._pack_obs(self.history.clone()), self._build_privileged(x, R, pipe_info=(in_p0, lat0), z_g_plates=zg0), self._build_est_target()

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        c = self.c
        x0 = c.x[:, :10, :3].clone()
        old_servo_tgt = self.servo_targets.clone()
        old_yaw_tgt = self.yaw_targets.clone()
        old_servo_act = c.servo.clone()
        if self._is_rom:
            old_q = self._last_q.clone()
        else:
            _, _, _, old_q = self._geometry()

        servo_des, yaw_des, phys_act = self.map_action(action)
        act_delta = phys_act - self.prev_action
        act_acc = act_delta - self.prev_action_delta
        acc_sq = act_acc.square().mean(-1)

        delay_prob = self.dr.action_delay_prob * float(self.dr_scale) if self.dr.enabled else 0.0
        max_delay = max(1, min(self.steps_per_action - 1, int(getattr(self.dr, 'max_action_delay_ticks', 2))))
        if delay_prob > 0.0:
            has_delay = self._rand(self.n) < delay_prob
            delay_ticks = torch.where(
                has_delay,
                1 + torch.floor(self._rand(self.n) * max_delay).to(torch.long).clamp_max(max_delay - 1),
                torch.zeros(self.n, device=self.device, dtype=torch.long),
            )[:, None]
        else:
            delay_ticks = None

        self._apply_velocity_push()

        if self._is_rom:
            sensor_noise = (
                self._randn(self.n, self.steps_per_action, 20) * (self.noise_scale * self.dr.obs_noise_scale)
                if self.noise else None
            )
            packet, q, tel = c.policy_step(
                steps_per_action=self.steps_per_action,
                substeps_per_sensor=self.substeps_per_sensor,
                sensor_dt=self.sensor_dt,
                servo_des=servo_des,
                yaw_des=yaw_des,
                servo_targets=self.servo_targets,
                yaw_targets=self.yaw_targets,
                servo_gain_env=self.servo_gain_env,
                yaw_gain_env=self.yaw_gain_env,
                servo_slew_env=self.servo_slew_env,
                yaw_slew_env=self.yaw_slew_env,
                delay_ticks=None if delay_ticks is None else delay_ticks[:, 0],
                joint_bias=self.joint_bias,
                gyro_bias=self.gyro_bias,
                gravity_rot=self.gravity_rot,
                sensor_noise=sensor_noise,
                delayed_raw=self.delayed_raw,
                prev_angles=self.prev_angles,
                dq=self.dq,
            )
            self._last_q.copy_(q)
            in_p_mat, lat_off_now, arc_now, z_g_plates, clearance = c.eval_geom_and_clearance(compute_clearance=True)
            in_pipe_now = in_p_mat.any(dim=-1)
            self.last_in_pipe.copy_(in_pipe_now)
            self.has_entered_pipe.logical_or_(in_pipe_now)
            just_exited = self.has_entered_pipe & (~in_pipe_now) & (~self.has_exited_pipe) & self._is_pipe_regime()
            if bool(just_exited.any()):
                self.has_exited_pipe.logical_or_(just_exited)
                to_soil = just_exited & self.post_pipe_soil
                if bool(to_soil.any()):
                    if self.task.diverse_v8:
                        u_ps = self._rand(self.n)
                        ps_t = torch.where(u_ps < 0.34, 2, torch.where(u_ps < 0.67, 3, 4))
                        self._apply_terrain_ids(to_soil, ps_t)
                    else:
                        self._apply_terrain_ids(to_soil, torch.full_like(self.terrain_id, 2))
                fast_open = just_exited & (~self.post_pipe_soil)
                if bool(fast_open.any()):
                    vx_hi = self.task.vx_max_mm_s * 1e-3
                    vx_boost = (0.77 + 0.23 * self._rand(self.n)) * vx_hi
                    self.cmd[:, 0] = torch.where(fast_open, vx_boost, self.cmd[:, 0])
                    if self.stage >= 2:
                        wz_post = (2.0 * self._rand(self.n) - 1.0) * (0.75 * self.task.wz_max_rad_s)
                        want_turn = fast_open & (self._rand(self.n) < 0.40)
                        self.cmd[:, 1] = torch.where(want_turn, wz_post, self.cmd[:, 1])

            # 1 single CUDA kernel computes body_vel, EMAs, guards, exact reward, shifted history, priv, est (~0.10 ms!)
            c._rom_ext.post_step(
                self.history_len, self._base_frame_size, self.privileged_size,
                self.include_q_err, self._has_clutch_drag,
                self.episode_policy_steps, self.command_switch_steps,
                self._rom_post_cfg, self.angle_scale,
                x0.contiguous(), c.x, c.v,
                c.servo, old_servo_act, self.servo_targets, old_servo_tgt,
                self.yaw_targets, old_yaw_tgt, q, old_q,
                phys_act.contiguous(), packet, self.dq, tel,
                in_p_mat, lat_off_now, arc_now, z_g_plates, clearance,
                c.tension, c.support, c.last_slip, c.last_yaw_torque,
                self.cmd, self.dr_params, c.pipe_cfg, c.wall_cfg,
                c.env_terrain, c.env_dynamics, c.rayleigh_beta_env, c.ground_geom,
                self.step_count, self.prev_action, self.prev_action_delta,
                self.last_body_vel, self.filtered_vel, self.long_filtered_vel,
                self.long_mean_yaw, self.prev_pipe_arc, self.last_v_arc, self.filtered_v_arc,
                self.wall_ema, self.wall_signed_ema,
                self.last_wall_max, self.last_wall_mean, self.last_strip_wall_mean,
                self.last_min_strip_z, self.last_clearance, self.last_slip_scalar,
                self.history,
                self._rom_tobs, self._rom_tpriv, self._rom_test,
                self._rom_reward, self._rom_term, self._rom_trunc,
                self._rom_guards, self._rom_info_scalars, self._rom_flags,
            )
            g_jl, g_tl, g_ht, g_cl, g_nf = self._rom_guards.unbind(-1)
            self.last_guard_reasons = {
                'joint_limit': g_jl, 'tilt': g_tl, 'height': g_ht, 'wheel_clearance': g_cl, 'nonfinite': g_nf,
            }
            terminated = self._rom_term.clone()
            truncated = self._rom_trunc.clone()
            reward = self._rom_reward.clone()
            terminal_obs = self._rom_tobs.clone()
            terminal_priv = self._rom_tpriv.clone()
            terminal_est = self._rom_test.clone()

            any_switch, any_done = self._rom_flags.tolist()
            if any_switch:
                done_m = terminated | truncated
                switch = (self.step_count.remainder(self.command_switch_steps) == 0) & (~done_m)
                in_or_pre = in_pipe_now | (self._is_pipe_regime() & (~self.has_entered_pipe))
                new_c = self._sample_commands(in_or_pre)
                self.cmd.copy_(torch.where(switch[:, None], new_c, self.cmd))
                sw_terr = switch & self._is_soil_regime()
                if bool(sw_terr.any()):
                    u_t = self._rand(self.n)
                    if self.task.diverse_v8:
                        next_t = torch.where(
                            u_t < 0.12, 0,
                            torch.where(u_t < 0.24, 1, torch.where(u_t < 0.44, 2, torch.where(u_t < 0.72, 3, 4))),
                        )
                    else:
                        next_t = torch.where(u_t < 0.25, 0, torch.where(u_t < 0.60, 1, 2))
                    self._apply_terrain_ids(sw_terr, next_t)
                frame = torch.nan_to_num(self._build_frame(packet), nan=0.0, posinf=0.0, neginf=0.0)
                self.history[:, -1, :].copy_(frame)
                terminal_obs = self.history.clone()
                R = matrix(c.x[..., 3:])
                terminal_priv = torch.nan_to_num(
                    self._build_privileged(c.x, R, pipe_info=(in_p_mat, lat_off_now), z_g_plates=z_g_plates),
                    nan=0.0, posinf=0.0, neginf=0.0,
                )
                terminal_est = torch.nan_to_num(self._build_est_target(), nan=0.0, posinf=0.0, neginf=0.0)

            if self.include_path_obs:
                pf_now, cte_now, herr_now = self._eval_gpu_path_guidance()
                wz_sc = max(0.10, self.task.wz_max_rad_s)
                wz_norm = (self.cmd[:, 1] / wz_sc).float()
                self.history[:, -1, -2].copy_(wz_norm)
                terminal_obs[:, -1, -2].copy_(wz_norm)
                shifted_ph = torch.cat((self.path_history[:, 1:, :], pf_now[:, None, :]), dim=1)
                self.path_history.copy_(shifted_ph)
                active_rew = self.path_active & (~terminated) & (self.cmd[:, 2] < 0.5)
                path_bonus = torch.where(
                    active_rew,
                    float(self.task.path_reward_weight)
                    * self.policy_dt
                    * (0.55 * torch.exp(-(cte_now / 0.045).square()) + 0.45 * torch.exp(-(herr_now / 0.35).square())),
                    torch.zeros_like(cte_now),
                )
                reward = torch.nan_to_num(reward + path_bonus.float(), nan=0.0, posinf=0.0, neginf=0.0)
                terminal_obs_full = self._pack_obs(terminal_obs, self.path_history.clone())
            else:
                terminal_obs_full = terminal_obs

            if any_done:
                done_m = terminated | truncated
                if self.task.diverse_v8:
                    # reset() clones _rom_tobs/_rom_tpriv/_rom_test once & overwrites only done_m in-place!
                    if any_switch or self.include_path_obs:
                        self._rom_tobs.copy_(terminal_obs)
                        self._rom_tpriv.copy_(terminal_priv)
                        self._rom_test.copy_(terminal_est)
                    self.obs, self.critic_obs, self.est_target = self.reset(done_m, _prepopulated=True)
                else:
                    self._rom_rst_obs.copy_(terminal_obs)
                    self._rom_rst_priv.copy_(terminal_priv)
                    self._rom_rst_est.copy_(terminal_est)
                    self.obs, self.critic_obs, self.est_target = self.reset(done_m, _prepopulated=True)
            else:
                self.obs = terminal_obs_full
                self.critic_obs = terminal_priv
                self.est_target = terminal_est
            terminal_obs = terminal_obs_full

            inf_s = self._rom_info_scalars
            info = {
                'body_vel': self.last_body_vel.detach().clone(),
                'arc_vel': self.last_v_arc.detach().clone(),
                'filtered_vel': self.filtered_vel.detach().clone(),
                'cmd': self.cmd.detach().clone(),
                'regime_id': self.regime_id.detach().clone(),
                'terrain_id': self.terrain_id.detach().clone(),
                'pipe_type': c.pipe_cfg[:, 0].round().to(torch.long),
                'in_pipe': in_pipe_now,
                'post_pipe': self.has_exited_pipe.detach().clone(),
                'wall_max_n': self.last_wall_max.detach().clone(),
                'wall_mean_n': self.last_wall_mean.detach().clone(),
                'strip_wall_mean_n': self.last_strip_wall_mean.detach().clone(),
                'min_strip_z_m': self.last_min_strip_z.detach().clone(),
                'clearance': self.last_clearance.detach().clone(),
                'yaw_rms_deg': inf_s[:, 0].clone(),
                'max_yaw_deg': inf_s[:, 1].clone(),
                'ten_act': inf_s[:, 2].clone(),
                'slip': inf_s[:, 3].clone(),
                'ratchet_lock_pct': inf_s[:, 4].clone(),
                'power_w': inf_s[:, 5].clone(),
            }
            return self.obs, self.critic_obs, self.est_target, reward, terminated, truncated, terminal_obs, terminal_priv, info

        work = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_max = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        strip_wall_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_signed_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        min_strip_z = torch.full((self.n,), 1.0, device=self.device, dtype=self.dtype)
        lock_engaged_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        lock_active_sum = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        packet = None
        for sub in range(self.steps_per_action):
            prev_sv = c.servo.clone()
            if delay_ticks is not None:
                d_mask = sub < delay_ticks
                s_cmd = torch.where(d_mask, self.servo_targets, servo_des)
                y_cmd = torch.where(d_mask, self.yaw_targets, yaw_des)
            else:
                s_cmd, y_cmd = servo_des, yaw_des
            self.servo_targets.add_((self.servo_gain_env * (s_cmd - self.servo_targets)).clamp(-self.servo_slew_env, self.servo_slew_env))
            self.yaw_targets.add_((self.yaw_gain_env * (y_cmd - self.yaw_targets)).clamp(-self.yaw_slew_env, self.yaw_slew_env))
            c.target.copy_(self.servo_targets)
            c.yaw.copy_(self.yaw_targets)
            c.advance_steps(self.substeps_per_sensor)
            x, v, R, q, packet = self._read_sensors(self.no_reset)

            act_w = c.support > 1e-6
            locked_w = act_w & (c.spin <= 1e-3) & ((c.env_dynamics[:, 0:1, None] <= 0.0) | (c.ratchet_play <= 1e-4))
            lock_engaged_sum.add_(locked_w.to(self.dtype).sum((1, 2)))
            lock_active_sum.add_(act_w.to(self.dtype).sum((1, 2)))

            # Aggregate wall normal forces across all 10 plates + all 600 steel-strip beam nodes
            wf_plates = c.last_wall_force  # [B, 10]
            wf_strips_seg = c.last_strip_wall_force.reshape(self.n, 5, 8).sum(-1)  # [B, 5]
            wf_strip_tot = wf_strips_seg.sum(-1)
            wf_tot = wf_plates.sum(-1) + wf_strip_tot
            wall_max = torch.maximum(wall_max, wf_tot)
            wall_sum.add_(wf_tot)
            strip_wall_sum.add_(wf_strip_tot)
            min_strip_z = torch.minimum(min_strip_z, c.last_strip_min_z.amin(-1))
            _, lat_p = self._pipe_membership(x)
            sgn_p = torch.where(lat_p >= 0.0, 1.0, -1.0)
            sgn_seg = torch.where(0.5 * (lat_p[:, 0::2] + lat_p[:, 1::2]) >= 0.0, 1.0, -1.0)
            wall_signed_sum.add_((wf_plates * sgn_p).sum(-1) + (wf_strips_seg * sgn_seg).sum(-1))

            rate = ((v[:, 2:10:2, 3:] - v[:, 1:9:2, 3:]) * R[:, 1:9:2, :, 2]).sum(-1)
            yaw_work = (c.last_yaw_torque * rate).abs().sum(-1) * self.sensor_dt
            radius = c.horn_radius
            guide = c.guide_dist
            chord = torch.sqrt(guide ** 2 + radius ** 2 - 2.0 * guide * radius * torch.cos(c.servo)).clamp_min(1e-9)
            if c.tendon_crank_mode:
                lever = (radius * guide * torch.sin(c.servo).abs() / chord).clamp_max(radius)
            else:
                alpha = math.acos(min(1.0, radius / max(guide, 1e-9)))
                lever = torch.where(c.servo <= alpha, radius * guide * torch.sin(c.servo).abs() / chord, radius)
            cap_mt = c.env_dynamics[:, 3:4].clamp(0.0, 0.6)
            sv_torque = c.tension.reshape(self.n, 10, 2).sum(-1) * lever * torch.exp(cap_mt)
            tendon_work = (sv_torque * (c.servo - prev_sv).abs()).sum(-1)
            # DC-servo static copper Joule heating P_J = (R / K_t^2) * tau^2 (~2.5 W/Nm^2 for 25 kg*cm 6V servos)
            joule_work = 2.5 * (c.last_yaw_torque.square().sum(-1) + sv_torque.square().sum(-1)) * self.sensor_dt
            work += yaw_work + tendon_work + joule_work

        wall_mean = wall_sum / float(self.steps_per_action)
        strip_wall_mean = strip_wall_sum / float(self.steps_per_action)
        wall_signed_mean = wall_signed_sum / float(self.steps_per_action)
        self.last_wall_max.copy_(wall_max)
        self.last_wall_mean.copy_(wall_mean)
        self.last_strip_wall_mean.copy_(strip_wall_mean)
        self.last_min_strip_z.copy_(min_strip_z)
        self.wall_ema.add_(0.45 * (wall_mean - self.wall_ema))
        self.wall_signed_ema.add_(0.45 * (wall_signed_mean - self.wall_signed_ema))

        self.step_count.add_(1)
        self.last_body_vel.copy_(UnifiedSerpWormEnv.body_velocity(x0, x, self.policy_dt))
        vel_alpha = 1.0 - math.exp(-self.policy_dt / 0.25)
        self.filtered_vel.add_(vel_alpha * (self.last_body_vel - self.filtered_vel))
        if self._is_rom:
            in_p_mat, lat_off_now, arc_now, z_g_plates, clearance = c.eval_geom_and_clearance(compute_clearance=True)
        else:
            arc_now = self._pipe_arc_body(x)
            in_p_mat, lat_off_now = self._pipe_membership(x)
            clearance = None
            z_g_plates = None
        v_arc_inst = ((arc_now - self.prev_pipe_arc) / self.policy_dt).clamp(-0.30, 0.40)
        self.prev_pipe_arc.copy_(arc_now)
        self.last_v_arc.copy_(v_arc_inst)
        self.filtered_v_arc.add_(vel_alpha * (v_arc_inst - self.filtered_v_arc))
        long_alpha = 1.0 - math.exp(-self.policy_dt / 1.20)
        self.long_filtered_vel.add_(long_alpha * (self.last_body_vel - self.long_filtered_vel))
        yaw_avg_alpha = 1.0 - math.exp(-self.policy_dt / 1.50)
        self.long_mean_yaw.add_(yaw_avg_alpha * (q - self.long_mean_yaw))

        # Track dynamic pipe entry & pipe exit -> trigger post-pipe terrain / high-speed incentive!
        in_pipe_now = in_p_mat.any(dim=-1)
        self.last_in_pipe.copy_(in_pipe_now)
        self.has_entered_pipe.logical_or_(in_pipe_now)
        just_exited = self.has_entered_pipe & (~in_pipe_now) & (~self.has_exited_pipe) & self._is_pipe_regime()
        if bool(just_exited.any()):
            self.has_exited_pipe.logical_or_(just_exited)
            # Pipe exits enter soft soil / gravel / grass or fast open hard floor!
            to_soil = just_exited & self.post_pipe_soil
            if bool(to_soil.any()):
                if self.task.diverse_v8:
                    u_ps = self._rand(self.n)
                    ps_t = torch.where(u_ps < 0.34, torch.full_like(self.terrain_id, 2),
                                       torch.where(u_ps < 0.67, torch.full_like(self.terrain_id, 3),
                                                   torch.full_like(self.terrain_id, 4)))
                    self._apply_terrain_ids(to_soil, ps_t)
                else:
                    self._apply_terrain_ids(to_soil, torch.full_like(self.terrain_id, 2))
            fast_open = just_exited & (~self.post_pipe_soil)
            if bool(fast_open.any()):
                vx_hi = self.task.vx_max_mm_s * 1e-3
                vx_boost = (0.77 + 0.23 * self._rand(self.n)) * vx_hi
                self.cmd[:, 0] = torch.where(fast_open, vx_boost, self.cmd[:, 0])
                if self.stage >= 2:
                    wz_post = (2.0 * self._rand(self.n) - 1.0) * (0.75 * self.task.wz_max_rad_s)
                    want_turn = fast_open & (self._rand(self.n) < 0.40)
                    self.cmd[:, 1] = torch.where(want_turn, wz_post, self.cmd[:, 1])

        active_wheels = c.support > 1e-6
        contact_frac = active_wheels.to(self.dtype).mean((1, 2))
        slip = (c.last_slip.norm(dim=-1) * active_wheels).sum((1, 2)) / active_wheels.sum((1, 2)).clamp_min(1)
        self.last_slip_scalar.copy_(slip)

        s_span = max(self.hw.servo_max_rad - self.hw.servo_min_rad, 1e-3)
        y_span = max(self.hw.yaw_action_limit_rad, 1e-3)
        s_delta_n = (self.servo_targets - old_servo_tgt) / (0.5 * s_span)
        y_delta_n = (self.yaw_targets - old_yaw_tgt) / y_span
        rate_sq = (s_delta_n.square().sum(-1) + y_delta_n.square().sum(-1)) / 14.0

        yaw_act = (q - old_q).abs().mean(-1) / max(0.20 * self.hw.yaw_action_limit_rad, 1e-3)
        ten_act = (c.servo - old_servo_act).abs().mean(-1) / max(0.15 * s_span, 1e-3)
        upright_err = (1.0 - R[:, :, 2, 2]).clamp_min(0.0).mean(-1)
        gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(-1)
        stop_force_max = (50000.0 * (self.hw.plate_stop_gap_m - gap).clamp_min(0.0)).amax(-1)
        edge_sat_sq = ((phys_act.abs() - 0.90).clamp_min(0.0) / 0.10).square().mean(-1)
        long_mean_yaw_sq = (self.long_mean_yaw / y_span).square().mean(-1)
        yaw_angle_sq = (q / y_span).square().mean(-1)
        stop_tendon_sq = ((c.servo - self.servo_neutral) / (0.5 * s_span)).square().mean(-1)
        ratchet_lock_pct = lock_engaged_sum / lock_active_sum.clamp_min(1.0)

        if not self._is_rom:
            centers_f32 = (x[:, :, None, :3] + torch.einsum('bpij,psj->bpsi', R, c.mounts)).reshape(self.n, 20, 3).float()
            wheel_axes_f32 = R[..., :, 1].repeat_interleave(2, dim=1).float()
            clearance_f32, _ = certified_clearance(centers_f32, wheel_axes_f32, self.wheel_pair, pair_indices=self.wheel_pair_indices)
            clearance = clearance_f32.to(self.dtype)
            z_g_plates, _ = c.ground_height_and_normal(x[:, :, :2])
        self.last_clearance.copy_(clearance)

        finite_ok = torch.isfinite(c.x).all((1, 2)) & torch.isfinite(c.v).all((1, 2))
        guards = {
            'joint_limit': q.abs().amax(-1) > self.hw.yaw_hard_limit_rad,
            'tilt': R[:, :, 2, 2].amin(-1) < self.hw.min_upright_cos,
            'height': (x[:, :, 2] - z_g_plates).amin(-1) < self.hw.min_plate_height_m,
            'wheel_clearance': clearance < self.hw.wheel_clearance_min_m,
            'nonfinite': ~finite_ok,
        }
        failed = torch.stack(tuple(guards.values()), 0).any(0)
        self.last_guard_reasons = guards

        free_heading = (c.pipe_cfg[:, 0] > 1.5) & (c.pipe_cfg[:, 10] > 0.0) & in_pipe_now
        vel_for_rew = torch.stack((
            torch.where(free_heading, self.filtered_v_arc, self.filtered_vel[:, 0]),
            self.filtered_vel[:, 1],
            self.filtered_vel[:, 2],
        ), dim=-1)
        reward, terms = autonomous_phase_reward(
            vel_for_rew, self.cmd, wall_max, wall_mean,
            rate_sq, acc_sq, slip, work / self.policy_dt,
            clearance, yaw_act, ten_act, failed,
            long_velocity=self.long_filtered_vel,
            upright_err=upright_err,
            contact_frac=contact_frac,
            stop_force_max=stop_force_max,
            edge_sat_sq=edge_sat_sq,
            long_mean_yaw_sq=long_mean_yaw_sq,
            free_heading=free_heading,
            yaw_angle_sq=yaw_angle_sq,
            stop_tendon_sq=stop_tendon_sq,
            policy_dt=self.policy_dt,
            clearance_min_m=self.hw.wheel_clearance_min_m,
            clearance_soft_m=self.hw.wheel_clearance_soft_m,
            config=self.reward_config,
        )
        self.last_reward_terms = terms

        self.prev_action.copy_(phys_act)
        self.prev_action_delta.copy_(act_delta)

        terminated = failed
        truncated = (self.step_count >= self.episode_policy_steps) & ~terminated
        done = terminated | truncated

        # Mid-episode command & terrain switching (for open/soil regimes; pipe regimes stay straight while inside pipe)
        switch = (self.step_count.remainder(self.command_switch_steps) == 0) & (~done)
        if bool(switch.any()):
            in_or_pre = in_pipe_now | (self._is_pipe_regime() & (~self.has_entered_pipe))
            new_c = self._sample_commands(in_or_pre)
            self.cmd.copy_(torch.where(switch[:, None], new_c, self.cmd))
            # Natural-terrain regime randomly transitions among hard / carpet / soft_soil / gravel / grass mid-episode!
            sw_terr = switch & self._is_soil_regime()
            if bool(sw_terr.any()):
                u_t = self._rand(self.n)
                if self.task.diverse_v8:
                    next_t = torch.where(
                        u_t < 0.12, torch.zeros_like(self.terrain_id),
                        torch.where(u_t < 0.24, torch.ones_like(self.terrain_id),
                                    torch.where(u_t < 0.44, torch.full_like(self.terrain_id, 2),
                                                torch.where(u_t < 0.72, torch.full_like(self.terrain_id, 3),
                                                            torch.full_like(self.terrain_id, 4)))),
                    )
                else:
                    next_t = torch.where(u_t < 0.25, torch.zeros_like(self.terrain_id),
                                         torch.where(u_t < 0.60, torch.ones_like(self.terrain_id),
                                                     torch.full_like(self.terrain_id, 2)))
                self._apply_terrain_ids(sw_terr, next_t)

        if self.include_path_obs:
            pf_now, cte_now, herr_now = self._eval_gpu_path_guidance()
            active_rew = self.path_active & (~failed) & (self.cmd[:, 2] < 0.5)
            path_bonus = torch.where(
                active_rew,
                float(self.task.path_reward_weight)
                * self.policy_dt
                * (0.55 * torch.exp(-(cte_now / 0.045).square()) + 0.45 * torch.exp(-(herr_now / 0.35).square())),
                torch.zeros_like(cte_now),
            )
            reward = reward + path_bonus
            shifted_ph = torch.cat((self.path_history[:, 1:, :], pf_now[:, None, :]), dim=1)
            self.path_history.copy_(shifted_ph)

        frame = torch.nan_to_num(self._build_frame(packet), nan=0.0, posinf=0.0, neginf=0.0)
        shifted = torch.cat((self.history[:, 1:, :], frame[:, None, :]), dim=1)
        self.history.copy_(shifted)
        terminal_obs = self._pack_obs(self.history.clone(), self.path_history.clone())
        terminal_priv = torch.nan_to_num(
            self._build_privileged(x, R, pipe_info=(in_p_mat, lat_off_now), z_g_plates=z_g_plates),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        terminal_est = torch.nan_to_num(self._build_est_target(), nan=0.0, posinf=0.0, neginf=0.0)
        reward = torch.where(
            failed,
            torch.full_like(reward, -self.reward_config.failure_penalty),
            torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0),
        )

        if (not self._is_rom) or bool(done.any()):
            reset_obs, reset_priv, reset_est = self.reset(done)
            self.obs = torch.where(done[:, None, None], reset_obs, terminal_obs)
            self.critic_obs = torch.where(done[:, None], reset_priv, terminal_priv)
            self.est_target = torch.where(done[:, None], reset_est, terminal_est)
        else:
            self.obs = terminal_obs
            self.critic_obs = terminal_priv
            self.est_target = terminal_est

        info = {
            'body_vel': self.last_body_vel.detach().clone(),
            'arc_vel': self.last_v_arc.detach().clone(),
            'filtered_vel': self.filtered_vel.detach().clone(),
            'cmd': self.cmd.detach().clone(),
            'regime_id': self.regime_id.detach().clone(),
            'terrain_id': self.terrain_id.detach().clone(),
            'pipe_type': c.pipe_cfg[:, 0].round().to(torch.long),
            'in_pipe': in_pipe_now,
            'post_pipe': self.has_exited_pipe.detach().clone(),
            'wall_max_n': wall_max.clone(),
            'wall_mean_n': wall_mean,
            'strip_wall_mean_n': strip_wall_mean,
            'min_strip_z_m': min_strip_z.clone(),
            'clearance': clearance.clone(),
            'yaw_rms_deg': q.square().mean(-1).sqrt() * (180.0 / math.pi),
            'max_yaw_deg': q.abs().amax(-1) * (180.0 / math.pi),
            'ten_act': ten_act,
            'slip': slip,
            'ratchet_lock_pct': ratchet_lock_pct,
            'power_w': work / self.policy_dt,
        }
        return self.obs, self.critic_obs, self.est_target, reward.float(), terminated, truncated, terminal_obs, terminal_priv, info
