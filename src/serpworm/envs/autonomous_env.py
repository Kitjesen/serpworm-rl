"""Mode-free Pure-Proprioceptive Autonomous Phase-Transition GPU Environment (v6-v9).

Key design principles (100% deployable on FashionStar UART servos + single 6-axis IMU):
- ZERO mode_id, ZERO gait templates, ZERO action masks: full 14D actuation (10 independent
  tendons + 4 inter-segment yaw servos) is always open.
- Actor observation strictly excludes linear accelerometer, global position, velocity, slip,
  wall force, and terrain labels. Supports exact ablation switches:
    * include_q_err=False -> 51D/frame: [q(14), dq(14), gyro(3), proj_g(3), prev_action(14), cmd(3)]
    * include_q_err=True  -> 65D/frame: adds pure-software q_err = (q_target - q_meas)/scale (14D)
    * include_path_obs=True -> 69D/frame: appends 4D ego-frame path lookahead [cte, herr, look_herr, active]
- Returns 7D EstNet supervision targets [vx, vy, wz, wall_confine, wall_side, terrain_drag, slip].
- Modular architecture:
    * ``autonomous_curriculum.py``: regime, terrain, pipe geometry, DR, and command sampling.
    * ``autonomous_obs.py``: actor/privileged/EstNet/path-feature builders and Z2 mirror tables.
    * ``autonomous_env.py``: core simulation lifecycle + zero-sync persistent SoA ``rom_hyper`` fast path.
"""
from __future__ import annotations

import math
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_curriculum import (
    AutonomousTaskConfig,
    REGIME_NAMES,
    REGIME_NAMES_V7,
    REGIME_NAMES_V8,
    TERRAIN_NAMES,
    TERRAIN_PROFILES,
    TERRAIN_PROFILES_V9_NEEDLE,
    apply_domain_rand,
    apply_terrain_ids,
    build_terrain_table,
    build_v8_pipe_tables,
    pack_rom_reset_cfg,
    sample_commands,
    sample_path_state,
    sample_regimes_and_geometry,
)
from serpworm.envs.autonomous_obs import (
    _PAIR_SWAP_10,
    _SUPPORT_SWAP_20,
    _TENSION_SWAP_20,
    _get_mirror_tables,
    build_actor_frame,
    build_est_target,
    build_privileged_obs,
    eval_gpu_path_guidance,
    eval_pipe_arc_body,
    eval_pipe_membership,
    mirror_autonomous_batch,
    pack_rom_post_cfg,
)
from serpworm.envs.rewards import AutonomousRewardConfig, autonomous_phase_reward
from serpworm.envs.unified_env import STATE_KEYS, UnifiedSerpWormEnv
from serpworm.physics.gpu_core import GPUCore, matrix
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


class AutonomousPhaseEnv:
    """Batch-parallel GPU environment for v6-v9 mode-free pure-proprioceptive phase transitions."""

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
        zero_copy_step: bool = False,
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
        self.zero_copy_step = bool(zero_copy_step)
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

        solver = self._resolve_solver(plate_solver, device)
        self._is_rom = solver in ('rom_cuda', 'rom_hyper')
        self._is_rom_hyper = (solver == 'rom_hyper')
        self._is_rom_torch = (solver == 'rom_torch')
        self._is_rom_rust = (solver == 'rom_rust')

        graph_steps = self._select_graph_steps(solver)
        settled_single, rom_model, rom_json = self._settle_neutral(solver, device, graph_steps, settle_ticks)
        self.c = self._build_core(solver, device, graph_steps, settled_single, rom_model, rom_json)

        self.initial = {k: getattr(self.c, k).clone() for k in STATE_KEYS}
        self._init_single = {k: val[0].contiguous() for k, val in settled_single.items()}
        self.device, self.dtype = self.c.device, self.c.dtype
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))

        self._init_buffers()
        if self._is_rom:
            self._init_rom_buffers()

        all_mask = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self.obs, self.critic_obs, self.est_target = self.reset(all_mask, _full_reset=True)

    def _resolve_solver(self, plate_solver: str, device: str) -> str:
        if plate_solver == 'rom_rust':
            return 'rom_rust'
        if plate_solver == 'rom_torch':
            return 'rom_torch'
        if device != 'cuda':
            return 'segment_lu'
        if plate_solver == 'rom_hyper':
            from serpworm.physics.rom_hyper import is_hyper_available
            return 'rom_hyper' if is_hyper_available() else 'rom_torch'
        if plate_solver == 'rom_cuda':
            from serpworm.physics.rom_cuda import is_available as rom_ok
            return 'rom_cuda' if rom_ok() else 'rom_torch'
        if plate_solver == 'fused_cuda':
            from serpworm.physics.fused_cuda import is_available as fused_ok
            return 'fused_cuda' if fused_ok() else 'segment_lu'
        return plate_solver

    def _select_graph_steps(self, solver: str) -> int:
        if solver == 'fused_cuda':
            return self.substeps_per_sensor
        if solver == 'rom_torch':
            t_int_rt = max(1, self.rom_tangent_interval)
            graph_steps = min(self.substeps_per_sensor, t_int_rt)
            for cand in (8, 5, 4, 2, 1):
                if (
                    cand <= self.substeps_per_sensor
                    and self.substeps_per_sensor % cand == 0
                    and (cand % t_int_rt == 0 or t_int_rt > cand)
                ):
                    return cand
            return graph_steps
        if solver not in ('rom_cuda', 'rom_hyper', 'rom_rust'):
            for cand in (8, 5, 4, 2):
                if self.substeps_per_sensor % cand == 0 and cand <= 8:
                    return cand
        return 1

    def _settle_neutral(self, solver: str, device: str, graph_steps: int, settle_ticks: int):
        if self._is_rom:
            from serpworm.physics.rom_core import RomCore
            settler = RomCore(
                5, 1, dt=self.physics_dt, device=device, hardware=self.hw,
                tangent_interval=self.rom_tangent_interval,
            )
        elif self._is_rom_torch:
            from serpworm.physics.rom_torch import RomTorchCore
            settler = RomTorchCore(
                5, 1, dt=self.physics_dt, device=device, hardware=self.hw,
                tangent_interval=self.rom_tangent_interval,
            )
            if device == 'cuda':
                settler.capture(graph_steps)
        elif self._is_rom_rust:
            from serpworm.physics.rom_rust_core import RomRustCore
            settler = RomRustCore(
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
        rom_model = settler.rom if (self._is_rom or self._is_rom_torch) else None
        rom_json = getattr(settler, 'rom_json', None) if self._is_rom_rust else None
        del settler
        return settled_single, rom_model, rom_json

    def _build_core(self, solver: str, device: str, graph_steps: int, settled_single, rom_model, rom_json):
        if self._is_rom:
            if self._is_rom_hyper:
                from serpworm.physics.rom_hyper import RomHyperCore
                core = RomHyperCore(
                    5, self.n, dt=self.physics_dt, device=device, hardware=self.hw,
                    rom=rom_model, tangent_interval=self.rom_tangent_interval,
                )
            else:
                from serpworm.physics.rom_core import RomCore
                core = RomCore(
                    5, self.n, dt=self.physics_dt, device=device, hardware=self.hw,
                    rom=rom_model, tangent_interval=self.rom_tangent_interval,
                )
        elif self._is_rom_torch:
            from serpworm.physics.rom_torch import RomTorchCore
            core = RomTorchCore(
                5, self.n, dt=self.physics_dt, device=device, hardware=self.hw,
                rom=rom_model, tangent_interval=self.rom_tangent_interval,
            )
        elif self._is_rom_rust:
            from serpworm.physics.rom_rust_core import RomRustCore
            core = RomRustCore(
                5, self.n, dt=self.physics_dt, device=device, hardware=self.hw,
                rom_json=rom_json, tangent_interval=self.rom_tangent_interval,
            )
        else:
            core = GPUCore(
                5, self.n, dt=self.physics_dt, device=device, plate_solver=solver,
                hardware=self.hw, elements_per_strip=self.elements_per_strip, tangent_interval=1,
            )
        if hasattr(core, 'sync_settled_state'):
            core.sync_settled_state(settled_single)
        elif not self._is_rom_rust:
            for k, val in settled_single.items():
                getattr(core, k).copy_(val.expand(self.n, *val.shape[1:]))
        if device == 'cuda' and (not self._is_rom) and (not self._is_rom_rust):
            core.capture(graph_steps)
        return core

    def _init_buffers(self) -> None:
        dev, dt = self.device, self.dtype
        self.servo_neutral = torch.full((self.n, 10), self.hw.servo_neutral_rad, device=dev, dtype=dt)
        self.servo_targets = self.servo_neutral.clone()
        self.yaw_targets = torch.zeros((self.n, 4), device=dev, dtype=dt)
        self.prev_action = torch.zeros((self.n, 14), device=dev, dtype=dt)
        self.prev_action_delta = torch.zeros((self.n, 14), device=dev, dtype=dt)
        self.cmd = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.step_count = torch.zeros(self.n, device=dev, dtype=torch.long)

        # Regime & dynamic terrain tracking (simulation, Critic, & telemetry only)
        self.regime_id = torch.zeros(self.n, device=dev, dtype=torch.long)
        self.terrain_id = torch.zeros(self.n, device=dev, dtype=torch.long)
        self.post_pipe_soil = torch.zeros(self.n, device=dev, dtype=torch.bool)
        self.has_entered_pipe = torch.zeros(self.n, device=dev, dtype=torch.bool)
        self.has_exited_pipe = torch.zeros(self.n, device=dev, dtype=torch.bool)
        self.last_in_pipe = torch.zeros(self.n, device=dev, dtype=torch.bool)

        # Sensing & kinematics buffers
        self.prev_angles = torch.zeros((self.n, 14), device=dev, dtype=dt)
        self.dq = torch.zeros((self.n, 14), device=dev, dtype=dt)
        self.delayed_raw = torch.zeros((self.n, 20), device=dev, dtype=dt)
        self.filtered_vel = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.long_filtered_vel = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.long_mean_yaw = torch.zeros((self.n, 4), device=dev, dtype=dt)
        self.last_body_vel = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.last_clearance = torch.full((self.n,), 0.03, device=dev, dtype=dt)
        self.wall_ema = torch.zeros(self.n, device=dev, dtype=dt)
        self.wall_signed_ema = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_wall_max = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_wall_mean = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_strip_wall_mean = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_min_strip_z = torch.full((self.n,), 0.05, device=dev, dtype=dt)
        self.prev_pipe_arc = torch.zeros(self.n, device=dev, dtype=dt)
        self.filtered_v_arc = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_v_arc = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_slip_scalar = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_guard_reasons: dict[str, torch.Tensor] = {}
        self.last_reward_terms: dict[str, torch.Tensor] = {}

        # DR & sensor bias state
        self.dr_params = torch.zeros((self.n, 4), device=dev, dtype=dt)
        self.dr_scale = 1.0 if self.dr.enabled else 0.0
        self.joint_bias = torch.zeros((self.n, 14), device=dev, dtype=dt)
        self.gyro_bias = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.gravity_rot = torch.eye(3, device=dev, dtype=dt)[None].repeat(self.n, 1, 1)
        self.servo_gain_env = torch.full((self.n, 1), self.servo_gain, device=dev, dtype=dt)
        self.yaw_gain_env = torch.full((self.n, 1), self.yaw_gain, device=dev, dtype=dt)
        self.servo_slew_env = torch.full((self.n, 1), self.servo_slew, device=dev, dtype=dt)
        self.yaw_slew_env = torch.full((self.n, 1), self.yaw_slew, device=dev, dtype=dt)
        self.base_wheel_mu = torch.full((self.n,), self.hw.wheel_mu, device=dev, dtype=dt)
        self.dr_mu_scale = torch.ones((self.n,), device=dev, dtype=dt)
        self.dr_terr_scale = torch.ones((self.n, 5), device=dev, dtype=dt)
        self._push_interval_steps = (
            max(1, round(float(getattr(self.dr, 'push_interval_s', 0.0)) / self.policy_dt))
            if float(getattr(self.dr, 'push_interval_s', 0.0)) > 0.0 else 0
        )

        self._base_frame_size = 51 + (14 if self.include_q_err else 0)
        self.frame_size = self._base_frame_size + (4 if self.include_path_obs else 0)
        self._has_clutch_drag = bool(self.hw.wheel_clutch_drag_nm > 0.0)
        self.privileged_size = 109 if self._has_clutch_drag else 108
        self.history = torch.zeros((self.n, self.history_len, self._base_frame_size), device=dev, dtype=torch.float32)
        self.path_history = torch.zeros((self.n, self.history_len, 4), device=dev, dtype=torch.float32)
        self.path_active = torch.zeros(self.n, device=dev, dtype=torch.bool)
        self.open_path_cfg = torch.zeros((self.n, 3), device=dev, dtype=dt)

        self.angle_scale = torch.tensor(
            [max(self.hw.servo_max_rad, 1e-3)] * 10 + [max(self.hw.yaw_action_limit_rad, 1e-3)] * 4,
            device=dev, dtype=dt,
        )
        self.noise_scale = torch.tensor(
            [0.002] * 14 + [0.01] * 3 + [0.005] * 3, device=dev, dtype=dt,
        )
        self._vscale = torch.tensor(
            [max(0.05, self.task.vx_max_mm_s * 1e-3), 0.02, max(0.10, self.task.wz_max_rad_s)],
            device=dev, dtype=dt,
        )
        self._last_q = torch.zeros((self.n, 4), device=dev, dtype=dt)
        self._eye3 = torch.eye(3, device=dev, dtype=dt)[None]
        self._wall_off_row = torch.tensor([0.0, 1e6, 1e6, -1e6, 0.0], device=dev, dtype=dt)[None]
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
            device=dev, dtype=dt,
        )[None]
        self._v8_ptype, self._v8_pipe_lo, self._v8_pipe_span = build_v8_pipe_tables(dev, dt)
        self.frame_flip = torch.tensor([-1.0, -1.0, 1.0], device=dev, dtype=dt)
        self.no_reset = torch.zeros(self.n, device=dev, dtype=torch.bool)
        owners = torch.arange(10, device=dev).repeat_interleave(2)
        self.wheel_pair = owners[:, None] != owners[None, :]
        self.wheel_pair_indices = active_pair_indices(self.wheel_pair)

        if self.task.diverse_v8:
            probs = self.task.diverse_v8_probs
        elif self.task.curved_pipes:
            probs = self.task.curved_regime_probs
        else:
            probs = self.task.regime_probs
        self.regime_cdf = torch.tensor(probs, device=dev, dtype=dt).cumsum(0)
        self.regime_cdf = self.regime_cdf / self.regime_cdf[-1]

        self._use_gpipe_mode = bool(self.task.curved_pipes or self.task.diverse_v8)
        self._hard_rolling_nom, self._terrain_table = build_terrain_table(
            self.hw, self._use_gpipe_mode, self._has_clutch_drag, dev, dt
        )

    def _init_rom_buffers(self) -> None:
        dev = self.device
        self._rom_post_cfg = pack_rom_post_cfg(self)
        self._rom_flags = torch.zeros(2, device=dev, dtype=torch.int32)
        self._rom_info_scalars = torch.empty((self.n, 6), device=dev, dtype=torch.float32)
        self._rom_guards = torch.empty((self.n, 5), device=dev, dtype=torch.bool)
        self._rom_reward = torch.empty((self.n,), device=dev, dtype=torch.float32)
        self._rom_term = torch.empty((self.n,), device=dev, dtype=torch.bool)
        self._rom_trunc = torch.empty((self.n,), device=dev, dtype=torch.bool)
        self._rom_done = torch.empty((self.n,), device=dev, dtype=torch.bool)
        self._rom_pipe_type = torch.zeros((self.n,), device=dev, dtype=torch.long)
        self._rom_tobs = torch.empty((self.n, self.history_len, self._base_frame_size), device=dev, dtype=torch.float32)
        self._rom_tpriv = torch.empty((self.n, self.privileged_size), device=dev, dtype=torch.float32)
        self._rom_test = torch.empty((self.n, self.est_size), device=dev, dtype=torch.float32)
        self._rom_rst_obs = torch.zeros((self.n, self.history_len, self._base_frame_size), device=dev, dtype=torch.float32)
        self._rom_rst_priv = torch.zeros((self.n, self.privileged_size), device=dev, dtype=torch.float32)
        self._rom_rst_est = torch.zeros((self.n, self.est_size), device=dev, dtype=torch.float32)
        # Double-buffered ping-pong outputs eliminate per-step .clone() while preventing step-to-step aliasing
        self._obs_ping = (
            torch.zeros((self.n, self.history_len, self._base_frame_size), device=dev, dtype=torch.float32),
            torch.zeros((self.n, self.history_len, self._base_frame_size), device=dev, dtype=torch.float32),
        )
        self._priv_ping = (
            torch.zeros((self.n, self.privileged_size), device=dev, dtype=torch.float32),
            torch.zeros((self.n, self.privileged_size), device=dev, dtype=torch.float32),
        )
        self._est_ping = (
            torch.zeros((self.n, self.est_size), device=dev, dtype=torch.float32),
            torch.zeros((self.n, self.est_size), device=dev, dtype=torch.float32),
        )
        self._buf_slot = 0
        self._sync_rom_reset_cfg()

    def _sync_rom_reset_cfg(self) -> None:
        self._rom_hw_nom, self._rom_dr_lo, self._rom_dr_hi = pack_rom_reset_cfg(self)

    def set_stage(self, stage: int, dr_scale: float | None = None) -> None:
        self.stage = int(stage)
        if self.stage >= 3:
            self.dr.enabled = True
            if dr_scale is not None:
                self.dr_scale = float(max(0.0, min(1.0, dr_scale)))
            elif self.dr_scale <= 0.0:
                self.dr_scale = 1.0
        if self._is_rom:
            self._sync_rom_reset_cfg()

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(max(0.0, min(1.0, scale)))
        if self._is_rom:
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

    # Delegated curriculum & observation helpers (preserving internal method signatures for existing tests)
    def _apply_terrain_ids(self, mask: torch.Tensor, terr_ids: torch.Tensor) -> None:
        apply_terrain_ids(self, mask, terr_ids)

    def _sample_regimes_and_geometry(self, mask: torch.Tensor) -> None:
        sample_regimes_and_geometry(self, mask)

    def _sample_commands(self, in_or_before_pipe: torch.Tensor) -> torch.Tensor:
        return sample_commands(self, in_or_before_pipe)

    def _apply_domain_rand(self, mask: torch.Tensor) -> None:
        apply_domain_rand(self, mask)

    def _pipe_membership(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return eval_pipe_membership(self, x)

    def _in_pipe_mask(self, x: torch.Tensor) -> torch.Tensor:
        return eval_pipe_membership(self, x)[0].any(dim=-1)

    def _pipe_arc_body(self, x: torch.Tensor) -> torch.Tensor:
        return eval_pipe_arc_body(self, x)

    def _build_frame(self, packet: torch.Tensor) -> torch.Tensor:
        return build_actor_frame(self, packet)

    def _build_est_target(self) -> torch.Tensor:
        return build_est_target(self)

    def _build_privileged(
        self,
        x: torch.Tensor,
        R: torch.Tensor,
        *,
        pipe_info: tuple[torch.Tensor, torch.Tensor] | None = None,
        z_g_plates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return build_privileged_obs(self, x, R, pipe_info=pipe_info, z_g_plates=z_g_plates)

    def _eval_gpu_path_guidance(
        self, mask_cmd_update: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return eval_gpu_path_guidance(self, mask_cmd_update=mask_cmd_update)

    def _sample_path_state(self, mask: torch.Tensor) -> torch.Tensor:
        return sample_path_state(self, mask)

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
        if hasattr(self.c, 'push_state'):
            self.c.push_state(fire)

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

    def _build_rom_info(self, in_pipe_now: torch.Tensor, pipe_type: torch.Tensor, *, copy: bool) -> dict[str, torch.Tensor]:
        inf_s = self._rom_info_scalars
        if not copy:
            return {
                'body_vel': self.last_body_vel.detach(),
                'arc_vel': self.last_v_arc.detach(),
                'filtered_vel': self.filtered_vel.detach(),
                'cmd': self.cmd.detach(),
                'regime_id': self.regime_id.detach(),
                'terrain_id': self.terrain_id.detach(),
                'pipe_type': pipe_type,
                'in_pipe': in_pipe_now,
                'post_pipe': self.has_exited_pipe.detach(),
                'wall_max_n': self.last_wall_max.detach(),
                'wall_mean_n': self.last_wall_mean.detach(),
                'strip_wall_mean_n': self.last_strip_wall_mean.detach(),
                'min_strip_z_m': self.last_min_strip_z.detach(),
                'clearance': self.last_clearance.detach(),
                'yaw_rms_deg': inf_s[:, 0],
                'max_yaw_deg': inf_s[:, 1],
                'ten_act': inf_s[:, 2],
                'slip': inf_s[:, 3],
                'ratchet_lock_pct': inf_s[:, 4],
                'power_w': inf_s[:, 5],
            }
        return {
            'body_vel': self.last_body_vel.detach().clone(),
            'arc_vel': self.last_v_arc.detach().clone(),
            'filtered_vel': self.filtered_vel.detach().clone(),
            'cmd': self.cmd.detach().clone(),
            'regime_id': self.regime_id.detach().clone(),
            'terrain_id': self.terrain_id.detach().clone(),
            'pipe_type': pipe_type.clone(),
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

    def _run_hyper_selective_reset_v8(
        self,
        mask: torch.Tensor,
        out_obs: torch.Tensor,
        out_priv: torch.Tensor,
        out_est: torch.Tensor,
        *,
        full_reset: bool = False,
    ) -> None:
        self._rom_rng_seed = (self._rom_rng_seed + 1) & 0x7FFFFFFFFFFFFFFF
        dr_active = bool(self.dr.enabled and float(self.dr_scale) > 1e-6)
        obs_noise_mult = float(self.dr.obs_noise_scale) if self.noise else 0.0
        self.c.selective_reset_v8_soa(
            full_reset=full_reset,
            H_len=self.history_len,
            frame_size=self._base_frame_size,
            priv_size=self.privileged_size,
            include_q_err=self.include_q_err,
            has_clutch_drag=self._has_clutch_drag,
            use_gpipe_mode=self._use_gpipe_mode,
            rng_seed=self._rom_rng_seed,
            dr_active=dr_active,
            stage=self.stage,
            forced_regime=-1 if self.forced_regime is None else int(self.forced_regime),
            servo_neutral=self.hw.servo_neutral_rad,
            obs_noise_mult=obs_noise_mult,
            mask=mask,
            cfg=self._rom_post_cfg,
            angle_scale=self.angle_scale,
            noise_scale=self.noise_scale if self.noise else None,
            sensor_noise=None,
            dr_lo=self._rom_dr_lo,
            dr_hi=self._rom_dr_hi,
            hw_nom=self._rom_hw_nom,
            nom_dyn=self._nom_dyn,
            pm_base=self.c.plate_masses_base,
            regime_cdf=self.regime_cdf,
            terrain_table=self._terrain_table,
            v8_ptype=self._v8_ptype,
            v8_pipe_lo=self._v8_pipe_lo,
            v8_pipe_span=self._v8_pipe_span,
            init_single=self._init_single,
            dr_mu_scale=self.dr_mu_scale,
            dr_terr_scale=self.dr_terr_scale,
            servo_gain_env=self.servo_gain_env,
            yaw_gain_env=self.yaw_gain_env,
            servo_slew_env=self.servo_slew_env,
            yaw_slew_env=self.yaw_slew_env,
            joint_bias=self.joint_bias,
            gyro_bias=self.gyro_bias,
            gravity_rot=self.gravity_rot,
            dr_params=self.dr_params,
            regime_id=self.regime_id,
            terrain_id=self.terrain_id,
            post_pipe_soil=self.post_pipe_soil,
            base_wheel_mu=self.base_wheel_mu,
            has_entered_pipe=self.has_entered_pipe,
            has_exited_pipe=self.has_exited_pipe,
            cmd=self.cmd,
            servo_targets=self.servo_targets,
            yaw_targets=self.yaw_targets,
            prev_action=self.prev_action,
            prev_action_delta=self.prev_action_delta,
            filtered_vel=self.filtered_vel,
            long_filtered_vel=self.long_filtered_vel,
            long_mean_yaw=self.long_mean_yaw,
            last_body_vel=self.last_body_vel,
            wall_ema=self.wall_ema,
            wall_signed_ema=self.wall_signed_ema,
            last_wall_max=self.last_wall_max,
            last_wall_mean=self.last_wall_mean,
            last_strip_wall_mean=self.last_strip_wall_mean,
            last_slip_scalar=self.last_slip_scalar,
            filtered_v_arc=self.filtered_v_arc,
            last_v_arc=self.last_v_arc,
            last_min_strip_z=self.last_min_strip_z,
            last_clearance=self.last_clearance,
            step_count=self.step_count,
            prev_pipe_arc=self.prev_pipe_arc,
            last_in_pipe=self.last_in_pipe,
            delayed_raw=self.delayed_raw,
            prev_angles=self.prev_angles,
            dq=self.dq,
            last_q=self._last_q,
            history=self.history,
            out_obs=out_obs,
            out_priv=out_priv,
            out_est=out_est,
            out_pipe_type=self._rom_pipe_type,
        )

    def _sync_path_cmd_after_reset(
        self, mask: torch.Tensor, obs_base: torch.Tensor, priv_buf: torch.Tensor
    ) -> None:
        """Sync guidance-updated cmd[:, 1] (wz_ref) into reset history, obs, and priv[:, 8]."""
        wz_sc = max(0.10, self.task.wz_max_rad_s)
        wz_norm = (self.cmd[:, 1] / wz_sc).float()
        wz_err = ((self.filtered_vel[:, 2] - self.cmd[:, 1]) / wz_sc).float()
        m2 = mask[:, None]
        self.history[:, :, -2].copy_(torch.where(m2, wz_norm[:, None], self.history[:, :, -2]))
        obs_base[:, :, -2].copy_(torch.where(m2, wz_norm[:, None], obs_base[:, :, -2]))
        priv_buf[:, 8].copy_(torch.where(mask, wz_err, priv_buf[:, 8]))

    def reset(
        self,
        mask: torch.Tensor,
        *,
        _prepopulated: bool = False,
        _full_reset: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Ultra-fast 1-kernel persistent SoA reset for rom_hyper + diverse_v8 (zero AoS pack/unpack, zero sync!)
        if self._is_rom_hyper and self.task.diverse_v8:
            slot = 0 if _full_reset else (self._buf_slot ^ 1)
            self._buf_slot = slot
            out_obs = self._obs_ping[slot]
            out_priv = self._priv_ping[slot]
            out_est = self._est_ping[slot]
            if not _full_reset:
                if _prepopulated:
                    out_obs.copy_(self._rom_tobs)
                    out_priv.copy_(self._rom_tpriv)
                    out_est.copy_(self._rom_test)
                elif hasattr(self, 'obs'):
                    out_obs.copy_(self.history)
                    out_priv.copy_(self.critic_obs)
                    out_est.copy_(self.est_target)
                else:
                    out_obs.zero_()
                    out_priv.zero_()
                    out_est.zero_()
            self._run_hyper_selective_reset_v8(mask, out_obs, out_priv, out_est, full_reset=_full_reset)
            if self.include_path_obs:
                pf0 = self._sample_path_state(mask)
                self.path_history.copy_(torch.where(mask[:, None, None], pf0[:, None, :], self.path_history))
                self._sync_path_cmd_after_reset(mask, out_obs, out_priv)
            if self.zero_copy_step:
                return self._pack_obs(out_obs), out_priv, out_est
            return self._pack_obs(out_obs.clone()), out_priv.clone(), out_est.clone()

        if self._is_rom:
            if self._is_rom_hyper:
                self.c.sync_from_soa()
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
            if hasattr(self.c, 'reset_mask'):
                self.c.reset_mask(mask)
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
        if hasattr(self.c, 'sync_env_params'):
            self.c.sync_env_params(mask)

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
            if self._is_rom_hyper:
                self._rom_pipe_type.copy_(self.c.pipe_cfg[:, 0].round().to(torch.long))
                self.c.sync_to_soa()
            if self.include_path_obs and pf0 is not None:
                self.path_history.copy_(torch.where(mask[:, None, None], pf0[:, None, :], self.path_history))
            return self._pack_obs(self._rom_rst_obs.clone()), self._rom_rst_priv.clone(), self._rom_rst_est.clone()

        self.c.align_pose_to_ground(mask)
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
        return (
            self._pack_obs(self.history.clone()),
            self._build_privileged(x, R, pipe_info=(in_p0, lat0), z_g_plates=None),
            self._build_est_target(),
        )

    def _step_rom_hyper(self, action: torch.Tensor):
        """100% persistent SoA, zero GPU->CPU sync fast path for plate_solver='rom_hyper'."""
        c = self.c
        servo_des, yaw_des, phys_act = self.map_action(action)

        delay_prob = self.dr.action_delay_prob * float(self.dr_scale) if self.dr.enabled else 0.0
        max_delay = max(1, min(self.steps_per_action - 1, int(getattr(self.dr, 'max_action_delay_ticks', 2))))
        if self.dr.enabled and self.dr_scale > 1e-6 and self._push_interval_steps > 0:
            push_int = self._push_interval_steps
            push_p = float(getattr(self.dr, 'push_prob', 0.0)) * float(self.dr_scale)
            xy_max = float(getattr(self.dr, 'push_xy_vel_max', 0.0)) * float(self.dr_scale)
            wz_max = float(getattr(self.dr, 'push_yaw_vel_max', 0.0)) * float(self.dr_scale)
        else:
            push_int, push_p, xy_max, wz_max = 0, 0.0, 0.0, 0.0

        obs_noise_mult = float(self.dr.obs_noise_scale) if self.noise else 0.0
        self._rom_rng_seed = (self._rom_rng_seed + 1) & 0x7FFFFFFFFFFFFFFF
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
            delay_ticks=None,
            joint_bias=self.joint_bias,
            gyro_bias=self.gyro_bias,
            gravity_rot=self.gravity_rot,
            sensor_noise=None,
            delayed_raw=self.delayed_raw,
            prev_angles=self.prev_angles,
            dq=self.dq,
            save_step_snap=True,
            step_count=self.step_count,
            rng_seed=self._rom_rng_seed,
            push_interval=push_int,
            push_prob=push_p,
            push_xy_max=xy_max,
            push_wz_max=wz_max,
            delay_prob=delay_prob,
            max_delay_ticks=max_delay,
            obs_noise_mult=obs_noise_mult,
            noise_scale=self.noise_scale if self.noise else None,
        )
        in_p_mat, lat_off_now, arc_now, z_g_plates, clearance = c.eval_geom_and_clearance(compute_clearance=True)
        in_pipe_now = in_p_mat.any(dim=-1)

        slot = self._buf_slot ^ 1
        self._buf_slot = slot
        next_obs = self._obs_ping[slot]
        next_priv = self._priv_ping[slot]
        next_est = self._est_ping[slot]
        use_direct_reset = bool(self.task.diverse_v8)
        regime_mode = 2 if self.task.diverse_v8 else (1 if self.task.curved_pipes else 0)

        self._rom_rng_seed = (self._rom_rng_seed + 1) & 0x7FFFFFFFFFFFFFFF
        c.post_step_soa(
            H_len=self.history_len,
            frame_size=self._base_frame_size,
            priv_size=self.privileged_size,
            include_q_err=self.include_q_err,
            has_clutch_drag=self._has_clutch_drag,
            use_gpipe_mode=self._use_gpipe_mode,
            regime_mode=regime_mode,
            stage=self.stage,
            rng_seed=self._rom_rng_seed,
            episode_policy_steps=self.episode_policy_steps,
            command_switch_steps=self.command_switch_steps,
            cfg=self._rom_post_cfg,
            angle_scale=self.angle_scale,
            hw_nom=self._rom_hw_nom,
            terrain_table=self._terrain_table,
            servo_targets=self.servo_targets,
            yaw_targets=self.yaw_targets,
            q=q,
            last_q=self._last_q,
            phys_act=phys_act,
            packet=packet,
            dq=self.dq,
            telemetry=tel,
            in_p_mat=in_p_mat,
            lat_off=lat_off_now,
            arc_now=arc_now,
            zg_plates=z_g_plates,
            clearance=clearance,
            dr_params=self.dr_params,
            dr_mu_scale=self.dr_mu_scale,
            dr_terr_scale=self.dr_terr_scale,
            regime_id=self.regime_id,
            post_pipe_soil=self.post_pipe_soil,
            terrain_id=self.terrain_id,
            base_wheel_mu=self.base_wheel_mu,
            last_in_pipe=self.last_in_pipe,
            has_entered_pipe=self.has_entered_pipe,
            has_exited_pipe=self.has_exited_pipe,
            cmd=self.cmd,
            step_count=self.step_count,
            prev_action=self.prev_action,
            prev_action_delta=self.prev_action_delta,
            last_body_vel=self.last_body_vel,
            filtered_vel=self.filtered_vel,
            long_filtered_vel=self.long_filtered_vel,
            long_mean_yaw=self.long_mean_yaw,
            prev_pipe_arc=self.prev_pipe_arc,
            last_v_arc=self.last_v_arc,
            filtered_v_arc=self.filtered_v_arc,
            wall_ema=self.wall_ema,
            wall_signed_ema=self.wall_signed_ema,
            last_wall_max=self.last_wall_max,
            last_wall_mean=self.last_wall_mean,
            last_strip_wall_mean=self.last_strip_wall_mean,
            last_min_strip_z=self.last_min_strip_z,
            last_clearance=self.last_clearance,
            last_slip_scalar=self.last_slip_scalar,
            history=self.history,
            out_terminal_obs=self._rom_tobs,
            out_terminal_priv=self._rom_tpriv,
            out_terminal_est=self._rom_test,
            out_next_obs=next_obs,
            out_next_priv=next_priv,
            out_next_est=next_est,
            out_reward=self._rom_reward,
            out_terminated=self._rom_term,
            out_truncated=self._rom_trunc,
            out_done=self._rom_done,
            out_guards=self._rom_guards,
            out_info_scalars=self._rom_info_scalars,
            out_pipe_type=self._rom_pipe_type,
        )

        g_jl, g_tl, g_ht, g_cl, g_nf = self._rom_guards.unbind(-1)
        self.last_guard_reasons = {
            'joint_limit': g_jl, 'tilt': g_tl, 'height': g_ht, 'wheel_clearance': g_cl, 'nonfinite': g_nf,
        }

        reward = self._rom_reward if self.zero_copy_step else self._rom_reward.clone()
        terminated = self._rom_term if self.zero_copy_step else self._rom_term.clone()
        truncated = self._rom_trunc if self.zero_copy_step else self._rom_trunc.clone()
        terminal_obs_base = self._rom_tobs if self.zero_copy_step else self._rom_tobs.clone()
        terminal_priv = self._rom_tpriv if self.zero_copy_step else self._rom_tpriv.clone()

        if self.include_path_obs:
            pf_now, cte_now, herr_now = self._eval_gpu_path_guidance()
            wz_sc = max(0.10, self.task.wz_max_rad_s)
            wz_norm = (self.cmd[:, 1] / wz_sc).float()
            self.history[:, -1, -2].copy_(wz_norm)
            terminal_obs_base[:, -1, -2].copy_(wz_norm)
            next_obs[:, -1, -2].copy_(wz_norm)
            next_priv[:, 8].copy_(((self.filtered_vel[:, 2] - self.cmd[:, 1]) / wz_sc).float())
            terminal_priv[:, 8].copy_(((self.filtered_vel[:, 2] - self.cmd[:, 1]) / wz_sc).float())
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
            terminal_obs = self._pack_obs(terminal_obs_base, self.path_history.clone())
        else:
            terminal_obs = terminal_obs_base

        if use_direct_reset:
            # Unconditional masked GPU reset (ZERO GPU->CPU sync! Non-done threads exit in 1 cycle!)
            self._run_hyper_selective_reset_v8(self._rom_done, next_obs, next_priv, next_est, full_reset=False)
            if self.include_path_obs:
                pf0 = self._sample_path_state(self._rom_done)
                self.path_history.copy_(torch.where(self._rom_done[:, None, None], pf0[:, None, :], self.path_history))
                self._sync_path_cmd_after_reset(self._rom_done, next_obs, next_priv)
            if self.zero_copy_step:
                self.obs = self._pack_obs(next_obs)
                self.critic_obs = next_priv
                self.est_target = next_est
            else:
                self.obs = self._pack_obs(next_obs.clone())
                self.critic_obs = next_priv.clone()
                self.est_target = next_est.clone()
        else:
            if bool(self._rom_done.any()):
                self._rom_rst_obs.copy_(terminal_obs_base)
                self._rom_rst_priv.copy_(terminal_priv)
                self._rom_rst_est.copy_(self._rom_test)
                self.obs, self.critic_obs, self.est_target = self.reset(self._rom_done, _prepopulated=True)
            else:
                if self.zero_copy_step:
                    self.obs = self._pack_obs(next_obs)
                    self.critic_obs = next_priv
                    self.est_target = next_est
                else:
                    self.obs = self._pack_obs(next_obs.clone())
                    self.critic_obs = next_priv.clone()
                    self.est_target = next_est.clone()

        info = self._build_rom_info(in_pipe_now, self._rom_pipe_type, copy=not self.zero_copy_step)
        return self.obs, self.critic_obs, self.est_target, reward, terminated, truncated, terminal_obs, terminal_priv, info

    def _step_rom_v1(self, action: torch.Tensor):
        """Fused V1 rom_cuda fast path."""
        c = self.c
        x0 = c.x[:, :10, :3].clone()
        old_servo_tgt = self.servo_targets.clone()
        old_yaw_tgt = self.yaw_targets.clone()
        old_servo_act = c.servo.clone()
        old_q = self._last_q.clone()

        servo_des, yaw_des, phys_act = self.map_action(action)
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
            terminal_priv[:, 8].copy_(((self.filtered_vel[:, 2] - self.cmd[:, 1]) / wz_sc).float())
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

        pipe_type = c.pipe_cfg[:, 0].round().to(torch.long)
        info = self._build_rom_info(in_pipe_now, pipe_type, copy=not self.zero_copy_step)
        return self.obs, self.critic_obs, self.est_target, reward, terminated, truncated, terminal_obs, terminal_priv, info

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        if self._is_rom_hyper:
            return self._step_rom_hyper(action)
        if self._is_rom:
            return self._step_rom_v1(action)

        c = self.c
        x0 = c.x[:, :10, :3].clone()
        old_servo_tgt = self.servo_targets.clone()
        old_yaw_tgt = self.yaw_targets.clone()
        old_servo_act = c.servo.clone()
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

            wf_plates = c.last_wall_force
            wf_strips_seg = c.last_strip_wall_force.reshape(self.n, c.count, -1).sum(-1)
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
        arc_now = self._pipe_arc_body(x)
        in_p_mat, lat_off_now = self._pipe_membership(x)
        v_arc_inst = ((arc_now - self.prev_pipe_arc) / self.policy_dt).clamp(-0.30, 0.40)
        self.prev_pipe_arc.copy_(arc_now)
        self.last_v_arc.copy_(v_arc_inst)
        self.filtered_v_arc.add_(vel_alpha * (v_arc_inst - self.filtered_v_arc))
        long_alpha = 1.0 - math.exp(-self.policy_dt / 1.20)
        self.long_filtered_vel.add_(long_alpha * (self.last_body_vel - self.long_filtered_vel))
        yaw_avg_alpha = 1.0 - math.exp(-self.policy_dt / 1.50)
        self.long_mean_yaw.add_(yaw_avg_alpha * (q - self.long_mean_yaw))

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
                    ps_t = torch.where(
                        u_ps < 0.34, torch.full_like(self.terrain_id, 2),
                        torch.where(u_ps < 0.67, torch.full_like(self.terrain_id, 3), torch.full_like(self.terrain_id, 4)),
                    )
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

        switch = (self.step_count.remainder(self.command_switch_steps) == 0) & (~done)
        if bool(switch.any()):
            in_or_pre = in_pipe_now | (self._is_pipe_regime() & (~self.has_entered_pipe))
            new_c = self._sample_commands(in_or_pre)
            self.cmd.copy_(torch.where(switch[:, None], new_c, self.cmd))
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

        reset_obs, reset_priv, reset_est = self.reset(done)
        self.obs = torch.where(done[:, None, None], reset_obs, terminal_obs)
        self.critic_obs = torch.where(done[:, None], reset_priv, terminal_priv)
        self.est_target = torch.where(done[:, None], reset_est, terminal_est)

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
