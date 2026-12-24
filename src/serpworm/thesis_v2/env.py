"""Unified 6-segment 17-DoF LiDAR robot RL & evaluation environment (V2ThesisEnv)."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import torch
from torch.nn import functional as F

from flexgraph.engine.integrated_head_v2 import (
    V2_CASTER_RADIUS_M,
    V2_OVERHANG_COM_X_M,
    _apply_overhang_gravity_torques,
    compute_v2_plate_inertia_diag,
)
from serpworm.config import HardwareConfig
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.physics.pipe_geometry import (
    eval_pipe_arc_progress_torch,
    eval_pipe_membership_torch,
    make_off_pipe,
    make_straight_pipe,
)
from serpworm.physics.rom_hyper import RomHyperCore
from serpworm.rl.world_model import compute_risk_targets
from serpworm.thesis_v2.obs import (
    ACTION_DIM,
    EST_DIM,
    PRIVILEGED_DIM,
    build_v2_thesis_actor_frame,
    build_v2_thesis_est_target,
    build_v2_thesis_privileged_obs,
    eval_v2_path_guidance,
    extract_six_segment_imu,
    get_frame_dim,
    mirror_v2_thesis_batch,
)
from serpworm.thesis_v2.spec import (
    V2_MESH_DIR,
    V2_REGIME_NAMES,
    V2_THESIS_TERRAIN_NAMES,
    V2ImuNoiseConfig,
    V2RobotSpec,
    V2ThesisTaskConfig,
    build_v2_pipe_tables,
    build_v2_terrain_table,
    load_v2_robot_spec,
    make_v2_thesis_hardware,
    make_v2_wood_calibrated_hardware,
)

__all__ = ['V2ThesisEnv']


class V2ThesisEnv:
    """Batch-parallel GPU environment unifying terrains, 8 analytical pipes, and 6-seg IMU telemetry."""

    action_size: int = ACTION_DIM
    est_size: int = EST_DIM
    privileged_size: int = PRIVILEGED_DIM

    def __init__(
        self,
        n: int = 128,
        task: V2ThesisTaskConfig | None = None,
        imu_noise: V2ImuNoiseConfig | None = None,
        *,
        device: str | torch.device = 'cuda',
        plate_solver: str | None = None,
        cuda_graph: bool = False,
        seed: int = 2026,
        forced_regime: int | str | None = None,
        forced_terrain: int | str | None = None,
        collect_imu_6seg: bool | None = None,
    ) -> None:
        self.n = int(n)
        self.device = torch.device(device)
        if plate_solver is None:
            solver = 'fused_cuda' if self.device.type == 'cuda' else 'segment_lu'
        else:
            solver = str(plate_solver)
        self.plate_solver = solver
        self.cuda_graph = bool(cuda_graph)
        self.cuda_graph_active = False
        self.dtype = torch.float32 if solver == 'rom_hyper' else torch.float64
        self.task = task or V2ThesisTaskConfig()
        self.imu_cfg = imu_noise or V2ImuNoiseConfig()
        self.spec: V2RobotSpec = load_v2_robot_spec(self.task.elements_per_strip)
        if self.task.wood_calibrated:
            self.hw: HardwareConfig = replace(
                make_v2_wood_calibrated_hardware(self.spec),
                yaw_action_limit_deg=float(self.task.yaw_action_limit_deg),
            )
        else:
            self.hw = make_v2_thesis_hardware(
                self.spec, yaw_action_limit_deg=self.task.yaw_action_limit_deg
            )

        self.policy_dt = float(self.task.policy_dt_s)
        self.sensor_dt = float(self.task.sensor_dt_s)
        self.physics_dt = float(self.task.physics_dt_s)
        self.steps_per_tick = max(1, round(self.sensor_dt / self.physics_dt))
        self.ticks_per_action = max(1, round(self.policy_dt / self.sensor_dt))
        self.episode_steps = max(1, round(float(self.task.episode_seconds) / self.policy_dt))
        self.command_switch_steps = max(1, round(float(self.task.command_switch_s) / self.policy_dt))
        self.history_len = int(self.task.history_len)
        self.include_q_err = bool(self.task.include_q_err)
        self.include_path_obs = bool(self.task.include_path_obs)
        self.frame_size = get_frame_dim(
            include_q_err=self.include_q_err,
            include_path_obs=self.include_path_obs,
        )
        self.collect_imu_6seg = (
            bool(self.task.collect_imu_6seg) if collect_imu_6seg is None else bool(collect_imu_6seg)
        )
        self.noise = bool(self.task.noise)
        self.domain_rand = bool(self.task.domain_rand)
        self.dr_scale = float(self.task.dr_scale) if self.domain_rand else 0.0
        self.stage = int(self.task.stage)
        self.rigid_only = bool(self.task.rigid_only)

        self.forced_regime_id: int | None = self._parse_regime(forced_regime)
        self.forced_terrain_id: int | None = self._parse_terrain(forced_terrain)
        self.spatial_zone_bounds: tuple[float, ...] | None = None
        self.three_zone_cfg: dict[str, Any] | None = None
        self._external_path_feats: torch.Tensor | None = None

        if solver == 'rom_hyper':
            self.core: Any = RomHyperCore(
                count=6,
                batch=self.n,
                dt=self.physics_dt,
                device=self.device,
                dtype=torch.float32,
                ground_contact=True,
                inputs_dir=V2_MESH_DIR,
                hardware=self.hw,
                tangent_interval=4,
            )
        else:
            self.core = GPUCore(
                count=6,
                batch=self.n,
                dt=self.physics_dt,
                device=self.device,
                dtype=self.dtype,
                ground_contact=True,
                plate_solver=solver,
                inputs_dir=V2_MESH_DIR,
                hardware=self.hw,
                elements_per_strip=self.task.elements_per_strip,
            )
        self._align_cad_mounts_and_rest()
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))

        self.terrain_names = V2_THESIS_TERRAIN_NAMES
        self.n_terrains = len(self.terrain_names)
        self.terrain_table = build_v2_terrain_table(self.device, self.dtype)  # [5, 9]
        if self.task.wood_calibrated:
            self.terrain_table[0] = torch.tensor(
                (
                    float(self.hw.wheel_rolling),
                    1.6e5,
                    1.0,
                    0.0,
                    float(self.hw.wheel_mu_lat_ratio),
                    float(self.hw.wheel_mu),
                    0.0,
                    6.0,
                    6.0,
                ),
                device=self.device,
                dtype=self.dtype,
            )
            self.core.wheel_pivot_mu = float(self.hw.wheel_mu)
        self.hard_profile = self.terrain_table[0]
        self._pipe_type_tbl, self._pipe_lo_tbl, self._pipe_span_tbl = build_v2_pipe_tables(
            self.device,
            self.dtype,
            z_center_m=self.task.pipe_z_center_m,
            duct_height_m=self.task.pipe_duct_height_m,
        )
        self._pipe_off_row = torch.tensor(make_off_pipe(), device=self.device, dtype=self.dtype)

        probs = torch.tensor(self.task.regime_probs, device=self.device, dtype=self.dtype)
        self.regime_cdf = (probs / probs.sum().clamp_min(1e-9)).cumsum(0)

        # Actuator ranges
        self.ten_neutral = float(self.hw.servo_neutral_deg) * math.pi / 180.0
        self.ten_span = math.radians(64.0)
        self.ten_lo = math.radians(max(float(self.hw.servo_min_deg), 4.0))
        self.ten_hi = math.radians(min(float(self.hw.servo_max_deg), 176.0))
        self.yaw_span = math.radians(float(self.hw.yaw_action_limit_deg))
        self.servo_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.servo_filter_tau_s, 1e-4))
        self.servo_slew = self.hw.servo_slew_rad_s * self.sensor_dt
        self.yaw_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.yaw_filter_tau_s, 1e-4))
        self.yaw_slew = self.hw.yaw_slew_rad_s * self.sensor_dt

        self._vscale = torch.tensor(
            [max(0.05, self.task.vx_max_mm_s * 1e-3), 0.04, max(0.10, self.task.wz_max_rad_s)],
            device=self.device,
            dtype=self.dtype,
        )
        self._nom_beta = float(self.hw.rayleigh_beta)
        self._nom_capstan = float(self.hw.tendon_capstan_mu_theta)
        self._nom_slack = float(self.hw.tendon_slack_m)
        self._nom_yaw_sf = float(self.hw.yaw_static_friction_nm)
        self._nom_yaw_kp = float(self.hw.yaw_kp_nm_rad)
        self._nom_weight_n = (
            float(-self.core.mass_action(self.core.gravity)[0, :, 2].sum().item())
            if hasattr(self.core, 'mass_action')
            else float(self.spec.nominal_weight_n)
        )

        self._init_buffers()
        self.reset()

    @staticmethod
    def _parse_regime(val: int | str | None) -> int | None:
        if val is None:
            return None
        if isinstance(val, str):
            return V2_REGIME_NAMES.index(val)
        idx = int(val)
        if not 0 <= idx < len(V2_REGIME_NAMES):
            raise ValueError(f'Invalid regime index: {idx}')
        return idx

    @staticmethod
    def _parse_terrain(val: int | str | None) -> int | None:
        if val is None:
            return None
        if isinstance(val, str):
            return V2_THESIS_TERRAIN_NAMES.index(val)
        idx = int(val)
        if not 0 <= idx < len(V2_THESIS_TERRAIN_NAMES):
            raise ValueError(f'Invalid terrain index: {idx}')
        return idx

    def _align_cad_mounts_and_rest(self) -> None:
        c = self.core
        spec = self.spec
        c.connector_arm = c.tensor([-spec.inter_gap_m, 0.0, 0.0])
        c.anchors[:, 0] = -0.004
        c.guides[:, 0] = 0.0
        c.env_dynamics[:, 4] = float(self.hw.tendon_slack_m)

        # Match exact CAD wheel contact bottom (-0.07823 m) with calibrated wheel_radius_m (0.0115 m)
        wheel_r = float(self.hw.wheel_radius_m)
        z_mount = spec.wheel_bot_z_rel_plate_m + wheel_r
        y_half = spec.wheel_track_half_y_m
        new_mounts = torch.zeros((12, 2, 3), device=self.device, dtype=self.dtype)
        for p in range(11):
            if p % 2 == 0:
                new_mounts[p, 0] = c.tensor([-0.0425, +y_half, z_mount])
                new_mounts[p, 1] = c.tensor([-0.0425, -y_half, z_mount])
            else:
                new_mounts[p, 0] = c.tensor([0.0, +y_half, 0.50])
                new_mounts[p, 1] = c.tensor([0.0, -y_half, 0.50])
        caster_r = float(spec.manifest.get('front_caster_radius_m', V2_CASTER_RADIUS_M))
        use_per_plate_overrides = (
            self.plate_solver != 'rom_hyper'
            and hasattr(c, 'caster_plate_mask')
        )
        if use_per_plate_overrides:
            z_front = spec.front_caster_bot_z_rel_plate_m + caster_r
            # Canonical 6-segment integrated_head_v2 overrides matching v2_rl_terrain_env & dynamics_v2:
            c.caster_plate_mask.zero_()
            c.caster_plate_mask[11] = True
            c.caster_radius = caster_r
            radii = torch.full((12,), wheel_r, device=self.device, dtype=self.dtype)
            radii[11] = caster_r
            c.plate_wheel_radii = radii
            c.plate_inertia_per_plate = compute_v2_plate_inertia_diag(
                c.plate_masses_base[None], c.plate_inertia_diag
            )[0]
            com_off = torch.zeros((12, 3), device=self.device, dtype=self.dtype)
            com_off[0, 0] = V2_OVERHANG_COM_X_M[0]
            com_off[11, 0] = V2_OVERHANG_COM_X_M[1]
            c.plate_com_offsets = com_off
            has_wh = torch.zeros((12,), device=self.device, dtype=torch.bool)
            has_wh[[0, 2, 4, 6, 8, 10, 11]] = True
            c.plate_has_wheel = has_wh
        else:
            z_front = spec.front_caster_bot_z_rel_plate_m + wheel_r
        casters = spec.front_casters_rel_p11_m
        new_mounts[11, 0] = c.tensor([casters[0][0], casters[0][1], z_front])
        new_mounts[11, 1] = c.tensor([casters[1][0], casters[1][1], z_front])
        c.mounts.copy_(new_mounts)
        if hasattr(c, '_mounts_c'):
            c._mounts_c = c.mounts.contiguous()
            c._anchors_c = c.anchors.contiguous()
            c._guides_c = c.guides.contiguous()
        if hasattr(c, 'refresh_static_consts'):
            c.refresh_static_consts()

        # Shift rest pose so wheels sit cleanly on z=0 with zero drop shock
        rest_bot_z = float(c.rest[0, 0, 2].item()) + spec.wheel_bot_z_rel_plate_m
        c.rest[..., 2].add_(-rest_bot_z)
        c.x.copy_(c.rest)

        # Settle on canonical hard floor profile (or calibrated wood floor) so reset has zero drop/pop shock
        if self.task.wood_calibrated:
            c.env_terrain[:, 0] = float(self.hw.wheel_rolling)
            c.env_terrain[:, 1] = 1.6e5
            c.env_terrain[:, 2] = 1.00
            c.env_terrain[:, 3] = 0.0
            c.env_terrain[:, 4] = float(self.hw.wheel_mu_lat_ratio)
            c.wheel_mu[:, 0, 0] = float(self.hw.wheel_mu)
            c.wheel_pivot_mu = float(self.hw.wheel_mu)
        else:
            c.env_terrain[:, 0] = 0.030
            c.env_terrain[:, 1] = 1.6e5
            c.env_terrain[:, 2] = 1.00
            c.env_terrain[:, 3] = 0.0
            c.env_terrain[:, 4] = 1.00
            c.wheel_mu[:, 0, 0] = 0.85
        c.ground_geom.zero_()

        c.target.fill_(math.radians(float(self.hw.servo_neutral_deg)))
        c.servo.copy_(c.target)
        for _ in range(80):
            if self.plate_solver == 'rom_hyper':
                c.advance_steps(self.steps_per_tick, flat_no_pipe=False)
            else:
                c.advance_steps(self.steps_per_tick)
            _apply_overhang_gravity_torques(c, self.sensor_dt)
        c.v.zero_()
        c.spin.zero_()
        c.angle.zero_()
        c.memory.zero_()
        c.ratchet_play.zero_()
        c.soil_sinkage.zero_()
        self._settled_x0 = c.x[0].clone()
        self._settled_ten0 = c.tension[0].clone()
        self._head_x0 = float(self._settled_x0[11, 0].item())
        if self.cuda_graph and self.device.type == 'cuda' and self.plate_solver == 'fused_cuda':
            try:
                c.capture(self.steps_per_tick)
                self.cuda_graph_active = True
            except Exception as exc:
                self.cuda_graph_active = False
                self._cuda_graph_error = f'{type(exc).__name__}: {exc}'

    def _init_buffers(self) -> None:
        dev, dt = self.device, self.dtype
        self.regime_id = torch.zeros(self.n, device=dev, dtype=torch.long)
        self.terrain_id = torch.zeros(self.n, device=dev, dtype=torch.long)
        self.terrain_weights = torch.zeros((self.n, self.n_terrains), device=dev, dtype=dt)
        self.terrain_weights[:, 0] = 1.0
        self.dr_terr_scale = torch.ones((self.n, 9), device=dev, dtype=dt)
        self.step_count = torch.zeros(self.n, device=dev, dtype=torch.long)

        self.prev_action = torch.zeros((self.n, ACTION_DIM), device=dev, dtype=dt)
        self.prev_ten = torch.full((self.n, 12), self.ten_neutral, device=dev, dtype=dt)
        self.prev_yaw = torch.zeros((self.n, 5), device=dev, dtype=dt)
        self.dq_ten = torch.zeros((self.n, 12), device=dev, dtype=dt)
        self.dq_yaw = torch.zeros((self.n, 5), device=dev, dtype=dt)
        self.servo_des = torch.full((self.n, 12), self.ten_neutral, device=dev, dtype=dt)
        self.yaw_des = torch.zeros((self.n, 5), device=dev, dtype=dt)
        self.cmd = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.open_path_cfg = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.path_active = torch.zeros(self.n, device=dev, dtype=torch.bool)

        self.servo_gain_env = torch.full((self.n, 1), self.servo_gain, device=dev, dtype=dt)
        self.yaw_gain_env = torch.full((self.n, 1), self.yaw_gain, device=dev, dtype=dt)
        self.servo_slew_env = torch.full((self.n, 1), self.servo_slew, device=dev, dtype=dt)
        self.yaw_slew_env = torch.full((self.n, 1), self.yaw_slew, device=dev, dtype=dt)
        self.joint_bias_ten = torch.zeros((self.n, 12), device=dev, dtype=dt)
        self.joint_bias_yaw = torch.zeros((self.n, 5), device=dev, dtype=dt)
        self.gyro_bias = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.seg_gyro_bias = torch.zeros((self.n, 6, 3), device=dev, dtype=dt)
        self.seg_accel_bias = torch.zeros((self.n, 6, 3), device=dev, dtype=dt)
        self.prev_seg_vel = torch.zeros((self.n, 6, 3), device=dev, dtype=dt)

        self.prev_com = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.filt_vel = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.last_body_vel = torch.zeros((self.n, 3), device=dev, dtype=dt)
        self.filtered_v_arc = torch.zeros(self.n, device=dev, dtype=dt)
        self.prev_pipe_arc = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_slip_ratio = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_slip_m_s = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_rut_m = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_power_w = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_elec_power_w = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_wall_max = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_wall_mean = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_strip_wall_mean = torch.zeros(self.n, device=dev, dtype=dt)
        self.wall_ema = torch.zeros(self.n, device=dev, dtype=dt)
        self.wall_signed_ema = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_in_pipe = torch.zeros(self.n, device=dev, dtype=torch.bool)
        self.last_in_pipe_frac = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_clearance = torch.full((self.n,), 0.015, device=dev, dtype=dt)
        self.last_cte = torch.zeros(self.n, device=dev, dtype=dt)
        self.last_herr = torch.zeros(self.n, device=dev, dtype=dt)

        self.history = torch.zeros(
            (self.n, self.history_len, self.frame_size), device=dev, dtype=torch.float32
        )

    def _rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def _randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=self.rng, device=self.device, dtype=self.dtype)

    def set_forced_regime(self, regime: int | str | None) -> None:
        self.forced_regime_id = self._parse_regime(regime)

    def set_forced_terrain(self, terrain: int | str | None) -> None:
        self.forced_terrain_id = self._parse_terrain(terrain)

    def set_stage(self, stage: int, *, dr_scale: float | None = None) -> None:
        self.stage = int(stage)
        if dr_scale is not None:
            self.set_dr_scale(dr_scale)

    def set_dr_scale(self, dr_scale: float) -> None:
        self.dr_scale = max(0.0, min(1.0, float(dr_scale))) if self.domain_rand else 0.0

    def set_spatial_zones(self, zone_bounds_x: tuple[float, float, float] | None) -> None:
        """Enable deterministic 4-terrain X-axis zones (sand | soil | gravel | grass)."""
        self.spatial_zone_bounds = zone_bounds_x
        if zone_bounds_x is not None:
            self.three_zone_cfg = None

    def set_three_zone_pipe_soil(
        self,
        *,
        x_pipe_entry: float | None = None,
        pipe_len: float | None = 1.15,
        r_in: float = 0.118,
        x_soil_gap: float = 0.08,
        k_wall: float = 3400.0,
        soil_terrain: str = 'soil',
    ) -> dict[str, float]:
        """Configure continuous 3-zone traversal: hard floor -> straight pipe -> deformable soil."""
        if pipe_len is None:
            self.three_zone_cfg = None
            return {}
        if soil_terrain not in V2_THESIS_TERRAIN_NAMES:
            raise ValueError(f'Unknown soil_terrain {soil_terrain!r}; expected one of {V2_THESIS_TERRAIN_NAMES}')
        self.spatial_zone_bounds = None
        x_entry = float(self._head_x0 - 0.45 if x_pipe_entry is None else x_pipe_entry)
        x_exit = float(x_entry - float(pipe_len))
        x_soil_start = float(x_exit - float(x_soil_gap))
        pipe_row = make_straight_pipe(
            x_entry=x_entry,
            x_exit=x_exit,
            r_in=float(r_in),
            y0=0.0,
            z_center=float(self.task.pipe_z_center_m),
            k_wall=float(k_wall),
        )
        pipe_t = torch.tensor(pipe_row, device=self.device, dtype=self.dtype)
        soil_tid = V2_THESIS_TERRAIN_NAMES.index(soil_terrain)
        self.three_zone_cfg = {
            'x_pipe_entry': x_entry,
            'x_pipe_exit': x_exit,
            'x_soil_start': x_soil_start,
            'r_in': float(r_in),
            'k_wall': float(k_wall),
            'soil_terrain': soil_terrain,
            'soil_tid': soil_tid,
            'pipe_row': pipe_t,
        }
        self.core.pipe_cfg[:] = pipe_t[None, :]
        self.core.wall_cfg[:, 4] = 0.0
        self.core.wall_cfg[:, 1] = 1e6
        self._pipe_cfg_sig = (-1, -1, -1)
        self._update_three_zone_weights()
        return {
            'x_pipe_entry': x_entry,
            'x_pipe_exit': x_exit,
            'x_soil_start': x_soil_start,
            'r_in': float(r_in),
            'k_wall': float(k_wall),
        }

    def _update_three_zone_weights(self) -> None:
        assert self.three_zone_cfg is not None
        xs = float(self.three_zone_cfg['x_soil_start'])
        soil_tid = int(self.three_zone_cfg['soil_tid'])
        px = self.core.x[:, :12, 0]
        hw_b = 0.06
        w_soil_p = torch.clamp(((xs + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
        w_soil = w_soil_p.mean(dim=1)
        weights = torch.zeros((self.n, self.n_terrains), device=self.device, dtype=self.dtype)
        weights[:, 0] = 1.0 - w_soil
        weights[:, soil_tid] = w_soil
        self._apply_terrain_profile(weights)
        self.terrain_id.copy_(weights.argmax(dim=-1))

    def set_external_path_features(self, path_feats: torch.Tensor | None) -> None:
        """Override 4D ego-frame path lookahead tensor ``[B, 4]`` for closed-loop PathTracker."""
        self._external_path_feats = None if path_feats is None else path_feats.to(device=self.device, dtype=torch.float32)

    def _apply_terrain_profile(self, weights: torch.Tensor) -> None:
        self.terrain_weights.copy_(weights)
        if self.rigid_only:
            p = self.hard_profile[None, :].expand(self.n, -1)
        else:
            p = weights @ self.terrain_table
            if self.dr_scale > 0.0:
                p = p * self.dr_terr_scale
        self.core.env_terrain[:, 0] = p[:, 0].clamp(0.02, 0.42)
        self.core.env_terrain[:, 1] = p[:, 1].clamp(3.5e3, 2.5e5)
        self.core.env_terrain[:, 2] = p[:, 2].clamp(1.0, 7.0)
        self.core.env_terrain[:, 3] = p[:, 3].clamp(0.0, 1200.0)
        self.core.env_terrain[:, 4] = p[:, 4].clamp(0.02, 1.65)
        self.core.wheel_mu[:, 0, 0] = p[:, 5].clamp(0.20, 1.05)
        self.core.ground_geom[:, 0:2] = 0.0
        self.core.ground_geom[:, 2] = p[:, 6].clamp(0.0, 0.010)
        self.core.ground_geom[:, 3] = p[:, 7].clamp(4.0, 40.0)
        self.core.ground_geom[:, 4] = p[:, 8].clamp(4.0, 40.0)

    def _update_spatial_zone_weights(self) -> None:
        assert self.spatial_zone_bounds is not None
        xb1, xb2, xb3 = (float(v) for v in self.spatial_zone_bounds)
        px = self.core.x[:, :12, 0]
        hw_b = 0.06
        w_hard = torch.zeros_like(px)
        w_sand = torch.clamp((px - (xb1 - hw_b)) / (2.0 * hw_b), 0.0, 1.0)
        w_grass = torch.clamp(((xb3 + hw_b) - px) / (2.0 * hw_b), 0.0, 1.0)
        w_soil = torch.clamp((px - (xb2 - hw_b)) / (2.0 * hw_b), 0.0, 1.0) * (1.0 - w_sand)
        w_grav = (1.0 - w_sand - w_soil - w_grass).clamp_min(0.0)
        weights = torch.stack((w_hard, w_sand, w_soil, w_grav, w_grass), dim=-1).mean(dim=1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        self._apply_terrain_profile(weights)
        self.terrain_id.copy_(weights.argmax(dim=-1))

    def _sample_regimes_and_pipes(self, mask: torch.Tensor) -> None:
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        m = int(idx.numel())
        if m == 0:
            return
        if self.forced_regime_id is not None:
            reg = torch.full((m,), self.forced_regime_id, device=self.device, dtype=torch.long)
        elif self.stage <= 1:
            reg = torch.zeros((m,), device=self.device, dtype=torch.long)
        elif self.stage == 2:
            u = self._rand(m)
            reg = torch.where(
                u < 0.50,
                torch.zeros((m,), device=self.device, dtype=torch.long),
                torch.where(
                    u < 0.75,
                    torch.full((m,), 9, device=self.device, dtype=torch.long),
                    torch.where(
                        u < 0.90,
                        torch.full((m,), 1, device=self.device, dtype=torch.long),
                        torch.full((m,), 6, device=self.device, dtype=torch.long),
                    ),
                ),
            )
        else:
            u = self._rand(m)
            reg = torch.searchsorted(self.regime_cdf, u).clamp(0, len(V2_REGIME_NAMES) - 1)
        self.regime_id[idx] = reg

        # Sample terrain IDs
        if self.forced_terrain_id is not None:
            tid = torch.full((m,), self.forced_terrain_id, device=self.device, dtype=torch.long)
        else:
            # Deformable regime (9) samples uniformly from sand/soil/gravel/grass; others default to hard
            def_tid = torch.randint(1, self.n_terrains, (m,), generator=self.rng, device=self.device, dtype=torch.long)
            tid = torch.where(reg == 9, def_tid, torch.zeros_like(def_tid))
        self.terrain_id[idx] = tid

        # Build analytical pipe_cfg[m, 12] sized ahead of head plate p=11 along -X
        p_cfg = self._pipe_off_row[None, :].repeat(m, 1)
        is_pipe = (reg >= 1) & (reg <= 8)
        if bool(is_pipe.any()):
            r_sel = reg
            lo = self._pipe_lo_tbl[r_sel]
            sp = self._pipe_span_tbl[r_sel]
            vals = lo + sp * self._rand(m, 7)

            ah_lo, ah_hi = self.task.pipe_entry_ahead_range_m
            x_entry = self._head_x0 - (ah_lo + (ah_hi - ah_lo) * self._rand(m))
            kw_lo, kw_hi = self.task.pipe_k_wall_range
            k_wall = kw_lo + (kw_hi - kw_lo) * self._rand(m)
            bend_sgn = torch.where(self._rand(m) < 0.5, 1.0, -1.0)
            y0 = (2.0 * self._rand(m) - 1.0) * 0.015

            p_new = torch.zeros_like(p_cfg)
            p_new[:, 0] = self._pipe_type_tbl[r_sel]
            p_new[:, 1] = y0
            p_new[:, 2] = vals[:, 0]
            p_new[:, 3] = x_entry
            p_new[:, 4] = x_entry - vals[:, 1]
            p_new[:, 5] = vals[:, 2]
            p_new[:, 6] = vals[:, 3]
            p_new[:, 7] = bend_sgn
            p_new[:, 8] = vals[:, 4]
            p_new[:, 9] = vals[:, 5]
            p_new[:, 10] = k_wall
            p_new[:, 11] = vals[:, 6]
            p_cfg = torch.where(is_pipe[:, None], p_new, p_cfg)
        self.core.pipe_cfg[idx] = p_cfg

        # Disable legacy bilateral wall_cfg (unified pipe_cfg supersedes it)
        self.core.wall_cfg[idx, 4] = 0.0
        self.core.wall_cfg[idx, 1] = 1e6

        # Path-guided flag & open-ground reference curve
        if self.include_path_obs:
            p_pipe = float(self.task.path_guided_pipe_prob)
            p_open = float(self.task.path_guided_open_prob)
            pa_pipe = self._rand(m) < p_pipe
            pa_open = self._rand(m) < p_open
            self.path_active[idx] = torch.where(is_pipe, pa_pipe, pa_open)
            com_x = self._settled_x0[:, 0].mean()
            com_y = self._settled_x0[:, 1].mean()
            curved = self._rand(m) < 0.55
            k_abs = 0.25 + 0.55 * self._rand(m)
            k_sgn = torch.where(self._rand(m) < 0.5, 1.0, -1.0)
            self.open_path_cfg[idx, 0] = com_x
            self.open_path_cfg[idx, 1] = com_y + (2.0 * self._rand(m) - 1.0) * 0.05
            self.open_path_cfg[idx, 2] = torch.where(curved, k_sgn * k_abs, torch.zeros_like(k_abs))
        else:
            self.path_active[idx] = False
            self.open_path_cfg[idx] = 0.0

    def _apply_domain_rand(self, mask: torch.Tensor) -> None:
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        m = int(idx.numel())
        if m == 0:
            return
        ds = float(self.dr_scale)
        c = self.core
        if ds <= 0.0:
            self.dr_terr_scale[idx] = 1.0
            c.mass_scale[idx] = 1.0
            c.plate_masses[idx] = c.plate_masses_base[None, :]
            c.rayleigh_beta_env[idx] = self._nom_beta
            c.env_dynamics[idx, 3] = self._nom_capstan
            c.env_dynamics[idx, 4] = self._nom_slack
            c.env_dynamics[idx, 5] = self._nom_yaw_sf
            c.yaw_kp[idx] = self._nom_yaw_kp
            self.joint_bias_ten[idx] = 0.0
            self.joint_bias_yaw[idx] = 0.0
            self.gyro_bias[idx] = 0.0
            self.seg_gyro_bias[idx] = 0.0
            self.seg_accel_bias[idx] = 0.0
            self.servo_gain_env[idx] = self.servo_gain
            self.yaw_gain_env[idx] = self.yaw_gain
            self.servo_slew_env[idx] = self.servo_slew
            self.yaw_slew_env[idx] = self.yaw_slew
            return

        # 5-axis Sim-to-Real domain randomization
        self.dr_terr_scale[idx] = 1.0 + 0.14 * ds * (2.0 * self._rand(m, 9) - 1.0)
        m_jit = 1.0 + 0.12 * ds * (2.0 * self._rand(m) - 1.0)
        pm_jit = 1.0 + 0.08 * ds * (2.0 * self._rand(m, 12) - 1.0)
        c.mass_scale[idx] = m_jit
        c.plate_masses[idx] = c.plate_masses_base[None, :] * pm_jit
        c.rayleigh_beta_env[idx] = self._nom_beta * (1.0 + 0.50 * ds * (2.0 * self._rand(m) - 1.0)).clamp_min(0.2)
        c.env_dynamics[idx, 3] = (self._nom_capstan * (1.0 + 0.35 * ds * (2.0 * self._rand(m) - 1.0))).clamp_min(0.02)
        c.env_dynamics[idx, 4] = self._nom_slack + 0.004 * ds * (2.0 * self._rand(m) - 1.0)
        c.env_dynamics[idx, 5] = (self._nom_yaw_sf * (1.0 + 0.40 * ds * (2.0 * self._rand(m) - 1.0))).clamp_min(0.0)
        c.yaw_kp[idx] = self._nom_yaw_kp * (1.0 + 0.18 * ds * (2.0 * self._rand(m) - 1.0))

        self.joint_bias_ten[idx] = 0.012 * ds * self._randn(m, 12)
        self.joint_bias_yaw[idx] = 0.008 * ds * self._randn(m, 5)
        self.gyro_bias[idx] = self.imu_cfg.gyro_bias_std_rad_s * ds * self._randn(m, 3)
        self.seg_gyro_bias[idx] = self.imu_cfg.gyro_bias_std_rad_s * ds * self._randn(m, 6, 3)
        self.seg_accel_bias[idx] = self.imu_cfg.accel_bias_std_m_s2 * ds * self._randn(m, 6, 3)
        act_scale = 1.0 + 0.12 * ds * (2.0 * self._rand(m, 1) - 1.0)
        self.servo_gain_env[idx] = (self.servo_gain * act_scale).clamp(0.15, 0.98)
        self.yaw_gain_env[idx] = (self.yaw_gain * act_scale).clamp(0.15, 0.98)
        self.servo_slew_env[idx] = (self.servo_slew * act_scale).clamp(0.02, 0.50)
        self.yaw_slew_env[idx] = (self.yaw_slew * act_scale).clamp(0.02, 0.40)

    def _sample_commands(self, mask: torch.Tensor) -> None:
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        m = int(idx.numel())
        if m == 0:
            return
        vx_lo = float(self.task.vx_min_mm_s) * 1e-3
        vx_hi = float(self.task.vx_max_mm_s) * 1e-3
        wz_max = float(self.task.wz_max_rad_s)
        vx = vx_lo + (vx_hi - vx_lo) * self._rand(m)
        if self.stage <= 1:
            wz = torch.zeros_like(vx)
        else:
            straight = self._rand(m) < float(self.task.straight_fraction)
            wz_rand = (2.0 * self._rand(m) - 1.0) * wz_max
            wz = torch.where(straight, torch.zeros_like(vx), wz_rand)
        stop = self._rand(m) < float(self.task.stop_fraction)
        is_pipe = (self.regime_id[idx] >= 1) & (self.regime_id[idx] <= 8)
        stop = torch.where(is_pipe, torch.zeros_like(stop), stop)
        wz = torch.where(is_pipe, torch.zeros_like(wz), wz)
        vx = torch.where(stop, torch.zeros_like(vx), vx)
        wz = torch.where(stop, torch.zeros_like(wz), wz)
        self.cmd[idx, 0] = vx
        self.cmd[idx, 1] = wz
        self.cmd[idx, 2] = stop.to(dtype=self.dtype)

    def _zero_reset(self, mask: torch.Tensor) -> None:
        c = self.core
        m3 = mask[:, None, None]
        m2 = mask[:, None]
        c.x.copy_(torch.where(m3, self._settled_x0[None].expand(self.n, -1, -1), c.x))
        c.v.copy_(torch.where(m3, torch.zeros_like(c.v), c.v))
        c.servo.copy_(torch.where(m2, self.ten_neutral, c.servo))
        c.target.copy_(torch.where(m2, self.ten_neutral, c.target))
        c.yaw.copy_(torch.where(m2, torch.zeros_like(c.yaw), c.yaw))
        c.spin.copy_(torch.where(m3, torch.zeros_like(c.spin), c.spin))
        c.angle.copy_(torch.where(m3, torch.zeros_like(c.angle), c.angle))
        c.memory.copy_(torch.where(mask[:, None, None, None], torch.zeros_like(c.memory), c.memory))
        c.ratchet_play.copy_(torch.where(m3, torch.zeros_like(c.ratchet_play), c.ratchet_play))
        c.soil_sinkage.copy_(torch.where(m3, torch.zeros_like(c.soil_sinkage), c.soil_sinkage))
        c.tension.copy_(torch.where(m3, self._settled_ten0[None].expand(self.n, -1, -1), c.tension))
        c.support.copy_(torch.where(m3, torch.zeros_like(c.support), c.support))
        c.last_wall_force.masked_fill_(m2, 0.0)
        c.last_strip_wall_force.masked_fill_(m2, 0.0)
        c.failed.fill_(False)

        self._apply_domain_rand(mask)
        if self.three_zone_cfg is not None:
            pipe_t = self.three_zone_cfg['pipe_row']
            self.core.pipe_cfg[mask] = pipe_t[None, :]
            self.core.wall_cfg[mask, 4] = 0.0
            self.core.wall_cfg[mask, 1] = 1e6
            self.regime_id[mask] = 1
            self._pipe_cfg_sig = (-1, -1, -1)
            self._update_three_zone_weights()
        else:
            self._sample_regimes_and_pipes(mask)
            if self.spatial_zone_bounds is not None:
                self._update_spatial_zone_weights()
            else:
                w = F.one_hot(self.terrain_id, num_classes=self.n_terrains).to(dtype=self.dtype)
                self._apply_terrain_profile(w)
        self._sample_commands(mask)

        self.step_count.masked_fill_(mask, 0)
        self.prev_action.masked_fill_(m2, 0.0)
        self.prev_ten.copy_(torch.where(m2, self.ten_neutral, self.prev_ten))
        self.prev_yaw.masked_fill_(m2, 0.0)
        self.dq_ten.masked_fill_(m2, 0.0)
        self.dq_yaw.masked_fill_(m2, 0.0)
        self.servo_des.copy_(torch.where(m2, self.ten_neutral, self.servo_des))
        self.yaw_des.masked_fill_(m2, 0.0)

        com_now = c.x[:, :12, :3].mean(dim=1)
        self.prev_com.copy_(torch.where(m2, com_now, self.prev_com))
        self.prev_seg_vel.masked_fill_(m3, 0.0)
        self.filt_vel.masked_fill_(m2, 0.0)
        self.last_body_vel.masked_fill_(m2, 0.0)
        self.filtered_v_arc.masked_fill_(mask, 0.0)
        self.prev_pipe_arc.masked_fill_(mask, 0.0)
        self.last_slip_ratio.masked_fill_(mask, 0.0)
        self.last_slip_m_s.masked_fill_(mask, 0.0)
        self.last_rut_m.masked_fill_(mask, 0.0)
        self.last_power_w.masked_fill_(mask, 0.0)
        self.last_elec_power_w.masked_fill_(mask, 0.0)
        self.last_wall_max.masked_fill_(mask, 0.0)
        self.last_wall_mean.masked_fill_(mask, 0.0)
        self.last_strip_wall_mean.masked_fill_(mask, 0.0)
        self.wall_ema.masked_fill_(mask, 0.0)
        self.wall_signed_ema.masked_fill_(mask, 0.0)
        self.last_in_pipe.masked_fill_(mask, False)
        self.last_in_pipe_frac.masked_fill_(mask, 0.0)
        self.last_clearance.masked_fill_(mask, 0.015)

    def _eval_pipe_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pc = self.core.pipe_cfg
        sig = (int(pc.data_ptr()), int(pc._version), int(getattr(self.core, '_unpack_count', 0)))
        if sig != getattr(self, '_pipe_cfg_sig', (-1, -1, -1)):
            use_pc = (pc[:, 0] > 0.5) & (pc[:, 10] > 0.0)
            self._has_any_pipe = bool(use_pc.any())
            self._pipe_cfg_sig = sig
        else:
            use_pc = None
        if not self._has_any_pipe:
            zeros_m = torch.zeros((self.n, 12), device=self.device, dtype=self.dtype)
            return torch.zeros((self.n, 12), device=self.device, dtype=torch.bool), zeros_m, torch.zeros(self.n, device=self.device, dtype=self.dtype)
        if use_pc is None:
            use_pc = (pc[:, 0] > 0.5) & (pc[:, 10] > 0.0)
        in_p, lat_off = eval_pipe_membership_torch(x[:, :12, :2], pc)
        in_p = torch.where(use_pc[:, None], in_p, torch.zeros_like(in_p))
        lat_off = torch.where(use_pc[:, None], lat_off, torch.zeros_like(lat_off))
        s_plates = eval_pipe_arc_progress_torch(x[:, :12, :2], pc)
        s_body = 0.65 * s_plates.mean(dim=-1) + 0.35 * s_plates[:, 9:12].mean(dim=-1)
        return in_p, lat_off, torch.where(use_pc, s_body, torch.zeros_like(s_body))

    def _compute_sensors_and_targets(
        self,
        *,
        update_dq: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.core
        x = c.x[:, :12]
        R = matrix(x[:, :, 3:7])  # [B, 12, 3, 3]
        rel = R[:, 1:10:2].transpose(-1, -2) @ R[:, 2:11:2]
        q_yaw = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])  # [B, 5]
        q_ten = c.servo  # [B, 12]

        if update_dq:
            self.dq_ten.mul_(0.65).add_(0.35 * (q_ten - self.prev_ten) / self.sensor_dt)
            self.dq_yaw.mul_(0.65).add_(0.35 * (q_yaw - self.prev_yaw) / self.sensor_dt)
            self.prev_ten.copy_(q_ten)
            self.prev_yaw.copy_(q_yaw)

        R_h = R[:, 11]
        gyro = torch.einsum('bij,bj->bi', R_h.transpose(-1, -2), c.v[:, 11, 3:6]) + self.gyro_bias
        proj_g = -R_h[:, 2, :]

        if self.noise:
            q_ten_n = q_ten + self.joint_bias_ten + 0.002 * self._randn(*q_ten.shape)
            q_yaw_n = q_yaw + self.joint_bias_yaw + 0.002 * self._randn(*q_yaw.shape)
            gyro_n = gyro + self.imu_cfg.gyro_noise_std_rad_s * self._randn(*gyro.shape)
            proj_gn = proj_g + 0.005 * self._randn(*proj_g.shape)
        else:
            q_ten_n = q_ten + self.joint_bias_ten
            q_yaw_n = q_yaw + self.joint_bias_yaw
            gyro_n, proj_gn = gyro, proj_g

        q_err_ten = ((self.servo_des - q_ten_n) / self.ten_span).clamp(-2.0, 2.0)
        q_err_yaw = ((self.yaw_des - q_yaw_n) / self.yaw_span).clamp(-2.0, 2.0)

        vx_scale = max(0.05, float(self.task.vx_max_mm_s) * 1e-3)
        wz_scale = max(0.10, float(self.task.wz_max_rad_s))
        path_feat = None
        if self.include_path_obs:
            if self._external_path_feats is not None:
                path_feat = self._external_path_feats
            else:
                path_feat, cte, herr = eval_v2_path_guidance(self)
                self.last_cte.copy_(cte)
                self.last_herr.copy_(herr)

        cmd_norm = torch.stack((self.cmd[:, 0] / vx_scale, self.cmd[:, 1] / wz_scale, self.cmd[:, 2]), dim=-1)
        frame = build_v2_thesis_actor_frame(
            q_ten_n, q_yaw_n, self.dq_ten, self.dq_yaw,
            q_err_ten, q_err_yaw, gyro_n, proj_gn,
            self.prev_action, cmd_norm,
            ten_neutral=self.ten_neutral, ten_span=self.ten_span, yaw_span=self.yaw_span,
            include_q_err=self.include_q_err, path_feat=path_feat,
        )

        in_p_mat, lat_off, _ = self._eval_pipe_state(x)
        z_g_plates, _ = c.ground_height_and_normal(x[:, :, :2])
        est_tgt = build_v2_thesis_est_target(self)
        priv = build_v2_thesis_privileged_obs(self, x, R, in_p_mat, lat_off, z_g_plates)
        return frame, priv, est_tgt, R, in_p_mat

    def map_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map 17D normalized action in [-1, 1] -> (ten_des[12], yaw_des[5], effective_u[17])."""
        a = action.to(device=self.device, dtype=self.dtype).clamp(-1.0, 1.0)
        if self.task.action_mode == 'delta':
            u = (self.prev_action + a * float(self.task.delta_step_scale)).clamp(-1.0, 1.0)
        else:
            u = a
        ten_des = (self.ten_neutral + u[:, :12] * self.ten_span).clamp(self.ten_lo, self.ten_hi)
        yaw_des = (u[:, 12:17] * self.yaw_span).clamp(-self.yaw_span, self.yaw_span)
        return ten_des, yaw_des, u

    def _step_actuator_tick(self, ten_des: torch.Tensor, yaw_des: torch.Tensor) -> None:
        d_t = (self.servo_gain_env * (ten_des - self.core.target)).clamp(-self.servo_slew_env, self.servo_slew_env)
        self.core.target.add_(d_t).clamp_(self.ten_lo, self.ten_hi)
        d_y = (self.yaw_gain_env * (yaw_des - self.core.yaw)).clamp(-self.yaw_slew_env, self.yaw_slew_env)
        self.core.yaw.add_(d_y).clamp_(-self.yaw_span, self.yaw_span)

    def get_risk_targets(self) -> torch.Tensor:
        """Return 3D FlexWM safety-risk targets ``[wall_force_norm, slip_norm, clearance_risk]``."""
        return compute_risk_targets(self.last_wall_mean, self.last_slip_m_s, self.last_clearance)

    def mirror_batch(
        self,
        obs: torch.Tensor,
        priv: torch.Tensor,
        est_tgt: torch.Tensor,
        latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return mirror_v2_thesis_batch(
            obs, priv, est_tgt, latent,
            include_q_err=self.include_q_err,
            include_path_obs=self.include_path_obs,
        )

    def reset(self, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            mask = torch.ones(self.n, device=self.device, dtype=torch.bool)
        if bool(mask.any()):
            self._zero_reset(mask)
        frame, priv, est_tgt, _, _ = self._compute_sensors_and_targets(update_dq=False)
        if mask.all():
            self.history.copy_(frame[:, None, :].expand(-1, self.history_len, -1))
        elif bool(mask.any()):
            self.history[mask] = frame[mask][:, None, :].expand(-1, self.history_len, -1)
        return self.history.clone(), priv, est_tgt

    def step(
        self,
        action: torch.Tensor,
        *,
        auto_reset: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one policy step (0.06 s default) and return (obs, priv, est_tgt, rew, done, info)."""
        c = self.core
        prev_act = self.prev_action.clone()
        ten_des, yaw_des, u_eff = self.map_action(action)
        self.servo_des.copy_(ten_des)
        self.yaw_des.copy_(yaw_des)
        self.prev_action.copy_(u_eff)

        com_before = c.x[:, :12, :3].mean(dim=1).clone()
        _, _, arc_before = self._eval_pipe_state(c.x)
        slip_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        power_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        elec_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_max_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        wall_mean_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        strip_wall_acc = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        imu_ticks: list[dict[str, torch.Tensor]] = []

        last_frame: torch.Tensor | None = None
        last_priv: torch.Tensor | None = None
        last_est: torch.Tensor | None = None
        last_R: torch.Tensor | None = None
        last_in_p: torch.Tensor | None = None

        for _ in range(self.ticks_per_action):
            if self.spatial_zone_bounds is not None:
                self._update_spatial_zone_weights()
            elif self.three_zone_cfg is not None:
                self._update_three_zone_weights()
            self._step_actuator_tick(ten_des, yaw_des)
            if self.plate_solver == 'rom_hyper':
                c.advance_steps(self.steps_per_tick, flat_no_pipe=False)
            else:
                c.advance_steps(self.steps_per_tick)
            _apply_overhang_gravity_torques(c, self.sensor_dt)

            if self.collect_imu_6seg:
                imu_d = extract_six_segment_imu(
                    c, self.prev_seg_vel, self.sensor_dt,
                    self.seg_gyro_bias, self.seg_accel_bias, self.imu_cfg,
                    self.rng, noisy=self.noise,
                )
                self.prev_seg_vel.copy_(imu_d['vel_world'].to(dtype=self.dtype))
                imu_ticks.append(imu_d)

            slip_mag = torch.linalg.vector_norm(c.last_slip, dim=-1).mean(dim=(1, 2))
            slip_acc.add_(slip_mag)
            ten_trq_pair = c.tension.reshape(self.n, 12, 2).sum(dim=-1)
            ten_p = (ten_trq_pair * self.dq_ten.abs() * 0.0235).sum(dim=-1)
            yaw_p = (c.last_yaw_torque.abs() * self.dq_yaw.abs()).sum(dim=-1)
            power_acc.add_(ten_p + yaw_p)
            # 7.4V / 3A DC servo Joule heat (5 yaw + 12 tendon)
            t_lim = max(float(self.hw.servo_torque_limit_nm), 0.1)
            y_lim = max(float(self.hw.yaw_torque_limit_nm), 0.1)
            p_joule = 22.0 * (
                (c.last_yaw_torque / y_lim).square().sum(dim=-1)
                + (ten_trq_pair * 0.0235 / t_lim).square().sum(dim=-1)
            )
            elec_acc.add_(ten_p + yaw_p + p_joule)

            wf_p = c.last_wall_force.abs()
            wf_s = c.last_strip_wall_force.abs()
            wall_max_acc.copy_(torch.maximum(wall_max_acc, torch.maximum(wf_p.max(dim=-1).values, wf_s.max(dim=-1).values)))
            wall_mean_acc.add_(wf_p.mean(dim=-1))
            strip_wall_acc.add_(wf_s.mean(dim=-1))

            last_frame, last_priv, last_est, last_R, last_in_p = self._compute_sensors_and_targets(update_dq=True)

        assert last_frame is not None and last_priv is not None and last_est is not None and last_R is not None and last_in_p is not None
        com_after = c.x[:, :12, :3].mean(dim=1)
        R_h = last_R[:, 11]
        d_world = (com_after - com_before) / self.policy_dt
        # Forward axis in plate frame is local -X
        fwd_w = -R_h[:, :, 0]
        left_w = -R_h[:, :, 1]
        vx_fwd = (d_world * fwd_w).sum(dim=-1)
        vy_lat = (d_world * left_w).sum(dim=-1)
        wz_head = c.v[:, 11, 5]
        body_vel = torch.stack((vx_fwd, vy_lat, wz_head), dim=-1)
        self.last_body_vel.copy_(body_vel)
        self.filt_vel.mul_(0.60).add_(0.40 * body_vel)

        _, lat_off, arc_after = self._eval_pipe_state(c.x)
        v_arc = (arc_after - arc_before) / self.policy_dt
        self.prev_pipe_arc.copy_(arc_after)
        self.filtered_v_arc.mul_(0.60).add_(0.40 * v_arc)
        in_pipe_now = last_in_p.any(dim=-1)
        self.last_in_pipe.copy_(in_pipe_now)
        self.last_in_pipe_frac.copy_(last_in_p.to(self.dtype).mean(dim=-1))

        inv_ticks = 1.0 / float(self.ticks_per_action)
        mean_slip = slip_acc * inv_ticks
        slip_ratio = (mean_slip / (vx_fwd.abs() + 0.06)).clamp(0.0, 2.5)
        rut_m = c.soil_sinkage.mean(dim=(1, 2))
        power_w = power_acc * inv_ticks
        elec_w = elec_acc * inv_ticks
        wall_mean = wall_mean_acc * inv_ticks
        strip_wall_mean = strip_wall_acc * inv_ticks
        side_sgn = torch.sign(lat_off.mean(dim=-1))
        self.wall_ema.mul_(0.70).add_(0.30 * torch.maximum(wall_mean, strip_wall_mean))
        self.wall_signed_ema.mul_(0.70).add_(0.30 * side_sgn * torch.maximum(wall_mean, strip_wall_mean))

        self.last_slip_m_s.copy_(mean_slip)
        self.last_slip_ratio.copy_(slip_ratio)
        self.last_rut_m.copy_(rut_m)
        self.last_power_w.copy_(power_w)
        self.last_elec_power_w.copy_(elec_w)
        self.last_wall_max.copy_(wall_max_acc)
        self.last_wall_mean.copy_(wall_mean)
        self.last_strip_wall_mean.copy_(strip_wall_mean)

        # Approximate inter-segment clearance proxy from plate-to-plate axial gap
        gaps = ((c.x[:, 1:12:2, :3] - c.x[:, 0:12:2, :3]) * (-last_R[:, 0:12:2, :, 0])).sum(dim=-1)
        self.last_clearance.copy_((gaps.min(dim=-1).values - 0.042).clamp(0.0, 0.05))

        # Physics-based reward (min_cot + turning + wall + stop + optional path tracking)
        stop_m = self.cmd[:, 2] > 0.5
        vx_eff = torch.where(in_pipe_now, v_arc, vx_fwd)
        vx_err = (vx_eff - self.cmd[:, 0]).abs()
        wz_err = (wz_head - self.cmd[:, 1]).abs()
        vx_prog = torch.minimum(vx_eff, self.cmd[:, 0]).clamp(-0.05, self.task.vx_max_mm_s * 1e-3)
        r_vx = 1.4 * torch.exp(-(vx_err / 0.045).square()) + 3.0 * vx_prog
        r_wz = torch.where(in_pipe_now, torch.zeros_like(wz_err), 0.9 * torch.exp(-(wz_err / 0.12).square()))
        r_vy = torch.where(in_pipe_now, torch.zeros_like(vy_lat), -1.2 * vy_lat.abs().clamp(0.0, 0.20))
        r_pipe_prog = torch.where(in_pipe_now & (~stop_m), 1.2 * v_arc.clamp(0.0, self.task.vx_max_mm_s * 1e-3), torch.zeros_like(v_arc))
        r_stop = -(4.0 * vx_fwd.abs() + 2.0 * wz_head.abs())
        r_task = torch.where(stop_m, r_stop, r_vx + r_wz + r_vy + r_pipe_prog)

        r_wall = -(
            0.45 * (wall_max_acc / 4.0).clamp(0.0, 2.5).square()
            + 0.18 * (wall_mean / 2.5).clamp(0.0, 3.0)
            + 0.12 * (strip_wall_mean / 2.5).clamp(0.0, 3.0)
        )
        r_slip = -0.35 * mean_slip / 0.08
        up_z = last_R[:, :, 2, 2].mean(dim=-1)
        r_posture = -1.5 * (1.0 - up_z).clamp_min(0.0)
        cot_inst = (elec_w / (self._nom_weight_n * vx_eff.clamp_min(0.04))).clamp(0.0, 15.0)
        r_elec = -0.08 * cot_inst if self.task.reward_mode == 'min_cot' else torch.zeros_like(cot_inst)
        r_reg = -0.20 * (u_eff - prev_act).square().mean(dim=-1)
        r_path = torch.zeros_like(r_task)
        if self.include_path_obs:
            pa_f = (self.path_active & (~stop_m)).to(self.dtype)
            r_path = pa_f * float(self.task.path_reward_weight) * (
                0.6 * torch.exp(-(self.last_cte / 0.06).square())
                + 0.4 * torch.exp(-(self.last_herr / 0.30).square())
            )
        reward = (self.policy_dt * (r_task + r_wall + r_slip + r_posture + r_elec + r_reg + r_path + 0.25)).float()

        self.step_count.add_(1)
        finite_ok = torch.isfinite(c.x[:, :12, :3]).all(dim=(1, 2)) & torch.isfinite(c.v[:, :12, :3]).all(dim=(1, 2))
        upright_ok = last_R[:, :, 2, 2].min(dim=-1).values > 0.25
        height_ok = c.x[:, :12, 2].min(dim=-1).values > -0.05
        failed = (~finite_ok) | (~upright_ok) | (~height_ok)
        reward = torch.where(failed, reward - 2.0, reward)
        timeout = self.step_count >= self.episode_steps
        done = failed | timeout

        # Periodic command refresh
        sw_mask = (self.step_count % self.command_switch_steps == 0) & (~done)
        if bool(sw_mask.any()):
            self._sample_commands(sw_mask)

        # Shift history buffer
        self.history[:, :-1, :] = self.history[:, 1:, :].clone()
        self.history[:, -1, :] = last_frame

        info: dict[str, Any] = {
            'vx_cm_s': (vx_eff * 100.0).detach(),
            'vx_body_cm_s': (vx_fwd * 100.0).detach(),
            'wz_rad_s': wz_head.detach(),
            'cot': cot_inst.detach(),
            'mech_power_w': power_w.detach(),
            'elec_power_w': elec_w.detach(),
            'slip_ratio': slip_ratio.detach(),
            'slip_m_s': mean_slip.detach(),
            'rut_m': rut_m.detach(),
            'wall_max_n': wall_max_acc.detach(),
            'wall_mean_n': wall_mean.detach(),
            'strip_wall_mean_n': strip_wall_mean.detach(),
            'in_pipe_frac': self.last_in_pipe_frac.detach(),
            'failed': failed.detach(),
            'timeout': timeout.detach(),
            'regime_id': self.regime_id.detach(),
            'terrain_id': self.terrain_id.detach(),
            'risk_targets': self.get_risk_targets().detach(),
        }
        if self.collect_imu_6seg:
            info['imu_6seg'] = imu_ticks

        if auto_reset and bool(done.any()):
            self._zero_reset(done)
            rf, _, _ = self._compute_sensors_and_targets(update_dq=False)[:3]
            self.history[done] = rf[done][:, None, :].expand(-1, self.history_len, -1)

        return (
            self.history.clone(),
            last_priv,
            last_est,
            torch.nan_to_num(reward, nan=-2.0, posinf=0.0, neginf=-2.0),
            done,
            info,
        )
