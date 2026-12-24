"""Persistent FP32 10-plate Reduced-Order Model (ROM) CUDA physics core.

Drop-in GPUCore-compatible engine for 5-segment SerpWorm robots (`plate_solver='rom_cuda'`).
Replaces the 600 internal spring-steel beam DOFs with an exact Schur-condensed SPD rest
stiffness K0_std + 31-parameter nonlinear universal 1-strip potential (R^2 > 0.9998 vs
16-element FP64 FEM) and analytic 40-strip arch-bow ground/pipe contact, keeping the entire
robot state resident in warp-private shared memory across all substeps and sensor ticks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import torch

from serpworm.paths import INPUTS_DIR
from serpworm.physics.gpu_core import _CONTACT_MODEL_IDS, mul, rotate, unit
from serpworm.physics.pipe_geometry import make_off_pipe
from serpworm.physics.rom_cuda import get_extension
from serpworm.physics.steel_rom import SteelStripROM, fit_steel_strip_rom
from serpworm.physics.topology import build_topology

__all__ = ['RomCore']


class RomCore:
    """Persistent FP32 10-plate CUDA physics core mirroring GPUCore's state and API."""

    def __init__(
        self,
        count: int = 5,
        batch: int = 1,
        dt: float = 0.001,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        yaw_motor_speed: float | None = None,
        ground_contact: bool = True,
        inputs_dir: Path | str | None = None,
        hardware=None,
        rom: SteelStripROM | None = None,
        tangent_interval: int = 4,
        _load_v1_ext: bool = True,
    ):
        if int(count) not in (5, 6):
            raise ValueError(f'RomCore supports 5- or 6-segment robots (count in (5, 6)), got {count}')
        if batch < 1 or not (0.0 < dt <= 0.002):
            raise ValueError('Invalid batch size or time step')
        if int(tangent_interval) < 1:
            raise ValueError('tangent_interval must be >= 1')
        dev = torch.device(device)
        if dev.type != 'cuda':
            raise ValueError('RomCore requires a CUDA device')
        if dtype != torch.float32:
            raise ValueError('RomCore runs strictly in float32')

        self.count = int(count)
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = dev
        self.dtype = torch.float32
        self.plate_solver = 'rom_cuda'
        self.tangent_interval = int(tangent_interval)
        self.sofa_mass_compat = False
        self.legacy_rolling = False
        self.ground_contact = bool(ground_contact)
        self.budget_enabled = False
        self.strain_jacobian = False
        self.last_budget = None
        self.hardware = hardware

        if hardware is not None:
            wmu = float(hardware.wheel_mu)
            ykp = float(hardware.yaw_kp_nm_rad)
            ykd = float(hardware.yaw_kd_nms_rad)
            ytlim = float(hardware.yaw_torque_limit_nm)
            yslim = float(hardware.yaw_speed_limit_rad_s) if yaw_motor_speed is None else float(yaw_motor_speed)
            stlim = float(hardware.servo_torque_limit_nm)
            sslim = float(hardware.servo_speed_limit_rad_s)
            self.stop_gap = float(hardware.plate_stop_gap_m)
            self.tendon_crank_mode = (getattr(hardware, 'tendon_model', 'legacy_wrap') == 'crank_calibrated')
            self.horn_radius = float(getattr(hardware, 'tendon_horn_radius_m', 0.0235))
            self.guide_dist = float(getattr(hardware, 'tendon_guide_dist_m', 0.0350))
            self.tendon_slack = float(getattr(hardware, 'tendon_slack_m', 0.0))
            self.tendon_stiffness = float(getattr(hardware, 'tendon_stiffness_n_m', 2000.0))
            self.tendon_damping = float(getattr(hardware, 'tendon_damping_ns_m', 0.5))
            self.tendon_y_m = float(getattr(hardware, 'tendon_y_m', 0.0285))
            self.tendon_rest_base = float(getattr(hardware, 'tendon_rest_base_m', 0.101))
            self.tendon_neutral_ref_rad = float(getattr(hardware, 'tendon_neutral_ref_rad', 0.0))
            self.wheel_radius = float(getattr(hardware, 'wheel_radius_m', 0.018))
            self.contact_model = str(getattr(hardware, 'contact_model', 'kelvin'))
            self.implicit_contact = bool(getattr(hardware, 'implicit_contact', False))
            self.ground_kn = float(getattr(hardware, 'ground_kn_n_m', 5000.0))
            self.ground_cn = float(getattr(hardware, 'ground_cn_ns_m', 8.0))
            self.ground_hc_k = float(getattr(hardware, 'ground_hc_k', 1.6e5))
            self.ground_hc_alpha = float(getattr(hardware, 'ground_hc_alpha', 3.5))
            self.ground_soil_exp = float(getattr(hardware, 'ground_soil_exp', 1.5))
            self.ground_soil_unload_ratio = float(getattr(hardware, 'ground_soil_unload_ratio', 1.0))
            self.ground_rut_relax_m = float(getattr(hardware, 'ground_rut_relax_m', 0.025))
            self.ground_rut_lat_k = float(getattr(hardware, 'ground_rut_lat_k', 400.0))
            self.wheel_mu_lat_ratio = float(getattr(hardware, 'wheel_mu_lat_ratio', 1.0))
            self.wheel_rolling = float(getattr(hardware, 'wheel_rolling', 0.06))
            self.wheel_clutch_drag_nm = float(getattr(hardware, 'wheel_clutch_drag_nm', 0.0))
            self.wheel_mass_kg = float(getattr(hardware, 'wheel_mass_kg', 0.009))
            self.wheel_patch_radius = float(getattr(hardware, 'wheel_patch_radius_m', 0.0))
            self.wheel_pivot_mu = float(getattr(hardware, 'wheel_pivot_mu', 0.65))
            self.ratchet_backlash = float(getattr(hardware, 'ratchet_backlash_rad', 0.0))
            self.wheel_static_mu_ratio = float(getattr(hardware, 'wheel_static_mu_ratio', 1.0))
            self.rayleigh_alpha = float(getattr(hardware, 'rayleigh_alpha', 0.05))
            self.rayleigh_beta = float(getattr(hardware, 'rayleigh_beta', 0.002))
            self.tendon_capstan_mu_theta = float(getattr(hardware, 'tendon_capstan_mu_theta', 0.0))
            self.yaw_static_friction = float(getattr(hardware, 'yaw_static_friction_nm', 0.0))
            self.servo_deadband = float(getattr(hardware, 'servo_deadband_rad', 0.0))
            self._plate_masses_cfg = getattr(hardware, 'plate_masses_kg', None)
            self.strip_thin_shell_compat = bool(getattr(hardware, 'strip_thin_shell_compat', False))
            self.strip_prestress_frac = float(getattr(hardware, 'strip_prestress_frac', 0.0))
            self.strip_node_contact = bool(getattr(hardware, 'strip_node_contact', False))
        else:
            wmu, ykp, ykd, ytlim = 0.8, 2.0, 0.03, 0.5
            yslim = -1.0 if yaw_motor_speed is None else float(yaw_motor_speed)
            stlim, sslim, self.stop_gap = 0.5, 2.0, 0.075
            self.tendon_crank_mode = False
            self.horn_radius, self.guide_dist, self.tendon_slack = 0.0235, 0.035, 0.0
            self.tendon_stiffness, self.tendon_damping, self.tendon_y_m = 2000.0, 0.5, 0.0285
            self.tendon_rest_base, self.wheel_radius = 0.101, 0.018
            self.tendon_neutral_ref_rad = 0.0
            self.contact_model, self.implicit_contact = 'kelvin', False
            self.ground_kn, self.ground_cn = 5000.0, 8.0
            self.ground_hc_k, self.ground_hc_alpha, self.ground_soil_exp = 1.6e5, 3.5, 1.5
            self.ground_soil_unload_ratio, self.ground_rut_relax_m, self.ground_rut_lat_k = 1.0, 0.025, 400.0
            self.wheel_mu_lat_ratio, self.wheel_rolling, self.wheel_clutch_drag_nm = 1.0, 0.06, 0.0
            self.wheel_mass_kg, self.wheel_patch_radius, self.wheel_pivot_mu = 0.009, 0.0, 0.65
            self.ratchet_backlash, self.wheel_static_mu_ratio = 0.0, 1.0
            self.rayleigh_alpha, self.rayleigh_beta = 0.05, 0.002
            self.tendon_capstan_mu_theta, self.yaw_static_friction, self.servo_deadband = 0.0, 0.0, 0.0
            self._plate_masses_cfg = None
            self.strip_thin_shell_compat = False
            self.strip_prestress_frac = 0.0
            self.strip_node_contact = False

        if self.contact_model not in _CONTACT_MODEL_IDS:
            raise ValueError(f'Unknown contact_model: {self.contact_model!r}')
        self.contact_model_id = _CONTACT_MODEL_IDS[self.contact_model]
        self.yaw_motor_speed = None if yslim <= 0 else yslim

        data_dir = Path(inputs_dir) if inputs_dir is not None else INPUTS_DIR
        self.parameters = json.loads((data_dir / 'parameters.json').read_text(encoding='utf-8'))
        custom_topo = False
        if hardware is not None:
            if getattr(hardware, 'strip_width_m', None) is not None:
                self.parameters['strip_width_m'] = float(hardware.strip_width_m)
                custom_topo = True
            if getattr(hardware, 'strip_thickness_m', None) is not None:
                self.parameters['strip_thickness_m'] = float(hardware.strip_thickness_m)
                custom_topo = True
            if getattr(hardware, 'stress_free_bow_m', None) is not None:
                self.parameters['stress_free_bow_m'] = float(hardware.stress_free_bow_m)
                custom_topo = True
            if getattr(hardware, 'strip_chord_m', None) is not None:
                self.parameters['strip_chord_m'] = float(hardware.strip_chord_m)
                custom_topo = True
            if getattr(hardware, 'wheel_track_scale', None) is not None:
                self.parameters['wheel_track_scale'] = float(hardware.wheel_track_scale)
                custom_topo = True
        npz_path = data_dir / f'topology_{self.count}.npz'
        if self.count == 5 and (not custom_topo) and npz_path.is_file():
            raw = dict(np.load(npz_path))
        else:
            raw = build_topology(count=self.count, elements_per_strip=16, parameters=self.parameters)

        # Fit or load cached universal 1-strip ROM matching this hardware's spring steel
        self.rom = rom if rom is not None else fit_steel_strip_rom(hardware=hardware, device=dev, inputs_dir=data_dir)
        self._rom_ext = get_extension() if (_load_v1_ext and self.count == 5) else None

        self.P = 2 * self.count
        self.D = self.P
        self.S = self.count
        self.YAW = self.count - 1
        self.E = 1

        # Per-env dynamics / terrain / geometry parameters (all contiguous FP32 CUDA)
        self.wheel_mu = torch.full((self.batch, 1, 1), wmu, device=dev, dtype=torch.float32)
        self.mass_scale = torch.ones((self.batch,), device=dev, dtype=torch.float32)
        self.yaw_kp = torch.full((self.batch,), ykp, device=dev, dtype=torch.float32)
        self.yaw_kd = torch.full((self.batch,), ykd, device=dev, dtype=torch.float32)
        self.yaw_torque_limit = torch.full((self.batch,), ytlim, device=dev, dtype=torch.float32)
        self.yaw_speed_limit = torch.full((self.batch,), yslim, device=dev, dtype=torch.float32)
        self.servo_torque_limit = torch.full((self.batch,), stlim, device=dev, dtype=torch.float32)
        self.servo_speed_limit = torch.full((self.batch,), sslim, device=dev, dtype=torch.float32)

        self.env_terrain = torch.empty((self.batch, 5), device=dev, dtype=torch.float32)
        self.env_terrain[:, 0] = self.wheel_rolling
        self.env_terrain[:, 1] = self.ground_hc_k
        self.env_terrain[:, 2] = self.ground_soil_unload_ratio
        self.env_terrain[:, 3] = self.ground_rut_lat_k
        self.env_terrain[:, 4] = self.wheel_mu_lat_ratio

        self.env_dynamics = torch.empty((self.batch, 8), device=dev, dtype=torch.float32)
        self.env_dynamics[:, 0] = self.ratchet_backlash
        self.env_dynamics[:, 1] = self.wheel_static_mu_ratio
        self.env_dynamics[:, 2] = self.wheel_patch_radius
        self.env_dynamics[:, 3] = self.tendon_capstan_mu_theta
        self.env_dynamics[:, 4] = self.tendon_slack
        self.env_dynamics[:, 5] = self.yaw_static_friction
        self.env_dynamics[:, 6] = self.servo_deadband
        self.env_dynamics[:, 7] = self.wheel_clutch_drag_nm

        if self._plate_masses_cfg is not None and len(self._plate_masses_cfg) >= self.P:
            pm_base = torch.tensor(self._plate_masses_cfg[: self.P], device=dev, dtype=torch.float32)
        else:
            pm_base = torch.full((self.P,), 0.28, device=dev, dtype=torch.float32)
        # Lump half of each segment's 8 spring-steel strips onto each adjacent end plate
        self.plate_masses_base = (pm_base + float(self.rom.lumped_plate_mass_kg)).contiguous()
        self.plate_masses = self.plate_masses_base[None, :].expand(self.batch, -1).clone().contiguous()

        self.rayleigh_beta_env = torch.full((self.batch,), self.rayleigh_beta, device=dev, dtype=torch.float32)
        self.ground_geom = torch.zeros((self.batch, 5), device=dev, dtype=torch.float32)
        self.plate_terrain = torch.empty((self.batch, self.P, 9), device=dev, dtype=torch.float32)
        self.plate_terrain[:, :, 0:5] = self.env_terrain[:, None, 0:5]
        self.plate_terrain[:, :, 5] = self.wheel_mu[:, 0, 0:1]
        self.plate_terrain[:, :, 6:9] = self.ground_geom[:, None, 2:5]
        self.use_plate_terrain = torch.zeros((self.batch,), device=dev, dtype=torch.bool)
        self.obs_field = torch.zeros((self.batch, 16), device=dev, dtype=torch.float32)
        self.wall_cfg = torch.zeros((self.batch, 5), device=dev, dtype=torch.float32)
        self.wall_cfg[:, 1] = 1e6
        self.wall_cfg[:, 2] = 1e6
        self.wall_cfg[:, 3] = -1e6
        self.pipe_cfg = torch.tensor(make_off_pipe(), device=dev, dtype=torch.float32)[None, :].repeat(self.batch, 1).contiguous()

        # Shared static ROM & rigid-body constants (contiguous FP32 CUDA)
        self._K0_std = self.rom.K0_std.to(device=dev, dtype=torch.float32).contiguous()
        self._K0_u = self.rom.K0_u.to(device=dev, dtype=torch.float32).contiguous()
        self._coef_nl = self.rom.coef_nl.to(device=dev, dtype=torch.float32).contiguous()
        self._bow_coef = self.rom.bow_coef.to(device=dev, dtype=torch.float32).contiguous()
        self._bow_q_coef = self.rom.bow_q_coef.to(device=dev, dtype=torch.float32).contiguous()
        self._t_p0 = self.rom.t_p0.to(device=dev, dtype=torch.float32).contiguous()
        self._t_p1 = self.rom.t_p1.to(device=dev, dtype=torch.float32).contiguous()
        self._q_sr = self.rom.q_sr.to(device=dev, dtype=torch.float32).contiguous()

        wheel_mounts = torch.as_tensor(raw['wheel_mounts'], device=dev, dtype=torch.float32)
        self.mounts = wheel_mounts[torch.arange(self.P, device=dev) % 2].contiguous()
        self.anchors = torch.as_tensor(raw['anchors'], device=dev, dtype=torch.float32).contiguous()
        self.guides = torch.as_tensor(raw['guides'], device=dev, dtype=torch.float32).contiguous()
        if abs(self.tendon_y_m - 0.0285) > 1e-9:
            yt = self.tendon_y_m
            self.anchors = self.anchors.clone()
            self.guides = self.guides.clone()
            y_vec = torch.tensor([yt, yt, -yt, -yt], device=dev, dtype=torch.float32)
            self.anchors[:, 1] = y_vec
            self.guides[:, 1] = y_vec
            self.anchors = self.anchors.contiguous()
            self.guides = self.guides.contiguous()
        self.connector_arm = torch.tensor([-0.058, 0.0, -0.0010452742534], device=dev, dtype=torch.float32).contiguous()
        w_scale = float(getattr(hardware, 'wheel_track_scale', None) or 1.0)
        dI_w = 2.0 * float(self.wheel_mass_kg) * (0.0617601286221 ** 2) * (w_scale * w_scale - 1.0)
        ixx0 = max(1e-6, 0.0016 * 0.28 + dI_w)
        iyy0 = 0.0009 * 0.28
        izz0 = max(1e-6, 0.0009 * 0.28 + dI_w)
        self.plate_inertia_diag = torch.tensor([ixx0, iyy0, izz0], device=dev, dtype=torch.float32).contiguous()
        self.plate_inertia = torch.diag(self.plate_inertia_diag)

        # Dynamic state buffers (10 plates only — 61x fewer bodies than 610-node FEM!)
        rest_plates = torch.as_tensor(raw['rest'][: self.P], device=dev, dtype=torch.float32)
        self.x = rest_plates[None].repeat(self.batch, 1, 1).contiguous()
        self.rest = self.x.clone()
        self.v = torch.zeros((self.batch, self.P, 6), device=dev, dtype=torch.float32)
        self.servo = torch.zeros((self.batch, self.P), device=dev, dtype=torch.float32)
        self.target = self.servo.clone()
        self.yaw = torch.zeros((self.batch, self.YAW), device=dev, dtype=torch.float32)
        self.spin = torch.zeros((self.batch, self.P, 2), device=dev, dtype=torch.float32)
        self.angle = self.spin.clone()
        self.memory = torch.zeros((self.batch, self.P, 2, 3), device=dev, dtype=torch.float32)
        self.ratchet_play = torch.zeros((self.batch, self.P, 2), device=dev, dtype=torch.float32)
        self.soil_sinkage = torch.zeros((self.batch, self.P, 2), device=dev, dtype=torch.float32)
        self.tension = torch.zeros((self.batch, self.count, 4), device=dev, dtype=torch.float32)
        self.support = self.spin.clone()
        self.last_slip = torch.zeros((self.batch, self.P, 2, 2), device=dev, dtype=torch.float32)
        self.last_yaw_torque = torch.zeros((self.batch, self.YAW), device=dev, dtype=torch.float32)
        self.last_yaw_torque_cap = torch.full((self.batch, self.YAW), ytlim, device=dev, dtype=torch.float32)
        self.last_wall_force = torch.zeros((self.batch, self.P), device=dev, dtype=torch.float32)
        self.last_strip_wall_force = torch.zeros((self.batch, self.count), device=dev, dtype=torch.float32)
        self.last_strip_min_z = torch.full((self.batch, self.count), 0.10, device=dev, dtype=torch.float32)
        self.failed = torch.zeros((), device=dev, dtype=torch.bool)
        self.graph = None
        self.graph_steps = 0

        # Reusable output buffers for zero-allocation fused policy_step & geom_clearance calls
        pkt_dim = self.P + self.YAW + 6
        self._out_packet = torch.empty((self.batch, pkt_dim), device=dev, dtype=torch.float32)
        self._out_q = torch.empty((self.batch, self.YAW), device=dev, dtype=torch.float32)
        self._out_telemetry = torch.empty((self.batch, 8), device=dev, dtype=torch.float32)
        self._out_in_pipe = torch.empty((self.batch, self.P), device=dev, dtype=torch.bool)
        self._out_lat_off = torch.empty((self.batch, self.P), device=dev, dtype=torch.float32)
        self._out_arc_body = torch.empty((self.batch,), device=dev, dtype=torch.float32)
        self._out_zg_plates = torch.empty((self.batch, self.P), device=dev, dtype=torch.float32)
        self._out_clearance = torch.empty((self.batch,), device=dev, dtype=torch.float32)

    def tensor(self, x, dtype=None) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device, dtype=dtype or self.dtype)

    def _get_gravity_z(self) -> float:
        """Return vertical gravitational acceleration matching ROM CUDA kernels (-9.81 m/s^2)."""
        return -9.81

    def _takeup_raw_scalar(self, sv: float) -> float:
        g = float(self.guide_dist)
        r = float(self.horn_radius)
        sv_f = max(float(sv), 0.0)
        chord = math.sqrt(max(g * g + r * r - 2.0 * g * r * math.cos(sv_f), 1e-24))
        if self.tendon_crank_mode:
            return chord - (g - r)
        rg = max(-1.0, min(1.0, r / max(g, 1e-9)))
        alpha = math.acos(rg)
        tbase = math.sqrt(max(g * g - r * r, 0.0))
        return (chord if sv_f <= alpha else (tbase + r * (sv_f - alpha))) - (g - r)

    @property
    def _tendon_rest_base_effective(self) -> float:
        """Rest-base length shifted by takeup(tendon_neutral_ref_rad) so kernels using raw takeup match GPUCore._takeup_rel."""
        sv_ref = max(float(self.tendon_neutral_ref_rad), 0.0)
        if sv_ref > 0.0:
            return float(self.tendon_rest_base) + self._takeup_raw_scalar(sv_ref)
        return float(self.tendon_rest_base)

    def capture(self, steps: int = 1) -> None:
        """No-op: persistent warp-SMEM CUDA kernel already executes all substeps in 1 launch."""
        _ = steps

    def ground_height_and_normal(self, xy: torch.Tensor, *, use_plate_geom: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        shape_b = (self.batch,) + (1,) * (xy.ndim - 2)
        sx = self.ground_geom[:, 0].reshape(shape_b)
        sy = self.ground_geom[:, 1].reshape(shape_b)
        amp = self.ground_geom[:, 2].reshape(shape_b)
        kx = self.ground_geom[:, 3].reshape(shape_b)
        ky = self.ground_geom[:, 4].reshape(shape_b)
        if use_plate_geom and xy.ndim == 4 and xy.shape[1] == self.P:
            pt_mask = self.use_plate_terrain[:, None, None]
            amp = torch.where(pt_mask, self.plate_terrain[:, :, 6:7], amp)
            kx = torch.where(pt_mask, self.plate_terrain[:, :, 7:8], kx)
            ky = torch.where(pt_mask, self.plate_terrain[:, :, 8:9], ky)
        wx, wy = xy[..., 0], xy[..., 1]
        s_x, c_x = torch.sin(kx * wx), torch.cos(kx * wx)
        s_y, c_y = torch.sin(ky * wy), torch.cos(ky * wy)
        z_g = sx * wx + sy * wy + amp * s_x * c_y
        dz_dx = sx + amp * kx * c_x * c_y
        dz_dy = sy - amp * ky * s_x * s_y
        obs = self.obs_field
        h0 = obs[:, 0].reshape(shape_b)
        xs0 = obs[:, 1].reshape(shape_b)
        xe0 = obs[:, 2].reshape(shape_b)
        sk0 = obs[:, 3].reshape(shape_b)
        act0 = (h0 != 0.0) & (sk0 > 0.0)
        s1 = torch.sigmoid((sk0 * (xs0 - wx)).clamp(-30.0, 30.0))
        s2 = torch.where(xe0 > -1e3, torch.sigmoid((sk0 * (xe0 - wx)).clamp(-30.0, 30.0)), torch.zeros_like(s1))
        z_g = z_g + torch.where(act0, h0 * (s1 - s2), torch.zeros_like(z_g))
        dz_dx = dz_dx + torch.where(act0, -sk0 * h0 * (s1 * (1.0 - s1) - s2 * (1.0 - s2)), torch.zeros_like(dz_dx))
        for slot in (1, 2, 3):
            hi = obs[:, slot * 4 + 0].reshape(shape_b)
            cxi = obs[:, slot * 4 + 1].reshape(shape_b)
            cyi = obs[:, slot * 4 + 2].reshape(shape_b)
            inv2r2 = obs[:, slot * 4 + 3].reshape(shape_b)
            dx = wx - cxi
            dy = wy - cyi
            arg = (dx * dx + dy * dy) * inv2r2
            acti = (hi != 0.0) & (inv2r2 > 0.0) & (arg < 20.0)
            he = torch.where(acti, hi * torch.exp(-arg.clamp(0.0, 20.0)), torch.zeros_like(z_g))
            z_g = z_g + he
            dz_dx = dz_dx - 2.0 * inv2r2 * dx * he
            dz_dy = dz_dy - 2.0 * inv2r2 * dy * he
        up_raw = torch.stack((-dz_dx, -dz_dy, torch.ones_like(z_g)), dim=-1)
        return z_g, unit(up_raw)

    def align_pose_to_ground(self, mask: torch.Tensor) -> None:
        sx, sy, amp = self.ground_geom[:, 0], self.ground_geom[:, 1], self.ground_geom[:, 2]
        rx, ry = torch.atan(sy), -torch.atan(sx)
        cx, sx2 = torch.cos(0.5 * rx), torch.sin(0.5 * rx)
        cy, sy2 = torch.cos(0.5 * ry), torch.sin(0.5 * ry)
        qs = torch.stack((sx2 * cy, cx * sy2, -sx2 * sy2, cx * cy), dim=-1)
        com = self.x[:, : self.P, :3].mean(dim=1, keepdim=True)
        rel = self.x[..., :3] - com
        qs_exp = qs[:, None, :].expand(-1, self.D, -1)
        pos_rot = rotate(qs_exp, rel) + com
        z_com, _ = self.ground_height_and_normal(com[..., :2])
        pos_rot[..., 2] = pos_rot[..., 2] + z_com + amp[:, None].abs()
        quat_rot = unit(mul(qs_exp, self.x[..., 3:]))
        x_new = torch.cat((pos_rot, quat_rot), dim=-1)
        self.x.copy_(torch.where(mask[:, None, None], x_new, self.x))

    @torch.no_grad()
    def advance_steps(self, steps: int = 1) -> None:
        """Execute `steps` physics substeps completely inside warp-private shared memory."""
        n_steps = int(steps)
        if n_steps <= 0:
            return
        if self._rom_ext is None:
            raise RuntimeError('V1 RomCore extension is only available for count=5; use RomHyperCore for count=6')
        self._rom_ext.advance_steps(
            n_steps, self.tangent_interval, self.dt, self.ground_contact, self.stop_gap,
            self.tendon_crank_mode, self.horn_radius, self.guide_dist, self.tendon_stiffness, self.tendon_damping,
            self.contact_model_id, self.implicit_contact,
            self.ground_kn, self.ground_cn, self.ground_hc_alpha, self.ground_soil_exp,
            self.ground_rut_relax_m, self.wheel_pivot_mu, self.rayleigh_alpha,
            self.strip_node_contact, self.wheel_mass_kg, self.rom.L_rest,
            self._K0_std, self._K0_u, self._coef_nl, self._bow_coef, self._bow_q_coef,
            self._t_p0, self._t_p1, self._q_sr,
            self.mounts, self.anchors, self.guides,
            self.connector_arm, self.plate_inertia_diag,
            self.x, self.v, self.servo, self.target, self.yaw,
            self.spin, self.angle, self.memory,
            self.tension, self.support, self.last_slip, self.last_yaw_torque,
            self.ratchet_play, self.soil_sinkage,
            self.last_wall_force, self.last_strip_wall_force, self.last_strip_min_z,
            self.failed,
            self.wheel_mu, self.mass_scale,
            self.yaw_kp, self.yaw_kd, self.yaw_torque_limit, self.yaw_speed_limit,
            self.servo_torque_limit, self.servo_speed_limit,
            self.env_terrain, self.env_dynamics, self.ground_geom,
            self.pipe_cfg, self.wall_cfg, self.plate_masses,
            self.rayleigh_beta_env,
        )

    @torch.no_grad()
    def physics(self) -> None:
        self.advance_steps(1)

    @torch.no_grad()
    def policy_step(
        self,
        *,
        steps_per_action: int,
        substeps_per_sensor: int,
        sensor_dt: float,
        servo_des: torch.Tensor,
        yaw_des: torch.Tensor,
        servo_targets: torch.Tensor,
        yaw_targets: torch.Tensor,
        servo_gain_env: torch.Tensor,
        yaw_gain_env: torch.Tensor,
        servo_slew_env: torch.Tensor,
        yaw_slew_env: torch.Tensor,
        delay_ticks: torch.Tensor | None,
        joint_bias: torch.Tensor,
        gyro_bias: torch.Tensor,
        gravity_rot: torch.Tensor,
        sensor_noise: torch.Tensor | None,
        delayed_raw: torch.Tensor,
        prev_angles: torch.Tensor,
        dq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run all 50 Hz sensor ticks + substeps + actuation + telemetry in ONE CUDA kernel launch."""
        if self._rom_ext is None:
            raise RuntimeError('V1 policy_step is only available for count=5 RomCore')
        d_arg = None if delay_ticks is None else delay_ticks.to(dtype=torch.int32).contiguous()
        n_arg = None if sensor_noise is None else sensor_noise.contiguous()
        self._rom_ext.policy_step(
            int(steps_per_action), int(substeps_per_sensor), self.tangent_interval, self.dt, float(sensor_dt),
            self.ground_contact, self.stop_gap,
            self.tendon_crank_mode, self.horn_radius, self.guide_dist, self.tendon_stiffness, self.tendon_damping,
            self.contact_model_id, self.implicit_contact,
            self.ground_kn, self.ground_cn, self.ground_hc_alpha, self.ground_soil_exp,
            self.ground_rut_relax_m, self.wheel_pivot_mu, self.rayleigh_alpha,
            self.strip_node_contact, self.wheel_mass_kg, self.rom.L_rest,
            self._K0_std, self._K0_u, self._coef_nl, self._bow_coef, self._bow_q_coef,
            self._t_p0, self._t_p1, self._q_sr,
            self.mounts, self.anchors, self.guides,
            self.connector_arm, self.plate_inertia_diag,
            self.x, self.v, self.servo, self.target, self.yaw,
            self.spin, self.angle, self.memory,
            self.tension, self.support, self.last_slip, self.last_yaw_torque,
            self.ratchet_play, self.soil_sinkage,
            self.last_wall_force, self.last_strip_wall_force, self.last_strip_min_z,
            self.failed,
            self.wheel_mu, self.mass_scale,
            self.yaw_kp, self.yaw_kd, self.yaw_torque_limit, self.yaw_speed_limit,
            self.servo_torque_limit, self.servo_speed_limit,
            self.env_terrain, self.env_dynamics, self.ground_geom,
            self.pipe_cfg, self.wall_cfg, self.plate_masses,
            self.rayleigh_beta_env,
            servo_des.contiguous(), yaw_des.contiguous(),
            servo_targets, yaw_targets,
            servo_gain_env, yaw_gain_env,
            servo_slew_env, yaw_slew_env,
            d_arg,
            joint_bias, gyro_bias, gravity_rot,
            n_arg,
            delayed_raw, prev_angles, dq,
            self._out_packet, self._out_q, self._out_telemetry,
        )
        return self._out_packet, self._out_q, self._out_telemetry

    @torch.no_grad()
    def eval_geom_and_clearance(
        self, compute_clearance: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused CUDA evaluation of (in_pipe[B,10], lat_off[B,10], arc_body[B], zg_plates[B,10], clearance[B])."""
        if self._rom_ext is None:
            raise RuntimeError('V1 eval_geom_and_clearance is only available for count=5 RomCore')
        self._rom_ext.eval_geom_clearance(
            bool(compute_clearance),
            self.x, self.pipe_cfg, self.wall_cfg, self.ground_geom, self.mounts,
            self._out_in_pipe, self._out_lat_off, self._out_arc_body, self._out_zg_plates, self._out_clearance,
        )
        return self._out_in_pipe, self._out_lat_off, self._out_arc_body, self._out_zg_plates, self._out_clearance
