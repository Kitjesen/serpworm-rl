"""Pure-Rust Rayon N-segment Reduced-Order Model adapter (`RomRustCore`) for RL training & SysID.

Wraps `flexgraph_rs.FlexGraphRsRomBatchSolver` behind the exact `GPUCore` / `RomTorchCore`
PyTorch tensor API so `UnifiedSerpWormEnv` and `AutonomousPhaseEnv` can run fast Rayon physics
with full custom `HardwareConfig`, domain randomization, uneven terrain, curved pipes, settled
states, velocity pushes, and arbitrary segment counts (`count >= 1`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flexgraph_rs import FlexGraphRsRomSolver, build_serpworm_envelope_json
from serpworm.paths import INPUTS_DIR
from serpworm.physics.gpu_core import mul, rotate, unit
from serpworm.physics.pipe_geometry import make_off_pipe
from serpworm.physics.rom_torch import load_steel_rom_from_rust_json
from serpworm.physics.topology import build_topology

__all__ = ['RomRustCore']

_CONTACT_MAT_MAP: dict[str, tuple[int, str]] = {
    'kelvin': (0, 'kelvin_floor'),
    'arpc_hard': (0, 'hard_floor'),
    'arpc_soft_soil': (2, 'bekker_soft_soil'),
    'arpc_carpet': (3, 'carpet'),
    'arpc_gravel': (4, 'gravel'),
}


class RomRustCore:
    """Drop-in `GPUCore` / `RomTorchCore` adapter backed by pure-Rust FP64 `FlexGraphRsRomBatchSolver`."""

    def __init__(
        self,
        count: int = 5,
        batch: int = 1,
        dt: float = 0.001,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        hardware: Any = None,
        rom_json: str | None = None,
        tangent_interval: int = 4,
        num_threads: int = 0,
        fit_samples: int = 48,
        inputs_dir: Path | str | None = None,
        ground_contact: bool = True,
        yaw_motor_speed: float | None = None,
        elements_per_strip: int = 16,
    ):
        n_seg = int(count)
        n_batch = int(batch)
        if n_seg < 1:
            raise ValueError(f'RomRustCore requires count >= 1, got {count}')
        if n_batch < 1 or not (0.0 < float(dt) <= 0.01):
            raise ValueError(f'Invalid batch ({batch}) or dt ({dt})')

        dev = torch.device(device if (str(device) != 'cuda' or torch.cuda.is_available()) else 'cpu')
        self.count = n_seg
        self.batch = n_batch
        self.dt = float(dt)
        self.device = dev
        self.dtype = dtype
        self.plate_solver = 'rom_rust'
        self.graph_steps = 0
        self.tangent_interval = max(1, int(tangent_interval))
        self.ground_contact = bool(ground_contact)
        self.hardware = hardware
        self.P = 2 * n_seg
        self.D = self.P
        self.S = n_seg
        self.E = 1
        self.n_yaw = max(0, n_seg - 1)
        self._settled_single: dict[str, np.ndarray] | None = None

        # Mirror RomTorchCore hardware parameters without silent archetype fallback
        if hardware is not None:
            wmu = float(getattr(hardware, 'wheel_mu', 0.80))
            ykp = float(getattr(hardware, 'yaw_kp_nm_rad', 10.0))
            ykd = float(getattr(hardware, 'yaw_kd_nms_rad', 0.12))
            ytlim = float(getattr(hardware, 'yaw_torque_limit_nm', 2.45))
            yslim = (
                float(getattr(hardware, 'yaw_speed_limit_rad_s', 8.2))
                if yaw_motor_speed is None
                else float(yaw_motor_speed)
            )
            stlim = float(getattr(hardware, 'servo_torque_limit_nm', 2.45))
            sslim = float(getattr(hardware, 'servo_speed_limit_rad_s', 8.2))
            self.stop_gap = float(getattr(hardware, 'plate_stop_gap_m', 0.075))
            self.tendon_crank_mode = getattr(hardware, 'tendon_model', 'legacy_wrap') == 'crank_calibrated'
            self.horn_radius = float(getattr(hardware, 'tendon_horn_radius_m', 0.0235))
            self.guide_dist = float(getattr(hardware, 'tendon_guide_dist_m', 0.0350))
            self.tendon_slack = float(getattr(hardware, 'tendon_slack_m', 0.0))
            self.tendon_stiffness = float(getattr(hardware, 'tendon_stiffness_n_m', 2000.0))
            self.tendon_damping = float(getattr(hardware, 'tendon_damping_ns_m', 0.5))
            self.tendon_y_m = float(getattr(hardware, 'tendon_y_m', 0.0285))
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
            plate_masses_cfg = getattr(hardware, 'plate_masses_kg', None)
            strip_bow = bool(getattr(hardware, 'strip_node_contact', True))
        else:
            wmu, ykp, ykd, ytlim = 0.80, 2.0, 0.03, 0.5
            yslim = -1.0 if yaw_motor_speed is None else float(yaw_motor_speed)
            stlim, sslim, self.stop_gap = 0.5, 2.0, 0.075
            self.tendon_crank_mode = False
            self.horn_radius, self.guide_dist, self.tendon_slack = 0.0235, 0.0350, 0.0
            self.tendon_stiffness, self.tendon_damping, self.tendon_y_m = 2000.0, 0.5, 0.0285
            self.contact_model, self.implicit_contact = 'kelvin', False
            self.ground_kn, self.ground_cn = 5000.0, 8.0
            self.ground_hc_k, self.ground_hc_alpha, self.ground_soil_exp = 1.6e5, 3.5, 1.5
            self.ground_soil_unload_ratio, self.ground_rut_relax_m = 1.0, 0.025
            self.ground_rut_lat_k, self.wheel_mu_lat_ratio = 400.0, 1.0
            self.wheel_rolling, self.wheel_clutch_drag_nm = 0.06, 0.0
            self.wheel_mass_kg, self.wheel_patch_radius, self.wheel_pivot_mu = 0.009, 0.0, 0.65
            self.ratchet_backlash, self.wheel_static_mu_ratio = 0.0, 1.0
            self.rayleigh_alpha, self.rayleigh_beta = 0.05, 0.002
            self.tendon_capstan_mu_theta, self.yaw_static_friction, self.servo_deadband = 0.0, 0.0, 0.0
            plate_masses_cfg = None
            strip_bow = True

        if self.contact_model not in _CONTACT_MAT_MAP:
            raise ValueError(f'Unsupported contact_model for RomRustCore: {self.contact_model!r}')
        mat_id, world_sdf = _CONTACT_MAT_MAP[self.contact_model]
        if not self.ground_contact:
            world_sdf = 'empty'
        self._use_kelvin_floor = bool(
            self.ground_contact and self.contact_model == 'kelvin' and not self.implicit_contact
        )

        envelope_json = build_serpworm_envelope_json(
            n_segments=self.count,
            elements_per_strip=int(elements_per_strip),
            hardware=hardware,
            ground_contact=self.ground_contact,
            dt=self.dt,
            material_profile_id=mat_id,
            yaw_motor_speed=yaw_motor_speed,
        )
        cfg = {
            'implicit_contact': self.implicit_contact,
            'strip_bow_contact': strip_bow,
            'tangent_interval': self.tangent_interval,
            'world_sdf': world_sdf,
            'ground_mat_id': mat_id,
        }
        self._template = FlexGraphRsRomSolver.from_json(
            envelope_json,
            rom_json=rom_json,
            config=cfg,
            fit_samples=int(fit_samples),
        )
        self.rom_json = self._template.export_rom_json()
        self.rom = load_steel_rom_from_rust_json(self.rom_json)
        self._batch = self._template.make_batch(self.batch, num_threads=int(num_threads))

        data_dir = Path(inputs_dir) if inputs_dir is not None else INPUTS_DIR
        params = json.loads((data_dir / 'parameters.json').read_text(encoding='utf-8'))
        npz_path = data_dir / f'topology_{self.count}.npz'
        raw = (
            dict(np.load(npz_path))
            if npz_path.is_file()
            else build_topology(
                count=self.count, elements_per_strip=int(elements_per_strip), parameters=params
            )
        )
        wheel_mounts = torch.as_tensor(raw['wheel_mounts'], device=dev, dtype=dtype)
        self.mounts = wheel_mounts[torch.arange(self.P, device=dev) % 2].contiguous()
        self.anchors = torch.as_tensor(raw['anchors'], device=dev, dtype=dtype).contiguous()
        self.guides = torch.as_tensor(raw['guides'], device=dev, dtype=dtype).contiguous()
        self.connector_arm = torch.tensor([-0.058, 0.0, -0.0010452742534], device=dev, dtype=dtype)

        # Initialize synchronized state tensors from Rust batch state
        poses_np, vels_np, fail_np = self._batch.step(dt=self.dt, substeps=0)
        self.x = torch.as_tensor(poses_np, device=dev, dtype=dtype).clone()
        self.rest = self.x.clone()
        self.v = torch.as_tensor(vels_np, device=dev, dtype=dtype).clone()
        self.servo = torch.zeros((self.batch, self.P), device=dev, dtype=dtype)
        self.target = torch.zeros((self.batch, self.P), device=dev, dtype=dtype)
        self.yaw = torch.zeros((self.batch, self.n_yaw), device=dev, dtype=dtype)
        self.yaw_angles = torch.zeros((self.batch, self.n_yaw), device=dev, dtype=dtype)
        self.spin = torch.zeros((self.batch, self.P, 2), device=dev, dtype=dtype)
        self.angle = torch.zeros((self.batch, self.P, 2), device=dev, dtype=dtype)
        self.memory = torch.zeros((self.batch, self.P, 2, 3), device=dev, dtype=dtype)
        self.ratchet_play = torch.zeros((self.batch, self.P, 2), device=dev, dtype=dtype)
        self.soil_sinkage = torch.zeros((self.batch, self.P, 2), device=dev, dtype=dtype)
        self.tension = torch.zeros((self.batch, self.S, 4), device=dev, dtype=dtype)
        self.support = torch.zeros((self.batch, self.P, 2), device=dev, dtype=dtype)
        self.last_slip = torch.zeros((self.batch, self.P, 2, 2), device=dev, dtype=dtype)
        self.last_yaw_torque = torch.zeros((self.batch, self.n_yaw), device=dev, dtype=dtype)
        self.last_yaw_torque_cap = torch.full((self.batch, self.n_yaw), ytlim, device=dev, dtype=dtype)
        self.last_wall_force = torch.zeros((self.batch, self.P), device=dev, dtype=dtype)
        self.last_strip_wall_force = torch.zeros((self.batch, 8 * self.S), device=dev, dtype=dtype)
        self.last_strip_min_z = torch.full((self.batch, 8 * self.S), 0.10, device=dev, dtype=dtype)
        self.last_strip_ground_force = torch.zeros((self.batch, self.S), device=dev, dtype=dtype)
        self.failed = torch.tensor(bool(np.any(fail_np)), device=dev, dtype=torch.bool)

        # Domain randomization & compatibility parameter buffers expected by UnifiedSerpWormEnv & AutonomousPhaseEnv
        self.wheel_mu = torch.full((self.batch, 1, 1), wmu, device=dev, dtype=dtype)
        self.mass_scale = torch.ones((self.batch,), device=dev, dtype=dtype)
        pm_base = (
            torch.tensor([float(x) for x in plate_masses_cfg[: self.P]], device=dev, dtype=dtype)
            if (plate_masses_cfg is not None and len(plate_masses_cfg) >= self.P)
            else torch.full((self.P,), 0.28, device=dev, dtype=dtype)
        )
        self.plate_masses_base = (pm_base + float(self.rom.lumped_plate_mass_kg)).contiguous()
        self.plate_masses = self.plate_masses_base[None, :].expand(self.batch, -1).clone()
        self.yaw_kp = torch.full((self.batch,), ykp, device=dev, dtype=dtype)
        self.yaw_kd = torch.full((self.batch,), ykd, device=dev, dtype=dtype)
        self.yaw_torque_limit = torch.full((self.batch,), ytlim, device=dev, dtype=dtype)
        self.yaw_speed_limit = torch.full((self.batch,), yslim, device=dev, dtype=dtype)
        self.servo_torque_limit = torch.full((self.batch,), stlim, device=dev, dtype=dtype)
        self.servo_speed_limit = torch.full((self.batch,), sslim, device=dev, dtype=dtype)
        self.rayleigh_beta_env = torch.full((self.batch,), self.rayleigh_beta, device=dev, dtype=dtype)

        self.env_terrain = torch.zeros((self.batch, 5), device=dev, dtype=dtype)
        self.env_terrain[:, 0] = self.wheel_rolling
        self.env_terrain[:, 1] = self.ground_hc_k
        self.env_terrain[:, 2] = self.ground_soil_unload_ratio
        self.env_terrain[:, 3] = self.ground_rut_lat_k
        self.env_terrain[:, 4] = self.wheel_mu_lat_ratio

        self.env_dynamics = torch.zeros((self.batch, 8), device=dev, dtype=dtype)
        self.env_dynamics[:, 0] = self.ratchet_backlash
        self.env_dynamics[:, 1] = self.wheel_static_mu_ratio
        self.env_dynamics[:, 2] = self.wheel_patch_radius
        self.env_dynamics[:, 3] = self.tendon_capstan_mu_theta
        self.env_dynamics[:, 4] = self.tendon_slack
        self.env_dynamics[:, 5] = self.yaw_static_friction
        self.env_dynamics[:, 6] = self.servo_deadband
        self.env_dynamics[:, 7] = self.wheel_clutch_drag_nm

        self.ground_geom = torch.zeros((self.batch, 5), device=dev, dtype=dtype)
        self.wall_cfg = torch.zeros((self.batch, 5), device=dev, dtype=dtype)
        self.wall_cfg[:, 1] = 1e6
        self.wall_cfg[:, 2] = 1e6
        self.wall_cfg[:, 3] = -1e6
        self.pipe_cfg = torch.tensor(make_off_pipe(), device=dev, dtype=dtype)[None, :].repeat(self.batch, 1)

        self._sync_telemetry_only(poses_np, vels_np, fail_np)

    def tensor(self, x: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device, dtype=dtype or self.dtype)

    def capture(self, steps: int = 1) -> None:
        _ = steps

    def ground_height_and_normal(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate per-env ground height `z_g(x,y)` and local unit normal for `xy (B, ..., 2)`."""
        shape_b = (self.batch,) + (1,) * (xy.ndim - 2)
        sx = self.ground_geom[:, 0].reshape(shape_b)
        sy = self.ground_geom[:, 1].reshape(shape_b)
        amp = self.ground_geom[:, 2].reshape(shape_b)
        kx = self.ground_geom[:, 3].reshape(shape_b)
        ky = self.ground_geom[:, 4].reshape(shape_b)
        wx, wy = xy[..., 0], xy[..., 1]
        s_x, c_x = torch.sin(kx * wx), torch.cos(kx * wx)
        s_y, c_y = torch.sin(ky * wy), torch.cos(ky * wy)
        z_g = sx * wx + sy * wy + amp * s_x * c_y
        dz_dx = sx + amp * kx * c_x * c_y
        dz_dy = sy - amp * ky * s_x * s_y
        up_raw = torch.stack((-dz_dx, -dz_dy, torch.ones_like(z_g)), dim=-1)
        return z_g, unit(up_raw)

    def align_pose_to_ground(self, mask: torch.Tensor) -> None:
        """Rotate & lift reset environments flush onto their sloped/undulating `ground_geom` and sync Rust."""
        m = mask.to(device=self.device, dtype=torch.bool).reshape(self.batch)
        if not bool(m.any().item()):
            return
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
        self.x.copy_(torch.where(m[:, None, None], x_new, self.x))
        mask_np = m.detach().cpu().numpy().astype(bool)
        self._batch.set_state(
            mask=mask_np,
            poses=self.x.detach().cpu().numpy(),
        )

    def sync_settled_state(self, settled_single: dict[str, torch.Tensor]) -> None:
        """Install pre-settled neutral state across all batched Rust & PyTorch buffers."""
        for k, val in settled_single.items():
            if hasattr(self, k):
                dst = getattr(self, k)
                src = val.to(device=self.device, dtype=dst.dtype).expand(self.batch, *val.shape[1:])
                dst.copy_(src)
        self.rest = self.x.clone()

        def _row0(key: str, shape_tail: tuple[int, ...]) -> np.ndarray | None:
            t = settled_single.get(key)
            if t is None:
                return None
            return np.ascontiguousarray(
                t[0:1].detach().cpu().numpy().reshape(1, *shape_tail), dtype=np.float64
            )

        self._settled_single = {
            k: arr
            for k, arr in (
                ('poses', _row0('x', (self.P, 7))),
                ('vels', _row0('v', (self.P, 6))),
                ('servo_pos', _row0('servo', (self.P,))),
                ('servo_target', _row0('target', (self.P,))),
                ('joint_target', _row0('yaw', (self.n_yaw,)) if self.n_yaw > 0 else None),
            )
            if arr is not None
        }
        if self._settled_single:
            self._batch.set_state(
                mask=None,
                broadcast_single=True,
                poses=self._settled_single.get('poses'),
                vels=self._settled_single.get('vels'),
                servo_pos=self._settled_single.get('servo_pos'),
                servo_target=self._settled_single.get('servo_target'),
                joint_target=self._settled_single.get('joint_target'),
            )

    def sync_env_params(self, mask: torch.Tensor | None = None) -> None:
        """Push per-env domain randomization, terrain, pipe, and wall configs into Rust batch."""
        mask_np = (
            mask.detach().cpu().numpy().astype(bool).reshape(self.batch)
            if mask is not None
            else None
        )
        if mask_np is not None and not np.any(mask_np):
            return
        yaw_params = torch.stack(
            (self.yaw_kp, self.yaw_kd, self.yaw_torque_limit, self.yaw_speed_limit), dim=-1
        )
        servo_params = torch.stack((self.servo_torque_limit, self.servo_speed_limit), dim=-1)
        self._batch.set_env_params(
            mask=mask_np,
            wheel_mu=self.wheel_mu.detach().cpu().numpy(),
            mass_scale=self.mass_scale.detach().cpu().numpy(),
            plate_masses=self.plate_masses.detach().cpu().numpy(),
            rayleigh_beta=self.rayleigh_beta_env.detach().cpu().numpy(),
            env_terrain=self.env_terrain.detach().cpu().numpy(),
            env_dynamics=self.env_dynamics.detach().cpu().numpy(),
            ground_geom=self.ground_geom.detach().cpu().numpy(),
            pipe_cfg=self.pipe_cfg.detach().cpu().numpy(),
            wall_cfg=self.wall_cfg.detach().cpu().numpy(),
            yaw_params=yaw_params.detach().cpu().numpy(),
            servo_params=servo_params.detach().cpu().numpy(),
            use_kelvin_floor=self._use_kelvin_floor,
        )

    def push_state(self, mask: torch.Tensor | None = None) -> None:
        """Push external velocity impulses or pose edits from `self.x`/`self.v` into Rust."""
        mask_np = (
            mask.detach().cpu().numpy().astype(bool).reshape(self.batch)
            if mask is not None
            else None
        )
        if mask_np is not None and not np.any(mask_np):
            return
        self._batch.set_state(
            mask=mask_np,
            poses=self.x.detach().cpu().numpy(),
            vels=self.v.detach().cpu().numpy(),
        )

    def reset_mask(self, mask: torch.Tensor) -> None:
        mask_np = mask.detach().cpu().numpy().astype(bool).reshape(self.batch)
        if not np.any(mask_np):
            return
        self._batch.reset_mask(mask_np)
        if self._settled_single is not None:
            self._batch.set_state(
                mask=mask_np,
                broadcast_single=True,
                poses=self._settled_single.get('poses'),
                vels=self._settled_single.get('vels'),
                servo_pos=self._settled_single.get('servo_pos'),
                servo_target=self._settled_single.get('servo_target'),
                joint_target=self._settled_single.get('joint_target'),
            )
            m_t = mask.to(device=self.device, dtype=torch.bool).reshape(self.batch)
            self.yaw.copy_(torch.where(m_t[:, None], 0.0, self.yaw))
        self._sync_from_rust()

    def _sync_telemetry_only(
        self, poses_np: np.ndarray, vels_np: np.ndarray, fail_np: np.ndarray
    ) -> None:
        tel = self._batch.get_telemetry()
        extra = self._batch.get_extra_telemetry()
        self.x.copy_(torch.as_tensor(poses_np, device=self.device, dtype=self.dtype))
        self.v.copy_(torch.as_tensor(vels_np, device=self.device, dtype=self.dtype))
        self.servo.copy_(torch.as_tensor(tel['servo'], device=self.device, dtype=self.dtype))
        self.tension.copy_(torch.as_tensor(tel['tension'], device=self.device, dtype=self.dtype))
        self.support.copy_(torch.as_tensor(tel['support'], device=self.device, dtype=self.dtype))
        self.spin.copy_(torch.as_tensor(tel['spin'], device=self.device, dtype=self.dtype))
        self.last_slip.copy_(torch.as_tensor(tel['slip'], device=self.device, dtype=self.dtype))
        self.last_yaw_torque.copy_(
            torch.as_tensor(tel['yaw_torque'], device=self.device, dtype=self.dtype)
        )
        sw_seg = torch.as_tensor(tel['strip_wall'], device=self.device, dtype=self.dtype)
        smz_seg = torch.as_tensor(tel['strip_minz'], device=self.device, dtype=self.dtype)
        self.last_strip_wall_force.copy_(sw_seg.repeat_interleave(8, dim=-1) / 8.0)
        self.last_strip_min_z.copy_(smz_seg.repeat_interleave(8, dim=-1))

        self.yaw_angles.copy_(
            torch.as_tensor(extra['yaw_angles'], device=self.device, dtype=self.dtype)
        )
        self.ratchet_play.copy_(
            torch.as_tensor(extra['ratchet_play'], device=self.device, dtype=self.dtype).reshape(
                self.batch, self.P, 2
            )
        )
        self.angle.copy_(
            torch.as_tensor(extra['wheel_angle'], device=self.device, dtype=self.dtype).reshape(
                self.batch, self.P, 2
            )
        )
        self.soil_sinkage.copy_(
            torch.as_tensor(extra['soil_sinkage'], device=self.device, dtype=self.dtype).reshape(
                self.batch, self.P, 2
            )
        )
        self.memory.copy_(
            torch.as_tensor(extra['memory'], device=self.device, dtype=self.dtype).reshape(
                self.batch, self.P, 2, 3
            )
        )
        self.last_wall_force.copy_(
            torch.as_tensor(extra['plate_wall_force'], device=self.device, dtype=self.dtype)
        )
        self.last_strip_ground_force.copy_(
            torch.as_tensor(extra['strip_ground_force'], device=self.device, dtype=self.dtype)
        )
        self.last_yaw_torque_cap.copy_(
            torch.as_tensor(extra['yaw_torque_cap'], device=self.device, dtype=self.dtype)
        )
        self.failed.fill_(
            bool(np.any(fail_np)) or (not bool(torch.isfinite(self.x).all().item()))
        )

    def _sync_from_rust(self) -> None:
        poses_np, vels_np, fail_np = self._batch.step(dt=self.dt, substeps=0)
        self._sync_telemetry_only(poses_np, vels_np, fail_np)

    @torch.no_grad()
    def advance_steps(self, steps: int = 1) -> None:
        n_steps = int(steps)
        if n_steps <= 0:
            return
        act = (
            torch.cat((self.target, self.yaw), dim=-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
        poses_np, vels_np, fail_np = self._batch.step(dt=self.dt, substeps=n_steps, actions=act)
        self._sync_telemetry_only(poses_np, vels_np, fail_np)

    @torch.no_grad()
    def physics(self) -> None:
        self.advance_steps(1)

    def close(self) -> None:
        if getattr(self, '_batch', None) is not None:
            self._batch.close()
            self._batch = None
        if getattr(self, '_template', None) is not None:
            self._template.close()
            self._template = None

    def __del__(self) -> None:
        self.close()
