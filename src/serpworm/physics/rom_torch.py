"""Pure-PyTorch GPU-native 10-plate Reduced-Order Model (ROM) physics engine (`RomTorchCore`).

Runs natively on CUDA GPUs (e.g. RTX 5060 / 4090 / 5090) AND CPUs with **zero `nvcc` dependency**,
supporting both `torch.float32` and `torch.float64` precision and full CUDA Graph capture:
  - Replaces 600 internal spring-steel beam DOFs with exact Schur-condensed SPD `K0_std` +
    31-parameter Z2-symmetric cubic/quartic nonlinear potential `dU_nl(u)` (`SteelStripROM`)
  - Batched `[B, 5, 12, 12]` SPD Cholesky solves (`torch.linalg.cholesky_ex` + `torch.cholesky_solve`)
    with optional intra-graph frozen-tangent reuse (`tangent_interval`)
  - Full Option-1 metal needle-roller clutch ARPC wheels, Hunt-Crossley + Bekker soft soil,
    eccentric-crank Capstan stick-slip tendons, yaw stiction, and analytic 3-point strip-bow
    contact against uneven terrain and all 8 curved pipe geometries (`pipe_geometry.py`)
  - Drop-in `GPUCore`-compatible tensor API for `AutonomousPhaseEnv` & `UnifiedSerpWormEnv`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import torch

from serpworm.paths import INPUTS_DIR
from serpworm.physics.gpu_core import (
    _CONTACT_MODEL_IDS,
    conj,
    cross,
    matrix,
    mul,
    norm,
    rotate,
    unit,
)
from serpworm.physics.pipe_geometry import (
    capture_warmup_scope,
    eval_pipe_contact_torch,
    make_off_pipe,
)
from serpworm.physics.steel_rom import (
    RomBundleSpec,
    SteelStripROM,
    build_serpworm_bundle_spec,
    fit_steel_strip_rom,
    strip_kinematics_torch,
)
from serpworm.physics.topology import build_topology
from serpworm.physics.wheel_stiction import arpc_normal_and_rut, arpc_tangential_contact
from serpworm.physics.wheel_stiction import contact as implicit_wheel_contact

__all__ = ['RomTorchCore', 'eval_1strip_nl_grad_torch', 'load_steel_rom_from_rust_json']


def _adapt_rom_strip_count(rom: SteelStripROM, target_k: int) -> SteelStripROM:
    """Adapt an 8-strip calibrated `SteelStripROM` to an arbitrary strip count `target_k >= 1`."""
    k_tgt = max(1, int(target_k))
    k_src = int(rom.t_p0.shape[0])
    if k_tgt == k_src:
        return rom
    p0_ref = rom.t_p0[0]
    p1_ref = rom.t_p1[0]
    q_ref = rom.q_sr[0]
    rad = float(math.hypot(float(p0_ref[1]), float(p0_ref[2])))
    phi0 = math.atan2(float(p0_ref[2]), float(p0_ref[1]))
    thetas = [phi0 + 2.0 * math.pi * k / k_tgt for k in range(k_tgt)]
    t_p0 = torch.tensor(
        [[float(p0_ref[0]), rad * math.cos(th), rad * math.sin(th)] for th in thetas],
        dtype=rom.t_p0.dtype,
    )
    t_p1 = torch.tensor(
        [[float(p1_ref[0]), rad * math.cos(th), rad * math.sin(th)] for th in thetas],
        dtype=rom.t_p1.dtype,
    )
    q_sr_list = []
    for th in thetas:
        d_ang = 0.5 * (th - phi0)
        dq = torch.tensor([[math.sin(d_ang), 0.0, 0.0, math.cos(d_ang)]], dtype=rom.q_sr.dtype)
        q_sr_list.append(mul(dq, q_ref[None])[0])
    return SteelStripROM(
        K0_std=rom.K0_std.clone(),
        K0_u=rom.K0_u.clone(),
        coef_nl=rom.coef_nl.clone(),
        bow_coef=rom.bow_coef.clone(),
        bow_q_coef=rom.bow_q_coef.clone(),
        t_p0=t_p0,
        t_p1=t_p1,
        q_sr=torch.stack(q_sr_list, dim=0),
        L_rest=float(rom.L_rest),
        lumped_plate_mass_kg=float(rom.lumped_plate_mass_kg) * (k_tgt / max(1, k_src)),
        fit_stats=dict(rom.fit_stats),
    )


def _bow_point_surface_force_and_k(
    vel: torch.Tensor,
    pen: torch.Tensor,
    normal: torch.Tensor,
    k_w: float,
    c_w: float,
    mu_w: float,
    dt: float,
    implicit: bool,
    cached_comp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate 3D surface contact matching `accumulate_surface_contact_3d_f`."""
    vn = (vel * normal).sum(-1)
    raw_fn = k_w * pen - c_w * vn
    hit = (pen > 0.0) & (raw_fn > 0.0)
    fn = torch.where(hit, raw_fn, torch.zeros_like(raw_fn))
    vt = vel - vn[..., None] * normal
    vt_mag = torch.linalg.vector_norm(vt, dim=-1)
    v_reg = 0.015
    th = torch.tanh(vt_mag / v_reg)
    inv_vt = torch.where(vt_mag > 1e-12, th / vt_mag.clamp_min(1e-12), torch.full_like(vt_mag, 1.0 / v_reg))
    f_acc = fn[..., None] * normal - (mu_w * fn * inv_vt)[..., None] * vt
    k_acc = torch.zeros(vel.shape[:-1] + (3, 3), device=vel.device, dtype=vel.dtype)
    if implicit:
        c_n_eff = torch.where(hit, torch.full_like(fn, c_w), torch.zeros_like(fn))
        c_t_eff = torch.where(hit, (mu_w * fn / v_reg) * (1.0 - th * th).clamp_min(0.0), torch.zeros_like(fn))
        f_acc = f_acc + (c_n_eff * vn)[..., None] * normal + c_t_eff[..., None] * vt
        wn = dt * c_n_eff + (dt * dt) * torch.where(hit, torch.full_like(fn, k_w), torch.zeros_like(fn))
        wt = dt * c_t_eff
        nn = normal[..., :, None] * normal[..., None, :]
        eye3 = torch.eye(3, device=vel.device, dtype=vel.dtype)
        k_acc = wn[..., None, None] * nn + wt[..., None, None] * (eye3 - nn)
    elif cached_comp:
        f_acc = f_acc - (dt * torch.where(hit, torch.full_like(fn, k_w), torch.zeros_like(fn)) * vn)[..., None] * normal
    return f_acc, k_acc, fn


def load_steel_rom_from_rust_json(rom_json: str) -> SteelStripROM:
    """Convert a JSON-exported pure-Rust `fg_solver::SteelStripRom` into a PyTorch `SteelStripROM`."""
    raw = json.loads(rom_json)
    return SteelStripROM(
        K0_std=torch.tensor(raw['k0_std'], dtype=torch.float64),
        K0_u=torch.tensor(raw['k0_u'], dtype=torch.float64),
        coef_nl=torch.tensor(raw['coef_nl'], dtype=torch.float64),
        bow_coef=torch.tensor(raw['bow_coef'], dtype=torch.float64),
        bow_q_coef=torch.tensor(raw['bow_q_coef'], dtype=torch.float64),
        t_p0=torch.tensor(raw['t_p0'], dtype=torch.float64),
        t_p1=torch.tensor(raw['t_p1'], dtype=torch.float64),
        q_sr=torch.tensor(raw['q_sr'], dtype=torch.float64),
        L_rest=float(raw['l_rest']),
        lumped_plate_mass_kg=float(raw['lumped_plate_mass_kg']),
        fit_stats=dict(raw.get('fit_stats', {})),
    )


def eval_1strip_nl_grad_torch(
    xa: torch.Tensor,
    yr: torch.Tensor,
    zl: torch.Tensor,
    tx: torch.Tensor,
    by: torch.Tensor,
    bz: torch.Tensor,
    c: torch.Tensor,
) -> torch.Tensor:
    """Fast vectorized analytical gradient [..., 6] of the 31-term nonlinear strip potential."""
    xa2 = xa * xa
    xa3 = xa2 * xa
    yr2 = yr * yr
    yr3 = yr2 * yr
    bz2 = bz * bz
    bz3 = bz2 * bz

    # Degree 3 in-plane (0..9) + Degree 4 in-plane (10..24) + Out-of-plane * xa (25..30)
    g0 = (
        c[4] * bz2 + c[5] * (yr * bz) + c[6] * yr2
        + c[7] * (2.0 * xa * bz) + c[8] * (2.0 * xa * yr) + c[9] * (3.0 * xa2)
        + c[15] * bz3 + c[16] * (yr * bz2) + c[17] * (yr2 * bz) + c[18] * yr3
        + c[19] * (2.0 * xa * bz2) + c[20] * (2.0 * xa * yr * bz) + c[21] * (2.0 * xa * yr2)
        + c[22] * (3.0 * xa2 * bz) + c[23] * (3.0 * xa2 * yr) + c[24] * (4.0 * xa3)
        + c[25] * (0.5 * zl * zl) + c[26] * (zl * tx) + c[27] * (zl * by)
        + c[28] * (0.5 * tx * tx) + c[29] * (tx * by) + c[30] * (0.5 * by * by)
    )
    g1 = (
        c[1] * bz2 + c[2] * (2.0 * yr * bz) + c[3] * (3.0 * yr2)
        + c[5] * (xa * bz) + c[6] * (2.0 * xa * yr) + c[8] * xa2
        + c[11] * bz3 + c[12] * (2.0 * yr * bz2) + c[13] * (3.0 * yr2 * bz) + c[14] * (4.0 * yr3)
        + c[16] * (xa * bz2) + c[17] * (2.0 * xa * yr * bz) + c[18] * (3.0 * xa * yr2)
        + c[20] * (xa2 * bz) + c[21] * (2.0 * xa2 * yr) + c[23] * xa3
    )
    g2 = (c[25] * zl + c[26] * tx + c[27] * by) * xa
    g3 = (c[26] * zl + c[28] * tx + c[29] * by) * xa
    g4 = (c[27] * zl + c[29] * tx + c[30] * by) * xa
    g5 = (
        c[0] * (3.0 * bz2) + c[1] * (2.0 * yr * bz) + c[2] * yr2
        + c[4] * (2.0 * xa * bz) + c[5] * (xa * yr) + c[7] * xa2
        + c[10] * (4.0 * bz3) + c[11] * (3.0 * yr * bz2) + c[12] * (2.0 * yr2 * bz) + c[13] * yr3
        + c[15] * (3.0 * xa * bz2) + c[16] * (2.0 * xa * yr * bz) + c[17] * (xa * yr2)
        + c[19] * (2.0 * xa2 * bz) + c[20] * (xa2 * yr) + c[22] * xa3
    )
    return torch.stack((g0, g1, g2, g3, g4, g5), dim=-1)


def _expq(phi: torch.Tensor) -> torch.Tensor:
    half = 0.5 * phi
    th2 = (half * half).sum(dim=-1, keepdim=True)
    th = torch.sqrt(th2.clamp_min(1e-24))
    sinc = torch.where(th2 < 1e-8, 1.0 - th2 / 6.0 + (th2 * th2) / 120.0, torch.sin(th) / th)
    return torch.cat((half * sinc, torch.cos(th)), dim=-1)


def _skew_batch(r: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(r[..., 0])
    rx, ry, rz = r[..., 0], r[..., 1], r[..., 2]
    row0 = torch.stack((z, -rz, ry), dim=-1)
    row1 = torch.stack((rz, z, -rx), dim=-1)
    row2 = torch.stack((-ry, rx, z), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


class RomTorchCore:
    """Zero-`nvcc` PyTorch GPU/CPU Reduced-Order Model core mirroring `GPUCore` API."""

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
        bundle_spec: RomBundleSpec | None = None,
    ):
        if int(count) < 1 and bundle_spec is None:
            raise ValueError('RomTorchCore requires count >= 1 or a RomBundleSpec')
        if batch < 1 or not (0.0 < dt <= 0.002):
            raise ValueError('Invalid batch size or time step')
        dev = torch.device(device if (str(device) != 'cuda' or torch.cuda.is_available()) else 'cpu')
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = dev
        self.dtype = dtype
        self.plate_solver = 'rom_torch'
        self.tangent_interval = max(1, int(tangent_interval))
        self.ground_contact = bool(ground_contact)
        self.hardware = hardware
        self._init_count = int(count)
        self._init_bundle_spec = bundle_spec
        self._init_rom = rom
        self._init_hardware = hardware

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
            self.strip_node_contact = bool(getattr(hardware, 'strip_node_contact', False))
        else:
            wmu, ykp, ykd, ytlim = 0.8, 2.0, 0.03, 0.5
            yslim = -1.0 if yaw_motor_speed is None else float(yaw_motor_speed)
            stlim, sslim, self.stop_gap = 0.5, 2.0, 0.075
            self.tendon_crank_mode = False
            self.horn_radius, self.guide_dist, self.tendon_slack = 0.0235, 0.035, 0.0
            self.tendon_stiffness, self.tendon_damping, self.tendon_y_m = 2000.0, 0.5, 0.0285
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
            self.strip_node_contact = False

        self.contact_model_id = _CONTACT_MODEL_IDS[self.contact_model]
        self.yaw_motor_speed = None if yslim <= 0 else yslim

        data_dir = Path(inputs_dir) if inputs_dir is not None else INPUTS_DIR
        self.parameters = json.loads((data_dir / 'parameters.json').read_text(encoding='utf-8'))
        custom_topo = False
        if hardware is not None:
            for attr, key in (
                ('strip_width_m', 'strip_width_m'),
                ('strip_thickness_m', 'strip_thickness_m'),
                ('stress_free_bow_m', 'stress_free_bow_m'),
            ):
                val = getattr(hardware, attr, None)
                if val is not None:
                    self.parameters[key] = float(val)
                    custom_topo = True
        base_rom = self._init_rom if self._init_rom is not None else fit_steel_strip_rom(hardware=self._init_hardware, device=dev, inputs_dir=data_dir)
        bundle_spec = self._init_bundle_spec
        if bundle_spec is None:
            bundle_spec = build_serpworm_bundle_spec(
                count=self._init_count,
                n_strips=int(base_rom.n_strips),
                plate_masses_kg=self._plate_masses_cfg,
            )
        self.bundle_spec = bundle_spec
        self.rom = _adapt_rom_strip_count(base_rom, bundle_spec.n_strips)
        self.P = int(bundle_spec.n_bodies)
        self.D = self.P
        self.S = int(bundle_spec.n_segments)
        self.J = int(bundle_spec.n_yaw_joints)
        self.K = int(self.rom.n_strips)
        self.E = 1
        self.count = max(1, self._init_count) if self.S <= 0 else self.S
        self.wheels_per_body = max(0, int(bundle_spec.wheels_per_body))
        self.wheel_radius = float(bundle_spec.wheel_radius_m)

        seg_p0_list = [int(a) for a, _ in bundle_spec.segment_pairs]
        seg_p1_list = [int(b) for _, b in bundle_spec.segment_pairs]
        self._seg_p0 = torch.tensor(seg_p0_list, device=dev, dtype=torch.long)
        self._seg_p1 = torch.tensor(seg_p1_list, device=dev, dtype=torch.long)
        self._yaw_pa = torch.tensor([int(a) for a, _ in bundle_spec.yaw_pairs], device=dev, dtype=torch.long)
        self._yaw_pb = torch.tensor([int(b) for _, b in bundle_spec.yaw_pairs], device=dev, dtype=torch.long)
        self._disjoint_segments = (
            (self.S > 0)
            and (self.P == 2 * self.S)
            and (seg_p0_list == list(range(0, self.P, 2)))
            and (seg_p1_list == list(range(1, self.P, 2)))
        )
        self._can_tendons = bool(bundle_spec.has_tendons) and self.S > 0 and self._disjoint_segments

        npz_path = data_dir / f'topology_{self.count}.npz'
        if (not custom_topo) and npz_path.is_file():
            raw = dict(np.load(npz_path))
        else:
            raw = build_topology(count=self.count, elements_per_strip=16, parameters=self.parameters)

        # Per-env dynamics & terrain buffers
        self.wheel_mu = torch.full((self.batch, 1, 1), wmu, device=dev, dtype=dtype)
        self.mass_scale = torch.ones((self.batch,), device=dev, dtype=dtype)
        self.yaw_kp = torch.full((self.batch,), ykp, device=dev, dtype=dtype)
        self.yaw_kd = torch.full((self.batch,), ykd, device=dev, dtype=dtype)
        self.yaw_torque_limit = torch.full((self.batch,), ytlim, device=dev, dtype=dtype)
        self.yaw_speed_limit = torch.full((self.batch,), yslim, device=dev, dtype=dtype)
        self.servo_torque_limit = torch.full((self.batch,), stlim, device=dev, dtype=dtype)
        self.servo_speed_limit = torch.full((self.batch,), sslim, device=dev, dtype=dtype)

        self.env_terrain = torch.empty((self.batch, 5), device=dev, dtype=dtype)
        self.env_terrain[:, 0] = self.wheel_rolling
        self.env_terrain[:, 1] = self.ground_hc_k
        self.env_terrain[:, 2] = self.ground_soil_unload_ratio
        self.env_terrain[:, 3] = self.ground_rut_lat_k
        self.env_terrain[:, 4] = self.wheel_mu_lat_ratio

        self.env_dynamics = torch.empty((self.batch, 8), device=dev, dtype=dtype)
        self.env_dynamics[:, 0] = self.ratchet_backlash
        self.env_dynamics[:, 1] = self.wheel_static_mu_ratio
        self.env_dynamics[:, 2] = self.wheel_patch_radius
        self.env_dynamics[:, 3] = self.tendon_capstan_mu_theta
        self.env_dynamics[:, 4] = self.tendon_slack
        self.env_dynamics[:, 5] = self.yaw_static_friction
        self.env_dynamics[:, 6] = self.servo_deadband
        self.env_dynamics[:, 7] = self.wheel_clutch_drag_nm

        if self.bundle_spec.body_masses_kg is not None and len(self.bundle_spec.body_masses_kg) >= self.P:
            pm_base = torch.tensor(self.bundle_spec.body_masses_kg[: self.P], device=dev, dtype=dtype)
        elif self._plate_masses_cfg is not None and len(self._plate_masses_cfg) >= self.P:
            pm_base = torch.tensor(self._plate_masses_cfg[: self.P], device=dev, dtype=dtype)
        else:
            pm_base = torch.full((self.P,), 0.28, device=dev, dtype=dtype)
        lumped_add = torch.zeros((self.P,), device=dev, dtype=dtype)
        if self.S > 0:
            one_lump = torch.full((self.S,), float(self.rom.lumped_plate_mass_kg), device=dev, dtype=dtype)
            lumped_add.index_add_(0, self._seg_p0, one_lump)
            lumped_add.index_add_(0, self._seg_p1, one_lump)
        self.plate_masses_base = (pm_base + lumped_add).contiguous()
        self.plate_masses = self.plate_masses_base[None, :].expand(self.batch, -1).clone().contiguous()
        self.rayleigh_beta_env = torch.full((self.batch,), self.rayleigh_beta, device=dev, dtype=dtype)

        self.ground_geom = torch.zeros((self.batch, 5), device=dev, dtype=dtype)
        self.wall_cfg = torch.zeros((self.batch, 5), device=dev, dtype=dtype)
        self.wall_cfg[:, 1] = 1e6
        self.wall_cfg[:, 2] = 1e6
        self.wall_cfg[:, 3] = -1e6
        self.pipe_cfg = torch.tensor(make_off_pipe(), device=dev, dtype=dtype)[None, :].repeat(self.batch, 1).contiguous()

        # Static ROM constants on target device
        self._K0_std = self.rom.K0_std.to(device=dev, dtype=dtype).contiguous()
        self._K0_u = self.rom.K0_u.to(device=dev, dtype=dtype).contiguous()
        self._coef_nl = self.rom.coef_nl.to(device=dev, dtype=dtype).contiguous()
        self._bow_coef = self.rom.bow_coef.to(device=dev, dtype=dtype).contiguous()
        self._bow_q_coef = self.rom.bow_q_coef.to(device=dev, dtype=dtype).contiguous()
        self._t_p0 = self.rom.t_p0.to(device=dev, dtype=dtype).contiguous()
        self._t_p1 = self.rom.t_p1.to(device=dev, dtype=dtype).contiguous()
        self._q_sr = self.rom.q_sr.to(device=dev, dtype=dtype).contiguous()
        self._L_rest = float(self.rom.L_rest)

        wheel_mounts = torch.as_tensor(raw['wheel_mounts'], device=dev, dtype=dtype)
        if self.wheels_per_body == 2 and wheel_mounts.shape[1] >= 2:
            self.mounts = wheel_mounts[torch.arange(self.P, device=dev) % 2, :2].contiguous()
        elif self.wheels_per_body == 0:
            self.mounts = torch.zeros((self.P, 0, 3), device=dev, dtype=dtype)
        else:
            ys = torch.linspace(-0.03, 0.03, self.wheels_per_body, device=dev, dtype=dtype)
            m_one = torch.stack((torch.zeros_like(ys), ys, torch.full_like(ys, -0.015)), dim=-1)
            self.mounts = m_one[None, :, :].expand(self.P, -1, -1).clone().contiguous()
        self.anchors = torch.as_tensor(raw['anchors'], device=dev, dtype=dtype).contiguous()
        self.guides = torch.as_tensor(raw['guides'], device=dev, dtype=dtype).contiguous()
        if abs(self.tendon_y_m - 0.0285) > 1e-9:
            yt = self.tendon_y_m
            y_vec = torch.tensor([yt, yt, -yt, -yt], device=dev, dtype=dtype)
            self.anchors = self.anchors.clone()
            self.guides = self.guides.clone()
            self.anchors[:, 1] = y_vec
            self.guides[:, 1] = y_vec
        self.connector_arm = torch.tensor(self.bundle_spec.connector_arm_m, device=dev, dtype=dtype)
        self.plate_inertia_diag = torch.tensor(self.bundle_spec.body_inertia_diag, device=dev, dtype=dtype)

        # Dynamic state buffers for arbitrary body/segment/strip counts
        raw_rest = torch.as_tensor(raw['rest'], device=dev, dtype=dtype)
        if self.P <= raw_rest.shape[0] and self._disjoint_segments:
            rest_plates = raw_rest[: self.P]
        else:
            rest_plates = torch.zeros((self.P, 7), device=dev, dtype=dtype)
            rest_plates[:, 6] = 1.0
            if raw_rest.shape[0] >= 2:
                rest_plates[:, 2] = raw_rest[0, 2]
            step_x = abs(float(raw_rest[0, 0] - raw_rest[1, 0])) if raw_rest.shape[0] >= 2 else (self._L_rest + 0.02)
            for p_idx in range(self.P):
                rest_plates[p_idx, 0] = -step_x * p_idx
        self.x = rest_plates[None].repeat(self.batch, 1, 1).contiguous()
        self.rest = self.x.clone()
        self.v = torch.zeros((self.batch, self.P, 6), device=dev, dtype=dtype)
        self.servo = torch.zeros((self.batch, self.P), device=dev, dtype=dtype)
        self.target = self.servo.clone()
        self.yaw = torch.zeros((self.batch, self.J), device=dev, dtype=dtype)
        self.spin = torch.zeros((self.batch, self.P, self.wheels_per_body), device=dev, dtype=dtype)
        self.angle = self.spin.clone()
        self.memory = torch.zeros((self.batch, self.P, self.wheels_per_body, 3), device=dev, dtype=dtype)
        self.ratchet_play = torch.zeros((self.batch, self.P, self.wheels_per_body), device=dev, dtype=dtype)
        self.soil_sinkage = torch.zeros((self.batch, self.P, self.wheels_per_body), device=dev, dtype=dtype)
        self.tension = torch.zeros((self.batch, self.S, 4), device=dev, dtype=dtype)
        self.support = self.spin.clone()
        self.last_slip = torch.zeros((self.batch, self.P, self.wheels_per_body, 2), device=dev, dtype=dtype)
        self.last_yaw_torque = torch.zeros((self.batch, self.J), device=dev, dtype=dtype)
        self.last_yaw_torque_cap = torch.full((self.batch, self.J), ytlim, device=dev, dtype=dtype)
        self.last_wall_force = torch.zeros((self.batch, self.P), device=dev, dtype=dtype)
        self.last_strip_wall_force = torch.zeros((self.batch, self.S * self.K), device=dev, dtype=dtype)
        self.last_strip_min_z = torch.full((self.batch, self.S * self.K), 1.0, device=dev, dtype=dtype)
        self.failed = torch.zeros((), device=dev, dtype=torch.bool)

        self._eye3 = torch.eye(3, device=dev, dtype=dtype)
        self._w0_b = torch.tensor([0.75, 0.50, 0.25], device=dev, dtype=dtype).view(1, 1, 1, 3, 1)
        self._w1_b = 1.0 - self._w0_b
        self._kg_b = torch.tensor([1000.0, 1600.0, 1000.0], device=dev, dtype=dtype).view(1, 1, 1, 3)
        self._cg_b = torch.tensor([3.5, 6.0, 3.5], device=dev, dtype=dtype).view(1, 1, 1, 3)
        if self._disjoint_segments:
            self._cached_lu = torch.zeros((self.batch * self.S, 12, 12), device=dev, dtype=dtype)
            self._cached_piv = torch.zeros((self.batch * self.S, 12), device=dev, dtype=torch.int32)
        else:
            self._cached_lu = torch.zeros((self.batch, 6 * self.P, 6 * self.P), device=dev, dtype=dtype)
            self._cached_piv = torch.zeros((self.batch, 6 * self.P), device=dev, dtype=torch.int32)
        self._last_wact = torch.zeros((self.batch, self.P, self.wheels_per_body), device=dev, dtype=torch.bool)
        self._last_wlock = torch.zeros((self.batch, self.P, self.wheels_per_body), device=dev, dtype=torch.bool)
        self._last_wslide = torch.zeros((self.batch, self.P, self.wheels_per_body), device=dev, dtype=torch.bool)
        self._last_pwall = torch.zeros((self.batch, self.P), device=dev, dtype=torch.bool)
        self._last_bow = torch.zeros((self.batch, self.S, self.K), device=dev, dtype=torch.bool)
        self._cache_valid = False
        self._graph = None
        self._graph_steps = 0
        self.graph_steps = 0
        self._capturing = False
        self._capture_has_pipe = False

    def tensor(self, x, dtype=None) -> torch.Tensor:
        return torch.as_tensor(x, device=self.device, dtype=dtype or self.dtype)

    def ground_height_and_normal(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    def _substep(self, rebuild_tangent: bool) -> None:
        h = self.dt
        B = self.batch
        x = self.x
        v = self.v
        q = x[..., 3:]
        R = matrix(q)
        f = torch.zeros_like(v)  # [B, 10, 6]

        # --- 1. Eccentric-crank / legacy-wrap Capstan Tendons ---
        if self._can_tendons:
            radius = self.horn_radius
            guide = self.guide_dist
            chord = torch.sqrt(guide ** 2 + radius ** 2 - 2.0 * guide * radius * torch.cos(self.servo)).clamp_min(1e-9)
            if self.tendon_crank_mode:
                lever = (radius * guide * torch.sin(self.servo).abs() / chord).clamp_max(radius)
            else:
                alpha = math.acos(min(1.0, radius / max(guide, 1e-9)))
                lever = torch.where(self.servo <= alpha, radius * guide * torch.sin(self.servo).abs() / chord, radius)
            cap_mt = self.env_dynamics[:, 3:4].clamp(0.0, 0.6)
            sv_db = self.env_dynamics[:, 6:7].clamp_min(0.0)
            load = self.tension.reshape(B, self.P, 2).sum(-1) * lever * torch.exp(cap_mt)
            s_max = self.servo_speed_limit[:, None] * h
            raw_err = self.target - self.servo
            eff_err = torch.sign(raw_err) * (raw_err.abs() - sv_db).clamp_min(0.0)
            inc = eff_err.clamp(-s_max, s_max)
            inc = inc * torch.where(inc > 0.0, (1.0 - load / self.servo_torque_limit[:, None].clamp_min(1e-9)).clamp(0.0, 1.0), 1.0)
            sv_vel = inc / h
            self.servo.add_(inc)

            chord2 = torch.sqrt(guide ** 2 + radius ** 2 - 2.0 * guide * radius * torch.cos(self.servo)).clamp_min(1e-9)
            if self.tendon_crank_mode:
                takeup = chord2 - (guide - radius)
            else:
                alpha = math.acos(min(1.0, radius / max(guide, 1e-9)))
                takeup = torch.where(
                    self.servo <= alpha,
                    chord2,
                    math.sqrt(max(guide ** 2 - radius ** 2, 0.0)) + radius * (self.servo - alpha),
                ) - (guide - radius)

            ar = rotate(q[:, self._seg_p0, None, :].expand(-1, -1, 4, -1), self.anchors.expand(B, self.S, -1, -1))
            br = rotate(q[:, self._seg_p1, None, :].expand(-1, -1, 4, -1), self.guides.expand(B, self.S, -1, -1))
            delta = x[:, self._seg_p1, None, :3] + br - x[:, self._seg_p0, None, :3] - ar
            length = norm(delta)
            direction = delta / length.clamp_min(1e-12)
            va = v[:, self._seg_p0, None, :3] + cross(v[:, self._seg_p0, None, 3:].expand_as(ar), ar)
            vb = v[:, self._seg_p1, None, :3] + cross(v[:, self._seg_p1, None, 3:].expand_as(br), br)
            env_slack = self.env_dynamics[:, 4:5, None]
            rest_len = (0.101 + env_slack) - takeup.reshape(B, self.S, 2).repeat_interleave(2, -1)
            ext = length[..., 0] - rest_len
            spd = ((vb - va) * direction).sum(-1)
            cap_mt_t = cap_mt[:, :, None]
            c_eff = self.tendon_damping + 12.0 * cap_mt_t
            ten_raw = torch.where(ext >= 0.0, (self.tendon_stiffness * ext + c_eff * spd).clamp_min(0.0), 0.0)
            sv_vel_t = sv_vel.reshape(B, self.S, 2).repeat_interleave(2, -1)
            pull_frac = torch.tanh(sv_vel_t.clamp_min(0.0) / 0.35)
            self.tension.copy_(ten_raw * torch.exp(-cap_mt_t * pull_frac))
            t_frc = self.tension[..., None] * direction
            f.index_add_(1, self._seg_p0, torch.cat((t_frc.sum(-2), cross(ar, t_frc).sum(-2)), dim=-1))
            f.index_add_(1, self._seg_p1, torch.cat((-t_frc.sum(-2), -cross(br, t_frc).sum(-2)), dim=-1))

        # --- 2. Axial Stop-Gaps + Inter-Segment Yaw Revolute Connectors ---
        if self.S > 0:
            sep_s = x[:, self._seg_p1, :3] - x[:, self._seg_p0, :3]
            axis_s = -R[:, self._seg_p0, :, 0]
            gap = (sep_s * axis_s).sum(-1)
            push = 50000.0 * (self.stop_gap - gap).clamp_min(0.0)[..., None] * axis_s
            f[:, :, :3].index_add_(1, self._seg_p1, push)
            f[:, :, :3].index_add_(1, self._seg_p0, -push)
            f[:, :, 3:].index_add_(1, self._seg_p0, -cross(sep_s, push))

        if self.J > 0:
            a_sl = self._yaw_pa
            b_sl = self._yaw_pb
            arm_y = rotate(q[:, a_sl], self.connector_arm.expand(B, self.J, -1))
            sep_y = x[:, b_sl, :3] - x[:, a_sl, :3]
            err_y = sep_y - arm_y
            relv_y = v[:, b_sl, :3] - v[:, a_sl, :3] - cross(v[:, a_sl, 3:], sep_y)
            frc_y = -10000.0 * err_y - 10.0 * relv_y
            f[:, :, :3].index_add_(1, b_sl, frc_y)
            f[:, :, :3].index_add_(1, a_sl, -frc_y)
            f[:, :, 3:].index_add_(1, a_sl, -cross(sep_y, frc_y))

            rel_R = R[:, a_sl].transpose(-1, -2) @ R[:, b_sl]
            yaw_cur = torch.atan2(rel_R[..., 1, 0], rel_R[..., 0, 0])
            axis_y = R[:, a_sl, :, 2]
            omega_y = v[:, b_sl, 3:] - v[:, a_sl, 3:]
            rate_y = (omega_y * axis_y).sum(-1, keepdim=True)
            kp = self.yaw_kp[:, None, None]
            kd = self.yaw_kd[:, None, None]
            tlim = self.yaw_torque_limit[:, None, None]
            slim = self.yaw_speed_limit[:, None, None]
            yaw_sf = self.env_dynamics[:, 5:6, None].clamp_min(0.0)
            raw_yt = kp * (self.yaw - yaw_cur)[..., None] - kd * rate_y
            yt = (torch.sign(raw_yt) * (raw_yt.abs() - yaw_sf).clamp_min(0.0)).clamp(-tlim, tlim)
            cap_y = torch.where(
                slim > 0.0,
                tlim * torch.where(yt * rate_y > 0.0, (1.0 - rate_y.abs() / slim.clamp_min(1e-9)).clamp(0.0, 1.0), 1.0),
                tlim,
            )
            yt = torch.maximum(torch.minimum(yt, cap_y), -cap_y)
            self.last_yaw_torque_cap.copy_(cap_y[..., 0])
            self.last_yaw_torque.copy_(yt[..., 0])
            tq_y = yt * axis_y + 20.0 * cross(R[:, b_sl, :, 2], axis_y) - 0.1 * (omega_y - axis_y * rate_y)
            f[:, :, 3:].index_add_(1, b_sl, tq_y)
            f[:, :, 3:].index_add_(1, a_sl, -tq_y)

        # --- 3. ARPC + Option-1 Metal Needle-Roller Clutch Wheels ---
        plate_Kc = torch.zeros((B, self.P, 6, 6), device=self.device, dtype=self.dtype)
        wrad = self.wheel_radius
        w_act_cur = None
        w_lock_cur = None
        w_slide_cur = None
        w_fcomp_cached = None
        if self.wheels_per_body > 0:
            axle = R[..., 1]
            up0 = torch.zeros_like(axle)
            up0[..., 2] = 1.0
            rim = -wrad * unit(up0 - axle * axle[..., 2:])
            offset = rotate(
                q[..., None, :].expand(-1, -1, self.wheels_per_body, -1),
                self.mounts.expand(B, -1, -1, -1),
            )
            arm_w = offset + rim[..., None, :]
            vel_w = v[..., None, :3] + cross(v[..., None, 3:].expand_as(offset), arm_w)
            cpos = x[..., None, :3] + arm_w
            z_g, up_g = self.ground_height_and_normal(cpos[..., :2])
            pen = (z_g - cpos[..., 2]) * up_g[..., 2]
            axle_w = axle[:, :, None, :].expand_as(up_g)
            fwd = unit(cross(up_g, axle_w))
            lat = cross(up_g, fwd)
            vn = (vel_w * up_g).sum(-1)
            basis = torch.stack((fwd, lat), dim=-2)
            tv = torch.einsum('bpskc,bpsc->bpsk', basis, vel_w)
            orig_mem = torch.einsum('bpskc,bpsc->bpsk', basis, self.memory)
            w_inertia = 0.5 * self.wheel_mass_kg * (wrad ** 2)
            w_roll = self.env_terrain[:, 0:1, None]
            hc_k = self.env_terrain[:, 1:2, None]
            unload_r = self.env_terrain[:, 2:3, None]
            rut_lat_k = self.env_terrain[:, 3:4, None]
            mu_lat_r = self.env_terrain[:, 4:5, None]

            if self.contact_model_id == 0 and not self.implicit_contact:
                active = (pen > 0.0) & self.ground_contact
                normal = torch.where(active, (self.ground_kn * pen - self.ground_cn * vn).clamp_min(0.0), 0.0)
                tang, omega, mem, reaction, slip = implicit_wheel_contact(
                    tv, self.spin, orig_mem, normal, h, mu=self.wheel_mu, rolling=w_roll, wheel_mass=self.wheel_mass_kg,
                    radius=wrad,
                )
                self.last_slip.copy_(slip)
                self.memory.copy_(torch.where(active[..., None], torch.einsum('bpsk,bpskc->bpsc', mem, basis), 0.0))
                self.spin.copy_(torch.where(active, omega, self.spin * max(0.0, 1.0 - h * 2e-6 / w_inertia)))
                self.angle.add_(h * self.spin)
                self.support.copy_(normal)
                wf = torch.einsum('bpsk,bpskc->bpsc', tang, basis) + normal[..., None] * up_g
                wf = torch.where(active[..., None], wf, 0.0)
                rt = cross(rim[..., None, :].expand_as(wf), wf)
                wtq = cross(offset, wf) + rt - axle[..., None, :] * (rt * axle[..., None, :]).sum(-1, keepdim=True) + torch.where(active, reaction, 0.0)[..., None] * axle[..., None, :]
                f[:, :, :3] += wf.sum(-2)
                f[:, :, 3:] += wtq.sum(-2)
            else:
                zeros = torch.zeros_like(pen)
                if self.contact_model_id == 0:
                    raw_n = self.ground_kn * pen - self.ground_cn * vn
                    active = (pen > 0.0) & (raw_n > 0.0) & self.ground_contact
                    normal = torch.where(active, raw_n, zeros)
                    kn_tan = torch.where(active, torch.full_like(pen, self.ground_kn), zeros)
                    cn_tan = torch.where(active, torch.full_like(pen, self.ground_cn), zeros)
                    new_rut = zeros
                else:
                    if self.ground_contact:
                        v_horiz = torch.hypot(tv[..., 0], tv[..., 1])
                        normal, new_rut, kn_tan, cn_tan = arpc_normal_and_rut(
                            pen, vn, v_horiz, self.soil_sinkage, h,
                            hc_k, self.ground_hc_alpha, self.ground_soil_exp,
                            unload_r, self.ground_rut_relax_m,
                        )
                    else:
                        normal = new_rut = kn_tan = cn_tan = zeros
                    active = normal > 0.0
                self.soil_sinkage.copy_(new_rut)
                wz_p = v[..., None, 5].expand_as(normal)
                env_bl = self.env_dynamics[:, 0:1, None]
                env_smr = self.env_dynamics[:, 1:2, None]
                env_pr = self.env_dynamics[:, 2:3, None]
                env_t0 = self.env_dynamics[:, 7:8, None].clamp_min(0.0)
                inv_dt_I = w_inertia / h
                has_bl_air = env_bl > 0.0
                om_min_air = torch.where(has_bl_air, -self.ratchet_play / h, zeros)
                free_spin_pre = self.spin.clone()

                tang, omega, mem, new_play, reaction, slip, tau_z, ct_f, ct_l, c_piv = arpc_tangential_contact(
                    tv, self.spin, orig_mem, self.ratchet_play, normal, new_rut, wz_p, h,
                    radius=wrad, mu_fwd=self.wheel_mu, mu_lat=self.wheel_mu * mu_lat_r, rolling=w_roll,
                    backlash_rad=env_bl, patch_radius=env_pr, pivot_mu=self.wheel_pivot_mu,
                    rut_lat_k=rut_lat_k, static_mu_ratio=env_smr, wheel_mass=self.wheel_mass_kg,
                    clutch_drag_nm=env_t0,
                )
                self.last_slip.copy_(slip)
                self.memory.copy_(torch.where(active[..., None], torch.einsum('bpsk,bpskc->bpsc', mem, basis), 0.0))
                denom_sat_air = inv_dt_I + 2e-6
                spin_air_leg = self.spin * max(0.0, 1.0 - h * 2e-6 / w_inertia)
                n_air = inv_dt_I * self.spin
                spin_air_t0 = torch.maximum(
                    torch.sign(n_air) * (n_air.abs() - env_t0).clamp_min(0.0) / denom_sat_air,
                    om_min_air,
                )
                has_t0 = env_t0 > 0.0
                spin_air = torch.where(has_t0, spin_air_t0, spin_air_leg)
                play_air_t0 = torch.where(
                    has_bl_air,
                    torch.minimum((self.ratchet_play + spin_air * h).clamp_min(0.0), env_bl),
                    zeros,
                )
                play_air = torch.where(has_t0, play_air_t0, self.ratchet_play)
                self.spin.copy_(torch.where(active, omega, spin_air))
                self.angle.add_(h * self.spin)
                self.ratchet_play.copy_(torch.where(active, new_play, play_air))
                self.support.copy_(normal)
                wf = torch.einsum('bpsk,bpskc->bpsc', tang, basis) + normal[..., None] * up_g
                wf = torch.where(active[..., None], wf, 0.0)
                rt = cross(rim[..., None, :].expand_as(wf), wf)
                wtq = cross(offset, wf) + rt - axle[..., None, :] * (rt * axle[..., None, :]).sum(-1, keepdim=True) + torch.where(active, reaction, 0.0)[..., None] * axle[..., None, :]
                wtq[..., 2] += torch.where(active, tau_z, 0.0)
                f[:, :, :3] += wf.sum(-2)
                f[:, :, 3:] += wtq.sum(-2)

                if self.implicit_contact:
                    limit_w = w_roll * normal * wrad + env_t0
                    n_ds_w = inv_dt_I * free_spin_pre - wrad * tang[..., 0]
                    free_r = (n_ds_w.abs() > limit_w) & (omega > om_min_air)
                    w_act_cur = active
                    w_lock_cur = active & (~free_r)
                    w_slide_cur = active & ((mem - (orig_mem + h * slip)).abs().amax(-1) > 1e-7)

                    c0 = torch.where(active, ct_f, zeros)
                    c1 = torch.where(active, ct_l, zeros)
                    c2 = torch.where(active, cn_tan, zeros)
                    cp = torch.where(active, c_piv, zeros)
                    k2 = torch.where(active, kn_tan, zeros)
                    j0 = torch.cat((fwd, cross(arm_w, fwd)), dim=-1)
                    j1 = torch.cat((lat, cross(arm_w, lat)), dim=-1)
                    j2 = torch.cat((up_g, cross(arm_w, up_g)), dim=-1)
                    f_comp = (
                        (c0 * tv[..., 0])[..., None] * j0
                        + (c1 * tv[..., 1])[..., None] * j1
                        + (c2 * vn)[..., None] * j2
                    ).sum(-2)
                    f_comp[..., 5] += (cp * wz_p).sum(-1)
                    w_fcomp_cached = (-(h * (k2 * vn))[..., None] * j2).sum(-2)
                    w_kc_mat = (
                        (h * c0)[..., None, None] * (j0[..., :, None] * j0[..., None, :])
                        + (h * c1)[..., None, None] * (j1[..., :, None] * j1[..., None, :])
                        + (h * c2 + (h * h) * k2)[..., None, None] * (j2[..., :, None] * j2[..., None, :])
                    ).sum(-3)

        # --- 4. Plate Shell Pipe / Corridor Wall Contact (zero-lag mode evaluation) ---
        use_gpipe = (self.pipe_cfg[:, 0] > 0.5) & (self.pipe_cfg[:, 10] > 0.0)
        has_gpipe = self._capture_has_pipe if self._capturing else bool(use_gpipe.any())
        fn_gp = torch.zeros((B, self.P), device=self.device, dtype=self.dtype)
        f_gp_raw = torch.zeros((B, self.P, 3), device=self.device, dtype=self.dtype)
        f_gp_imp = torch.zeros((B, self.P, 3), device=self.device, dtype=self.dtype)
        f_gp_cached = torch.zeros((B, self.P, 3), device=self.device, dtype=self.dtype)
        k_gp_mat = torch.zeros((B, self.P, 3, 3), device=self.device, dtype=self.dtype)
        if has_gpipe:
            f_gp_raw, _, fn_gp = eval_pipe_contact_torch(
                x[:, :, :3], v[:, :, :3], self.pipe_cfg,
                node_radius=0.074, dt=h, implicit_contact=False, k_scale=1.0, c_wall=18.0,
            )
            if self.implicit_contact:
                f_gp_imp, k_gp_mat, _ = eval_pipe_contact_torch(
                    x[:, :, :3], v[:, :, :3], self.pipe_cfg,
                    node_radius=0.074, dt=h, implicit_contact=True, k_scale=1.0, c_wall=18.0,
                )
                f_gp_cached, _, _ = eval_pipe_contact_torch(
                    x[:, :, :3], v[:, :, :3], self.pipe_cfg,
                    node_radius=0.074, dt=h, implicit_contact=False, k_scale=1.0, c_wall=18.0,
                    cached_stiffness_comp=True,
                )
            else:
                f_gp_imp = f_gp_raw
                f_gp_cached = f_gp_raw

        wc = self.wall_cfg
        use_cor = (~use_gpipe) & (wc[:, 4] > 0.0) & (wc[:, 1] < 10.0)
        has_cor = True if self._capturing else bool(use_cor.any())
        fn_cor = torch.zeros((B, self.P), device=self.device, dtype=self.dtype)
        f_cor_raw = torch.zeros((B, self.P, 3), device=self.device, dtype=self.dtype)
        f_cor_imp = torch.zeros((B, self.P, 3), device=self.device, dtype=self.dtype)
        f_cor_cached = torch.zeros((B, self.P, 3), device=self.device, dtype=self.dtype)
        k_cor_mat = torch.zeros((B, self.P, 3, 3), device=self.device, dtype=self.dtype)
        if has_cor:
            y_c = wc[:, 0:1]
            y_al = wc[:, 1:2]
            x_en = wc[:, 2:3]
            x_ex = wc[:, 3:4]
            k_w = wc[:, 4:5]
            px_w = x[:, :, 0]
            lat_s = x[:, :, 1] - y_c
            in_fun = (px_w <= x_en + 0.08) & (px_w > x_en)
            in_cor = (px_w <= x_en) & (px_w >= x_ex)
            u_fun = ((x_en + 0.08 - px_w) / 0.08).clamp(0.0, 1.0)
            y_lim = torch.where(in_fun, y_al + 0.055 * (1.0 - u_fun), y_al)
            pen_w = (lat_s.abs() - y_lim).clamp_min(0.0)
            act_w = use_cor[:, None] & (in_fun | in_cor) & (pen_w > 0.0)
            sgn_w = torch.where(lat_s >= 0.0, 1.0, -1.0)
            vx_w = v[:, :, 0]
            vy_w = v[:, :, 1]
            fn_cor = torch.where(act_w, (k_w * pen_w + 18.0 * (vy_w * sgn_w)).clamp_min(0.0), 0.0)
            hit_w = fn_cor > 0.0
            th_vx = torch.tanh(vx_w / 0.015)
            f_cor_raw[..., 0] = -0.35 * fn_cor * th_vx
            f_cor_raw[..., 1] = -sgn_w * fn_cor
            f_cor_imp = f_cor_raw.clone()
            f_cor_cached = f_cor_raw.clone()
            if self.implicit_contact:
                ct_wx = torch.where(hit_w, (0.35 * fn_cor / 0.015) * (1.0 - th_vx * th_vx).clamp_min(0.0), 0.0)
                f_cor_imp[..., 0] += ct_wx * vx_w
                f_cor_imp[..., 1] += torch.where(hit_w, 18.0 * vy_w, 0.0)
                f_cor_cached[..., 1] -= torch.where(hit_w, (h * k_w) * vy_w, 0.0)
                k_cor_mat[..., 0, 0] = h * ct_wx
                k_cor_mat[..., 1, 1] = torch.where(hit_w, h * 18.0 + (h * h) * k_w, 0.0)

        fn_wall_tot = torch.where(use_gpipe[:, None], fn_gp, fn_cor)
        self.last_wall_force.copy_(fn_wall_tot)
        pwall_cur = fn_wall_tot > 0.0

        # --- 5. Universal K-Strip 6-DOF Nonlinear ROM + Analytic 3-Point Bow Contact ---
        has_bow_k = False
        K_bow_mid = None
        r0_mid_b = None
        r1_mid_b = None
        bow_mid_hit = None
        has_bow_eval = self.strip_node_contact or has_gpipe
        if self.S > 0:
            p0 = x[:, self._seg_p0, :3]  # [B, S, 3]
            q0 = x[:, self._seg_p0, 3:]  # [B, S, 4]
            p1 = x[:, self._seg_p1, :3]  # [B, S, 3]
            q1 = x[:, self._seg_p1, 3:]  # [B, S, 4]
            v0 = v[:, self._seg_p0]      # [B, S, 6]
            v1 = v[:, self._seg_p1]      # [B, S, 6]

            ut, ur, Rmid, Pmid = strip_kinematics_torch(p0, q0, p1, q1, self._t_p0, self._t_p1, self._q_sr, self._L_rest)
            u6 = torch.cat((ut, ur), dim=-1)  # [B, S, K, 6]
            xa_c = u6[..., 0].clamp(-0.015, 0.055)
            yr_c = u6[..., 1].clamp(-0.025, 0.025)
            zl_c = u6[..., 2].clamp(-0.025, 0.025)
            tx_c = u6[..., 3].clamp(-0.55, 0.55)
            by_c = u6[..., 4].clamp(-0.55, 0.55)
            bz_c = u6[..., 5].clamp(-0.55, 0.55)

            g_nl = eval_1strip_nl_grad_torch(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, self._coef_nl)
            y_loc = torch.einsum('ij,bskj->bski', self._K0_u, u6) + g_nl
            f_loc = torch.stack((y_loc[..., 0], -y_loc[..., 1], -y_loc[..., 2]), dim=-1)
            m_loc = -y_loc[..., 3:]
            Fw = torch.einsum('bskij,bskj->bski', Rmid, f_loc)
            Mw = torch.einsum('bskij,bskj->bski', Rmid, m_loc)

            r0 = Pmid - p0[:, :, None, :]  # [B, S, K, 3]
            r1 = Pmid - p1[:, :, None, :]  # [B, S, K, 3]
            rhs0 = torch.cat((-h * Fw, -h * (Mw + cross(r0, Fw))), dim=-1).sum(dim=2)  # [B, S, 6]
            rhs1 = torch.cat((h * Fw, h * (Mw + cross(r1, Fw))), dim=-1).sum(dim=2)    # [B, S, 6]

            if has_bow_eval:
                xa2 = xa_c * xa_c
                xa3 = xa2 * xa_c
                bz2 = bz_c * bz_c
                bc = self._bow_coef
                bqc = self._bow_q_coef
                bow_y_mid = bc[0] + bc[1] * xa_c + bc[2] * xa2 + bc[3] * xa3 + bc[4] * yr_c + bc[5] * bz2
                qx = bqc[0] + bqc[1] * xa_c + bqc[2] * xa2 + bqc[3] * bz2
                qy_avg = bqc[4] + bqc[5] * xa_c + bqc[6] * xa2 + bqc[7] * xa3 + bqc[8] * yr_c + bqc[9] * bz2
                qy_diff = bqc[10] * yr_c + bqc[11] * bz_c + bqc[12] * (xa_c * yr_c) + bqc[13] * (xa_c * bz_c)

                ex_m = Rmid[..., :, 0]
                ey_m = Rmid[..., :, 1]
                p_q0 = Pmid + (-qx)[..., None] * ex_m + (qy_avg - qy_diff)[..., None] * ey_m
                p_mid_b = Pmid + bow_y_mid[..., None] * ey_m
                p_q1 = Pmid + qx[..., None] * ex_m + (qy_avg + qy_diff)[..., None] * ey_m
                pts_b = torch.stack((p_q0, p_mid_b, p_q1), dim=3)  # [B, S, K, 3, 3]
                w0_b = self._w0_b
                w1_b = self._w1_b

                r0_b = pts_b - p0[:, :, None, None, :]
                r1_b = pts_b - p1[:, :, None, None, :]
                r0_mid_b = r0_b[:, :, :, 1]
                r1_mid_b = r1_b[:, :, :, 1]
                v0_b = v0[:, :, None, None, :3] + cross(v0[:, :, None, None, 3:].expand_as(r0_b), r0_b)
                v1_b = v1[:, :, None, None, :3] + cross(v1[:, :, None, None, 3:].expand_as(r1_b), r1_b)
                v_b = w0_b * v0_b + w1_b * v1_b  # [B, S, K, 3, 3]

                z_gb, up_gb = self.ground_height_and_normal(pts_b[..., :2])
                clr_b = (pts_b[..., 2] - z_gb) * up_gb[..., 2]  # [B, S, K, 3]
                self.last_strip_min_z.copy_(clr_b.amin(dim=-1).reshape(B, self.S * self.K))

                bow_mid_hit = torch.zeros((B, self.S, self.K), device=self.device, dtype=torch.bool)
                if self.ground_contact:
                    vn_mid_g = (v_b[:, :, :, 1] * up_gb[:, :, :, 1]).sum(-1)
                    pen_mid_g = 0.002 - clr_b[:, :, :, 1]
                    raw_mid_g = 1600.0 * pen_mid_g - 6.0 * vn_mid_g
                    sg_on = use_gpipe if not self.strip_node_contact else torch.ones((B,), device=self.device, dtype=torch.bool)
                    bow_mid_hit = bow_mid_hit | (sg_on[:, None, None] & (pen_mid_g > 0.0) & (raw_mid_g > 0.0))
                if has_gpipe:
                    _, _, fn_pb_mid_hit = eval_pipe_contact_torch(
                        pts_b[:, :, :, 1].reshape(B, self.S * self.K, 3),
                        v_b[:, :, :, 1].reshape(B, self.S * self.K, 3),
                        self.pipe_cfg,
                        node_radius=0.002, dt=h, implicit_contact=False, k_scale=0.34, c_wall=6.8,
                    )
                    bow_mid_hit = bow_mid_hit | (use_gpipe[:, None, None] & (fn_pb_mid_hit.reshape(B, self.S, self.K) > 0.0))

        # Event-triggered cache invalidation in eager mode (zero D2H sync during CUDA graph capture!)
        do_rebuild = bool(rebuild_tangent) or (not self._cache_valid)
        if (not do_rebuild) and (not self._capturing):
            if self.implicit_contact and w_act_cur is not None and (
                (not torch.equal(w_act_cur, self._last_wact))
                or (not torch.equal(w_lock_cur, self._last_wlock))
                or (not torch.equal(w_slide_cur, self._last_wslide))
            ):
                do_rebuild = True
            if (not do_rebuild) and self.implicit_contact and (not torch.equal(pwall_cur, self._last_pwall)):
                do_rebuild = True
            if (not do_rebuild) and (self.S > 0):
                b_cur = bow_mid_hit if (has_bow_eval and bow_mid_hit is not None) else torch.zeros_like(self._last_bow)
                if not torch.equal(b_cur, self._last_bow):
                    do_rebuild = True

        imp_c = self.implicit_contact and do_rebuild
        if self.wheels_per_body > 0 and self.implicit_contact and (self.contact_model_id != 0 or self.implicit_contact):
            if imp_c:
                f.add_(f_comp)
                plate_Kc.add_(w_kc_mat)
                plate_Kc[..., 5, 5] += (h * cp).sum(-1)
            elif w_fcomp_cached is not None:
                f.add_(w_fcomp_cached)

        if has_gpipe:
            f_gp_sel = f_gp_imp if imp_c else (f_gp_cached if self.implicit_contact else f_gp_raw)
            f[:, :, :3] += torch.where(use_gpipe[:, None, None], f_gp_sel, 0.0)
            if imp_c:
                plate_Kc[:, :, :3, :3] += torch.where(use_gpipe[:, None, None, None], k_gp_mat, 0.0)
        if has_cor:
            f_cor_sel = f_cor_imp if imp_c else (f_cor_cached if self.implicit_contact else f_cor_raw)
            f[:, :, :3] += f_cor_sel
            if imp_c:
                plate_Kc[:, :, :3, :3] += k_cor_mat

        if (not self._capturing) and do_rebuild:
            if w_act_cur is not None:
                self._last_wact.copy_(w_act_cur)
                self._last_wlock.copy_(w_lock_cur)
                self._last_wslide.copy_(w_slide_cur)
            self._last_pwall.copy_(pwall_cur)
            if self.S > 0:
                if has_bow_eval and bow_mid_hit is not None:
                    self._last_bow.copy_(bow_mid_hit)
                else:
                    self._last_bow.zero_()

        if self.S > 0:
            if has_bow_eval:
                f_bp = torch.zeros_like(pts_b)
                fn_pipe_b = torch.zeros((B, self.S, self.K, 3), device=self.device, dtype=self.dtype)
                K_bow_mid = torch.zeros((B, self.S, self.K, 3, 3), device=self.device, dtype=self.dtype)
                if self.ground_contact:
                    sg_mask = use_gpipe[:, None, None] if not self.strip_node_contact else torch.ones((B, 1, 1), device=self.device, dtype=torch.bool)
                    f_g_mid, k_g_mid, _ = _bow_point_surface_force_and_k(
                        v_b[:, :, :, 1],
                        0.002 - clr_b[:, :, :, 1],
                        up_gb[:, :, :, 1],
                        1600.0, 6.0, 0.35, h,
                        implicit=do_rebuild,
                        cached_comp=(not do_rebuild),
                    )
                    f_bp[:, :, :, 1] += torch.where(sg_mask[..., None], f_g_mid, 0.0)
                    K_bow_mid += torch.where(sg_mask[..., None, None], k_g_mid, 0.0)
                    f_g_q, _, _ = _bow_point_surface_force_and_k(
                        v_b[:, :, :, ::2],
                        0.002 - clr_b[:, :, :, ::2],
                        up_gb[:, :, :, ::2],
                        1000.0, 3.5, 0.35, h,
                        implicit=False,
                        cached_comp=False,
                    )
                    f_bp[:, :, :, ::2] += torch.where(sg_mask[:, :, :, None, None], f_g_q, 0.0)

                if has_gpipe:
                    n_sk = self.S * self.K
                    f_pb_m, k_pb_m, fn_pb_m = eval_pipe_contact_torch(
                        pts_b[:, :, :, 1].reshape(B, n_sk, 3),
                        v_b[:, :, :, 1].reshape(B, n_sk, 3),
                        self.pipe_cfg,
                        node_radius=0.002, dt=h,
                        implicit_contact=do_rebuild,
                        k_scale=0.34, c_wall=6.8,
                        cached_stiffness_comp=(not do_rebuild),
                    )
                    f_bp[:, :, :, 1] += torch.where(use_gpipe[:, None, None], f_pb_m, 0.0).reshape(B, self.S, self.K, 3)
                    K_bow_mid += torch.where(use_gpipe[:, None, None, None], k_pb_m, 0.0).reshape(B, self.S, self.K, 3, 3)
                    fn_pipe_b[:, :, :, 1] = torch.where(use_gpipe[:, None], fn_pb_m, 0.0).reshape(B, self.S, self.K)

                    f_pb_q, _, fn_pb_q = eval_pipe_contact_torch(
                        pts_b[:, :, :, ::2].contiguous().reshape(B, 2 * n_sk, 3),
                        v_b[:, :, :, ::2].contiguous().reshape(B, 2 * n_sk, 3),
                        self.pipe_cfg,
                        node_radius=0.002, dt=h,
                        implicit_contact=False,
                        k_scale=0.22, c_wall=4.4,
                    )
                    f_bp[:, :, :, ::2] += torch.where(use_gpipe[:, None, None], f_pb_q, 0.0).reshape(B, self.S, self.K, 2, 3)
                    fn_pipe_b[:, :, :, ::2] = torch.where(use_gpipe[:, None], fn_pb_q, 0.0).reshape(B, self.S, self.K, 2)

                has_bow_k = True
                self.last_strip_wall_force.copy_(fn_pipe_b.sum(dim=-1).reshape(B, self.S * self.K))
                rhs0 = rhs0 + (w0_b * h * torch.cat((f_bp, cross(r0_b, f_bp)), dim=-1)).sum(dim=(2, 3))
                rhs1 = rhs1 + (w1_b * h * torch.cat((f_bp, cross(r1_b, f_bp)), dim=-1)).sum(dim=(2, 3))
            else:
                self.last_strip_wall_force.zero_()
                self.last_strip_min_z.fill_(1.0)
        else:
            self.last_strip_wall_force.zero_()
            self.last_strip_min_z.zero_()

        # --- 6. Assemble Disjoint 12x12 OR Coupled (6P x 6P) SPD System & Batched Solve ---
        beta_e = self.rayleigh_beta_env[:, None, None, None, None]  # [B, 1, 1, 1, 1]
        pm_eff = self.plate_masses * self.mass_scale[:, None]  # [B, P]
        p_scale = pm_eff / 0.28
        dm = torch.cat(
            (pm_eff[..., None].expand(-1, -1, 3), p_scale[..., None] * self.plate_inertia_diag[None, None, :]),
            dim=-1,
        )  # [B, P, 6]
        g_all = torch.zeros_like(dm)
        g_all[..., 2] = -9.81 * h

        if self._disjoint_segments:
            dm0 = dm[:, 0::2]
            dm1 = dm[:, 1::2]
            g0 = g_all[:, 0::2]
            g1 = g_all[:, 1::2]
            if do_rebuild:
                k_sc = h * (h + beta_e)
                K00 = self._K0_std[:3, :3]
                K01 = self._K0_std[:3, 3:]
                K11 = self._K0_std[3:, 3:]
                Rmid_T = Rmid.transpose(-1, -2)
                Kw00 = k_sc * (Rmid @ K00 @ Rmid_T)
                Kw01 = k_sc * (Rmid @ K01 @ Rmid_T)
                Kw11 = k_sc * (Rmid @ K11 @ Rmid_T)

                S_r0 = _skew_batch(r0)
                S_r1 = _skew_batch(r1)
                Kw = torch.cat(
                    (
                        torch.cat((Kw00, Kw01), dim=-1),
                        torch.cat((Kw01.transpose(-1, -2), Kw11), dim=-1),
                    ),
                    dim=-2,
                )
                I3 = self._eye3.expand_as(S_r0)
                Z3 = torch.zeros_like(S_r0)
                G0 = torch.cat((torch.cat((I3, -S_r0), dim=-1), torch.cat((Z3, I3), dim=-1)), dim=-2)
                G1 = torch.cat((torch.cat((I3, -S_r1), dim=-1), torch.cat((Z3, I3), dim=-1)), dim=-2)
                S00 = (G0.transpose(-1, -2) @ (Kw @ G0)).sum(dim=2)
                S01 = -(G0.transpose(-1, -2) @ (Kw @ G1)).sum(dim=2)
                S11 = (G1.transpose(-1, -2) @ (Kw @ G1)).sum(dim=2)

                if has_bow_k and K_bow_mid is not None:
                    Sb0 = _skew_batch(r0_mid_b)
                    Sb1 = _skew_batch(r1_mid_b)
                    I3b = self._eye3.expand_as(Sb0)
                    Gb0 = torch.cat((I3b, -Sb0), dim=-1)
                    Gb1 = torch.cat((I3b, -Sb1), dim=-1)
                    S00 = S00 + 0.25 * (Gb0.transpose(-1, -2) @ (K_bow_mid @ Gb0)).sum(dim=2)
                    S01 = S01 + 0.25 * (Gb0.transpose(-1, -2) @ (K_bow_mid @ Gb1)).sum(dim=2)
                    S11 = S11 + 0.25 * (Gb1.transpose(-1, -2) @ (K_bow_mid @ Gb1)).sum(dim=2)

                ray = 1.0 + self.rayleigh_alpha * h
                S00 = S00 + torch.diag_embed(ray * dm0) + plate_Kc[:, 0::2]
                S11 = S11 + torch.diag_embed(ray * dm1) + plate_Kc[:, 1::2]
                S12 = torch.cat(
                    (torch.cat((S00, S01), dim=-1), torch.cat((S01.transpose(-1, -2), S11), dim=-1)),
                    dim=-2,
                )
                S12 = 0.5 * (S12 + S12.transpose(-1, -2))

                rhs0_tot = rhs0 + h * f[:, 0::2] + dm0 * (v0 + g0)
                rhs1_tot = rhs1 + h * f[:, 1::2] + dm1 * (v1 + g1)
                rhs12 = torch.cat((rhs0_tot, rhs1_tot), dim=-1).reshape(B * self.S, 12, 1)

                lu, piv, info = torch.linalg.lu_factor_ex(S12.reshape(B * self.S, 12, 12))
                self._cached_lu.copy_(lu)
                self._cached_piv.copy_(piv)
                self._cache_valid = True
                sol = torch.linalg.lu_solve(lu, piv, rhs12).reshape(B, self.S, 12)
                v_next = torch.stack((sol[..., :6], sol[..., 6:]), dim=2).reshape(B, self.P, 6)
                self.v.copy_(v_next)
                self.failed.logical_or_((info != 0).any() | (~torch.isfinite(v_next).all()))
            else:
                damp_sc = -(h + self.rayleigh_beta_env[:, None, None, None])
                dv_lin = (v1[:, :, None, :3] + cross(v1[:, :, None, 3:].expand_as(r1), r1)) - (
                    v0[:, :, None, :3] + cross(v0[:, :, None, 3:].expand_as(r0), r0)
                )
                dv_ang = v1[:, :, None, 3:] - v0[:, :, None, 3:]
                Rmid_T = Rmid.transpose(-1, -2)
                dv_loc = torch.cat(
                    (
                        torch.einsum('bskij,bskj->bski', Rmid_T, dv_lin),
                        torch.einsum('bskij,bskj->bski', Rmid_T, dv_ang),
                    ),
                    dim=-1,
                )
                fd_loc = damp_sc * torch.einsum('ij,bskj->bski', self._K0_std, dv_loc)
                Fdw = torch.einsum('bskij,bskj->bski', Rmid, fd_loc[..., :3])
                Mdw = torch.einsum('bskij,bskj->bski', Rmid, fd_loc[..., 3:])
                rhs0 = rhs0 + torch.cat((-h * Fdw, -h * (Mdw + cross(r0, Fdw))), dim=-1).sum(dim=2)
                rhs1 = rhs1 + torch.cat((h * Fdw, h * (Mdw + cross(r1, Fdw))), dim=-1).sum(dim=2)

                ray_m = self.rayleigh_alpha * h
                rhs0_tot = rhs0 + h * f[:, 0::2] + dm0 * (g0 - ray_m * v0)
                rhs1_tot = rhs1 + h * f[:, 1::2] + dm1 * (g1 - ray_m * v1)
                rhs12 = torch.cat((rhs0_tot, rhs1_tot), dim=-1).reshape(B * self.S, 12, 1)
                dv_sol = torch.linalg.lu_solve(self._cached_lu, self._cached_piv, rhs12).reshape(B, self.S, 12)
                dv_all = torch.stack((dv_sol[..., :6], dv_sol[..., 6:]), dim=2).reshape(B, self.P, 6)
                v_next = self.v + dv_all
                ok_mask = torch.isfinite(v_next).all()
                self.failed.logical_or_(~ok_mask)
                self.v.copy_(torch.where(ok_mask, v_next, self.v))
        else:
            ray_m = self.rayleigh_alpha * h
            if do_rebuild:
                H_sys = torch.zeros((B, 6 * self.P, 6 * self.P), device=self.device, dtype=self.dtype)
                ray = 1.0 + ray_m
                for p_i in range(self.P):
                    sl = slice(6 * p_i, 6 * p_i + 6)
                    H_sys[:, sl, sl] = torch.diag_embed(ray * dm[:, p_i]) + plate_Kc[:, p_i]
                if self.S > 0:
                    k_sc = h * (h + beta_e)
                    K00 = self._K0_std[:3, :3]
                    K01 = self._K0_std[:3, 3:]
                    K11 = self._K0_std[3:, 3:]
                    Rmid_T = Rmid.transpose(-1, -2)
                    Kw00 = k_sc * (Rmid @ K00 @ Rmid_T)
                    Kw01 = k_sc * (Rmid @ K01 @ Rmid_T)
                    Kw11 = k_sc * (Rmid @ K11 @ Rmid_T)
                    Kw = torch.cat(
                        (
                            torch.cat((Kw00, Kw01), dim=-1),
                            torch.cat((Kw01.transpose(-1, -2), Kw11), dim=-1),
                        ),
                        dim=-2,
                    )
                    S_r0 = _skew_batch(r0)
                    S_r1 = _skew_batch(r1)
                    I3 = self._eye3.expand_as(S_r0)
                    Z3 = torch.zeros_like(S_r0)
                    G0 = torch.cat((torch.cat((I3, -S_r0), dim=-1), torch.cat((Z3, I3), dim=-1)), dim=-2)
                    G1 = torch.cat((torch.cat((I3, -S_r1), dim=-1), torch.cat((Z3, I3), dim=-1)), dim=-2)
                    S00 = (G0.transpose(-1, -2) @ (Kw @ G0)).sum(dim=2)
                    S01 = -(G0.transpose(-1, -2) @ (Kw @ G1)).sum(dim=2)
                    S11 = (G1.transpose(-1, -2) @ (Kw @ G1)).sum(dim=2)
                    if has_bow_k and K_bow_mid is not None:
                        Sb0 = _skew_batch(r0_mid_b)
                        Sb1 = _skew_batch(r1_mid_b)
                        I3b = self._eye3.expand_as(Sb0)
                        Gb0 = torch.cat((I3b, -Sb0), dim=-1)
                        Gb1 = torch.cat((I3b, -Sb1), dim=-1)
                        S00 = S00 + 0.25 * (Gb0.transpose(-1, -2) @ (K_bow_mid @ Gb0)).sum(dim=2)
                        S01 = S01 + 0.25 * (Gb0.transpose(-1, -2) @ (K_bow_mid @ Gb1)).sum(dim=2)
                        S11 = S11 + 0.25 * (Gb1.transpose(-1, -2) @ (K_bow_mid @ Gb1)).sum(dim=2)
                    for s_i, (a_i, b_i) in enumerate(self.bundle_spec.segment_pairs):
                        sa = slice(6 * a_i, 6 * a_i + 6)
                        sb = slice(6 * b_i, 6 * b_i + 6)
                        H_sys[:, sa, sa] += S00[:, s_i]
                        H_sys[:, sb, sb] += S11[:, s_i]
                        H_sys[:, sa, sb] += S01[:, s_i]
                        H_sys[:, sb, sa] += S01[:, s_i].transpose(-1, -2)
                H_sys = 0.5 * (H_sys + H_sys.transpose(-1, -2))
                rhs_p = h * f + dm * (v + g_all)
                if self.S > 0:
                    rhs_p.index_add_(1, self._seg_p0, rhs0)
                    rhs_p.index_add_(1, self._seg_p1, rhs1)
                lu, piv, info = torch.linalg.lu_factor_ex(H_sys)
                self._cached_lu.copy_(lu)
                self._cached_piv.copy_(piv)
                self._cache_valid = True
                v_next = torch.linalg.lu_solve(lu, piv, rhs_p.reshape(B, 6 * self.P, 1)).reshape(B, self.P, 6)
                self.v.copy_(v_next)
                self.failed.logical_or_((info != 0).any() | (~torch.isfinite(v_next).all()))
            else:
                rhs_p = h * f + dm * (g_all - ray_m * v)
                if self.S > 0:
                    damp_sc = -(h + self.rayleigh_beta_env[:, None, None, None])
                    dv_lin = (v1[:, :, None, :3] + cross(v1[:, :, None, 3:].expand_as(r1), r1)) - (
                        v0[:, :, None, :3] + cross(v0[:, :, None, 3:].expand_as(r0), r0)
                    )
                    dv_ang = v1[:, :, None, 3:] - v0[:, :, None, 3:]
                    Rmid_T = Rmid.transpose(-1, -2)
                    dv_loc = torch.cat(
                        (
                            torch.einsum('bskij,bskj->bski', Rmid_T, dv_lin),
                            torch.einsum('bskij,bskj->bski', Rmid_T, dv_ang),
                        ),
                        dim=-1,
                    )
                    fd_loc = damp_sc * torch.einsum('ij,bskj->bski', self._K0_std, dv_loc)
                    Fdw = torch.einsum('bskij,bskj->bski', Rmid, fd_loc[..., :3])
                    Mdw = torch.einsum('bskij,bskj->bski', Rmid, fd_loc[..., 3:])
                    rhs0 = rhs0 + torch.cat((-h * Fdw, -h * (Mdw + cross(r0, Fdw))), dim=-1).sum(dim=2)
                    rhs1 = rhs1 + torch.cat((h * Fdw, h * (Mdw + cross(r1, Fdw))), dim=-1).sum(dim=2)
                    rhs_p.index_add_(1, self._seg_p0, rhs0)
                    rhs_p.index_add_(1, self._seg_p1, rhs1)
                dv_all = torch.linalg.lu_solve(
                    self._cached_lu, self._cached_piv, rhs_p.reshape(B, 6 * self.P, 1)
                ).reshape(B, self.P, 6)
                v_next = self.v + dv_all
                ok_mask = torch.isfinite(v_next).all()
                self.failed.logical_or_(~ok_mask)
                self.v.copy_(torch.where(ok_mask, v_next, self.v))

        # --- 7. Exact Decoupled SE(3) Integration ---
        self.x[:, :, :3].add_(h * self.v[:, :, :3])
        self.x[:, :, 3:].copy_(unit(mul(_expq(h * self.v[:, :, 3:]), self.x[:, :, 3:])))

    def capture(self, steps: int = 1) -> None:
        """Capture `steps` physics substeps into a single reusable CUDA Graph (zero Python overhead)."""
        if self.device.type != 'cuda':
            return
        n_steps = int(steps)
        if n_steps <= 0:
            return
        # Save live state around warmup & capture
        snap = {
            k: getattr(self, k).clone()
            for k in (
                'x', 'v', 'servo', 'target', 'yaw', 'spin', 'angle', 'memory',
                'ratchet_play', 'soil_sinkage', 'tension', 'support', 'failed',
            )
        }
        self._capture_has_pipe = bool(((self.pipe_cfg[:, 0] > 0.5) & (self.pipe_cfg[:, 10] > 0.0)).any())
        self._capturing = True
        try:
            with capture_warmup_scope(True):
                # Warmup on side stream
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for step_i in range(n_steps):
                        self._substep(rebuild_tangent=(step_i % self.tangent_interval == 0))
                torch.cuda.current_stream(self.device).wait_stream(s)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for step_i in range(n_steps):
                        self._substep(rebuild_tangent=(step_i % self.tangent_interval == 0))
                self._graph = g
                self._graph_steps = n_steps
                self.graph_steps = n_steps
        finally:
            self._capturing = False
            for k, val in snap.items():
                getattr(self, k).copy_(val)

    @torch.no_grad()
    def advance_steps(self, steps: int = 1) -> None:
        n_steps = int(steps)
        if n_steps <= 0:
            return
        if self._graph is not None and self._graph_steps > 0 and n_steps % self._graph_steps == 0:
            # Ensure pipe branch matches captured graph; re-capture lazily if pipe state toggled
            has_pipe_now = bool(((self.pipe_cfg[:, 0] > 0.5) & (self.pipe_cfg[:, 10] > 0.0)).any())
            if has_pipe_now != self._capture_has_pipe:
                self.capture(self._graph_steps)
            for _ in range(n_steps // self._graph_steps):
                self._graph.replay()
            return
        for step_i in range(n_steps):
            self._substep(rebuild_tangent=(step_i % self.tangent_interval == 0))

    @torch.no_grad()
    def physics(self) -> None:
        self._substep(rebuild_tangent=True)
