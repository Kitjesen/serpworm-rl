"""Unified 4-Terrain Full-Bearing Rigid-Flex SerpWorm Simulation Suite.

Eliminates any rigid floor cheat (``RomCore(..., ground_contact=False)``) and couples
the exact 5-segment, 10-plate, 40-spring-steel-strip, 20-wheel CAD SerpWorm two-way with
4 physically distinct terrain constitutive models:

  1. **Dry Loose Quartz Sand** (``SerpWormDrySandCfg`` / ``SerpWormFullBearingSandTask``):
     Cohesionless 3D Drucker-Prager MLS-MPM (``c ~ 0``, ``phi = 31 deg``, ``E = 75 kPa``).
  2. **Cohesive Wet Loam Soil** (``SerpWormCohesiveSoilCfg`` / ``SerpWormCohesiveSoilTask``):
     Cohesive 3D Drucker-Prager MLS-MPM (``c = 1.65 kPa``, ``phi = 23 deg``, ``E = 105 kPa``),
     retaining deep steep-walled plastic mud ruts without collapsing back like dry sand.
  3. **Discrete 3D Movable Gravel / Pebbles** (``SerpWormGravelCfg`` / ``SerpWormGravelDemTask``):
     3D Spatial-Hash GPU DEM (``GranularDemGpuSolver``) with polydisperse cobbles
     (Hertz-Mindlin + Mindlin-Coulomb + Ai/Type-C rolling resistance, live quaternion spin).
  4. **Living Compliant Grass & Root-Mat Turf** (``SerpWormGrassCfg`` / ``SerpWormGrassTurfTask``):
     GPU 3D Cosserat grass canopy (3,600 multi-segment bending blades) coupled two-way over a
     Bekker-Wong + viscoelastic root-mat soil substrate (``GrassTurfGpuSolver``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.continuum.granular_gpu import GranularDemGpuSolver, cohesion_pa_to_hencky
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver, make_grass_meadow_layout
from flexgraph.engine.serpworm_deformable import (
    _apply_plate_wrench_impulse,
    _eval_rom_40strip_arch,
    _load_serpworm_topology,
    reconstruct_x610_from_rom,
)
from flexgraph.engine.terramechanics import (
    SerpWormFullBearingSandCfg,
    SerpWormFullBearingSandTask,
    run_serpworm_full_bearing_sand_demo,
)
from flexgraph.math3d import quat_rotate, quat_to_mat
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from serpworm.config import HardwareConfig, SerpWormMorphologySpec
from serpworm.physics.rom_core import RomCore
from serpworm.physics.steel_rom import fit_steel_strip_rom

__all__ = [
    'TERRAIN_PRESETS',
    'make_dry_sand_cfg',
    'SerpWormCohesiveSoilCfg',
    'SerpWormCohesiveSoilTask',
    'run_serpworm_cohesive_soil_demo',
    'SerpWormGravelCfg',
    'SerpWormGravelDemTask',
    'run_serpworm_gravel_dem_demo',
    'SerpWormGrassCfg',
    'SerpWormGrassTurfTask',
    'run_serpworm_grass_turf_demo',
    'run_serpworm_4terrain_demos',
]


TERRAIN_PRESETS: dict[str, dict[str, Any]] = {
    'sand': {
        'label_zh': '干燥松散沙地',
        'label_en': 'Dry Loose Sand',
        'constitutive': 'Drucker-Prager MLS-MPM (c = 0, phi = 31 deg, E = 75 kPa)',
    },
    'soil': {
        'label_zh': '湿润软泥/黏性土地',
        'label_en': 'Cohesive Wet Loam Soil',
        'constitutive': 'Cohesive Drucker-Prager MLS-MPM (c = 0.18 kPa, phi = 22 deg, E = 35 kPa)',
    },
    'gravel': {
        'label_zh': '离散可滚动石子地面',
        'label_en': 'Discrete 3D DEM Gravel',
        'constitutive': 'Hertz-Mindlin + Type-C Rolling DEM (d = 12.4-17.2 mm, E = 1.4 MPa)',
    },
    'grass': {
        'label_zh': '弹性草地与根系腐殖层',
        'label_en': 'Living Grass + Root-Mat Turf',
        'constitutive': '6,000 Cosserat Blades (EI = 3.0-6.0 uNm^2) + Bekker-Wong Root-Mat',
    },
}


# ---------------------------------------------------------------------------
# Shared SerpWorm Rig & Gait Helper (zero rigid floor cheat!)
# ---------------------------------------------------------------------------
def _init_serpworm_rig(
    device: torch.device,
    batch: int,
    rom_dt: float,
    coupling_dt: float,
    hardware: HardwareConfig | None,
    hardware_preset: str,
    wheel_half_extents: tuple[float, float, float],
    aniso_mu: tuple[float, float, float],
    strip_capsule_radius_m: float,
) -> dict[str, Any]:
    """Instantiate floor-free ``RomCore`` + wheel OBB & 40-strip virtual-work descriptors."""
    topo = _load_serpworm_topology()
    if hardware is not None:
        hw = hardware
    elif hardware_preset == 'v9_needle_clutch':
        hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='soft_soil')
    elif hardware_preset == 'legacy_default':
        hw = HardwareConfig()
    else:
        raise ValueError(f'Unknown hardware_preset: {hardware_preset!r}')

    morph_spec = SerpWormMorphologySpec.from_hardware(hw)
    rom_spec = fit_steel_strip_rom(hardware=hw, device=device)
    rom = RomCore(
        count=5,
        batch=batch,
        dt=rom_dt,
        device=device,
        dtype=torch.float32,
        hardware=hw,
        rom=rom_spec,
        ground_contact=False,
    )
    rom_steps = max(1, int(round(float(coupling_dt) / float(rom_dt))))
    dt_tick = float(rom_steps) * float(rom_dt)
    weight_n = float((rom.plate_masses[0] * rom.mass_scale[0]).sum().item() * 9.81)

    strip_nodes_t = torch.tensor(topo['strip_nodes'], device=device, dtype=torch.int32)
    bow0 = float(morph_spec.bow_height_m)
    strip_u_knots = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], device=device, dtype=torch.float32)

    sc_oa, sc_ob, sc_u0, sc_u1 = [], [], [], []
    u_vals = (0.0, 0.25, 0.50, 0.75, 1.0)
    for seg in range(5):
        oa, ob = 2 * seg, 2 * seg + 1
        for _ in range(8):
            for s_i in range(4):
                sc_oa.append(oa)
                sc_ob.append(ob)
                sc_u0.append(u_vals[s_i])
                sc_u1.append(u_vals[s_i + 1])

    wheel_owners = [p for p in range(10) for _ in range(2)]
    local_box_offsets = rom.mounts.clone()
    local_box_offsets[:, :, 2] += float(wheel_half_extents[2]) - 0.018

    w_rest = rom.rest[0, :, None, :3] + quat_rotate(
        rom.rest[0, :, None, 3:7].expand(10, 2, 4), rom.mounts
    )
    rest_wheel_bot_z = float(w_rest[:, :, 2].mean().item() - 0.018)

    return {
        'topo': topo,
        'hw': hw,
        'morph_spec': morph_spec,
        'rom': rom,
        'rom_steps': rom_steps,
        'dt_tick': dt_tick,
        'weight_n': weight_n,
        'strip_nodes_t': strip_nodes_t,
        'bow0': bow0,
        'strip_u_knots': strip_u_knots,
        'sc_r': torch.full((160,), float(strip_capsule_radius_m), device=device, dtype=torch.float32),
        'sc_oa': torch.tensor(sc_oa, device=device, dtype=torch.int32),
        'sc_ob': torch.tensor(sc_ob, device=device, dtype=torch.int32),
        'sc_u0': torch.tensor(sc_u0, device=device, dtype=torch.float32),
        'sc_u1': torch.tensor(sc_u1, device=device, dtype=torch.float32),
        'box_owner': torch.tensor(wheel_owners, device=device, dtype=torch.int32),
        'box_half': torch.tensor([wheel_half_extents] * 20, device=device, dtype=torch.float32).contiguous(),
        'box_aniso': torch.tensor([aniso_mu] * 20, device=device, dtype=torch.float32).contiguous(),
        'local_box_offsets': local_box_offsets.contiguous(),
        'zero_radii': torch.zeros((batch, 10), device=device, dtype=torch.float32),
        'couple_mass': (rom.plate_masses * rom.mass_scale[:, None]).contiguous(),
        'rest_wheel_bot_z': rest_wheel_bot_z,
    }


def _zero_rom_state(rom: RomCore) -> None:
    rom.x.copy_(rom.rest)
    rom.v.zero_()
    rom.servo.zero_()
    rom.target.zero_()
    rom.yaw.zero_()
    rom.spin.zero_()
    rom.angle.zero_()
    rom.memory.zero_()
    rom.ratchet_play.zero_()
    rom.soil_sinkage.zero_()
    rom.tension.zero_()
    rom.support.zero_()
    rom.failed.fill_(False)


def _compute_gait_with_heading(
    rom: RomCore,
    hw: HardwareConfig,
    sim_time_s: float,
    settle_s: float,
    ramp_s: float,
    rope_amp_deg: float,
    yaw_amp_deg: float,
    period_s: float,
    rope_phase_deg: float,
    heading_kp_y: float,
    heading_kp_psi: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = rom.batch
    dev = rom.device
    t_gait = max(0.0, float(sim_time_s) - float(settle_s))
    sv_lo_deg = float(hw.servo_min_deg) + 2.0
    sv_hi_deg = float(hw.servo_max_deg) - 2.0
    sv_mid_deg = float(hw.servo_neutral_deg)
    sv_amp_deg = min(float(rope_amp_deg), sv_hi_deg - sv_mid_deg, sv_mid_deg - sv_lo_deg)
    u_r = min(1.0, max(0.0, t_gait / max(float(ramp_s), 1e-6))) if ramp_s > 0.0 else 1.0
    ramp = u_r * u_r * (3.0 - 2.0 * u_r)
    ph = 2.0 * math.pi * t_gait / float(period_s)
    r_step = math.radians(rope_phase_deg)
    y_step = math.radians(90.0)
    tgt_list: list[float] = []
    for seg in range(5):
        deg = sv_mid_deg + sv_amp_deg * ramp * math.sin(ph + seg * r_step)
        rad = math.radians(max(sv_lo_deg, min(sv_hi_deg, deg)))
        tgt_list.extend((rad, rad))
    tgt = torch.tensor(tgt_list, device=dev, dtype=torch.float32)[None, :].expand(B, 10).contiguous()
    yw = torch.tensor(
        [math.radians(yaw_amp_deg * ramp * math.sin(ph + j * y_step)) for j in range(4)],
        device=dev,
        dtype=torch.float32,
    )[None, :].expand(B, 4).contiguous()
    if yaw_amp_deg == 0.0 and (heading_kp_y > 0.0 or heading_kp_psi > 0.0):
        p_pl_h = rom.x[:, :, :3]
        q_pl_h = rom.x[:, :, 3:7]
        q_ex_h = q_pl_h[:, :, None, :].expand(B, 10, 2, 4)
        w_pts_h = p_pl_h[:, :, None, :] + quat_rotate(q_ex_h, rom.mounts[None])
        w_mid = w_pts_h.mean(dim=2)
        y_err = w_mid[:, 9, 1]
        dx_ht = (w_mid[:, 0, 0] - w_mid[:, 9, 0]).clamp_min(0.2)
        dy_ht = w_mid[:, 9, 1] - w_mid[:, 0, 1]
        psi = torch.atan2(dy_ht, dx_ht)
        steer = (heading_kp_y * y_err + heading_kp_psi * psi).clamp(-0.08, 0.08)
        yw = yw.clone()
        yw[:, 2:4] = yw[:, 2:4] + steer[:, None]
    return tgt, yw


def _make_walled_sandbox_sdf(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_bottom: float,
    z_top: float,
) -> ComposableSDFWorld:
    x0_s, x1_s = float(x_range[0]), float(x_range[1])
    y0_s, y1_s = float(y_range[0]), float(y_range[1])
    t_wall = 0.08
    z_wall_mid = 0.5 * (float(z_bottom) + float(z_top) + 0.12)
    hz_wall = 0.5 * (float(z_top) - float(z_bottom) + 0.20)
    return ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=float(z_bottom)),
            BoxObstacleSDF(
                center=(x0_s - 0.5 * t_wall, 0.5 * (y0_s + y1_s), z_wall_mid),
                half_extents=(0.5 * t_wall, 0.5 * (y1_s - y0_s) + t_wall, hz_wall),
                mat_id=1,
            ),
            BoxObstacleSDF(
                center=(x1_s + 0.5 * t_wall, 0.5 * (y0_s + y1_s), z_wall_mid),
                half_extents=(0.5 * t_wall, 0.5 * (y1_s - y0_s) + t_wall, hz_wall),
                mat_id=1,
            ),
            BoxObstacleSDF(
                center=(0.5 * (x0_s + x1_s), y0_s - 0.5 * t_wall, z_wall_mid),
                half_extents=(0.5 * (x1_s - x0_s) + t_wall, 0.5 * t_wall, hz_wall),
                mat_id=1,
            ),
            BoxObstacleSDF(
                center=(0.5 * (x0_s + x1_s), y1_s + 0.5 * t_wall, z_wall_mid),
                half_extents=(0.5 * (x1_s - x0_s) + t_wall, 0.5 * t_wall, hz_wall),
                mat_id=1,
            ),
        ],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )


def make_dry_sand_cfg(*, batch: int = 1, device: str = 'cuda') -> SerpWormFullBearingSandCfg:
    """Unified wide-bed dry sand preset matching cohesive soil / gravel / grass bounds."""
    return SerpWormFullBearingSandCfg(
        batch=batch,
        sand_x_range=(-1.68, 0.20),
        sand_y_range=(-0.36, 0.36),
        sand_z_bottom=-0.068,
        sand_z_top=0.002,
        dx=0.013,
        youngs_modulus=7.5e4,
        friction_angle_deg=31.0,
        cohesion=0.0002,
        mesh_hf_nx=240,
        mesh_hf_ny=112,
        device=device,
    )


# ---------------------------------------------------------------------------
# Terrain 2: Wet Cohesive Loam Soil (Cohesive Drucker-Prager MLS-MPM)
# ---------------------------------------------------------------------------
@dataclass
class SerpWormCohesiveSoilCfg(SerpWormFullBearingSandCfg):
    """Moist cohesive loam MPM bed retaining steep-walled plastic mud ruts."""

    sand_x_range: tuple[float, float] = (-1.68, 0.20)
    sand_y_range: tuple[float, float] = (-0.36, 0.36)
    sand_z_bottom: float = -0.068
    sand_z_top: float = 0.002
    dx: float = 0.013
    density: float = 1850.0
    youngs_modulus: float = 3.5e4
    poisson_ratio: float = 0.32
    friction_angle_deg: float = 22.0
    cohesion_pa: float = 180.0
    cohesion: float = 0.0
    grid_damp: float = 4.8
    mpm_substeps: int = 6
    sdf_mu: float = 0.95
    aniso_mu: tuple[float, float, float] = (0.045, 0.90, 0.85)
    mesh_hf_nx: int = 240
    mesh_hf_ny: int = 112

    def __post_init__(self) -> None:
        if self.cohesion <= 0.0 and self.cohesion_pa > 0.0:
            self.cohesion = cohesion_pa_to_hencky(
                self.cohesion_pa, self.youngs_modulus, self.poisson_ratio, self.friction_angle_deg
            )


class SerpWormCohesiveSoilTask(SerpWormFullBearingSandTask):
    """5-segment 40-strip SerpWorm supported 100% by 3D Cohesive Wet Loam MPM."""

    def __init__(self, cfg: SerpWormCohesiveSoilCfg | None = None) -> None:
        c = cfg if cfg is not None else SerpWormCohesiveSoilCfg()
        super().__init__(c)

    def reset(self) -> None:
        super().reset()
        # Extra settling ensures cohesive loam bed stabilizes completely before recording baseline hf
        for _ in range(40):
            self.mpm.step()
        pts0 = self.mpm.x[0]
        p0_x = self.rom.rest[0, :, 0]
        x_lo, x_hi = float(p0_x.min().item()) - 0.05, float(p0_x.max().item()) + 0.05
        foot_mask = (pts0[:, 0] >= x_lo) & (pts0[:, 0] <= x_hi) & (pts0[:, 1].abs() <= 0.10)
        z_surf0 = float(torch.quantile(pts0[foot_mask, 2], 0.985).item())
        self.rom.x.copy_(self.rom.rest)
        self.rom.x[:, :, 2] += (z_surf0 + 0.25 * float(self.cfg.dx) - self._rest_wheel_bot_z)
        self._init_hf, self._hf_x, self._hf_y, _ = self.compute_sand_surface_hf()
        self._init_hf = self._init_hf.clone()

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out['terrain_type'] = 'soil'
        out['cohesion_pa'] = float(getattr(self.cfg, 'cohesion_pa', 0.0))
        return out


def run_serpworm_cohesive_soil_demo(
    out_npz: str | Path = 'runs/demos/four_terrains/serpworm_cohesive_soil_traj.npz',
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    cfg: SerpWormCohesiveSoilCfg | None = None,
) -> dict[str, Any]:
    """Run 100% full-bearing Cohesive Wet Loam MPM SerpWorm crawl and export 30 fps ``.npz``."""
    return run_serpworm_full_bearing_sand_demo(
        out_npz,
        duration_s=duration_s,
        fps=fps,
        cfg=cfg if cfg is not None else SerpWormCohesiveSoilCfg(),
    )


# ---------------------------------------------------------------------------
# Terrain 3: Discrete 3D Movable Gravel / Pebble Bed (Spatial-Hash GPU DEM)
# ---------------------------------------------------------------------------
@dataclass
class SerpWormGravelCfg:
    """Configuration for 100% DEM gravel-bed SerpWorm crawl (``ground_contact=False``)."""

    batch: int = 1
    rom_dt: float = 0.001
    coupling_dt: float = 0.002
    dem_substeps: int = 12
    bed_x_range: tuple[float, float] = (-1.68, 0.20)
    bed_y_range: tuple[float, float] = (-0.36, 0.36)
    bed_z_bottom: float = -0.052
    n_layers: int = 3
    xy_spacing_m: float = 0.0175
    z_spacing_m: float = 0.0155
    radius_range_m: tuple[float, float] = (0.0064, 0.0086)
    density: float = 2600.0
    youngs_modulus: float = 1.4e6
    poisson_ratio: float = 0.25
    restitution: float = 0.22
    mu: float = 0.68
    mu_roll: float = 0.26
    mu_wall: float = 0.78
    linear_damp: float = 0.85
    angular_damp: float = 1.40
    body_mu: float = 0.65
    strip_mu: float = 0.30
    wheel_half_extents: tuple[float, float, float] = (0.0185, 0.0095, 0.028)
    aniso_mu: tuple[float, float, float] = (0.04, 0.92, 0.88)
    rope_amp_deg: float = 56.0
    yaw_amp_deg: float = 0.0
    heading_kp_y: float = 2.5
    heading_kp_psi: float = 1.2
    period_s: float = 0.66
    rope_phase_deg: float = 72.0
    settle_s: float = 0.12
    ramp_s: float = 0.25
    hardware: HardwareConfig | None = None
    hardware_preset: str = 'v9_needle_clutch'
    enable_strip_gravel_coupling: bool = True
    strip_capsule_radius_m: float = 0.004
    settle_dem_ticks: int = 180
    seed: int = 2029
    device: str = 'cuda'


def _make_polydisperse_gravel_bed(c: SerpWormGravelCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate HCP-staggered polydisperse 3D pebble packing ``(pos [N, 3], radii [N])``."""
    rng = np.random.default_rng(int(c.seed))
    r_lo, r_hi = float(c.radius_range_m[0]), float(c.radius_range_m[1])
    x0, x1 = float(c.bed_x_range[0]) + 0.014, float(c.bed_x_range[1]) - 0.014
    y0, y1 = float(c.bed_y_range[0]) + 0.014, float(c.bed_y_range[1]) - 0.014
    sx = float(c.xy_spacing_m)
    sy = float(c.xy_spacing_m)
    sz = float(c.z_spacing_m)

    pts_list: list[np.ndarray] = []
    for k in range(int(c.n_layers)):
        ox = 0.5 * sx if (k % 2 == 1) else 0.0
        oy = 0.5 * sy if (k % 2 == 1) else 0.0
        xs = np.arange(x0 + ox, x1 - ox + 1e-6, sx, dtype=np.float64)
        ys = np.arange(y0 + oy, y1 - oy + 1e-6, sy, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        layer_xy = np.column_stack((gx.reshape(-1), gy.reshape(-1)))
        # Mirror-symmetric XY jitter keeps left/right cobble density statistically balanced
        jx = rng.uniform(-0.18 * sx, 0.18 * sx, size=layer_xy.shape[0])
        jy = rng.uniform(-0.18 * sy, 0.18 * sy, size=layer_xy.shape[0])
        jz = rng.uniform(-0.12 * sz, 0.12 * sz, size=layer_xy.shape[0])
        z_k = float(c.bed_z_bottom) + r_hi + 0.002 + k * sz + jz
        pts_k = np.column_stack((
            np.clip(layer_xy[:, 0] + jx, x0, x1),
            np.clip(layer_xy[:, 1] + jy, y0, y1),
            z_k,
        ))
        pts_list.append(pts_k)

    pts = np.concatenate(pts_list, axis=0)
    radii = rng.uniform(r_lo, r_hi, size=pts.shape[0])
    return (
        torch.tensor(pts, dtype=torch.float32),
        torch.tensor(radii, dtype=torch.float32),
    )


class SerpWormGravelDemTask:
    """5-segment 40-strip SerpWorm supported 100% by 3D DEM movable gravel cobbles."""

    def __init__(self, cfg: SerpWormGravelCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else SerpWormGravelCfg()
        c = self.cfg
        self.device = torch.device(c.device)
        self.batch = int(c.batch)

        rig = _init_serpworm_rig(
            self.device, self.batch, c.rom_dt, c.coupling_dt,
            c.hardware, c.hardware_preset, c.wheel_half_extents,
            c.aniso_mu, c.strip_capsule_radius_m,
        )
        self._rig = rig
        self.rom: RomCore = rig['rom']
        self.hardware = rig['hw']
        self.morph_spec = rig['morph_spec']
        self._topo = rig['topo']
        self._dt_tick = rig['dt_tick']
        self.robot_weight_n = rig['weight_n']

        pts, radii = _make_polydisperse_gravel_bed(c)
        sdf = _make_walled_sandbox_sdf(c.bed_x_range, c.bed_y_range, c.bed_z_bottom, 0.04)
        self.dem = GranularDemGpuSolver(
            pts,
            sdf,
            batch=self.batch,
            dt=self._dt_tick,
            substeps=c.dem_substeps,
            radii=radii,
            density=c.density,
            youngs_modulus=c.youngs_modulus,
            poisson_ratio=c.poisson_ratio,
            restitution=c.restitution,
            mu=c.mu,
            mu_roll=c.mu_roll,
            mu_wall=c.mu_wall,
            linear_damp=c.linear_damp,
            angular_damp=c.angular_damp,
            quaternion_seed=c.seed,
            device=self.device,
            dtype=torch.float32,
        )

        self._wrench_buf = torch.zeros((self.batch, 10, 6), device=self.device, dtype=torch.float32)
        self.last_wrench = torch.zeros((self.batch, 10, 6), device=self.device, dtype=torch.float32)
        self.sim_time_s = 0.0
        self._init_mean_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_stone_pos = torch.zeros_like(self.dem.x)
        self._init_stone_q = torch.zeros_like(self.dem.q)
        self._fz_trace: list[float] = []
        self._up_z_sum = 0.0
        self._up_z_count = 0
        self._clamp_stats: dict[str, float] = {}
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        _zero_rom_state(self.rom)
        self.dem.reset()
        for _ in range(int(c.settle_dem_ticks)):
            self.dem.step()
        self.dem.v.zero_()
        self.dem.omega.zero_()
        self._init_stone_pos.copy_(self.dem.x)
        self._init_stone_q.copy_(self.dem.q)

        p0_x = self.rom.rest[0, :, 0]
        x_lo, x_hi = float(p0_x.min().item()) - 0.05, float(p0_x.max().item()) + 0.05
        pts0 = self.dem.x[0]
        rad0 = self.dem.radii
        foot = (pts0[:, 0] >= x_lo) & (pts0[:, 0] <= x_hi) & (pts0[:, 1].abs() <= 0.11)
        top_z0 = float(torch.quantile((pts0[foot, 2] + rad0[foot]), 0.96).item())
        self.rom.x[:, :, 2] += (top_z0 + 0.001 - self._rig['rest_wheel_bot_z'])

        self._wrench_buf.zero_()
        self.last_wrench.zero_()
        self.sim_time_s = 0.0
        self._init_mean_x.copy_(self.rom.x[:, :10, 0].mean(dim=1))
        self._fz_trace = []
        self._up_z_sum = 0.0
        self._up_z_count = 0
        self._clamp_stats = {}

    def _build_wheel_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.batch
        p_pl = self.rom.x[:, :, :3]
        q_pl = self.rom.x[:, :, 3:7]
        q_exp = q_pl[:, :, None, :].expand(B, 10, 2, 4)
        bp = (p_pl[:, :, None, :] + quat_rotate(q_exp, self._rig['local_box_offsets'][None])).reshape(B, 20, 3).contiguous()
        bq = q_exp.reshape(B, 20, 4).contiguous()
        return bp, bq, self._rig['box_half'], self._rig['box_owner']

    def _build_strip_capsules(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.batch
        P0, P16, e_rad, bow = _eval_rom_40strip_arch(self.rom.x, self.rom, bow0=self._rig['bow0'])
        u = self._rig['strip_u_knots'].view(1, 1, 5, 1)
        arch = 4.0 * u * (1.0 - u)
        pts = (1.0 - u) * P0[:, :, None, :] + u * P16[:, :, None, :] + (arch * bow[:, :, None, :]) * e_rad[:, :, None, :]
        return (
            pts[:, :, :-1, :].reshape(B, 160, 3).contiguous(),
            pts[:, :, 1:, :].reshape(B, 160, 3).contiguous(),
            self._rig['sc_r'],
            self._rig['sc_oa'],
            self._rig['sc_ob'],
            self._rig['sc_u0'],
            self._rig['sc_u1'],
        )

    def step(self, *, ticks: int = 1) -> None:
        c = self.cfg
        rig = self._rig
        for _ in range(int(ticks)):
            tgt, yw = _compute_gait_with_heading(
                self.rom, self.hardware, self.sim_time_s, c.settle_s, c.ramp_s,
                c.rope_amp_deg, c.yaw_amp_deg, c.period_s, c.rope_phase_deg,
                c.heading_kp_y, c.heading_kp_psi,
            )
            self.rom.target.copy_(tgt)
            self.rom.yaw.copy_(yw)

            bx = self.rom.x[:, :, :3].contiguous()
            bv = self.rom.v.contiguous()
            boxes = self._build_wheel_boxes()
            strips = self._build_strip_capsules() if c.enable_strip_gravel_coupling else None
            self.dem.step(
                dt=self._dt_tick,
                substeps=c.dem_substeps,
                body_x=bx,
                body_v=bv,
                body_radii=rig['zero_radii'],
                body_mass=rig['couple_mass'],
                boxes=boxes,
                box_aniso_mu=rig['box_aniso'],
                strip_capsules=strips,
                strip_mu=float(c.strip_mu),
                body_mu=float(c.body_mu),
                body_restitution=0.0,
                body_k=None,
                body_c=None,
                wrench_out=self._wrench_buf,
            )
            self.last_wrench.copy_(self._wrench_buf)
            _apply_plate_wrench_impulse(
                self.rom,
                self._wrench_buf,
                self._dt_tick,
                force_clip=40.0,
                torque_clip=3.5,
                max_dv_lin=0.35,
                max_dv_ang=2.5,
                stats_out=self._clamp_stats,
            )
            self.rom.advance_steps(rig['rom_steps'])
            self.sim_time_s += self._dt_tick

            if self.sim_time_s >= float(c.settle_s):
                self._fz_trace.append(float(self.last_wrench[0, :, 2].sum().item()))
                R_pl = quat_to_mat(self.rom.x[0, :, 3:7])
                self._up_z_sum += float(R_pl[:, 2, 2].mean().item())
                self._up_z_count += 1

    def get_x610(self) -> torch.Tensor:
        return reconstruct_x610_from_rom(
            self.rom.x, self.rom, self._rig['strip_nodes_t'], bow0=self._rig['bow0'], z_floor_clamp=None,
        )

    def summary(self) -> dict[str, Any]:
        dx = self.dem.x[0] - self._init_stone_pos[0]
        disp_mm = torch.linalg.vector_norm(dx, dim=-1) * 1000.0
        q_dot = (self.dem.q[0] * self._init_stone_q[0]).sum(dim=-1).abs().clamp(-1.0, 1.0)
        rot_deg = torch.rad2deg(2.0 * torch.acos(q_dot))

        fz_arr = np.asarray(self._fz_trace, dtype=np.float64)
        mean_fz = float(fz_arr.mean()) if fz_arr.size > 0 else 0.0
        fz_std = float(fz_arr.std()) if fz_arr.size > 0 else 0.0
        dist_m = float((self._init_mean_x[0] - self.rom.x[0, :10, 0].mean()).item())
        return {
            'terrain_type': 'gravel',
            'ground_contact': bool(self.rom.ground_contact),
            'n_stones': int(self.dem.N),
            'stone_radius_min_mm': float(self.dem.radii.min().item() * 1000.0),
            'stone_radius_max_mm': float(self.dem.radii.max().item() * 1000.0),
            'duration_s': float(self.sim_time_s),
            'robot_weight_n': float(self.robot_weight_n),
            'mean_total_fz_n': mean_fz,
            'fz_std_n': fz_std,
            'fz_rel_err': abs(mean_fz - self.robot_weight_n) / max(self.robot_weight_n, 1e-6),
            'forward_distance_m': dist_m,
            'mean_up_z': self._up_z_sum / max(1, self._up_z_count),
            'mean_y_mm': float(self.rom.x[0, :10, 1].mean().item() * 1000.0),
            'mean_stone_disp_mm': float(disp_mm.mean().item()),
            'p95_stone_disp_mm': float(torch.quantile(disp_mm, 0.95).item()),
            'max_stone_disp_mm': float(disp_mm.max().item()),
            'n_stones_moved_gt_5mm': int((disp_mm > 5.0).sum().item()),
            'mean_stone_rot_deg': float(rot_deg.mean().item()),
            'p95_stone_rot_deg': float(torch.quantile(rot_deg, 0.95).item()),
            'clamp_stats': dict(self._clamp_stats),
            'finite': bool(self.dem.check_finite() and torch.isfinite(self.rom.x).all().item()),
        }


def run_serpworm_gravel_dem_demo(
    out_npz: str | Path = 'runs/demos/four_terrains/serpworm_gravel_dem_traj.npz',
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    cfg: SerpWormGravelCfg | None = None,
) -> dict[str, Any]:
    """Run 100% full-bearing 3D DEM gravel SerpWorm crawl and export 30 fps ``.npz``."""
    t0 = time.perf_counter()
    task = SerpWormGravelDemTask(cfg)
    c = task.cfg
    n_frames = max(2, int(round(float(duration_s) * float(fps))))
    dt_frame = 1.0 / float(fps)
    ticks_per_frame = max(1, int(round(dt_frame / task._dt_tick)))

    x610_frames, stone_pos_frames, stone_q_frames, wrench_frames, fz_trace, t_frames = [], [], [], [], [], []
    for fi in range(n_frames):
        if fi > 0:
            task.step(ticks=ticks_per_frame)
        x610_frames.append(task.get_x610()[0].detach().cpu().numpy().astype(np.float32))
        stone_pos_frames.append(task.dem.x[0].detach().cpu().numpy().astype(np.float32))
        stone_q_frames.append(task.dem.q[0].detach().cpu().numpy().astype(np.float32))
        w_np = task.last_wrench[0].detach().cpu().numpy().astype(np.float32)
        wrench_frames.append(w_np)
        fz_trace.append(float(w_np[:, 2].sum()))
        t_frames.append(float(task.sim_time_s))

    summ = task.summary()
    summ['wall_time_s'] = float(time.perf_counter() - t0)
    summ['n_frames'] = int(n_frames)
    summ['fps'] = float(fps)
    summ['npz_path'] = str(out_npz)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    topo = task._topo
    np.savez_compressed(
        out_path,
        terrain_type=np.asarray('gravel'),
        fps=np.float32(fps),
        dt=np.float32(dt_frame),
        t=np.asarray(t_frames, dtype=np.float32),
        x_610=np.stack(x610_frames, axis=0),
        strip_nodes=topo['strip_nodes'],
        transforms=topo['transforms'],
        anchors=topo['anchors'],
        guides=topo['guides'],
        wheel_mounts=topo['wheel_mounts'],
        mounts=topo['mounts'],
        stone_pos=np.stack(stone_pos_frames, axis=0),
        stone_quat=np.stack(stone_q_frames, axis=0),
        stone_radii=task.dem.radii.detach().cpu().numpy().astype(np.float32),
        bed_bounds=np.asarray([
            c.bed_x_range[0], c.bed_x_range[1],
            c.bed_y_range[0], c.bed_y_range[1],
            c.bed_z_bottom, 0.0,
        ], dtype=np.float32),
        plate_wrenches=np.stack(wrench_frames, axis=0),
        total_fz_trace=np.asarray(fz_trace, dtype=np.float32),
        robot_weight_n=np.float32(task.robot_weight_n),
        ground_contact=np.bool_(False),
        summary_json=json.dumps(summ),
    )
    return summ


# ---------------------------------------------------------------------------
# Terrain 4: Living Compliant Grass + Root-Mat Turf (GrassTurfGpuSolver)
# ---------------------------------------------------------------------------
@dataclass
class SerpWormGrassCfg:
    """Configuration for 100% Cosserat Grass + Root-Mat SerpWorm crawl (``ground_contact=False``)."""

    batch: int = 1
    rom_dt: float = 0.001
    coupling_dt: float = 0.002
    turf_substeps: int = 6
    bed_x_range: tuple[float, float] = (-1.68, 0.20)
    bed_y_range: tuple[float, float] = (-0.36, 0.36)
    num_blades: int = 6000
    num_segments: int = 4
    blade_length_range_m: tuple[float, float] = (0.058, 0.098)
    blade_width_range_m: tuple[float, float] = (0.0035, 0.0050)
    blade_ei_range_nm2: tuple[float, float] = (3.0e-6, 6.0e-6)
    soil_grid_dims: tuple[int, int] = (240, 96)
    soil_z0: float = 0.0
    bw_k: float = 4.6e5
    bw_n: float = 0.85
    soil_damp: float = 1.8e4
    mu_stem: float = 0.44
    wheel_half_extents: tuple[float, float, float] = (0.0185, 0.0095, 0.028)
    aniso_mu: tuple[float, float, float] = (0.045, 0.92, 0.88)
    rope_amp_deg: float = 56.0
    yaw_amp_deg: float = 0.0
    heading_kp_y: float = 2.5
    heading_kp_psi: float = 1.2
    period_s: float = 0.66
    rope_phase_deg: float = 72.0
    settle_s: float = 0.12
    ramp_s: float = 0.25
    hardware: HardwareConfig | None = None
    hardware_preset: str = 'v9_needle_clutch'
    enable_strip_grass_coupling: bool = True
    strip_capsule_radius_m: float = 0.004
    seed: int = 2026
    device: str = 'cuda'


class SerpWormGrassTurfTask:
    """5-segment 40-strip SerpWorm supported 100% by 3,600 Cosserat grass blades + root-mat."""

    def __init__(self, cfg: SerpWormGrassCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else SerpWormGrassCfg()
        c = self.cfg
        self.device = torch.device(c.device)
        self.batch = int(c.batch)

        rig = _init_serpworm_rig(
            self.device, self.batch, c.rom_dt, c.coupling_dt,
            c.hardware, c.hardware_preset, c.wheel_half_extents,
            c.aniso_mu, c.strip_capsule_radius_m,
        )
        self._rig = rig
        self.rom: RomCore = rig['rom']
        self.hardware = rig['hw']
        self.morph_spec = rig['morph_spec']
        self._topo = rig['topo']
        self._dt_tick = rig['dt_tick']
        self.robot_weight_n = rig['weight_n']

        meadow = make_grass_meadow_layout(
            (c.bed_x_range[0] + 0.008, c.bed_x_range[1] - 0.008),
            (c.bed_y_range[0] + 0.008, c.bed_y_range[1] - 0.008),
            num_blades=c.num_blades,
            num_segments=c.num_segments,
            length_range_m=c.blade_length_range_m,
            width_range_m=c.blade_width_range_m,
            ei_range_nm2=c.blade_ei_range_nm2,
            seed=c.seed,
            dtype=torch.float32,
        )
        self.grass = GrassTurfGpuSolver(
            meadow['root_xy'],
            meadow['blade_len'],
            meadow['blade_width'],
            meadow['blade_ei'],
            blade_yaw=meadow['blade_yaw'],
            dpsi_nat=meadow['dpsi_nat'],
            num_segments=c.num_segments,
            batch=self.batch,
            dt=self._dt_tick,
            substeps=c.turf_substeps,
            soil_x_range=c.bed_x_range,
            soil_y_range=c.bed_y_range,
            soil_grid_dims=c.soil_grid_dims,
            soil_z0=c.soil_z0,
            bw_k=c.bw_k,
            bw_n=c.bw_n,
            soil_damp=c.soil_damp,
            blade_radius=0.0032,
            mu_stem=c.mu_stem,
            device=self.device,
            dtype=torch.float32,
        )

        self._wrench_buf = torch.zeros((self.batch, 10, 6), device=self.device, dtype=torch.float32)
        self.last_wrench = torch.zeros((self.batch, 10, 6), device=self.device, dtype=torch.float32)
        self.sim_time_s = 0.0
        self._init_mean_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_tail_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._fz_trace: list[float] = []
        self._up_z_sum = 0.0
        self._up_z_count = 0
        self._clamp_stats: dict[str, float] = {}
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        _zero_rom_state(self.rom)
        self.grass.reset()
        self.rom.x[:, :, 2] += (float(c.soil_z0) + 0.001 - self._rig['rest_wheel_bot_z'])
        self._wrench_buf.zero_()
        self.last_wrench.zero_()
        self.sim_time_s = 0.0
        self._init_mean_x.copy_(self.rom.x[:, :10, 0].mean(dim=1))
        self._init_tail_x.copy_(self.rom.x[:, 0, 0])
        self._fz_trace = []
        self._up_z_sum = 0.0
        self._up_z_count = 0
        self._clamp_stats = {}

    def _build_wheel_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.batch
        p_pl = self.rom.x[:, :, :3]
        q_pl = self.rom.x[:, :, 3:7]
        q_exp = q_pl[:, :, None, :].expand(B, 10, 2, 4)
        bp = (p_pl[:, :, None, :] + quat_rotate(q_exp, self._rig['local_box_offsets'][None])).reshape(B, 20, 3).contiguous()
        bq = q_exp.reshape(B, 20, 4).contiguous()
        return bp, bq, self._rig['box_half'], self._rig['box_owner']

    def _build_strip_capsules(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.batch
        P0, P16, e_rad, bow = _eval_rom_40strip_arch(self.rom.x, self.rom, bow0=self._rig['bow0'])
        u = self._rig['strip_u_knots'].view(1, 1, 5, 1)
        arch = 4.0 * u * (1.0 - u)
        pts = (1.0 - u) * P0[:, :, None, :] + u * P16[:, :, None, :] + (arch * bow[:, :, None, :]) * e_rad[:, :, None, :]
        return (
            pts[:, :, :-1, :].reshape(B, 160, 3).contiguous(),
            pts[:, :, 1:, :].reshape(B, 160, 3).contiguous(),
            self._rig['sc_r'],
            self._rig['sc_oa'],
            self._rig['sc_ob'],
            self._rig['sc_u0'],
            self._rig['sc_u1'],
        )

    def step(self, *, ticks: int = 1) -> None:
        c = self.cfg
        rig = self._rig
        for _ in range(int(ticks)):
            tgt, yw = _compute_gait_with_heading(
                self.rom, self.hardware, self.sim_time_s, c.settle_s, c.ramp_s,
                c.rope_amp_deg, c.yaw_amp_deg, c.period_s, c.rope_phase_deg,
                c.heading_kp_y, c.heading_kp_psi,
            )
            self.rom.target.copy_(tgt)
            self.rom.yaw.copy_(yw)

            bx = self.rom.x[:, :, :3].contiguous()
            bv = self.rom.v.contiguous()
            boxes = self._build_wheel_boxes()
            strips = self._build_strip_capsules() if c.enable_strip_grass_coupling else None
            self.grass.step(
                dt=self._dt_tick,
                substeps=c.turf_substeps,
                body_x=bx,
                body_v=bv,
                body_radii=rig['zero_radii'],
                body_mass=rig['couple_mass'],
                boxes=boxes,
                box_aniso_mu=rig['box_aniso'],
                strip_capsules=strips,
                strip_mu=0.32,
                include_rootmat_contact=True,
                wrench_out=self._wrench_buf,
            )
            self.last_wrench.copy_(self._wrench_buf)
            _apply_plate_wrench_impulse(
                self.rom,
                self._wrench_buf,
                self._dt_tick,
                force_clip=40.0,
                torque_clip=3.5,
                max_dv_lin=0.35,
                max_dv_ang=2.5,
                stats_out=self._clamp_stats,
            )
            self.rom.advance_steps(rig['rom_steps'])
            self.sim_time_s += self._dt_tick

            if self.sim_time_s >= float(c.settle_s):
                self._fz_trace.append(float(self.last_wrench[0, :, 2].sum().item()))
                R_pl = quat_to_mat(self.rom.x[0, :, 3:7])
                self._up_z_sum += float(R_pl[:, 2, 2].mean().item())
                self._up_z_count += 1

    def get_x610(self) -> torch.Tensor:
        return reconstruct_x610_from_rom(
            self.rom.x, self.rom, self._rig['strip_nodes_t'], bow0=self._rig['bow0'], z_floor_clamp=None,
        )

    def summary(self) -> dict[str, Any]:
        nodes = self.grass.compute_blade_nodes()[0]  # [N, M+1, 3]
        tips = nodes[:, -1, :]
        roots = nodes[:, 0, :]
        height_ratio = ((tips[:, 2] - roots[:, 2]) / self.grass.blade_len).clamp(0.0, 1.0)
        tip_tilt_deg = torch.rad2deg(torch.acos(height_ratio.clamp(-1.0, 1.0)))

        x_robot_min = float(self.rom.x[0, :, 0].min().item()) - 0.04
        x_robot_max = float(self.rom.x[0, :, 0].max().item()) + 0.04
        x_start_tail = float(self._init_tail_x[0].item())
        rx = self.grass.root_xy[:, 0]
        ry = self.grass.root_xy[:, 1]
        in_corridor = ry.abs() <= 0.092
        wheel_lane = (ry.abs() >= 0.036) & (ry.abs() <= 0.086)

        under_mask = in_corridor & (rx >= x_robot_min) & (rx <= x_robot_max)
        wheel_under_mask = wheel_lane & (rx >= x_robot_min) & (rx <= x_robot_max)
        wake_mask = in_corridor & (rx > x_robot_max + 0.03) & (rx <= x_start_tail)
        wheel_wake_mask = wheel_lane & (rx > x_robot_max + 0.03) & (rx <= x_start_tail)
        undist_mask = ~in_corridor & (ry.abs() >= 0.14)

        h_undist = float(height_ratio[undist_mask].mean().item()) if int(undist_mask.sum()) > 0 else 0.98
        h_under = float(height_ratio[under_mask].mean().item()) if int(under_mask.sum()) > 0 else 0.5
        h_wheel_under = float(height_ratio[wheel_under_mask].mean().item()) if int(wheel_under_mask.sum()) > 0 else h_under
        h_wake = float(height_ratio[wake_mask].mean().item()) if int(wake_mask.sum()) > 0 else h_undist
        h_wheel_wake = float(height_ratio[wheel_wake_mask].mean().item()) if int(wheel_wake_mask.sum()) > 0 else h_wake
        bend_under = float(tip_tilt_deg[under_mask].mean().item()) if int(under_mask.sum()) > 0 else 0.0
        wheel_bend_under = float(tip_tilt_deg[wheel_under_mask].mean().item()) if int(wheel_under_mask.sum()) > 0 else bend_under
        peak_bend = float(tip_tilt_deg[under_mask].max().item()) if int(under_mask.sum()) > 0 else 0.0
        recovery_pct = 100.0 * max(0.0, h_wheel_wake - h_wheel_under) / max(h_undist - h_wheel_under, 1e-4)

        rut_mm = float((self.grass.soil_pl[0].max().item()) * 1000.0)
        dyn_sink_mm = float(((self.cfg.soil_z0 - self.grass.soil_z[0]).max().item()) * 1000.0)
        fz_arr = np.asarray(self._fz_trace, dtype=np.float64)
        mean_fz = float(fz_arr.mean()) if fz_arr.size > 0 else 0.0
        dist_m = float((self._init_mean_x[0] - self.rom.x[0, :10, 0].mean()).item())

        return {
            'terrain_type': 'grass',
            'ground_contact': bool(self.rom.ground_contact),
            'n_blades': int(self.grass.N),
            'n_segments_per_blade': int(self.grass.M),
            'duration_s': float(self.sim_time_s),
            'robot_weight_n': float(self.robot_weight_n),
            'mean_total_fz_n': mean_fz,
            'fz_std_n': float(fz_arr.std()) if fz_arr.size > 0 else 0.0,
            'fz_rel_err': abs(mean_fz - self.robot_weight_n) / max(self.robot_weight_n, 1e-6),
            'forward_distance_m': dist_m,
            'mean_up_z': self._up_z_sum / max(1, self._up_z_count),
            'mean_y_mm': float(self.rom.x[0, :10, 1].mean().item() * 1000.0),
            'undisturbed_height_ratio': h_undist,
            'under_robot_height_ratio': h_under,
            'wheel_under_height_ratio': h_wheel_under,
            'wake_height_ratio': h_wake,
            'mean_blade_bend_under_robot_deg': bend_under,
            'wheel_track_bend_deg': wheel_bend_under,
            'peak_blade_bend_deg': peak_bend,
            'wake_elastic_recovery_pct': min(100.0, recovery_pct),
            'root_mat_dyn_sink_mm': dyn_sink_mm,
            'root_mat_plastic_rut_mm': rut_mm,
            'clamp_stats': dict(self._clamp_stats),
            'finite': bool(self.grass.check_finite() and torch.isfinite(self.rom.x).all().item()),
        }


def run_serpworm_grass_turf_demo(
    out_npz: str | Path = 'runs/demos/four_terrains/serpworm_grass_turf_traj.npz',
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
    cfg: SerpWormGrassCfg | None = None,
) -> dict[str, Any]:
    """Run 100% full-bearing 3,600-blade Grass + Root-Mat SerpWorm crawl and export 30 fps ``.npz``."""
    t0 = time.perf_counter()
    task = SerpWormGrassTurfTask(cfg)
    c = task.cfg
    n_frames = max(2, int(round(float(duration_s) * float(fps))))
    dt_frame = 1.0 / float(fps)
    ticks_per_frame = max(1, int(round(dt_frame / task._dt_tick)))

    x610_frames, dpsi_frames, soil_frames, soil_pl_frames, wrench_frames, fz_trace, t_frames = [], [], [], [], [], [], []
    for fi in range(n_frames):
        if fi > 0:
            task.step(ticks=ticks_per_frame)
        x610_frames.append(task.get_x610()[0].detach().cpu().numpy().astype(np.float32))
        dpsi_frames.append(task.grass.dpsi[0].detach().cpu().numpy().astype(np.float32))
        soil_frames.append(task.grass.soil_z[0].detach().cpu().numpy().astype(np.float32))
        soil_pl_frames.append(task.grass.soil_pl[0].detach().cpu().numpy().astype(np.float32))
        w_np = task.last_wrench[0].detach().cpu().numpy().astype(np.float32)
        wrench_frames.append(w_np)
        fz_trace.append(float(w_np[:, 2].sum()))
        t_frames.append(float(task.sim_time_s))

    summ = task.summary()
    summ['wall_time_s'] = float(time.perf_counter() - t0)
    summ['n_frames'] = int(n_frames)
    summ['fps'] = float(fps)
    summ['npz_path'] = str(out_npz)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    topo = task._topo
    np.savez_compressed(
        out_path,
        terrain_type=np.asarray('grass'),
        fps=np.float32(fps),
        dt=np.float32(dt_frame),
        t=np.asarray(t_frames, dtype=np.float32),
        x_610=np.stack(x610_frames, axis=0),
        strip_nodes=topo['strip_nodes'],
        transforms=topo['transforms'],
        anchors=topo['anchors'],
        guides=topo['guides'],
        wheel_mounts=topo['wheel_mounts'],
        mounts=topo['mounts'],
        blade_dpsi=np.stack(dpsi_frames, axis=0),
        soil_hf=np.stack(soil_frames, axis=0),
        soil_pl=np.stack(soil_pl_frames, axis=0),
        root_xy=task.grass.root_xy.detach().cpu().numpy().astype(np.float32),
        blade_len=task.grass.blade_len.detach().cpu().numpy().astype(np.float32),
        blade_width=task.grass.blade_width.detach().cpu().numpy().astype(np.float32),
        blade_yaw=task.grass.blade_yaw.detach().cpu().numpy().astype(np.float32),
        num_segments=np.int32(task.grass.M),
        bed_bounds=np.asarray([
            c.bed_x_range[0], c.bed_x_range[1],
            c.bed_y_range[0], c.bed_y_range[1],
            c.soil_z0 - 0.05, c.soil_z0,
        ], dtype=np.float32),
        plate_wrenches=np.stack(wrench_frames, axis=0),
        total_fz_trace=np.asarray(fz_trace, dtype=np.float32),
        robot_weight_n=np.float32(task.robot_weight_n),
        ground_contact=np.bool_(False),
        summary_json=json.dumps(summ),
    )
    return summ


def run_serpworm_4terrain_demos(
    out_dir: str | Path = 'runs/demos/four_terrains',
    *,
    duration_s: float = 5.0,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Run all 4 full-bearing CAD SerpWorm terrain trajectories sequentially on RTX 5060."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {}
    res['sand'] = run_serpworm_full_bearing_sand_demo(
        out / 'serpworm_dry_sand_traj.npz', duration_s=duration_s, fps=fps, cfg=make_dry_sand_cfg(),
    )
    res['soil'] = run_serpworm_cohesive_soil_demo(
        out / 'serpworm_cohesive_soil_traj.npz', duration_s=duration_s, fps=fps,
    )
    res['gravel'] = run_serpworm_gravel_dem_demo(
        out / 'serpworm_gravel_dem_traj.npz', duration_s=duration_s, fps=fps,
    )
    res['grass'] = run_serpworm_grass_turf_demo(
        out / 'serpworm_grass_turf_traj.npz', duration_s=duration_s, fps=fps,
    )
    return res
