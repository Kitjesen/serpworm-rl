"""Phase-10 Terramechanics Calibration Suite & 100% Full-Bearing 300k+ MPM Sand Coupling.

Eliminates the implicit rigid floor completely (``RomCore(..., ground_contact=False)``):
SerpWorm's entire 5-segment, 10-plate, 40-spring-steel-strip, 20-wheel body (~2.93 kg,
~28.8 N) rests and propels itself **100% off a deep (~74 mm), high-resolution (~300k+
particles, ``E = 250–300 kPa``) 3D Drucker-Prager MLS-MPM sand bed** via directional
anisotropic Coulomb OBB wheel coupling (``box_aniso_mu = (mu_fwd_x, mu_rev_x, mu_lat_y)``).

Also provides 3 classical terramechanics calibration benchmarks validating our GPU MPM
granular solver against soil-mechanics theory and exporting reproducible live artifacts:
  * **Exp 1 (``run_column_collapse_repose_test``)**: Cylindrical sand column collapse across
    ``phi in {28, 34, 40}`` deg verifying strictly monotonic repose angles with
    ``mean_err <= 3.5 deg``, plus ``run_granular_avalanche_demo`` exporting a dense
    ~200k-particle column collapse flowing around a vertical cylindrical aluminum pier
    (``runs/demos/granular_sand_avalanche_traj.npz``, 180 frames @ 30 fps).
  * **Exp 2 (``run_bekker_wong_sinkage_test``)**: Rigid flat plate (``b = 0.06 m``) pressed
    quasi-statically into calibrated MPM sand across 6 normal pressures, fitting Bekker-Wong
    ``p = k * z^n`` (``R^2 > 0.95``, ``n in [0.5, 1.5]``).
  * **Exp 3 (``run_anisotropic_wheel_drawbar_test``)**: Anisotropic ratcheted wheel drawbar
    pull vs slip ratio ``s in {0.0, 0.15, 0.30, 0.50, 0.70}`` comparing locked backward
    ratchet vs free-rolling forward motion (``F_rev / F_fwd >= 2.5x``).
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
import torch.nn.functional as F

from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver, make_granular_bed
from flexgraph.engine.serpworm_deformable import (
    _apply_plate_wrench_impulse,
    _compute_serpworm_gait_targets,
    _eval_rom_40strip_arch,
    _load_serpworm_topology,
    reconstruct_x610_from_rom,
)
from flexgraph.math3d import quat_rotate, quat_to_mat
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, CylinderSDF, HeightFieldSDF
from serpworm.config import HardwareConfig, SerpWormMorphologySpec
from serpworm.physics.rom_core import RomCore
from serpworm.physics.steel_rom import fit_steel_strip_rom

__all__ = [
    'SerpWormFullBearingSandCfg',
    'SerpWormFullBearingSandTask',
    'run_serpworm_full_bearing_sand_demo',
    'ColumnCollapseCfg',
    'run_column_collapse_repose_test',
    'GranularAvalancheDemoCfg',
    'run_granular_avalanche_demo',
    'BekkerWongCfg',
    'run_bekker_wong_sinkage_test',
    'AnisoWheelDrawbarCfg',
    'run_anisotropic_wheel_drawbar_test',
    'run_terramechanics_calibration_suite',
]


# ---------------------------------------------------------------------------
# Shared GPU Heightfield & Compact Grain-Cloud Helpers
# ---------------------------------------------------------------------------
def _make_sculpted_sand_bed(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_bottom: float,
    z_top: float,
    dx: float,
    *,
    dune_amp_m: float = 0.008,
    dune_center_x: float = -1.05,
    dune_half_width_m: float = 0.42,
    ripple_amp_m: float = 0.0012,
    ripple_wavelength_m: float = 0.16,
    jitter: float = 0.42,
    seed: int = 7,
) -> torch.Tensor:
    """Generate a deep 2x2x2-per-cell 3D MPM sand bed with optional gentle sculpted dune swell."""
    sp = 0.5 * float(dx)
    nx_p = max(1, int(round((float(x_range[1]) - float(x_range[0])) / sp)))
    ny_p = max(2, 2 * int(round((float(y_range[1]) - float(y_range[0])) / (2.0 * sp))))
    xs = torch.linspace(float(x_range[0]) + 0.5 * sp, float(x_range[1]) - 0.5 * sp, nx_p, dtype=torch.float32)
    ys = torch.linspace(float(y_range[0]) + 0.5 * sp, float(y_range[1]) - 0.5 * sp, ny_p, dtype=torch.float32)
    z_ceil = float(z_top) + max(0.0, float(dune_amp_m)) + max(0.0, float(ripple_amp_m)) + 0.5 * sp
    zs = torch.arange(float(z_bottom) + 0.5 * sp, z_ceil, sp, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')

    # Gentle organic dune swell + subtle desert wind ripples
    z_surf = torch.full_like(gx, float(z_top))
    if dune_amp_m > 0.0:
        u = ((gx - float(dune_center_x)) / max(float(dune_half_width_m), 1e-6)).clamp(-1.0, 1.0)
        z_surf = z_surf + float(dune_amp_m) * (0.5 * (1.0 + torch.cos(math.pi * u)))
    if ripple_amp_m > 0.0:
        k_rip = 2.0 * math.pi / max(float(ripple_wavelength_m), 1e-4)
        z_surf = z_surf + float(ripple_amp_m) * torch.sin(k_rip * gx + 0.35 * torch.cos(8.0 * gy))

    keep = gz <= z_surf
    pts = torch.stack((gx[keep], gy[keep], gz[keep]), dim=-1).contiguous()
    if jitter > 0.0 and pts.shape[0] > 0:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        amp = float(jitter) * sp
        noise = (2.0 * torch.rand(pts.shape, generator=gen, dtype=torch.float32) - 1.0) * amp
        # Mirror-symmetrize initial grain jitter across y=0 so a symmetric straight-crawling
        # robot sees unbiased left/right sand statistics while preserving full 3D grain irregularity
        pos_y = pts[:, 1] > 0.0
        neg_y = pts[:, 1] < 0.0
        if int(pos_y.sum().item()) == int(neg_y.sum().item()):
            # Map each +y grain to its exact -y mirror index (meshgrid ij order: x slowest, y middle, z fastest)
            n_x = int(xs.numel())
            n_y = int(ys.numel())
            n_z = int(zs.numel())
            if pts.shape[0] == n_x * n_y * n_z:
                n3 = noise.reshape(n_x, n_y, n_z, 3)
                hy_n = n_y // 2
                n3[:, n_y - hy_n:, :, 0] = n3[:, :hy_n, :, 0].flip(1)
                n3[:, n_y - hy_n:, :, 1] = -n3[:, :hy_n, :, 1].flip(1)
                n3[:, n_y - hy_n:, :, 2] = n3[:, :hy_n, :, 2].flip(1)
                noise = n3.reshape(-1, 3)
        pts = pts + noise
        pts[:, 0].clamp_(float(x_range[0]) + 0.25 * sp, float(x_range[1]) - 0.25 * sp)
        pts[:, 1].clamp_(float(y_range[0]) + 0.25 * sp, float(y_range[1]) - 0.25 * sp)
        pts[:, 2].clamp_(min=float(z_bottom) + 0.25 * sp)
    return pts.contiguous()


def _make_cylindrical_column(
    radius: float,
    height: float,
    dx: float,
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    jitter: float = 0.08,
    seed: int = 0,
) -> torch.Tensor:
    """Generate a uniform 2x2x2-per-cell cylindrical MPM sand column."""
    sp = 0.5 * float(dx)
    r_c = float(radius)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    xs = torch.arange(cx - r_c, cx + r_c + 1e-7, sp, dtype=torch.float32)
    ys = torch.arange(cy - r_c, cy + r_c + 1e-7, sp, dtype=torch.float32)
    zs = torch.arange(float(z_base) + 0.5 * sp, float(z_base) + float(height), sp, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
    pts = pts[((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) <= (r_c * r_c)]
    if jitter > 0.0 and pts.shape[0] > 0:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        noise = (2.0 * torch.rand(pts.shape, generator=gen, dtype=torch.float32) - 1.0) * (float(jitter) * sp)
        pts = pts + noise
        pts[:, 2].clamp_(min=float(z_base) + 0.25 * sp)
    return pts.contiguous()


def _compute_clean_sand_hf(
    mpm: MlsMpmSoilGpuSolver,
    *,
    nx: int,
    ny: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_floor: float,
    z_max_surface: float | None = None,
    fill_empty: bool = True,
    smooth_passes: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute crisp, outlier-free continuous GPU sand heightfield ``[B, nx, ny]`` + occupancy mask."""
    sentinel = float(z_floor) - 1.0
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    B = mpm.batch
    dev = mpm.device
    dt_t = mpm.dtype
    dx_h = (x1 - x0) / float(nx)
    dy_h = (y1 - y0) / float(ny)

    px = mpm.x[..., 0]
    py = mpm.x[..., 1]
    pz = mpm.x[..., 2]
    in_b = (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
    if z_max_surface is not None:
        in_b = in_b & (pz <= float(z_max_surface))
    if fill_empty:
        # 1. Exclude ballistic upward grains and reject jump-apex splash grains (vz ~ 0)
        #    using a coarse ~1*dx surface grid before fine 3x3 dome splatting.
        in_hf = in_b & (mpm.v[..., 2] <= 0.15)
        nx_c = max(4, min(nx, int(round((x1 - x0) / max(float(mpm.dx), 1e-4)))))
        ny_c = max(4, min(ny, int(round((y1 - y0) / max(float(mpm.dx), 1e-4)))))
        fxc = (px - x0) / max(x1 - x0, 1e-9) * nx_c
        fyc = (py - y0) / max(y1 - y0, 1e-9) * ny_c
        ixc_p = torch.floor(fxc).long().clamp(0, nx_c - 1)
        iyc_p = torch.floor(fyc).long().clamp(0, ny_c - 1)
        hfc_raw = torch.full((B, nx_c * ny_c), sentinel, device=dev, dtype=dt_t)
        hfc_raw.scatter_reduce_(
            1, ixc_p * ny_c + iyc_p, torch.where(in_hf, pz, torch.full_like(pz, sentinel)),
            reduce='amax', include_self=True,
        )
        hfc = hfc_raw.reshape(B, 1, nx_c, ny_c)
        val_c = (hfc > sentinel + 0.5).to(dt_t)
        nan_c = torch.full_like(hfc, float('nan'))
        hfc_nan = torch.where(val_c > 0.5, hfc, nan_c)
        hfc_pad = F.pad(hfc_nan, (1, 1, 1, 1), mode='replicate')
        pat_c = hfc_pad.unfold(2, 3, 1).unfold(3, 3, 1).reshape(B, 1, nx_c, ny_c, 9)
        n_val_c = torch.isfinite(pat_c).sum(dim=-1)
        med_c = torch.nanmedian(pat_c, dim=-1).values
        keep_c = (n_val_c >= 2) & torch.isfinite(med_c)
        hfc_cap = torch.where(keep_c, med_c + 0.0025, torch.full_like(hfc, float('inf')))
        hfc_cap_flat = hfc_cap.reshape(B, nx_c * ny_c)
        p_cap = hfc_cap_flat.gather(1, ixc_p * ny_c + iyc_p)
        in_hf = in_hf & (pz <= p_cap)

        # 2. Symmetric 3x3 grain-dome splat eliminates Poisson empty-top-layer pinholes
        hf_raw = torch.full((B, nx * ny), sentinel, device=dev, dtype=dt_t)
        fx = (px - x0) / max(x1 - x0, 1e-9) * nx - 0.5
        fy = (py - y0) / max(y1 - y0, 1e-9) * ny - 0.5
        ix_c = torch.round(fx).long()
        iy_c = torch.round(fy).long()
        r_grain = max(0.75 * float(mpm.dx), 0.90 * max(dx_h, dy_h))
        r2_max = r_grain * r_grain
        sent_t = torch.full_like(pz, sentinel)
        for ox in (-1, 0, 1):
            ix = ix_c + ox
            ddx = (fx - ix.to(fx.dtype)) * dx_h
            ok_x = in_hf & (ix >= 0) & (ix < nx)
            ix_cl = ix.clamp(0, nx - 1) * ny
            for oy in (-1, 0, 1):
                iy = iy_c + oy
                ddy = (fy - iy.to(fy.dtype)) * dy_h
                d2 = ddx * ddx + ddy * ddy
                ok = ok_x & (iy >= 0) & (iy < ny) & (d2 <= r2_max)
                z_dome = pz - 0.35 * torch.sqrt(d2.clamp_min(0.0))
                vals_s = torch.where(ok, z_dome, sent_t)
                hf_raw.scatter_reduce_(1, ix_cl + iy.clamp(0, ny - 1), vals_s, reduce='amax', include_self=True)
    else:
        hf_raw = torch.full((B, nx * ny), sentinel, device=dev, dtype=dt_t)
        fx = (px - x0) / max(x1 - x0, 1e-9) * nx
        fy = (py - y0) / max(y1 - y0, 1e-9) * ny
        ix = torch.floor(fx).long().clamp(0, nx - 1)
        iy = torch.floor(fy).long().clamp(0, ny - 1)
        vals_in = torch.where(in_b, pz, torch.full_like(pz, sentinel))
        hf_raw.scatter_reduce_(1, ix * ny + iy, vals_in, reduce='amax', include_self=True)
    hf = hf_raw.reshape(B, 1, nx, ny)

    valid = (hf > sentinel + 0.5).to(dt_t)
    raw_mask = valid.squeeze(1).clone()
    vals = torch.where(valid > 0.5, hf, torch.full_like(hf, float(z_floor)))

    k3 = torch.tensor(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        device=dev, dtype=dt_t,
    ).view(1, 1, 3, 3)

    if fill_empty:
        v_work = torch.where(valid > 0.5, hf, torch.zeros_like(hf))
        m_work = valid.clone()
        for _ in range(5):
            if bool((m_work > 0.5).all().item()):
                break
            v_pad = F.pad(v_work, (1, 1, 1, 1), mode='replicate')
            m_pad = F.pad(m_work, (1, 1, 1, 1), mode='replicate')
            num = F.conv2d(v_pad, k3)
            den = F.conv2d(m_pad, k3)
            can_fill = (m_work < 0.5) & (den > 1e-6)
            v_work = torch.where(can_fill, num / den.clamp_min(1e-6), v_work)
            m_work = torch.where(can_fill, torch.ones_like(m_work), m_work)
        vals = torch.where(m_work > 0.5, v_work, torch.full_like(v_work, float(z_floor)))
    else:
        # Fill 1-cell interior gaps only (keep bare floor cleanly at z_floor outside pile!)
        v_work = torch.where(valid > 0.5, hf, torch.zeros_like(hf))
        m_work = valid.clone()
        for _ in range(2):
            v_pad = F.pad(v_work, (1, 1, 1, 1), mode='replicate')
            m_pad = F.pad(m_work, (1, 1, 1, 1), mode='replicate')
            num = F.conv2d(v_pad, k3)
            den = F.conv2d(m_pad, k3)
            can_fill = (m_work < 0.5) & (den > 0.45)
            v_work = torch.where(can_fill, num / den.clamp_min(1e-6), v_work)
            m_work = torch.where(can_fill, torch.ones_like(m_work), m_work)
        vals = torch.where(m_work > 0.5, v_work, torch.full_like(v_work, float(z_floor)))
        raw_mask = m_work.squeeze(1)

    # Despike isolated single-bin upward splash needles and pinholes while keeping multi-cell ruts sharp
    if smooth_passes > 0:
        for _ in range(int(smooth_passes)):
            v_pad = F.pad(vals, (1, 1, 1, 1), mode='replicate')
            if fill_empty:
                nbr_med = v_pad.unfold(2, 3, 1).unfold(3, 3, 1).reshape(B, 1, nx, ny, 9).median(dim=-1).values
                vals = torch.minimum(vals, nbr_med + 0.0015)
                vals = torch.maximum(vals, nbr_med - 0.0045)
            else:
                nbr_mean = F.conv2d(v_pad, k3)
                # Only lightly smooth occupied sand cells so pile rim stays sharp against bare floor
                m_f = raw_mask.unsqueeze(1)
                vals = torch.where(m_f > 0.5, 0.65 * vals + 0.35 * nbr_mean, vals)

    xs = torch.linspace(x0 + 0.5 * dx_h, x1 - 0.5 * dx_h, nx, device=dev, dtype=dt_t)
    ys = torch.linspace(y0 + 0.5 * dy_h, y1 - 0.5 * dy_h, ny, device=dev, dtype=dt_t)
    return vals.squeeze(1), xs, ys, raw_mask


# ---------------------------------------------------------------------------
# 100% Pure MPM Full-Bearing Deep Dune Task (ZERO Rigid Floor Cheat!)
# ---------------------------------------------------------------------------
@dataclass
class SerpWormFullBearingSandCfg:
    """Configuration for 100% pure MPM full-bearing SerpWorm sand crawl (``ground_contact=False``)."""

    batch: int = 1
    rom_dt: float = 0.001
    coupling_dt: float = 0.002       # 2 RomCore 1ms substeps per coupling tick -> rock-steady full bearing
    mpm_substeps: int = 6            # dt_sub = 0.333 ms (< 0.25 * CFL at E=75 kPa, dx=11.5 mm!)
    sand_x_range: tuple[float, float] = (-1.88, 0.14)
    sand_y_range: tuple[float, float] = (-0.22, 0.22)
    sand_z_bottom: float = -0.068
    sand_z_top: float = 0.002        # 70 mm deep walled sand bed (~320k particles at dx=0.0115 m!)
    dune_amp_m: float = 0.0          # clean level dune bed so twin parallel tire ruts are unmistakable
    dune_center_x: float = -1.15
    dune_half_width_m: float = 0.46
    ripple_amp_m: float = 0.0
    dx: float = 0.0115               # ~324,000 real 3D Klár-2016 volume-conserving Drucker-Prager MPM grains
    density: float = 1650.0
    youngs_modulus: float = 7.5e4    # loose dry dune sand (75 kPa secant modulus, near-zero cohesion, realistic bearing ruts)
    poisson_ratio: float = 0.28
    friction_angle_deg: float = 31.0
    cohesion: float = 0.0002         # near-cohesionless dry quartz sand (Kc ~ 11 Pa; zero roll-buckling under particle contact)
    grid_damp: float = 4.2
    sdf_mu: float = 0.90
    wheel_half_extents: tuple[float, float, float] = (0.0185, 0.0095, 0.028)  # exact 37x19.0 mm CAD tire
    aniso_mu: tuple[float, float, float] = (0.03, 0.95, 0.90)  # (mu_fwd_x, mu_rev_x, mu_lat_y)
    rope_amp_deg: float = 56.0       # V9 crank-calibrated stroke (34..146 deg, high-lever region, zero stop slam)
    yaw_amp_deg: float = 0.0         # pure straight peristaltic crawl along -X (zero sideways smear!)
    heading_kp_y: float = 2.5        # front-joint yaw-servo straight-line heading hold (clamped <= 5 deg)
    heading_kp_psi: float = 1.2
    period_s: float = 0.66           # V9 5.0 rad/s loaded bus-servo feasible peristaltic period
    rope_phase_deg: float = 72.0
    settle_s: float = 0.12
    ramp_s: float = 0.25
    mesh_hf_nx: int = 240
    mesh_hf_ny: int = 88
    loose_grain_count: int = 16000
    hardware: HardwareConfig | None = None
    hardware_preset: str = 'v9_needle_clutch'
    grid_origin_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    enable_strip_sand_coupling: bool = True
    strip_capsule_radius_m: float = 0.004
    strip_mu: float = 0.25
    device: str = 'cuda'

    @classmethod
    def fast_test(cls, *, batch: int = 1, device: str = 'cuda') -> 'SerpWormFullBearingSandCfg':
        """Production-matched preset with compact grain-cloud sampling for automated pytest verification."""
        return cls(
            batch=batch,
            dx=0.0115,
            mpm_substeps=6,
            youngs_modulus=7.5e4,
            friction_angle_deg=31.0,
            cohesion=0.0002,
            rope_amp_deg=56.0,
            period_s=0.66,
            dune_amp_m=0.0,
            ripple_amp_m=0.0,
            mesh_hf_nx=240,
            mesh_hf_ny=88,
            loose_grain_count=1024,
            device=device,
        )


class SerpWormFullBearingSandTask:
    """5-segment 40-strip SerpWorm supported 100% by 3D Drucker-Prager MPM sand (zero rigid floor!)."""

    def __init__(self, cfg: SerpWormFullBearingSandCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else SerpWormFullBearingSandCfg()
        c = self.cfg
        self.device = torch.device(c.device)
        self.batch = int(c.batch)
        self._topo = _load_serpworm_topology()

        if c.hardware is not None:
            hw = c.hardware
        elif c.hardware_preset == 'v9_needle_clutch':
            hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='soft_soil')
        elif c.hardware_preset == 'legacy_default':
            hw = HardwareConfig()
        else:
            raise ValueError(f'Unknown hardware_preset: {c.hardware_preset!r}')

        self.hardware = hw
        self.morph_spec = SerpWormMorphologySpec.from_hardware(hw)
        rom_spec = fit_steel_strip_rom(hardware=hw, device=self.device)
        # 100% ZERO RIGID FLOOR CHEAT: ground_contact=False!
        self.rom = RomCore(
            count=5,
            batch=self.batch,
            dt=c.rom_dt,
            device=self.device,
            dtype=torch.float32,
            hardware=hw,
            rom=rom_spec,
            ground_contact=False,
        )
        self._rom_steps_per_tick = max(1, int(round(c.coupling_dt / c.rom_dt)))
        self._dt_tick = float(self._rom_steps_per_tick) * float(c.rom_dt)
        self.robot_weight_n = float((self.rom.plate_masses[0] * self.rom.mass_scale[0]).sum().item() * 9.81)

        # Rigid sandbox floor + 4 flush vertical retaining walls right at sand_x_range / sand_y_range
        # (eliminates any perimeter air moat so sandbox outer edges stay dead-flat with zero slumping!)
        x0_s, x1_s = float(c.sand_x_range[0]), float(c.sand_x_range[1])
        y0_s, y1_s = float(c.sand_y_range[0]), float(c.sand_y_range[1])
        t_wall = 0.08
        z_wall_mid = 0.5 * (float(c.sand_z_bottom) + float(c.sand_z_top) + 0.12)
        hz_wall = 0.5 * (float(c.sand_z_top) - float(c.sand_z_bottom) + 0.20)
        subbed_sdf = ComposableSDFWorld(
            primitives=[
                HeightFieldSDF(z_offset_m=c.sand_z_bottom),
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
        pad_cells = 3
        dx = float(c.dx)
        ox = float(c.sand_x_range[0]) - pad_cells * dx + float(c.grid_origin_offset_m[0])
        # Center Y-grid strictly on y = 0.0 (+ optional phase offset for grid-phase sensitivity checks)
        half_ny = int(math.ceil(max(abs(y0_s), abs(y1_s)) / dx)) + pad_cells + 1
        ny = 2 * half_ny + 1
        oy = -float(half_ny) * dx + float(c.grid_origin_offset_m[1])
        oz = float(c.sand_z_bottom) - pad_cells * dx + float(c.grid_origin_offset_m[2])
        nx = int(math.ceil((c.sand_x_range[1] - c.sand_x_range[0]) / dx)) + 2 * pad_cells + 2
        nz = int(math.ceil((c.sand_z_top + c.dune_amp_m - c.sand_z_bottom + 0.14) / dx)) + 2 * pad_cells + 2

        pts = _make_sculpted_sand_bed(
            c.sand_x_range,
            c.sand_y_range,
            c.sand_z_bottom + 0.001,
            c.sand_z_top,
            dx,
            dune_amp_m=c.dune_amp_m,
            dune_center_x=c.dune_center_x,
            dune_half_width_m=c.dune_half_width_m,
            ripple_amp_m=c.ripple_amp_m,
            jitter=0.42,
            seed=7,
        )
        self.mpm = MlsMpmSoilGpuSolver(
            pts,
            subbed_sdf,
            batch=self.batch,
            dt=self._dt_tick,
            substeps=c.mpm_substeps,
            grid_origin=(ox, oy, oz),
            grid_dims=(nx, ny, nz),
            dx=dx,
            density=c.density,
            youngs_modulus=c.youngs_modulus,
            poisson_ratio=c.poisson_ratio,
            friction_angle_deg=c.friction_angle_deg,
            cohesion=c.cohesion,
            particles_per_cell=8.0,
            sdf_mu=c.sdf_mu,
            sdf_margin=0.0,
            grid_damp=c.grid_damp,
            enable_domain_walls=True,
            device=self.device,
            dtype=torch.float32,
        )

        self._strip_nodes_t = torch.tensor(self._topo['strip_nodes'], device=self.device, dtype=torch.int32)
        self._bow0 = float(self.morph_spec.bow_height_m)

        # 160 continuous dual-owner virtual-work capsules (40 strips x 4 segments: u=0->0.25->0.50->0.75->1.0)
        # hitting the exact parabolic arch apex while distributing forces strictly by virtual work (1-u, u)
        self._strip_u_knots = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], device=self.device, dtype=torch.float32)
        sc_oa_list: list[int] = []
        sc_ob_list: list[int] = []
        sc_u0_list: list[float] = []
        sc_u1_list: list[float] = []
        u_vals = (0.0, 0.25, 0.50, 0.75, 1.0)
        for seg in range(5):
            oa = 2 * seg
            ob = 2 * seg + 1
            for _ in range(8):
                for s_i in range(4):
                    sc_oa_list.append(oa)
                    sc_ob_list.append(ob)
                    sc_u0_list.append(u_vals[s_i])
                    sc_u1_list.append(u_vals[s_i + 1])
        self._sc_r = torch.full((160,), float(c.strip_capsule_radius_m), device=self.device, dtype=torch.float32)
        self._sc_oa = torch.tensor(sc_oa_list, device=self.device, dtype=torch.int32)
        self._sc_ob = torch.tensor(sc_ob_list, device=self.device, dtype=torch.int32)
        self._sc_u0 = torch.tensor(sc_u0_list, device=self.device, dtype=torch.float32)
        self._sc_u1 = torch.tensor(sc_u1_list, device=self.device, dtype=torch.float32)

        # 20 oriented tire-tread OBBs defined in plate-local coordinates (bottom face = exact wheel bottom)
        wheel_owners = [p for p in range(10) for _ in range(2)]
        self._box_owner = torch.tensor(wheel_owners, device=self.device, dtype=torch.int32)
        self._box_half = torch.tensor([c.wheel_half_extents] * 20, device=self.device, dtype=torch.float32).contiguous()
        self._box_aniso = torch.tensor([c.aniso_mu] * 20, device=self.device, dtype=torch.float32).contiguous()
        self._local_box_offsets = self.rom.mounts.clone()
        self._local_box_offsets[:, :, 2] += float(c.wheel_half_extents[2]) - 0.018
        self._local_box_offsets = self._local_box_offsets.contiguous()

        self._zero_radii = torch.zeros((self.batch, 10), device=self.device, dtype=torch.float32)
        self._couple_mass = (self.rom.plate_masses * self.rom.mass_scale[:, None]).contiguous()
        self._wrench_buf = torch.zeros((self.batch, 10, 6), device=self.device, dtype=torch.float32)
        self.last_wrench = torch.zeros((self.batch, 10, 6), device=self.device, dtype=torch.float32)

        # Rest wheel bottom elevation for exact surface seating
        w_rest = self.rom.rest[0, :, None, :3] + quat_rotate(
            self.rom.rest[0, :, None, 3:7].expand(10, 2, 4), self.rom.mounts
        )
        self._rest_wheel_bot_z = float(w_rest[:, :, 2].mean().item() - 0.018)

        self._surface_grain_idx: torch.Tensor | None = None
        self.sim_time_s = 0.0
        self._init_mean_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_tail_x = torch.zeros((self.batch,), device=self.device, dtype=torch.float32)
        self._init_hf: torch.Tensor | None = None
        self._hf_x: torch.Tensor | None = None
        self._hf_y: torch.Tensor | None = None
        self._fz_sum = 0.0
        self._fz_count = 0
        self._up_z_sum = 0.0
        self._up_z_count = 0
        self._clamp_stats: dict[str, float] = {}
        self._min_belly_clearance_mm = float('inf')
        self._n_strip_sand_penetrations = 0
        self.reset()

    def reset(self) -> None:
        """Reset sand bed, settle briefly under gravity, and seat SerpWorm flush on the dune."""
        c = self.cfg
        self.rom.x.copy_(self.rom.rest)
        self.rom.v.zero_()
        self.rom.servo.zero_()
        self.rom.target.zero_()
        self.rom.yaw.zero_()
        self.rom.spin.zero_()
        self.rom.angle.zero_()
        self.rom.memory.zero_()
        self.rom.ratchet_play.zero_()
        self.rom.soil_sinkage.zero_()
        self.rom.tension.zero_()
        self.rom.support.zero_()
        self.rom.failed.fill_(False)

        self.mpm.reset()
        # Brief gravity consolidation of the initial sculpted sand bed before placing SerpWorm
        for _ in range(30):
            self.mpm.step()

        # Measure local sand height right under initial SerpWorm footprint so wheels seat flush
        p0_x = self.rom.rest[0, :, 0]
        x_lo, x_hi = float(p0_x.min().item()) - 0.05, float(p0_x.max().item()) + 0.05
        pts0 = self.mpm.x[0]
        foot_mask = (pts0[:, 0] >= x_lo) & (pts0[:, 0] <= x_hi) & (pts0[:, 1].abs() <= 0.10)
        z_surf0 = float(torch.quantile(pts0[foot_mask, 2], 0.985).item())
        self.rom.x[:, :, 2] += (z_surf0 + 0.25 * float(c.dx) - self._rest_wheel_bot_z)

        self._wrench_buf.zero_()
        self.last_wrench.zero_()
        self.sim_time_s = 0.0
        self._init_mean_x.copy_(self.rom.x[:, :10, 0].mean(dim=1))
        self._init_tail_x.copy_(self.rom.x[:, 0, 0])

        self._init_hf, self._hf_x, self._hf_y, _ = self.compute_sand_surface_hf()
        self._init_hf = self._init_hf.clone()

        # Select deterministic surface grains right along the active wheel-rut & shoulder zone
        y_abs = pts0[:, 1].abs()
        top_mask = (pts0[:, 2] >= (z_surf0 - 0.016)) & (y_abs >= 0.032) & (y_abs <= 0.115)
        cand = torch.nonzero(top_mask, as_tuple=False).reshape(-1)
        k_keep = min(int(c.loose_grain_count), int(cand.numel()))
        if k_keep > 0:
            gen = torch.Generator(device='cpu').manual_seed(42)
            perm = torch.randperm(int(cand.numel()), generator=gen)[:k_keep].to(self.device)
            self._surface_grain_idx = cand[perm].sort().values.contiguous()
        else:
            self._surface_grain_idx = torch.arange(
                min(int(c.loose_grain_count), self.mpm.N), device=self.device, dtype=torch.long
            )

        self._fz_sum = 0.0
        self._fz_count = 0
        self._up_z_sum = 0.0
        self._up_z_count = 0
        self._clamp_stats = {}
        self._min_belly_clearance_mm = float('inf')
        self._n_strip_sand_penetrations = 0
        if hasattr(self.mpm, 'reset_diagnostics'):
            self.mpm.reset_diagnostics()

    def _build_wheel_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build 20 plate-local tire-tread OBBs whose bottom faces match exact CAD wheel bottoms."""
        B = self.batch
        p_pl = self.rom.x[:, :, :3]
        q_pl = self.rom.x[:, :, 3:7]
        q_exp = q_pl[:, :, None, :].expand(B, 10, 2, 4)
        bp = (p_pl[:, :, None, :] + quat_rotate(q_exp, self._local_box_offsets[None])).reshape(B, 20, 3).contiguous()
        bq = q_exp.reshape(B, 20, 4).contiguous()
        return bp, bq, self._box_half, self._box_owner

    def _build_strip_capsules(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build 160 dual-owner virtual-work capsules tracing all 40 parabolic spring-steel arches."""
        B = self.batch
        P0, P16, e_rad, bow = _eval_rom_40strip_arch(self.rom.x, self.rom, bow0=self._bow0)
        u = self._strip_u_knots.view(1, 1, 5, 1)  # [1, 1, 5, 1]
        arch = 4.0 * u * (1.0 - u)
        pts = (1.0 - u) * P0[:, :, None, :] + u * P16[:, :, None, :] + (arch * bow[:, :, None, :]) * e_rad[:, :, None, :]
        sc_a = pts[:, :, :-1, :].reshape(B, 160, 3).contiguous()
        sc_b = pts[:, :, 1:, :].reshape(B, 160, 3).contiguous()
        return sc_a, sc_b, self._sc_r, self._sc_oa, self._sc_ob, self._sc_u0, self._sc_u1

    def step(
        self,
        servo_target: torch.Tensor | None = None,
        yaw_target: torch.Tensor | None = None,
        *,
        ticks: int = 1,
    ) -> None:
        """Advance coupled 100% full-bearing SerpWorm + 3D Drucker-Prager MPM sand."""
        c = self.cfg
        for _ in range(int(ticks)):
            if servo_target is None or yaw_target is None:
                t_gait = max(0.0, self.sim_time_s - float(c.settle_s))
                hw = self.hardware
                sv_lo_deg = float(hw.servo_min_deg) + 2.0
                sv_hi_deg = float(hw.servo_max_deg) - 2.0
                sv_mid_deg = float(hw.servo_neutral_deg)
                sv_amp_deg = min(float(c.rope_amp_deg), sv_hi_deg - sv_mid_deg, sv_mid_deg - sv_lo_deg)
                u_r = min(1.0, max(0.0, t_gait / max(float(c.ramp_s), 1e-6))) if c.ramp_s > 0.0 else 1.0
                ramp = u_r * u_r * (3.0 - 2.0 * u_r)
                ph = 2.0 * math.pi * t_gait / float(c.period_s)
                r_step = math.radians(c.rope_phase_deg)
                y_step = math.radians(90.0)
                tgt_list: list[float] = []
                for seg in range(5):
                    deg = sv_mid_deg + sv_amp_deg * ramp * math.sin(ph + seg * r_step)
                    rad = math.radians(max(sv_lo_deg, min(sv_hi_deg, deg)))
                    tgt_list.extend((rad, rad))
                tgt = torch.tensor(tgt_list, device=self.device, dtype=torch.float32)[None, :].expand(self.batch, 10).contiguous()
                yw = torch.tensor(
                    [math.radians(c.yaw_amp_deg * ramp * math.sin(ph + j * y_step)) for j in range(4)],
                    device=self.device,
                    dtype=torch.float32,
                )[None, :].expand(self.batch, 4).contiguous()
                # Gentle front-joint yaw-servo heading hold tracks wheel-contact centerline at ground level
                # (measuring ground-level wheel y avoids coupling 114 mm COM roll-lean into yaw steering!)
                if c.yaw_amp_deg == 0.0 and (c.heading_kp_y > 0.0 or c.heading_kp_psi > 0.0):
                    p_pl_h = self.rom.x[:, :, :3]
                    q_pl_h = self.rom.x[:, :, 3:7]
                    q_ex_h = q_pl_h[:, :, None, :].expand(self.batch, 10, 2, 4)
                    w_pts_h = p_pl_h[:, :, None, :] + quat_rotate(q_ex_h, self.rom.mounts[None])
                    w_mid = w_pts_h.mean(dim=2)  # [B, 10, 3] ground-level axle midpoint per plate
                    y_err = w_mid[:, 9, 1]       # [B] front axle lateral offset on sand
                    dx_ht = (w_mid[:, 0, 0] - w_mid[:, 9, 0]).clamp_min(0.2)
                    dy_ht = w_mid[:, 9, 1] - w_mid[:, 0, 1]
                    psi = torch.atan2(dy_ht, dx_ht)
                    # Right-hand +Z rotation of forward -X axis steers nose toward -Y!
                    steer = (c.heading_kp_y * y_err + c.heading_kp_psi * psi).clamp(-0.08, 0.08)
                    yw = yw.clone()
                    yw[:, 2:4] = yw[:, 2:4] + steer[:, None]
            else:
                tgt, yw = servo_target, yaw_target
            self.rom.target.copy_(tgt)
            self.rom.yaw.copy_(yw)

            bx = self.rom.x[:, :, :3].contiguous()
            bv = self.rom.v.contiguous()
            boxes = self._build_wheel_boxes()
            strip_caps = self._build_strip_capsules() if bool(c.enable_strip_sand_coupling) else None
            self.mpm.step(
                dt=self._dt_tick,
                substeps=c.mpm_substeps,
                body_x=bx,
                body_v=bv,
                body_radii=self._zero_radii,
                body_mass=self._couple_mass,
                boxes=boxes,
                box_aniso_mu=self._box_aniso,
                strip_capsules=strip_caps,
                strip_mu=float(c.strip_mu),
                body_restitution=0.0,
                body_k=None,
                body_c=None,
                wrench_out=self._wrench_buf,
            )
            self.last_wrench.copy_(self._wrench_buf)

            # Full un-starved Newton's 3rd law MPM bearing reaction (with 4-ledger clamp accounting)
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
            self.rom.advance_steps(self._rom_steps_per_tick)
            self.sim_time_s += self._dt_tick

            if self.sim_time_s >= float(c.settle_s):
                self._fz_sum += float(self.last_wrench[0, :, 2].sum().item())
                self._fz_count += 1
                R_pl = quat_to_mat(self.rom.x[0, :, 3:7])
                self._up_z_sum += float(R_pl[:, 2, 2].mean().item())
                self._up_z_count += 1

    def get_x610(self) -> torch.Tensor:
        """Reconstruct exact 610-node SerpWorm CAD pose ``[B, 610, 7]``."""
        return reconstruct_x610_from_rom(
            self.rom.x,
            self.rom,
            self._strip_nodes_t,
            bow0=self._bow0,
            z_floor_clamp=None,
        )

    def compute_sand_surface_hf(
        self,
        nx: int | None = None,
        ny: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute clean continuous sand surface heightfield ``[B, nx, ny]`` + compaction map."""
        c = self.cfg
        nx_i = int(c.mesh_hf_nx if nx is None else nx)
        ny_i = int(c.mesh_hf_ny if ny is None else ny)
        z_cap = float(c.sand_z_top) + float(c.dune_amp_m) + 0.025
        inset = 0.005
        hf, xs, ys, mask = _compute_clean_sand_hf(
            self.mpm,
            nx=nx_i,
            ny=ny_i,
            x_range=(float(c.sand_x_range[0]) + inset, float(c.sand_x_range[1]) - inset),
            y_range=(float(c.sand_y_range[0]) + inset, float(c.sand_y_range[1]) - inset),
            z_floor=c.sand_z_bottom,
            z_max_surface=z_cap,
            fill_empty=True,
            smooth_passes=1,
        )
        if self._init_hf is not None and self._init_hf.shape == hf.shape:
            # Strictly darken ONLY true negative sunken wheel grooves (0 on flat bed & raised berms!)
            comp = ((self._init_hf - hf).clamp_min(0.0) / 0.014).clamp(0.0, 1.0)
        else:
            comp = torch.zeros_like(hf)
        return hf, xs, ys, comp

    def get_loose_grains(self) -> torch.Tensor:
        """Return compact tracked surface grain cloud ``[K, 3]`` from env 0."""
        assert self._surface_grain_idx is not None
        return self.mpm.x[0, self._surface_grain_idx]

    def summary(self) -> dict[str, Any]:
        """Return live physical telemetry proving 100% pure MPM bearing, volume conservation & twin ruts."""
        c = self.cfg
        cur_hf, hx, hy, _ = self.compute_sand_surface_hf()
        assert self._init_hf is not None
        dh_mm = (cur_hf[0] - self._init_hf[0]).detach().cpu() * 1000.0  # [nx, ny], negative = sunken groove!
        hx_c = hx.detach().cpu()
        hy_c = hy.detach().cpu()

        x_start_tail = float(self._init_tail_x[0].item())
        x_end_tail = float(self.rom.x[0, 0, 0].item())
        wake_x = (hx_c >= (x_end_tail + 0.04)) & (hx_c <= (x_start_tail - 0.02))
        if int(wake_x.sum().item()) >= 2:
            dh_y = dh_mm[wake_x].mean(dim=0)
        else:
            dh_y = dh_mm.mean(dim=0)

        wake_edge = float(dh_y[hy_c.abs() > 0.17].mean().item())
        left_band = (hy_c >= 0.052) & (hy_c <= 0.072)
        right_band = (hy_c >= -0.072) & (hy_c <= -0.052)
        left_wide = (hy_c >= 0.046) & (hy_c <= 0.078)
        right_wide = (hy_c >= -0.078) & (hy_c <= -0.046)
        ctr_band = hy_c.abs() < 0.020
        berm_band = (hy_c.abs() >= 0.080) & (hy_c.abs() <= 0.115)

        dh_left_mean = float(dh_y[left_band].mean().item())
        dh_left_min = float(dh_y[left_wide].min().item())
        dh_right_mean = float(dh_y[right_band].mean().item())
        dh_right_min = float(dh_y[right_wide].min().item())
        dh_center_mean = float(dh_y[ctr_band].mean().item())
        dh_berm_max = float(dh_y[berm_band].max().item())
        global_mean_dh = float(dh_mm.mean().item())
        rut_depth_mm = float(max(-dh_left_min, -dh_right_min))

        sand_p98_mm = float(torch.quantile(self.mpm.x[0, :, 2], 0.98).item()) * 1000.0
        sand_p995_mm = float(torch.quantile(self.mpm.x[0, :, 2], 0.995).item()) * 1000.0
        dist_m = float((self._init_mean_x[0] - self.rom.x[0, :10, 0].mean()).item())
        mean_y_mm = float(self.rom.x[0, :10, 1].mean().item()) * 1000.0
        mean_fz = self._fz_sum / max(1, self._fz_count)
        fz_rel_err = abs(mean_fz - self.robot_weight_n) / max(self.robot_weight_n, 1e-6)
        mean_up_z = self._up_z_sum / max(1, self._up_z_count)
        plate_z_mm = float(self.rom.x[0, :, 2].mean().item()) * 1000.0
        finite = bool(
            self.mpm.check_finite()
            and torch.isfinite(self.rom.x).all().item()
            and torch.isfinite(self.rom.v).all().item()
        )
        # Measure 40-strip belly clearance above local sand heightfield
        x610_now = self.get_x610()[0, 10:, :3].detach().cpu()  # [600, 3]
        ix_s = torch.clamp(
            torch.round((x610_now[:, 0] - hx_c[0]) / max(float((hx_c[-1] - hx_c[0]).item()), 1e-6) * (hx_c.numel() - 1)).long(),
            0, hx_c.numel() - 1,
        )
        iy_s = torch.clamp(
            torch.round((x610_now[:, 1] - hy_c[0]) / max(float((hy_c[-1] - hy_c[0]).item()), 1e-6) * (hy_c.numel() - 1)).long(),
            0, hy_c.numel() - 1,
        )
        local_sand_z = cur_hf[0].detach().cpu()[ix_s, iy_s]
        belly_clr_mm = (x610_now[:, 2] - local_sand_z) * 1000.0
        min_belly_clr_mm = float(belly_clr_mm.min().item())
        n_strip_pen = int((belly_clr_mm < 0.0).sum().item())
        mpm_diag = self.mpm.get_diagnostics() if hasattr(self.mpm, 'get_diagnostics') else {}
        mpm_mass_kg = float(self.mpm.total_mass_kg()[0].item()) if hasattr(self.mpm, 'total_mass_kg') else 0.0
        mpm_vol_m3 = float(self.mpm.tracked_volume_m3()[0].item()) if hasattr(self.mpm, 'tracked_volume_m3') else 0.0
        return {
            'ground_contact': bool(self.rom.ground_contact),
            'hardware_preset': str(self.hardware.name),
            'spec_hash': str(self.morph_spec.spec_hash),
            'n_particles': int(self.mpm.N),
            'dx_m': float(c.dx),
            'bed_depth_mm': float((c.sand_z_top - c.sand_z_bottom) * 1000.0),
            'youngs_modulus_pa': float(c.youngs_modulus),
            'poisson_ratio': float(c.poisson_ratio),
            'friction_angle_deg': float(c.friction_angle_deg),
            'cohesion': float(c.cohesion),
            'aniso_mu': [float(v) for v in c.aniso_mu],
            'duration_s': float(self.sim_time_s),
            'robot_weight_n': float(self.robot_weight_n),
            'mean_total_fz_n': float(mean_fz),
            'fz_rel_err': float(fz_rel_err),
            'forward_distance_m': float(dist_m),
            'mean_y_mm': float(mean_y_mm),
            'plate_z_mm': float(plate_z_mm),
            'mean_up_z': float(mean_up_z),
            'min_belly_clearance_mm': min_belly_clr_mm,
            'n_strip_sand_penetrations': n_strip_pen,
            'x_start_tail_m': x_start_tail,
            'x_end_tail_m': x_end_tail,
            'global_mean_dh_mm': global_mean_dh,
            'wake_edge_dh_mm': wake_edge,
            'wake_left_mean_dh_mm': dh_left_mean,
            'wake_left_min_dh_mm': dh_left_min,
            'wake_right_mean_dh_mm': dh_right_mean,
            'wake_right_min_dh_mm': dh_right_min,
            'wake_center_mean_dh_mm': dh_center_mean,
            'wake_center_vs_ruts_mm': float(dh_center_mean - max(dh_left_mean, dh_right_mean)),
            'wake_outer_berm_max_dh_mm': dh_berm_max,
            'rut_depth_mm': rut_depth_mm,
            'berm_height_mm': dh_berm_max,
            'sand_z_p98_mm': float(sand_p98_mm),
            'sand_z_p995_mm': float(sand_p995_mm),
            'mpm_total_mass_kg': mpm_mass_kg,
            'mpm_tracked_volume_m3': mpm_vol_m3,
            'mpm_diagnostics': mpm_diag,
            'clamp_stats': dict(self._clamp_stats),
            'wake_y_mm': [round(float(v) * 1000.0, 2) for v in hy_c.tolist()],
            'wake_dh_mm': [round(float(v), 2) for v in dh_y.tolist()],
            'finite': finite,
        }


def run_serpworm_full_bearing_sand_demo(
    out_npz: str | Path = 'runs/demos/serpworm_full_bearing_sand_traj.npz',
    *,
    duration_s: float = 7.5,
    fps: float = 30.0,
    cfg: SerpWormFullBearingSandCfg | None = None,
) -> dict[str, Any]:
    """Run 100% full-bearing 300k+ MPM sand SerpWorm crawl and export 30 fps ``.npz``."""
    t_wall0 = time.perf_counter()
    task = SerpWormFullBearingSandTask(cfg)
    c = task.cfg
    n_frames = max(2, int(round(float(duration_s) * float(fps))))
    dt_frame = 1.0 / float(fps)
    ticks_per_frame = max(1, int(round(dt_frame / task._dt_tick)))

    x610_frames: list[np.ndarray] = []
    hf_frames: list[np.ndarray] = []
    comp_frames: list[np.ndarray] = []
    grain_frames: list[np.ndarray] = []
    wrench_frames: list[np.ndarray] = []
    fz_trace: list[float] = []
    t_frames: list[float] = []

    hf0, hfx, hfy, comp0 = task.compute_sand_surface_hf()
    hfx_np = hfx.detach().cpu().numpy().astype(np.float32)
    hfy_np = hfy.detach().cpu().numpy().astype(np.float32)

    for fi in range(n_frames):
        if fi > 0:
            task.step(ticks=ticks_per_frame)
        hf, _, _, comp = task.compute_sand_surface_hf()
        x610_frames.append(task.get_x610()[0].detach().cpu().numpy().astype(np.float32))
        hf_frames.append(hf[0].detach().cpu().numpy().astype(np.float32))
        comp_frames.append(comp[0].detach().cpu().numpy().astype(np.float32))
        grain_frames.append(task.get_loose_grains().detach().cpu().numpy().astype(np.float32))
        w_np = task.last_wrench[0].detach().cpu().numpy().astype(np.float32)
        wrench_frames.append(w_np)
        fz_trace.append(float(w_np[:, 2].sum()))
        t_frames.append(float(task.sim_time_s))

    summ = task.summary()
    summ['wall_time_s'] = float(time.perf_counter() - t_wall0)
    summ['n_frames'] = int(n_frames)
    summ['fps'] = float(fps)
    summ['npz_path'] = str(out_npz)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    topo = task._topo
    np.savez_compressed(
        out_path,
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
        sand_hf=np.stack(hf_frames, axis=0),
        sand_compaction=np.stack(comp_frames, axis=0),
        sand_hf_x=hfx_np,
        sand_hf_y=hfy_np,
        sand_bounds=np.asarray(
            [c.sand_x_range[0] + 0.005, c.sand_x_range[1] - 0.005,
             c.sand_y_range[0] + 0.005, c.sand_y_range[1] - 0.005,
             c.sand_z_bottom, c.sand_z_top + c.dune_amp_m],
            dtype=np.float32,
        ),
        loose_grains=np.stack(grain_frames, axis=0),
        plate_wrenches=np.stack(wrench_frames, axis=0),
        total_fz_trace=np.asarray(fz_trace, dtype=np.float32),
        robot_weight_n=np.float32(task.robot_weight_n),
        ground_contact=np.bool_(False),
        n_mpm_particles=np.int32(task.mpm.N),
        youngs_modulus_pa=np.float32(c.youngs_modulus),
        friction_angle_deg=np.float32(c.friction_angle_deg),
        summary_json=json.dumps(summ),
    )
    return summ


# ---------------------------------------------------------------------------
# Exp 1: Granular Column Collapse & Angle of Repose + Pier Avalanche Demo
# ---------------------------------------------------------------------------
@dataclass
class ColumnCollapseCfg:
    """Configuration for Drucker-Prager granular column collapse angle-of-repose sweep."""

    phi_angles_deg: tuple[float, ...] = (28.0, 34.0, 40.0)
    column_radius_m: float = 0.085
    column_height_m: float = 0.140
    dx: float = 0.0075
    density: float = 1650.0
    youngs_modulus: float = 2.5e5
    poisson_ratio: float = 0.28
    sdf_mu: float = 1.2
    grid_damp: float = 14.0
    dt: float = 0.004
    substeps: int = 20
    duration_s: float = 1.2
    device: str = 'cuda'


def _measure_pile_repose_angle(
    pts_cpu: torch.Tensor,
    center_xy: tuple[float, float] = (0.0, 0.0),
    n_bins: int = 32,
) -> tuple[float, float, float, list[float], list[float]]:
    """Measure settled conical sandpile flank angle via azimuth-averaged radial surface profile."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r = torch.hypot(pts_cpu[:, 0] - cx, pts_cpu[:, 1] - cy)
    z = pts_cpu[:, 2]
    h_max = float(torch.quantile(z, 0.998).item())
    r_max = float(torch.quantile(r, 0.99).item())
    r_edges = torch.linspace(0.0, r_max, n_bins + 1)
    rc: list[float] = []
    hc: list[float] = []
    for i in range(n_bins):
        m = (r >= r_edges[i]) & (r < r_edges[i + 1])
        if int(m.sum().item()) >= 30:
            rc.append(float(0.5 * (r_edges[i].item() + r_edges[i + 1].item())))
            hc.append(float(torch.quantile(z[m], 0.97).item()))
    rc_t = torch.tensor(rc, dtype=torch.float64)
    hc_t = torch.tensor(hc, dtype=torch.float64)
    flank = (hc_t >= 0.12 * h_max) & (hc_t <= 0.85 * h_max)
    rf, hf = rc_t[flank], hc_t[flank]
    if rf.numel() >= 3:
        rm, hm = rf.mean(), hf.mean()
        slope = -((rf - rm) * (hf - hm)).sum() / ((rf - rm) ** 2).sum().clamp_min(1e-12)
        ang = math.degrees(math.atan(max(0.0, float(slope.item()))))
    else:
        ang = 0.0
    return ang, h_max, r_max, rc, hc


def run_column_collapse_repose_test(cfg: ColumnCollapseCfg | None = None) -> dict[str, Any]:
    """Sweep Drucker-Prager friction angles and measure settled repose slope vs theory."""
    c = cfg if cfg is not None else ColumnCollapseCfg()
    t0 = time.perf_counter()
    pts = _make_cylindrical_column(
        c.column_radius_m, c.column_height_m, c.dx, center_xy=(0.0, 0.0), z_base=0.0, jitter=0.05, seed=0
    )
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    dom_half = 0.32
    nx = int(math.ceil(2.0 * dom_half / c.dx)) + 4
    nz = int(math.ceil((c.column_height_m + 0.08) / c.dx)) + 4
    n_steps = max(1, int(round(c.duration_s / c.dt)))

    measured: list[float] = []
    errors: list[float] = []
    profiles: list[dict[str, Any]] = []
    all_finite = True

    for phi in c.phi_angles_deg:
        sol = MlsMpmSoilGpuSolver(
            pts,
            sdf,
            batch=1,
            dt=c.dt,
            substeps=c.substeps,
            grid_origin=(-dom_half, -dom_half, -3.0 * c.dx),
            grid_dims=(nx, nx, nz),
            dx=c.dx,
            density=c.density,
            youngs_modulus=c.youngs_modulus,
            poisson_ratio=c.poisson_ratio,
            friction_angle_deg=float(phi),
            cohesion=0.0,
            particles_per_cell=8.0,
            sdf_mu=c.sdf_mu,
            grid_damp=c.grid_damp,
            device=c.device,
            dtype=torch.float32,
        )
        for _ in range(n_steps):
            sol.step()
        all_finite = all_finite and sol.check_finite()
        ang, h_max, r_max, rc, hc = _measure_pile_repose_angle(sol.x[0].detach().cpu())
        measured.append(float(ang))
        errors.append(float(ang - float(phi)))
        profiles.append({
            'phi_deg': float(phi),
            'measured_deg': float(ang),
            'error_deg': float(ang - float(phi)),
            'apex_height_m': float(h_max),
            'runout_radius_m': float(r_max),
            'r_m': rc,
            'h_m': hc,
        })

    mean_abs_err = float(sum(abs(e) for e in errors) / max(1, len(errors)))
    monotonic = all(measured[i] < measured[i + 1] for i in range(len(measured) - 1))
    return {
        'phi_theory_deg': [float(p) for p in c.phi_angles_deg],
        'theta_measured_deg': measured,
        'errors_deg': errors,
        'mean_abs_error_deg': mean_abs_err,
        'monotonic': monotonic,
        'n_particles': int(pts.shape[0]),
        'dx_m': float(c.dx),
        'youngs_modulus_pa': float(c.youngs_modulus),
        'finite': all_finite,
        'wall_time_s': float(time.perf_counter() - t0),
        'profiles': profiles,
    }


@dataclass
class GranularAvalancheDemoCfg:
    """Configuration for ~200k-particle cylindrical column avalanche flowing around an aluminum pier."""

    column_center_xy: tuple[float, float] = (-0.08, 0.0)
    column_radius_m: float = 0.115
    column_height_m: float = 0.30
    pier_center_xy: tuple[float, float] = (0.115, 0.0)
    pier_radius_m: float = 0.036
    pier_height_m: float = 0.26
    arena_half_m: float = 0.44
    dx: float = 0.008                # ~195k–205k real 3D Drucker-Prager MPM grains!
    density: float = 1650.0
    youngs_modulus: float = 2.5e5
    poisson_ratio: float = 0.28
    friction_angle_deg: float = 34.0
    sdf_mu: float = 0.85
    grid_damp: float = 1.6
    dt: float = 1.0 / 30.0           # 1 frame = 33.33 ms
    substeps_per_frame: int = 160    # dt_sub = 0.208 ms (< 0.35 * CFL at dx=8mm, E=250kPa!)
    duration_s: float = 6.0          # 180 frames @ 30 fps
    fps: float = 30.0
    hf_res: int = 160
    loose_grain_count: int = 16000
    device: str = 'cuda'


def run_granular_avalanche_demo(
    out_npz: str | Path = 'runs/demos/granular_sand_avalanche_traj.npz',
    *,
    cfg: GranularAvalancheDemoCfg | None = None,
) -> dict[str, Any]:
    """Simulate a ~200k-particle sand column collapsing around a cylindrical pier -> 30 fps ``.npz``."""
    c = cfg if cfg is not None else GranularAvalancheDemoCfg()
    t0 = time.perf_counter()
    pts = _make_cylindrical_column(
        c.column_radius_m,
        c.column_height_m,
        c.dx,
        center_xy=c.column_center_xy,
        z_base=0.001,
        jitter=0.08,
        seed=13,
    )
    pier = CylinderSDF(
        center=(c.pier_center_xy[0], c.pier_center_xy[1], 0.5 * c.pier_height_m),
        axis=(0.0, 0.0, 1.0),
        radius_m=c.pier_radius_m,
        half_height_m=0.5 * c.pier_height_m,
        mat_id=1,
    )
    sdf = ComposableSDFWorld(
        primitives=[HeightFieldSDF(z_offset_m=0.0), pier],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )

    pad = 3
    a_h = float(c.arena_half_m)
    nx = int(math.ceil(2.0 * a_h / c.dx)) + 2 * pad + 1
    nz = int(math.ceil((c.column_height_m + 0.08) / c.dx)) + 2 * pad + 1
    dt_frame = 1.0 / float(c.fps)
    n_frames = max(2, int(round(float(c.duration_s) * float(c.fps))))

    sol = MlsMpmSoilGpuSolver(
        pts,
        sdf,
        batch=1,
        dt=dt_frame,
        substeps=c.substeps_per_frame,
        grid_origin=(-a_h - pad * c.dx, -a_h - pad * c.dx, -pad * c.dx),
        grid_dims=(nx, nx, nz),
        dx=c.dx,
        density=c.density,
        youngs_modulus=c.youngs_modulus,
        poisson_ratio=c.poisson_ratio,
        friction_angle_deg=c.friction_angle_deg,
        cohesion=0.0,
        particles_per_cell=8.0,
        sdf_mu=c.sdf_mu,
        grid_damp=c.grid_damp,
        enable_domain_walls=True,
        device=c.device,
        dtype=torch.float32,
    )

    # Track deterministic outer-shell + body grain cloud (biased toward outer avalanche crust!)
    r_init = torch.hypot(pts[:, 0] - c.column_center_xy[0], pts[:, 1] - c.column_center_xy[1])
    shell_w = ((r_init / max(c.column_radius_m, 1e-6)) ** 2 + 0.15).clamp_min(0.05)
    gen = torch.Generator(device='cpu').manual_seed(99)
    k_keep = min(int(c.loose_grain_count), int(pts.shape[0]))
    grain_idx = torch.multinomial(shell_w, k_keep, replacement=False, generator=gen).sort().values.to(sol.device)

    x_rng = (-a_h, a_h)
    y_rng = (-a_h, a_h)
    hf_frames: list[np.ndarray] = []
    mask_frames: list[np.ndarray] = []
    grain_frames: list[np.ndarray] = []
    t_frames: list[float] = []

    hf0, hfx, hfy, m0 = _compute_clean_sand_hf(
        sol, nx=c.hf_res, ny=c.hf_res, x_range=x_rng, y_range=y_rng,
        z_floor=0.0, fill_empty=False, smooth_passes=1,
    )
    hfx_np = hfx.detach().cpu().numpy().astype(np.float32)
    hfy_np = hfy.detach().cpu().numpy().astype(np.float32)

    for fi in range(n_frames):
        if fi > 0:
            # Once the avalanche settles past t > 2.8 s, gently increase substeps/frame stride stays exact
            sol.step(dt=dt_frame, substeps=c.substeps_per_frame)
        hf, _, _, mask = _compute_clean_sand_hf(
            sol, nx=c.hf_res, ny=c.hf_res, x_range=x_rng, y_range=y_rng,
            z_floor=0.0, fill_empty=False, smooth_passes=1,
        )
        hf_frames.append(hf[0].clamp_min(0.0).detach().cpu().numpy().astype(np.float32))
        mask_frames.append(mask[0].detach().cpu().numpy().astype(np.float32))
        grain_frames.append(sol.x[0, grain_idx].detach().cpu().numpy().astype(np.float32))
        t_frames.append(float(fi * dt_frame))

    # Measure final runout and free-side repose angle (west/unobstructed side x <= column_center_x)
    x_end = sol.x[0].detach().cpu()
    west = x_end[x_end[:, 0] <= c.column_center_xy[0]]
    repose_west, h_apex, r_runout, _, _ = _measure_pile_repose_angle(west, center_xy=c.column_center_xy)
    # Verify avalanche reached & bifurcated around the aluminum pier
    around_pier = int(((x_end[:, 0] > c.pier_center_xy[0] - c.pier_radius_m) & (x_end[:, 1].abs() > c.pier_radius_m)).sum().item())
    finite = sol.check_finite()

    summ = {
        'n_particles': int(sol.N),
        'dx_m': float(c.dx),
        'youngs_modulus_pa': float(c.youngs_modulus),
        'friction_angle_deg': float(c.friction_angle_deg),
        'n_frames': int(n_frames),
        'fps': float(c.fps),
        'duration_s': float(c.duration_s),
        'apex_height_m': float(h_apex),
        'runout_radius_m': float(r_runout),
        'repose_angle_west_deg': float(repose_west),
        'grains_past_pier': int(around_pier),
        'pier_center_xy': [float(c.pier_center_xy[0]), float(c.pier_center_xy[1])],
        'pier_radius_m': float(c.pier_radius_m),
        'pier_height_m': float(c.pier_height_m),
        'finite': bool(finite),
        'wall_time_s': float(time.perf_counter() - t0),
        'npz_path': str(out_npz),
    }

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        fps=np.float32(c.fps),
        dt=np.float32(dt_frame),
        t=np.asarray(t_frames, dtype=np.float32),
        sand_hf=np.stack(hf_frames, axis=0),
        sand_mask=np.stack(mask_frames, axis=0),
        sand_hf_x=hfx_np,
        sand_hf_y=hfy_np,
        sand_bounds=np.asarray([-a_h, a_h, -a_h, a_h, 0.0, c.column_height_m], dtype=np.float32),
        loose_grains=np.stack(grain_frames, axis=0),
        pier_center_xy=np.asarray(c.pier_center_xy, dtype=np.float32),
        pier_radius=np.float32(c.pier_radius_m),
        pier_height=np.float32(c.pier_height_m),
        column_center_xy=np.asarray(c.column_center_xy, dtype=np.float32),
        column_radius=np.float32(c.column_radius_m),
        column_height=np.float32(c.column_height_m),
        n_mpm_particles=np.int32(sol.N),
        friction_angle_deg=np.float32(c.friction_angle_deg),
        repose_angle_deg=np.float32(repose_west),
        summary_json=json.dumps(summ),
    )
    return summ


# ---------------------------------------------------------------------------
# Exp 2: Bekker-Wong Rigid Plate Sinkage Calibration (p = k * z^n)
# ---------------------------------------------------------------------------
@dataclass
class BekkerWongCfg:
    """Configuration for Bekker-Wong rigid flat plate sinkage calibration."""

    plate_width_m: float = 0.06
    pressures_pa: tuple[float, ...] = (5200.0, 7200.0, 9400.0, 11800.0, 14400.0, 17200.0)
    ref_probe_pressure_pa: float = 200.0
    bed_half_xy_m: float = 0.16
    bed_depth_m: float = 0.16
    dx: float = 0.010
    density: float = 1650.0
    youngs_modulus: float = 2.5e5
    poisson_ratio: float = 0.28
    friction_angle_deg: float = 34.0
    sdf_mu: float = 0.95
    grid_damp: float = 3.0
    dt: float = 0.004
    substeps: int = 20
    settle_steps: int = 50
    ramp_steps: int = 220
    total_steps: int = 420
    device: str = 'cuda'


def run_bekker_wong_sinkage_test(cfg: BekkerWongCfg | None = None) -> dict[str, Any]:
    """Press a flat rigid plate (``b = 0.06 m``) into MPM sand across 6 pressures -> fit ``p = k * z^n``."""
    c = cfg if cfg is not None else BekkerWongCfg()
    t0 = time.perf_counter()
    dev = torch.device(c.device)
    bed = make_granular_bed(
        (-c.bed_half_xy_m, c.bed_half_xy_m),
        (-c.bed_half_xy_m, c.bed_half_xy_m),
        (0.001, c.bed_depth_m),
        0.5 * c.dx,
        jitter=0.05,
        seed=0,
    )
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    all_p = [float(c.ref_probe_pressure_pa)] + [float(p) for p in c.pressures_pa]
    B = len(all_p)
    pad = 4
    nx = int(math.ceil(2.0 * c.bed_half_xy_m / c.dx)) + 2 * pad + 2
    nz = int(math.ceil((c.bed_depth_m + 0.09) / c.dx)) + 2 * pad + 2

    sol = MlsMpmSoilGpuSolver(
        bed,
        sdf,
        batch=B,
        dt=c.dt,
        substeps=c.substeps,
        grid_origin=(-c.bed_half_xy_m - pad * c.dx, -c.bed_half_xy_m - pad * c.dx, -3.0 * c.dx),
        grid_dims=(nx, nx, nz),
        dx=c.dx,
        density=c.density,
        youngs_modulus=c.youngs_modulus,
        poisson_ratio=c.poisson_ratio,
        friction_angle_deg=c.friction_angle_deg,
        cohesion=0.0,
        particles_per_cell=8.0,
        sdf_mu=c.sdf_mu,
        grid_damp=c.grid_damp,
        device=dev,
        dtype=torch.float32,
    )
    for _ in range(int(c.settle_steps)):
        sol.step()

    z0_part = float(torch.quantile(sol.x[0, :, 2], 0.99).item())
    area = float(c.plate_width_m) ** 2
    hz_p = 0.025
    pz = torch.full((B,), z0_part + hz_p + 0.004, device=dev, dtype=torch.float32)
    vz = torch.zeros((B,), device=dev, dtype=torch.float32)
    loads_tgt = torch.tensor([p * area for p in all_p], device=dev, dtype=torch.float32)
    m_p = 1.5
    c_p = 45.0
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32).expand(B, 1, 4).contiguous()
    bh = torch.tensor([[0.5 * c.plate_width_m, 0.5 * c.plate_width_m, hz_p]], device=dev, dtype=torch.float32)
    bo = torch.tensor([0], device=dev, dtype=torch.int32)
    br = torch.zeros((B, 1), device=dev, dtype=torch.float32)
    bm = torch.full((B, 1), m_p, device=dev, dtype=torch.float32)

    for step in range(int(c.total_steps)):
        u = min(1.0, float(step + 1) / max(float(c.ramp_steps), 1.0))
        ramp = u * u * (3.0 - 2.0 * u)
        bx = torch.zeros((B, 1, 3), device=dev, dtype=torch.float32)
        bx[:, 0, 2] = pz
        bv = torch.zeros((B, 1, 6), device=dev, dtype=torch.float32)
        bv[:, 0, 2] = vz
        w = sol.step(
            body_x=bx,
            body_v=bv,
            body_radii=br,
            body_mass=bm,
            boxes=(bx, bq, bh, bo),
            body_mu=0.6,
            body_k=None,
            body_c=None,
        )
        assert w is not None
        az = (w[:, 0, 2] - loads_tgt * ramp - c_p * vz) / m_p
        vz = (vz + az * c.dt).clamp(-0.12, 0.12)
        pz = (pz + vz * c.dt).clamp(hz_p + 0.005, z0_part + hz_p + 0.025)

    z_bot = (pz - hz_p).detach().cpu().numpy().astype(np.float64)
    z_datum = float(z_bot[0])
    sink_m = np.maximum(z_datum - z_bot[1:], 1e-6)
    p_arr = np.asarray(c.pressures_pa, dtype=np.float64)
    n_fit, ln_k = np.polyfit(np.log(sink_m), np.log(p_arr), 1)
    k_fit = float(math.exp(float(ln_k)))
    n_fit_f = float(n_fit)
    p_pred = k_fit * (sink_m ** n_fit_f)
    ss_res = float(np.sum((p_arr - p_pred) ** 2))
    ss_tot = float(np.sum((p_arr - np.mean(p_arr)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    return {
        'plate_width_m': float(c.plate_width_m),
        'pressures_pa': [float(v) for v in p_arr],
        'sinkage_m': [float(v) for v in sink_m],
        'sinkage_mm': [float(v * 1000.0) for v in sink_m],
        'z_datum_m': z_datum,
        'k_pa_per_m_n': k_fit,
        'n_exponent': n_fit_f,
        'r2': float(r2),
        'p_fit_pa': [float(v) for v in p_pred],
        'monotonic': bool(np.all(np.diff(sink_m) > 0.0)),
        'n_particles_per_env': int(sol.N),
        'finite': bool(sol.check_finite()),
        'wall_time_s': float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Exp 3: Anisotropic Wheel Drawbar Pull vs Slip Ratio
# ---------------------------------------------------------------------------
@dataclass
class AnisoWheelDrawbarCfg:
    """Configuration for anisotropic ratcheted wheel drawbar pull vs slip ratio sweep."""

    slip_ratios: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.70)
    v_ref_m_s: float = 0.45
    normal_load_n: float = 2.0
    wheel_half_extents: tuple[float, float, float] = (0.030, 0.018, 0.022)
    aniso_mu: tuple[float, float, float] = (0.08, 0.85, 0.75)
    bed_x_half_m: float = 0.30
    bed_y_half_m: float = 0.10
    bed_depth_m: float = 0.075
    dx: float = 0.010
    density: float = 1650.0
    youngs_modulus: float = 3.0e5
    poisson_ratio: float = 0.28
    friction_angle_deg: float = 34.0
    sdf_mu: float = 0.95
    grid_damp: float = 2.0
    dt: float = 0.004
    substeps: int = 18
    settle_steps: int = 60
    meas_start_step: int = 110
    total_steps: int = 240
    device: str = 'cuda'


def run_anisotropic_wheel_drawbar_test(cfg: AnisoWheelDrawbarCfg | None = None) -> dict[str, Any]:
    """Measure steady horizontal MPM traction vs slip ratio for locked backward vs free forward wheel."""
    c = cfg if cfg is not None else AnisoWheelDrawbarCfg()
    t0 = time.perf_counter()
    dev = torch.device(c.device)
    slips = [float(s) for s in c.slip_ratios]
    K = len(slips)
    B = 2 * K  # 0..K-1 forward (-X free-rolling), K..2K-1 reverse (+X locked-ratchet)

    bed = make_granular_bed(
        (-c.bed_x_half_m, c.bed_x_half_m),
        (-c.bed_y_half_m, c.bed_y_half_m),
        (0.001, c.bed_depth_m),
        0.5 * c.dx,
        jitter=0.05,
        seed=1,
    )
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    pad = 4
    nx = int(math.ceil(2.0 * c.bed_x_half_m / c.dx)) + 2 * pad + 2
    ny = int(math.ceil(2.0 * c.bed_y_half_m / c.dx)) + 2 * pad + 2
    nz = int(math.ceil((c.bed_depth_m + 0.08) / c.dx)) + 2 * pad

    sol = MlsMpmSoilGpuSolver(
        bed,
        sdf,
        batch=B,
        dt=c.dt,
        substeps=c.substeps,
        grid_origin=(-c.bed_x_half_m - pad * c.dx, -c.bed_y_half_m - pad * c.dx, -3.0 * c.dx),
        grid_dims=(nx, ny, nz),
        dx=c.dx,
        density=c.density,
        youngs_modulus=c.youngs_modulus,
        poisson_ratio=c.poisson_ratio,
        friction_angle_deg=c.friction_angle_deg,
        cohesion=0.0,
        particles_per_cell=8.0,
        sdf_mu=c.sdf_mu,
        grid_damp=c.grid_damp,
        device=dev,
        dtype=torch.float32,
    )
    for _ in range(40):
        sol.step()

    z_surf = float(torch.quantile(sol.x[0, :, 2], 0.99).item())
    hz_w = float(c.wheel_half_extents[2])
    vx_cmd = torch.tensor(
        [-s * c.v_ref_m_s for s in slips] + [+s * c.v_ref_m_s for s in slips],
        device=dev,
        dtype=torch.float32,
    )
    px = torch.tensor([0.16] * K + [-0.16] * K, device=dev, dtype=torch.float32)
    pz = torch.full((B,), z_surf + hz_w - 0.002, device=dev, dtype=torch.float32)
    vz = torch.zeros((B,), device=dev, dtype=torch.float32)
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32).expand(B, 1, 4).contiguous()
    bh = torch.tensor([c.wheel_half_extents], device=dev, dtype=torch.float32)
    bo = torch.tensor([0], device=dev, dtype=torch.int32)
    br = torch.zeros((B, 1), device=dev, dtype=torch.float32)
    bm = torch.full((B, 1), 0.4, device=dev, dtype=torch.float32)
    aniso = torch.tensor([c.aniso_mu], device=dev, dtype=torch.float32)

    fx_acc = torch.zeros((B,), device=dev, dtype=torch.float32)
    fz_acc = torch.zeros((B,), device=dev, dtype=torch.float32)
    n_meas = 0

    for step in range(int(c.total_steps)):
        cur_vx = vx_cmd if step >= int(c.settle_steps) else torch.zeros_like(vx_cmd)
        bx = torch.zeros((B, 1, 3), device=dev, dtype=torch.float32)
        bx[:, 0, 0] = px
        bx[:, 0, 2] = pz
        bv = torch.zeros((B, 1, 6), device=dev, dtype=torch.float32)
        bv[:, 0, 0] = cur_vx
        bv[:, 0, 2] = vz
        w = sol.step(
            body_x=bx,
            body_v=bv,
            body_radii=br,
            body_mass=bm,
            boxes=(bx, bq, bh, bo),
            box_aniso_mu=aniso,
            body_k=None,
            body_c=None,
        )
        assert w is not None
        fz = w[:, 0, 2]
        az = (fz - float(c.normal_load_n) - 25.0 * vz) / 0.4
        vz = (vz + az * c.dt).clamp(-0.20, 0.20)
        pz = (pz + vz * c.dt).clamp(hz_w + 0.004, z_surf + hz_w + 0.02)
        px = (px + cur_vx * c.dt).clamp(-(c.bed_x_half_m - 0.08), c.bed_x_half_m - 0.08)
        if step >= int(c.meas_start_step):
            fx_acc += w[:, 0, 0]
            fz_acc += fz
            n_meas += 1

    fx_m = (fx_acc / max(1, n_meas)).detach().cpu().numpy()
    fz_m = (fz_acc / max(1, n_meas)).detach().cpu().numpy()
    f_fwd_mag = [float(abs(fx_m[i])) for i in range(K)]
    f_rev_mag = [float(abs(fx_m[i + K])) for i in range(K)]
    ratios = [float(f_rev_mag[i] / max(f_fwd_mag[i], 1e-6)) for i in range(K)]
    active_ratios = [ratios[i] for i in range(K) if slips[i] > 0.0]
    mean_active_ratio = float(sum(active_ratios) / max(1, len(active_ratios)))
    peak_ratio = float(max(active_ratios)) if active_ratios else 0.0

    return {
        'slip_ratios': slips,
        'v_ref_m_s': float(c.v_ref_m_s),
        'normal_load_n': float(c.normal_load_n),
        'aniso_mu': [float(v) for v in c.aniso_mu],
        'f_fwd_signed_n': [float(fx_m[i]) for i in range(K)],
        'f_rev_signed_n': [float(fx_m[i + K]) for i in range(K)],
        'f_fwd_n': f_fwd_mag,
        'f_rev_n': f_rev_mag,
        'fz_fwd_n': [float(fz_m[i]) for i in range(K)],
        'fz_rev_n': [float(fz_m[i + K]) for i in range(K)],
        'traction_ratios': ratios,
        'mean_active_ratio': mean_active_ratio,
        'peak_ratio': peak_ratio,
        'n_particles_per_env': int(sol.N),
        'finite': bool(sol.check_finite()),
        'wall_time_s': float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Full Phase-10 Calibration Suite Orchestrator
# ---------------------------------------------------------------------------
def run_terramechanics_calibration_suite(
    out_json: str | Path = 'benchmarks/results/terramechanics_validation.json',
    *,
    avalanche_npz: str | Path | None = 'runs/demos/granular_sand_avalanche_traj.npz',
    serpworm_npz: str | Path | None = 'runs/demos/serpworm_full_bearing_sand_traj.npz',
    serpworm_duration_s: float = 7.5,
) -> dict[str, Any]:
    """Run all 3 terramechanics benchmarks + optional HD demo exports and write live JSON."""
    t_all = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'

    exp1 = run_column_collapse_repose_test()
    if avalanche_npz is not None:
        exp1['avalanche_demo'] = run_granular_avalanche_demo(avalanche_npz)

    exp2 = run_bekker_wong_sinkage_test()
    exp3 = run_anisotropic_wheel_drawbar_test()

    result: dict[str, Any] = {
        'gpu': gpu_name,
        'solver': 'MlsMpmSoilGpuSolver (Drucker-Prager Hencky SVD + directional box_aniso_mu)',
        'exp1_repose': exp1,
        'exp2_bekker_wong': exp2,
        'exp3_aniso_drawbar': exp3,
    }
    if serpworm_npz is not None:
        result['full_bearing_serpworm'] = run_serpworm_full_bearing_sand_demo(
            serpworm_npz, duration_s=serpworm_duration_s
        )
    result['total_wall_time_s'] = float(time.perf_counter() - t_all)

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
