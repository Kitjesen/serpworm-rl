"""Wave 7 GPU Verification Suite: Multi-Material Constitutive Models in `MlsMpmSoilGpuSolver`.

Tests all 5 MLS-MPM constitutive modes on live CUDA / NVRTC (`sm_120`):
  0. ``'drucker_prager'``: Default Klár-2016 soil/sand plasticity remains stable and intact.
  1. ``'snow'``: Stomakhin-2013 singular-value clamping + exponential hardening on high-speed impact.
  2. ``'von_mises'``: J2 Hencky metal/clay permanent plastic yielding vs ``'corotated'`` elastic rebound.
  3. ``'fluid'``: Weakly-compressible Tait EOS + Newtonian shear viscosity dam-break collapse.
  4. ``'corotated'``: Fixed-corotated hyperelastic cube bouncing repeatedly with >85% height recovery.
  5. Cross-path verification: dense (`mpm_p2g_kernel`) vs sparse (`mpm_p2g_sparse_kernel` / `mpm_g2p2g_sparse_kernel`).
"""
from __future__ import annotations

import time

import pytest
import torch

from flexgraph.continuum import MlsMpmSoilGpuSolver, make_granular_bed, make_granular_column
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC runtime required for Wave 7 MLS-MPM multi-material tests',
)


def _make_snowball_pts(
    center: tuple[float, float, float],
    radius: float,
    spacing: float = 0.025,
    seed: int = 11,
) -> torch.Tensor:
    pts = make_granular_bed(
        (center[0] - radius, center[0] + radius),
        (center[1] - radius, center[1] + radius),
        (center[2] - radius, center[2] + radius),
        spacing=spacing,
        jitter=0.08,
        seed=seed,
    )
    c = torch.tensor(center, dtype=pts.dtype).reshape(1, 3)
    mask = torch.sum((pts - c) ** 2, dim=-1) <= (radius * radius)
    return pts[mask].contiguous()


def test_snow_ball_impact_hardening_and_plastic_collapse():
    """High-speed snowball impact shatters/hardens & deforms plastically while keeping finite F & Jp."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    pts = _make_snowball_pts(center=(0.0, 0.0, 0.22), radius=0.125, spacing=0.025, seed=11)
    assert 200 <= pts.shape[0] <= 1200

    dx = 0.05
    mpm = MlsMpmSoilGpuSolver(
        pts,
        world,
        batch=2,
        dt=0.001,
        substeps=16,
        grid_origin=(-0.55, -0.55, -0.15),
        grid_dims=(24, 24, 18),
        dx=dx,
        density=400.0,
        youngs_modulus=4.5e4,
        poisson_ratio=0.20,
        material='snow',
        snow_theta_c=2.5e-2,
        snow_theta_s=7.5e-3,
        snow_hardening=10.0,
        particles_per_cell=8.0,
        sdf_mu=0.30,
        sdf_margin=0.5 * dx,
        grid_damp=0.10,
    )
    assert mpm.Jp.shape == (2, mpm.N)
    assert torch.allclose(mpm.Jp, torch.ones_like(mpm.Jp))

    # Env 0: high-speed impact (-9 m/s); Env 1: gentle drop (-0.5 m/s)
    mpm.v[0, :, 2] = -9.0
    mpm.v[1, :, 2] = -0.5

    h_init = float((mpm.x[0, :, 2].max() - mpm.x[0, :, 2].min()).item())
    r_rms_init = float(torch.sqrt((mpm.x[0, :, 0] ** 2 + mpm.x[0, :, 1] ** 2).mean()).item())

    t0 = time.perf_counter()
    mpm.step_many(120)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert mpm.check_finite(), 'Snow MPM produced NaN/Inf'
    jp = mpm.Jp
    assert torch.isfinite(jp).all()
    assert float(jp.min().item()) >= 0.099 and float(jp.max().item()) <= 10.01

    h_final = mpm.x[:, :, 2].max(dim=1).values - mpm.x[:, :, 2].min(dim=1).values
    r_rms_final = torch.sqrt((mpm.x[:, :, 0] ** 2 + mpm.x[:, :, 1] ** 2).mean(dim=1))

    h0, h1 = float(h_final[0].item()), float(h_final[1].item())
    r0, r1 = float(r_rms_final[0].item()), float(r_rms_final[1].item())
    jp0_min = float(jp[0].min().item())

    print(
        f'\n[Snow Impact] N={mpm.N}, elapsed={elapsed:.3f}s, '
        f'h0={h0:.4f}m (init={h_init:.4f}m), r0={r0:.4f}m (init={r_rms_init:.4f}m), '
        f'Jp0_range=[{jp0_min:.3f}, {float(jp[0].max().item()):.3f}], '
        f'Jp0_mean={float(jp[0].mean().item()):.3f}, h1={h1:.4f}m'
    )
    assert h0 < 0.70 * h_init, f'Expected strong snow vertical flattening, got {h0:.4f} vs {h_init:.4f}'
    assert r0 >= r_rms_init, f'Expected non-shrinking radial footprint, got {r0:.4f} vs {r_rms_init:.4f}'
    assert jp0_min < 0.75 and float(jp[0].mean().item()) < 0.90, (
        f'Expected strong snow compressive hardening (Jp < 1), got min={jp0_min:.4f}, mean={float(jp[0].mean().item()):.4f}'
    )
    assert h0 < h1 and jp0_min < float(jp[1].min().item()), (
        'High-speed snowball should flatten and harden more than gentle drop'
    )


def test_von_mises_plastic_collapse_vs_corotated():
    """Tall clay/metal bar exhibits permanent plastic height reduction vs corotated elastic rebound."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    pts = make_granular_bed(
        (-0.075, 0.075),
        (-0.075, 0.075),
        (0.04, 0.34),
        spacing=0.025,
        jitter=0.05,
        seed=3,
    )
    dx = 0.05
    common_kw = dict(
        batch=2,
        dt=0.0015,
        substeps=15,
        grid_origin=(-0.50, -0.50, -0.15),
        grid_dims=(22, 22, 16),
        dx=dx,
        density=1800.0,
        youngs_modulus=1.0e5,
        poisson_ratio=0.30,
        particles_per_cell=8.0,
        sdf_mu=0.60,
        sdf_margin=0.5 * dx,
        grid_damp=0.25,
    )
    vm = MlsMpmSoilGpuSolver(pts, world, material='von_mises', yield_stress_pa=2000.0, **common_kw)
    cr = MlsMpmSoilGpuSolver(pts, world, material='corotated', **common_kw)

    vm.v[:, :, 2] = -2.5
    cr.v[:, :, 2] = -2.5
    h_rest = float((pts[:, 2].max() - pts[:, 2].min()).item())

    t0 = time.perf_counter()
    vm.step_many(200)
    cr.step_many(200)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert vm.check_finite(), 'Von Mises MPM produced NaN/Inf'
    assert cr.check_finite(), 'Corotated MPM produced NaN/Inf'

    h_vm = float((torch.quantile(vm.x[0, :, 2], 0.95) - torch.quantile(vm.x[0, :, 2], 0.05)).item())
    h_cr = float((torch.quantile(cr.x[0, :, 2], 0.95) - torch.quantile(cr.x[0, :, 2], 0.05)).item())
    r_vm = float(torch.sqrt((vm.x[0, :, 0] ** 2 + vm.x[0, :, 1] ** 2).mean()).item())
    r_cr = float(torch.sqrt((cr.x[0, :, 0] ** 2 + cr.x[0, :, 1] ** 2).mean()).item())

    print(
        f'\n[Von Mises vs Corotated] N={vm.N}, elapsed={elapsed:.3f}s, '
        f'h_rest={h_rest:.4f}m, h_vm={h_vm:.4f}m, h_cr={h_cr:.4f}m, '
        f'r_vm={r_vm:.4f}m, r_cr={r_cr:.4f}m'
    )
    assert h_vm < 0.85 * h_rest, f'Von Mises bar did not yield plastically: h_vm={h_vm:.4f} vs {h_rest:.4f}'
    assert h_cr > 0.85 * h_rest, f'Corotated bar failed to recover height: h_cr={h_cr:.4f} vs {h_rest:.4f}'
    assert h_vm < h_cr - 0.04, f'Expected h_vm < h_corot, got {h_vm:.4f} vs {h_cr:.4f}'
    assert r_vm > r_cr, f'Expected plastic lateral barreling in von_mises: {r_vm:.4f} vs {r_cr:.4f}'


def test_fluid_dam_break_spreads_across_tank():
    """Weakly-compressible MPM fluid column collapses in SDF tank and flows horizontally."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    pts = make_granular_bed(
        (-0.40, -0.15),
        (-0.15, 0.25),
        (0.02, 0.27),
        spacing=0.025,
        jitter=0.08,
        seed=5,
    )
    dx = 0.05
    fluid = MlsMpmSoilGpuSolver(
        pts,
        world,
        batch=2,
        dt=0.002,
        substeps=12,
        grid_origin=(-0.55, -0.30, -0.15),
        grid_dims=(28, 14, 14),
        dx=dx,
        density=1000.0,
        material='fluid',
        fluid_bulk=20000.0,
        fluid_gamma=7.0,
        fluid_visc=0.05,
        particles_per_cell=8.0,
        sdf_mu=0.01,
        sdf_margin=0.5 * dx,
        grid_damp=0.05,
        enable_domain_walls=True,
    )
    x_max_init = float(fluid.x[0, :, 0].max().item())
    com_x_init = float(fluid.x[0, :, 0].mean().item())
    z95_init = float(torch.quantile(fluid.x[0, :, 2], 0.95).item())

    t0 = time.perf_counter()
    fluid.step_many(220)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert fluid.check_finite(), 'Fluid MPM produced NaN/Inf'
    x_max_final = float(fluid.x[0, :, 0].max().item())
    x95_final = float(torch.quantile(fluid.x[0, :, 0], 0.95).item())
    com_x_final = float(fluid.x[0, :, 0].mean().item())
    z95_final = float(torch.quantile(fluid.x[0, :, 2], 0.95).item())

    print(
        f'\n[Fluid Dam Break] N={fluid.N}, elapsed={elapsed:.3f}s, '
        f'x_max: {x_max_init:.3f}->{x_max_final:.3f}m (x95={x95_final:.3f}m), '
        f'com_x: {com_x_init:.3f}->{com_x_final:.3f}m, z95: {z95_init:.3f}->{z95_final:.3f}m'
    )
    assert x_max_final - x_max_init > 0.30, f'Fluid failed to spread across floor: dx_max={x_max_final - x_max_init:.3f}'
    assert com_x_final - com_x_init > 0.15, f'Fluid CoM failed to advance: dcom_x={com_x_final - com_x_init:.3f}'
    assert z95_final < 0.60 * z95_init, f'Fluid column did not collapse vertically: {z95_final:.3f} vs {z95_init:.3f}'


def test_corotated_soft_cube_bounces_and_recovers_shape():
    """Soft fixed-corotated cube bounces repeatedly on floor and recovers >85% rest height."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    pts = make_granular_bed(
        (-0.075, 0.075),
        (-0.075, 0.075),
        (0.28, 0.43),
        spacing=0.025,
        jitter=0.05,
        seed=9,
    )
    dx = 0.05
    cube = MlsMpmSoilGpuSolver(
        pts,
        world,
        batch=2,
        dt=0.0015,
        substeps=15,
        grid_origin=(-0.45, -0.45, -0.15),
        grid_dims=(20, 20, 18),
        dx=dx,
        density=1000.0,
        youngs_modulus=1.5e5,
        poisson_ratio=0.30,
        material='corotated',
        particles_per_cell=8.0,
        sdf_mu=0.30,
        sdf_margin=0.2 * dx,
        grid_damp=0.0,
    )
    h_init = float((cube.x[0, :, 2].max() - cube.x[0, :, 2].min()).item())
    com_z_hist: list[float] = []

    t0 = time.perf_counter()
    for _ in range(135):
        cube.step_many(4)
        com_z_hist.append(float(cube.x[0, :, 2].mean().item()))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert cube.check_finite(), 'Corotated MPM produced NaN/Inf'

    # Detect genuine bounce cycles: local minima followed by significant upward rebounds
    rebounds: list[float] = []
    min_z_seen = com_z_hist[0]
    rising = False
    low_z = com_z_hist[0]
    for k in range(1, len(com_z_hist)):
        z = com_z_hist[k]
        if not rising:
            if z < low_z:
                low_z = z
            elif z - low_z > 0.008:
                rising = True
                peak_z = z
        else:
            if z > peak_z:
                peak_z = z
            elif peak_z - z > 0.005:
                rebounds.append(peak_z - low_z)
                rising = False
                low_z = z
        min_z_seen = min(min_z_seen, z)

    h_final = float((cube.x[0, :, 2].max() - cube.x[0, :, 2].min()).item())
    recovery = h_final / h_init
    print(
        f'\n[Corotated Bounce] N={cube.N}, elapsed={elapsed:.3f}s, '
        f'min_com_z={min_z_seen:.4f}m, rebounds={[round(r, 4) for r in rebounds]}, '
        f'height_recovery={recovery * 100.0:.1f}%'
    )
    assert len(rebounds) >= 2, f'Expected >= 2 elastic bounce cycles, got {rebounds}'
    assert rebounds[0] > 0.03, f'Expected clear first rebound > 0.03 m, got {rebounds[0]:.4f}'
    assert recovery > 0.85, f'Expected >85% shape height recovery, got {recovery * 100.0:.1f}%'


def test_drucker_prager_default_and_dense_sparse_parity():
    """Default Drucker-Prager remains stable/intact and dense/sparse paths agree across all modes."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

    # 1. Invalid material validation
    pts_small = make_granular_column(4, 4, 4, radius=0.012, z_base=0.03, jitter=0.05, seed=1)
    with pytest.raises(ValueError, match='Unknown MPM material'):
        MlsMpmSoilGpuSolver(pts_small, world, material='lava')

    # 2. Default Drucker-Prager soil stability
    dp = MlsMpmSoilGpuSolver(
        pts_small,
        world,
        batch=2,
        dt=0.002,
        substeps=10,
        grid_origin=(-0.30, -0.30, -0.10),
        grid_dims=(24, 24, 14),
        dx=0.025,
        youngs_modulus=3.0e5,
        friction_angle_deg=36.0,
        sdf_margin=0.0125,
    )
    assert dp.material == 'drucker_prager'
    assert dp.mat_mode == 0
    dp.step_many(100)
    assert dp.check_finite()
    assert float(dp.x[:, :, 2].min().item()) > -0.005

    # 3. Dense (use_rust_driver=False -> mpm_p2g_kernel) vs Sparse (use_rust_driver=True -> mpm_p2g_sparse_kernel / g2p2g)
    pts_block = make_granular_bed((-0.05, 0.05), (-0.05, 0.05), (0.04, 0.14), spacing=0.025, jitter=0.0, seed=0)
    for mat_name in ('drucker_prager', 'snow', 'von_mises', 'fluid', 'corotated'):
        kw = dict(
            batch=2,
            dt=0.001,
            substeps=8,
            grid_origin=(-0.35, -0.35, -0.15),
            grid_dims=(16, 16, 14),
            dx=0.05,
            youngs_modulus=6.0e4,
            particles_per_cell=8.0,
            sdf_margin=0.025,
            material=mat_name,
        )
        s_sparse = MlsMpmSoilGpuSolver(pts_block, world, use_rust_driver=True, use_sparse_grid=True, **kw)
        s_dense = MlsMpmSoilGpuSolver(pts_block, world, use_rust_driver=False, use_sparse_grid=False, **kw)
        s_sparse.v[:, :, 2] = -1.5
        s_dense.v[:, :, 2] = -1.5
        s_sparse.step_many(15)
        s_dense.step_many(15)
        assert s_sparse.check_finite() and s_dense.check_finite()
        pos_diff = float((s_sparse.x - s_dense.x).abs().max().item())
        assert pos_diff < 5e-4, f'{mat_name} dense vs sparse mismatch: max_diff={pos_diff:.3e}'
