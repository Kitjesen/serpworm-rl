"""Wave 16 Verification Suite: High-Throughput GPU Deformable Terramechanics Heightfield."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from flexgraph.continuum.terramech_heightfield_gpu import (
    TERRAMECH_PRESETS,
    GpuDeformableTerrain,
    TerramechContactResult,
    TerramechMaterialCfg,
    fit_terramech_from_mpm_curves,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import GridHeightFieldSDF

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC required for GpuDeformableTerrain tests',
)


def test_presets_and_basic_api() -> None:
    expected = {'dry_sand', 'wet_clay', 'loose_gravel', 'turf_grass', 'snow_pack'}
    assert set(TERRAMECH_PRESETS.keys()) == expected
    for name, cfg in TERRAMECH_PRESETS.items():
        assert cfg.rim_fraction == pytest.approx(1.0)
        assert cfg.k_phi > 0.0 and cfg.n_exp > 0.0 and cfg.k_shear_m > 0.0
        ter = GpuDeformableTerrain(nx=16, ny=16, batch=2, material=name)
        assert ter.check_finite()
        assert ter.effective_height().shape == (2, 16, 16)


def test_bekker_wong_analytical_recovery_and_mpm_calibration() -> None:
    """Recover exact Bekker-Wong p = (k_c/b + k_phi) * z^n (R^2 > 0.999) and fit MPM curves < 2% error."""
    cfg_true = TerramechMaterialCfg(
        k_c=4200.0,
        k_phi=1.25e6,
        n_exp=1.15,
        k_unload=1.5e7,
        k_slip_sink=0.0,
        cohesion_pa=3500.0,
        phi_deg=31.5,
        k_shear_m=0.022,
        damping_ns_m3=0.0,
        k_bulldoze=0.0,
    )

    # Test GPU solver against analytical Bekker-Wong curve across 8 sinkage depths in parallel
    B = 8
    r_p = 0.04
    w_p = 0.04
    b_w = 2.0 * min(r_p, w_p)
    area = math.pi * r_p * min(r_p, w_p)
    z_sinks = torch.linspace(0.004, 0.032, B, device='cuda', dtype=torch.float64)

    ter = GpuDeformableTerrain(
        nx=32,
        ny=32,
        x_range=(-0.5, 0.5),
        y_range=(-0.5, 0.5),
        batch=B,
        material=cfg_true,
        dtype=torch.float64,
    )
    pos = torch.zeros((B, 1, 3), device='cuda', dtype=torch.float64)
    pos[:, 0, 2] = r_p - z_sinks
    vel = torch.zeros_like(pos)

    res = ter.step_contacts(pos, vel, patch_radius=r_p, patch_width=w_p, dt=0.002)
    assert isinstance(res, TerramechContactResult)
    assert bool(res.in_contact.all().item())

    p_meas = (res.normal_force[:, 0] / area).cpu().numpy()
    z_np = z_sinks.cpu().numpy()
    k_eq_true = cfg_true.k_c / b_w + cfg_true.k_phi
    p_true = k_eq_true * (z_np ** cfg_true.n_exp)

    rel_err = np.max(np.abs(p_meas - p_true) / p_true)
    assert rel_err < 1e-10

    n_fit, ln_k = np.polyfit(np.log(z_np), np.log(p_meas), 1)
    p_pred = math.exp(float(ln_k)) * (z_np ** float(n_fit))
    r2 = 1.0 - float(np.sum((p_meas - p_pred) ** 2)) / float(np.sum((p_meas - np.mean(p_meas)) ** 2))
    assert r2 > 0.999999

    # Test fit_terramech_from_mpm_curves across 2 plate widths + multi-load Janosi-Hanamoto shear curves
    b1, b2 = 0.04, 0.09
    z_grid = np.linspace(0.005, 0.035, 8)
    p1 = (cfg_true.k_c / b1 + cfg_true.k_phi) * (z_grid ** cfg_true.n_exp)
    p2 = (cfg_true.k_c / b2 + cfg_true.k_phi) * (z_grid ** cfg_true.n_exp)

    j_grid = np.linspace(0.002, 0.08, 12)
    sig_lo = np.full_like(j_grid, 5000.0)
    sig_hi = np.full_like(j_grid, 18000.0)
    j_all = np.concatenate((j_grid, j_grid))
    sig_all = np.concatenate((sig_lo, sig_hi))
    tau_all = (cfg_true.cohesion_pa + sig_all * math.tan(math.radians(cfg_true.phi_deg))) * (
        1.0 - np.exp(-j_all / cfg_true.k_shear_m)
    )

    fitted = fit_terramech_from_mpm_curves(
        sinkage_curves=[(b1, z_grid, p1), (b2, z_grid, p2)],
        shear_disp_m=j_all,
        shear_stress_pa=tau_all,
        normal_stress_pa=sig_all,
    )
    assert abs(fitted.k_c - cfg_true.k_c) / cfg_true.k_c < 0.02
    assert abs(fitted.k_phi - cfg_true.k_phi) / cfg_true.k_phi < 0.02
    assert abs(fitted.n_exp - cfg_true.n_exp) / cfg_true.n_exp < 0.02
    assert abs(fitted.cohesion_pa - cfg_true.cohesion_pa) / cfg_true.cohesion_pa < 0.02
    assert abs(fitted.phi_deg - cfg_true.phi_deg) / cfg_true.phi_deg < 0.02
    assert abs(fitted.k_shear_m - cfg_true.k_shear_m) / cfg_true.k_shear_m < 0.02

    # Also verify single-width bekker_result dict convenience path
    fitted_1w = fit_terramech_from_mpm_curves(
        bekker_result={'plate_width_m': b1, 'sinkage_m': z_grid, 'pressures_pa': p1},
        repose_deg=33.0,
    )
    k_eq_1w = fitted_1w.k_c / b1 + fitted_1w.k_phi
    assert abs(k_eq_1w - (cfg_true.k_c / b1 + cfg_true.k_phi)) / (cfg_true.k_c / b1 + cfg_true.k_phi) < 1e-4
    assert abs(fitted_1w.n_exp - cfg_true.n_exp) / cfg_true.n_exp < 1e-4
    assert fitted_1w.phi_deg == pytest.approx(33.0)


def test_janosi_hanamoto_analytical_parity() -> None:
    """Verify exact Janosi-Hanamoto tau(j) = (c + sigma * tan(phi)) * (1 - exp(-j / K)) (< 1e-5)."""
    cfg = TerramechMaterialCfg(
        k_c=1000.0,
        k_phi=1.0e6,
        n_exp=1.0,
        k_unload=1.0e7,
        k_slip_sink=0.0,
        cohesion_pa=4200.0,
        phi_deg=29.0,
        k_shear_m=0.018,
        mu_fwd=1.0,
        mu_rev=1.0,
        mu_lat=1.0,
        k_bulldoze=0.0,
        damping_ns_m3=0.0,
    )
    ter = GpuDeformableTerrain(
        nx=48,
        ny=48,
        x_range=(-1.0, 1.0),
        y_range=(-1.0, 1.0),
        batch=1,
        material=cfg,
        dtype=torch.float64,
    )
    r_p = 0.03
    w_p = 0.03
    area = math.pi * r_p * w_p
    z_sink = 0.010
    v_slide = 0.15
    dt = 0.005

    pos = torch.tensor([[[0.0, 0.0, r_p - z_sink]]], device='cuda', dtype=torch.float64)
    vel = torch.tensor([[[v_slide, 0.0, 0.0]]], device='cuda', dtype=torch.float64)

    max_rel_err = 0.0
    for step in range(1, 25):
        res = ter.step_contacts(pos, vel, patch_radius=r_p, patch_width=w_p, dt=dt, update_terrain=False)
        j_expected = step * v_slide * dt
        assert abs(float(res.slip_j[0, 0].item()) - j_expected) < 1e-12

        p_n = float(res.normal_force[0, 0].item()) / area
        tau_analytical = (cfg.cohesion_pa + p_n * math.tan(math.radians(cfg.phi_deg))) * (
            1.0 - math.exp(-j_expected / cfg.k_shear_m)
        )
        tau_gpu_field = float(res.shear_stress_pa[0, 0].item())
        tau_from_force = float((-res.force_w[0, 0, 0]).item()) / area

        rel_field = abs(tau_gpu_field - tau_analytical) / max(tau_analytical, 1e-9)
        rel_force = abs(tau_from_force - tau_analytical) / max(tau_analytical, 1e-9)
        max_rel_err = max(max_rel_err, rel_field, rel_force)

    assert max_rel_err < 1e-5

    # Lift off and verify shear displacement j decays cleanly
    pos_air = torch.tensor([[[0.0, 0.0, r_p + 0.05]]], device='cuda', dtype=torch.float64)
    j_before = float(ter.slip_j[0, 0].item())
    res_air = ter.step_contacts(pos_air, vel, patch_radius=r_p, patch_width=w_p, dt=0.05)
    assert not bool(res_air.in_contact[0, 0].item())
    assert float(res_air.slip_j[0, 0].item()) < j_before * 0.7


def test_permanent_rut_unloading_slip_sinkage_and_rim_conservation() -> None:
    """Verify permanent rutting, stiff elastic unloading/reloading, slip-sinkage, and rim mass balance."""
    cfg = TerramechMaterialCfg(
        k_c=990.0,
        k_phi=1.5e6,
        n_exp=1.1,
        k_unload=8.0e6,
        k_slip_sink=0.25,
        cohesion_pa=0.0,
        phi_deg=34.0,
        k_shear_m=0.02,
        damping_ns_m3=0.0,
        rim_fraction=1.0,
    )
    ter = GpuDeformableTerrain(
        nx=64,
        ny=64,
        x_range=(-0.8, 0.8),
        y_range=(-0.8, 0.8),
        batch=2,
        material=cfg,
        dtype=torch.float32,
    )
    r_p = 0.045
    # Env 0: pure static multi-wheel overlapping press; Env 1: sliding with Wong-Reece slip-sinkage
    pos = torch.tensor(
        [
            [[-0.02, 0.0, r_p - 0.020], [0.02, 0.0, r_p - 0.018]],
            [[-0.02, 0.0, r_p - 0.020], [0.02, 0.0, r_p - 0.018]],
        ],
        device='cuda',
        dtype=torch.float32,
    )
    vel = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.35, 0.0, 0.0], [0.35, 0.0, 0.0]],
        ],
        device='cuda',
        dtype=torch.float32,
    )

    for _ in range(10):
        ter.step_contacts(pos, vel, patch_radius=r_p, dt=0.004)
        pos[1, :, 0] += vel[1, :, 0] * 0.004

    assert ter.check_finite()
    assert bool((ter.rut_grid <= 0.0).all().item())
    assert bool((ter.rim_grid >= 0.0).all().item())

    # Permanent rut exists and slip-sinkage env excavated deeper rut than static env
    rut_static_min = float(ter.rut_grid[0].min().item())
    rut_slip_min = float(ter.rut_grid[1].min().item())
    assert rut_static_min < -0.012
    assert rut_slip_min < rut_static_min - 0.002

    # Exact mass balance across overlapping footprints: |sum(rut + rim)| / sum(|rut|) < 0.02
    for b in range(2):
        rut_abs = float(ter.rut_grid[b].abs().sum().item())
        net_vol = float((ter.rut_grid[b] + ter.rim_grid[b]).sum().item())
        assert rut_abs > 0.0
        assert abs(net_vol) / rut_abs < 1e-4

    # Lift off env 0 -> zero force, rut persists permanently
    pos_lift = pos.clone()
    pos_lift[:, :, 2] = r_p + 0.02
    res_lift = ter.step_contacts(pos_lift, torch.zeros_like(vel), patch_radius=r_p, dt=0.004)
    assert not bool(res_lift.in_contact.any().item())
    assert float(res_lift.force_w.abs().max().item()) == 0.0
    assert float(ter.rut_grid[0].min().item()) == pytest.approx(rut_static_min, abs=1e-6)

    # Reload inside pre-compacted env 0 rut slightly -> stiff elastic unloading/reloading branch
    x32 = ter.x_range[0] + 32 * ter.dx
    y32 = ter.y_range[0] + 32 * ter.dy
    z_surf_rut = float(ter.effective_height()[0, 32, 32].item())
    dz_small = 0.001
    pos_reload = torch.tensor(
        [
            [[x32, y32, r_p + z_surf_rut - dz_small], [0.0, 0.0, r_p + 0.1]],
            [[0.0, 0.0, r_p + 0.1], [0.0, 0.0, r_p + 0.1]],
        ],
        device='cuda',
        dtype=torch.float32,
    )
    res_reload = ter.step_contacts(
        pos_reload, torch.zeros_like(vel), patch_radius=r_p, dt=0.004, update_terrain=False
    )
    area = math.pi * r_p * r_p
    p_reload = float(res_reload.normal_force[0, 0].item()) / area
    assert p_reload == pytest.approx(cfg.k_unload * dz_small, rel=0.02)


def test_avalanche_repose_angle_and_volume_conservation() -> None:
    """Avalanche slumping relaxes steep mound toward tan(phi_deg) with < 1e-5 relative volume error."""
    nx = ny = 49
    xs = torch.linspace(-0.6, 0.6, nx, dtype=torch.float64)
    ys = torch.linspace(-0.6, 0.6, ny, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, ys, indexing='ij')
    rad = torch.hypot(gx, gy)
    # Steep sand cone (initial slope ~ 0.30 / 0.15 = 2.0 => ~63 deg, steeper than all phi)
    steep_mound = (0.30 * (1.0 - rad / 0.15)).clamp_min(0.0)

    phis = (24.0, 34.0, 42.0)
    final_slopes: list[float] = []
    apex_heights: list[float] = []

    for phi_deg in phis:
        cfg = TerramechMaterialCfg(phi_deg=phi_deg, slump_rate=0.50)
        ter = GpuDeformableTerrain(
            nx=nx,
            ny=ny,
            x_range=(-0.6, 0.6),
            y_range=(-0.6, 0.6),
            batch=1,
            material=cfg,
            dtype=torch.float64,
        )
        ter.rim_grid[0].copy_(steep_mound.to(device='cuda', dtype=torch.float64))
        vol0 = float((ter.rut_grid + ter.rim_grid).sum().item())

        ter.relax_avalanche(n_iters=220)
        assert ter.check_finite()

        vol1 = float((ter.rut_grid + ter.rim_grid).sum().item())
        assert abs(vol1 - vol0) / max(abs(vol0), 1e-12) < 1e-10

        z_end = ter.effective_height()[0]
        # Measure steepest axial and diagonal pairwise slope across grid
        dh_x = (z_end[1:, :] - z_end[:-1, :]).abs() / ter.dx
        dh_y = (z_end[:, 1:] - z_end[:, :-1]).abs() / ter.dy
        dh_d1 = (z_end[1:, 1:] - z_end[:-1, :-1]).abs() / ter.d_diag
        dh_d2 = (z_end[1:, :-1] - z_end[:-1, 1:]).abs() / ter.d_diag
        max_slope = max(
            float(dh_x.max().item()),
            float(dh_y.max().item()),
            float(dh_d1.max().item()),
            float(dh_d2.max().item()),
        )
        tan_phi = math.tan(math.radians(phi_deg))
        assert max_slope <= tan_phi * 1.03 + 1e-4
        assert max_slope >= tan_phi * 0.85
        final_slopes.append(max_slope)
        apex_heights.append(float(z_end.max().item()))

    # Higher friction angle retains steeper slope and taller apex
    assert final_slopes[0] < final_slopes[1] < final_slopes[2]
    assert apex_heights[0] < apex_heights[1] < apex_heights[2]


def test_anisotropic_drawbar_bulldozing_and_sdf_bridge_parity() -> None:
    """Verify F_rev / F_fwd >= 2.5x, Rankine bulldozing, and GridHeightFieldSDF bridge parity."""
    cfg = TerramechMaterialCfg(
        k_c=990.0,
        k_phi=1.528e6,
        n_exp=1.1,
        k_unload=8.0e6,
        cohesion_pa=500.0,
        phi_deg=34.0,
        k_shear_m=0.015,
        mu_fwd=0.12,
        mu_rev=1.00,
        mu_lat=0.80,
        k_bulldoze=1.0,
        damping_ns_m3=0.0,
    )
    ter = GpuDeformableTerrain(
        nx=65,
        ny=65,
        x_range=(-0.8, 0.8),
        y_range=(-0.8, 0.8),
        batch=2,
        material=cfg,
        max_contacts=1,
        dtype=torch.float64,
    )
    r_p = 0.05
    w_p = 0.03
    z_sink = 0.008

    # Env 0 moves forward (+X aligned with fwd_w), Env 1 slips backward (-X opposite fwd_w)
    pos = torch.tensor(
        [[[0.0, 0.0, r_p - z_sink]], [[0.0, 0.0, r_p - z_sink]]],
        device='cuda',
        dtype=torch.float64,
    )
    vel = torch.tensor(
        [[[0.35, 0.0, 0.0]], [[-0.35, 0.0, 0.0]]],
        device='cuda',
        dtype=torch.float64,
    )
    fwd = torch.tensor(
        [[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
        device='cuda',
        dtype=torch.float64,
    )
    for _ in range(12):
        res = ter.step_contacts(pos, vel, fwd_w=fwd, patch_radius=r_p, patch_width=w_p, dt=0.005, update_terrain=False)

    f_fwd = abs(float(res.force_w[0, 0, 0].item()))
    f_rev = abs(float(res.force_w[1, 0, 0].item()))
    assert f_rev / max(f_fwd, 1e-9) >= 2.5

    # Verify Rankine bulldozing force against analytical 0.5 * k_bul * rho * g * K_p * w * h_berm^2
    # On nx=65 over [-0.8, 0.8], dx=0.025m: ix=32 is x=0.0, ix=33 is x=0.025, ix=34 is x=0.050=r_p.
    h_berm = 0.04
    ter.rim_grid[:, 34:46, 28:37] = h_berm
    pos_b = torch.tensor([[[0.0, 0.0, r_p - z_sink]], [[0.0, 0.0, r_p - z_sink]]], device='cuda', dtype=torch.float64)
    j_snap = ter.slip_j.clone()
    res_with_bul = ter.step_contacts(
        pos_b, vel, fwd_w=fwd, patch_radius=r_p, patch_width=w_p, dt=0.005, slip_j=j_snap.clone(), update_terrain=False
    )
    cfg_nobul = TerramechMaterialCfg(**{**vars(cfg), 'k_bulldoze': 0.0})
    ter_nobul = GpuDeformableTerrain(
        nx=65,
        ny=65,
        x_range=(-0.8, 0.8),
        y_range=(-0.8, 0.8),
        batch=2,
        material=cfg_nobul,
        max_contacts=1,
        dtype=torch.float64,
    )
    ter_nobul.rim_grid.copy_(ter.rim_grid)
    res_no_bul = ter_nobul.step_contacts(
        pos_b, vel, fwd_w=fwd, patch_radius=r_p, patch_width=w_p, dt=0.005, slip_j=j_snap.clone(), update_terrain=False
    )
    # Only env 0 moves toward +X into the +X berm (h_tot_ahead = h_berm + z_sink)
    z_ah_expected = h_berm + z_sink
    kp = (1.0 + math.sin(math.radians(cfg.phi_deg))) / (1.0 - math.sin(math.radians(cfg.phi_deg)))
    f_bul_analytical = 0.5 * cfg.k_bulldoze * cfg.rho_soil * 9.81 * kp * w_p * (z_ah_expected ** 2)
    f_bul_meas = abs(float((res_with_bul.force_w[0, 0, 0] - res_no_bul.force_w[0, 0, 0]).item()))
    assert abs(f_bul_meas - f_bul_analytical) / f_bul_analytical < 1e-6

    # Verify GridHeightFieldSDF bridge parity on deformed terrain
    ter.reset()
    ter.step_contacts(pos, vel, fwd_w=fwd, patch_radius=r_p, patch_width=w_p, dt=0.005, update_terrain=True)
    hf = ter.to_grid_heightfield(env_idx=0, interpolation='bilinear')
    assert isinstance(hf, GridHeightFieldSDF)

    probe = torch.tensor(
        [[[0.0125, -0.0125, 0.1], [-0.0375, 0.0375, 0.1], [0.2125, -0.1375, 0.1]]],
        device='cuda',
        dtype=torch.float64,
    )
    q_sdf = hf.query(probe)
    # Evaluate z_surface from GridHeightFieldSDF vs GpuDeformableTerrain probe
    z_sdf = probe[..., 2] - q_sdf.phi / q_sdf.normal[..., 2]
    res_probe = ter.step_contacts(
        torch.stack((probe[..., 0], probe[..., 1], z_sdf + r_p - 1e-4), dim=-1)[0:1].expand(2, -1, -1),
        torch.zeros((2, 3, 3), device='cuda', dtype=torch.float64),
        patch_radius=r_p,
        dt=0.002,
        update_terrain=False,
    )
    assert float((res_probe.penetration[0] - 1e-4).abs().max().item()) < 1e-9
    cos_align = float((res_probe.normal_w[0] * q_sdf.normal[0]).sum(-1).min().item())
    assert cos_align > 0.999


def test_selective_reset_and_b4096_rl_throughput() -> None:
    """Benchmark B=4096, M=20 parallel RL throughput and verify zero-host-sync selective reset."""
    B, M = 4096, 20
    ter = GpuDeformableTerrain(
        nx=64,
        ny=64,
        x_range=(-1.2, 1.2),
        y_range=(-1.2, 1.2),
        batch=B,
        material='dry_sand',
        max_contacts=M,
        dtype=torch.float32,
    )

    gen = torch.Generator(device='cpu').manual_seed(42)
    px = torch.rand((B, M), generator=gen) * 1.4 - 0.7
    py = torch.rand((B, M), generator=gen) * 1.4 - 0.7
    r_p = 0.028
    pz = torch.full((B, M), r_p - 0.008)
    pos = torch.stack((px, py, pz), dim=-1).to(device='cuda', dtype=torch.float32).contiguous()
    vel = torch.zeros((B, M, 3), device='cuda', dtype=torch.float32)
    vel[:, :, 0] = 0.25

    # Warmup NVRTC kernel + caching allocator
    for _ in range(5):
        res = ter.step_contacts(pos, vel, patch_radius=r_p, dt=0.004)
    torch.cuda.synchronize()

    n_steps = 50
    t0 = time.perf_counter()
    for _ in range(n_steps):
        res = ter.step_contacts(pos, vel, patch_radius=r_p, dt=0.004)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    env_steps_per_s = (B * n_steps) / max(elapsed, 1e-9)
    print(f'[Wave16 RL Benchmark] B={B}, M={M}, {n_steps} steps in {elapsed:.4f}s -> {env_steps_per_s:,.0f} env-steps/s')

    assert ter.check_finite()
    assert torch.isfinite(res.force_w).all().item()
    assert env_steps_per_s > 200_000.0

    # Selective reset of even environments only
    env_mask = (torch.arange(B, device='cuda') % 2) == 0
    ter.reset(env_mask=env_mask)
    assert float(ter.rut_grid[0].abs().max().item()) == 0.0
    assert float(ter.rim_grid[0].abs().max().item()) == 0.0
    assert float(ter.slip_j[0].abs().max().item()) == 0.0
    assert float(ter.rut_grid[1].abs().max().item()) > 0.0
    assert float(ter.slip_j[1].abs().max().item()) > 0.0


def test_from_grid_heightfield_batched_base_and_per_site_aniso() -> None:
    """Verify GridHeightFieldSDF constructor, batched base_h [B, Nx, Ny], and per-site mu_aniso."""
    hf = GridHeightFieldSDF.from_rough_perlin(
        41, 41, (-0.8, 0.8), (-0.8, 0.8), amplitude=0.02, octaves=3, seed=7, interpolation='bilinear'
    )
    ter_hf = GpuDeformableTerrain.from_grid_heightfield(hf, batch=2, material='turf_grass')
    assert ter_hf.nx == 41 and ter_hf.ny == 41
    assert torch.allclose(ter_hf.effective_height()[0], hf.heights.to('cuda', dtype=torch.float32), atol=1e-6)

    # Batched base_h [B, Nx, Ny] with different elevation per env + per-site mu_aniso [M, 3]
    base_b = torch.zeros((2, 33, 33), device='cuda', dtype=torch.float64)
    base_b[1] = 0.05
    ter_b = GpuDeformableTerrain(
        33, 33, (-0.5, 0.5), (-0.5, 0.5),
        batch=2,
        material=TerramechMaterialCfg(cohesion_pa=0.0, phi_deg=34.0, k_shear_m=0.01, k_bulldoze=0.0, damping_ns_m3=0.0),
        base_h=base_b,
        max_contacts=2,
        dtype=torch.float64,
    )
    r_p = 0.03
    pos = torch.tensor(
        [
            [[0.0, 0.0, r_p - 0.008], [0.1, 0.0, r_p - 0.008]],
            [[0.0, 0.0, 0.05 + r_p - 0.008], [0.1, 0.0, 0.05 + r_p - 0.008]],
        ],
        device='cuda',
        dtype=torch.float64,
    )
    vel = torch.tensor(
        [
            [[0.25, 0.0, 0.0], [-0.25, 0.0, 0.0]],
            [[0.25, 0.0, 0.0], [-0.25, 0.0, 0.0]],
        ],
        device='cuda',
        dtype=torch.float64,
    )
    mu_site = torch.tensor([[0.15, 1.0, 0.7], [0.15, 1.0, 0.7]], device='cuda', dtype=torch.float64)
    for _ in range(10):
        res = ter_b.step_contacts(pos, vel, patch_radius=r_p, mu_aniso=mu_site, dt=0.005, update_terrain=False)
    assert torch.allclose(res.force_w[0], res.force_w[1], rtol=1e-6, atol=1e-9)
    f_site_fwd = abs(float(res.force_w[0, 0, 0].item()))
    f_site_rev = abs(float(res.force_w[0, 1, 0].item()))
    assert f_site_rev / max(f_site_fwd, 1e-9) == pytest.approx(1.0 / 0.15, rel=1e-3)

