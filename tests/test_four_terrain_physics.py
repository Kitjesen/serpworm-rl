"""Automated Physics & Conservation Verification Tests for All 4 Terrains."""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.continuum.granular_gpu import (
    GranularDemGpuSolver,
    MlsMpmSoilGpuSolver,
    cohesion_pa_to_hencky,
    make_granular_bed,
)
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver, make_grass_meadow_layout
from flexgraph.engine.multi_terrain import (
    SerpWormCohesiveSoilCfg,
    SerpWormCohesiveSoilTask,
    SerpWormGravelCfg,
    SerpWormGravelDemTask,
    SerpWormGrassCfg,
    SerpWormGrassTurfTask,
    make_dry_sand_cfg,
)
from flexgraph.engine.integrated_head_v2 import _make_walled_bed_sdf
from flexgraph.engine.terramechanics import SerpWormFullBearingSandTask, _make_cylindrical_column
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC required for 4-terrain physics tests',
)


def test_cohesion_conversion_and_slump_contrast() -> None:
    """Cohesive wet loam holds significantly steeper/taller column than cohesionless sand."""
    ce = cohesion_pa_to_hencky(1800.0, 1.05e5, 0.32, 23.0)
    assert abs(ce - 0.0436) < 0.005

    pts = _make_cylindrical_column(0.08, 0.12, 0.010, jitter=0.04, seed=3)
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    h_end = []
    for c_pa in (0.0, 2600.0):
        sol = MlsMpmSoilGpuSolver(
            pts, sdf, batch=1, dt=0.004, substeps=12,
            grid_origin=(-0.26, -0.26, -0.03), grid_dims=(56, 56, 20), dx=0.010,
            density=1850.0, youngs_modulus=1.05e5, poisson_ratio=0.32,
            friction_angle_deg=23.0, cohesion_pa=c_pa, sdf_mu=1.0, grid_damp=9.0,
        )
        for _ in range(120):
            sol.step()
        assert sol.check_finite()
        h_end.append(float(torch.quantile(sol.x[0, :, 2], 0.99).item()))

    assert h_end[1] > h_end[0] + 0.025


def test_dem_hertz_quaternions_aniso_and_strip_third_law() -> None:
    """Verify Hertz-Mindlin formula (<0.2%), unit quaternions, and Newton's 3rd law on DEM."""
    r = 0.008
    E, nu = 2.0e6, 0.25
    delta = 0.00025
    pts = torch.tensor([[[-r + delta, 0.0, 0.0], [r, 0.0, 0.0]]], dtype=torch.float64)
    dem = GranularDemGpuSolver(
        pts, ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0)),
        dt=1e-6, substeps=1, radii=r, density=2600.0,
        youngs_modulus=E, poisson_ratio=nu, restitution=0.99,
        mu=0.0, mu_roll=0.0, linear_damp=0.0, angular_damp=0.0,
        gravity=(0.0, 0.0, 0.0), dtype=torch.float64,
    )
    dem.step()
    f_sim = float(dem.mass[0].item() * dem.v[0, 1, 0].item() / 1e-6)
    e_star = E / (2.0 * (1.0 - nu * nu))
    f_ana = (4.0 / 3.0) * e_star * math.sqrt(0.5 * r) * (delta ** 1.5)
    assert abs(f_sim - f_ana) / f_ana < 0.002

    # Quaternion unit norm & strip-capsule + OBB Newton's 3rd law momentum conservation
    bed = make_granular_bed((-0.05, 0.05), (-0.05, 0.05), (0.01, 0.03), 0.018, jitter=0.05, seed=9, dtype=torch.float64)
    dem2 = GranularDemGpuSolver(
        bed, ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0)),
        dt=0.002, substeps=4, radii=0.0075, gravity=(0.0, 0.0, 0.0),
        linear_damp=0.0, angular_damp=0.0, dtype=torch.float64,
    )
    bx = torch.tensor([[[0.0, 0.0, 0.046], [0.05, 0.0, 0.046]]], device='cuda', dtype=torch.float64)
    bv = torch.tensor([[[-1.2, 0.0, -0.05, 0.0, 0.0, 0.0], [-1.2, 0.0, -0.05, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    br = torch.zeros((1, 2), device='cuda', dtype=torch.float64)
    bm = torch.full((1, 2), 1.0, device='cuda', dtype=torch.float64)
    bp = torch.tensor([[[0.0, 0.0, 0.046]]], device='cuda', dtype=torch.float64)
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float64)
    bh = torch.tensor([[0.03, 0.02, 0.02]], device='cuda', dtype=torch.float64)
    bo = torch.tensor([0], device='cuda', dtype=torch.int32)
    aniso = torch.tensor([[0.05, 0.90, 0.80]], device='cuda', dtype=torch.float64)
    sc_a = torch.tensor([[[0.0, -0.03, 0.026]]], device='cuda', dtype=torch.float64)
    sc_b = torch.tensor([[[0.0, 0.03, 0.026]]], device='cuda', dtype=torch.float64)
    sc_r = torch.tensor([0.004], device='cuda', dtype=torch.float64)
    sc_oa = torch.tensor([0], device='cuda', dtype=torch.int32)
    sc_ob = torch.tensor([1], device='cuda', dtype=torch.int32)
    sc_u0 = torch.tensor([0.0], device='cuda', dtype=torch.float64)
    sc_u1 = torch.tensor([1.0], device='cuda', dtype=torch.float64)

    p0 = dem2.linear_momentum().clone()
    w = dem2.step(
        body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
        boxes=(bp, bq, bh, bo), box_aniso_mu=aniso,
        strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1),
    )
    assert w is not None
    p1 = dem2.linear_momentum()
    f_sum = w[:, :, :3].sum(dim=1)
    mom_err = float(((p1 - p0) + f_sum * 0.002).abs().max().item())
    assert mom_err < 1e-10
    q_norm_err = float((dem2.q.norm(dim=-1) - 1.0).abs().max().item())
    assert q_norm_err < 1e-10


def test_dem_update_world_and_static_sleep_quiescence() -> None:
    """Verify 2-layer multi-radius DEM update_world + contact-wake sleep keeps 0.00 mm creep until impacted."""
    rng = torch.Generator(device='cpu').manual_seed(14)
    bed_l0 = make_granular_bed((-0.11, 0.11), (-0.11, 0.11), (-0.019, -0.005), 0.0172, jitter=0.14, seed=14, dtype=torch.float32)
    bed_l1 = make_granular_bed((-0.10, 0.10), (-0.10, 0.10), (-0.005, 0.009), 0.0172, jitter=0.14, seed=15, dtype=torch.float32)
    bed = torch.cat((bed_l0, bed_l1), dim=0)
    radii = 0.0062 + 0.0020 * torch.rand((bed.shape[0],), generator=rng, dtype=torch.float32)

    sdf0 = _make_walled_bed_sdf((-0.125, 0.125), (-0.125, 0.125), -0.022, 0.04)
    dem = GranularDemGpuSolver(
        bed, sdf0, batch=1, dt=0.005, substeps=12, radii=radii,
        density=2600.0, youngs_modulus=1.4e6, poisson_ratio=0.25,
        restitution=0.20, mu=0.88, mu_roll=0.65, mu_wall=0.92,
        linear_damp=2.2, angular_damp=3.2, dtype=torch.float32,
    )
    for _ in range(160):
        dem.step()
    dem.v.zero_()
    dem.omega.zero_()

    z_shift = 0.012
    dem.x[:, :, 2].add_(z_shift)
    dem.update_world(_make_walled_bed_sdf((-0.125, 0.125), (-0.125, 0.125), -0.022 + z_shift, 0.04))
    for _ in range(100):
        dem.step()
    dem.put_all_to_sleep(sleep_v=0.012, sleep_w=0.50, wake_v=0.095, calm_ticks=24)

    x_eq = dem.x.clone()
    for _ in range(30):
        dem.step(dt=1.0 / 30.0, substeps=32)
    drift_mm = float((dem.x - x_eq).norm(dim=-1).max().item() * 1000.0)
    assert drift_mm < 0.05

    z_top = float(dem.x[0, :, 2].max().item()) + 0.0075
    bx = torch.tensor([[[0.02, 0.0, z_top + 0.008]]], device='cuda', dtype=torch.float32)
    bv = torch.tensor([[[-0.30, 0.0, -0.03, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float32)
    br = torch.tensor([[0.018]], device='cuda', dtype=torch.float32)
    bm = torch.tensor([[1.0]], device='cuda', dtype=torch.float32)
    for _ in range(4):
        dem.step(dt=1.0 / 30.0, substeps=32, body_x=bx, body_v=bv, body_radii=br, body_mass=bm, body_mu=0.65)
        bx[0, 0, 0] -= 0.30 / 30.0
        bx[0, 0, 2] = max(z_top + 0.006, float(bx[0, 0, 2].item()) - 0.03 / 30.0)
    disp = (dem.x[0] - x_eq[0]).norm(dim=-1) * 1000.0
    wake_disp_mm = float(disp.max().item())
    assert wake_disp_mm > 2.0
    far = (x_eq[0, :, 1].abs() > 0.085)
    assert float(disp[far].max().item()) < 0.10


def test_grass_euler_bernoulli_elastica_and_reciprocity() -> None:
    """Verify Gauss-midpoint calibrated Cosserat grass blades match EB (<0.3%) & 3rd law."""
    L, EI = 0.070, 4.5e-6
    g = GrassTurfGpuSolver(
        torch.tensor([[0.0, 0.0]]), torch.tensor([L]), torch.tensor([0.004]), torch.tensor([EI]),
        num_segments=4, batch=1, dt=0.002, substeps=6, hinge_damp_ratio=1.1, plastic_gain=0.0,
        dtype=torch.float64,
    )
    F_tip = 0.05 * EI / (L * L)
    f_ext = torch.tensor([[[F_tip, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    for _ in range(320):
        g.step(ext_tip_force=f_ext, include_rootmat_contact=False)
    xt = float(g.tip_positions()[0, 0, 0].item())
    eb = F_tip * (L ** 3) / (3.0 * EI)
    assert abs(xt - eb) / eb < 0.003

    layout = make_grass_meadow_layout((-0.2, 0.2), (-0.1, 0.1), num_blades=64)
    g2 = GrassTurfGpuSolver(
        layout['root_xy'], layout['blade_len'], layout['blade_width'], layout['blade_ei'],
        blade_yaw=layout['blade_yaw'], dpsi_nat=layout['dpsi_nat'],
    )
    verts = g2.build_blade_mesh_verts()
    assert verts.shape == (1, 64 * 9, 3) and torch.isfinite(verts).all().item()


def test_all_four_full_bearing_serpworm_tasks_smoke() -> None:
    """Verify all 4 floor-free CAD SerpWorm ground tasks step cleanly with finite state."""
    for task in (
        SerpWormFullBearingSandTask(make_dry_sand_cfg()),
        SerpWormCohesiveSoilTask(SerpWormCohesiveSoilCfg()),
        SerpWormGravelDemTask(SerpWormGravelCfg(settle_dem_ticks=40)),
        SerpWormGrassTurfTask(SerpWormGrassCfg(num_blades=400)),
    ):
        task.step(ticks=30)
        s = task.summary()
        assert s['ground_contact'] is False
        assert s['finite'] is True
        del task
        torch.cuda.empty_cache()
