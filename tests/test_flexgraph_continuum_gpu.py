"""Live RTX 5060 GPU Verification Suite for `flexgraph.continuum`.

Verifies:
  1. Watertight mesh generators (`make_tet_box`, `make_tet_cube_sphere`, `make_cloth_grid`)
  2. 3D Stable Neo-Hookean FEM (`SoftTetGpuSolver`): analytical Young's modulus uniaxial
     compression parity AND severe inversion (`J < 0`) recovery with zero NaNs
  3. 2D Thin-Shell / Cloth (`ClothShellGpuSolver`): pinned cloth draping smoothly over an
     SDF sphere obstacle without penetration or NaN
  4. 3D Spatial-Hash DEM (`GranularDemGpuSolver`): granular column collapse settling to a
     physically realistic angle of repose (22°–38°)
  5. 3D Drucker-Prager MLS-MPM (`MlsMpmSoilGpuSolver`): sand column collapse settling to a
     physically realistic angle of repose (22°–38°)
  6. Two-Way Coupling & Free-Space Linear Momentum Conservation (`|dp_total| / |p| < 1e-4`)
     across SoftTet, DEM, and MLS-MPM in `MultiPhysicsWorld` + standalone `couple_rigid_bodies`
  7. End-to-End `MultiPhysicsWorld` Coupled Robot Demos:
     - `TendonSoftGripper` (`FlexGraphGpuSolver`) grasping & squeezing a `SoftTetGpuSolver` cube
     - `SerpWorm` (`FlexGraphGpuSolver`) crawling on live 3D GPU `GranularDemGpuSolver` grains
     - `FlexSpineCrawler` (`FlexGraphGpuSolver`) walking on live 3D GPU `MlsMpmSoilGpuSolver` soil
  8. Live RTX 5060 Throughput Benchmarks (Neo-Hookean tets/s, DEM particles/s, MLS-MPM particles/s)
"""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph.continuum import (
    ClothShellGpuSolver,
    GranularDemGpuSolver,
    MlsMpmSoilGpuSolver,
    MultiPhysicsWorld,
    SoftTetGpuSolver,
    make_cloth_grid,
    make_granular_bed,
    make_granular_column,
    make_tet_box,
    make_tet_cube_sphere,
)
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available
from flexgraph.graph import (
    RigidBodySpec,
    RigidFlexGraph,
    build_flexspine_crawler_graph,
    build_serpworm_graph,
    build_tendon_soft_gripper_graph,
)
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF, SphereSDF

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC runtime required for flexgraph.continuum tests',
)


def _measure_angle_of_repose_deg(
    pos: torch.Tensor,
    z_floor: float = 0.0,
    n_bins: int = 12,
) -> tuple[float, float, float]:
    """Estimate conical/frustum pile angle of repose (deg), peak height, and base radius.

    Bins particles radially over [0, R98], computes the 95th-percentile surface height
    per annulus, selects the sloping avalanche flank (0.15 * H_peak <= h <= 0.85 * H_peak,
    excluding the flat frustum plateau and stray rim grains), and fits h(r) = a - m * r.
    """
    pts = pos.detach().to(device='cpu', dtype=torch.float64)
    cx = float(pts[:, 0].median().item())
    cy = float(pts[:, 1].median().item())
    r = torch.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    z = pts[:, 2] - float(z_floor)

    r98 = float(torch.quantile(r, 0.98).item())
    h_peak = float(torch.quantile(z, 0.99).item())
    edges = torch.linspace(0.0, r98, n_bins + 1, dtype=torch.float64)

    rs: list[float] = []
    hs: list[float] = []
    for k in range(n_bins):
        mask = (r >= edges[k]) & (r < edges[k + 1])
        if int(mask.sum().item()) >= 15:
            hk = float(torch.quantile(z[mask], 0.95).item())
            if 0.15 * h_peak <= hk <= 0.85 * h_peak:
                rs.append(float(0.5 * (edges[k] + edges[k + 1])))
                hs.append(hk)

    assert len(rs) >= 3, f'Insufficient populated sloping flank bins: {len(rs)}'
    r_t = torch.tensor(rs, dtype=torch.float64)
    h_t = torch.tensor(hs, dtype=torch.float64)
    rm = r_t.mean()
    hm = h_t.mean()
    slope = -float(((r_t - rm) * (h_t - hm)).sum().item() / ((r_t - rm) ** 2).sum().clamp_min(1e-12).item())
    angle_deg = math.degrees(math.atan(max(slope, 0.0)))
    return angle_deg, h_peak, r98


def _make_single_free_sphere_robot(
    pos: tuple[float, float, float],
    vel: tuple[float, float, float],
    *,
    mass: float = 0.15,
    radius: float = 0.035,
    batch: int = 1,
    dtype: torch.dtype = torch.float64,
    dt: float = 0.001,
) -> FlexGraphGpuSolver:
    """Create a zero-gravity, zero-damping single free rigid sphere FlexGraphGpuSolver."""
    I_s = 0.4 * mass * radius * radius
    graph = RigidFlexGraph(
        name='free_sphere',
        bodies=[
            RigidBodySpec(
                name='ball',
                mass_kg=mass,
                inertia_diag=(I_s, I_s, I_s),
                rest_pose_7d=(pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=radius,
                rayleigh_alpha=0.0,
            )
        ],
        beams=[],
        gravity=(0.0, 0.0, 0.0),
    )
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    solver = FlexGraphGpuSolver(
        graph,
        empty_world,
        batch=batch,
        dt=dt,
        device='cuda',
        dtype=dtype,
    )
    solver.v[:, 0, 0] = vel[0]
    solver.v[:, 0, 1] = vel[1]
    solver.v[:, 0, 2] = vel[2]
    return solver


# ---------------------------------------------------------------------------
# 1. Watertight Mesh Generators
# ---------------------------------------------------------------------------
def test_mesh_generators_watertight_and_oriented():
    verts, tets = make_tet_box(3, 4, 2, size=(0.12, 0.16, 0.08), center=(0.1, -0.2, 0.05))
    assert verts.shape == (4 * 5 * 3, 3)
    assert tets.shape == (5 * 3 * 4 * 2, 4)
    v0, v1, v2, v3 = verts[tets[:, 0]], verts[tets[:, 1]], verts[tets[:, 2]], verts[tets[:, 3]]
    vols = torch.sum(torch.linalg.cross(v1 - v0, v2 - v0, dim=-1) * (v3 - v0), dim=-1) / 6.0
    assert (vols > 0.0).all(), 'All tets must have strictly positive volume'
    expected_vol = 0.12 * 0.16 * 0.08
    assert abs(float(vols.sum().item()) - expected_vol) < 1e-12

    s_verts, s_tets = make_tet_cube_sphere(radius=0.06, div=4, center=(0.0, 0.0, 0.1))
    sv0, sv1, sv2, sv3 = s_verts[s_tets[:, 0]], s_verts[s_tets[:, 1]], s_verts[s_tets[:, 2]], s_verts[s_tets[:, 3]]
    svols = torch.sum(torch.linalg.cross(sv1 - sv0, sv2 - sv0, dim=-1) * (sv3 - sv0), dim=-1) / 6.0
    assert (svols > 0.0).all()
    rel = s_verts - torch.tensor([0.0, 0.0, 0.1], dtype=s_verts.dtype)
    radii = torch.linalg.vector_norm(rel, dim=-1)
    assert abs(float(radii.max().item()) - 0.06) < 1e-12

    c_verts, c_tris = make_cloth_grid(8, 6, size=(0.4, 0.3), z=0.5)
    assert c_verts.shape == (9 * 7, 3)
    assert c_tris.shape == (2 * 8 * 6, 3)
    e1 = c_verts[c_tris[:, 1]] - c_verts[c_tris[:, 0]]
    e2 = c_verts[c_tris[:, 2]] - c_verts[c_tris[:, 0]]
    nz = torch.linalg.cross(e1, e2, dim=-1)[:, 2]
    assert (nz > 0.0).all(), 'All cloth triangles must have upward +Z normals'


# ---------------------------------------------------------------------------
# 2. Stable Neo-Hookean FEM: Uniaxial Young's Modulus & Inversion Recovery
# ---------------------------------------------------------------------------
def test_soft_tet_uniaxial_compression_matches_youngs_modulus():
    L = 0.10
    E_true = 4.0e4
    nu_true = 0.30
    verts, tets = make_tet_box(3, 3, 3, size=L, origin=(0.0, 0.0, 0.0))
    # Frictionless floor at z=0 allows free lateral Poisson expansion (exact uniaxial stress!)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, 0.0))

    solver = SoftTetGpuSolver(
        verts,
        tets,
        world,
        batch=2,
        dt=0.002,
        substeps=16,
        youngs_modulus=E_true,
        poisson_ratio=nu_true,
        density=1000.0,
        rayleigh_alpha=8.0,
        kelvin_beta=0.002,
        sdf_k=3.0e4,
        sdf_c=30.0,
        sdf_mu=0.0,
        vertex_radius=0.0,
        gravity=(0.0, 0.0, 0.0),
        dtype=torch.float64,
    )

    # Identify top face vertices and distribute a uniform compressive stress sigma_zz = -E * eps_target
    eps_target = 0.025  # 2.5% small-strain uniaxial compression
    area = L * L
    F_total = E_true * eps_target * area  # N

    # Compute exact area-weighted tributary load per top-face vertex (1/4 corner, 1/2 edge, 1 interior)
    v_cpu = verts
    top_mask = v_cpu[:, 2] > (L - 1e-6)
    wx = torch.where((v_cpu[:, 0] < 1e-6) | (v_cpu[:, 0] > L - 1e-6), 0.5, 1.0)
    wy = torch.where((v_cpu[:, 1] < 1e-6) | (v_cpu[:, 1] > L - 1e-6), 0.5, 1.0)
    w_top = torch.where(top_mask, wx * wy, torch.zeros_like(wx))
    w_top = w_top / w_top.sum()

    ext_f = torch.zeros((2, solver.V, 3), device='cuda', dtype=torch.float64)
    ext_f[:, :, 2] = -F_total * w_top.to('cuda')[None, :]

    for _ in range(300):
        solver.step(ext_forces=ext_f)

    assert solver.check_finite()
    z_top = float(solver.x[0, top_mask.to('cuda'), 2].mean().item())
    z_bot = float(solver.x[0, (v_cpu[:, 2] < 1e-6).to('cuda'), 2].mean().item())
    h_eq = z_top - z_bot
    eps_zz = (L - h_eq) / L
    E_measured = (F_total / area) / eps_zz

    # Also check lateral Poisson expansion: eps_xx ≈ +nu * eps_zz
    x_max = float(solver.x[0, (v_cpu[:, 0] > L - 1e-6).to('cuda'), 0].mean().item())
    x_min = float(solver.x[0, (v_cpu[:, 0] < 1e-6).to('cuda'), 0].mean().item())
    eps_xx = ((x_max - x_min) - L) / L
    nu_measured = eps_xx / eps_zz

    rel_E_err = abs(E_measured - E_true) / E_true
    rel_nu_err = abs(nu_measured - nu_true) / nu_true
    print(
        f'\n[SoftTet Uniaxial] E_true={E_true:.1f}, E_meas={E_measured:.1f} '
        f'(rel_err={rel_E_err:.4f}), nu_meas={nu_measured:.4f} (true={nu_true:.2f})'
    )
    assert rel_E_err < 0.04, f'Youngs modulus mismatch: {E_measured:.1f} vs {E_true:.1f}'
    assert rel_nu_err < 0.08, f'Poissons ratio mismatch: {nu_measured:.4f} vs {nu_true:.2f}'


def test_soft_tet_inversion_recovery_and_sphere_bounce():
    # Squash a tet cube PAST complete inversion (J = -0.5 < 0) and verify Stable Neo-Hookean recovery!
    L = 0.08
    verts, tets = make_tet_box(3, 3, 3, size=L, center=(0.0, 0.0, 0.15))
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    solver = SoftTetGpuSolver(
        verts,
        tets,
        empty_world,
        batch=4,
        dt=0.002,
        substeps=16,
        youngs_modulus=3.0e4,
        poisson_ratio=0.32,
        density=1000.0,
        rayleigh_alpha=4.0,
        kelvin_beta=0.001,
        gravity=(0.0, 0.0, 0.0),
        dtype=torch.float32,
    )

    # Invert ALL tetrahedra along Z: z -> center_z - 0.5 * (z - center_z)  => J = -0.5!
    z_c = 0.15
    solver.x[:, :, 2] = z_c - 0.5 * (solver.x[:, :, 2] - z_c)
    vols_inverted = solver.compute_tet_volumes()
    assert float(vols_inverted.max().item()) < 0.0, 'All tets should start strictly inverted (J < 0)'

    for _ in range(250):
        solver.step()

    assert solver.check_finite(), 'Stable Neo-Hookean produced NaN during inversion recovery'
    vols_rec = solver.compute_tet_volumes()
    ratio = vols_rec / solver.rest_volumes[None, :]
    min_ratio = float(ratio.min().item())
    mean_ratio = float(ratio.mean().item())
    print(f'\n[SoftTet Inversion Recovery] min(V/V0)={min_ratio:.4f}, mean(V/V0)={mean_ratio:.4f}')
    assert min_ratio > 0.85, f'Tets failed to un-invert cleanly: min(V/V0)={min_ratio:.4f}'
    assert abs(mean_ratio - 1.0) < 0.05

    # Also smoke-test cube-sphere bouncing on SDF floor
    sv, st = make_tet_cube_sphere(radius=0.04, div=3, center=(0.0, 0.0, 0.12))
    floor_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    sph = SoftTetGpuSolver(sv, st, floor_world, batch=2, dt=0.002, substeps=12, youngs_modulus=2.5e4)
    for _ in range(120):
        sph.step()
    assert sph.check_finite()
    assert float(sph.x[:, :, 2].min().item()) > -0.005
    assert (sph.compute_tet_volumes() > 0.0).all()


# ---------------------------------------------------------------------------
# 3. 2D Thin-Shell / Cloth Draping Over SDF Sphere
# ---------------------------------------------------------------------------
def test_cloth_drape_over_sdf_sphere():
    verts, tris = make_cloth_grid(14, 14, size=0.42, z=0.34)
    sphere_center = (0.0, 0.0, 0.16)
    sphere_r = 0.095
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0),
            SphereSDF(center=sphere_center, radius_m=sphere_r),
        ]
    )
    cloth = ClothShellGpuSolver(
        verts,
        tris,
        world,
        batch=2,
        dt=0.004,
        substeps=16,
        area_density=0.25,
        k_stretch=280.0,
        c_stretch=1.0,
        k_shear=90.0,
        c_shear=0.4,
        k_bend=4e-4,
        c_bend=4e-5,
        aero_rho=1.225,
        aero_cd=0.9,
        rayleigh_alpha=1.2,
        thickness=0.003,
        sdf_mu=0.6,
    )

    # Pin two adjacent corners on one side so the cloth drapes asymmetrically across the sphere
    ny1 = 15
    pin_mask = torch.zeros((cloth.V,), dtype=torch.bool)
    pin_mask[0] = True
    pin_mask[ny1 - 1] = True
    pin_ref = cloth.rest_verts[pin_mask].clone()
    cloth.set_pins(pin_mask)

    for _ in range(250):  # 1.0 s
        cloth.step()

    assert cloth.check_finite(), 'Cloth produced NaN/Inf'
    # Pinned corners locked exactly
    pin_err = float((cloth.x[:, pin_mask.to('cuda')] - pin_ref[None]).abs().max().item())
    assert pin_err < 1e-6, f'Pinned vertices drifted by {pin_err}'

    # Check zero penetration into SDF sphere and floor
    q = world.query(cloth.x.to(dtype=torch.float64))
    min_phi = float(q.phi.min().item())
    min_z = float(cloth.x[:, :, 2].min().item())
    mean_z = float(cloth.x[:, :, 2].mean().item())
    mean_speed = float(torch.linalg.vector_norm(cloth.v, dim=-1).mean().item())
    print(
        f'\n[Cloth Drape] min_phi={min_phi:.5f} m, min_z={min_z:.4f} m, '
        f'mean_z={mean_z:.4f} m, mean_speed={mean_speed:.4f} m/s'
    )
    assert min_phi >= -0.002, f'Cloth penetrated SDF obstacle: min_phi={min_phi:.5f}'
    assert mean_z < 0.25, f'Cloth failed to drape downward: mean_z={mean_z:.4f}'
    assert mean_speed < 0.25, f'Cloth did not settle smoothly: mean_speed={mean_speed:.4f}'


# ---------------------------------------------------------------------------
# 4. Granular DEM & MLS-MPM Column Collapse Angle of Repose (22°–38°)
# ---------------------------------------------------------------------------
def test_granular_dem_column_collapse_angle_of_repose():
    r = 0.008
    # Moderate aspect-ratio cylindrical column (H0/R0 ~ 1.4, ~1560 grains) settling to static AoR
    init_pos = make_granular_column(
        14, 14, 10, radius=r, center=(0.0, 0.0), z_base=0.0, spacing_scale=2.01, jitter=0.06, cylindrical=True, seed=42
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    dem = GranularDemGpuSolver(
        init_pos,
        world,
        batch=1,
        dt=0.002,
        substeps=10,
        radii=r,
        density=2500.0,
        youngs_modulus=1.5e6,
        poisson_ratio=0.30,
        restitution=0.10,
        mu=0.82,
        mu_roll=0.45,
        mu_wall=0.85,
        linear_damp=0.25,
        angular_damp=0.6,
    )

    for _ in range(360):  # 0.72 s collapse & settle
        dem.step()

    assert dem.check_finite(), 'DEM column collapse produced NaN/Inf'
    angle_deg, h_peak, r98 = _measure_angle_of_repose_deg(dem.x[0], z_floor=0.0)
    mean_speed = float(torch.linalg.vector_norm(dem.v[0], dim=-1).mean().item())
    min_z = float(dem.x[0, :, 2].min().item())
    print(
        f'\n[DEM Column Collapse] N={dem.N}, angle_of_repose={angle_deg:.2f} deg, '
        f'H_peak={h_peak:.4f} m, R98={r98:.4f} m, mean_speed={mean_speed:.4f} m/s'
    )
    assert min_z > -0.005
    assert mean_speed < 0.08, f'DEM pile did not settle: mean_speed={mean_speed:.4f}'
    assert 22.0 <= angle_deg <= 38.0, f'DEM angle of repose {angle_deg:.2f}° outside [22°, 38°]'


def test_mls_mpm_drucker_prager_column_collapse_angle_of_repose():
    # Cylindrical Drucker-Prager sand column (H0/R0 ~ 1.45, ~6144 particles) collapsing onto rough floor
    dx = 0.014
    init_pos = make_granular_column(
        22, 22, 16,
        radius=0.0035,
        center=(0.0, 0.0),
        z_base=0.005,
        spacing_scale=2.0,
        jitter=0.15,
        cylindrical=True,
        seed=7,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    mpm = MlsMpmSoilGpuSolver(
        init_pos,
        world,
        batch=1,
        dt=0.002,
        substeps=16,
        grid_origin=(-0.30, -0.30, -0.042),
        grid_dims=(46, 46, 20),
        dx=dx,
        density=1600.0,
        youngs_modulus=6.0e5,
        poisson_ratio=0.30,
        friction_angle_deg=42.0,
        cohesion=0.0,
        particles_per_cell=8.0,
        sdf_mu=0.85,
        sdf_margin=0.5 * dx,
        grid_damp=0.30,
    )

    for _ in range(320):  # 0.64 s collapse & settle
        mpm.step()

    assert mpm.check_finite(), 'MLS-MPM column collapse produced NaN/Inf'
    angle_deg, h_peak, r98 = _measure_angle_of_repose_deg(mpm.x[0], z_floor=0.0)
    mean_speed = float(torch.linalg.vector_norm(mpm.v[0], dim=-1).mean().item())
    min_z = float(mpm.x[0, :, 2].min().item())
    print(
        f'\n[MLS-MPM Drucker-Prager Collapse] N={mpm.N}, angle_of_repose={angle_deg:.2f} deg, '
        f'H_peak={h_peak:.4f} m, R98={r98:.4f} m, mean_speed={mean_speed:.4f} m/s'
    )
    assert min_z > -0.005
    assert mean_speed < 0.08, f'MLS-MPM sand pile did not settle: mean_speed={mean_speed:.4f}'
    assert 22.0 <= angle_deg <= 38.0, f'MLS-MPM angle of repose {angle_deg:.2f}° outside [22°, 38°]'


# ---------------------------------------------------------------------------
# 5. Free-Space Two-Way Coupling Momentum Conservation (|dp_total| / |p| < 1e-4)
# ---------------------------------------------------------------------------
def test_free_space_momentum_conservation_soft_tet():
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    verts, tets = make_tet_box(3, 3, 3, size=0.07, center=(0.0, 0.0, 0.0))
    soft = SoftTetGpuSolver(
        verts, tets, empty_world,
        batch=2, dt=0.001, substeps=6,
        youngs_modulus=3.0e4, poisson_ratio=0.30, density=1000.0,
        rayleigh_alpha=0.0, kelvin_beta=0.001,
        gravity=(0.0, 0.0, 0.0), dtype=torch.float64,
    )
    robot = _make_single_free_sphere_robot(
        pos=(-0.075, 0.0, 0.0), vel=(1.2, 0.0, 0.0), mass=0.18, radius=0.032, batch=2, dtype=torch.float64, dt=0.001
    )
    mpw = MultiPhysicsWorld(empty_world, robot=robot, soft_body=soft, body_mu=0.4, body_restitution=0.2)

    p0 = mpw.total_linear_momentum()
    p0_body = (robot.body_mass[:, 0, 0, 0:1] * robot.v[:, 0, :3]).clone()

    for _ in range(45):
        mpw.step(dt=0.001)

    assert mpw.check_finite()
    p1 = mpw.total_linear_momentum()
    p1_body = robot.body_mass[:, 0, 0, 0:1] * robot.v[:, 0, :3]
    dp_body_frac = float((torch.linalg.vector_norm(p1_body - p0_body, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).min().item())
    rel_err = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).max().item())
    print(f'\n[Momentum Conservation: SoftTet] rel_err={rel_err:.2e}, body_momentum_transfer={dp_body_frac:.3f}')
    assert dp_body_frac > 0.10, 'Expected substantial two-way momentum transfer in collision'
    assert rel_err < 1e-4, f'Momentum not conserved: rel_err={rel_err:.2e}'


def test_free_space_momentum_conservation_dem():
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    pts = make_granular_column(5, 5, 5, radius=0.008, center=(0.0, 0.0), z_base=-0.04, jitter=0.05, seed=1)
    dem = GranularDemGpuSolver(
        pts, empty_world,
        batch=2, dt=0.001, substeps=4,
        radii=0.008, density=2500.0,
        linear_damp=0.0, angular_damp=0.0,
        gravity=(0.0, 0.0, 0.0), dtype=torch.float64,
    )
    robot = _make_single_free_sphere_robot(
        pos=(-0.08, 0.0, 0.0), vel=(1.5, 0.0, 0.0), mass=0.20, radius=0.035, batch=2, dtype=torch.float64, dt=0.001
    )
    mpw = MultiPhysicsWorld(empty_world, robot=robot, dem=dem, body_mu=0.5, body_restitution=0.1)

    p0 = mpw.total_linear_momentum()
    p0_body = (robot.body_mass[:, 0, 0, 0:1] * robot.v[:, 0, :3]).clone()

    for _ in range(45):
        mpw.step(dt=0.001)

    assert mpw.check_finite()
    p1 = mpw.total_linear_momentum()
    p1_body = robot.body_mass[:, 0, 0, 0:1] * robot.v[:, 0, :3]
    dp_body_frac = float((torch.linalg.vector_norm(p1_body - p0_body, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).min().item())
    rel_err = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).max().item())
    print(f'\n[Momentum Conservation: DEM] rel_err={rel_err:.2e}, body_momentum_transfer={dp_body_frac:.3f}')
    assert dp_body_frac > 0.10, 'Expected substantial two-way momentum transfer in DEM collision'
    assert rel_err < 1e-4, f'DEM momentum not conserved: rel_err={rel_err:.2e}'


def test_free_space_momentum_conservation_mls_mpm():
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    pts = make_granular_bed((-0.04, 0.04), (-0.04, 0.04), (-0.04, 0.04), spacing=0.012, jitter=0.05, seed=3)
    mpm = MlsMpmSoilGpuSolver(
        pts, empty_world,
        batch=2, dt=0.001, substeps=4,
        grid_origin=(-0.25, -0.25, -0.25),
        grid_dims=(32, 32, 32),
        dx=0.016,
        density=1600.0,
        youngs_modulus=1.0e5,
        friction_angle_deg=30.0,
        grid_damp=0.0,
        enable_domain_walls=False,
        gravity=(0.0, 0.0, 0.0),
        dtype=torch.float64,
    )
    robot = _make_single_free_sphere_robot(
        pos=(-0.085, 0.0, 0.0), vel=(1.4, 0.0, 0.0), mass=0.25, radius=0.036, batch=2, dtype=torch.float64, dt=0.001
    )
    mpw = MultiPhysicsWorld(empty_world, robot=robot, mpm=mpm, body_mu=0.5, body_restitution=0.0)

    p0 = mpw.total_linear_momentum()
    p0_body = (robot.body_mass[:, 0, 0, 0:1] * robot.v[:, 0, :3]).clone()

    for _ in range(40):
        mpw.step(dt=0.001)

    assert mpw.check_finite()
    p1 = mpw.total_linear_momentum()
    p1_body = robot.body_mass[:, 0, 0, 0:1] * robot.v[:, 0, :3]
    dp_body_frac = float((torch.linalg.vector_norm(p1_body - p0_body, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).min().item())
    rel_err = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).max().item())
    print(f'\n[Momentum Conservation: MLS-MPM] rel_err={rel_err:.2e}, body_momentum_transfer={dp_body_frac:.3f}')
    assert dp_body_frac > 0.10, 'Expected substantial two-way momentum transfer in MLS-MPM collision'
    assert rel_err < 1e-4, f'MLS-MPM momentum not conserved: rel_err={rel_err:.2e}'


def test_standalone_couple_rigid_bodies_api():
    # Direct API test for couple_rigid_bodies on Cloth & MPM (particle-level) + DEM
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    pts = make_granular_bed((-0.03, 0.03), (-0.03, 0.03), (-0.03, 0.03), spacing=0.015, jitter=0.0, seed=0)
    mpm = MlsMpmSoilGpuSolver(pts, empty_world, batch=2, gravity=(0.0, 0.0, 0.0), dtype=torch.float64)
    bx = torch.tensor([[[0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64).expand(2, 1, 3).contiguous()
    bv = torch.tensor([[[0.8, -0.3, 0.2, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64).expand(2, 1, 6).contiguous()
    br = torch.tensor([0.04], device='cuda', dtype=torch.float64)
    bm = torch.tensor([0.2], device='cuda', dtype=torch.float64)

    p0_p = mpm.linear_momentum()
    p0_b = bm[0] * bv[:, 0, :3]
    dt = 0.002
    wrench = mpm.couple_rigid_bodies(bx, bv, br, bm, dt=dt)
    assert wrench.shape == (2, 1, 6)
    p1_p = mpm.linear_momentum()
    p1_b = p0_b + dt * wrench[:, 0, :3]
    err = float(torch.linalg.vector_norm((p1_p + p1_b) - (p0_p + p0_b), dim=-1).max().item())
    assert float(torch.linalg.vector_norm(wrench[:, 0, :3], dim=-1).min().item()) > 1.0
    assert err < 1e-12


# ---------------------------------------------------------------------------
# 6. End-to-End MultiPhysicsWorld Coupled Robot Demos
# ---------------------------------------------------------------------------
def test_multiphysics_tendon_gripper_grasps_soft_tet_cube():
    """End-to-end demo: 3-finger TendonSoftGripper squeezing a deformable Stable Neo-Hookean cube."""
    graph = build_tendon_soft_gripper_graph(
        n_fingers=3,
        phalanges_per_finger=2,
        elements_per_hinge=3,
        dynamic_object=False,
    )
    # Pedestal lifts soft cube directly into the 3-finger workspace (z in [0.06, 0.14])
    shared_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0),
            BoxObstacleSDF(center=(0.0, 0.0, 0.03), half_extents=(0.07, 0.07, 0.03)),
        ]
    )
    robot = FlexGraphGpuSolver(graph, shared_world, batch=2, dt=0.001, device='cuda', dtype=torch.float64)

    # Soft silicone block (clears lowered palm z_bottom ~ 0.143) so all 3 curling tendon fingers radially pinch its sides
    cube_size = (0.106, 0.106, 0.068)
    verts, tets = make_tet_box(3, 3, 3, size=cube_size, center=(0.0, 0.0, 0.062 + 0.5 * cube_size[2]))
    soft_cube = SoftTetGpuSolver(
        verts,
        tets,
        shared_world,
        batch=2,
        dt=0.001,
        substeps=6,
        youngs_modulus=4.5e3,
        poisson_ratio=0.32,
        density=600.0,
        rayleigh_alpha=3.0,
        kelvin_beta=0.002,
        sdf_mu=0.7,
        dtype=torch.float32,
    )
    # Un-grasped control cube to measure pure finger-induced squeeze & elastic deformation
    soft_ctrl = SoftTetGpuSolver(
        verts,
        tets,
        shared_world,
        batch=1,
        dt=0.001,
        substeps=6,
        youngs_modulus=4.5e3,
        poisson_ratio=0.32,
        density=600.0,
        rayleigh_alpha=3.0,
        kelvin_beta=0.002,
        sdf_mu=0.7,
        dtype=torch.float32,
    )

    mpw = MultiPhysicsWorld(
        shared_world,
        robot=robot,
        soft_body=soft_cube,
        body_mu=0.8,
        body_k=1200.0,
    )

    # Lower palm and curl all 3 tendon fingers inward around the soft tet cube
    # Actuators: [wrist_lift, finger0_tendon, finger1_tendon, finger2_tendon]
    targets = torch.tensor([[-0.045, 0.045, 0.045, 0.045]], device='cuda', dtype=torch.float64).expand(2, 4)

    max_finger_force = 0.0
    for _ in range(300):  # 0.30 s grasp & squeeze (tendon speed limit = 0.22 m/s -> full curl)
        w = mpw.step(dt=0.001, targets=targets)
        soft_ctrl.step(dt=0.001, substeps=6)
        assert w is not None
        # Finger phalanges are bodies 2..7
        f_mag = float(torch.linalg.vector_norm(w[:, 2:, :3], dim=-1).max().item())
        if f_mag > max_finger_force:
            max_finger_force = f_mag

    assert mpw.check_finite(), 'TendonGripper + SoftTet demo produced NaN/Inf'
    # Measure pure finger-induced deformation & volumetric compression against free-settling control
    vol_grasp = float(soft_cube.compute_tet_volumes()[0].sum().item())
    vol_ctrl = float(soft_ctrl.compute_tet_volumes()[0].sum().item())
    vol_compress_pct = (1.0 - vol_grasp / vol_ctrl) * 100.0
    max_vdisp_mm = float(torch.linalg.vector_norm(soft_cube.x[0] - soft_ctrl.x[0], dim=-1).max().item()) * 1000.0
    min_tet_vol = float(soft_cube.compute_tet_volumes().min().item())
    print(
        f'\n[Demo: TendonGripper + SoftTet Cube] max_finger_force={max_finger_force:.3f} N, '
        f'max_vdisp={max_vdisp_mm:.2f} mm, vol_compress={vol_compress_pct:.3f}%, min_tet_vol={min_tet_vol:.3e}'
    )
    assert max_finger_force > 0.2, f'Expected strong finger-cube reaction force, got {max_finger_force:.4f} N'
    assert max_vdisp_mm > 1.5, f'Expected measurable soft cube deformation, got {max_vdisp_mm:.3f} mm'
    assert vol_compress_pct > 0.05, f'Expected net volumetric compression under grasp, got {vol_compress_pct:.4f}%'
    assert min_tet_vol > 0.0, 'Soft cube inverted unexpectedly during grasp'


def test_multiphysics_serpworm_crawling_on_dem_granular_soil():
    """End-to-end demo: SerpWorm crawling on live 3D GPU Spatial-Hash DEM granular bed."""
    graph = build_serpworm_graph(n_segments=2, elements_per_strip=6)
    shared_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    robot = FlexGraphGpuSolver(graph, shared_world, batch=1, dt=0.001, device='cuda', dtype=torch.float64)

    # Build granular soil bed right under SerpWorm's footprint (x in [-0.45, 0.15], y in [-0.14, 0.14])
    bed_pts = make_granular_bed(
        x_range=(-0.45, 0.15),
        y_range=(-0.14, 0.14),
        z_range=(0.002, 0.036),
        spacing=0.017,
        jitter=0.10,
        seed=11,
    )
    dem = GranularDemGpuSolver(
        bed_pts,
        shared_world,
        batch=1,
        dt=0.001,
        substeps=4,
        radii=0.008,
        density=2400.0,
        youngs_modulus=1.0e6,
        mu=0.65,
        mu_roll=0.28,
        mu_wall=0.75,
        linear_damp=0.4,
        angular_damp=0.6,
    )
    # Pre-settle soil bed briefly
    for _ in range(30):
        dem.step()
    bed_top_z = float(torch.quantile(dem.x[0, :, 2], 0.95).item())

    # Lift SerpWorm onto the settled granular soil bed
    robot.x[:, :, 2] += bed_top_z + 0.005
    init_grain_pos = dem.x.clone()

    mpw = MultiPhysicsWorld(shared_world, robot=robot, dem=dem, body_mu=0.75, body_k=800.0)

    max_soil_force = 0.0
    n_act = robot.n_actuators
    for k in range(140):  # 0.14 s active peristaltic wave on DEM grains
        t = k * 0.001
        cmd = torch.zeros((1, n_act), device='cuda', dtype=torch.float64)
        # 2 segments -> 4 tendons (0..3) + 1 yaw joint (4)
        for seg in range(2):
            phase = 2.0 * math.pi * 2.5 * t - seg * 1.2
            val = 0.55 + 0.45 * math.sin(phase)
            cmd[0, 2 * seg + 0] = val
            cmd[0, 2 * seg + 1] = val
        w = mpw.step(dt=0.001, targets=cmd)
        assert w is not None
        f_mag = float(torch.linalg.vector_norm(w[:, :, :3], dim=-1).max().item())
        if f_mag > max_soil_force:
            max_soil_force = f_mag

    assert mpw.check_finite(), 'SerpWorm + DEM granular demo produced NaN/Inf'
    max_grain_disp = float(torch.linalg.vector_norm(dem.x - init_grain_pos, dim=-1).max().item())
    print(
        f'\n[Demo: SerpWorm + DEM Soil] N_grains={dem.N}, max_body_soil_force={max_soil_force:.3f} N, '
        f'max_grain_disp={max_grain_disp * 1000.0:.2f} mm'
    )
    assert max_soil_force > 0.5, f'Expected non-zero DEM soil support/traction force, got {max_soil_force:.4f} N'
    assert max_grain_disp > 0.002, f'Expected visible grain displacement under worm, got {max_grain_disp:.5f} m'


def test_multiphysics_softwalker_crawling_on_mls_mpm_soil():
    """End-to-end demo: FlexSpineCrawler (SoftWalker) walking on live 3D GPU MLS-MPM soil bed."""
    graph = build_flexspine_crawler_graph(n_segments=2, elements_per_spine=5)
    shared_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    robot = FlexGraphGpuSolver(graph, shared_world, batch=1, dt=0.001, device='cuda', dtype=torch.float64)

    bed_pts = make_granular_bed(
        x_range=(-0.26, 0.14),
        y_range=(-0.15, 0.15),
        z_range=(0.002, 0.042),
        spacing=0.0095,
        jitter=0.15,
        seed=19,
    )
    mpm = MlsMpmSoilGpuSolver(
        bed_pts,
        shared_world,
        batch=1,
        dt=0.001,
        substeps=5,
        grid_origin=(-0.34, -0.24, -0.048),
        grid_dims=(36, 26, 16),
        dx=0.018,
        density=1650.0,
        youngs_modulus=1.8e5,
        poisson_ratio=0.30,
        friction_angle_deg=34.0,
        particles_per_cell=8.0,
        sdf_mu=0.75,
        sdf_margin=0.005,
        grid_damp=0.4,
    )
    for _ in range(25):
        mpm.step()
    bed_top_z = float(torch.quantile(mpm.x[0, :, 2], 0.95).item())

    # Lift FlexSpineCrawler onto the MPM sand surface
    robot.x[:, :, 2] += bed_top_z + 0.002
    init_soil_pos = mpm.x.clone()

    mpw = MultiPhysicsWorld(shared_world, robot=robot, mpm=mpm, body_mu=0.75, body_k=600.0)

    max_soil_force = 0.0
    n_act = robot.n_actuators
    for k in range(140):  # 0.14 s active leg-gait stepping on Drucker-Prager MPM soil
        t = k * 0.001
        cmd = torch.zeros((1, n_act), device='cuda', dtype=torch.float64)
        for a in range(n_act):
            phase = 2.0 * math.pi * 3.0 * t + (0.0 if (a % 2 == 0) else math.pi)
            cmd[0, a] = 0.45 * math.sin(phase)
        w = mpw.step(dt=0.001, targets=cmd)
        assert w is not None
        f_mag = float(torch.linalg.vector_norm(w[:, :, :3], dim=-1).max().item())
        if f_mag > max_soil_force:
            max_soil_force = f_mag

    assert mpw.check_finite(), 'FlexSpineCrawler + MLS-MPM soil demo produced NaN/Inf'
    max_soil_disp = float(torch.linalg.vector_norm(mpm.x - init_soil_pos, dim=-1).max().item())
    print(
        f'\n[Demo: SoftWalker + MLS-MPM Soil] N_particles={mpm.N}, max_body_soil_force={max_soil_force:.3f} N, '
        f'max_soil_disp={max_soil_disp * 1000.0:.2f} mm'
    )
    assert max_soil_force > 0.5, f'Expected non-zero MPM soil reaction force, got {max_soil_force:.4f} N'
    assert max_soil_disp > 0.001, f'Expected visible soil footprint deformation, got {max_soil_disp:.5f} m'


# ---------------------------------------------------------------------------
# 7. Brief Live RTX 5060 Throughput Benchmarks (< 10 s total)
# ---------------------------------------------------------------------------
def test_rtx5060_continuum_throughput_benchmarks():
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

    # (A) Stable Neo-Hookean FEM: B=32 x 640 tets = 20,480 tets/substep
    verts, tets = make_tet_box(4, 4, 8, size=(0.08, 0.08, 0.16), center=(0.0, 0.0, 0.10))
    fem = SoftTetGpuSolver(verts, tets, world, batch=32, dt=0.002, substeps=1, youngs_modulus=3e4)
    for _ in range(10):
        fem.step(dt=0.0002, substeps=1)
    torch.cuda.synchronize()
    n_iters = 200
    t0 = time.perf_counter()
    for _ in range(n_iters):
        fem.step(dt=0.0002, substeps=1)
    torch.cuda.synchronize()
    fem_elapsed = time.perf_counter() - t0
    tets_per_sec = (fem.batch * fem.T * n_iters) / fem_elapsed
    assert fem.check_finite()

    # (B) Spatial-Hash DEM: N=16,384 granular particles
    dem_pts = make_granular_bed((-0.30, 0.30), (-0.30, 0.30), (0.01, 0.18), spacing=0.016, jitter=0.1, seed=0)
    if dem_pts.shape[0] < 16384:
        # Tile cleanly to 16,384 particles in a 3D bed
        reps = math.ceil(16384 / dem_pts.shape[0])
        chunks = [dem_pts + torch.tensor([0.0, 0.0, 0.18 * r], dtype=dem_pts.dtype) for r in range(reps)]
        dem_pts = torch.cat(chunks, dim=0)[:16384].contiguous()
    else:
        dem_pts = dem_pts[:16384].contiguous()
    dem = GranularDemGpuSolver(dem_pts, world, batch=1, dt=0.0005, substeps=1, radii=0.007)
    for _ in range(5):
        dem.step(dt=0.00025, substeps=1)
    torch.cuda.synchronize()
    n_dem_iters = 100
    t0 = time.perf_counter()
    for _ in range(n_dem_iters):
        dem.step(dt=0.00025, substeps=1)
    torch.cuda.synchronize()
    dem_elapsed = time.perf_counter() - t0
    dem_pts_per_sec = (dem.batch * dem.N * n_dem_iters) / dem_elapsed
    assert dem.check_finite()

    # (C) Drucker-Prager MLS-MPM: N=32,768 soil particles on 48x48x24 grid
    mpm_pts = make_granular_bed((-0.25, 0.25), (-0.25, 0.25), (0.01, 0.21), spacing=0.0115, jitter=0.15, seed=5)
    if mpm_pts.shape[0] < 32768:
        reps = math.ceil(32768 / mpm_pts.shape[0])
        chunks = [mpm_pts + torch.tensor([0.0, 0.0, 0.002 * r], dtype=mpm_pts.dtype) for r in range(reps)]
        mpm_pts = torch.cat(chunks, dim=0)[:32768].contiguous()
    else:
        mpm_pts = mpm_pts[:32768].contiguous()
    mpm = MlsMpmSoilGpuSolver(
        mpm_pts, world, batch=1, dt=0.0005, substeps=1,
        grid_origin=(-0.36, -0.36, -0.04), grid_dims=(48, 48, 24), dx=0.016,
    )
    for _ in range(5):
        mpm.step(dt=0.0002, substeps=1)
    torch.cuda.synchronize()
    n_mpm_iters = 100
    t0 = time.perf_counter()
    for _ in range(n_mpm_iters):
        mpm.step(dt=0.0002, substeps=1)
    torch.cuda.synchronize()
    mpm_elapsed = time.perf_counter() - t0
    mpm_pts_per_sec = (mpm.batch * mpm.N * n_mpm_iters) / mpm_elapsed
    assert mpm.check_finite()

    print(
        f'\n[RTX 5060 Continuum Throughput]\n'
        f'  SoftTet Neo-Hookean : {tets_per_sec / 1e6:7.2f} M tet-substeps/s '
        f'(B={fem.batch}, T={fem.T}, {fem_elapsed*1e3/n_iters:.3f} ms/substep)\n'
        f'  Granular DEM        : {dem_pts_per_sec / 1e6:7.2f} M particle-substeps/s '
        f'(N={dem.N}, {dem_elapsed*1e3/n_dem_iters:.3f} ms/substep)\n'
        f'  MLS-MPM DruckerPrag : {mpm_pts_per_sec / 1e6:7.2f} M particle-substeps/s '
        f'(N={mpm.N}, {mpm_elapsed*1e3/n_mpm_iters:.3f} ms/substep)'
    )
    assert tets_per_sec > 5e5
    assert dem_pts_per_sec > 5e5
    assert mpm_pts_per_sec > 5e5


def test_edge_cases_oob_mpm_singular_svd_and_zero_bodies():
    """Verify OOB MPM particles, singular/inverted F SVD, cohesive soil, and empty body inputs never NaN."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

    # OOB particles + rank-deficient/inverted F in Drucker-Prager MPM
    pts = torch.tensor([[-10.0, 10.0, -5.0], [0.0, 0.0, 0.05], [0.01, 0.01, 0.05]], dtype=torch.float32)
    mpm = MlsMpmSoilGpuSolver(
        pts, world, batch=2, dt=0.001, substeps=4,
        grid_origin=(-0.2, -0.2, -0.05), grid_dims=(24, 24, 16), dx=0.02, cohesion=0.02,
    )
    # Inject singular (zero), rank-1, and negative-determinant F matrices to stress svd3x3
    mpm.F[:, 0, :] = 0.0
    mpm.F[:, 1, :] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], device='cuda')
    mpm.F[:, 2, :] = torch.tensor([-0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], device='cuda')
    for _ in range(10):
        mpm.step()
    assert mpm.check_finite(), 'OOB / singular F produced NaN in MlsMpmSoilGpuSolver'

    # Zero-body coupling call must return empty (B, 0, 6) tensor without invalid 0-block launch
    empty_bx = torch.zeros((2, 0, 3), device='cuda', dtype=torch.float32)
    empty_bv = torch.zeros((2, 0, 6), device='cuda', dtype=torch.float32)
    empty_r = torch.zeros((0,), device='cuda', dtype=torch.float32)
    empty_m = torch.zeros((0,), device='cuda', dtype=torch.float32)
    w0 = mpm.couple_rigid_bodies(empty_bx, empty_bv, empty_r, empty_m)
    assert w0.shape == (2, 0, 6)

    # Zero-dt step must be a clean no-op
    assert mpm.step(dt=0.0) is None


def test_batched_env_isolation_and_reset():
    """Verify batched B=4 DEM & MLS-MPM envs evolve independently with zero cross-env leakage."""
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    pts = make_granular_column(4, 4, 4, radius=0.008, z_base=0.02, jitter=0.05, seed=0)

    # DEM: env 0 & 1 identical, env 2 shifted +0.05 m in X, env 3 shifted +0.05 m in Z
    p_batch = pts[None].expand(4, -1, 3).clone()
    p_batch[2, :, 0] += 0.05
    p_batch[3, :, 2] += 0.05
    dem = GranularDemGpuSolver(p_batch, world, batch=4, dt=0.002, substeps=6, radii=0.008)
    for _ in range(30):
        dem.step()
    assert dem.check_finite()
    assert float((dem.x[0] - dem.x[1]).abs().max().item()) < 1e-6
    assert float((dem.x[2, :, 0].mean() - dem.x[0, :, 0].mean()).item()) > 0.04
    assert float((dem.x[3, :, 2].mean() - dem.x[0, :, 2].mean()).item()) > 0.01
    dem.reset()
    assert float((dem.x - p_batch.to('cuda')).abs().max().item()) < 1e-6

    # MLS-MPM: env 0 & 1 identical, env 2 starts with initial +X velocity
    mpm = MlsMpmSoilGpuSolver(
        pts, world, batch=4, dt=0.002, substeps=6,
        grid_origin=(-0.25, -0.25, -0.04), grid_dims=(32, 32, 20), dx=0.016,
    )
    mpm.v[2, :, 0] = 0.6
    for _ in range(25):
        mpm.step()
    assert mpm.check_finite()
    assert float((mpm.x[0] - mpm.x[1]).abs().max().item()) < 1e-6
    assert float((mpm.x[2, :, 0].mean() - mpm.x[0, :, 0].mean()).item()) > 0.015
    mpm.reset()
    assert float(mpm.v.abs().max().item()) == 0.0
