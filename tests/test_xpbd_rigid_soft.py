"""GPU Tests for XPBD, Monolithic Rigid-Soft Attachments, and Self-Collision.

Covers:
  1. Unconditionally stable Graph-Colored GPU XPBD (`integrator='xpbd'`) on stiff
     `SoftTetGpuSolver` (E = 5e6 Pa, dt = 0.004, substeps = 2) and `ClothShellGpuSolver`
     (k_stretch = 1e5, dt = 0.004), plus graph-coloring conflict freedom and B = 256 throughput.
  2. Zero-G FP64 free rigid body bonded to `SoftTetGpuSolver` via `attach_to_rigid_bodies`:
     exact linear & angular momentum conservation (< 1e-10) in both `explicit` and `xpbd` modes,
     and `attachment_wrench_out` / `wrench_out` / `body_inv_inertia=None` contracts.
  3. Heavy added-mass stability (m_soft = 2.0 * m_rigid, 200 steps, zero divergence) and
     rotating rigid body dragging bonded soft pad & cloth (tracking err < 2 mm).
  4. GPU Spatial-Hash Self-Collision (`enable_self_collision=True`) preventing folded cloth and
     crushed soft-body vertex overlap (< 2 * radius).
"""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph.continuum import (
    ClothShellGpuSolver,
    MultiPhysicsWorld,
    SoftTetGpuSolver,
    make_cloth_grid,
    make_tet_box,
)
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available
from flexgraph.graph import RigidBodySpec, RigidFlexGraph
from flexgraph.math3d import quat_exp_step, quat_rotate
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF, SphereSDF

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC runtime required for XPBD & rigid-soft continuum GPU tests',
)


def _verify_coloring_disjoint(elements: torch.Tensor, offsets: torch.Tensor, ids: torch.Tensor) -> None:
    """Assert every color group is strictly vertex-disjoint and covers all elements once."""
    elem_cpu = elements.detach().cpu().tolist()
    off_cpu = offsets.detach().cpu().tolist()
    ids_cpu = ids.detach().cpu().tolist()
    assert len(ids_cpu) == len(elem_cpu)
    assert sorted(ids_cpu) == list(range(len(elem_cpu)))
    for c in range(len(off_cpu) - 1):
        used_verts: set[int] = set()
        for eid in ids_cpu[off_cpu[c] : off_cpu[c + 1]]:
            row = elem_cpu[eid]
            assert used_verts.isdisjoint(row), f'Vertex conflict in color {c} for element {eid}'
            used_verts.update(row)


def _make_free_rigid_body(
    pos: tuple[float, float, float],
    lin_vel: tuple[float, float, float],
    ang_vel: tuple[float, float, float],
    *,
    mass: float,
    radius: float,
    batch: int = 1,
    dtype: torch.dtype = torch.float64,
    dt: float = 0.002,
    fixed: bool = False,
) -> FlexGraphGpuSolver:
    """Create a zero-gravity, zero-damping single-body FlexGraphGpuSolver."""
    I_s = 0.4 * mass * radius * radius
    graph = RigidFlexGraph(
        name='rigid_body',
        bodies=[
            RigidBodySpec(
                name='body0',
                mass_kg=mass,
                inertia_diag=(I_s, I_s, I_s),
                rest_pose_7d=(pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0),
                fixed=fixed,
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
        world_fixed_inertia=True,
    )
    solver.v[:, 0, 0:3] = torch.tensor(lin_vel, device='cuda', dtype=dtype)
    solver.v[:, 0, 3:6] = torch.tensor(ang_vel, device='cuda', dtype=dtype)
    return solver


def _min_non_excluded_pair_dist(
    pos: torch.Tensor,
    excl_offsets: torch.Tensor,
    excl_ids: torch.Tensor,
) -> float:
    """Compute minimum pairwise distance among non-excluded vertices on CPU."""
    p = pos.detach().to(device='cpu', dtype=torch.float64)
    off = excl_offsets.detach().cpu().tolist()
    ids = excl_ids.detach().cpu().tolist()
    V = int(p.shape[0])
    dmat = torch.cdist(p, p)
    dmat.fill_diagonal_(1e9)
    for i in range(V):
        for j in ids[off[i] : off[i + 1]]:
            dmat[i, j] = 1e9
    return float(dmat.min().item())


# ---------------------------------------------------------------------------
# 1. Stiff XPBD Stability + Graph Coloring + B=256 Batched Throughput
# ---------------------------------------------------------------------------
def test_xpbd_stiff_stability_soft_tet_and_cloth() -> None:
    floor_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

    # Stiff SoftTet: E = 5e6 Pa, dt = 0.004, substeps = 2 (impossible for explicit!)
    verts, tets = make_tet_box(3, 3, 3, size=0.10, center=(0.0, 0.0, 0.14))
    soft = SoftTetGpuSolver(
        verts,
        tets,
        floor_world,
        batch=4,
        dt=0.004,
        substeps=2,
        youngs_modulus=5.0e6,
        poisson_ratio=0.35,
        density=1100.0,
        rayleigh_alpha=0.5,
        kelvin_beta=0.002,
        vertex_radius=0.002,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        dtype=torch.float32,
    )
    _verify_coloring_disjoint(soft.tets, soft.tet_color_offsets, soft.tet_color_ids)
    soft.v[:, :, 2] = -1.5

    for _ in range(100):
        soft.step()

    assert soft.check_finite(), 'Stiff XPBD SoftTet produced NaN/Inf'
    min_det = float(soft.min_det_f().amin().item())
    min_z = float(soft.x[:, :, 2].min().item())
    assert min_det > 0.0, f'Stiff XPBD SoftTet inverted: min det(F)={min_det}'
    assert min_z > -0.005, f'Stiff XPBD SoftTet tunneled floor: min_z={min_z}'

    # Stiff ClothShell: k_stretch = 1e5, dt = 0.004
    c_verts, c_tris = make_cloth_grid(12, 12, size=0.36, z=0.30)
    cloth_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0),
            SphereSDF(center=(0.0, 0.0, 0.14), radius_m=0.08),
        ]
    )
    cloth = ClothShellGpuSolver(
        c_verts,
        c_tris,
        cloth_world,
        batch=2,
        dt=0.004,
        substeps=2,
        area_density=0.25,
        k_stretch=1.0e5,
        c_stretch=5.0,
        k_shear=3.0e4,
        c_shear=2.0,
        k_bend=2.0e-3,
        c_bend=1.0e-4,
        rayleigh_alpha=0.6,
        thickness=0.003,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        dtype=torch.float32,
    )
    _verify_coloring_disjoint(cloth.edges, cloth.edge_color_offsets, cloth.edge_color_ids)
    _verify_coloring_disjoint(cloth.hinges, cloth.hinge_color_offsets, cloth.hinge_color_ids)

    pin_mask = torch.zeros((cloth.V,), dtype=torch.bool)
    pin_mask[0] = True
    pin_mask[12] = True
    pin_ref = cloth.rest_verts[pin_mask].clone()
    cloth.set_pins(pin_mask)

    for _ in range(100):
        cloth.step()

    assert cloth.check_finite(), 'Stiff XPBD ClothShell produced NaN/Inf'
    pin_err = float((cloth.x[:, pin_mask.to('cuda')] - pin_ref[None]).abs().max().item())
    assert pin_err < 1e-6
    q = cloth_world.query(cloth.x.to(dtype=torch.float64))
    assert float(q.phi.min().item()) >= -0.003


def test_xpbd_b256_batched_throughput() -> None:
    floor_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    verts, tets = make_tet_box(3, 3, 3, size=0.10, center=(0.0, 0.0, 0.12))
    soft = SoftTetGpuSolver(
        verts,
        tets,
        floor_world,
        batch=256,
        dt=0.004,
        substeps=2,
        youngs_modulus=5.0e6,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        dtype=torch.float32,
    )
    for _ in range(5):
        soft.step()
    torch.cuda.synchronize()

    n_steps = 40
    t0 = time.perf_counter()
    for _ in range(n_steps):
        soft.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    assert soft.check_finite()
    assert float(soft.min_det_f().amin().item()) > 0.0
    env_steps_s = (256 * n_steps) / max(elapsed, 1e-9)
    tet_steps_s = env_steps_s * soft.T
    print(
        f'\n[XPBD B=256 Throughput] {env_steps_s:,.0f} env-steps/s, '
        f'{tet_steps_s / 1e6:.2f} M tet-steps/s ({elapsed * 1e3 / n_steps:.2f} ms/step)'
    )
    assert env_steps_s > 2000.0


# ---------------------------------------------------------------------------
# 2. Zero-G FP64 Free Rigid-Soft Conservation (< 1e-10) & Attachment API
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('integrator', ['explicit', 'xpbd'])
def test_zero_g_fp64_free_rigid_soft_momentum_conservation(integrator: str) -> None:
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    verts, tets = make_tet_box(2, 2, 2, size=0.06, center=(0.05, 0.0, 0.0), dtype=torch.float64)
    soft = SoftTetGpuSolver(
        verts,
        tets,
        empty_world,
        batch=2,
        dt=0.002,
        substeps=4,
        youngs_modulus=6.0e4,
        poisson_ratio=0.32,
        density=1000.0,
        rayleigh_alpha=0.0,
        kelvin_beta=0.0,
        gravity=(0.0, 0.0, 0.0),
        dtype=torch.float64,
        integrator=integrator,
        xpbd_iters=8,
        xpbd_omega=0.5,
    )

    bx0 = (-0.03, 0.01, -0.01)
    robot = _make_free_rigid_body(
        pos=bx0,
        lin_vel=(0.6, -0.3, 0.25),
        ang_vel=(1.2, -0.8, 1.5),
        mass=0.25,
        radius=0.035,
        batch=2,
        dtype=torch.float64,
        dt=0.002,
        fixed=False,
    )

    # Bond left face of SoftTet (x <= min_x + 1e-6) rigidly to body 0
    face_mask = verts[:, 0] <= (float(verts[:, 0].min().item()) + 1e-6)
    att_vids = torch.where(face_mask)[0]
    bx0_t = torch.tensor(bx0, dtype=torch.float64)
    r_locs = verts[att_vids] - bx0_t[None, :]
    assert not soft.has_rigid_attachments
    soft.attach_to_rigid_bodies(att_vids, torch.zeros_like(att_vids), r_locs, compliance=0.0)
    assert soft.has_rigid_attachments

    mpw = MultiPhysicsWorld(empty_world, robot=robot, soft_body=soft, body_mu=0.0, body_restitution=0.0)
    p0 = mpw.total_linear_momentum()
    L0 = mpw.total_angular_momentum()
    ps0 = soft.linear_momentum().clone()

    for _ in range(40):
        mpw.step(dt=0.002)

    assert mpw.check_finite()
    p1 = mpw.total_linear_momentum()
    L1 = mpw.total_angular_momentum()
    ps1 = soft.linear_momentum()

    transfer = float(torch.linalg.vector_norm(ps1 - ps0, dim=-1).min().item())
    lin_err = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1).clamp_min(1e-12)).max().item())
    ang_err = float((torch.linalg.vector_norm(L1 - L0, dim=-1) / torch.linalg.vector_norm(L0, dim=-1).clamp_min(1e-12)).max().item())
    print(
        f'\n[Zero-G Conservation ({integrator})] transfer={transfer:.4f} N*s, '
        f'lin_rel_err={lin_err:.3e}, ang_rel_err={ang_err:.3e}'
    )
    assert transfer > 1e-2, 'Expected substantial linear momentum transfer via attachment'
    assert lin_err < 1e-10, f'Linear momentum not conserved ({integrator}): {lin_err:.3e}'
    assert ang_err < 1e-10, f'Angular momentum not conserved ({integrator}): {ang_err:.3e}'

    soft.clear_rigid_attachments()
    assert not soft.has_rigid_attachments


def test_attachment_wrench_out_and_isotropic_inertia_fallback() -> None:
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    verts, tets = make_tet_box(2, 2, 2, size=0.05, center=(0.0, 0.0, 0.0), dtype=torch.float64)
    soft = SoftTetGpuSolver(
        verts, tets, empty_world, batch=2, dt=0.002, substeps=2,
        gravity=(0.0, 0.0, 0.0), integrator='xpbd', dtype=torch.float64,
    )
    att_vids = torch.where(verts[:, 2] >= float(verts[:, 2].max().item()) - 1e-6)[0]
    bx = torch.tensor([[[0.0, 0.0, 0.05]]], device='cuda', dtype=torch.float64).expand(2, 1, 3).contiguous()
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float64).expand(2, 1, 4).contiguous()
    bv = torch.tensor([[[0.5, 0.0, 0.2, 0.0, 1.0, 0.0]]], device='cuda', dtype=torch.float64).expand(2, 1, 6).contiguous()
    br = torch.full((2, 1), 0.01, device='cuda', dtype=torch.float64)
    bm = torch.full((2, 1), 0.20, device='cuda', dtype=torch.float64)

    r_locs = verts[att_vids] - bx[0, 0, None].cpu()
    soft.attach_to_rigid_bodies(att_vids, [0] * int(att_vids.numel()), r_locs, compliance=0.0)

    w_out = torch.empty((2, 1, 6), device='cuda', dtype=torch.float64)
    aw_out = torch.empty((2, 1, 6), device='cuda', dtype=torch.float64)
    w_ret = soft.step(
        dt=0.002,
        body_x=bx,
        body_q=bq,
        body_v=bv,
        body_radii=br,
        body_mass=bm,
        body_inv_inertia=None,  # exercises isotropic 2/(5*m*r^2) fallback
        wrench_out=w_out,
        attachment_wrench_out=aw_out,
    )
    assert w_ret is not None and w_ret.data_ptr() == w_out.data_ptr()
    assert float(torch.linalg.vector_norm(aw_out).item()) > 1e-3
    assert float((w_out - aw_out).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# 3. Heavy Added-Mass Stability (m_soft = 2 * m_rigid) & Rotating Pad Tracking
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('integrator', ['xpbd', 'explicit'])
def test_heavy_added_mass_stability_m_soft_2x_m_rigid(integrator: str) -> None:
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    verts, tets = make_tet_box(3, 3, 3, size=0.08, center=(0.0, 0.0, 0.22), dtype=torch.float64)
    soft = SoftTetGpuSolver(
        verts,
        tets,
        world,
        batch=1,
        dt=0.002,
        substeps=4 if integrator == 'xpbd' else 10,
        youngs_modulus=5.0e4,
        poisson_ratio=0.35,
        density=1200.0,
        rayleigh_alpha=1.0,
        kelvin_beta=0.002,
        integrator=integrator,
        xpbd_iters=8,
        xpbd_omega=0.5,
        dtype=torch.float64,
    )
    m_soft = float(soft.vertex_mass.sum().item())
    m_rigid = 0.5 * m_soft  # m_soft == 2.0 * m_rigid!
    bx0 = (0.0, 0.0, 0.29)

    robot = _make_free_rigid_body(
        pos=bx0,
        lin_vel=(0.2, 0.0, 0.0),
        ang_vel=(0.0, 0.5, 0.0),
        mass=m_rigid,
        radius=0.03,
        batch=1,
        dtype=torch.float64,
        dt=0.002,
        fixed=False,
    )

    top_mask = verts[:, 2] >= (float(verts[:, 2].max().item()) - 1e-6)
    att_vids = torch.where(top_mask)[0]
    r_locs = verts[att_vids] - torch.tensor(bx0, dtype=torch.float64)[None, :]
    soft.attach_to_rigid_bodies(att_vids, [0] * int(att_vids.numel()), r_locs, compliance=0.0)

    mpw = MultiPhysicsWorld(world, robot=robot, soft_body=soft, body_mu=0.5)
    for _ in range(200):
        mpw.step(dt=0.002)

    assert mpw.check_finite(), f'Added-mass blow-up ({integrator})'
    assert float(soft.min_det_f().amin().item()) > 0.0
    max_speed = float(torch.linalg.vector_norm(soft.v, dim=-1).max().item())
    assert max_speed < 25.0, f'Velocity diverged under 2x added mass: {max_speed}'

    bx_cur = robot.x[:, 0, :3]
    bq_cur = robot.x[:, 0, 3:7]
    r_locs_gpu = r_locs.to(device='cuda', dtype=torch.float64)[None, :, :]
    p_tgt = bx_cur[:, None, :] + quat_rotate(bq_cur[:, None, :].expand(-1, int(att_vids.numel()), -1), r_locs_gpu)
    track_err = float(torch.linalg.vector_norm(soft.x[:, att_vids.to('cuda'), :] - p_tgt, dim=-1).max().item())
    assert track_err < 2e-3, f'Added-mass tracking err {track_err:.4f} >= 2 mm'


def test_rotating_rigid_body_dragging_bonded_soft_and_cloth() -> None:
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    dt = 0.002
    omega_z = 4.0

    # SoftTet pad bonded to a rotating kinematic rigid body
    verts, tets = make_tet_box(2, 2, 2, size=(0.04, 0.04, 0.04), center=(0.06, 0.0, 0.0), dtype=torch.float64)
    soft = SoftTetGpuSolver(
        verts, tets, empty_world, batch=2, dt=dt, substeps=2,
        youngs_modulus=2.0e5, rayleigh_alpha=1.0, kelvin_beta=0.002,
        gravity=(0.0, 0.0, 0.0), integrator='xpbd', xpbd_iters=8, dtype=torch.float64,
    )
    att_vids = torch.where(verts[:, 0] <= float(verts[:, 0].min().item()) + 1e-6)[0]
    r_locs = verts[att_vids]
    soft.attach_to_rigid_bodies(att_vids, [0] * int(att_vids.numel()), r_locs, compliance=0.0)

    # Also test ClothShell bonded to the same rotating rigid body
    c_verts, c_tris = make_cloth_grid(4, 4, size=0.10, z=0.0, center=(0.09, 0.0), dtype=torch.float64)
    cloth = ClothShellGpuSolver(
        c_verts, c_tris, empty_world, batch=2, dt=dt, substeps=2,
        k_stretch=5000.0, k_shear=1500.0, k_bend=1e-3, aero_rho=0.0,
        gravity=(0.0, 0.0, 0.0), integrator='xpbd', xpbd_iters=8, dtype=torch.float64,
    )
    c_att_vids = torch.where(c_verts[:, 0] <= float(c_verts[:, 0].min().item()) + 1e-6)[0]
    c_r_locs = c_verts[c_att_vids]
    cloth.attach_to_rigid_bodies(c_att_vids, [0] * int(c_att_vids.numel()), c_r_locs, compliance=0.0)

    bx = torch.zeros((2, 1, 3), device='cuda', dtype=torch.float64)
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float64).expand(2, 1, 4).clone()
    bv = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, omega_z]]], device='cuda', dtype=torch.float64).expand(2, 1, 6).contiguous()
    br = torch.zeros((2, 1), device='cuda', dtype=torch.float64)
    bm = torch.zeros((2, 1), device='cuda', dtype=torch.float64)  # fixed/kinematic body

    r_locs_g = r_locs.to(device='cuda', dtype=torch.float64)[None, :, :]
    c_r_locs_g = c_r_locs.to(device='cuda', dtype=torch.float64)[None, :, :]
    max_soft_err = 0.0
    max_cloth_err = 0.0

    for _ in range(150):  # 0.30 s -> 1.2 rad rotation
        soft.step(dt=dt, body_x=bx, body_q=bq, body_v=bv, body_radii=br, body_mass=bm)
        cloth.step(dt=dt, body_x=bx, body_q=bq, body_v=bv, body_radii=br, body_mass=bm)
        bq = quat_exp_step(bq, bv[..., 3:6], dt)

        p_tgt_s = bx[:, 0:1, :] + quat_rotate(bq[:, 0:1, :].expand(-1, int(att_vids.numel()), -1), r_locs_g)
        err_s = float(torch.linalg.vector_norm(soft.x[:, att_vids.to('cuda'), :] - p_tgt_s, dim=-1).max().item())
        max_soft_err = max(max_soft_err, err_s)

        p_tgt_c = bx[:, 0:1, :] + quat_rotate(bq[:, 0:1, :].expand(-1, int(c_att_vids.numel()), -1), c_r_locs_g)
        err_c = float(torch.linalg.vector_norm(cloth.x[:, c_att_vids.to('cuda'), :] - p_tgt_c, dim=-1).max().item())
        max_cloth_err = max(max_cloth_err, err_c)

    assert soft.check_finite() and cloth.check_finite()
    assert float(soft.min_det_f().amin().item()) > 0.5
    assert max_soft_err < 0.002, f'Rotating SoftTet tracking err {max_soft_err:.5f} m >= 2 mm'
    assert max_cloth_err < 0.002, f'Rotating Cloth tracking err {max_cloth_err:.5f} m >= 2 mm'


# ---------------------------------------------------------------------------
# 4. GPU Spatial-Hash Self-Collision (Folded Cloth & Crushed Soft Body)
# ---------------------------------------------------------------------------
def test_self_collision_folded_cloth_and_crushed_soft_body() -> None:
    floor_world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])

    # A. Folded cloth sheet dropping onto itself
    thickness = 0.006
    c_verts, c_tris = make_cloth_grid(10, 6, size=(0.24, 0.12), z=0.06, center=(0.0, 0.0))
    cloth = ClothShellGpuSolver(
        c_verts,
        c_tris,
        floor_world,
        batch=1,
        dt=0.003,
        substeps=2,
        k_stretch=4000.0,
        k_shear=1000.0,
        k_bend=1.0e-5,
        aero_rho=0.0,
        thickness=thickness,
        sdf_mu=0.5,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        enable_self_collision=True,
    )
    # Smoothly bend right half (x > 0) 180 deg over left half (x < 0) with radius R_bend
    x_init = cloth.x.clone()
    x0_c = x_init[0, :, 0]
    z0_c = x_init[0, :, 2]
    R_c = 0.016
    arc_c = math.pi * R_c
    bend = (x0_c > 0.0) & (x0_c <= arc_c)
    upper = x0_c > arc_c
    th_c = x0_c[bend] / R_c
    x_init[0, bend, 0] = R_c * torch.sin(th_c)
    x_init[0, bend, 2] = z0_c[bend] + R_c * (1.0 - torch.cos(th_c))
    x_init[0, upper, 0] = -(x0_c[upper] - arc_c)
    x_init[0, upper, 2] = z0_c[upper] + 2.0 * R_c
    cloth.x.copy_(x_init)

    # Pin the left edge of the bottom layer so the folded top flap settles onto it
    pin_mask = c_verts[:, 0] < -0.115
    cloth.set_pins(pin_mask)

    for _ in range(120):
        cloth.step()

    assert cloth.check_finite()
    assert cloth._self_col is not None
    min_d_cloth = _min_non_excluded_pair_dist(
        cloth.x[0], cloth._self_col.excl_offsets, cloth._self_col.excl_ids
    )
    assert min_d_cloth >= 1.9 * thickness, f'Folded cloth overlapped < 2*radius: min_d={min_d_cloth:.5f} vs {2*thickness:.5f}'

    # B. Crushed U-bent SoftTet bar with self-collision preventing < 2*radius overlap
    v_bar, t_bar = make_tet_box(12, 2, 1, size=(0.30, 0.05, 0.025), origin=(-0.12, -0.025, 0.006))
    v_rad = 0.005
    soft = SoftTetGpuSolver(
        v_bar,
        t_bar,
        floor_world,
        batch=1,
        dt=0.003,
        substeps=2,
        youngs_modulus=1.2e5,
        poisson_ratio=0.32,
        vertex_radius=v_rad,
        sdf_mu=0.4,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        enable_self_collision=True,
    )
    # Smooth 180-deg U-bend around x_hinge = 0.02 with inner clearance > 2*v_rad
    sx = soft.x.clone()
    x0_s = sx[0, :, 0]
    z0_s = sx[0, :, 2]
    z_mid = 0.006 + 0.0125
    R_s = 0.028
    arc_s = math.pi * R_s
    x_hinge = 0.02
    s_arc = x0_s - x_hinge
    bend_s = (s_arc > 0.0) & (s_arc <= arc_s)
    upper_s = s_arc > arc_s
    rad_local_b = R_s - (z0_s[bend_s] - z_mid)
    th_s = s_arc[bend_s] / R_s
    sx[0, bend_s, 0] = x_hinge + rad_local_b * torch.sin(th_s)
    sx[0, bend_s, 2] = z_mid + R_s - rad_local_b * torch.cos(th_s)
    sx[0, upper_s, 0] = x_hinge - (s_arc[upper_s] - arc_s)
    sx[0, upper_s, 2] = (z_mid + 2.0 * R_s) - (z0_s[upper_s] - z_mid)
    soft.x.copy_(sx)
    assert float(soft.min_det_f().amin().item()) > 0.2

    ext_f = torch.zeros((1, soft.V, 3), device='cuda', dtype=soft.dtype)
    ext_f[0, upper_s, 2] = -0.35

    for _ in range(100):
        soft.step(ext_forces=ext_f)

    assert soft.check_finite()
    assert soft._self_col is not None
    min_d_soft = _min_non_excluded_pair_dist(
        soft.x[0], soft._self_col.excl_offsets, soft._self_col.excl_ids
    )
    assert min_d_soft >= 1.9 * v_rad, f'Crushed soft body overlapped < 2*radius: min_d={min_d_soft:.5f} vs {2*v_rad:.5f}'
