"""Phase A2 Verification Suite: Surface VF/EE Contact, Multi-Soft Grasping, ANP Anti-Locking, & meshio Import."""
from __future__ import annotations

import math
from pathlib import Path

import meshio
import numpy as np
import pytest
import torch

from flexgraph.collision.shapes import BoxShape
from flexgraph.continuum import (
    MultiSoftContactGpuSolver,
    SoftTetGpuSolver,
    load_tet_mesh,
    make_tet_box,
    make_tet_cube_sphere,
)
from flexgraph.engine import RigidObjectSpec, WorldBuilder, is_unified_engine_available
from flexgraph.engine.rigid_soft_coupled import BondedAttachmentSpec, RigidSoftUnifiedWorld
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + Unified NVRTC engine required for Route A Phase A2 tests',
)


def _run_blade_on_coarse_block(enable_surface_contact: bool) -> tuple[float, float, float]:
    """Drop a thin 4mm rigid OBB blade onto the interior of a coarse 8cm tet top face."""
    floor_sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    verts, tets = make_tet_box(1, 1, 1, size=(0.08, 0.08, 0.05), center=(0.0, 0.0, 0.025))
    # Blade is 5cm long (X), 4mm thick (Y), 4cm tall (Z). All corners sit strictly inside (-0.04..+0.04) top face.
    half = (0.025, 0.002, 0.020)
    m_blade = 0.12
    ixx = (m_blade / 12.0) * ((2 * half[1]) ** 2 + (2 * half[2]) ** 2)
    iyy = (m_blade / 12.0) * ((2 * half[0]) ** 2 + (2 * half[2]) ** 2)
    izz = (m_blade / 12.0) * ((2 * half[0]) ** 2 + (2 * half[1]) ** 2)

    world = (
        WorldBuilder()
        .set_gravity((0.0, 0.0, -9.81))
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape(half),
                mass=m_blade,
                inertia=np.diag([ixx, iyy, izz]),
                # Bottom at 0.0725 - 0.020 = 0.0525m (2.5mm above coarse 5cm top face)
                pose=(0.0, 0.0, 0.0725, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                name='sharp_blade',
            )
        )
        .set_sdf_world(floor_sdf)
        .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float32)
    )
    soft = SoftTetGpuSolver(
        verts,
        tets,
        floor_sdf,
        batch=1,
        dt=0.002,
        substeps=6,
        youngs_modulus=4.5e4,
        poisson_ratio=0.38,
        density=1200.0,
        rayleigh_alpha=1.0,
        kelvin_beta=0.002,
        integrator='xpbd',
        xpbd_iters=10,
        xpbd_omega=0.5,
        enable_self_collision=False,
        device='cuda',
        dtype=torch.float32,
    )
    bottom_pins = verts[:, 2] <= 1e-4
    soft.set_pins(bottom_pins)

    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=False,
        enable_surface_contact=enable_surface_contact,
    )
    coupled.attach_soft_body(soft, None, body_mu=0.6)

    max_up_force = 0.0
    for _ in range(120):
        coupled.step(steps=1)
        assert coupled.check_finite()
        fz = float(coupled.last_contact_wrench[0, 0, 2].item())
        max_up_force = max(max_up_force, fz)

    blade_bottom_z = float(world.obj_x[0, 0, 2].item()) - half[2]
    top_ids = verts[:, 2] >= 0.049
    top_mean_z = float(soft.x[0, top_ids, 2].mean().item())
    return blade_bottom_z, top_mean_z, max_up_force


def test_sharp_rigid_edge_no_tunneling_coarse_face() -> None:
    """VF + EE surface contact prevents sharp 4mm blade from tunneling through an 8cm coarse tet face."""
    bot_nosurf, top_nosurf, fz_nosurf = _run_blade_on_coarse_block(enable_surface_contact=False)
    bot_surf, top_surf, fz_surf = _run_blade_on_coarse_block(enable_surface_contact=True)
    print(
        f'[A2 Surface] vertex_only: blade_bot={bot_nosurf*1e3:.2f}mm, top_z={top_nosurf*1e3:.2f}mm, Fz={fz_nosurf:.3f}N | '
        f'VF+EE: blade_bot={bot_surf*1e3:.2f}mm, top_z={top_surf*1e3:.2f}mm, Fz={fz_surf:.3f}N'
    )
    # Vertex-only completely misses the interior face, so blade falls near/to the floor (~2mm..10mm)
    assert bot_nosurf < 0.020
    # VF+EE catches the blade cleanly on the deformed coarse face with genuine reaction support force
    assert fz_surf > 0.5
    assert bot_surf >= top_surf - 0.005
    assert 0.038 < bot_surf < 0.12


def test_soft_pad_gripper_lifts_soft_ball_multisoft() -> None:
    """Two-jaw gripper with bonded soft pads squeezes and lifts a free soft ball via MultiSoftContactGpuSolver."""
    floor_sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))

    # Opposing 2-DoF prismatic jaws (common Z lift, +/-Y squeeze)
    hx_j, hy_j, hz_j = 0.030, 0.008, 0.030
    graph = RigidFlexGraph(
        name='dual_jaw_soft_gripper',
        bodies=[
            RigidBodySpec(
                name='mount', mass_kg=10.0, inertia_diag=(0.1, 0.1, 0.1),
                rest_pose_7d=(0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='l_lift', mass_kg=0.3, inertia_diag=(1e-3, 1e-3, 1e-3),
                rest_pose_7d=(0.0, -0.056, 0.038, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='left_jaw', mass_kg=0.25, inertia_diag=(8e-4, 8e-4, 8e-4),
                rest_pose_7d=(0.0, -0.056, 0.038, 0.0, 0.0, 0.0, 1.0), fixed=False,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='r_lift', mass_kg=0.3, inertia_diag=(1e-3, 1e-3, 1e-3),
                rest_pose_7d=(0.0, 0.056, 0.038, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='right_jaw', mass_kg=0.25, inertia_diag=(8e-4, 8e-4, 8e-4),
                rest_pose_7d=(0.0, 0.056, 0.038, 0.0, 0.0, 0.0, 1.0), fixed=False,
                collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='lz', body_a=0, body_b=1, joint_type='prismatic',
                anchor_a=(0.0, -0.056, -0.262), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 0.0, 1.0),
                actuator_idx=0, kp=2500.0, kd=80.0, tau_max=150.0, omega_max=5.0, limits=(-0.15, 0.25),
            ),
            JointEdgeSpec(
                name='ly', body_a=1, body_b=2, joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=1, kp=2500.0, kd=80.0, tau_max=150.0, omega_max=5.0, limits=(-0.05, 0.05),
            ),
            JointEdgeSpec(
                name='rz', body_a=0, body_b=3, joint_type='prismatic',
                anchor_a=(0.0, 0.056, -0.262), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 0.0, 1.0),
                actuator_idx=2, kp=2500.0, kd=80.0, tau_max=150.0, omega_max=5.0, limits=(-0.15, 0.25),
            ),
            JointEdgeSpec(
                name='ry', body_a=3, body_b=4, joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=3, kp=2500.0, kd=80.0, tau_max=150.0, omega_max=5.0, limits=(-0.05, 0.05),
            ),
        ],
        actuators=[
            ActuatorMeta(name='lz', act_type='joint', segment_norm=0.0, side=-1.0, min_cmd=-0.15, max_cmd=0.25, body_id=1),
            ActuatorMeta(name='ly', act_type='joint', segment_norm=0.0, side=-1.0, min_cmd=-0.05, max_cmd=0.05, body_id=2),
            ActuatorMeta(name='rz', act_type='joint', segment_norm=0.0, side=1.0, min_cmd=-0.15, max_cmd=0.25, body_id=3),
            ActuatorMeta(name='ry', act_type='joint', segment_norm=0.0, side=1.0, min_cmd=-0.05, max_cmd=0.05, body_id=4),
        ],
        gravity=(0.0, 0.0, -9.81),
    )
    world = (
        WorldBuilder()
        .add_robot(graph)
        .set_sdf_world(floor_sdf)
        .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float32)
    )

    # Left pad (-Y: -0.048 .. -0.032), Right pad (+Y: +0.032 .. +0.048)
    v_lp, t_lp = make_tet_box(2, 2, 2, size=(0.056, 0.016, 0.056), center=(0.0, -0.040, 0.038))
    v_rp, t_rp = make_tet_box(2, 2, 2, size=(0.056, 0.016, 0.056), center=(0.0, +0.040, 0.038))
    pad_l = SoftTetGpuSolver(
        v_lp, t_lp, floor_sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=6.0e4, poisson_ratio=0.45, density=1100.0,
        rayleigh_alpha=1.5, kelvin_beta=0.002, integrator='xpbd', xpbd_iters=8, xpbd_omega=0.5,
        vertex_radius=0.002, device='cuda', dtype=torch.float32,
    )
    pad_r = SoftTetGpuSolver(
        v_rp, t_rp, floor_sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=6.0e4, poisson_ratio=0.45, density=1100.0,
        rayleigh_alpha=1.5, kelvin_beta=0.002, integrator='xpbd', xpbd_iters=8, xpbd_omega=0.5,
        vertex_radius=0.002, device='cuda', dtype=torch.float32,
    )

    # Target soft sphere sitting on the floor between the two pads
    v_ball, t_ball = make_tet_cube_sphere(radius=0.030, div=3, center=(0.0, 0.0, 0.033))
    ball = SoftTetGpuSolver(
        v_ball, t_ball, floor_sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=4.5e4, poisson_ratio=0.42, density=950.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002, integrator='xpbd', xpbd_iters=8, xpbd_omega=0.5,
        vertex_radius=0.002, sdf_mu=0.4, device='cuda', dtype=torch.float32,
    )

    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=True,
        coupling_iters=3,
        enable_soft_to_soft_contact=True,
        enable_surface_contact=True,
    )
    assert isinstance(coupled._multi_soft, MultiSoftContactGpuSolver) or coupled._multi_soft is None
    l_back = torch.nonzero(v_lp[:, 1] <= -0.0479, as_tuple=False).reshape(-1)
    r_back = torch.nonzero(v_rp[:, 1] >= +0.0479, as_tuple=False).reshape(-1)
    coupled.attach_soft_body(pad_l, BondedAttachmentSpec(vertex_ids=l_back, body='left_jaw', compliance=0.0), body_mu=1.2)
    coupled.attach_soft_body(pad_r, BondedAttachmentSpec(vertex_ids=r_back, body='right_jaw', compliance=0.0), body_mu=1.2)
    coupled.attach_soft_body(ball, None, body_mu=0.9)
    assert isinstance(coupled._multi_soft, MultiSoftContactGpuSolver)

    z0_ball = float(ball.x[0, :, 2].mean().item())
    tgt = torch.zeros((1, 4), device='cuda', dtype=torch.float32)
    min_det = 1.0
    for step in range(220):
        # Phase 1: squeeze smoothly (6.5mm per jaw) to pinch the soft ball; Phase 2: lift +6.5cm in Z
        squeeze = 0.0065 * min(1.0, (step + 1) / 55.0)
        lift = 0.065 * min(1.0, max(0.0, (step - 60) / 110.0))
        tgt[:, 0] = lift
        tgt[:, 1] = +squeeze
        tgt[:, 2] = lift
        tgt[:, 3] = -squeeze
        coupled.step(targets=tgt, steps=1)
        assert coupled.check_finite()
        min_det = min(
            min_det,
            float(pad_l.min_det_f().amin().item()),
            float(pad_r.min_det_f().amin().item()),
            float(ball.min_det_f().amin().item()),
        )

    z1_ball = float(ball.x[0, :, 2].mean().item())
    dz_ball = z1_ball - z0_ball
    print(f'[A2 MultiSoft Lift] ball dz={dz_ball*1e3:.2f}mm, min_det_f={min_det:.4f}')
    assert dz_ball > 0.030
    assert min_det > 0.30


def _make_kuhn_6tet_box(
    nx: int, ny: int, nz: int, size: tuple[float, float, float], origin: tuple[float, float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard non-crossed 6-tet Kuhn decomposition (typical of Delaunay/Gmsh/STL tetra meshes)."""
    sx, sy, sz = size
    ox, oy, oz = origin
    xs = torch.linspace(ox, ox + sx, nx + 1, dtype=torch.float64)
    ys = torch.linspace(oy, oy + sy, ny + 1, dtype=torch.float64)
    zs = torch.linspace(oz, oz + sz, nz + 1, dtype=torch.float64)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    verts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3).contiguous()

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    paths = (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
    )
    tet_list: list[tuple[int, int, int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for p in paths:
                    tet_list.append(tuple(vid(ix + a, iy + b, iz + c) for a, b, c in p))  # type: ignore[arg-type]
    return verts, torch.tensor(tet_list, dtype=torch.int32)


def test_anp_anti_locking_cantilever_nu_049() -> None:
    """At nu=0.49 on standard 6-tet mesh, Bonet-Burton ANP eliminates P1 volumetric locking while keeping J ~ 1."""
    sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, -9.81))
    L, W, H = 0.20, 0.05, 0.05
    verts, tets = _make_kuhn_6tet_box(6, 2, 2, size=(L, W, H), origin=(0.0, -0.5 * W, -0.5 * H))
    pin_mask = verts[:, 0] <= 1e-5
    tip_mask = verts[:, 0] >= (L - 1e-5)

    E, nu, rho = 2.0e5, 0.49, 1200.0
    sol_anp = SoftTetGpuSolver(
        verts, tets, sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=E, poisson_ratio=nu, density=rho,
        rayleigh_alpha=8.0, kelvin_beta=0.001,
        integrator='xpbd', xpbd_iters=16, xpbd_omega=0.65,
        volumetric_mode='anp', device='cuda', dtype=torch.float64,
    )
    sol_elem = SoftTetGpuSolver(
        verts, tets, sdf, batch=1, dt=0.002, substeps=6,
        youngs_modulus=E, poisson_ratio=nu, density=rho,
        rayleigh_alpha=8.0, kelvin_beta=0.001,
        integrator='xpbd', xpbd_iters=16, xpbd_omega=0.65,
        volumetric_mode='element', device='cuda', dtype=torch.float64,
    )
    sol_anp.set_pins(pin_mask)
    sol_elem.set_pins(pin_mask)

    for _ in range(300):
        sol_anp.step()
        sol_elem.step()
    assert sol_anp.check_finite() and sol_elem.check_finite()

    w_anp = -float(sol_anp.x[0, tip_mask, 2].mean().item())
    w_elem = -float(sol_elem.x[0, tip_mask, 2].mean().item())
    j_anp_mean = float(sol_anp.compute_det_f().mean().item())
    I_zz = W * (H ** 3) / 12.0
    q_line = rho * 9.81 * W * H
    w_eb = q_line * (L ** 4) / (8.0 * E * I_zz)
    print(f'[A2 ANP nu=0.49] w_ANP={w_anp*1e3:.2f}mm, w_EB={w_eb*1e3:.2f}mm, w_LockedP1={w_elem*1e3:.2f}mm, mean(J)={j_anp_mean:.4f}')

    assert w_anp > 2.0 * w_elem
    assert abs(j_anp_mean - 1.0) < 0.02
    assert w_anp > 0.020


def test_load_tet_mesh_vtk_roundtrip(tmp_path: Path) -> None:
    """load_tet_mesh imports external VTK tetrahedral mesh via meshio and runs SoftTetGpuSolver stably."""
    verts_raw, tets_raw = make_tet_cube_sphere(radius=0.04, div=2, center=(0.0, 0.0, 0.0))
    vtk_path = tmp_path / 'sample_orb.vtk'
    meshio.Mesh(
        points=verts_raw.numpy(),
        cells=[('tetra', tets_raw.numpy().astype(np.int32))],
    ).write(str(vtk_path))

    verts, tets = load_tet_mesh(str(vtk_path), scale=1.25, center=(0.0, 0.0, 0.15), dtype=torch.float32)
    assert verts.shape == verts_raw.shape
    assert tets.shape == tets_raw.shape
    assert abs(float(verts[:, 2].mean().item()) - 0.15) < 1e-5

    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    soft = SoftTetGpuSolver(
        verts, tets, sdf, batch=2, dt=0.002, substeps=6,
        youngs_modulus=5.0e4, poisson_ratio=0.45, density=1100.0,
        integrator='xpbd', xpbd_iters=8, device='cuda', dtype=torch.float32,
    )
    for _ in range(30):
        soft.step()
    assert soft.check_finite()
    assert float(soft.min_det_f().amin().item()) > 0.5
