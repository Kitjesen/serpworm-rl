"""Phase-7 Track 1 Verification: Dynamic Non-Convex Compound Collisions & 50-Object Stress Stability.

Validates on live CUDA GPU (zero nvcc, NVRTC sm_120):
  1. CompoundShape exact mass-weighted COM, parallel-axis 3x3 inertia tensor, nested flattening,
     and GpuNarrowphaseEngine / GpuRigidStackSolver integration.
  2. Hollow Cup Cavity Proof: sphere falls INSIDE a dynamic non-convex hollow cup (below rim height,
     supported by cup inner floor, NOT floating on convex-hull rim), then pours cleanly out when tilted;
     plus CompoundShape vs static GpuTriangleBVH tabletop.
  3. Concave Mesh Auto-Decomposition (decompose_concave_mesh, pure NumPy/SciPy) on raw L-bracket,
     U-channel & hollow-cup meshes: objects fall inside concave notches/channels + articulated robot
     link enters the concave recess and hooks/pushes the dynamic L-bracket.
  4. 50-Object Mixed Clutter Pile Stress (Compounds + Boxes + Spheres + Capsules + ConvexHulls) at
     B=128 and B=256 over 3.0 s: 0 NaN/Inf, 0 tunneling/escape, finite bounded energy, zero host sync,
     CUDAGraph bitwise parity 0.0, selective reset_envs bitwise 0.0, live throughput & peak VRAM.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from flexgraph.collision.decompose import (
    decompose_concave_mesh,
    make_hollow_cup_mesh,
    make_l_bracket_mesh,
    make_u_channel_mesh,
)
from flexgraph.collision.narrowphase_gpu import (
    GpuNarrowphaseEngine,
    GpuRigidStackSolver,
    is_gpu_collision_available,
)
from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CompoundShape,
    CylinderShape,
    RigidBodyCollider,
    SphereShape,
    make_octahedron_hull,
    make_prism_hull,
)
from flexgraph.engine.world import UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.graph import (
    ActuatorMeta,
    ContactSiteSpec,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import GpuTriangleBVH

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gpu_collision_available() and is_unified_engine_available()),
    reason='CUDA GPU + NVRTC unified engine required',
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_plane_mesh(half_xy: float = 2.0, z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    h = float(half_xy)
    verts = np.array(
        [[-h, -h, z], [h, -h, z], [h, h, z], [-h, h, z]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, faces


def _quat_xyzw_to_z_axis(q: np.ndarray) -> np.ndarray:
    """World +Z local axis of a body with quaternion (x, y, z, w)."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
        dtype=np.float64,
    )


def _make_hook_arm_graph(base_z: float = 0.08) -> RigidFlexGraph:
    """Minimal 2-DoF planar-XZ articulated arm (prismatic X + prismatic Z) with a sphere probe tip."""
    bodies = [
        RigidBodySpec(
            name='base',
            mass_kg=5.0,
            inertia_diag=(0.05, 0.05, 0.05),
            rest_pose_7d=(0.0, 0.0, base_z, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.01,
        ),
        RigidBodySpec(
            name='carriage_x',
            mass_kg=1.0,
            inertia_diag=(0.01, 0.01, 0.01),
            rest_pose_7d=(0.0, 0.0, base_z, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.01,
        ),
        RigidBodySpec(
            name='probe_tip',
            mass_kg=1.5,
            inertia_diag=(0.01, 0.01, 0.01),
            rest_pose_7d=(0.0, 0.0, base_z, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.015,
        ),
    ]
    joints = [
        JointEdgeSpec(
            name='slide_x',
            body_a=0,
            body_b=1,
            joint_type='prismatic',
            anchor_a=(0.0, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(1.0, 0.0, 0.0),
            actuator_idx=0,
            kp=400.0,
            kd=35.0,
            tau_max=120.0,
            omega_max=20.0,
            limits=(-0.6, 0.6),
        ),
        JointEdgeSpec(
            name='slide_z',
            body_a=1,
            body_b=2,
            joint_type='prismatic',
            anchor_a=(0.0, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, 0.0, 1.0),
            actuator_idx=1,
            kp=400.0,
            kd=35.0,
            tau_max=120.0,
            omega_max=20.0,
            limits=(-0.3, 0.4),
        ),
    ]
    actuators = [
        ActuatorMeta(name='act_x', act_type='joint', segment_norm=0.0, side=0.0, min_cmd=-0.6, max_cmd=0.6, body_id=1),
        ActuatorMeta(name='act_z', act_type='joint', segment_norm=1.0, side=0.0, min_cmd=-0.3, max_cmd=0.4, body_id=2),
    ]
    sites = [
        ContactSiteSpec(name='probe_ball', owner_body=2, local_pos=(0.0, 0.0, 0.0), contact_mode='isotropic_pad', radius_m=0.015),
    ]
    return RigidFlexGraph(
        name='hook_arm_2dof',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        contact_sites=sites,
    )


# ---------------------------------------------------------------------------
# Test 0: Exact CompoundShape Math, Flattening, Narrowphase & Stack Solver
# ---------------------------------------------------------------------------
def test_compound_mass_inertia_and_narrowphase() -> None:
    # Two disjoint boxes along X + rotated capsule -> verify exact COM and parallel-axis theorem
    b1 = BoxShape((0.1, 0.05, 0.05))
    b2 = BoxShape((0.05, 0.1, 0.05))
    # 90 deg rotation around Z in xyzw: (0, 0, sin(pi/4), cos(pi/4))
    q90z = (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.3, 0.1, -0.05])

    comp = CompoundShape([(b1, p1, (0.0, 0.0, 0.0, 1.0)), (b2, p2, q90z)], recenter=True)
    rho = 1250.0
    m1, I1 = b1.mass_properties(rho)
    m2, I2 = b2.mass_properties(rho)
    m_exp = m1 + m2
    com_exp = (m1 * p1 + m2 * p2) / m_exp
    r1 = p1 - com_exp
    r2 = p2 - com_exp
    R2 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    eye3 = np.eye(3)
    I_exp = (
        I1 + m1 * (float(r1 @ r1) * eye3 - np.outer(r1, r1))
        + R2 @ I2 @ R2.T + m2 * (float(r2 @ r2) * eye3 - np.outer(r2, r2))
    )

    m_got, I_got = comp.mass_properties(rho)
    assert abs(m_got - m_exp) < 1e-12
    assert np.allclose(comp.com_offset, com_exp, atol=1e-12)
    assert np.allclose(I_got, I_exp, atol=1e-12)

    # Nested CompoundShape flattening preserves exact mass, COM & inertia
    s3 = SphereShape(0.04)
    nested = CompoundShape([(comp, (0.05, -0.02, 0.03), q90z), (s3, (-0.1, 0.0, 0.0), (0, 0, 0, 1))], recenter=True)
    assert nested.num_children == 3
    m_n, I_n = nested.mass_properties(rho)
    m3, _ = s3.mass_properties(rho)
    assert abs(m_n - (m_exp + m3)) < 1e-11
    assert np.allclose(I_n, I_n.T, atol=1e-12)
    assert float(np.linalg.eigvalsh(I_n).min()) > 0.0

    # GpuNarrowphaseEngine direct queries on CompoundShape (hollow cup vs sphere inside vs touching wall)
    cup = make_hollow_cup_mesh()
    ball = SphereShape(0.018)
    floor_v, floor_f = _make_plane_mesh(1.0, 0.0)
    bvh = GpuTriangleBVH(floor_v, floor_f, device='cuda')
    eng = GpuNarrowphaseEngine([cup.compound, ball], meshes=[bvh], device='cuda')

    # Sphere floating cleanly inside the hollow cup cavity (z_local = 0.055 - com_z -> clear of floor & walls!)
    z_inside = 0.06 - float(cup.compound.com_offset[2])
    d_in = eng.distance(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1, [0.0, 0.0, z_inside], [1.0, 0.0, 0.0, 0.0])
    assert float(d_in.distance[0].item()) > 0.015, f'Expected clear cavity inside cup, got dist={d_in.distance[0].item()}'

    m_in = eng.collide(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1, [0.0, 0.0, z_inside], [1.0, 0.0, 0.0, 0.0])
    assert int(m_in.count[0].item()) == 0, 'Sphere inside hollow cup cavity should have 0 contacts!'

    # Sphere touching cup inner floor -> positive penetration, upward normal (+Z)
    z_touch = 0.014 + 0.016 - float(cup.compound.com_offset[2])  # 2 mm penetration into bottom
    m_flr = eng.collide(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1, [0.0, 0.0, z_touch], [1.0, 0.0, 0.0, 0.0])
    assert int(m_flr.count[0].item()) >= 1
    assert float(m_flr.pen[0, 0].item()) > 0.001
    assert float(m_flr.normal[0, 2].item()) > 0.95

    # Cup vs static triangle BVH floor
    z_cup_on_floor = float(cup.compound.com_offset[2]) - 0.002
    m_bvh = eng.collide_mesh(0, [0.0, 0.0, z_cup_on_floor], [1.0, 0.0, 0.0, 0.0], mesh=0)
    assert int(m_bvh.count[0].item()) >= 3

    # GpuRigidStackSolver sanity with dynamic hollow cup + ball inside
    cup_z0 = float(cup.compound.com_offset[2]) + 0.002
    ball_z0 = 0.14
    solver = GpuRigidStackSolver(
        [
            RigidBodyCollider(cup.compound, mass=0.45, position=(0.0, 0.0, cup_z0), friction=0.7),
            RigidBodyCollider(ball, mass=0.05, position=(0.0, 0.0, ball_z0), friction=0.4),
        ],
        num_envs=8,
        dt=0.004,
        ground_z=0.0,
        device='cuda',
    )
    solver.step(200)
    torch.cuda.synchronize()
    z_ball = float(solver.pos[0, 1, 2].item())
    z_cup_rim = float(solver.pos[0, 0, 2].item()) + (0.10 - float(cup.compound.com_offset[2]))
    assert torch.isfinite(solver.pos).all()
    assert 0.025 < z_ball < z_cup_rim - 0.05, f'GpuRigidStackSolver ball z={z_ball:.4f}, rim={z_cup_rim:.4f}'


# ---------------------------------------------------------------------------
# Test 1: Hollow Cup Cavity Proof (Settle Inside Cavity + Pour Out on Tilt + BVH)
# ---------------------------------------------------------------------------
def test_hollow_cup_cavity_and_pour() -> None:
    cup_mesh = make_hollow_cup_mesh(
        outer_radius=0.06,
        inner_radius=0.048,
        height=0.10,
        bottom_thickness=0.014,
        n_sides=8,
        recenter=True,
    )
    com_z = float(cup_mesh.compound.com_offset[2])
    r_ball = 0.018
    ball_shape = SphereShape(r_ball)

    # Place cup upright on SDF floor (z=0), drop sphere directly above cavity opening
    cup_z0 = com_z + 0.001
    ball_z0 = 0.16
    world = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_rigid_object(
            cup_mesh.compound,
            mass=0.50,
            pose=(0.0, 0.0, cup_z0, 0.0, 0.0, 0.0, 1.0),
            mu=0.7,
            restitution=0.0,
            linear_damping=0.2,
            angular_damping=0.4,
            name='cup',
        )
        .add_rigid_object(
            ball_shape,
            mass=0.05,
            pose=(0.005, -0.003, ball_z0, 0.0, 0.0, 0.0, 1.0),
            mu=0.35,
            restitution=0.05,
            linear_damping=0.1,
            angular_damping=0.1,
            name='ball',
        )
        .build(batch=16, dt=0.004, pgs_iters=28, split_impulse=True, warm_start_factor=0.8)
    )

    # Phase A: Drop & settle inside hollow cup cavity (1.2 s = 300 steps)
    world.step(steps=300)
    torch.cuda.synchronize()
    assert world.check_finite()

    ox = world.obj_x.detach().cpu().numpy()  # [B, 2, 7]
    cup_p = ox[:, 0, :3]
    cup_q = ox[:, 0, 3:7]
    ball_p = ox[:, 1, :3]

    cup_bottom_z = cup_p[:, 2] - com_z
    cup_rim_z = cup_bottom_z + 0.10
    expected_ball_z = cup_bottom_z + 0.014 + r_ball  # ~0.032 m
    convex_hull_rim_z = cup_rim_z + r_ball           # ~0.118 m (what a convex hull would wrongly give!)
    lat_dist = np.hypot(ball_p[:, 0] - cup_p[:, 0], ball_p[:, 1] - cup_p[:, 1])

    print(
        f'\n[Hollow Cup Cavity] cup_bottom_z={cup_bottom_z.mean():.4f}m, '
        f'ball_z={ball_p[:, 2].mean():.4f}m (expected={expected_ball_z.mean():.4f}m, '
        f'rim={cup_rim_z.mean():.4f}m, hull_top={convex_hull_rim_z.mean():.4f}m), '
        f'lat_dist={lat_dist.mean():.4f}m'
    )

    assert np.all(np.abs(cup_bottom_z) < 0.003), f'Cup floor drift too large: {cup_bottom_z}'
    assert np.all(np.abs(ball_p[:, 2] - expected_ball_z) < 0.004), (
        f'Ball did not rest on inner cup floor: got {ball_p[:, 2].mean():.4f}, exp {expected_ball_z.mean():.4f}'
    )
    assert np.all(ball_p[:, 2] < cup_rim_z - 0.05), 'Ball floated near convex hull rim instead of entering cavity!'
    assert np.all(lat_dist < 0.048 - r_ball + 0.005), f'Ball escaped cup wall: lat_dist={lat_dist.max():.4f}'

    # Phase B: Tilt cup over via external torque -> ball rolls out of cavity cleanly!
    # Cup weight = 0.50*9.81 = 4.905 N, outer base radius = 0.06 m -> tipping threshold ~ 0.295 N*m;
    # apply 0.70 N*m around +Y to cleanly tip cup past 90 deg, then release so the sphere pours out!
    world.obj_wrench_ext.zero_()
    world.obj_wrench_ext[:, 0, 4] = 0.70  # tau_y on cup
    for _ in range(120):
        world.step(steps=1, use_external_forces=True)
    world.obj_wrench_ext.zero_()
    world.step(steps=300)
    torch.cuda.synchronize()
    assert world.check_finite()

    ox2 = world.obj_x.detach().cpu().numpy()
    cup_p2 = ox2[:, 0, :3]
    cup_q2 = ox2[:, 0, 3:7]
    ball_p2 = ox2[:, 1, :3]
    z_axis_cup = _quat_xyzw_to_z_axis(cup_q2[0])
    sep_xy = np.hypot(ball_p2[:, 0] - cup_p2[:, 0], ball_p2[:, 1] - cup_p2[:, 1])
    print(
        f'[Hollow Cup Pour] cup_z_axis_z={z_axis_cup[2]:.3f}, '
        f'ball_z={ball_p2[:, 2].mean():.4f}m (r={r_ball:.4f}m), sep_xy={sep_xy.mean():.4f}m'
    )
    assert z_axis_cup[2] < 0.25, f'Cup did not tip over sufficiently: z_axis={z_axis_cup}'
    assert np.all(sep_xy > 0.065), f'Ball did not pour out of tilted cup: sep_xy={sep_xy.min():.4f}'
    assert np.all(np.abs(ball_p2[:, 2] - r_ball) < 0.005), f'Poured ball not on floor: z={ball_p2[:, 2].mean():.4f}'

    # Phase C: Dynamic CompoundShape (hollow cup + sphere) on pure static GpuTriangleBVH floor (zero SDF!)
    fv, ff = _make_plane_mesh(2.0, 0.0)
    bvh_floor = GpuTriangleBVH(fv, ff, device='cuda')
    w_bvh = (
        WorldBuilder()
        .set_triangle_bvh(bvh_floor, mu=0.7)
        .add_rigid_object(cup_mesh.compound, mass=0.5, pose=(0.0, 0.0, cup_z0, 0, 0, 0, 1), mu=0.7)
        .add_rigid_object(ball_shape, mass=0.05, pose=(0.0, 0.0, ball_z0, 0, 0, 0, 1), mu=0.4)
        .build(batch=8, dt=0.004, pgs_iters=24)
    )
    w_bvh.step(steps=250)
    torch.cuda.synchronize()
    assert w_bvh.check_finite()
    z_b_bvh = float(w_bvh.obj_x[0, 1, 2].item())
    z_c_bvh = float(w_bvh.obj_x[0, 0, 2].item()) - com_z
    assert abs(z_c_bvh) < 0.004
    assert abs(z_b_bvh - (0.014 + r_ball)) < 0.005


# ---------------------------------------------------------------------------
# Test 2: Auto-Decomposed L-Bracket / U-Channel Concave Notches + Robot Hook
# ---------------------------------------------------------------------------
def test_concave_mesh_decompose_and_robot_notch_interaction() -> None:
    lb_mesh = make_l_bracket_mesh(arm_x=0.14, arm_z=0.14, width_y=0.06, thickness=0.025, recenter=True)
    uc_mesh = make_u_channel_mesh(outer_x=0.16, width_y=0.08, wall_h=0.09, thickness=0.02, recenter=True)
    cup_mesh = make_hollow_cup_mesh()

    # Warm scipy.spatial import if installed so timing measures pure decomposition latency
    try:
        import scipy.spatial  # noqa: F401
    except Exception:
        pass

    t0 = time.perf_counter()
    lb_dec = decompose_concave_mesh(lb_mesh.vertices, lb_mesh.faces, max_parts=12, resolution=16)
    t_lb = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    uc_dec = decompose_concave_mesh(uc_mesh.vertices, uc_mesh.faces, max_parts=12, resolution=16)
    t_uc = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    cup_dec = decompose_concave_mesh(cup_mesh.vertices, cup_mesh.faces, max_parts=12, resolution=16)
    t_cup = (time.perf_counter() - t0) * 1e3

    print(
        f'\n[Auto-Decompose] L-bracket: {lb_dec.num_children} parts ({t_lb:.1f}ms), '
        f'U-channel: {uc_dec.num_children} parts ({t_uc:.1f}ms), '
        f'Hollow-cup: {cup_dec.num_children} parts ({t_cup:.1f}ms)'
    )
    assert lb_dec.num_children == 2
    assert uc_dec.num_children == 3
    assert 4 <= cup_dec.num_children <= 12
    assert t_lb < 250.0 and t_uc < 250.0 and t_cup < 500.0

    # Part A: Drop small dynamic spheres into the concave notch of auto-decomposed L-bracket & U-channel!
    lb_lo, lb_hi = lb_dec.local_aabb()
    uc_lo, uc_hi = uc_dec.local_aabb()
    r_s = 0.015
    # Place L-bracket at x=-0.30, U-channel at x=+0.30, both resting on floor z=0
    lb_z0 = -float(lb_lo[2]) + 0.001
    uc_z0 = -float(uc_lo[2]) + 0.001
    # Sphere 1 drops into L-bracket concave notch at x_local = +0.035 (well inside notch above horizontal arm!)
    # Recall L-bracket base extends to hi_x (~+0.096), upright wall is near lo_x (~-0.044..-0.018).
    notch_x = -0.30 + 0.5 * (float(lb_lo[0]) + 0.025 + float(lb_hi[0]))
    world_notch = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_rigid_object(lb_dec, mass=0.8, pose=(-0.30, 0.0, lb_z0, 0, 0, 0, 1), mu=0.7, name='l_bracket')
        .add_rigid_object(SphereShape(r_s), mass=0.04, pose=(notch_x, 0.0, 0.20, 0, 0, 0, 1), mu=0.5, name='s_lb')
        .add_rigid_object(uc_dec, mass=0.8, pose=(0.30, 0.0, uc_z0, 0, 0, 0, 1), mu=0.7, name='u_channel')
        .add_rigid_object(SphereShape(r_s), mass=0.04, pose=(0.30, 0.0, 0.18, 0, 0, 0, 1), mu=0.5, name='s_uc')
        .build(batch=16, dt=0.004, pgs_iters=28)
    )
    world_notch.step(steps=300)
    torch.cuda.synchronize()
    assert world_notch.check_finite()

    ox = world_notch.obj_x.detach().cpu().numpy()
    s_lb_z = float(ox[:, 1, 2].mean())
    s_uc_z = float(ox[:, 3, 2].mean())
    lb_top_z = float(ox[:, 0, 2].mean()) + float(lb_hi[2])
    uc_top_z = float(ox[:, 2, 2].mean()) + float(uc_hi[2])
    # A convex hull of the L-bracket at notch_x (~midpoint of arm) would block the sphere at z ~ 0.085 m;
    # the true concave notch lets it drop all the way down to base thickness (~0.026) + r_s (0.015) = 0.041 m!
    # A convex hull of the U-channel would block the sphere at wall_h (0.09) + r_s = 0.105 m;
    # the true concave channel lets it drop all the way down to base thickness (0.02) + r_s = 0.035 m!
    print(
        f'[Concave Notch] L-bracket sphere z={s_lb_z:.4f}m (top={lb_top_z:.4f}m), '
        f'U-channel sphere z={s_uc_z:.4f}m (top={uc_top_z:.4f}m)'
    )
    assert 0.032 < s_lb_z < 0.052, f'L-bracket sphere did not settle inside concave notch: z={s_lb_z:.4f}'
    assert 0.028 < s_uc_z < 0.045, f'U-channel sphere did not settle inside concave channel: z={s_uc_z:.4f}'
    assert s_lb_z < lb_top_z - 0.07
    assert s_uc_z < uc_top_z - 0.045

    # Part B: Articulated 2-DoF robot arm link enters the auto-decomposed L-bracket concave notch and hooks/pulls it!
    arm_graph = _make_hook_arm_graph(base_z=0.08)
    # Place L-bracket at x=0.0, z=lb_z0: upright wall sits around x = [-0.044, -0.018], notch open for x in [-0.018, +0.096], z in [0.026, 0.14]
    # Start robot probe tip at (x=+0.05, z=0.18) ABOVE the notch, lower into the concave notch to (x=+0.05, z=0.075),
    # then pull in -X to hook the upright L-bracket wall and drag the dynamic L-bracket in -X!
    world_arm = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_robot(arm_graph, name='arm')
        .add_rigid_object(
            lb_dec,
            mass=0.6,
            pose=(0.0, 0.0, lb_z0, 0, 0, 0, 1),
            mu=0.35,
            linear_damping=0.3,
            angular_damping=0.5,
            name='l_bracket',
        )
        .build(batch=8, dt=0.004, pgs_iters=28)
    )
    # Start probe tip above notch: slide_x=+0.05, slide_z=+0.11 (tip world z = 0.08 + 0.11 = 0.19)
    world_arm.set_robot_state(q=[0.05, 0.11], qd=[0.0, 0.0])
    # Step 1: Lower probe tip straight down INTO the concave notch (tip world z = 0.08 + 0.0 = 0.08, well below top 0.14!)
    world_arm.step([0.05, 0.0], steps=120)
    torch.cuda.synchronize()
    assert world_arm.check_finite()

    tip_idx = world_arm.body_index('probe_tip')
    tip_p1 = world_arm.x[0, tip_idx, :3].detach().cpu().numpy()
    lb_p1 = world_arm.obj_x[0, 0, :3].detach().cpu().numpy()
    # Probe entered the concave notch cleanly without pushing the L-bracket prematurely!
    assert tip_p1[2] < 0.095, f'Robot probe blocked by convex hull instead of entering notch: z={tip_p1[2]:.4f}'
    assert abs(lb_p1[0]) < 0.02, f'L-bracket disturbed prematurely before hooking: x={lb_p1[0]:.4f}'

    # Step 2: Sweep probe in -X to hook the upright inner face of the L-bracket and drag it!
    for k in range(150):
        tx = 0.05 - 0.25 * (k / 149.0)
        world_arm.step([tx, 0.0], steps=1)
    torch.cuda.synchronize()
    assert world_arm.check_finite()

    lb_p2 = world_arm.obj_x[0, 0, :3].detach().cpu().numpy()
    print(f'[Robot Concave Hook] tip_in_notch_z={tip_p1[2]:.4f}m, lb_x_before={lb_p1[0]:.4f}m -> lb_x_after={lb_p2[0]:.4f}m')
    assert lb_p2[0] < -0.08, f'Robot link inside concave notch failed to hook & pull L-bracket: x={lb_p2[0]:.4f}'


# ---------------------------------------------------------------------------
# Test 3: 50-Object Mixed Clutter Pile Stress (B=128 & B=256, 3.0 s)
# ---------------------------------------------------------------------------
def _build_50_object_clutter_world(
    batch: int,
    *,
    use_cuda_graph: bool = False,
    sleep_enabled: bool = True,
) -> UnifiedGpuWorld:
    cup_s = make_hollow_cup_mesh(outer_radius=0.055, inner_radius=0.043, height=0.085, bottom_thickness=0.013, n_sides=6).compound
    lb_s = make_l_bracket_mesh(arm_x=0.10, arm_z=0.10, width_y=0.045, thickness=0.02).compound
    uc_s = make_u_channel_mesh(outer_x=0.11, width_y=0.055, wall_h=0.065, thickness=0.018).compound
    box_s = BoxShape((0.04, 0.035, 0.03))
    sph_s = SphereShape(0.036)
    cap_s = CapsuleShape(0.026, 0.032)
    oct_s = make_octahedron_hull(0.042)
    pri_s = make_prism_hull(6, 0.038, 0.06)

    # 50 mixed dynamic shapes: 15 Compounds (5 cups, 5 L-brackets, 5 U-channels) + 35 convex primitives/hulls
    palette = [cup_s, lb_s, uc_s, box_s, sph_s, cap_s, oct_s, pri_s, box_s, sph_s]
    wb = WorldBuilder().set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))

    # 4 static container bin walls enclosing [-0.48, +0.48] x [-0.48, +0.48], height 0.70 m
    wall_h = 0.35
    wall_t = 0.04
    bin_half = 0.48
    wb.add_rigid_object(BoxShape((bin_half + wall_t, wall_t, wall_h)), pose=(0.0, bin_half + wall_t, wall_h, 0, 0, 0, 1), fixed=True, mu=0.6, name='wall_py')
    wb.add_rigid_object(BoxShape((bin_half + wall_t, wall_t, wall_h)), pose=(0.0, -(bin_half + wall_t), wall_h, 0, 0, 0, 1), fixed=True, mu=0.6, name='wall_ny')
    wb.add_rigid_object(BoxShape((wall_t, bin_half + wall_t, wall_h)), pose=(bin_half + wall_t, 0.0, wall_h, 0, 0, 0, 1), fixed=True, mu=0.6, name='wall_px')
    wb.add_rigid_object(BoxShape((wall_t, bin_half + wall_t, wall_h)), pose=(-(bin_half + wall_t), 0.0, wall_h, 0, 0, 0, 1), fixed=True, mu=0.6, name='wall_nx')

    # 50 dynamic objects arranged in a 5 x 2 x 5 staggered 3D drop grid (guaranteed non-overlapping at t=0)
    rng = np.random.default_rng(701)
    for idx in range(50):
        sh = palette[idx % len(palette)]
        layer = idx // 10
        cell = idx % 10
        ix = cell % 5
        iy = cell // 5
        px = -0.30 + ix * 0.15 + float(rng.uniform(-0.015, 0.015))
        py = -0.14 + iy * 0.28 + float(rng.uniform(-0.02, 0.02)) + (0.04 if (layer & 1) else -0.04)
        pz = 0.10 + layer * 0.145
        # Deterministic gentle tilt quaternion (xyzw)
        ang = float(rng.uniform(-0.45, 0.45))
        ax = rng.normal(size=3)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-8)
        s, c = math.sin(0.5 * ang), math.cos(0.5 * ang)
        q_xyzw = (float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), float(c))
        wb.add_rigid_object(
            sh,
            mass=0.25,
            pose=(px, py, pz, *q_xyzw),
            mu=0.65,
            restitution=0.02,
            linear_damping=0.15,
            angular_damping=0.25,
            name=f'clutter_{idx}',
        )

    return wb.build(
        batch=batch,
        dt=0.005,
        pgs_iters=20,
        max_contacts=320,
        split_impulse=True,
        warm_start_factor=0.8,
        ccd_enabled=True,
        sleep_enabled=sleep_enabled,
        use_cuda_graph=use_cuda_graph,
    )


def test_50_object_mixed_clutter_pile_stress() -> None:
    # 1. Run 50-object mixed clutter drop at B=128 for full 3.0 s (600 steps) + verify zero host sync,
    #    0 NaN/Inf, 0 tunneling/escape, bounded settling energy, selective reset_envs & CUDAGraph bitwise parity!
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    w128 = _build_50_object_clutter_world(batch=128, use_cuda_graph=False, sleep_enabled=True)
    assert w128.n_objects == 54  # 4 static bin walls + 50 dynamic mixed objects

    # Zero-sync verification on steady step
    w128.step(steps=1)
    torch.cuda.synchronize()
    prev_sync = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        w128.step(steps=10)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    torch.cuda.synchronize()

    # Full 3.0 s (600 steps @ dt=0.005s) drop from clean reset & measure live RTX 5060 throughput
    w128.reset()
    torch.cuda.synchronize()

    # Record kinetic energy peak shortly after drop vs settled energy at t = 3.0 s
    t0 = time.perf_counter()
    for _ in range(6):
        w128.step(steps=20)  # t = 0.6 s (mid-impact)
    v_mid = w128.obj_v[:, 4:, :3]
    ke_mid = float((0.5 * 0.25 * (v_mid ** 2).sum(dim=-1)).sum(dim=-1).mean().item())

    for _ in range(24):
        w128.step(steps=20)  # t = 3.0 s total (600 steps)
    torch.cuda.synchronize()
    elapsed_128 = time.perf_counter() - t0
    peak_vram_128_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    sps_128 = (128 * 600) / max(elapsed_128, 1e-9)

    assert w128.check_finite(), 'NaN/Inf or failed env detected in 50-object B=128 clutter stress!'
    dyn_p = w128.obj_x[:, 4:, :3]
    dyn_v = w128.obj_v[:, 4:, :3]
    min_z = float(dyn_p[..., 2].min().item())
    max_z = float(dyn_p[..., 2].max().item())
    max_xy = float(dyn_p[..., :2].abs().max().item())
    ke_end = float((0.5 * 0.25 * (dyn_v ** 2).sum(dim=-1)).sum(dim=-1).mean().item())
    max_spd = float(dyn_v.norm(dim=-1).max().item())

    print(
        f'\n[50-Obj Clutter B=128, 3.0s] {sps_128:,.0f} env-steps/s | peak_vram={peak_vram_128_mb:.1f} MB | '
        f'z=[{min_z:.4f}, {max_z:.4f}]m | max_xy={max_xy:.4f}m | '
        f'KE: {ke_mid:.3f}J -> {ke_end:.4f}J | max_v={max_spd:.3f}m/s'
    )
    assert min_z > -0.015, f'Object tunneled through floor: min_z={min_z:.4f}m'
    assert max_z < 1.20, f'Object exploded vertically: max_z={max_z:.4f}m'
    assert max_xy < 0.52, f'Object escaped container bin walls: max_xy={max_xy:.4f}m'
    assert ke_end < 1.0 and max_spd < 2.0, f'50-object pile energy did not settle: ke={ke_end:.4f}J, max_v={max_spd:.3f}'

    # Selective reset_envs bitwise verification
    x_before = w128.obj_x.clone()
    mask = torch.zeros(128, dtype=torch.bool, device='cuda')
    mask[1::2] = True
    w128.reset_envs(mask)
    torch.cuda.synchronize()
    unchanged_diff = float((w128.obj_x[0::2] - x_before[0::2]).abs().max().item())
    assert unchanged_diff == 0.0, f'Selective reset mutated untouched envs: {unchanged_diff}'
    assert float(w128.obj_x[1, 4, 2].item()) > 0.09  # restored to initial drop height

    # CUDAGraph bitwise parity 0.0 on the exact 50-object mixed compound world!
    w128.reset()
    w128_g = _build_50_object_clutter_world(batch=128, use_cuda_graph=True, sleep_enabled=True)
    w128.step(steps=40)
    w128_g.step(steps=40)
    torch.cuda.synchronize()
    cg_diff_x = float((w128.obj_x - w128_g.obj_x).abs().max().item())
    cg_diff_v = float((w128.obj_v - w128_g.obj_v).abs().max().item())
    print(f'[50-Obj CUDAGraph Parity] diff_x={cg_diff_x:.1e}, diff_v={cg_diff_v:.1e}')
    assert cg_diff_x == 0.0 and cg_diff_v == 0.0
    w128.close()
    w128_g.close()
    del w128, w128_g

    # 2. Scale up to B=256 (12,800 simultaneous dynamic objects, 3,840 non-convex Compounds!) for 3.0 s
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    w256 = _build_50_object_clutter_world(batch=256, use_cuda_graph=True, sleep_enabled=True)
    # Warmup CUDAGraph capture cleanly before timing
    w256.step(steps=10)
    w256.reset()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(60):
        w256.step(steps=10)  # 600 steps = 3.0 s
    torch.cuda.synchronize()
    elapsed_256 = time.perf_counter() - t0
    peak_vram_256_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    sps_256 = (256 * 600) / max(elapsed_256, 1e-9)

    assert w256.check_finite(), 'NaN/Inf or failed env detected in 50-object B=256 clutter stress!'
    dyn_p256 = w256.obj_x[:, 4:, :3]
    min_z256 = float(dyn_p256[..., 2].min().item())
    max_xy256 = float(dyn_p256[..., :2].abs().max().item())
    asleep_frac = float(w256.obj_asleep[:, 4:].float().mean().item())
    print(
        f'[50-Obj Clutter B=256 CUDAGraph, 3.0s] {sps_256:,.0f} env-steps/s | '
        f'peak_vram={peak_vram_256_mb:.1f} MB | min_z={min_z256:.4f}m | '
        f'max_xy={max_xy256:.4f}m | asleep_frac={asleep_frac:.2%}'
    )
    assert min_z256 > -0.015
    assert max_xy256 < 0.52
    w256.close()
