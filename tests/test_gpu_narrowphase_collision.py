"""Comprehensive GPU verification suite for `flexgraph.collision`.

Covers:
1. Universal shape IR, procedural convex hulls (scipy & pure-numpy fallback), exact polyhedral inertia & support.
2. Exact Box-Box SAT + Sutherland-Hodgman face clipping (face-face, rotated 45 deg, edge-edge, corner-face, separated).
3. Exact 3D GJK + EPA for octahedra, prisms, boxes, cylinders, capsules, spheres, and random convex hulls
   (separated, grazing, deep overlap, coincident centers) vs exact FP64 Minkowski-difference reference.
4. Shape (Sphere, Capsule, Box, ConvexHull) vs `GpuTriangleBVH` stairs & corrugated-pipe narrowphase,
   including internal-edge snag elimination on subdivided flat treads.
5. Real 5-box vertical tower stacking (`dt=5 ms`, 400 steps = `2.0 s`): upright, `< 2 mm` drift/penetration, 0 NaNs.
6. Multi-prism convex hull stacking + Box/ConvexHull tumbling down real `make_stairs_mesh` + `ComposableSDFWorld`.
7. Zero host sync (`set_sync_debug_mode('error')`), `CUDAGraph` bitwise parity, and RTX 5060 throughput benchmark.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
import torch

from flexgraph.collision import (
    BoxShape,
    CapsuleShape,
    COLLISION_DEVICE_CUH,
    ConvexHullShape,
    CylinderShape,
    GpuNarrowphaseEngine,
    GpuRigidStackSolver,
    RigidBodyCollider,
    SphereShape,
    TriangleMeshShape,
    convex_hull_numpy,
    is_gpu_collision_available,
    make_box_hull,
    make_convex_hull_from_points,
    make_octahedron_hull,
    make_prism_hull,
)
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import make_corrugated_pipe_mesh, make_stairs_mesh

pytestmark = pytest.mark.skipif(not is_gpu_collision_available(), reason='CUDA + NVRTC required')


def _quat_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> list[float]:
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    s = math.sin(0.5 * angle_rad)
    return [math.cos(0.5 * angle_rad), float(ax[0] * s), float(ax[1] * s), float(ax[2] * s)]


def _exact_minkowski_signed_dist(
    h_a: ConvexHullShape,
    p_a: np.ndarray,
    q_a: np.ndarray,
    h_b: ConvexHullShape,
    p_b: np.ndarray,
    q_b: np.ndarray,
) -> float:
    """Exact FP64 signed distance (< 0 penetration, > 0 separation) via Minkowski difference A - B."""
    va = h_a.world_vertices(p_a, q_a)
    vb = h_b.world_vertices(p_b, q_b)
    pts = (va[:, None, :] - vb[None, :, :]).reshape(-1, 3)
    ch = ConvexHull(pts)
    offsets = ch.equations[:, 3]
    if np.all(offsets <= 1e-12):
        return float(np.max(offsets))
    verts = pts[ch.vertices]
    n = len(verts)
    res = minimize(
        lambda w: 0.5 * float(np.sum((w @ verts) ** 2)),
        np.full(n, 1.0 / n),
        jac=lambda w: verts @ (w @ verts),
        bounds=[(0.0, 1.0)] * n,
        constraints={'type': 'eq', 'fun': lambda w: float(np.sum(w) - 1.0), 'jac': lambda w: np.ones(n)},
        method='SLSQP',
        options={'ftol': 1e-14, 'maxiter': 500},
    )
    return float(np.linalg.norm(res.x @ verts))


# ---------------------------------------------------------------------------
# 1. Universal Shape IR & Procedural Convex Hulls
# ---------------------------------------------------------------------------
def test_shapes_ir_and_convex_hull_builders() -> None:
    assert 'box_box_sat' in COLLISION_DEVICE_CUH
    assert 'gjk_run' in COLLISION_DEVICE_CUH
    assert 'epa_run' in COLLISION_DEVICE_CUH
    assert 'mesh_collide' in COLLISION_DEVICE_CUH

    # Box hull mass & inertia match analytical BoxShape exactly
    he = (0.12, 0.19, 0.08)
    box = BoxShape(he)
    bhull = make_box_hull(he)
    m_box, I_box = box.mass_properties(1250.0)
    m_hull, I_hull = bhull.mass_properties(1250.0)
    assert math.isclose(m_box, m_hull, rel_tol=1e-12)
    assert np.allclose(I_box, I_hull, rtol=1e-12, atol=1e-14)
    assert bhull.num_vertices == 8 and bhull.num_faces == 6

    # Prism & octahedron analytical volumes
    prism = make_prism_hull(6, radius=0.2, height=0.3)
    expected_hex_vol = 0.5 * 6 * (0.2 ** 2) * math.sin(2 * math.pi / 6) * 0.3
    assert math.isclose(prism.volume, expected_hex_vol, rel_tol=1e-12)
    assert prism.num_vertices == 12 and prism.num_faces == 8

    octa = make_octahedron_hull(0.25)
    assert math.isclose(octa.volume, (4.0 / 3.0) * (0.25 ** 3), rel_tol=1e-12)
    assert octa.num_vertices == 6 and octa.num_faces == 8

    # Random 3D point cloud: scipy vs pure-numpy incremental fallback parity + hill-climbing support
    rng = np.random.default_rng(7)
    pts = rng.normal(loc=[0.5, -0.3, 1.2], scale=0.2, size=(64, 3))
    h_scipy = make_convex_hull_from_points(pts, use_scipy=True)
    h_numpy = make_convex_hull_from_points(pts, use_scipy=False)
    assert math.isclose(h_scipy.volume, h_numpy.volume, rel_tol=1e-10)
    assert np.allclose(h_scipy.com_offset, h_numpy.com_offset, atol=1e-10)
    assert h_scipy.num_vertices == h_numpy.num_vertices
    assert h_scipy.num_faces == h_numpy.num_faces

    # Pure-numpy hull directly on a subdivided cube merges coplanar faces into 6 quads
    grid = np.array(np.meshgrid(*[np.linspace(-0.2, 0.2, 4)] * 3)).reshape(3, -1).T
    h_cube = make_convex_hull_from_points(grid, use_scipy=False)
    assert h_cube.num_vertices == 8 and h_cube.num_faces == 6
    assert convex_hull_numpy(pts).shape[1] == 3

    for _ in range(25):
        d = rng.normal(size=3)
        s_brute = h_scipy.support(d)
        _, s_climb = h_scipy.support_hill_climb(d)
        assert math.isclose(float(s_brute @ d), float(s_climb @ d), rel_tol=1e-12, abs_tol=1e-12)

    # Analytical shapes sanity
    for sh in (SphereShape(0.15), CapsuleShape(0.05, 0.12), CylinderShape(0.08, 0.14)):
        m, I = sh.mass_properties(1000.0)
        assert m > 0.0 and np.all(np.linalg.eigvalsh(I) > 0.0)
        lo, hi = sh.local_aabb()
        assert np.all(hi > lo)


# ---------------------------------------------------------------------------
# 2. Exact Box-Box SAT + Face Clipping
# ---------------------------------------------------------------------------
def test_box_box_sat_analytical_cases() -> None:
    box = BoxShape((0.1, 0.1, 0.1))
    eng = GpuNarrowphaseEngine([box])
    qid = [1.0, 0.0, 0.0, 0.0]

    # (a) Face-face aligned overlap of 12 mm along +Z
    m = eng.collide(0, [0.0, 0.0, 0.1], qid, 0, [0.0, 0.0, 0.288], qid)
    assert int(m.count[0]) == 4
    assert np.allclose(m.normal[0].cpu().numpy(), [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(m.pen[0].cpu().numpy(), [0.012] * 4, atol=1e-5)
    # 4 distinct corners covering the 0.2 x 0.2 face
    pts = m.pos[0].cpu().numpy()
    assert np.allclose(pts[:, 2], 0.194, atol=1e-5)
    assert np.ptp(pts[:, 0]) > 0.19 and np.ptp(pts[:, 1]) > 0.19

    # (b) Face-face rotated 45 deg around Z (clipped octagonal overlap -> 4 spread points)
    q45z = _quat_axis_angle((0.0, 0.0, 1.0), math.pi / 4.0)
    m45 = eng.collide(0, [0.0, 0.0, 0.1], qid, 0, [0.0, 0.0, 0.29], q45z)
    assert int(m45.count[0]) == 4
    assert np.allclose(m45.normal[0].cpu().numpy(), [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(m45.pen[0].cpu().numpy(), [0.01] * 4, atol=1e-5)
    p45 = m45.pos[0].cpu().numpy()
    assert np.ptp(p45[:, 0]) > 0.15 and np.ptp(p45[:, 1]) > 0.15

    # (c) Edge-edge: box A tilted 45 deg about X, box B tilted 45 deg about Y (crossed top/bottom ridges)
    # Half-height along Z for each is 0.1 * sqrt(2)
    q45x = _quat_axis_angle((1.0, 0.0, 0.0), math.pi / 4.0)
    q45y = _quat_axis_angle((0.0, 1.0, 0.0), math.pi / 4.0)
    expected_pen = 0.015
    dz = 2.0 * 0.1 * math.sqrt(2.0) - expected_pen
    mee = eng.collide(0, [0.0, 0.0, 0.0], q45x, 0, [0.0, 0.0, dz], q45y)
    assert int(mee.count[0]) == 1
    assert np.allclose(mee.normal[0].cpu().numpy(), [0.0, 0.0, 1.0], atol=1e-4)
    assert math.isclose(float(mee.pen[0, 0]), expected_pen, abs_tol=1e-4)

    # (d) Corner-face: box B rotated so body diagonal (1,1,1)/sqrt(3) points straight down (-Z)
    # Rotation taking (1,1,1)/sqrt(3) -> (0,0,-1)
    v_diag = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    target = np.array([0.0, 0.0, -1.0])
    rot_axis = np.cross(v_diag, target)
    rot_ang = math.acos(float(np.dot(v_diag, target)))
    q_corner = _quat_axis_angle(tuple(rot_axis), rot_ang)
    corner_z = 0.1 * math.sqrt(3.0)
    pen_cf = 0.008
    mcf = eng.collide(0, [0.0, 0.0, 0.0], qid, 0, [0.0, 0.0, 0.1 + corner_z - pen_cf], q_corner)
    assert int(mcf.count[0]) >= 1
    assert np.allclose(mcf.normal[0].cpu().numpy(), [0.0, 0.0, 1.0], atol=1e-4)
    assert math.isclose(float(mcf.pen[0, : int(mcf.count[0])].max()), pen_cf, abs_tol=1e-4)

    # (e) Separated boxes -> count == 0
    msep = eng.collide(0, [0.0, 0.0, 0.0], qid, 0, [0.0, 0.0, 0.25], qid)
    assert int(msep.count[0]) == 0


# ---------------------------------------------------------------------------
# 3. Exact 3D GJK + EPA on Convex Hulls & Mixed Primitives
# ---------------------------------------------------------------------------
def test_gjk_epa_accuracy_vs_exact_reference() -> None:
    rng = np.random.default_rng(2026)
    hulls = [
        make_octahedron_hull(0.12),
        make_prism_hull(6, 0.10, 0.20),
        make_box_hull((0.09, 0.11, 0.08)),
        make_convex_hull_from_points(rng.normal(scale=0.10, size=(28, 3))),
        make_convex_hull_from_points(rng.normal(scale=0.10, size=(32, 3))),
    ]
    eng = GpuNarrowphaseEngine(hulls)

    ia, ib, pa, qa, pb, qb, refs = [], [], [], [], [], [], []
    # Include 25 separated, 25 deep overlap, 20 near-grazing, and 5 coincident-center cases
    for k in range(75):
        a = int(rng.integers(0, len(hulls)))
        b = int(rng.integers(0, len(hulls)))
        u_a = rng.normal(size=4)
        u_a /= np.linalg.norm(u_a)
        u_b = rng.normal(size=4)
        u_b /= np.linalg.norm(u_b)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        if k < 25:
            scale = rng.uniform(0.28, 0.45)  # separated
        elif k < 50:
            scale = rng.uniform(0.02, 0.13)  # deep overlap
        elif k < 70:
            scale = rng.uniform(0.14, 0.24)  # grazing / shallow overlap
        else:
            scale = 0.0  # exact coincident centers
        p_a = np.zeros(3)
        p_b = d * scale
        refs.append(_exact_minkowski_signed_dist(hulls[a], p_a, u_a, hulls[b], p_b, u_b))
        ia.append(a)
        ib.append(b)
        pa.append(p_a)
        qa.append(u_a)
        pb.append(p_b)
        qb.append(u_b)

    res = eng.distance(ia, pa, qa, ib, pb, qb)
    gpu_d = res.distance.cpu().numpy()
    gpu_n = res.normal.cpu().numpy()
    gpu_st = res.status.cpu().numpy()
    refs_arr = np.asarray(refs)

    assert np.all(np.isfinite(gpu_d))
    assert np.all(np.isfinite(gpu_n))
    assert np.allclose(np.linalg.norm(gpu_n, axis=1), 1.0, atol=1e-4)
    assert int((gpu_st == 2).sum()) == 0, 'EPA should not fall back on clean convex hulls'
    max_err = float(np.max(np.abs(gpu_d - refs_arr)))
    assert max_err < 1e-4, f'GJK/EPA signed distance max_err={max_err:.3e}'

    # Face-face hull-hull & forced-GJK box-box produce 4-point flat manifolds
    m_prism = eng.collide(1, [0.0, 0.0, 0.1], [1, 0, 0, 0], 1, [0.0, 0.0, 0.29], [1, 0, 0, 0])
    assert int(m_prism.count[0]) == 4
    assert np.allclose(m_prism.pen[0].cpu().numpy(), [0.01] * 4, atol=1e-4)
    assert np.allclose(m_prism.normal[0].cpu().numpy(), [0.0, 0.0, 1.0], atol=1e-4)

    m_box_gjk = eng.collide(2, [0.0, 0.0, 0.0], [1, 0, 0, 0], 2, [0.0, 0.0, 0.15], [1, 0, 0, 0], force_gjk=True)
    assert int(m_box_gjk.count[0]) == 4
    assert np.allclose(m_box_gjk.pen[0].cpu().numpy(), [0.01] * 4, atol=1e-4)

    # Mixed primitives: sphere, capsule, cylinder, box
    mixed = [SphereShape(0.1), CapsuleShape(0.05, 0.1), CylinderShape(0.08, 0.1), BoxShape((0.1, 0.1, 0.1))]
    eng_m = GpuNarrowphaseEngine(mixed)
    # Parallel capsules emit 2 contact points
    q90y = _quat_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0)
    m_cap = eng_m.collide(1, [0, 0, 0], q90y, 1, [0, 0, 0.09], q90y)
    assert int(m_cap.count[0]) == 2
    assert np.allclose(m_cap.pen[0, :2].cpu().numpy(), [0.01, 0.01], atol=1e-5)
    # Cylinder flat on box -> 4 rim contacts
    m_cyl = eng_m.collide(3, [0, 0, 0], [1, 0, 0, 0], 2, [0, 0, 0.19], [1, 0, 0, 0])
    assert int(m_cyl.count[0]) == 4
    assert np.allclose(m_cyl.pen[0].cpu().numpy(), [0.01] * 4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Shape vs GpuTriangleBVH Triangle-Mesh Narrowphase
# ---------------------------------------------------------------------------
def test_triangle_mesh_bvh_narrowphase_stairs_and_pipe() -> None:
    # Subdivided stairs mesh (internal triangle edges on every flat tread!)
    v_st, f_st = make_stairs_mesh(num_steps=4, step_run=0.25, step_rise=0.15, width=1.5, subdiv_x=2, subdiv_y=2)
    stairs = TriangleMeshShape(v_st, f_st)

    # Corrugated pipe mesh along +X with inward normals (radius 0.12 +/- 0.015)
    v_pp, f_pp = make_corrugated_pipe_mesh(length=2.0, radius_m=0.12, corrugation_amp_m=0.015, corrugation_freq=8.0, inward_normals=True)
    pipe = TriangleMeshShape(v_pp, f_pp)

    shapes = [
        SphereShape(0.05),
        CapsuleShape(0.04, 0.06),
        BoxShape((0.05, 0.05, 0.05)),
        make_prism_hull(6, 0.05, 0.10),
    ]
    eng = GpuNarrowphaseEngine(shapes, [stairs, pipe])
    qid = [1.0, 0.0, 0.0, 0.0]

    # On step 0 tread: x in [0.0, 0.25], z = 0.15. Place each shape overlapping by 10 mm at x = 0.125 (right on internal edge!).
    z_centers = [0.15 + 0.05 - 0.01, 0.15 + 0.10 - 0.01, 0.15 + 0.05 - 0.01, 0.15 + 0.05 - 0.01]
    pos_st = [[0.125, 0.0, z] for z in z_centers]
    m_st = eng.collide_mesh([0, 1, 2, 3], pos_st, [qid] * 4, mesh=0)
    for k in range(4):
        cnt = int(m_st.count[k])
        assert cnt >= 1
        # Verify internal-edge filtering: every contact normal on the flat subdivided tread is purely +Z
        ns = m_st.point_normal[k, :cnt].cpu().numpy()
        assert np.allclose(ns, [0.0, 0.0, 1.0], atol=1e-4), f'shape {k} had snagged normal {ns}'
        assert math.isclose(float(m_st.pen[k, :cnt].max()), 0.01, abs_tol=5e-4)
    assert int(m_st.count[2]) == 4  # Box on tread gets full 4-point support
    assert int(m_st.count[3]) == 4  # Hex prism on tread gets 4-point support

    # Sphere rolling across subdivided tread at 20 x-positions: zero lateral normal snags!
    xs = np.linspace(0.06, 0.19, 20)
    pos_roll = np.stack([xs, np.zeros_like(xs), np.full_like(xs, 0.15 + 0.05 - 0.005)], axis=-1)
    m_roll = eng.collide_mesh(0, pos_roll, qid, mesh=0)
    assert torch.all(m_roll.count >= 1)
    for k in range(20):
        cnt = int(m_roll.count[k])
        ns = m_roll.point_normal[k, :cnt].cpu().numpy()
        assert np.all(ns[:, 2] > 0.9999), f'internal edge snag at x={xs[k]:.4f}: {ns}'

    # Corrugated pipe: place sphere, capsule, box, hull pressing into the bottom wall (-Z) at x=1.0
    # At x=1.0 (half length, freq=8 -> sin(8*pi)=0), local pipe radius is ~0.12 m, wall at z = -0.12
    pos_pp = [
        [1.0, 0.0, -0.08],   # sphere r=0.05 -> penetrates bottom wall by ~10 mm
        [1.0, 0.0, -0.085],  # capsule (horizontal along X) r=0.04 -> penetrates by ~5 mm
        [1.0, 0.0, -0.08],   # box hz=0.05 -> penetrates bottom wall
        [1.0, 0.0, -0.08],   # prism hz=0.05 -> penetrates bottom wall
    ]
    q90y = _quat_axis_angle((0.0, 1.0, 0.0), math.pi / 2.0)
    m_pp = eng.collide_mesh([0, 1, 2, 3], pos_pp, [qid, q90y, qid, qid], mesh=1)
    for k in range(4):
        cnt = int(m_pp.count[k])
        assert cnt >= 1, f'shape {k} missed corrugated pipe wall'
        assert float(m_pp.normal[k, 2]) > 0.7, f'shape {k} normal should push inward (+Z), got {m_pp.normal[k].tolist()}'
        assert float(m_pp.pen[k, :cnt].max()) > 0.0


# ---------------------------------------------------------------------------
# 5. Real 5-Box Vertical Tower Stacking Test (dt=5 ms, 2.0 s = 400 steps)
# ---------------------------------------------------------------------------
def test_five_box_vertical_tower_stacking_2s() -> None:
    half = 0.1
    bodies = [
        RigidBodyCollider(
            BoxShape((half, half, half)),
            mass=1.0,
            friction=0.8,
            restitution=0.0,
            position=(0.0, 0.0, half + 2.0 * half * i),
        )
        for i in range(5)
    ]
    solver = GpuRigidStackSolver(bodies, num_envs=8, dt=0.005, ground_z=0.0)
    init_pos = solver.pos.clone()

    solver.step(400)  # 2.0 s
    torch.cuda.synchronize()

    assert torch.all(torch.isfinite(solver.pos))
    assert torch.all(torch.isfinite(solver.quat))
    assert torch.all(torch.isfinite(solver.linvel))
    assert torch.all(torch.isfinite(solver.angvel))

    pos_err = (solver.pos - init_pos).abs()
    max_drift = float(pos_err.max())
    max_pen = float(solver.max_penetration().max())
    max_vel = float(solver.linvel.abs().max())

    print(
        f'\n[5-box tower 2.0s] max_drift={max_drift*1000:.4f} mm, '
        f'max_pen={max_pen*1000:.4f} mm, max_vel={max_vel:.3e} m/s'
    )
    assert max_drift < 2e-3, f'5-box stack drifted {max_drift*1000:.3f} mm (>= 2 mm)'
    assert max_pen < 2e-3, f'5-box stack penetration {max_pen*1000:.3f} mm (>= 2 mm)'
    assert max_vel < 5e-3, f'5-box stack still moving: {max_vel:.3e} m/s'

    # Also verify a 4-layer convex-hull (hexagonal prism) stack via GJK/EPA + face clipping
    prism_bodies = [
        RigidBodyCollider(
            make_prism_hull(6, radius=0.12, height=0.16),
            mass=1.0,
            friction=0.8,
            position=(0.0, 0.0, 0.08 + 0.16 * i),
        )
        for i in range(4)
    ]
    psolver = GpuRigidStackSolver(prism_bodies, num_envs=4, dt=0.005, ground_z=0.0)
    p_init = psolver.pos.clone()
    psolver.step(300)
    torch.cuda.synchronize()
    assert torch.all(torch.isfinite(psolver.pos))
    assert float((psolver.pos - p_init).abs().max()) < 2e-3
    assert float(psolver.max_penetration().max()) < 2e-3


# ---------------------------------------------------------------------------
# 6. Box & Convex Hull Tumbling Down Real Triangle-Mesh Stairs + SDF World
# ---------------------------------------------------------------------------
def test_tumbling_down_triangle_mesh_stairs_and_sdf_world() -> None:
    num_steps, step_run, step_rise = 6, 0.25, 0.14
    v_st, f_st = make_stairs_mesh(num_steps=num_steps, step_run=step_run, step_rise=step_rise, width=2.0, include_landing=True)
    stairs = TriangleMeshShape(v_st, f_st)

    # Launch a box, a hex prism, and an octahedron off the top step in -X so they bounce & tumble down multiple steps
    bodies = [
        RigidBodyCollider(
            BoxShape((0.055, 0.055, 0.055)),
            mass=1.0,
            friction=0.35,
            restitution=0.25,
            position=(1.46, -0.35, num_steps * step_rise + 0.08),
            linear_velocity=(-2.0, 0.0, 0.1),
            angular_velocity=(0.0, -3.0, 0.5),
        ),
        RigidBodyCollider(
            make_prism_hull(6, 0.06, 0.10),
            mass=1.0,
            friction=0.35,
            restitution=0.25,
            position=(1.46, 0.0, num_steps * step_rise + 0.08),
            linear_velocity=(-2.0, 0.0, 0.1),
            angular_velocity=(0.5, -3.0, 0.0),
        ),
        RigidBodyCollider(
            make_octahedron_hull(0.075),
            mass=1.0,
            friction=0.35,
            restitution=0.25,
            position=(1.46, 0.35, num_steps * step_rise + 0.09),
            linear_velocity=(-2.0, 0.0, 0.1),
            angular_velocity=(-0.5, -3.0, 0.2),
        ),
    ]
    solver = GpuRigidStackSolver(bodies, num_envs=4, dt=0.005, ground_z=0.0, meshes=[stairs], env_friction=0.45)

    start_z = solver.pos[0, :, 2].cpu().numpy().copy()
    start_x = solver.pos[0, :, 0].cpu().numpy().copy()
    min_clearance = float('inf')

    def stair_surface_z(x: float) -> float:
        if x < 0.0:
            return 0.0
        k = min(int(x // step_run), num_steps - 1)
        return (k + 1) * step_rise

    for _ in range(700):  # 3.5 s
        solver.step(1)
        p = solver.pos[0].cpu().numpy()
        assert np.all(np.isfinite(p))
        for j in range(3):
            # Conservative interior surface check (must never tunnel below the step/ground beneath COM)
            surf = stair_surface_z(float(p[j, 0]))
            if p[j, 0] < -0.08 or (p[j, 0] > 0.08 and (p[j, 0] % step_run) > 0.06 and (p[j, 0] % step_run) < step_run - 0.06):
                min_clearance = min(min_clearance, float(p[j, 2]) - surf)

    end_p = solver.pos[0].cpu().numpy()
    end_v = np.linalg.norm(solver.linvel[0].cpu().numpy(), axis=1)
    print(
        f'\n[stairs tumble 3.5s] end_x={end_p[:,0].round(3)} end_z={end_p[:,2].round(3)} '
        f'|v|={end_v.round(4)} min_com_above_tread={min_clearance*1000:.2f} mm'
    )
    # Every body descended multiple steps (> 0.25 m drop, > 0.35 m forward travel), stayed above terrain (zero tunneling), and settled!
    assert np.all(start_x - end_p[:, 0] > 0.35), f'bodies failed to descend stairs: x={end_p[:,0]}'
    assert np.all(start_z - end_p[:, 2] > 0.25), f'bodies failed to drop down steps: z={end_p[:,2]}'
    assert np.all(end_p[:, 2] > 0.02), f'body tunneled through ground: z={end_p[:,2]}'
    assert min_clearance > 0.02, f'tunneling detected into stair tread: min_clearance={min_clearance:.4f} m'
    assert np.all(end_v < 0.15), f'bodies did not settle under friction: |v|={end_v}'

    # ComposableSDFWorld integration: box & sphere drop onto HeightFieldSDF + BoxObstacleSDF
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0),
            BoxObstacleSDF(center=(0.0, 0.0, 0.10), half_extents=(0.25, 0.25, 0.10)),
        ]
    )
    sdf_bodies = [
        RigidBodyCollider(BoxShape((0.06, 0.06, 0.06)), mass=1.0, position=(0.0, 0.0, 0.32)),
        RigidBodyCollider(SphereShape(0.06), mass=1.0, position=(0.5, 0.0, 0.20)),
    ]
    sdf_sol = GpuRigidStackSolver(sdf_bodies, num_envs=4, dt=0.005, ground_z=None, sdf_world=world)
    sdf_sol.step(300)
    torch.cuda.synchronize()
    p_sdf = sdf_sol.pos[0].cpu().numpy()
    assert np.all(np.isfinite(p_sdf))
    # Box settles on top of BoxObstacleSDF (z = 0.20 + 0.06 = 0.26); sphere settles on floor (z = 0.06)
    assert math.isclose(float(p_sdf[0, 2]), 0.26, abs_tol=3e-3)
    assert math.isclose(float(p_sdf[1, 2]), 0.06, abs_tol=3e-3)


# ---------------------------------------------------------------------------
# 7. Zero Host Sync + CUDAGraph Bitwise Parity + RTX 5060 Throughput Benchmark
# ---------------------------------------------------------------------------
def test_zero_sync_cudagraph_parity_and_throughput() -> None:
    # (a) Zero host sync on both GpuNarrowphaseEngine and GpuRigidStackSolver
    box = BoxShape((0.1, 0.1, 0.1))
    octa = make_octahedron_hull(0.1)
    eng = GpuNarrowphaseEngine([box, octa])
    ia = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
    ib = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
    pa = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32, device='cuda')
    pb = torch.tensor([[0.0, 0.0, 0.19], [0.0, 0.0, 0.15]], dtype=torch.float32, device='cuda')
    qa = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device='cuda')
    qb = qa.clone()
    # Warm up before strict sync check
    _ = eng.collide(ia, pa, qa, ib, pb, qb)
    _ = eng.distance(ia, pa, qa, ib, pb, qb)

    bodies = [
        RigidBodyCollider(BoxShape((0.1, 0.1, 0.1)), mass=1.0, friction=0.8, position=(0.0, 0.0, 0.1 + 0.2 * i))
        for i in range(5)
    ]
    sol_eager = GpuRigidStackSolver(bodies, num_envs=256, dt=0.005)
    sol_graph = GpuRigidStackSolver(bodies, num_envs=256, dt=0.005)
    sol_eager.step(2)
    sol_graph.step(2)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode('error')
    try:
        _ = eng.collide(ia, pa, qa, ib, pb, qb)
        _ = eng.distance(ia, pa, qa, ib, pb, qb)
        sol_eager.step(5)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()

    # (b) CUDAGraph bitwise parity against eager stepping
    sol_eager.reset()
    sol_graph.reset()
    sol_eager.step(5)
    sol_graph.step(5)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sol_graph.step(10)
    for _ in range(5):
        g.replay()
    sol_eager.step(50)
    torch.cuda.synchronize()

    assert torch.equal(sol_eager.pos, sol_graph.pos), 'CUDAGraph pos diverged from eager'
    assert torch.equal(sol_eager.quat, sol_graph.quat), 'CUDAGraph quat diverged from eager'
    assert torch.equal(sol_eager.linvel, sol_graph.linvel), 'CUDAGraph linvel diverged from eager'
    assert torch.equal(sol_eager.angvel, sol_graph.angvel), 'CUDAGraph angvel diverged from eager'

    # (c) Brief live RTX 5060 throughput benchmark (B=1024 and B=4096, 5-box stacks)
    for B in (1024, 4096):
        bench_sol = GpuRigidStackSolver(bodies, num_envs=B, dt=0.005)
        bench_sol.step(5)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            bench_sol.step(10)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):  # 200 steps total
            cg.replay()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        rate = B * 200 / elapsed
        print(f'\n[RTX 5060 bench] B={B} 5-box stack (CUDAGraph): {rate/1e6:.3f}M env-steps/s ({elapsed*1000/200:.3f} ms/step)')
        assert rate > 2.0e5
        assert torch.all(torch.isfinite(bench_sol.pos))
