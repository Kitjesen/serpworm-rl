"""Wave 14 + 12B + 15A verification suite for FeatherstoneGpuSolver high-fidelity ground contact."""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.featherstone import (
    CapsuleColliderSpec,
    FeatherstoneGpuSolver,
    FeatherstoneRefSolver,
    build_go2_rigid_quadruped_graph,
    is_featherstone_gpu_available,
)
from flexgraph.graph import (
    ActuatorMeta,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
)
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not is_featherstone_gpu_available(),
    reason='CUDA + bundled NVRTC GPU runtime required',
)


def _make_sphere_graph(
    *,
    radius: float = 0.05,
    mass: float = 1.0,
    mu: float = 0.5,
    restitution: float = 0.0,
    z0: float = 0.05,
) -> RigidFlexGraph:
    inertia = 0.4 * mass * radius * radius
    bodies = [
        RigidBodySpec(
            name='sphere',
            mass_kg=mass,
            inertia_diag=(inertia, inertia, inertia),
            rest_pose_7d=(0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=radius,
            com_local=(0.0, 0.0, 0.0),
        )
    ]
    cols = [
        CapsuleColliderSpec(
            body_id=0,
            p_a=(0.0, 0.0, 0.0),
            p_b=(0.0, 0.0, 0.0),
            radius_m=radius,
            mu=mu,
            restitution=restitution,
            is_foot=True,
            name='sphere_col',
        )
    ]
    return RigidFlexGraph(
        name='single_sphere',
        bodies=bodies,
        beams=[],
        joints=[],
        tendons=[],
        contact_sites=[],
        actuators=[],
        metadata={'capsule_colliders': cols},
    )


def _make_puck_graph(*, mass: float = 2.0, radius: float = 0.04, mu: float = 1.0, z0: float = 0.04) -> RigidFlexGraph:
    """High-inertia non-rolling single-contact puck with clean world/body +X/+Y alignment."""
    bodies = [
        RigidBodySpec(
            name='puck',
            mass_kg=mass,
            inertia_diag=(20.0, 20.0, 20.0),
            rest_pose_7d=(0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=radius,
            com_local=(0.0, 0.0, 0.0),
        )
    ]
    cols = [
        CapsuleColliderSpec(
            body_id=0,
            p_a=(0.0, 0.0, 0.0),
            p_b=(0.0, 0.0, 0.0),
            radius_m=radius,
            mu=mu,
            restitution=0.0,
            is_foot=True,
            name='puck_pad',
        )
    ]
    return RigidFlexGraph(
        name='high_inertia_puck',
        bodies=bodies,
        beams=[],
        joints=[],
        tendons=[],
        contact_sites=[],
        actuators=[],
        metadata={'capsule_colliders': cols},
    )


def _make_sled_graph(
    *,
    mass: float = 2.0,
    radius: float = 0.04,
    half_span: float = 0.12,
    mu: float = 1.0,
    z0: float = 0.04,
) -> RigidFlexGraph:
    bodies = [
        RigidBodySpec(
            name='sled',
            mass_kg=mass,
            inertia_diag=(0.08, 0.08, 0.08),
            rest_pose_7d=(0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=radius,
            com_local=(0.0, 0.0, 0.0),
        )
    ]
    cols = [
        CapsuleColliderSpec(
            body_id=0,
            p_a=(sx * half_span, sy * half_span, 0.0),
            p_b=(sx * half_span, sy * half_span, 0.0),
            radius_m=radius,
            mu=mu,
            restitution=0.0,
            is_foot=(idx == 0),
            name=f'sled_pad_{idx}',
        )
        for idx, (sx, sy) in enumerate(((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)))
    ]
    return RigidFlexGraph(
        name='four_pad_sled',
        bodies=bodies,
        beams=[],
        joints=[],
        tendons=[],
        contact_sites=[],
        actuators=[],
        metadata={'capsule_colliders': cols},
    )


def _make_heavy_trunk_ski_quadruped(
    *,
    trunk_mass: float = 100.0,
    foot_mass: float = 1.0,
    kp: float = 60000.0,
    kd: float = 1500.0,
    limit: float = 0.01,
) -> RigidFlexGraph:
    """100:1 heavy-trunk / light-ski-foot quadruped with 8 coupled ground contacts."""
    z_trunk = 0.32
    bodies = [
        RigidBodySpec(
            name='trunk',
            mass_kg=trunk_mass,
            inertia_diag=(4.0, 6.0, 6.0),
            rest_pose_7d=(0.0, 0.0, z_trunk, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.05,
            com_local=(0.0, 0.0, 0.0),
        )
    ]
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    cols: list[CapsuleColliderSpec] = []
    leg_offsets = (('fl', 0.20, 0.14), ('fr', 0.20, -0.14), ('rl', -0.20, 0.14), ('rr', -0.20, -0.14))
    r_foot = 0.025
    for idx, (tag, lx, ly) in enumerate(leg_offsets):
        b_id = idx + 1
        bodies.append(
            RigidBodySpec(
                name=f'{tag}_ski',
                mass_kg=foot_mass,
                inertia_diag=(0.005, 0.01, 0.01),
                rest_pose_7d=(lx, ly, z_trunk, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=r_foot,
                com_local=(0.0, 0.0, -0.25),
            )
        )
        actuators.append(
            ActuatorMeta(
                name=f'{tag}_z_pris',
                act_type='joint',
                segment_norm=0.5,
                side=1.0 if ly > 0.0 else -1.0,
                min_cmd=-0.05,
                max_cmd=0.05,
                anchor_local=(lx, ly, 0.0),
                axis_local=(0.0, 0.0, 1.0),
                body_id=0,
                dof_role='prismatic',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=f'{tag}_z_pris',
                body_a=0,
                body_b=b_id,
                joint_type='prismatic',
                anchor_a=(lx, ly, 0.0),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 0.0, 1.0),
                actuator_idx=idx,
                kp=kp,
                kd=kd,
                tau_max=10000.0,
                omega_max=20.0,
                limits=(-limit, limit),
                implicit_coupling=True,
            )
        )
        cols.append(
            CapsuleColliderSpec(
                body_id=b_id,
                p_a=(-0.08, 0.0, -0.295),
                p_b=(-0.08, 0.0, -0.295),
                radius_m=r_foot,
                mu=0.9,
                restitution=0.0,
                is_foot=True,
                name=f'{tag}_toe',
            )
        )
        cols.append(
            CapsuleColliderSpec(
                body_id=b_id,
                p_a=(0.08, 0.0, -0.295),
                p_b=(0.08, 0.0, -0.295),
                radius_m=r_foot,
                mu=0.9,
                restitution=0.0,
                is_foot=False,
                name=f'{tag}_heel',
            )
        )
    return RigidFlexGraph(
        name='heavy_trunk_ski_100to1',
        bodies=bodies,
        beams=[],
        joints=joints,
        tendons=[],
        contact_sites=[],
        actuators=actuators,
        metadata={'capsule_colliders': cols},
    )


def _make_balanced_capsule_bar_graph(*, radius: float = 0.04, z0: float = 0.25) -> RigidFlexGraph:
    """Bar whose COM at x=0 lies at u=0.3125 of its [-0.25, +0.55] capsule (between 0.25 and 0.50)."""
    bodies = [
        RigidBodySpec(
            name='capsule_bar',
            mass_kg=2.0,
            inertia_diag=(0.02, 0.12, 0.12),
            rest_pose_7d=(0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=radius,
            com_local=(0.0, 0.0, 0.0),
        )
    ]
    cols = [
        CapsuleColliderSpec(
            body_id=0,
            p_a=(-0.25, 0.0, 0.0),
            p_b=(0.55, 0.0, 0.0),
            radius_m=radius,
            mu=0.8,
            restitution=0.0,
            is_foot=True,
            name='asymmetric_capsule',
        )
    ]
    return RigidFlexGraph(
        name='balanced_capsule_bar',
        bodies=bodies,
        beams=[],
        joints=[],
        tendons=[],
        contact_sites=[],
        actuators=[],
        metadata={'capsule_colliders': cols},
    )


# ---------------------------------------------------------------------------
# 1. MuJoCo solref / solimp parity (< 0.5 mm) & per-material compliance/bounce
# ---------------------------------------------------------------------------
def test_wave14_solref_solimp_vs_mujoco_and_mat_props() -> None:
    mujoco = pytest.importorskip('mujoco')
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    graph = _make_sphere_graph(radius=0.05, mass=1.0, mu=0.5, z0=0.05)

    for sr in ((0.005, 1.0), (0.06, 1.0)):
        solver = FeatherstoneGpuSolver(
            graph,
            world,
            batch=2,
            dt=0.002,
            dtype=torch.float32,
            pgs_iters=24,
            solref=sr,
            solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
        )
        solver.step(steps=300)
        torch.cuda.synchronize()
        assert int(solver.failed_mask.sum().item()) == 0
        fg_pen = 0.05 - float(solver.q[0, 2].item())
        solver.close()

        xml = (
            '<mujoco><option timestep="0.002" gravity="0 0 -9.81"/><worldbody>'
            f'<geom type="plane" size="5 5 0.1" solref="{sr[0]} {sr[1]}" solimp="0.9 0.95 0.001 0.5 2"/>'
            f'<body pos="0 0 0.05"><freejoint/><geom type="sphere" size="0.05" mass="1" '
            f'solref="{sr[0]} {sr[1]}" solimp="0.9 0.95 0.001 0.5 2"/></body>'
            '</worldbody></mujoco>'
        )
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, 300)
        mj_pen = 0.05 - float(data.qpos[2])

        err = abs(fg_pen - mj_pen)
        assert err < 5e-4, f'solref={sr}: fg_pen={fg_pen:.6f} vs mj_pen={mj_pen:.6f} (err={err:.6f})'

    mat_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0, mat_id=0),
            BoxObstacleSDF(center=(2.0, 0.0, 0.0), half_extents=(0.8, 0.8, 0.05), mat_id=1),
        ]
    )
    drop_graph = _make_sphere_graph(radius=0.05, mass=1.0, mu=0.5, restitution=0.0, z0=0.05)

    # A. Per-material solref compliance (mat 0 stiff vs mat 1 soft solref_tc=0.08)
    s_soft = FeatherstoneGpuSolver(
        drop_graph,
        mat_world,
        batch=2,
        dt=0.002,
        dtype=torch.float32,
        pgs_iters=20,
        mat_props=[(1.0, 1.0, 1.0, 0.005, 1.0, 0.0), (1.0, 1.0, 1.0, 0.08, 1.0, 0.0)],
    )
    s_soft.q[0, 0], s_soft.q[0, 2] = -1.0, 0.05
    s_soft.q[1, 0], s_soft.q[1, 2] = 2.0, 0.10
    s_soft.sync_fk()
    s_soft.step(steps=250)
    torch.cuda.synchronize()
    pen_stiff = 0.05 - float(s_soft.q[0, 2].item())
    pen_soft = 0.10 - float(s_soft.q[1, 2].item())
    assert pen_soft > pen_stiff + 0.002, f'Expected soft mat sinkage > stiff: {pen_soft:.5f} vs {pen_stiff:.5f}'
    s_soft.close()

    # B. Per-material restitution (mat 0 inelastic vs mat 1 elastic restitution=0.82)
    s_rest = FeatherstoneGpuSolver(
        drop_graph,
        mat_world,
        batch=2,
        dt=0.002,
        dtype=torch.float32,
        pgs_iters=20,
        mat_props=[(1.0, 1.0, 1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0, 0.0, 0.82)],
    )
    s_rest.q[0, 0], s_rest.q[0, 2] = -1.0, 0.25
    s_rest.q[1, 0], s_rest.q[1, 2] = 2.0, 0.30
    s_rest.sync_fk()
    peak_vz_0, peak_vz_1 = -1e9, -1e9
    for _ in range(180):
        s_rest.step(steps=1)
        vz = s_rest.v[:, 0, 2]
        peak_vz_0 = max(peak_vz_0, float(vz[0].item()))
        peak_vz_1 = max(peak_vz_1, float(vz[1].item()))
    assert peak_vz_1 > peak_vz_0 + 1.2, f'Expected elastic rebound on mat 1: vz1={peak_vz_1:.3f}, vz0={peak_vz_0:.3f}'
    s_rest.close()


# ---------------------------------------------------------------------------
# 2. Noslip inclined ramp creep reduction & Coupled Elliptic Cone
# ---------------------------------------------------------------------------
def test_wave14_noslip_ramp_and_coupled_elliptic_cone() -> None:
    theta = math.radians(15.0)
    ramp = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=math.tan(theta))])
    half = -0.5 * theta
    q_tilt = torch.tensor([0.0, math.sin(half), 0.0, math.cos(half)], dtype=torch.float32)

    sled = _make_sled_graph(mass=2.0, radius=0.04, half_span=0.12, mu=1.0, z0=0.04 / math.cos(theta))
    drifts: dict[int, float] = {}
    for nsl in (0, 10):
        s = FeatherstoneGpuSolver(
            sled,
            ramp,
            batch=2,
            dt=0.005,
            dtype=torch.float32,
            pgs_iters=4,
            cfm=0.5,
            noslip_iters=nsl,
        )
        s.q[:, 0] = 0.0
        s.q[:, 2] = 0.04 / math.cos(theta)
        s.q[:, 3:7] = q_tilt[None]
        s.sync_fk()
        p0 = s.x[0, 0, :3].cpu().clone()
        s.step(steps=200)
        torch.cuda.synchronize()
        assert int(s.failed_mask.sum().item()) == 0
        p1 = s.x[0, 0, :3].cpu()
        drifts[nsl] = float(torch.linalg.norm(p1 - p0).item())
        s.close()

    assert drifts[10] < 1e-4, f'Noslip sled drifted on 15 deg ramp: {drifts[10]:.6f} m'
    assert drifts[10] < 0.2 * drifts[0], f'Expected noslip << no-noslip creep: {drifts[10]:.6f} vs {drifts[0]:.6f}'

    # Coupled elliptic cone (condim=4): sliding + spinning share single ellipsoid budget
    flat = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    sphere = _make_sphere_graph(radius=0.05, mass=1.5, mu=0.6, z0=0.05)
    wz_end: dict[bool, float] = {}
    for ell in (False, True):
        s = FeatherstoneGpuSolver(
            sphere,
            flat,
            batch=2,
            dt=0.002,
            dtype=torch.float32,
            pgs_iters=16,
            condim=4,
            torsional_mu=0.35,
            coupled_elliptic_cone=ell,
        )
        s.step(steps=20)
        s.qd[:, 3] = 4.0
        s.qd[:, 2] = 12.0
        s.sync_fk()
        s.step(steps=25)
        torch.cuda.synchronize()
        assert int(s.failed_mask.sum().item()) == 0
        assert torch.isfinite(s.q).all() and torch.isfinite(s.qd).all()
        wz_end[ell] = abs(float(s.v[0, 0, 5].item()))
        s.close()

    assert wz_end[True] > wz_end[False] + 2.0, f'Expected coupled elliptic spin coupling: {wz_end}'


# ---------------------------------------------------------------------------
# 3. Per-material anisotropic directional scales (mu_fwd=0.1, mu_rev=0.9)
# ---------------------------------------------------------------------------
def test_wave14_mat_props_directional_anisotropy() -> None:
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    mass = 2.0
    puck = _make_puck_graph(mass=mass, radius=0.04, mu=1.0, z0=0.04)
    mat_props = [(0.1, 0.9, 0.5, 0.0, 0.0, 0.0)]

    solver = FeatherstoneGpuSolver(
        puck,
        world,
        batch=4,
        dt=0.002,
        dtype=torch.float32,
        pgs_iters=16,
        noslip_iters=4,
        mat_props=mat_props,
    )
    solver.step(steps=30)
    # Env 0: +X body fwd, Env 1: -X body rev, Env 2: +Y lateral, Env 3: rotated 90 deg yaw (+X body -> +Y world)
    q_yaw90 = torch.tensor([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)], dtype=torch.float32)
    solver.q[3, 3:7] = q_yaw90
    solver.qd[:] = 0.0
    solver.qd[0, 3] = 2.0
    solver.qd[1, 3] = -2.0
    solver.qd[2, 4] = 2.0
    solver.qd[3, 3] = 2.0
    solver.sync_fk()

    solver.step(steps=2)
    torch.cuda.synchronize()
    assert int(solver.failed_mask.sum().item()) == 0

    forces = solver.body_contact_forces[:, 0, :].cpu()
    mg = mass * 9.81
    f_fwd = abs(float(forces[0, 0].item()))
    f_rev = abs(float(forces[1, 0].item()))
    f_lat = abs(float(forces[2, 1].item()))
    f_rot_fwd = abs(float(forces[3, 1].item()))

    assert abs(f_fwd - 0.1 * mg) < 0.02 * mg, f'Expected fwd force ~ 0.1*mg ({0.1 * mg:.3f}), got {f_fwd:.3f}'
    assert abs(f_rev - 0.9 * mg) < 0.02 * mg, f'Expected rev force ~ 0.9*mg ({0.9 * mg:.3f}), got {f_rev:.3f}'
    assert abs(f_lat - 0.5 * mg) < 0.02 * mg, f'Expected lat force ~ 0.5*mg ({0.5 * mg:.3f}), got {f_lat:.3f}'
    assert abs(f_rot_fwd - 0.1 * mg) < 0.02 * mg, f'Rotated +X body should get mu_fwd: got {f_rot_fwd:.3f}'
    assert f_rev / max(f_fwd, 1e-6) >= 8.0, f'Expected F_rev / F_fwd >= 8.0x (>= 4x req), got {f_rev / f_fwd:.2f}x'
    solver.close()


# ---------------------------------------------------------------------------
# 4. Newton (Delassus active-set Cholesky) & TGS vs PGS on 100:1 mass ratio
# ---------------------------------------------------------------------------
def test_wave14_newton_and_tgs_beat_pgs_100to1_mass_ratio() -> None:
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    # A. Freefall 5 cm drop: TGS position-coupled substeps drastically slash impact sinkage & chatter vs PGS
    rig_drop = _make_heavy_trunk_ski_quadruped(trunk_mass=100.0, foot_mass=1.0, kp=60000.0, kd=1500.0, limit=0.01)
    drop_metrics: dict[str, tuple[float, float]] = {}
    for mode in ('pgs', 'tgs'):
        s = FeatherstoneGpuSolver(
            rig_drop, world, batch=2, dt=0.005, dtype=torch.float32, pgs_iters=6, contact_solver=mode, tgs_substeps=4
        )
        s.q[:, 2] = 0.37
        s.sync_fk()
        max_pen = 0.0
        max_vz_tail = 0.0
        for step_idx in range(100):
            s.step(steps=1)
            fmin = min(float(s.x[0, b, 2].item()) - 0.32 for b in range(1, 5))
            max_pen = max(max_pen, -fmin)
            if step_idx >= 70:
                max_vz_tail = max(max_vz_tail, abs(float(s.v[0, 0, 2].item())))
        torch.cuda.synchronize()
        assert int(s.failed_mask.sum().item()) == 0
        drop_metrics[mode] = (max_pen, max_vz_tail)
        s.close()

    assert drop_metrics['tgs'][0] < 0.4 * drop_metrics['pgs'][0], f'TGS sinkage should crush PGS: {drop_metrics}'
    assert drop_metrics['tgs'][1] <= drop_metrics['pgs'][1], f'TGS chatter should beat PGS: {drop_metrics}'

    # B. Loaded 8-contact ski impact: Newton coupled Delassus Cholesky beats PGS at pgs_iters=6
    rig_load = _make_heavy_trunk_ski_quadruped(trunk_mass=100.0, foot_mass=1.0, kp=25000.0, kd=500.0, limit=0.02)
    load_sink: dict[str, float] = {}
    for mode in ('pgs', 'newton'):
        s = FeatherstoneGpuSolver(
            rig_load, world, batch=2, dt=0.005, dtype=torch.float32, pgs_iters=6, contact_solver=mode
        )
        s.qd[:, 5] = -0.8
        s.sync_fk()
        max_pen = 0.0
        for _ in range(60):
            s.step(steps=1)
            fmin = min(float(s.x[0, b, 2].item()) - 0.32 for b in range(1, 5))
            max_pen = max(max_pen, -fmin)
        torch.cuda.synchronize()
        assert int(s.failed_mask.sum().item()) == 0
        load_sink[mode] = max_pen
        s.close()

    assert load_sink['newton'] < 0.75 * load_sink['pgs'], f'Newton sinkage should beat PGS: {load_sink}'


# ---------------------------------------------------------------------------
# 5. Golden-section capsule-SDF ridge contact & exact ancestor-sparse J parity
# ---------------------------------------------------------------------------
def test_wave14_golden_section_ridge_and_ancestor_sparse_parity() -> None:
    # A. Narrow ridge at x=0 (half_x=0.02 -> [-0.02, +0.02], top z=0.20) under capsule COM (u=0.3125)
    # Missed by coarse capsule points {-0.25, -0.05, +0.15, +0.35, +0.55}, captured cleanly by golden-section!
    ridge_world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(),
            BoxObstacleSDF(center=(0.0, 0.0, 0.10), half_extents=(0.02, 0.50, 0.10), mat_id=1),
        ]
    )
    bar = _make_balanced_capsule_bar_graph(radius=0.04, z0=0.25)

    z_end: dict[int, float] = {}
    for g_iters in (0, 4):
        s = FeatherstoneGpuSolver(
            bar,
            ridge_world,
            batch=2,
            dt=0.002,
            dtype=torch.float32,
            pgs_iters=16,
            capsule_golden_iters=g_iters,
        )
        s.step(steps=60)
        torch.cuda.synchronize()
        assert int(s.failed_mask.sum().item()) == 0
        z_end[g_iters] = float(s.q[0, 2].item())
        s.close()

    assert abs(z_end[4] - 0.24) < 0.003, f'Golden-section missed balanced ridge apex: z={z_end[4]:.5f}'
    assert z_end[4] > z_end[0] + 0.03, f'Expected golden=4 >> golden=0 on sharp ridge: {z_end}'

    # B. Exact FP64 ancestor-sparse J parity against FeatherstoneRefSolver on Go2 + stairs
    go2 = build_go2_rigid_quadruped_graph()
    stairs = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(),
            BoxObstacleSDF(center=(0.18, 0.0, 0.03), half_extents=(0.24, 0.60, 0.03), mat_id=1),
        ]
    )
    ref = FeatherstoneRefSolver(go2, stairs, dt=0.002, pgs_iters=8, condim=4, torsional_mu=0.3)
    gpu = FeatherstoneGpuSolver(
        go2, stairs, batch=2, dt=0.002, dtype=torch.float64, pgs_iters=8, condim=4, torsional_mu=0.3,
        capsule_golden_iters=0,
    )
    ref.q[0] = 0.04
    ref.q[2] += 0.03
    gpu.q[:, 0] = 0.04
    gpu.q[:, 2] += 0.03
    gpu.sync_fk()
    tgt = gpu.act_default.cpu().clone()
    for _ in range(12):
        ref.step(tgt, steps=1)
    gpu.step(tgt, steps=12)
    torch.cuda.synchronize()
    assert not bool(gpu.failed_mask.any().item())
    assert (gpu.q[0].cpu() - ref.q).abs().max().item() < 1e-11
    assert (gpu.qd[0].cpu() - ref.qd).abs().max().item() < 1e-10
    assert (gpu.foot_contact_forces[0].cpu() - ref.foot_contact_forces).abs().max().item() < 1e-9
    gpu.close()


# ---------------------------------------------------------------------------
# 6. Warm-start (incl. reset/reset_envs zeroing) & validation
# ---------------------------------------------------------------------------
def test_wave14_warm_start_and_validation() -> None:
    go2 = build_go2_rigid_quadruped_graph()
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    with pytest.raises(ValueError):
        FeatherstoneGpuSolver(go2, world, batch=1, contact_solver='invalid')
    with pytest.raises(ValueError):
        FeatherstoneGpuSolver(go2, world, batch=1, solref=(0.02,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FeatherstoneGpuSolver(go2, world, batch=1, solimp=(0.9, 0.95))  # type: ignore[arg-type]

    s_cold = FeatherstoneGpuSolver(go2, world, batch=2, dt=0.005, pgs_iters=3, warm_start_factor=0.0)
    s_warm = FeatherstoneGpuSolver(
        go2, world, batch=4, dt=0.005, pgs_iters=3, warm_start_factor=0.8, use_cuda_graph=True
    )
    s_cold.step(steps=60)
    s_warm.step(steps=60)
    torch.cuda.synchronize()
    assert (s_warm._warm_key != 0).any(), 'Expected populated warm-start contact keys'

    z_cold = float(s_cold.q[0, 2].item())
    z_warm = float(s_warm.q[0, 2].item())
    vz_cold = abs(float(s_cold.v[0, 0, 2].item()))
    vz_warm = abs(float(s_warm.v[0, 0, 2].item()))
    assert z_warm >= z_cold - 1e-4 or vz_warm <= vz_cold + 1e-4

    mask = torch.tensor([True, False, False, False], device='cuda', dtype=torch.bool)
    s_warm.reset_envs(mask)
    torch.cuda.synchronize()
    assert int((s_warm._warm_key[:, 0] != 0).sum().item()) == 0
    assert float(s_warm._warm_lam[:, 0].abs().max().item()) == 0.0
    assert int((s_warm._warm_key[:, 1] != 0).sum().item()) > 0

    s_warm.reset()
    torch.cuda.synchronize()
    assert int((s_warm._warm_key != 0).sum().item()) == 0
    assert float(s_warm._warm_lam.abs().max().item()) == 0.0
    s_cold.close()
    s_warm.close()


# ---------------------------------------------------------------------------
# 7. fast_math (--use_fast_math + module-key isolation) & CUDAGraph parity
# ---------------------------------------------------------------------------
def test_wave14_fast_math_and_cuda_graph() -> None:
    go2 = build_go2_rigid_quadruped_graph()
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    s_exact = FeatherstoneGpuSolver(go2, world, batch=4, dt=0.005, dtype=torch.float32, fast_math=False)
    s_fm = FeatherstoneGpuSolver(
        go2, world, batch=4, dt=0.005, dtype=torch.float32, fast_math=True, use_cuda_graph=True
    )
    assert s_fm.topology_hash != s_exact.topology_hash
    assert s_fm._mod is not s_exact._mod
    s_exact.step(steps=40)
    s_fm.step(steps=40)
    torch.cuda.synchronize()
    assert int(s_fm.failed_mask.sum().item()) == 0
    assert float((s_fm.q[:, :3] - s_exact.q[:, :3]).abs().max().item()) < 5e-4
    s_exact.close()
    s_fm.close()
