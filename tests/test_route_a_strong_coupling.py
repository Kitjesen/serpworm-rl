"""Phase A1 Verification Suite: True Strong Implicit Rigid-Soft Coupling & 6x6 Operational-Space Compliance."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flexgraph.collision.shapes import BoxShape
from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.engine import RigidObjectSpec, WorldBuilder, is_unified_engine_available
from flexgraph.engine.rigid_soft_coupled import BondedAttachmentSpec, RigidSoftUnifiedWorld
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.math3d import quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + Unified NVRTC engine required for Route A strong coupling tests',
)


def _free_obj_total_ang_mom(
    world,
    obj_idx: int,
    I_loc: torch.Tensor,
    soft: SoftTetGpuSolver,
) -> torch.Tensor:
    """Compute total angular momentum about origin [B, 3] = r x (m v) + (R I R^T) w + soft L."""
    px = world.obj_x[:, obj_idx, 0:3].to(dtype=torch.float64)
    pq = world.obj_x[:, obj_idx, 3:7].to(dtype=torch.float64)
    v = world.obj_v[:, obj_idx, 0:3].to(dtype=torch.float64)
    w = world.obj_v[:, obj_idx, 3:6].to(dtype=torch.float64)
    m = world._obj_free_mass_f64[obj_idx]
    R = quat_to_mat(pq)
    Iw = torch.matmul(torch.matmul(R, I_loc.unsqueeze(0)), R.transpose(-1, -2))
    L_rig = torch.linalg.cross(px, m * v, dim=-1) + torch.matmul(Iw, w.unsqueeze(-1)).squeeze(-1)
    return L_rig + soft.angular_momentum().to(dtype=torch.float64)


# ---------------------------------------------------------------------------
# 1. Extreme Mass Ratios (5x and 10x) in Zero-G with Zero Wrench Clipping
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('mass_ratio', [5.0, 10.0])
def test_extreme_mass_ratio_5x_10x_no_clip_momentum_conservation(mass_ratio: float) -> None:
    """Strong implicit coupling preserves exact FP64 momentum & stability at m_soft/m_rigid = 5x, 10x."""
    zero_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    m_rigid = 0.05
    half = (0.025, 0.025, 0.025)
    hx, hy, hz = half
    # Box uniform solid inertia
    ixx = (m_rigid / 12.0) * ((2 * hy) ** 2 + (2 * hz) ** 2)
    iyy = (m_rigid / 12.0) * ((2 * hx) ** 2 + (2 * hz) ** 2)
    izz = (m_rigid / 12.0) * ((2 * hx) ** 2 + (2 * hy) ** 2)

    # Soft pad is adjacent to rigid box (+X side), mass = mass_ratio * m_rigid
    size = (0.12, 0.06, 0.06)
    vol = size[0] * size[1] * size[2]
    m_soft = mass_ratio * m_rigid
    rho_soft = m_soft / vol

    verts, tets = make_tet_box(3, 2, 2, size=size, center=(0.085, 0.0, 0.40))
    world = (
        WorldBuilder()
        .set_gravity((0.0, 0.0, 0.0))
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape(half),
                mass=m_rigid,
                inertia=np.diag([ixx, iyy, izz]),
                pose=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0),
                linear_velocity=(0.5, -0.25, 0.15),
                angular_velocity=(3.0, -2.0, 4.0),
                fixed=False,
                name='shuttle_box',
            )
        )
        .set_sdf_world(zero_sdf)
        .build(batch=1, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float64)
    )
    soft = SoftTetGpuSolver(
        verts,
        tets,
        zero_sdf,
        batch=1,
        dt=0.002,
        substeps=6,
        youngs_modulus=6.0e4,
        poisson_ratio=0.35,
        density=rho_soft,
        rayleigh_alpha=0.0,
        kelvin_beta=0.0015,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        enable_self_collision=False,
        gravity=(0.0, 0.0, 0.0),
        device='cuda',
        dtype=torch.float64,
    )

    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=True,
        coupling_iters=4,
        max_wrench_force=0.0,
        max_wrench_torque=0.0,
    )
    left_ids = torch.nonzero(verts[:, 0] <= (0.025 + 1e-4), as_tuple=False).reshape(-1)
    assert int(left_ids.numel()) == 9
    s_idx = coupled.attach_soft_body(
        soft,
        BondedAttachmentSpec(vertex_ids=left_ids, body='shuttle_box', kind='object', compliance=0.0),
    )

    I_loc = torch.diag(torch.tensor([ixx, iyy, izz], device='cuda', dtype=torch.float64))
    p0 = coupled.total_linear_momentum().clone()
    L0 = _free_obj_total_ang_mom(world, 0, I_loc, soft).clone()

    coupled.step(steps=200)
    assert coupled.check_finite()

    min_det = float(soft.min_det_f().amin().item())
    max_att = float(coupled.attachment_tracking_error(s_idx).amax().item())
    p1 = coupled.total_linear_momentum()
    L1 = _free_obj_total_ang_mom(world, 0, I_loc, soft)

    lin_rel = float((torch.linalg.vector_norm(p1 - p0, dim=-1) / torch.linalg.vector_norm(p0, dim=-1)).max().item())
    ang_rel = float((torch.linalg.vector_norm(L1 - L0, dim=-1) / torch.linalg.vector_norm(L0, dim=-1)).max().item())
    print(
        f'[A1 MassRatio={mass_ratio:.0f}x] min_det_f={min_det:.4f}, attach_err={max_att*1e3:.4f}mm, '
        f'lin_rel={lin_rel:.3e}, ang_rel={ang_rel:.3e}'
    )

    assert min_det > 0.5
    assert max_att < 1e-3
    assert lin_rel < 1e-10
    assert ang_rel < 1e-10


# ---------------------------------------------------------------------------
# 2. Heavy Soft Tail (10x) on Light Articulated Revolute Link (Zero Clipping)
# ---------------------------------------------------------------------------
def test_heavy_soft_tail_on_light_articulated_link_10x_no_clip() -> None:
    """Light 50g actuated hinge swinging a 500g soft block (10x ratio) remains rock-solid without clipping."""
    empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, -9.81))
    graph = RigidFlexGraph(
        name='light_paddle_arm',
        bodies=[
            RigidBodySpec(
                name='mount',
                mass_kg=5.0,
                inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
                fixed=True,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='paddle',
                mass_kg=0.05,
                inertia_diag=(6e-5, 6e-5, 1.2e-4),
                rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='yaw_joint',
                body_a=0,
                body_b=1,
                joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 0.0, 1.0),
                actuator_idx=0,
                kp=12.0,
                kd=0.3,
                tau_max=15.0,
                omega_max=30.0,
                limits=(-1.5, 1.5),
            )
        ],
        actuators=[
            ActuatorMeta(
                name='yaw_joint', act_type='joint', segment_norm=0.0, side=0.0,
                min_cmd=-1.5, max_cmd=1.5, body_id=1,
            )
        ],
        gravity=(0.0, 0.0, -9.81),
    )

    B = 2
    world = (
        WorldBuilder()
        .add_robot(graph)
        .set_sdf_world(empty_sdf)
        .build(batch=B, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float32)
    )

    # 10x heavier soft tail (0.50 kg vs 0.05 kg paddle) under gravity + oscillatory hinge torque
    size = (0.14, 0.04, 0.05)
    vol = size[0] * size[1] * size[2]
    rho = 0.50 / vol
    verts, tets = make_tet_box(4, 2, 2, size=size, center=(0.07, 0.0, 0.50))
    soft = SoftTetGpuSolver(
        verts,
        tets,
        empty_sdf,
        batch=B,
        dt=0.002,
        substeps=8,
        youngs_modulus=5.0e4,
        poisson_ratio=0.35,
        density=rho,
        rayleigh_alpha=0.5,
        kelvin_beta=0.002,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        enable_self_collision=False,
        device='cuda',
        dtype=torch.float32,
    )

    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=True,
        coupling_iters=4,
        max_wrench_force=0.0,
        max_wrench_torque=0.0,
    )
    root_ids = torch.nonzero(verts[:, 0] <= 1e-4, as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft,
        BondedAttachmentSpec(vertex_ids=root_ids, body='paddle', compliance=0.0),
    )

    max_err = 0.0
    min_det = 1.0
    tgt = torch.zeros((B, 1), device='cuda', dtype=torch.float32)
    for step in range(200):
        t_s = (step + 1) * 0.002
        tgt[:, 0] = 0.55 * math.sin(2.0 * math.pi * 3.0 * t_s)
        coupled.step(targets=tgt, steps=1)
        assert coupled.check_finite(), f'Diverged at step {step}'
        max_err = max(max_err, float(coupled.attachment_tracking_error(s_idx).amax().item()))
        min_det = min(min_det, float(soft.min_det_f().amin().item()))

    jpos = float(world.joint_pos[:, 0].abs().max().item())
    print(f'[A1 Articulated 10x] max_attach_err={max_err*1e3:.4f}mm, min_det_f={min_det:.4f}, max_q={jpos:.3f}rad')
    assert max_err < 0.0015
    assert min_det > 0.40
    assert jpos > 0.1


# ---------------------------------------------------------------------------
# 3. Closed-Loop Dual-Arm Stretching & Translating a Stiff Silicone Beam
# ---------------------------------------------------------------------------
def test_closed_loop_dual_arm_tensioning_soft_beam() -> None:
    """Two opposing 2-DoF prismatic shuttles stretch a stiff E=2e5 Pa beam 20% and lift it in Z cleanly."""
    empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    graph = RigidFlexGraph(
        name='dual_arm_gantry',
        bodies=[
            RigidBodySpec(
                name='gantry_base',
                mass_kg=10.0,
                inertia_diag=(0.1, 0.1, 0.1),
                rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
                fixed=True,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='left_z',
                mass_kg=0.20,
                inertia_diag=(5e-4, 5e-4, 5e-4),
                rest_pose_7d=(0.0, -0.08, 0.30, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='left_ee',
                mass_kg=0.15,
                inertia_diag=(3e-4, 3e-4, 3e-4),
                rest_pose_7d=(0.0, -0.08, 0.30, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='right_z',
                mass_kg=0.20,
                inertia_diag=(5e-4, 5e-4, 5e-4),
                rest_pose_7d=(0.0, 0.08, 0.30, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='right_ee',
                mass_kg=0.15,
                inertia_diag=(3e-4, 3e-4, 3e-4),
                rest_pose_7d=(0.0, 0.08, 0.30, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='lz_pris', body_a=0, body_b=1, joint_type='prismatic',
                anchor_a=(0.0, -0.08, -0.20), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 0.0, 1.0),
                actuator_idx=0, kp=1200.0, kd=40.0, tau_max=100.0, omega_max=5.0, limits=(-0.2, 0.2),
            ),
            JointEdgeSpec(
                name='ly_pris', body_a=1, body_b=2, joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=1, kp=1200.0, kd=40.0, tau_max=100.0, omega_max=5.0, limits=(-0.2, 0.2),
            ),
            JointEdgeSpec(
                name='rz_pris', body_a=0, body_b=3, joint_type='prismatic',
                anchor_a=(0.0, 0.08, -0.20), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 0.0, 1.0),
                actuator_idx=2, kp=1200.0, kd=40.0, tau_max=100.0, omega_max=5.0, limits=(-0.2, 0.2),
            ),
            JointEdgeSpec(
                name='ry_pris', body_a=3, body_b=4, joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=3, kp=1200.0, kd=40.0, tau_max=100.0, omega_max=5.0, limits=(-0.2, 0.2),
            ),
        ],
        actuators=[
            ActuatorMeta(name='lz_pris', act_type='joint', segment_norm=0.0, side=-1.0, min_cmd=-0.2, max_cmd=0.2, body_id=1),
            ActuatorMeta(name='ly_pris', act_type='joint', segment_norm=0.0, side=-1.0, min_cmd=-0.2, max_cmd=0.2, body_id=2),
            ActuatorMeta(name='rz_pris', act_type='joint', segment_norm=0.0, side=1.0, min_cmd=-0.2, max_cmd=0.2, body_id=3),
            ActuatorMeta(name='ry_pris', act_type='joint', segment_norm=0.0, side=1.0, min_cmd=-0.2, max_cmd=0.2, body_id=4),
        ],
        gravity=(0.0, 0.0, 0.0),
    )

    world = (
        WorldBuilder()
        .add_robot(graph)
        .set_sdf_world(empty_sdf)
        .build(batch=2, dt=0.002, pgs_iters=16, device='cuda', dtype=torch.float32)
    )
    verts, tets = make_tet_box(2, 6, 2, size=(0.04, 0.16, 0.04), center=(0.0, 0.0, 0.30))
    soft = SoftTetGpuSolver(
        verts,
        tets,
        empty_sdf,
        batch=2,
        dt=0.002,
        substeps=8,
        youngs_modulus=2.0e5,
        poisson_ratio=0.35,
        density=1150.0,
        rayleigh_alpha=1.0,
        kelvin_beta=0.002,
        integrator='xpbd',
        xpbd_iters=8,
        xpbd_omega=0.5,
        enable_self_collision=False,
        gravity=(0.0, 0.0, 0.0),
        device='cuda',
        dtype=torch.float32,
    )

    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=True,
        coupling_iters=4,
        max_wrench_force=0.0,
        max_wrench_torque=0.0,
    )
    left_ids = torch.nonzero(verts[:, 1] <= (-0.08 + 1e-4), as_tuple=False).reshape(-1)
    right_ids = torch.nonzero(verts[:, 1] >= (0.08 - 1e-4), as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft,
        [
            BondedAttachmentSpec(vertex_ids=left_ids, body='left_ee', compliance=0.0),
            BondedAttachmentSpec(vertex_ids=right_ids, body='right_ee', compliance=0.0),
        ],
    )

    # Ramp stretch to +/-1.6 cm (20% total Y strain) + +3.0 cm Z lateral lift
    tgt = torch.zeros((2, 4), device='cuda', dtype=torch.float32)
    max_err = 0.0
    min_det = 1.0
    for step in range(180):
        alpha = min(1.0, (step + 1) / 90.0)
        tgt[:, 0] = 0.030 * alpha
        tgt[:, 1] = -0.016 * alpha
        tgt[:, 2] = 0.030 * alpha
        tgt[:, 3] = +0.016 * alpha
        coupled.step(targets=tgt, steps=1)
        assert coupled.check_finite()
        max_err = max(max_err, float(coupled.attachment_tracking_error(s_idx).amax().item()))
        min_det = min(min_det, float(soft.min_det_f().amin().item()))

    l_id = world.body_index('left_ee')
    r_id = world.body_index('right_ee')
    f_l = coupled.last_attachment_wrench[0, l_id, :3]
    f_r = coupled.last_attachment_wrench[0, r_id, :3]
    sym_rel = float((torch.linalg.vector_norm(f_l + f_r) / torch.linalg.vector_norm(f_l).clamp_min(1e-6)).item())
    print(
        f'[A1 Dual-Arm Closed-Loop] F_L={f_l.tolist()}, F_R={f_r.tolist()}, '
        f'sym_err={sym_rel:.4f}, attach_err={max_err*1e3:.4f}mm, min_det_f={min_det:.4f}'
    )

    assert float(f_l[1].item()) > 5.0 and float(f_r[1].item()) < -5.0
    assert sym_rel < 0.05
    assert max_err < 0.0015
    assert min_det > 0.6


# ---------------------------------------------------------------------------
# 4. Articulated 6x6 Operational-Space Compliance Verification
# ---------------------------------------------------------------------------
def test_articulated_6x6_effective_compliance_prismatic_vs_free() -> None:
    """Verify exact 6x6 compliance matrix on free rotated OBB and fixed-base prismatic slider."""
    empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    m_pris, kp_p, kd_p = 0.25, 400.0, 10.0
    graph = RigidFlexGraph(
        name='pris_slider',
        bodies=[
            RigidBodySpec(
                name='rail', mass_kg=5.0, inertia_diag=(0.1, 0.1, 0.1),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='carriage', mass_kg=m_pris, inertia_diag=(1e-3, 1e-3, 1e-3),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='slide_y', body_a=0, body_b=1, joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=0, kp=kp_p, kd=kd_p, tau_max=100.0, omega_max=10.0,
            )
        ],
        actuators=[
            ActuatorMeta(name='slide_y', act_type='joint', segment_norm=0.0, side=0.0, min_cmd=-1.0, max_cmd=1.0, body_id=1)
        ],
    )

    m_free = 0.5
    I_free = np.diag([0.01, 0.02, 0.03])
    th = math.pi / 4.0
    q45 = (0.0, 0.0, math.sin(0.5 * th), math.cos(0.5 * th))
    world = (
        WorldBuilder()
        .add_robot(graph)
        .add_rigid_object(
            RigidObjectSpec(
                shape=BoxShape((0.1, 0.1, 0.1)), mass=m_free, inertia=I_free,
                pose=(1.0, 0.0, 0.5, *q45), fixed=False, name='rot_box',
            )
        )
        .set_sdf_world(empty_sdf)
        .build(batch=2, dt=0.002, device='cuda', dtype=torch.float64)
    )

    coupled = RigidSoftUnifiedWorld(world, strong_coupling=True)
    dt_c = 0.002
    arm_p = float(world.scene.armature[0])
    w6 = torch.empty((2, coupled._n_all, 6, 6), device='cuda', dtype=torch.float64)
    coupled._compliance_eval.eval_into(dt_c, w6)

    cid = coupled.resolve_body_id('carriage')
    Wc = w6[0, cid].cpu().numpy()
    expected_yy = 1.0 / (m_pris + arm_p + dt_c * kd_p + (dt_c ** 2) * kp_p)
    assert abs(Wc[1, 1] - expected_yy) < 1e-10
    # Zero compliance off-rail (X, Z) and all rotational axes
    Wc_off = Wc.copy()
    Wc_off[1, 1] = 0.0
    assert float(np.max(np.abs(Wc_off))) < 1e-10

    bid = coupled.resolve_body_id('rot_box')
    Wb = w6[0, bid].cpu().numpy()
    assert float(np.max(np.abs(Wb[:3, :3] - (1.0 / m_free) * np.eye(3)))) < 1e-10
    assert float(np.max(np.abs(Wb[:3, 3:]))) < 1e-10
    R45 = np.array([
        [math.cos(th), -math.sin(th), 0.0],
        [math.sin(th), math.cos(th), 0.0],
        [0.0, 0.0, 1.0],
    ])
    expected_Iinv_w = R45 @ np.linalg.inv(I_free) @ R45.T
    assert float(np.max(np.abs(Wb[3:, 3:] - expected_Iinv_w))) < 1e-9
