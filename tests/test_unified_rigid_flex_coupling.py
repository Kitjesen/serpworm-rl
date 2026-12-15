"""Unified NVRTC GPU Coupling Tests: 2x2 PGS, Static-Friction Split Impulse, Tendon+Capstan, Beam Contact & Attachments.

Covers:
  1. C1 10-Box 5 s stack stability benchmark verifying < 2 mm XY drift & top Z accuracy.
  2. Cantilever / bridged flexible beam interior node contact against both SDF ground & GpuTriangleBVH mesh.
  3. Dynamic free rigid box dropped onto an articulated-pier flexible beam (exact two-way action-reaction).
  4. Multi-beam C2 smooth interior node self-contact.
  5. Multi-waypoint tendon + Capstan friction routing in UnifiedGpuWorld (+ CUDAGraph & selective reset_envs).
  6. Continuum `has_rigid_attachments` forwarding of `body_q` and world-frame `body_inv_inertia`.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flexgraph.collision.shapes import BoxShape
from flexgraph.engine import UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.graph import (
    ActuatorMeta,
    BeamEdgeSpec,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
    TendonEdgeSpec,
)
from flexgraph.math3d import quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import GpuTriangleBVH

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + Unified NVRTC engine required',
)


def _make_box_mesh(center: tuple[float, float, float], half: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
            [0, 1, 5], [0, 5, 4],
            [3, 7, 6], [3, 6, 2],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _quat_tilt_rad(q_xyzw: torch.Tensor) -> torch.Tensor:
    qx, qy = q_xyzw[..., 0], q_xyzw[..., 1]
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    return torch.acos(r22.clamp(-1.0, 1.0))


def _make_cantilever_beam_graph(
    *,
    z_root: float,
    length_m: float = 0.50,
    n_elem: int = 5,
    r_node: float = 0.02,
    youngs_modulus_pa: float = 1.0e8,
    enable_node_contact: bool = True,
) -> RigidFlexGraph:
    base = RigidBodySpec(
        name='base',
        mass_kg=1.0,
        inertia_diag=(0.01, 0.01, 0.01),
        rest_pose_7d=(0.0, 0.0, z_root, 0.0, 0.0, 0.0, 1.0),
        fixed=True,
        collision_radius_m=0.005,
    )
    dx = length_m / n_elem
    nodes = [(i * dx, 0.0, z_root, 0.0, 0.0, 0.0, 1.0) for i in range(n_elem + 1)]
    beam = BeamEdgeSpec(
        name='cantilever',
        body_a=0,
        body_b=-1,
        clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        n_elem=n_elem,
        node_poses_7d=nodes,
        element_lengths_m=[dx] * n_elem,
        section_type='rect',
        width_m=0.03,
        thickness_m=0.004,
        youngs_modulus_pa=youngs_modulus_pa,
        density_kg_m3=2000.0,
        rayleigh_alpha=0.5,
        rayleigh_beta=0.005,
        enable_node_contact=enable_node_contact,
        contact_node_radius_m=r_node,
    )
    return RigidFlexGraph(name='cantilever_robot', bodies=[base], beams=[beam], joints=[])


def test_c1_ten_box_stack_xy_drift_crushed() -> None:
    """C1 benchmark: exact 2x2 tangent PGS + split-impulse friction lock holds 10-box XY drift < 2 mm."""
    n_boxes = 10
    hx, hy, hz = 0.15, 0.15, 0.10
    z_top_expected = (2 * n_boxes - 1) * hz

    wb = WorldBuilder().set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
    for i in range(n_boxes):
        wb.add_rigid_object(
            BoxShape((hx, hy, hz)),
            mass=1.0,
            pose=(0.0, 0.0, (2 * i + 1) * hz),
            mu=0.8,
            restitution=0.0,
            name=f'box_{i}',
        )
    w = wb.build(
        batch=4,
        dt=0.005,
        max_contacts=96,
        pgs_iters=40,
        warm_start_factor=0.95,
        split_impulse=True,
        split_impulse_iters=16,
        env_mu=0.8,
    )
    w.step(steps=1000)
    torch.cuda.synchronize()
    assert w.check_finite()

    pos = w.obj_x[0, :, :3].cpu()
    max_xy_drift_mm = float(torch.linalg.norm(pos[:, :2], dim=-1).max().item()) * 1000.0
    top_z_err_mm = abs(float(pos[n_boxes - 1, 2].item()) - z_top_expected) * 1000.0
    max_tilt_deg = math.degrees(float(_quat_tilt_rad(w.obj_x[0, :, 3:7]).max().item()))

    assert max_xy_drift_mm < 2.0, f'10-box XY drift too large: {max_xy_drift_mm:.3f} mm'
    assert top_z_err_mm < 2.0, f'10-box top Z error too large: {top_z_err_mm:.3f} mm'
    assert max_tilt_deg < 1.0, f'10-box tilt too large: {max_tilt_deg:.3f} deg'


def test_cantilever_beam_interior_node_sdf_and_bvh_contact() -> None:
    """Flexible beam interior nodes collide cleanly with both SDF ground and GpuTriangleBVH mesh."""
    r_node = 0.02
    g_sdf = _make_cantilever_beam_graph(z_root=0.06, r_node=r_node, enable_node_contact=True)

    w_on = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_robot(g_sdf, use_box_colliders=False)
        .build(
            batch=2,
            dt=0.005,
            enable_beam_contact=True,
            beam_contact_k=2500.0,
            beam_contact_c=30.0,
            beam_contact_mu=0.5,
        )
    )
    w_off = (
        WorldBuilder()
        .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
        .add_robot(g_sdf, use_box_colliders=False)
        .build(batch=2, dt=0.005, enable_beam_contact=False)
    )
    w_on.step(steps=200)
    w_off.step(steps=200)
    torch.cuda.synchronize()
    assert w_on.check_finite() and w_off.check_finite()

    min_z_on = float(w_on.beam_x[0, :, 2].min().item())
    min_z_off = float(w_off.beam_x[0, :, 2].min().item())
    assert min_z_on >= 0.010, f'Beam interior nodes penetrated SDF floor: min_z={min_z_on:.4f}'
    assert min_z_off < 0.0, f'Expected uncontacted cantilever tip to droop below z=0, got {min_z_off:.4f}'

    # GpuTriangleBVH plate contact (no SDF world)
    verts, faces = _make_box_mesh(center=(0.35, 0.0, 0.01), half=(0.30, 0.25, 0.02))
    bvh = GpuTriangleBVH(verts, faces, device='cuda')
    w_bvh = (
        WorldBuilder()
        .set_triangle_bvh(bvh, mu=0.6)
        .add_robot(g_sdf, use_box_colliders=False)
        .build(
            batch=1,
            dt=0.005,
            enable_beam_contact=True,
            beam_contact_k=2500.0,
            beam_contact_c=30.0,
            beam_contact_mu=0.5,
        )
    )
    w_bvh_off = (
        WorldBuilder()
        .set_triangle_bvh(bvh, mu=0.6)
        .add_robot(g_sdf, use_box_colliders=False)
        .build(batch=1, dt=0.005, enable_beam_contact=False)
    )
    w_bvh.step(steps=200)
    w_bvh_off.step(steps=200)
    torch.cuda.synchronize()
    assert w_bvh.check_finite() and w_bvh_off.check_finite()

    # BVH top surface is at z = 0.03; with r_node = 0.02 node centers remain >= 0.038 m
    min_z_bvh = float(w_bvh.beam_x[0, :, 2].min().item())
    min_z_bvh_off = float(w_bvh_off.beam_x[0, :, 2].min().item())
    assert min_z_bvh >= 0.038, f'Beam nodes penetrated BVH top face z=0.03: min_z={min_z_bvh:.4f}'
    assert min_z_bvh_off < 0.01, f'Expected uncontacted beam tip to drop below BVH top face, got {min_z_bvh_off:.4f}'


def test_dynamic_box_on_bridged_beam_two_way_coupling() -> None:
    """Dynamic box dropped onto a flexible bridge beam stops cleanly and transmits two-way reaction."""
    z_bridge = 0.30
    left = RigidBodySpec(
        name='left_pier',
        mass_kg=5.0,
        inertia_diag=(0.1, 0.1, 0.1),
        rest_pose_7d=(-0.25, 0.0, z_bridge, 0.0, 0.0, 0.0, 1.0),
        fixed=True,
        collision_radius_m=0.005,
    )
    right = RigidBodySpec(
        name='right_stage',
        mass_kg=0.2,
        inertia_diag=(0.01, 0.01, 0.01),
        rest_pose_7d=(0.25, 0.0, z_bridge, 0.0, 0.0, 0.0, 1.0),
        fixed=False,
        collision_radius_m=0.005,
    )
    j_right = JointEdgeSpec(
        name='right_z',
        body_a=0,
        body_b=1,
        joint_type='prismatic',
        anchor_a=(0.50, 0.0, 0.0),
        anchor_b=(0.0, 0.0, 0.0),
        axis_local=(0.0, 0.0, 1.0),
        actuator_idx=0,
        kp=200.0,
        kd=12.0,
        tau_max=50.0,
        omega_max=20.0,
        limits=(-0.15, 0.15),
    )
    act = ActuatorMeta(
        name='right_z_spring',
        act_type='joint',
        segment_norm=1.0,
        side=0.0,
        min_cmd=-0.15,
        max_cmd=0.15,
        body_id=1,
    )
    n_elem = 8
    xs = np.linspace(-0.25, 0.25, n_elem + 1)
    nodes = [(float(xv), 0.0, z_bridge, 0.0, 0.0, 0.0, 1.0) for xv in xs]
    dx = 0.50 / n_elem
    beam = BeamEdgeSpec(
        name='bridge',
        body_a=0,
        body_b=1,
        clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        n_elem=n_elem,
        node_poses_7d=nodes,
        element_lengths_m=[dx] * n_elem,
        section_type='rect',
        width_m=0.05,
        thickness_m=0.004,
        youngs_modulus_pa=5.0e9,
        density_kg_m3=1200.0,
        rayleigh_alpha=0.5,
        rayleigh_beta=0.005,
        enable_node_contact=True,
        contact_node_radius_m=0.02,
    )
    graph = RigidFlexGraph(
        name='bridge_rig',
        bodies=[left, right],
        beams=[beam],
        joints=[j_right],
        actuators=[act],
    )

    def _run(*, with_box: bool) -> UnifiedGpuWorld:
        wb = (
            WorldBuilder()
            .set_sdf_world(ComposableSDFWorld(primitives=[HeightFieldSDF()]))
            .add_robot(graph, use_box_colliders=False)
        )
        if with_box:
            wb.add_rigid_object(
                BoxShape((0.08, 0.08, 0.04)),
                mass=0.4,
                pose=(0.0, 0.0, z_bridge + 0.09),
                mu=0.6,
                restitution=0.0,
                name='payload',
            )
        w = wb.build(
            batch=2,
            dt=0.005,
            enable_beam_contact=True,
            beam_contact_k=4000.0,
            beam_contact_c=25.0,
            beam_contact_mu=0.6,
        )
        w.step(targets=[0.0], steps=300)
        torch.cuda.synchronize()
        return w

    w_loaded = _run(with_box=True)
    w_empty = _run(with_box=False)
    assert w_loaded.check_finite() and w_empty.check_finite()

    box_z = float(w_loaded.obj_x[0, 0, 2].item())
    mid_node_idx = n_elem // 2 - 1  # interior node 3 (near midspan x=0)
    mid_z_loaded = float(w_loaded.beam_x[0, mid_node_idx, 2].item())
    mid_z_empty = float(w_empty.beam_x[0, mid_node_idx, 2].item())
    q_loaded = float(w_loaded.q[0, 0].item())
    q_empty = float(w_empty.q[0, 0].item())

    assert box_z > 0.28 and box_z < 0.37, f'Box did not rest on bridge beam: box_z={box_z:.4f}'
    assert mid_z_loaded < mid_z_empty - 0.0005, (
        f'Expected beam midspan deflection under box load: loaded={mid_z_loaded:.5f}, empty={mid_z_empty:.5f}'
    )
    assert q_loaded < q_empty - 0.002, (
        f'Expected two-way downward reaction onto articulated support: q_loaded={q_loaded:.5f}, q_empty={q_empty:.5f}'
    )


def test_beam_c2_self_contact_two_beams() -> None:
    """Two stacked beams repel via smooth C2 interior node self-contact without clipping."""
    def _stacked_beams_graph() -> RigidFlexGraph:
        r0 = RigidBodySpec(
            name='base_low', mass_kg=1.0, inertia_diag=(0.01, 0.01, 0.01),
            rest_pose_7d=(0.0, 0.0, 1.00, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.005,
        )
        r1 = RigidBodySpec(
            name='base_up', mass_kg=1.0, inertia_diag=(0.01, 0.01, 0.01),
            rest_pose_7d=(0.0, 0.0, 1.045, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.005,
        )
        dx = 0.08
        n_elem = 5
        nodes_low = [(i * dx, 0.0, 1.00, 0.0, 0.0, 0.0, 1.0) for i in range(n_elem + 1)]
        nodes_up = [(i * dx, 0.0, 1.045, 0.0, 0.0, 0.0, 1.0) for i in range(n_elem + 1)]
        b_low = BeamEdgeSpec(
            name='beam_low', body_a=0, body_b=-1,
            clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            n_elem=n_elem, node_poses_7d=nodes_low, element_lengths_m=[dx] * n_elem,
            section_type='rect', width_m=0.03, thickness_m=0.006, youngs_modulus_pa=5.0e9,
            density_kg_m3=1500.0, rayleigh_alpha=0.5, rayleigh_beta=0.005,
            enable_node_contact=False, contact_node_radius_m=0.015, enable_self_contact=True,
        )
        b_up = BeamEdgeSpec(
            name='beam_up', body_a=1, body_b=-1,
            clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            n_elem=n_elem, node_poses_7d=nodes_up, element_lengths_m=[dx] * n_elem,
            section_type='rect', width_m=0.03, thickness_m=0.0025, youngs_modulus_pa=2.0e7,
            density_kg_m3=4000.0, rayleigh_alpha=2.0, rayleigh_beta=0.005,
            enable_node_contact=False, contact_node_radius_m=0.015, enable_self_contact=True,
        )
        return RigidFlexGraph(name='dual_beams', bodies=[r0, r1], beams=[b_low, b_up], joints=[])

    g = _stacked_beams_graph()
    w_sc = (
        WorldBuilder().set_gravity((0.0, 0.0, -9.81)).add_robot(g, use_box_colliders=False)
        .build(batch=1, dt=0.004, enable_beam_contact=False, enable_beam_self_contact=True, beam_contact_k=4000.0)
    )
    w_no = (
        WorldBuilder().set_gravity((0.0, 0.0, -9.81)).add_robot(g, use_box_colliders=False)
        .build(batch=1, dt=0.004, enable_beam_contact=False, enable_beam_self_contact=False)
    )
    w_sc.step(steps=150)
    w_no.step(steps=150)
    torch.cuda.synchronize()
    assert w_sc.check_finite() and w_no.check_finite()

    tip_up_sc = float(w_sc.beam_x[0, 9, 2].item())
    tip_low_sc = float(w_sc.beam_x[0, 4, 2].item())
    tip_up_no = float(w_no.beam_x[0, 9, 2].item())
    assert tip_up_sc - tip_low_sc > 0.020, f'Self-contact did not keep beams separated: dz={tip_up_sc - tip_low_sc:.4f}'
    assert tip_up_sc > tip_up_no + 0.015, f'Self-contact failed to support upper beam: sc={tip_up_sc:.4f} vs off={tip_up_no:.4f}'


def test_multi_waypoint_tendon_capstan_friction_unified_world() -> None:
    """Multi-waypoint tendon + Capstan friction curls 2-DoF arm and attenuates distal tension."""
    def _make_tendon_arm(capstan_mu: float) -> RigidFlexGraph:
        b0 = RigidBodySpec(
            name='base', mass_kg=2.0, inertia_diag=(0.05, 0.05, 0.05),
            rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.005,
        )
        b1 = RigidBodySpec(
            name='link1', mass_kg=0.25, inertia_diag=(0.005, 0.005, 0.005),
            rest_pose_7d=(0.10, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False,
            com_local=(0.05, 0.0, 0.0), collision_radius_m=0.005,
        )
        b2 = RigidBodySpec(
            name='link2', mass_kg=0.20, inertia_diag=(0.004, 0.004, 0.004),
            rest_pose_7d=(0.20, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False,
            com_local=(0.06, 0.0, 0.0), collision_radius_m=0.005,
        )
        j1 = JointEdgeSpec(
            name='j1', body_a=0, body_b=1, joint_type='revolute',
            anchor_a=(0.10, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
            actuator_idx=-1, kp=0.0, kd=0.08, limits=(-1.2, 1.2),
        )
        j2 = JointEdgeSpec(
            name='j2', body_a=1, body_b=2, joint_type='revolute',
            anchor_a=(0.10, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
            actuator_idx=-1, kp=0.0, kd=0.08, limits=(-1.2, 1.2),
        )
        # Non-collinear V-routing around link1 gives nonzero wrap angle theta even near rest pose
        wp0 = (0, (0.02, 0.0, 0.02))
        wp1 = (1, (0.0, 0.0, 0.04))
        wp2 = (2, (0.08, 0.0, 0.02))
        seg0 = math.hypot(0.08, 0.02)
        seg1 = math.hypot(0.18, -0.02)
        tdn = TendonEdgeSpec(
            name='cable',
            waypoints=[wp0, wp1, wp2],
            actuator_idx=0,
            drive_mode='linear',
            rest_length_m=seg0 + seg1,
            slack_m=0.0,
            stiffness_n_m=2000.0,
            damping_ns_m=4.0,
            capstan_mu_theta=capstan_mu,
            speed_limit_rad_s=0.25,
            torque_limit_nm=10.0,
            angle_limits=(-0.2, 0.2),
        )
        act = ActuatorMeta(
            name='cable',
            act_type='tendon',
            segment_norm=0.0,
            side=0.0,
            min_cmd=-0.2,
            max_cmd=0.2,
            body_id=0,
        )
        return RigidFlexGraph(
            name='tendon_arm',
            bodies=[b0, b1, b2],
            beams=[],
            joints=[j1, j2],
            tendons=[tdn],
            actuators=[act],
        )

    w0 = (
        WorldBuilder().set_gravity((0.0, 0.0, -9.81)).add_robot(_make_tendon_arm(0.0), use_box_colliders=False)
        .build(batch=2, dt=0.005, use_cuda_graph=True)
    )
    w_mu = (
        WorldBuilder().set_gravity((0.0, 0.0, -9.81)).add_robot(_make_tendon_arm(0.8), use_box_colliders=False)
        .build(batch=2, dt=0.005, use_cuda_graph=False)
    )
    assert w0.n_tendons == 1 and w0.tendon_index('cable') == 0

    for _ in range(5):
        w0.step(targets=[0.05], steps=1)
        w_mu.step(tendon_targets=[0.05], steps=1)
    torch.cuda.synchronize()
    t0_pull = float(w0.ten_tensions[0, 0].item())
    t_mu_pull = float(w_mu.ten_tensions[0, 0].item())

    for _ in range(35):
        w0.step(targets=[0.05], steps=1)
        w_mu.step(tendon_targets=[0.05], steps=1)
    torch.cuda.synchronize()
    assert w0.check_finite() and w_mu.check_finite()

    sv0 = float(w0.ten_state[0, 0].item())
    t0 = float(w0.ten_tensions[0, 0].item())
    curl_j2_0 = -float(w0.q[0, 1].item())
    curl_j2_mu = -float(w_mu.q[0, 1].item())

    assert sv0 > 0.035, f'Tendon servo failed to advance: sv={sv0:.4f}'
    assert t0_pull > 0.5 and t0 > 0.5, f'Expected positive tendon tension, got pull={t0_pull:.4f}, end={t0:.4f}'
    assert t_mu_pull < t0_pull * 0.96, (
        f'Capstan friction should attenuate active pull tension: mu={t_mu_pull:.4f} vs mu0={t0_pull:.4f}'
    )
    assert curl_j2_0 > 0.05, f'Tendon failed to curl distal link against gravity: -q2={curl_j2_0:.4f}'
    assert curl_j2_mu < curl_j2_0 * 0.95, f'Capstan friction should reduce distal curl: {curl_j2_mu:.4f} vs {curl_j2_0:.4f}'

    # Verify selective reset_envs resets env 0 cleanly while preserving env 1
    w0.reset_envs([True, False])
    torch.cuda.synchronize()
    assert abs(float(w0.ten_state[0, 0].item())) < 1e-6
    assert abs(float(w0.ten_tensions[0, 0].item())) < 1e-6
    assert float(w0.ten_state[1, 0].item()) > 0.035


class _MockAttachmentSolver:
    has_rigid_attachments = True

    def __init__(self, batch: int, device: torch.device, dtype: torch.dtype) -> None:
        self.batch = batch
        self.device = device
        self.dtype = dtype
        self.last_body_q: torch.Tensor | None = None
        self.last_body_inv_inertia: torch.Tensor | None = None

    def reset(self) -> None:
        self.last_body_q = None
        self.last_body_inv_inertia = None

    def step(
        self,
        *,
        dt: float,
        substeps: int,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        body_radii: torch.Tensor,
        body_mass: torch.Tensor,
        capsules: object,
        body_mu: float,
        body_restitution: float,
        body_k: float | None,
        body_c: float | None,
        body_q: torch.Tensor | None = None,
        body_inv_inertia: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.last_body_q = body_q.detach().clone() if body_q is not None else None
        self.last_body_inv_inertia = body_inv_inertia.detach().clone() if body_inv_inertia is not None else None
        return torch.zeros((self.batch, body_x.shape[1], 6), device=body_x.device, dtype=body_x.dtype)


def test_continuum_rigid_attachment_contract_forwarding() -> None:
    """World forwards exact world-frame body_q [B, N, 4] and body_inv_inertia [B, N, 3, 3] to solvers."""
    dev = torch.device('cuda')
    mock_sol = _MockAttachmentSolver(batch=2, device=dev, dtype=torch.float32)
    q45 = (0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0))  # 90 deg about +Y
    inertia_loc = np.diag([2.0, 4.0, 8.0])

    w = (
        WorldBuilder()
        .add_rigid_object(
            BoxShape((0.2, 0.1, 0.05)),
            mass=1.0,
            pose=(0.0, 0.0, 0.5, *q45),
            inertia=inertia_loc,
        )
        .add_continuum(mock_sol)
        .build(batch=2, dt=0.005, dtype=torch.float32)
    )
    w.step(steps=1)
    torch.cuda.synchronize()

    assert mock_sol.last_body_q is not None
    assert mock_sol.last_body_inv_inertia is not None
    assert tuple(mock_sol.last_body_q.shape) == (2, 1, 4)
    assert tuple(mock_sol.last_body_inv_inertia.shape) == (2, 1, 3, 3)

    q_actual = w.obj_x[:, :1, 3:7]
    R = quat_to_mat(q_actual[0, 0])
    expected_inv_I = R @ torch.diag(torch.tensor([0.5, 0.25, 0.125], device=dev)) @ R.T
    assert torch.allclose(mock_sol.last_body_inv_inertia[0, 0], expected_inv_I, atol=1e-5)
