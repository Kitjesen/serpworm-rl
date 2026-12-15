"""Phase-5 Track 1 Verification Suite: Unified GPU Multi-Body, Mesh-Collision, Constraints,
2nd-Order Actuators & Multi-Physics Engine (`flexgraph.engine`).

Tests live on NVIDIA CUDA + bundled NVRTC (`sm_120`, zero `nvcc`):
  1. Go2 on pure `GpuTriangleBVH` triangle-mesh stairs (zero SDF) + free rigid box momentum kick.
  2. Franka Panda `<mimic>` parallel gripper grasping & lifting a free dynamic rigid cube off a table.
  3. Four-bar closed-loop quadruped + 2nd-order `BrushlessActuatorModel` + capsule-capsule self-collision.
  4. Unified two-way multi-physics coupler: SPH fluid buoyancy & momentum conservation + MLS-MPM soil
     (articulated robot + free rigid objects) + hybrid flexible-spine robot.
  5. Zero host sync (`set_sync_debug_mode('error')`), `CUDAGraph` bitwise parity (`0.0`),
     selective `reset_envs`, per-env NaN isolation (`0.0`), and live RTX 5060 `B=1024`/`4096` throughput.
"""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph.actuators.electro_mech import ActuatorElectroMechCfg
from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.collision.shapes import BoxShape, CapsuleShape, SphereShape
from flexgraph.continuum.fluid_sph_gpu import (
    SphFluidGpuSolver,
    make_fluid_block,
    make_fluid_tank_world,
)
from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver, make_granular_bed
from flexgraph.engine import (
    RigidObjectSpec,
    RobotEntrySpec,
    UnifiedGpuWorld,
    UnifiedWorldState,
    WorldBuilder,
    is_unified_engine_available,
)
from flexgraph.graph import (
    ActuatorMeta,
    ContactSiteSpec,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
    build_quadruped_flex_spine_graph,
)
from flexgraph.math3d import quat_rotate
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.sensors.bvh import GpuTriangleBVH, make_stairs_mesh

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + NVRTC required for UnifiedGpuWorld tests',
)


# ---------------------------------------------------------------------------
# Helper: 3-Link Folding Arm for A/B Capsule-Capsule Self-Collision Proof
# ---------------------------------------------------------------------------
def _make_folding_arm_graph() -> RigidFlexGraph:
    """Fixed base + 2 revolute links whose capsules collide when joint 2 folds to ~pi."""
    bodies = [
        RigidBodySpec(
            name='arm_base',
            mass_kg=5.0,
            inertia_diag=(0.02, 0.02, 0.02),
            rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.06,
        ),
        RigidBodySpec(
            name='arm_link1',
            mass_kg=1.0,
            inertia_diag=(0.01, 0.01, 0.005),
            rest_pose_7d=(0.15, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
            collision_radius_m=0.045,
        ),
        RigidBodySpec(
            name='arm_link2',
            mass_kg=0.8,
            inertia_diag=(0.008, 0.008, 0.004),
            rest_pose_7d=(0.30, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0),
            collision_radius_m=0.055,
        ),
    ]
    joints = [
        JointEdgeSpec(
            name='j1',
            body_a=0,
            body_b=1,
            joint_type='revolute',
            anchor_a=(0.0, 0.0, 0.0),
            anchor_b=(-0.15, 0.0, 0.0),
            axis_local=(0.0, 1.0, 0.0),
            actuator_idx=0,
            kp=120.0,
            kd=8.0,
            tau_max=60.0,
            omega_max=20.0,
            limits=(-3.14, 3.14),
        ),
        JointEdgeSpec(
            name='j2',
            body_a=1,
            body_b=2,
            joint_type='revolute',
            anchor_a=(0.15, 0.0, 0.0),
            anchor_b=(-0.15, 0.0, 0.0),
            axis_local=(0.0, 1.0, 0.0),
            actuator_idx=1,
            kp=120.0,
            kd=8.0,
            tau_max=60.0,
            omega_max=20.0,
            limits=(-3.14, 3.14),
        ),
    ]
    actuators = [
        ActuatorMeta(name='j1', act_type='joint', segment_norm=0.0, side=0.0, min_cmd=-3.14, max_cmd=3.14, body_id=1),
        ActuatorMeta(name='j2', act_type='joint', segment_norm=1.0, side=0.0, min_cmd=-3.14, max_cmd=3.14, body_id=2),
    ]
    sites = [
        ContactSiteSpec(name='base_cap_a', owner_body=0, local_pos=(0.0, 0.0, -0.02), contact_mode='isotropic_pad', radius_m=0.06),
        ContactSiteSpec(name='base_cap_b', owner_body=0, local_pos=(0.0, 0.0, 0.02), contact_mode='isotropic_pad', radius_m=0.06),
        ContactSiteSpec(name='link1_cap', owner_body=1, local_pos=(0.0, 0.0, 0.0), contact_mode='isotropic_pad', radius_m=0.04),
        ContactSiteSpec(name='link2_tip', owner_body=2, local_pos=(0.14, 0.0, 0.0), contact_mode='isotropic_pad', radius_m=0.055),
    ]
    return RigidFlexGraph(name='folding_arm', bodies=bodies, beams=[], joints=joints, actuators=actuators, contact_sites=sites)


# ---------------------------------------------------------------------------
# Test 1: Go2 on Pure GpuTriangleBVH Stairs + Free Dynamic Rigid Box Kick
# ---------------------------------------------------------------------------
def test_1_go2_bvh_stairs_and_free_box_kick() -> None:
    """Go2 stands on pure GpuTriangleBVH stairs (< 2 mm pen, zero SDF) and kicks a free BoxShape."""
    verts, faces = make_stairs_mesh(
        num_steps=4,
        step_run=0.90,
        step_rise=0.08,
        width=1.8,
        start_x=-0.45,
        base_z=0.0,
    )
    bvh = GpuTriangleBVH(verts, faces, device='cuda')
    go2 = load_zoo_robot('unitree_go2')

    # Tread 0 occupies x in [-0.45, 0.45] at z = 0.08.
    # Place Go2 on Tread 0 (feet settle at z = 0.08), and a free dynamic 12cm cube right in front of FR foot.
    box_spec = RigidObjectSpec(
        shape=BoxShape((0.06, 0.06, 0.06)),
        mass=0.30,
        pose=(0.24, -0.14, 0.142, 0.0, 0.0, 0.0, 1.0),
        mu=0.25,
        restitution=0.15,
        name='kick_box',
    )
    world = (
        WorldBuilder()
        .add_robot(go2, root_pose=(-0.05, 0.0, 0.415))
        .add_rigid_object(box_spec)
        .set_triangle_bvh(bvh, mu=0.9)
        .build(batch=8, dt=0.002, pgs_iters=36, speculative_margin=0.005)
    )
    assert world.sdf_world is None, 'Pure BVH scene must have zero SDF fallback'

    # Phase A: Stand & settle cleanly on pure triangle-mesh stair tread
    world.step(steps=120)
    assert world.check_finite(), 'NaN/Inf detected while Go2 stands on BVH stairs'
    stand_pen = float(world.max_penetration.max().item())
    base_z = float(world.x[0, 0, 2].item())
    box_x0 = float(world.obj_x[0, 0, 0].item())
    box_z0 = float(world.obj_x[0, 0, 2].item())
    foot_fz_sum = float(world.foot_contact_forces[0, :, 2].sum().item())

    print(
        f'\n[Test 1 Stand] base_z={base_z:.4f}m, foot_Fz={foot_fz_sum:.1f}N, '
        f'box=({box_x0:.4f}, {box_z0:.4f}), max_pen={stand_pen*1e3:.4f}mm'
    )
    assert stand_pen < 0.002, f'Penetration on pure BVH stairs exceeded 2 mm: {stand_pen:.6f} m'
    assert 0.34 < base_z < 0.46, f'Go2 collapsed or flew off BVH tread: base_z={base_z}'
    assert foot_fz_sum > 80.0, f'Expected Go2 weight supported by pure BVH contacts, got Fz={foot_fz_sum}'
    assert abs(box_z0 - 0.14) < 0.005, f'Free box did not settle on BVH tread z=0.14: {box_z0}'

    # Phase B: Smoothly swing Go2's front-right leg forward to kick the free dynamic box on BVH stairs
    fr_thigh = world.joint_index('FR_thigh_joint')
    fr_calf = world.joint_index('FR_calf_joint')
    tgt = world.act_target.clone()
    peak_box_speed = 0.0
    max_kick_pen = 0.0
    for k in range(180):
        tgt_k = tgt.clone()
        if k < 40:
            a = (k + 1) / 40.0
            tgt_k[:, fr_thigh] = tgt[:, fr_thigh] + 0.30 * a
            tgt_k[:, fr_calf] = tgt[:, fr_calf] - 0.35 * a
        else:
            a = min(1.0, (k - 39) / 35.0)
            tgt_k[:, fr_thigh] = tgt[:, fr_thigh] + 0.30 * (1.0 - a) - 0.70 * a
            tgt_k[:, fr_calf] = tgt[:, fr_calf] - 0.35 * (1.0 - a) + 0.65 * a
        world.step(targets=tgt_k, steps=1)
        spd = float(torch.linalg.vector_norm(world.obj_v[0, 0, :3]).item())
        peak_box_speed = max(peak_box_speed, spd)
        max_kick_pen = max(max_kick_pen, float(world.max_penetration.max().item()))

    assert world.check_finite(), 'NaN/Inf detected during Go2 box kick on BVH stairs'
    box_x1 = float(world.obj_x[0, 0, 0].item())
    dx_box = box_x1 - box_x0
    peak_mom = 0.30 * peak_box_speed

    print(
        f'[Test 1 Kick ] box_x: {box_x0:.4f} -> {box_x1:.4f} (dx={dx_box:+.4f}m), '
        f'peak_box_v={peak_box_speed:.3f}m/s (p={peak_mom:.3f} kg*m/s), max_pen={max_kick_pen*1e3:.4f}mm'
    )
    assert peak_box_speed > 0.25, f'Expected real linear momentum transfer to box, peak_v={peak_box_speed:.4f}'
    assert abs(dx_box) > 0.05, f'Expected free box to be knocked away, dx={dx_box:.4f}'
    assert max_kick_pen < 0.002, f'Penetration exceeded 2 mm during kick: {max_kick_pen:.6f} m'


# ---------------------------------------------------------------------------
# Test 2: Franka Panda <mimic> Parallel Gripper Grasping & Lifting a Free Box
# ---------------------------------------------------------------------------
def test_2_franka_mimic_grasp_and_lift_free_box() -> None:
    """Franka Panda closes <mimic> jaws onto a free dynamic cube on a table and lifts it cleanly."""
    franka = load_zoo_robot('franka_panda')
    world = (
        WorldBuilder()
        .add_robot(franka)
        .add_rigid_object(
            BoxShape((0.25, 0.25, 0.02)),
            fixed=True,
            pose=(0.31, 0.0, 0.460),
            mu=0.8,
            name='table',
        )
        .add_rigid_object(
            BoxShape((0.018, 0.018, 0.018)),
            mass=0.15,
            pose=(0.3069, 0.0, 0.498),
            mu=1.2,
            name='grasp_cube',
        )
        .set_sdf_world(None)
        .build(batch=4, dt=0.002, pgs_iters=40, erp=0.25)
    )

    lf_idx = world.body_index('panda_leftfinger')
    rf_idx = world.body_index('panda_rightfinger')
    cube_idx = world.object_index('grasp_cube')
    pad_local = torch.tensor([0.0, 0.0, 0.0258], device=world.device, dtype=world.dtype)

    def ee_pad_center_z() -> float:
        p_l = world.x[0, lf_idx, :3] + quat_rotate(world.x[0, lf_idx, 3:7], pad_local)
        p_r = world.x[0, rf_idx, :3] + quat_rotate(world.x[0, rf_idx, 3:7], pad_local)
        return float(0.5 * (p_l[2] + p_r[2]))

    tgt = world.act_target.clone()
    z_cube_init = float(world.obj_x[0, cube_idx, 2].item())

    # Step 1: Close <mimic> jaws onto the 3.6 cm cube (target finger_joint1 = 0.012 < 0.018 half-width)
    tgt[:, 7] = 0.012
    world.step(targets=tgt, steps=100)
    assert world.check_finite(), 'NaN/Inf during gripper close'
    mimic_err_close = float(world.constraint_violation().max().item())
    assert mimic_err_close < 1e-4, f'Mimic error too large after close: {mimic_err_close}'

    # Step 2: Lift arm vertically while maintaining grasp force
    max_mimic_err = mimic_err_close
    for k in range(200):
        alpha = min(1.0, (k + 1) / 120.0)
        tgt_k = tgt.clone()
        tgt_k[:, 1] = -0.7854 - 0.35 * alpha
        tgt_k[:, 3] = -2.3562 + 0.35 * alpha
        world.step(targets=tgt_k, steps=1)
        max_mimic_err = max(max_mimic_err, float(world.constraint_violation().max().item()))

    # Hold lifted pose for 50 extra steps to verify zero slip
    world.step(targets=tgt_k, steps=50)
    assert world.check_finite(), 'NaN/Inf during vertical lift/hold'
    max_mimic_err = max(max_mimic_err, float(world.constraint_violation().max().item()))

    z_ee = ee_pad_center_z()
    z_cube_final = float(world.obj_x[0, cube_idx, 2].item())
    lift_m = z_cube_final - z_cube_init
    track_err = abs(z_cube_final - z_ee)

    print(
        f'\n[Test 2 Franka] z_cube: {z_cube_init:.4f} -> {z_cube_final:.4f} (lift=+{lift_m:.4f}m), '
        f'z_ee={z_ee:.4f}m, |z_box - z_ee|={track_err*1e3:.2f}mm, max_mimic_err={max_mimic_err:.2e} rad'
    )
    assert lift_m > 0.15, f'Cube was not lifted cleanly: lift={lift_m:.4f} m'
    assert track_err < 0.02, f'Cube slipped from gripper EE: |z_box - z_ee|={track_err:.4f} m'
    assert max_mimic_err < 1e-4, f'Mimic constraint violated: {max_mimic_err:.2e} rad'


# ---------------------------------------------------------------------------
# Test 3: Four-Bar Closed-Loop + 2nd-Order BrushlessActuatorModel + Self-Collision
# ---------------------------------------------------------------------------
def test_3_fourbar_bldc_actuator_and_self_collision() -> None:
    """Verify closed-loop drift < 1e-4 m, live thermal/battery BLDC telemetry, and capsule self-collision."""
    # Part A: Four-Bar Closed-Loop Quadruped + 2nd-Order FOC BrushlessActuatorModel
    fb = load_zoo_robot('fourbar_quadruped')
    act_cfg = ActuatorElectroMechCfg(
        kp=28.0,
        kd=1.2,
        c_th=3.0,          # Fast thermal constant so heating is cleanly observable over 0.3s
        t_amb=25.0,
        capacity_ah=2.0,
        r_bat_ohm=0.08,
        n_substeps=4,
    )
    w_fb = (
        WorldBuilder()
        .add_robot(fb, actuator_cfg=act_cfg, actuator_backend='nvrtc', self_collision=True)
        .build(batch=4, dt=0.002)
    )
    act = w_fb.actuator_model(0)
    assert act is not None
    v_bus0 = float(act.v_bus[0].item())
    soc0 = float(act.soc[0].item())
    temp0 = float(act.temp.max().item())

    base_tgt = w_fb.act_target.clone()
    max_loop_err = 0.0
    for k in range(150):
        phase = 0.35 * math.sin(2.0 * math.pi * (k / 75.0))
        w_fb.step(targets=base_tgt + phase, steps=1)
        max_loop_err = max(max_loop_err, float(w_fb.constraint_violation().max().item()))

    assert w_fb.check_finite(), 'NaN/Inf in Four-Bar + BLDC simulation'
    tel = w_fb.actuator_telemetry(0)
    temp1 = float(tel['temp'].max().item())
    soc1 = float(tel['soc'].min().item())
    v_bus1 = float(tel['v_bus'].min().item())
    max_tau = float(tel['tau_out'].abs().max().item())

    print(
        f'\n[Test 3A FourBar+BLDC] max_loop_err={max_loop_err:.2e}m, '
        f'temp: {temp0:.2f} -> {temp1:.3f} C, soc: {soc0:.6f} -> {soc1:.6f}, '
        f'v_bus: {v_bus0:.3f} -> {v_bus1:.3f} V, peak_tau={max_tau:.2f} Nm'
    )
    assert max_loop_err < 1e-4, f'Four-bar loop drift exceeded 1e-4 m: {max_loop_err:.2e}'
    assert temp1 > temp0 + 0.05, f'Winding temperature did not heat up: {temp0} -> {temp1}'
    assert soc1 < soc0, f'Battery SOC did not discharge: {soc0} -> {soc1}'
    assert v_bus1 < v_bus0, f'Battery bus voltage did not sag under load: {v_bus0} -> {v_bus1}'
    assert max_tau > 0.5, f'BLDC actuator output torque unexpectedly small: {max_tau}'

    # Part B: A/B Capsule-Capsule Self-Collision Proof on Folding Arm
    arm = _make_folding_arm_graph()
    w_no_sc = (
        WorldBuilder()
        .add_robot(arm, self_collision=False)
        .set_sdf_world(None)
        .set_gravity((0.0, 0.0, 0.0))
        .build(batch=2, dt=0.002)
    )
    w_sc = (
        WorldBuilder()
        .add_robot(arm, self_collision=[('arm_base', 'arm_link2')])
        .set_sdf_world(None)
        .set_gravity((0.0, 0.0, 0.0))
        .build(batch=2, dt=0.002)
    )
    # Drive joint 2 directly to pi rad -> arm_link2 folds straight back into arm_base!
    fold_tgt = torch.tensor([[0.0, 3.10], [0.0, 3.10]], device='cuda', dtype=torch.float32)
    w_no_sc.step(targets=fold_tgt, steps=220)
    w_sc.step(targets=fold_tgt, steps=220)
    assert w_no_sc.check_finite() and w_sc.check_finite()

    tip_local = torch.tensor([0.14, 0.0, 0.0], device='cuda', dtype=torch.float32)
    tip_no_sc = w_no_sc.x[0, 2, :3] + quat_rotate(w_no_sc.x[0, 2, 3:7], tip_local)
    tip_sc = w_sc.x[0, 2, :3] + quat_rotate(w_sc.x[0, 2, 3:7], tip_local)
    base_pos = w_sc.x[0, 0, :3]
    dist_no_sc = float(torch.linalg.vector_norm(tip_no_sc - base_pos).item())
    dist_sc = float(torch.linalg.vector_norm(tip_sc - base_pos).item())
    q2_no_sc = float(w_no_sc.joint_pos[0, 1].item())
    q2_sc = float(w_sc.joint_pos[0, 1].item())
    # Sum of radii: base r=0.06, link2_tip r=0.055 -> contact surface at 0.115 m
    print(
        f'[Test 3B SelfCol] no_sc: q2={q2_no_sc:.3f} rad, dist={dist_no_sc:.4f}m | '
        f'with_sc: q2={q2_sc:.3f} rad, dist={dist_sc:.4f}m (r_sum=0.1150m), nc={int(w_sc.n_active_contacts[0])}'
    )
    assert dist_no_sc < 0.04, f'Control arm without self-collision should overlap base, dist={dist_no_sc:.4f}'
    assert dist_sc > 0.105, f'Self-collision failed to block capsule overlap: dist={dist_sc:.4f} < 0.105 m'
    assert int(w_sc.n_active_contacts[0].item()) > 0, 'Expected active self-collision contact'


# ---------------------------------------------------------------------------
# Test 4: Unified Two-Way Multi-Physics Coupler (SPH Fluid + MLS-MPM Soil + Hybrid Beam)
# ---------------------------------------------------------------------------
def test_4_unified_multiphysics_sph_mpm_and_beams() -> None:
    """Two-way SPH buoyancy & momentum conservation, MLS-MPM soil coupling, and hybrid flexible beam."""
    # Part A1: Exact 0-g Newton's 3rd law momentum conservation (free box + SPH fluid in FP64)
    tank0 = make_fluid_tank_world((-0.8, 0.8), (-0.8, 0.8), z_min=-0.8, wall_height=2.0, gravity=(0.0, 0.0, 0.0))
    pts0 = make_fluid_block((-0.20, 0.20), (-0.20, 0.20), (-0.16, 0.16), spacing=0.04)
    pts0 = pts0[pts0[:, 0] > -0.06].contiguous()
    sph0 = SphFluidGpuSolver(pts0, world=tank0, batch=2, spacing=0.04, sound_speed=8.0, dtype=torch.float64, device='cuda')
    w_mom = (
        WorldBuilder()
        .add_rigid_object(
            BoxShape((0.05, 0.05, 0.05)),
            mass=1.0,
            pose=(-0.13, 0.0, 0.0),
            linear_velocity=(1.0, 0.0, 0.0),
            name='probe_box',
        )
        .add_continuum(sph0)
        .build(batch=2, dt=0.001, dtype=torch.float64)
    )
    p0 = w_mom.total_linear_momentum().clone()
    w_mom.step(steps=40)
    p1 = w_mom.total_linear_momentum()
    mom_err = float((p1 - p0).abs().max().item())
    fluid_px = float(sph0.linear_momentum()[0, 0].item())
    assert w_mom.check_finite()
    print(f'\n[Test 4A1 SPH 0-g] |dP_total|={mom_err:.2e} kg*m/s, fluid_px={fluid_px:.4f} kg*m/s')
    assert mom_err < 1e-12, f'SPH two-way momentum conservation violated: {mom_err:.2e}'
    assert fluid_px > 0.02, f'Fluid received negligible momentum: {fluid_px:.4f}'

    # Part A2: Archimedes Buoyancy (wood rho=500 floats vs stone rho=2000 sinks) with articulated robot present!
    tank = make_fluid_tank_world((-0.24, 0.24), (-0.24, 0.24), z_min=0.0, wall_height=0.8, gravity=(0.0, 0.0, -9.81))
    pts_w = make_fluid_block((-0.20, 0.20), (-0.20, 0.20), (0.02, 0.26), spacing=0.04)
    arm_above = _make_folding_arm_graph()

    sph_wood = SphFluidGpuSolver(pts_w, world=tank, batch=1, spacing=0.04, sound_speed=15.0, dtype=torch.float32, device='cuda')
    w_wood = (
        WorldBuilder()
        .add_robot(arm_above, root_pose=(0.0, 0.0, 0.72))
        .add_rigid_object(
            BoxShape((0.06, 0.06, 0.06)),
            mass=0.864,  # rho = 500 kg/m^3 (half of water)
            pose=(0.0, 0.0, 0.33),
            linear_damping=3.0,
            angular_damping=3.0,
            name='wood_cube',
        )
        .add_continuum(sph_wood)
        .build(batch=1, dt=0.002, continuum_coupling_substeps=2)
    )
    w_wood.step(steps=300)
    assert w_wood.check_finite()
    z_wood = float(w_wood.obj_x[0, 0, 2].item())

    sph_stone = SphFluidGpuSolver(pts_w, world=tank, batch=1, spacing=0.04, sound_speed=15.0, dtype=torch.float32, device='cuda')
    w_stone = (
        WorldBuilder()
        .add_robot(arm_above, root_pose=(0.0, 0.0, 0.72))
        .add_rigid_object(
            BoxShape((0.06, 0.06, 0.06)),
            mass=3.456,  # rho = 2000 kg/m^3 (2x water)
            pose=(0.0, 0.0, 0.33),
            linear_damping=3.0,
            angular_damping=3.0,
            name='stone_cube',
        )
        .add_continuum(sph_stone)
        .build(batch=1, dt=0.002, continuum_coupling_substeps=2)
    )
    w_stone.step(steps=300)
    assert w_stone.check_finite()
    z_stone = float(w_stone.obj_x[0, 0, 2].item())

    print(f'[Test 4A2 SPH Buoyancy] wood_z={z_wood:.4f}m (floats), stone_z={z_stone:.4f}m (sinks)')
    assert z_wood > 0.14, f'Wood cube should float near surface, got z={z_wood:.4f}'
    assert z_stone < 0.085, f'Stone cube should sink to floor (0.06m), got z={z_stone:.4f}'
    assert z_wood - z_stone > 0.08, f'Expected clear buoyancy separation, got {z_wood - z_stone:.4f}m'

    # Part B: Articulated Go2 + Free Rigid Box coupled two-way with Drucker-Prager MLS-MPM Soil
    go2 = load_zoo_robot('unitree_go2')
    soil_world = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    soil_pts = make_granular_bed((-0.40, 0.40), (-0.30, 0.30), (0.02, 0.14), spacing=0.03)
    mpm = MlsMpmSoilGpuSolver(
        soil_pts,
        world=soil_world,
        batch=2,
        grid_origin=(-0.60, -0.50, -0.05),
        grid_dims=(30, 26, 16),
        dx=0.04,
        youngs_modulus=8e4,
        dt=0.002,
        substeps=4,
        device='cuda',
    )
    w_mpm = (
        WorldBuilder()
        .add_robot(go2, root_pose=(0.0, 0.0, 0.44))
        .add_rigid_object(BoxShape((0.06, 0.06, 0.06)), mass=0.5, pose=(0.24, 0.0, 0.21), name='soil_box')
        .add_continuum(mpm)
        .build(batch=2, dt=0.002)
    )
    max_soil_fz_robot = 0.0
    max_soil_fz_box = 0.0
    for _ in range(70):
        w_mpm.step(steps=1)
        if w_mpm.last_continuum_wrench is not None:
            wr = w_mpm.last_continuum_wrench
            max_soil_fz_robot = max(max_soil_fz_robot, float(wr[0, : w_mpm.n_bodies, 2].sum().item()))
            max_soil_fz_box = max(max_soil_fz_box, float(wr[0, w_mpm.n_bodies, 2].item()))

    assert w_mpm.check_finite(), 'NaN/Inf in Go2 + Free Box + MLS-MPM soil simulation'
    print(
        f'[Test 4B MPM Soil] go2_z={float(w_mpm.x[0,0,2]):.4f}m, box_z={float(w_mpm.obj_x[0,0,2]):.4f}m, '
        f'peak_soil_Fz(robot={max_soil_fz_robot:.1f}N, box={max_soil_fz_box:.1f}N)'
    )
    assert max_soil_fz_robot > 1.0, f'Expected two-way soil reaction on Go2 feet, got {max_soil_fz_robot:.2f}N'
    assert max_soil_fz_box > 0.5, f'Expected two-way soil reaction on free box, got {max_soil_fz_box:.2f}N'

    # Part C: Hybrid Flexible-Spine Robot in UnifiedGpuWorld
    flex_graph = build_quadruped_flex_spine_graph()
    w_flex = WorldBuilder().add_robot(flex_graph).build(batch=2, dt=0.002)
    assert w_flex.n_beam_int > 0
    w_flex.step(steps=40)
    assert w_flex.check_finite(), 'NaN/Inf in hybrid flexible-spine robot'
    assert isinstance(w_flex.state, UnifiedWorldState)
    print(f'[Test 4C FlexBeam] n_beam_int={w_flex.n_beam_int}, spine_z={float(w_flex.x[0,0,2]):.4f}m, finite=True')


# ---------------------------------------------------------------------------
# Test 5: Zero Host Sync, CUDAGraph Bitwise Parity, Selective Reset, NaN Isolation & Throughput
# ---------------------------------------------------------------------------
def test_5_zero_sync_cudagraph_reset_nan_isolation_and_throughput() -> None:
    """Verify 0 host sync, 0.0 CUDAGraph parity, selective reset, 0.0 NaN isolation & RTX 5060 throughput."""
    verts, faces = make_stairs_mesh(num_steps=4, step_run=0.80, step_rise=0.10, width=1.6, start_x=-0.4, base_z=0.0)
    bvh = GpuTriangleBVH(verts, faces, device='cuda')
    go2 = load_zoo_robot('unitree_go2')

    def make_world(batch: int, use_graph: bool) -> UnifiedGpuWorld:
        return (
            WorldBuilder()
            .add_robot(go2, root_pose=(0.0, 0.0, 0.44))
            .add_rigid_object(BoxShape((0.08, 0.08, 0.08)), mass=0.5, pose=(0.35, 0.0, 0.25), name='box')
            .set_triangle_bvh(bvh)
            .build(batch=batch, dt=0.004, use_cuda_graph=use_graph)
        )

    B = 16
    w_eager = make_world(B, use_graph=False)
    w_graph = make_world(B, use_graph=True)

    # Diversify initial targets on GPU
    tgt_gpu = w_eager.act_target.clone()
    tgt_gpu += 0.05 * torch.sin(torch.arange(B, device='cuda', dtype=torch.float32)[:, None])

    # 1. CUDAGraph bitwise parity == 0.0 + strict zero host sync during stepping!
    w_graph.step(targets=tgt_gpu, steps=2)  # capture CUDAGraph for steps=2 on first call
    w_eager.step(targets=tgt_gpu, steps=2)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(20):
            w_graph.step(targets=tgt_gpu, steps=2)
            w_eager.step(targets=tgt_gpu, steps=2)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()

    graph_diff = max(
        float((w_graph.q - w_eager.q).abs().max().item()),
        float((w_graph.qd - w_eager.qd).abs().max().item()),
        float((w_graph.x - w_eager.x).abs().max().item()),
        float((w_graph.obj_x - w_eager.obj_x).abs().max().item()),
        float((w_graph.obj_v - w_eager.obj_v).abs().max().item()),
    )
    assert w_graph.check_finite() and w_eager.check_finite()
    assert graph_diff == 0.0, f'CUDAGraph bitwise parity violated: max_diff={graph_diff:.3e}'

    # 2. Selective reset_envs (zero host sync!) -> even envs reset bit-exact, odd envs untouched bit-exact
    q_init = w_eager.q.clone()
    w_eager.reset()
    q_default_ref = w_eager.q.clone()
    obj_default_ref = w_eager.obj_x.clone()
    w_eager.q.copy_(q_init)
    w_eager.sync_fk()

    q_before = w_graph.q.clone()
    obj_before = w_graph.obj_x.clone()
    even_mask = (torch.arange(B, device='cuda') % 2) == 0
    torch.cuda.set_sync_debug_mode('error')
    try:
        w_graph.reset_envs(even_mask)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()

    even_err = max(
        float((w_graph.q[even_mask] - q_default_ref[even_mask]).abs().max().item()),
        float((w_graph.obj_x[even_mask] - obj_default_ref[even_mask]).abs().max().item()),
    )
    odd_err = max(
        float((w_graph.q[~even_mask] - q_before[~even_mask]).abs().max().item()),
        float((w_graph.obj_x[~even_mask] - obj_before[~even_mask]).abs().max().item()),
    )
    assert even_err == 0.0, f'Even envs did not reset bit-exact: {even_err:.3e}'
    assert odd_err == 0.0, f'Odd envs were modified by selective reset: {odd_err:.3e}'

    # 3. Per-env NaN Isolation == 0.0 on sibling envs
    w_clean = make_world(B, use_graph=False)
    w_poison = make_world(B, use_graph=False)
    w_poison.q[0, 2] = float('nan')
    w_poison.obj_x[0, 0, 0] = float('nan')
    w_clean.step(steps=25)
    w_poison.step(steps=25)

    assert int(w_poison.failed_mask[0].item()) == 1, 'Poisoned env 0 must be marked failed'
    assert int(w_poison.failed_mask[1:].sum().item()) == 0, 'Sibling envs must not fail'
    sibling_diff = max(
        float((w_poison.q[1:] - w_clean.q[1:]).abs().max().item()),
        float((w_poison.qd[1:] - w_clean.qd[1:]).abs().max().item()),
        float((w_poison.obj_x[1:] - w_clean.obj_x[1:]).abs().max().item()),
        float((w_poison.obj_v[1:] - w_clean.obj_v[1:]).abs().max().item()),
    )
    assert sibling_diff == 0.0, f'NaN contaminated sibling envs: diff={sibling_diff:.3e}'

    # 4. Live RTX 5060 Throughput at B=1024 and B=4096 (coupled Go2 + Free Box + BVH Stairs)
    throughputs: dict[int, float] = {}
    for B_bench in (1024, 4096):
        wb = make_world(B_bench, use_graph=True)
        wb.step(steps=4)  # warmup + graph capture
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode('error')
        t0 = time.perf_counter()
        try:
            for _ in range(25):
                wb.step(steps=4)
        finally:
            torch.cuda.set_sync_debug_mode('default')
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        fps = (B_bench * 100) / elapsed
        throughputs[B_bench] = fps
        assert wb.check_finite(), f'Non-finite state during B={B_bench} throughput benchmark'
        wb.close()

    print(
        f'\n[Test 5 Perf] CUDAGraph parity={graph_diff:.1f}, reset_even={even_err:.1f}, '
        f'reset_odd={odd_err:.1f}, NaN_sibling_diff={sibling_diff:.1f} | '
        f'B=1024: {throughputs[1024]:,.0f} env-steps/s | B=4096: {throughputs[4096]:,.0f} env-steps/s'
    )
    assert throughputs[1024] > 100_000.0, f'B=1024 throughput too low: {throughputs[1024]:,.0f}'
    assert throughputs[4096] > 300_000.0, f'B=4096 throughput too low: {throughputs[4096]:,.0f}'
