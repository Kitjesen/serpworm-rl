"""Wave 12A + Wave 15B Verification Suite: Unified Engine Speedup & Capsule-SDF Golden-Section Refinement.

Verifies:
  1. Ancestor-chain sparse J dot product + M^-1 connected-component sparse Z PGS parity (< 1e-12
     in FP64 against FeatherstoneRefSolver) on:
       - floating-base multi-branch quadruped (Go2, nv=18, anc<=9),
       - fixed-base 6-DoF serial arm with joint limits & frictionloss,
       - fixed-base dual-arm tree (nv=8, two disjoint 4-DoF components).
  2. Continuous 4-iteration Golden-Section Capsule-SDF deepest-point refinement:
       - < 0.3 mm error vs analytical penetration on BoxObstacleSDF sharp edge and
         GridHeightFieldSDF triangular ridge (and strict improvement over coarse sampling),
       - zero redundant interior contacts on flat co-planar ground.
  3. Dead-code narrowphase pruning (UF_NEED_NARROWPHASE=0, COLLISION_DEVICE_CUH omitted),
     fast_math=True vs False cache-key isolation, GridHeightFieldSDF __ldg() bicubic parity
     (< 1e-5 FP32 / < 1e-12 FP64), and batch=256 Go2-on-GridHeightFieldSDF step() throughput.
"""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.engine import RobotEntrySpec, WorldBuilder, is_unified_engine_available
from flexgraph.engine.coupled_kernel import _generate_unified_source, compile_unified_scene
from flexgraph.featherstone.tree import (
    FeatherstoneRefSolver,
    build_go2_rigid_quadruped_graph,
    compile_articulation_tree,
)
from flexgraph.gpu_nvrtc import _SdfCodegen
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, GridHeightFieldSDF, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + NVRTC required for Wave 12 unified engine tests',
)


# ---------------------------------------------------------------------------
# Graph Builders for Parity & Capsule-Ridge Contact Tests
# ---------------------------------------------------------------------------
def _make_6dof_arm_graph(
    *,
    with_limits: bool = True,
    frictionloss: float = 0.05,
) -> RigidFlexGraph:
    """Fixed-base 6-DoF serial manipulator with alternating Y/Z revolute axes."""
    bodies = [
        RigidBodySpec(
            name='base',
            mass_kg=4.0,
            inertia_diag=(0.04, 0.04, 0.04),
            rest_pose_7d=(0.0, 0.0, 0.60, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.04,
        )
    ]
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    capsule_colliders: list[dict] = []
    link_len = 0.14
    for i in range(6):
        z_center = 0.60 + (i + 0.5) * link_len
        bodies.append(
            RigidBodySpec(
                name=f'link_{i + 1}',
                mass_kg=0.75 - 0.05 * i,
                inertia_diag=(0.004, 0.004, 0.002),
                rest_pose_7d=(0.0, 0.0, z_center, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.025,
                com_local=(0.0, 0.0, 0.01),
            )
        )
        ax = (0.0, 0.0, 1.0) if (i % 2 == 0) else (0.0, 1.0, 0.0)
        anc_a = (0.0, 0.0, 0.0) if i == 0 else (0.0, 0.0, 0.5 * link_len)
        anc_b = (0.0, 0.0, -0.5 * link_len)
        lim = (-1.6, 1.6) if with_limits else None
        jname = f'j_{i + 1}'
        joints.append(
            JointEdgeSpec(
                name=jname,
                body_a=i,
                body_b=i + 1,
                joint_type='revolute',
                anchor_a=anc_a,
                anchor_b=anc_b,
                axis_local=ax,
                actuator_idx=i,
                kp=35.0,
                kd=1.2,
                tau_max=25.0,
                omega_max=15.0,
                limits=lim,
                tau_static_fric=frictionloss,
            )
        )
        actuators.append(
            ActuatorMeta(
                name=jname,
                act_type='joint',
                segment_norm=float(i) / 5.0,
                side=0.0,
                min_cmd=-1.6,
                max_cmd=1.6,
                anchor_local=anc_a,
                axis_local=ax,
                body_id=i,
                dof_role='revolute',
            )
        )
    capsule_colliders.append(
        {
            'body_id': 6,
            'p_a': (0.0, 0.0, 0.06),
            'p_b': (0.0, 0.0, 0.06),
            'radius_m': 0.03,
            'mu': 0.8,
            'restitution': 0.0,
            'is_foot': True,
            'name': 'ee_sphere',
        }
    )
    return RigidFlexGraph(
        name='arm_6dof',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        metadata={'capsule_colliders': capsule_colliders},
    )


def _make_dual_branch_tree_graph() -> RigidFlexGraph:
    """Fixed-base 2-branch robot (left 4-DoF arm + right 4-DoF arm, nv=8, 2 disjoint components)."""
    bodies = [
        RigidBodySpec(
            name='pedestal',
            mass_kg=8.0,
            inertia_diag=(0.08, 0.08, 0.08),
            rest_pose_7d=(0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.05,
        )
    ]
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    capsule_colliders: list[dict] = []
    for side_idx, (side_name, y_off) in enumerate((('L', 0.20), ('R', -0.20))):
        parent_id = 0
        for k in range(4):
            bid = len(bodies)
            aid = len(actuators)
            z_cur = 0.35 - 0.08 * (k + 0.5)
            bodies.append(
                RigidBodySpec(
                    name=f'{side_name}_link_{k}',
                    mass_kg=0.6,
                    inertia_diag=(0.003, 0.003, 0.002),
                    rest_pose_7d=(0.0, y_off, z_cur, 0.0, 0.0, 0.0, 1.0),
                    fixed=False,
                    collision_radius_m=0.025,
                )
            )
            anc_a = (0.0, y_off, 0.0) if k == 0 else (0.0, 0.0, -0.04)
            anc_b = (0.0, 0.0, 0.04)
            ax = (0.0, 1.0, 0.0) if (k % 2 == 0) else (1.0, 0.0, 0.0)
            jname = f'{side_name}_j{k}'
            joints.append(
                JointEdgeSpec(
                    name=jname,
                    body_a=parent_id,
                    body_b=bid,
                    joint_type='revolute',
                    anchor_a=anc_a,
                    anchor_b=anc_b,
                    axis_local=ax,
                    actuator_idx=aid,
                    kp=25.0,
                    kd=0.8,
                    tau_max=15.0,
                    omega_max=12.0,
                    limits=(-1.5, 1.5),
                )
            )
            actuators.append(
                ActuatorMeta(
                    name=jname,
                    act_type='joint',
                    segment_norm=float(k) / 3.0,
                    side=1.0 if side_idx == 0 else -1.0,
                    min_cmd=-1.5,
                    max_cmd=1.5,
                    anchor_local=anc_a,
                    axis_local=ax,
                    body_id=parent_id,
                    dof_role='revolute',
                )
            )
            parent_id = bid
        capsule_colliders.append(
            {
                'body_id': parent_id,
                'p_a': (0.0, 0.0, -0.04),
                'p_b': (0.0, 0.0, -0.04),
                'radius_m': 0.03,
                'mu': 0.8,
                'restitution': 0.0,
                'is_foot': True,
                'name': f'{side_name}_tip',
            }
        )
    return RigidFlexGraph(
        name='dual_branch_8dof',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        metadata={'capsule_colliders': capsule_colliders},
    )


def _make_single_capsule_graph(
    p_a: tuple[float, float, float],
    p_b: tuple[float, float, float],
    radius: float,
    *,
    mass: float = 1.0,
) -> RigidFlexGraph:
    """Single floating-base rigid body carrying one capsule collider."""
    bodies = [
        RigidBodySpec(
            name='cap_body',
            mass_kg=mass,
            inertia_diag=(0.01, 0.01, 0.01),
            rest_pose_7d=(0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=radius,
        )
    ]
    capsule_colliders = [
        {
            'body_id': 0,
            'p_a': p_a,
            'p_b': p_b,
            'radius_m': radius,
            'mu': 0.8,
            'restitution': 0.0,
            'is_foot': False,
            'name': 'probe_capsule',
        }
    ]
    return RigidFlexGraph(
        name='single_capsule',
        bodies=bodies,
        beams=[],
        joints=[],
        actuators=[],
        metadata={'capsule_colliders': capsule_colliders},
    )


# ---------------------------------------------------------------------------
# Test 1: Sparse Ancestor J / Connected-Component Z PGS Parity (< 1e-12)
# ---------------------------------------------------------------------------
def test_1_sparse_ancestor_pgs_fp64_parity() -> None:
    """Verify ancestor-sparse J and component-sparse Z match dense FP64 FeatherstoneRefSolver < 1e-12."""
    # A. Go2 floating-base quadruped (multi-branch tree: nv=18, calf anc_cnt=9)
    go2_graph = build_go2_rigid_quadruped_graph()
    go2_tree = compile_articulation_tree(go2_graph)
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    dt = 0.002
    pgs_iters = 24
    # Sym-GS (GPU) vs Fwd-GS (CPU ref) both converge to the exact LCP fixed point at pgs_iters=160 for 4 coupled feet.
    pgs_iters_go2 = 160
    erp = 0.25
    cfm = 1e-6
    margin = 0.003

    ref_go2 = FeatherstoneRefSolver(
        go2_tree,
        sdf,
        dt=dt,
        pgs_iters=pgs_iters_go2,
        erp=erp,
        cfm=cfm,
        speculative_margin=margin,
        max_contacts=32,
        max_baumgarte_vel=1.5,
        condim=3,
        split_impulse=False,
        device='cpu',
        dtype=torch.float64,
    )
    gpu_go2 = (
        WorldBuilder()
        .add_robot(go2_tree)
        .set_sdf_world(sdf)
        .build(
            batch=4,
            dt=dt,
            dtype=torch.float64,
            pgs_iters=pgs_iters_go2,
            erp=erp,
            cfm=cfm,
            speculative_margin=margin,
            max_baumgarte_vel=1.5,
            condim=3,
            warm_start_factor=0.0,
            split_impulse=False,
            workspace_mb=16,
        )
    )
    # Check ancestor sparsity metadata directly on compiled scene
    sc_go2 = gpu_go2.scene
    assert sc_go2.n_v == 18
    assert max(sc_go2.body_anc_cnt) == 9, f'Expected Go2 max anc_cnt=9, got {sc_go2.body_anc_cnt}'
    assert min(sc_go2.body_anc_cnt) == 6

    # Perturb root z slightly into contact and apply asymmetric target excitation across legs
    q0 = ref_go2.q.clone()
    q0[2] -= 0.0025
    qd0 = torch.linspace(-0.08, 0.08, go2_tree.n_v, dtype=torch.float64)
    tgt_go2 = ref_go2.act_target.clone()
    tgt_go2[0::3] += 0.12
    tgt_go2[1::3] -= 0.10

    ref_go2.q.copy_(q0)
    ref_go2.qd.copy_(qd0)
    gpu_go2.set_robot_state(q=q0[None, :].expand(4, -1), qd=qd0[None, :].expand(4, -1))

    for _ in range(15):
        ref_go2.step(tgt_go2, steps=1)
        gpu_go2.step(tgt_go2, steps=1)

    go2_q_err = float((gpu_go2.q[0].cpu() - ref_go2.q).abs().max().item())
    go2_qd_err = float((gpu_go2.qd[0].cpu() - ref_go2.qd).abs().max().item())
    assert int(gpu_go2.n_active_contacts[0].item()) >= 4, 'Expected active foot contacts on Go2'
    assert go2_q_err < 1e-12, f'Go2 sparse PGS q parity failed: {go2_q_err:.3e}'
    assert go2_qd_err < 1e-12, f'Go2 sparse PGS qd parity failed: {go2_qd_err:.3e}'
    gpu_go2.close()

    # B. Fixed-base 6-DoF serial arm touching floor with limits + frictionloss
    arm_graph = _make_6dof_arm_graph(with_limits=True, frictionloss=0.05)
    arm_tree = compile_articulation_tree(arm_graph)
    # Place ground at z = 0.50 so bent arm actively contacts ground + against joint limits
    sdf_arm = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.50)])
    ref_arm = FeatherstoneRefSolver(
        arm_tree,
        sdf_arm,
        dt=dt,
        pgs_iters=pgs_iters,
        erp=erp,
        cfm=cfm,
        speculative_margin=margin,
        max_contacts=24,
        max_baumgarte_vel=1.5,
        condim=3,
        split_impulse=False,
        device='cpu',
        dtype=torch.float64,
    )
    gpu_arm = (
        WorldBuilder()
        .add_robot(arm_tree)
        .set_sdf_world(sdf_arm)
        .build(
            batch=2,
            dt=dt,
            dtype=torch.float64,
            pgs_iters=pgs_iters,
            erp=erp,
            cfm=cfm,
            speculative_margin=margin,
            max_baumgarte_vel=1.5,
            condim=3,
            warm_start_factor=0.0,
            split_impulse=False,
            workspace_mb=16,
        )
    )
    q_arm0 = torch.tensor([0.3, 1.55, -0.4, 1.55, 0.2, 0.9], dtype=torch.float64)
    qd_arm0 = torch.tensor([0.5, 0.8, -0.4, 0.6, -0.3, 0.4], dtype=torch.float64)
    tgt_arm = torch.tensor([0.6, 1.7, -0.6, 1.7, 0.4, 1.1], dtype=torch.float64)
    ref_arm.q.copy_(q_arm0)
    ref_arm.qd.copy_(qd_arm0)
    gpu_arm.set_robot_state(q=q_arm0[None, :].expand(2, -1), qd=qd_arm0[None, :].expand(2, -1))

    for _ in range(12):
        ref_arm.step(tgt_arm, steps=1)
        gpu_arm.step(tgt_arm, steps=1)

    arm_q_err = float((gpu_arm.q[0].cpu() - ref_arm.q).abs().max().item())
    arm_qd_err = float((gpu_arm.qd[0].cpu() - ref_arm.qd).abs().max().item())
    assert int(gpu_arm.n_active_contacts[0].item()) >= 1, 'Expected active end-effector contact on 6-DoF arm'
    assert arm_q_err < 1e-12, f'6-DoF arm sparse PGS q parity failed: {arm_q_err:.3e}'
    assert arm_qd_err < 1e-12, f'6-DoF arm sparse PGS qd parity failed: {arm_qd_err:.3e}'
    gpu_arm.close()

    # C. Fixed-base dual-arm tree (nv=8, two disjoint 4-DoF M^-1 connected components!)
    dual_graph = _make_dual_branch_tree_graph()
    dual_tree = compile_articulation_tree(dual_graph)
    sdf_dual = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.095)])
    ref_dual = FeatherstoneRefSolver(
        dual_tree,
        sdf_dual,
        dt=dt,
        pgs_iters=pgs_iters,
        erp=erp,
        cfm=cfm,
        speculative_margin=margin,
        max_contacts=24,
        max_baumgarte_vel=1.5,
        condim=3,
        split_impulse=False,
        device='cpu',
        dtype=torch.float64,
    )
    gpu_dual = (
        WorldBuilder()
        .add_robot(dual_tree)
        .set_sdf_world(sdf_dual)
        .build(
            batch=2,
            dt=dt,
            dtype=torch.float64,
            pgs_iters=pgs_iters,
            erp=erp,
            cfm=cfm,
            speculative_margin=margin,
            max_baumgarte_vel=1.5,
            condim=3,
            warm_start_factor=0.0,
            split_impulse=False,
            workspace_mb=16,
        )
    )
    sc_dual = gpu_dual.scene
    assert sc_dual.n_v == 8
    assert sc_dual.body_comp_cnt[0] == 0
    assert all(c == 4 for c in sc_dual.body_comp_cnt[1:]), (
        f'Expected disjoint 4-DoF components per branch, got {sc_dual.body_comp_cnt}'
    )

    q_d0 = torch.tensor([0.4, -0.3, 0.5, 0.2, -0.4, 0.3, -0.5, -0.2], dtype=torch.float64)
    qd_d0 = torch.tensor([0.2, -0.1, 0.3, 0.1, -0.2, 0.1, -0.3, -0.1], dtype=torch.float64)
    tgt_d = torch.tensor([0.7, -0.4, 0.6, 0.3, -0.7, 0.4, -0.6, -0.3], dtype=torch.float64)
    ref_dual.q.copy_(q_d0)
    ref_dual.qd.copy_(qd_d0)
    gpu_dual.set_robot_state(q=q_d0[None, :].expand(2, -1), qd=qd_d0[None, :].expand(2, -1))

    for _ in range(12):
        ref_dual.step(tgt_d, steps=1)
        gpu_dual.step(tgt_d, steps=1)

    dual_q_err = float((gpu_dual.q[0].cpu() - ref_dual.q).abs().max().item())
    dual_qd_err = float((gpu_dual.qd[0].cpu() - ref_dual.qd).abs().max().item())
    assert int(gpu_dual.n_active_contacts[0].item()) == 2
    assert dual_q_err < 1e-12, f'Dual-branch sparse Z parity q failed: {dual_q_err:.3e}'
    assert dual_qd_err < 1e-12, f'Dual-branch sparse Z parity qd failed: {dual_qd_err:.3e}'

    print(
        f'\n[Test 1 Sparse PGS Parity] Go2(nv=18,max_anc=9): q={go2_q_err:.2e}, qd={go2_qd_err:.2e} | '
        f'Arm6(nv=6): q={arm_q_err:.2e}, qd={arm_qd_err:.2e} | '
        f'DualBranch(nv=8,comp=4): q={dual_q_err:.2e}, qd={dual_qd_err:.2e}'
    )
    gpu_dual.close()


# ---------------------------------------------------------------------------
# Test 2: Capsule-SDF Golden-Section Deepest Point vs Sharp Edge & Ridge
# ---------------------------------------------------------------------------
def test_2_capsule_sdf_golden_section_ridge_refinement() -> None:
    """Prove < 0.3 mm error vs analytical penetration on BoxObstacleSDF edge & GridHeightFieldSDF ridge."""
    # A. Diagonal capsule crossing a sharp BoxObstacleSDF top-right edge at u* = 0.3897
    # Box top face at z = 0.0 for x <= 0.10; right face at x = 0.10 for z <= 0.0.
    box_sdf = ComposableSDFWorld(
        primitives=[BoxObstacleSDF(center=(0.0, 0.0, -0.05), half_extents=(0.10, 0.50, 0.05))],
        gravity_m_s2=(0.0, 0.0, 0.0),
    )
    r_cap = 0.020
    pa = (0.04, 0.0, 0.025)
    pb = (0.20, 0.0, -0.015)
    cap_graph = _make_single_capsule_graph(pa, pb, r_cap)

    # Analytical closest distance from segment p(u) = pa + u*(pb-pa) to edge (x=0.10, z=0.0):
    # u_edge_x = (0.10 - 0.04)/0.16 = 0.375; for t = u - 0.375 >= 0:
    # dx = 0.16*t, dz = 0.010 - 0.04*t -> min d^2 at t* = 0.0004 / 0.0272
    t_star = 0.0004 / 0.0272
    d_exact = math.sqrt((0.16 * t_star) ** 2 + (0.010 - 0.04 * t_star) ** 2)
    pen_exact_box = r_cap - d_exact

    # Coarse {0, 0.25, 0.5, 0.75, 1.0} reference via FeatherstoneRefSolver
    ref_box = FeatherstoneRefSolver(cap_graph, box_sdf, dt=1e-6, speculative_margin=0.002, dtype=torch.float64)
    ref_box.q[2] = 0.0
    cons_coarse = ref_box.detect_contacts(ref_box.fk(ref_box.q))
    pen_coarse_box = max(c['pen'] for c in cons_coarse) if cons_coarse else 0.0
    coarse_err_box = abs(pen_coarse_box - pen_exact_box)

    w_box = (
        WorldBuilder()
        .add_robot(cap_graph)
        .set_sdf_world(box_sdf)
        .build(batch=1, dt=1e-6, dtype=torch.float64, speculative_margin=0.002, workspace_mb=16)
    )
    w_box.set_robot_state(q=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], qd=[0.0] * 6)
    w_box.step(steps=1)
    pen_gpu_box = float(w_box.max_penetration[0].item())
    w_box.close()
    gs_err_box = abs(pen_gpu_box - pen_exact_box)

    assert gs_err_box < 0.0003, (
        f'Box edge Golden-Section error {gs_err_box * 1e3:.4f} mm >= 0.3 mm '
        f'(gpu={pen_gpu_box:.6f}, exact={pen_exact_box:.6f})'
    )
    assert gs_err_box < coarse_err_box * 0.1, (
        f'Expected Golden-Section to crush coarse error ({coarse_err_box*1e3:.3f} mm vs {gs_err_box*1e3:.3f} mm)'
    )

    # B. Horizontal capsule resting over a sharp GridHeightFieldSDF triangular ridge at u* = 0.41
    # Grid spacing dx = 0.002 m over x in [-0.2, 0.2]; peak at x_peak = 0.032 (grid index 116)
    nx, ny = 201, 5
    xs = torch.linspace(-0.2, 0.2, nx, dtype=torch.float64)
    slope = 0.25
    x_peak = 0.032
    ridge_z = 0.040 - slope * (xs - x_peak).abs()
    ghf_ridge = GridHeightFieldSDF(
        ridge_z[:, None].expand(nx, ny),
        x_range=(-0.2, 0.2),
        y_range=(-0.2, 0.2),
        interpolation='bilinear',
    )
    ridge_sdf = ComposableSDFWorld(primitives=[ghf_ridge], gravity_m_s2=(0.0, 0.0, 0.0))

    # Capsule from x=-0.017 to x=+0.103 (seg=0.12 m -> u* = (0.032 - (-0.017))/0.12 = 0.4083)
    z_cap = 0.055
    pa_r = (-0.017, 0.0, z_cap)
    pb_r = (0.103, 0.0, z_cap)
    cap_ridge_graph = _make_single_capsule_graph(pa_r, pb_r, r_cap)
    # Analytical SDF phi at peak x_peak (where grid height = 0.040 and cell slope magnitude = slope):
    phi_exact_ridge = (z_cap - 0.040) / math.sqrt(1.0 + slope * slope)
    pen_exact_ridge = r_cap - phi_exact_ridge

    ref_ridge = FeatherstoneRefSolver(
        cap_ridge_graph, ridge_sdf, dt=1e-6, speculative_margin=0.005, dtype=torch.float64
    )
    ref_ridge.q[2] = 0.0
    cons_ridge_coarse = ref_ridge.detect_contacts(ref_ridge.fk(ref_ridge.q))
    pen_coarse_ridge = max((c['pen'] for c in cons_ridge_coarse), default=0.0)
    coarse_err_ridge = abs(pen_coarse_ridge - pen_exact_ridge)

    w_ridge = (
        WorldBuilder()
        .add_robot(cap_ridge_graph)
        .set_sdf_world(ridge_sdf)
        .build(batch=1, dt=1e-6, dtype=torch.float64, speculative_margin=0.005, workspace_mb=16)
    )
    w_ridge.set_robot_state(q=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], qd=[0.0] * 6)
    w_ridge.step(steps=1)
    pen_gpu_ridge = float(w_ridge.max_penetration[0].item())
    w_ridge.close()
    gs_err_ridge = abs(pen_gpu_ridge - pen_exact_ridge)

    assert gs_err_ridge < 0.0003, (
        f'Triangular ridge Golden-Section error {gs_err_ridge * 1e3:.4f} mm >= 0.3 mm '
        f'(gpu={pen_gpu_ridge:.6f}, exact={pen_exact_ridge:.6f})'
    )
    assert gs_err_ridge < coarse_err_ridge * 0.25, (
        f'Expected Golden-Section to beat coarse sampling on ridge '
        f'({gs_err_ridge*1e3:.3f} mm vs {coarse_err_ridge*1e3:.3f} mm)'
    )

    # C. Co-planar flat floor check: zero redundant interior contact added!
    flat_sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, 0.0))
    cap_flat_graph = _make_single_capsule_graph((-0.10, 0.0, 0.015), (0.10, 0.0, 0.015), 0.020)
    w_flat = (
        WorldBuilder()
        .add_robot(cap_flat_graph)
        .set_sdf_world(flat_sdf)
        .build(batch=1, dt=1e-6, dtype=torch.float64, speculative_margin=0.002, workspace_mb=16)
    )
    w_flat.set_robot_state(q=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], qd=[0.0] * 6)
    w_flat.step(steps=1)
    flat_nc = int(w_flat.n_active_contacts[0].item())
    w_flat.close()
    assert flat_nc == 2, (
        f'Expected exactly 2 endpoint contacts on flat ground, got {flat_nc}'
    )

    print(
        f'\n[Test 2 Golden-Section] BoxEdge err: GS={gs_err_box*1e3:.4f}mm vs Coarse={coarse_err_box*1e3:.4f}mm | '
        f'Ridge err: GS={gs_err_ridge*1e3:.4f}mm vs Coarse={coarse_err_ridge*1e3:.4f}mm | '
        f'Flat contacts={flat_nc}'
    )


# ---------------------------------------------------------------------------
# Test 3: Dead-Code Pruning, fast_math, __ldg() Bicubic Parity & B=256 Perf
# ---------------------------------------------------------------------------
def test_3_pruning_fast_math_ldg_bicubic_and_bench() -> None:
    """Verify narrowphase pruning, fast_math cache isolation, __ldg bicubic parity, and B=256 Go2 throughput."""
    go2_graph = build_go2_rigid_quadruped_graph()
    go2_tree = compile_articulation_tree(go2_graph)

    # Smooth rough bicubic GridHeightFieldSDF terrain
    ghf = GridHeightFieldSDF.from_rough_perlin(
        65, 65, (-3.0, 3.0), (-3.0, 3.0), amplitude=0.025, octaves=3, freq=1.2, seed=42, interpolation='bicubic'
    )
    sdf = ComposableSDFWorld(primitives=[ghf])

    # 1. Verify dead-code pruning removes COLLISION_DEVICE_CUH on pure SDF robot scene
    scene = compile_unified_scene([RobotEntrySpec(go2_tree)], [], sdf_world=sdf, bvhs=[], gravity=sdf.gravity_m_s2)
    sdf_code, _ = _SdfCodegen().emit(sdf)
    src_pruned, _ = _generate_unified_source(
        scene,
        use_fp64=False,
        sdf_code=sdf_code,
        has_sdf=True,
        n_mats=len(sdf.materials),
        max_contacts=32,
        max_robot_contacts=32,
        pgs_iters=24,
        proj_iters=6,
        erp=0.2,
        cfm=1e-6,
        margin=0.002,
        max_baum=1.5,
        env_mu=0.8,
        env_rest=0.0,
        env_torsional_mu=0.005,
        env_rolling_mu=0.0005,
        condim=3,
        warm_start_factor=0.8,
        split_impulse=True,
        split_impulse_iters=16,
        ccd_enabled=True,
        sleep_enabled=False,
        sleep_lin_thresh=0.05,
        sleep_ang_thresh=0.10,
        sleep_time_thresh=0.35,
        obj_sdf_k=16,
        obj_sdf_pts_flat=[-1.0] * 64,
        n_beam_z=0,
    )
    assert '#define UF_NEED_NARROWPHASE 0' in src_pruned
    assert 'gjk_run' not in src_pruned
    assert 'epa_run' not in src_pruned
    assert 'UF_BODY_ANC_START' in src_pruned

    # 2. Verify GridHeightFieldSDF __ldg() bicubic parity in FP32 (< 1e-5) and FP64 (< 1e-12)
    # Build single-sphere probe at various (x, y) coordinates and check max_penetration against Python ghf.query()
    probe_pts = torch.tensor(
        [[0.23, -0.41, 0.05], [-0.87, 0.64, 0.05], [1.12, -1.05, 0.05], [-0.15, 0.19, 0.05]],
        device='cuda',
        dtype=torch.float64,
    )
    q_py = ghf.query(probe_pts[None, :, :])
    r_probe = 0.10
    pen_py = r_probe - q_py.phi[0]

    sph_graph = _make_single_capsule_graph((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), r_probe)
    w_f64_base = (
        WorldBuilder()
        .add_robot(sph_graph)
        .set_sdf_world(sdf)
        .build(batch=4, dt=1e-6, dtype=torch.float64, speculative_margin=0.05, fast_math=False, workspace_mb=16)
    )
    w_f64_fm = (
        WorldBuilder()
        .add_robot(sph_graph)
        .set_sdf_world(sdf)
        .build(batch=4, dt=1e-6, dtype=torch.float64, speculative_margin=0.05, fast_math=True, workspace_mb=16)
    )
    assert w_f64_base.topology_hash == w_f64_fm.topology_hash, 'FP64 topology_hash must ignore fast_math'

    w_f32_base = (
        WorldBuilder()
        .add_robot(sph_graph)
        .set_sdf_world(sdf)
        .build(batch=4, dt=1e-6, dtype=torch.float32, speculative_margin=0.05, fast_math=False, workspace_mb=16)
    )
    w_f32_fm = (
        WorldBuilder()
        .add_robot(sph_graph)
        .set_sdf_world(sdf)
        .build(batch=4, dt=1e-6, dtype=torch.float32, speculative_margin=0.05, fast_math=True, workspace_mb=16)
    )
    assert w_f32_base.topology_hash != w_f32_fm.topology_hash, 'FP32 fast_math=True must have distinct cache key'

    q_probes_64 = torch.zeros((4, 7), device='cuda', dtype=torch.float64)
    q_probes_64[:, :3] = probe_pts
    q_probes_64[:, 6] = 1.0

    for w_chk, tol in ((w_f64_base, 1e-12), (w_f32_base, 1e-5), (w_f32_fm, 1e-5)):
        w_chk.set_robot_state(q=q_probes_64.to(dtype=w_chk.dtype), qd=torch.zeros((4, 6), device='cuda', dtype=w_chk.dtype))
        w_chk.step(steps=1)
        err = float((w_chk.max_penetration.double() - pen_py).abs().max().item())
        assert err < tol, f'Bicubic __ldg parity failed (dtype={w_chk.dtype}, fm={w_chk.fast_math}): err={err:.3e}'

    w_f64_base.close()
    w_f64_fm.close()
    w_f32_base.close()
    w_f32_fm.close()

    # 3. Cold compile timing & batch=256 Go2 on GridHeightFieldSDF throughput benchmark
    B_bench = 256

    def _bench(wb) -> float:
        wb.step(steps=4)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(25):
            wb.step(steps=4)
            if (k + 1) % 10 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        assert wb.check_finite()
        return (B_bench * 100) / el

    t_c0 = time.perf_counter()
    w_base = (
        WorldBuilder()
        .add_robot(go2_tree)
        .set_sdf_world(sdf)
        .build(batch=B_bench, dt=0.002, dtype=torch.float32, pgs_iters=24, use_cuda_graph=True, fast_math=False, workspace_mb=64)
    )
    t_compile = time.perf_counter() - t_c0
    fps_base = _bench(w_base)
    q_base = w_base.q.clone()
    w_base.close()

    w_fm = (
        WorldBuilder()
        .add_robot(go2_tree)
        .set_sdf_world(sdf)
        .build(batch=B_bench, dt=0.002, dtype=torch.float32, pgs_iters=24, use_cuda_graph=True, fast_math=True, workspace_mb=64)
    )
    fps_fm = _bench(w_fm)

    # Verify fast_math vs standard FP32 trajectory closely agrees on Go2 standing on rough terrain
    diff_go2 = float((q_base - w_fm.q).abs().max().item())
    w_fm.close()
    assert diff_go2 < 5e-3, f'fast_math diverged unexpectedly from FP32 Go2 trajectory: {diff_go2:.3e}'
    assert fps_base > 10_000.0 and fps_fm > 10_000.0

    print(
        f'\n[Test 3 Speed & Bicubic] build={t_compile:.3f}s | '
        f'B={B_bench} Go2-GHF throughput: base={fps_base:,.0f} env-steps/s, '
        f'fast_math={fps_fm:,.0f} env-steps/s | q_diff={diff_go2:.3e}'
    )
