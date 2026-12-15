"""Comprehensive verification & RTX 5060 benchmark suite for the Hybrid Featherstone GPU Engine.

Covers:
  1. Spanning-tree compiler (`compile_articulation_tree`, `ArticulationTree`, `CapsuleColliderSpec`),
     standard archetypes (`build_go2_rigid_quadruped_graph`, `build_rigid_humanoid_graph`), Z2 symmetry,
     fixed-base + prismatic joints, and `is_featherstone_compatible`.
  2. Exact FP64 parity vs `FeatherstoneRefSolver` on Go2, Humanoid, and hybrid `quadruped_flex_spine`:
     - FK `< 1e-12`, RNEA `< 1e-11`, CRBA + sparse L^T D L `< 1e-11`,
       multi-step flat + stairs capsule collision + hybrid beam Schur `< 1e-9`.
  3. Stability & physical fidelity at `dt = 5 ms` (`pgs_iters = 8`, FP32 GPU):
     - Go2 flat & stairs drop (`< 2 mm` penetration, zero bounce, zero NaNs),
     - Exact static friction holding on `20 deg` slope (`mu = 1.0` holds, `mu = 0.2` slides),
     - Humanoid bipedal standing stability.
  4. Hybrid `quadruped_flex_spine` (`24x24` Featherstone Hybrid) parity & live speedup vs maximal-coord
     `FlexGraphGpuSolver` (`84x84`).
  5. `CUDAGraph` exact parity, selective `reset_envs`, per-env `apply_domain_rand`, `set_root_state` /
     `set_joint_state`, and strict `failed_mask` NaN isolation.
  6. Brief (<10s) live RTX 5060 throughput benchmark (`Go2 B=4096, 8192, 16384`, `dt=5ms`, `steps=4`)
     proving >= 100x policy-rate speedup over maximal-coordinate `FlexGraphGpuSolver`.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from flexgraph.featherstone import (
    ArticulationTree,
    CapsuleColliderSpec,
    FeatherstoneGpuSolver,
    FeatherstoneRefSolver,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    build_go2_rigid_quadruped_graph,
    build_rigid_humanoid_graph,
    compile_articulation_tree,
    is_featherstone_compatible,
    is_featherstone_gpu_available,
)
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available
from flexgraph.graph import (
    ActuatorMeta,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
    build_quadruped_flex_spine_graph,
    build_serpworm_graph,
)
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF


requires_cuda_nvrtc = pytest.mark.skipif(
    not is_featherstone_gpu_available(),
    reason='CUDA GPU + bundled NVRTC runtime required',
)


def _make_stairs_world() -> ComposableSDFWorld:
    """Multi-step concrete staircase world engaging both foot spheres and leg/torso capsules."""
    return ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(),
            BoxObstacleSDF(center=(0.18, 0.0, 0.03), half_extents=(0.24, 0.60, 0.03), mat_id=1),
            BoxObstacleSDF(center=(0.46, 0.0, 0.06), half_extents=(0.24, 0.60, 0.06), mat_id=1),
        ]
    )


def _make_slope_world(deg: float = 20.0) -> ComposableSDFWorld:
    """Exact inclined plane tilted by ``deg`` degrees around Y (rising along +X)."""
    return ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=math.tan(math.radians(deg)))])


def _make_fixed_prismatic_graph() -> RigidFlexGraph:
    """Minimal 3-body fixed-base + revolute + prismatic arm with active joint limits."""
    bodies = [
        RigidBodySpec(
            name='base_pedestal',
            mass_kg=5.0,
            inertia_diag=(0.05, 0.05, 0.05),
            rest_pose_7d=(0.0, 0.0, 0.60, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.04,
            com_local=(0.0, 0.0, 0.0),
        ),
        RigidBodySpec(
            name='arm_link',
            mass_kg=1.2,
            inertia_diag=(0.01, 0.01, 0.004),
            rest_pose_7d=(0.0, 0.0, 0.60, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.03,
            com_local=(0.12, 0.0, 0.0),
        ),
        RigidBodySpec(
            name='slider_tip',
            mass_kg=0.5,
            inertia_diag=(0.002, 0.002, 0.002),
            rest_pose_7d=(0.25, 0.0, 0.60, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.025,
            com_local=(0.0, 0.0, 0.0),
        ),
    ]
    actuators = [
        ActuatorMeta(
            name='shoulder_rev',
            act_type='joint',
            segment_norm=0.5,
            side=0.0,
            min_cmd=-0.6,
            max_cmd=0.6,
            anchor_local=(0.0, 0.0, 0.0),
            axis_local=(0.0, 1.0, 0.0),
            body_id=0,
            dof_role='revolute',
        ),
        ActuatorMeta(
            name='tip_slider',
            act_type='joint',
            segment_norm=1.0,
            side=0.0,
            min_cmd=-0.05,
            max_cmd=0.12,
            anchor_local=(0.25, 0.0, 0.0),
            axis_local=(1.0, 0.0, 0.0),
            body_id=1,
            dof_role='prismatic',
        ),
    ]
    joints = [
        JointEdgeSpec(
            name='shoulder_rev',
            body_a=0,
            body_b=1,
            joint_type='connector_revolute',
            anchor_a=(0.0, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, 1.0, 0.0),
            actuator_idx=0,
            kp=30.0,
            kd=1.0,
            tau_max=20.0,
            omega_max=15.0,
            limits=(-0.45, 0.45),
            implicit_coupling=True,
        ),
        JointEdgeSpec(
            name='tip_slider',
            body_a=1,
            body_b=2,
            joint_type='prismatic',
            anchor_a=(0.25, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(1.0, 0.0, 0.0),
            actuator_idx=1,
            kp=40.0,
            kd=1.5,
            tau_max=25.0,
            omega_max=5.0,
            limits=(-0.03, 0.08),
            implicit_coupling=True,
        ),
    ]
    return RigidFlexGraph(
        name='fixed_rev_pris_arm',
        bodies=bodies,
        beams=[],
        joints=joints,
        tendons=[],
        contact_sites=[],
        actuators=actuators,
        metadata={
            'capsule_colliders': [
                CapsuleColliderSpec(
                    body_id=2,
                    p_a=(0.0, 0.0, 0.0),
                    p_b=(0.0, 0.0, 0.0),
                    radius_m=0.025,
                    mu=0.8,
                    is_foot=True,
                    name='tip_ball',
                )
            ]
        },
    )


# ---------------------------------------------------------------------------
# 1. Spanning-Tree Compiler & Standard Rigid Archetypes
# ---------------------------------------------------------------------------
def test_go2_archetype_specs_and_symmetry() -> None:
    g = build_go2_rigid_quadruped_graph()
    ok, reason = is_featherstone_compatible(g)
    assert ok, f'Go2 must be Featherstone-compatible, got: {reason}'

    tree = compile_articulation_tree(g)
    assert isinstance(tree, ArticulationTree)
    assert tree.n_bodies == 13
    assert tree.n_beams == 0
    assert not tree.has_beams
    assert tree.n_q == 19
    assert tree.n_v == 18
    assert tree.n_act == 12
    assert tree.n_feet == 4
    assert tree.n_colliders == 13
    assert tree.nnz_ltdl == 99

    total_mass = sum(tree.mass)
    assert 14.5 <= total_mass <= 15.5, f'Unexpected Go2 total mass: {total_mass}'

    # Standing FK check: torso z ~ 0.32-0.34 m and all 4 feet cleanly touching z = 0
    ref = FeatherstoneRefSolver(g, ComposableSDFWorld(primitives=[HeightFieldSDF()]), dt=0.005)
    fk = ref.fk(ref.q, ref.qd)
    z_torso = float(fk['p_w'][0][2])
    assert 0.30 <= z_torso <= 0.36, f'Unexpected Go2 standing height: {z_torso}'

    foot_positions = {}
    for cid in tree.foot_collider_ids:
        col = tree.colliders[cid]
        assert col.is_sphere
        assert abs(col.radius_m - 0.022) < 1e-9
        assert abs(col.mu - 1.0) < 1e-9
        pa_w = fk['p_w'][col.body_id] + fk['R_w'][col.body_id] @ torch.tensor(col.p_a, dtype=torch.float64)
        z_bottom = float(pa_w[2]) - col.radius_m
        assert abs(z_bottom) < 1e-12, f'Foot {col.name} not touching z=0: {z_bottom}'
        foot_positions[col.name] = pa_w.numpy()

    # Exact Z2 bilateral symmetry (FL <-> FR and RL <-> RR)
    for l_name, r_name in (('FL_foot', 'FR_foot'), ('RL_foot', 'RR_foot')):
        pl, pr = foot_positions[l_name], foot_positions[r_name]
        assert abs(pl[0] - pr[0]) < 1e-12
        assert abs(pl[1] + pr[1]) < 1e-12
        assert abs(pl[2] - pr[2]) < 1e-12
        assert abs(abs(pl[1]) - 0.142) < 1e-6

    # Torque limits: hip/thigh = 23.7 N*m, calf = 35.5 N*m
    for a_idx, aname in enumerate(tree.act_names):
        tb = tree.body_of_act[a_idx]
        expected_tau = 35.5 if 'calf' in aname else 23.7
        assert abs(tree.tau_max[tb] - expected_tau) < 1e-9

    # RNEA-CRBA exact identity check on FP64 ref solver
    q = ref.q.clone()
    qd = torch.linspace(-0.4, 0.4, tree.n_v, dtype=torch.float64)
    qdd = torch.linspace(0.5, -0.5, tree.n_v, dtype=torch.float64)
    fk_d = ref.fk(q, qd)
    c_bias = ref.rnea(q, qd, fk=fk_d)
    tau_full = ref.rnea(q, qd, qdd=qdd, fk=fk_d)
    M = ref.crba(q, fk=fk_d)
    assert torch.allclose(M, M.T, atol=1e-13)
    assert (tau_full - (M @ qdd + c_bias)).abs().max().item() < 1e-12


def test_humanoid_archetypes_and_compatibility() -> None:
    # 12-DoF (legs only) and 18-DoF (legs + waist/arms) humanoids
    for include_arms, exp_nv, exp_nact in ((False, 18, 12), (True, 24, 18)):
        gh = build_rigid_humanoid_graph(include_arms=include_arms)
        ok, _ = is_featherstone_compatible(gh)
        assert ok
        th = compile_articulation_tree(gh)
        assert th.n_v == exp_nv
        assert th.n_act == exp_nact
        assert th.n_feet == 4  # L/R heel + toe pads
        ref = FeatherstoneRefSolver(gh, ComposableSDFWorld(primitives=[HeightFieldSDF()]), dt=0.005)
        fk = ref.fk(ref.q, ref.qd)
        for cid in th.foot_collider_ids:
            col = th.colliders[cid]
            pa_w = fk['p_w'][col.body_id] + fk['R_w'][col.body_id] @ torch.tensor(col.p_a, dtype=torch.float64)
            assert abs(float(pa_w[2]) - col.radius_m) < 1e-9

    # Hybrid flexible-spine quadruped compiles cleanly with 2 cross-tree beams
    g_flex = build_quadruped_flex_spine_graph()
    ok_f, _ = is_featherstone_compatible(g_flex)
    assert ok_f
    t_flex = compile_articulation_tree(g_flex)
    assert t_flex.n_bodies == 14
    assert t_flex.n_v == 24
    assert t_flex.n_beams == 2
    assert t_flex.has_beams

    # Tendon-driven SerpWorm must cleanly report incompatibility
    g_sw = build_serpworm_graph()
    ok_sw, reason_sw = is_featherstone_compatible(g_sw)
    assert not ok_sw
    assert 'tendon' in reason_sw.lower()


# ---------------------------------------------------------------------------
# 2. Exact FP64 Parity vs FeatherstoneRefSolver
# ---------------------------------------------------------------------------
@requires_cuda_nvrtc
def test_fp64_parity_go2_diagnostics_and_flat_contact() -> None:
    g = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    ref = FeatherstoneRefSolver(g, w, dt=0.005, pgs_iters=8)
    gpu = FeatherstoneGpuSolver(g, w, batch=2, dt=0.005, dtype=torch.float64, pgs_iters=8)

    # Perturbed state with non-zero linear, angular, and joint velocities
    q0 = ref.q.clone()
    q0[2] += 0.015
    q0[7:] += torch.linspace(-0.08, 0.08, gpu.n_act, dtype=torch.float64)
    qd0 = torch.linspace(-0.35, 0.35, gpu.n_v, dtype=torch.float64)
    ref.q.copy_(q0)
    ref.qd.copy_(qd0)
    gpu.q[:] = q0[None]
    gpu.qd[:] = qd0[None]
    gpu.sync_fk()

    rhs = torch.linspace(-1.5, 2.5, gpu.n_v, dtype=torch.float64)
    diag = gpu.eval_diagnostics(rhs=rhs)
    fk_r = ref.fk(q0, qd0)
    c_r = ref.rnea(q0, qd0, fk=fk_r)
    M_r = ref.crba(q0, fk=fk_r)
    sol_r = torch.linalg.solve(M_r, rhs)

    x_err = (diag['x'][0].cpu() - fk_r['x_graph']).abs().max().item()
    v_err = (diag['v'][0].cpu() - fk_r['v_graph']).abs().max().item()
    c_err = (diag['c_bias'][0].cpu() - c_r).abs().max().item()
    m_err = (diag['M'][0].cpu() - M_r).abs().max().item()
    s_err = (diag['solve'][0].cpu() - sol_r).abs().max().item()
    assert x_err < 1e-12, f'Go2 FK x_err={x_err}'
    assert v_err < 1e-12, f'Go2 FK v_err={v_err}'
    assert c_err < 1e-11, f'Go2 RNEA c_err={c_err}'
    assert m_err < 1e-11, f'Go2 CRBA M_err={m_err}'
    assert s_err < 1e-11, f'Go2 LTDL solve_err={s_err}'

    # 20-step contact drop parity
    tgt = gpu.act_default.cpu().clone()
    tgt[1] += 0.12
    tgt[2] -= 0.12
    tgt[4] -= 0.10
    for _ in range(20):
        ref.step(tgt, steps=1)
    gpu.step(tgt, steps=20)
    torch.cuda.synchronize()

    assert not bool(gpu.failed_mask.any().item())
    assert (gpu.q[0].cpu() - ref.q).abs().max().item() < 1e-9
    assert (gpu.qd[0].cpu() - ref.qd).abs().max().item() < 1e-9
    assert (gpu.x[0].cpu() - ref.x).abs().max().item() < 1e-9
    assert (gpu.v[0].cpu() - ref.v).abs().max().item() < 1e-9
    assert (gpu.joint_torque[0].cpu() - ref.joint_torque).abs().max().item() < 1e-9
    assert (gpu.foot_contact_forces[0].cpu() - ref.foot_contact_forces).abs().max().item() < 1e-9
    assert (gpu.body_contact_forces[0].cpu() - ref.body_contact_forces).abs().max().item() < 1e-9
    gpu.close()


@requires_cuda_nvrtc
def test_fp64_parity_go2_stairs_capsule_collision() -> None:
    g = build_go2_rigid_quadruped_graph()
    w = _make_stairs_world()
    ref = FeatherstoneRefSolver(g, w, dt=0.005, pgs_iters=8)
    gpu = FeatherstoneGpuSolver(g, w, batch=2, dt=0.005, dtype=torch.float64, pgs_iters=8)

    # Position Go2 straddling the stair riser so feet + leg/torso capsules collide with step corners
    q0 = ref.q.clone()
    q0[0] = 0.06
    q0[2] = 0.25  # lowered slightly to trigger both foot spheres and leg/torso capsules
    ref.q.copy_(q0)
    gpu.q[:] = q0[None]
    gpu.sync_fk()

    tgt = gpu.act_default.cpu().clone()
    for _ in range(20):
        ref.step(tgt, steps=1)
    gpu.step(tgt, steps=20)
    torch.cuda.synchronize()

    assert not bool(gpu.failed_mask.any().item())
    # Confirm actual multi-body contact occurred
    assert float(ref.body_contact_forces.abs().sum().item()) > 10.0
    assert (gpu.q[0].cpu() - ref.q).abs().max().item() < 1e-9
    assert (gpu.qd[0].cpu() - ref.qd).abs().max().item() < 1e-9
    assert (gpu.foot_contact_forces[0].cpu() - ref.foot_contact_forces).abs().max().item() < 1e-9
    assert (gpu.body_contact_forces[0].cpu() - ref.body_contact_forces).abs().max().item() < 1e-9
    gpu.close()


@requires_cuda_nvrtc
def test_fp64_parity_humanoid() -> None:
    gh = build_rigid_humanoid_graph(include_arms=False)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    ref = FeatherstoneRefSolver(gh, w, dt=0.005, pgs_iters=8)
    gpu = FeatherstoneGpuSolver(gh, w, batch=2, dt=0.005, dtype=torch.float64, pgs_iters=8)

    q0 = ref.q.clone()
    q0[2] += 0.01
    qd0 = torch.linspace(-0.2, 0.2, gpu.n_v, dtype=torch.float64)
    ref.q.copy_(q0)
    ref.qd.copy_(qd0)
    gpu.q[:] = q0[None]
    gpu.qd[:] = qd0[None]
    gpu.sync_fk()

    rhs = torch.linspace(0.5, 1.5, gpu.n_v, dtype=torch.float64)
    diag = gpu.eval_diagnostics(rhs=rhs)
    fk_r = ref.fk(q0, qd0)
    c_r = ref.rnea(q0, qd0, fk=fk_r)
    M_r = ref.crba(q0, fk=fk_r)
    sol_r = torch.linalg.solve(M_r, rhs)

    assert (diag['x'][0].cpu() - fk_r['x_graph']).abs().max().item() < 1e-12
    assert (diag['v'][0].cpu() - fk_r['v_graph']).abs().max().item() < 1e-12
    assert (diag['c_bias'][0].cpu() - c_r).abs().max().item() < 1e-11
    assert (diag['M'][0].cpu() - M_r).abs().max().item() < 1e-11
    assert (diag['solve'][0].cpu() - sol_r).abs().max().item() < 1e-11

    tgt = gpu.act_default.cpu().clone()
    for _ in range(15):
        ref.step(tgt, steps=1)
    gpu.step(tgt, steps=15)
    torch.cuda.synchronize()

    assert not bool(gpu.failed_mask.any().item())
    assert (gpu.q[0].cpu() - ref.q).abs().max().item() < 1e-9
    assert (gpu.qd[0].cpu() - ref.qd).abs().max().item() < 1e-9
    assert (gpu.foot_contact_forces[0].cpu() - ref.foot_contact_forces).abs().max().item() < 1e-9
    gpu.close()


@requires_cuda_nvrtc
def test_fp64_parity_hybrid_flex_spine() -> None:
    g = build_quadruped_flex_spine_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    ref = FeatherstoneRefSolver(g, w, dt=0.002, pgs_iters=8)
    gpu = FeatherstoneGpuSolver(g, w, batch=2, dt=0.002, dtype=torch.float64, pgs_iters=8)

    rhs = torch.linspace(-1.0, 2.0, gpu.n_v, dtype=torch.float64)
    diag = gpu.eval_diagnostics(rhs=rhs)
    fk_r = ref.fk(ref.q, ref.qd)
    c_r = ref.rnea(ref.q, ref.qd, fk=fk_r)
    M_r = ref.crba(ref.q, fk=fk_r)
    sol_r = torch.linalg.solve(M_r, rhs)

    assert (diag['x'][0].cpu() - fk_r['x_graph']).abs().max().item() < 1e-12
    assert (diag['c_bias'][0].cpu() - c_r).abs().max().item() < 1e-11
    assert (diag['M'][0].cpu() - M_r).abs().max().item() < 1e-11
    # Note: shin inertia ~5e-5 gives ||sol_r||_inf ~ 4e4, so check relative error (< 1e-12)
    sol_rel_err = (diag['solve'][0].cpu() - sol_r).abs().max().item() / max(float(sol_r.abs().max().item()), 1.0)
    assert sol_rel_err < 1e-12, f'FlexSpine LTDL rel err={sol_rel_err}'

    tgt = gpu.act_default.cpu().clone()
    tgt[0] += 0.10
    for _ in range(15):
        ref.step(tgt, steps=1)
    gpu.step(tgt, steps=15)
    torch.cuda.synchronize()

    assert not bool(gpu.failed_mask.any().item())
    # Exact parity on generalized coords AND interior flexible-beam SE(3) nodes
    assert (gpu.q[0].cpu() - ref.q).abs().max().item() < 1e-9
    assert (gpu.qd[0].cpu() - ref.qd).abs().max().item() < 1e-9
    assert (gpu.x[0].cpu() - ref.x).abs().max().item() < 1e-9
    assert (gpu.foot_contact_forces[0].cpu() - ref.foot_contact_forces).abs().max().item() < 1e-9
    gpu.close()


@requires_cuda_nvrtc
def test_fixed_base_and_prismatic_joint_parity() -> None:
    g = _make_fixed_prismatic_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    tree = compile_articulation_tree(g)
    assert tree.joint_type[0] == JOINT_FIXED
    assert tree.joint_type[1] == JOINT_REVOLUTE
    assert tree.joint_type[2] == JOINT_PRISMATIC
    assert tree.n_q == 2 and tree.n_v == 2 and tree.n_act == 2

    ref = FeatherstoneRefSolver(g, w, dt=0.005, pgs_iters=8)
    gpu = FeatherstoneGpuSolver(g, w, batch=2, dt=0.005, dtype=torch.float64, pgs_iters=8)

    # Command beyond joint limits so unilateral PGS joint limits actively engage
    tgt = torch.tensor([0.70, 0.15], dtype=torch.float64)
    for _ in range(30):
        ref.step(tgt, steps=1)
    gpu.step(tgt, steps=30)
    torch.cuda.synchronize()

    assert not bool(gpu.failed_mask.any().item())
    assert (gpu.q[0].cpu() - ref.q).abs().max().item() < 1e-9
    assert (gpu.qd[0].cpu() - ref.qd).abs().max().item() < 1e-9
    # Verify limits enforced cleanly
    assert float(gpu.q[0, 0].item()) <= 0.45 + 5e-3
    assert float(gpu.q[0, 1].item()) <= 0.08 + 5e-3
    gpu.close()


# ---------------------------------------------------------------------------
# 3. Stability, Contact Drop, Stairs & 20-deg Static Friction at dt = 5 ms
# ---------------------------------------------------------------------------
@requires_cuda_nvrtc
def test_go2_stability_flat_and_stairs_dt5ms() -> None:
    g = build_go2_rigid_quadruped_graph()
    tree = compile_articulation_tree(g)
    mg = sum(tree.mass) * 9.81

    # A. Flat floor drop from +3 cm clearance for 1.0 s (200 steps @ dt = 5 ms)
    w_flat = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    s_flat = FeatherstoneGpuSolver(g, w_flat, batch=16, dt=0.005, dtype=torch.float32, pgs_iters=8)
    s_flat.q[:, 2] += 0.03
    s_flat.sync_fk()
    s_flat.step(steps=200)
    torch.cuda.synchronize()

    assert int(s_flat.failed_mask.sum().item()) == 0
    assert torch.isfinite(s_flat.q).all() and torch.isfinite(s_flat.qd).all()
    # Upright torso & settled zero bounce
    z_settled = float(s_flat.q[0, 2].item())
    vz_settled = abs(float(s_flat.v[0, 0, 2].item()))
    assert 0.25 <= z_settled <= 0.36, f'Unexpected settled torso height: {z_settled}'
    assert vz_settled < 0.02, f'Unexpected residual bounce vz={vz_settled}'
    # Foot penetration < 2 mm
    min_foot_bottom = float('inf')
    for cid in tree.foot_collider_ids:
        col = tree.colliders[cid]
        gb = tree.tree_to_graph_body[col.body_id]
        p_b = s_flat.x[0, gb, :3].cpu().numpy()
        q_b = s_flat.x[0, gb, 3:7].cpu().numpy()
        # Rotate local foot offset
        x, y, z, wq = q_b
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*wq), 2*(x*z + y*wq)],
            [2*(x*y + z*wq), 1 - 2*(x*x + z*z), 2*(y*z - x*wq)],
            [2*(x*z - y*wq), 2*(y*z + x*wq), 1 - 2*(x*x + y*y)],
        ])
        pf = p_b + R @ np.asarray(col.p_a)
        min_foot_bottom = min(min_foot_bottom, float(pf[2]) - col.radius_m)
    assert min_foot_bottom > -0.002, f'Flat floor foot penetration > 2 mm: {min_foot_bottom * 1000:.3f} mm'
    # Total vertical ground reaction force across all body contacts balances mg
    fz_samples = []
    for _ in range(40):
        s_flat.step(steps=1)
        fz_samples.append(float(s_flat.body_contact_forces[0, :, 2].sum().item()))
    fz_avg = sum(fz_samples) / len(fz_samples)
    assert abs(fz_avg - mg) / mg < 0.03, f'Average ground reaction {fz_avg:.2f} N != mg {mg:.2f} N'
    s_flat.close()

    # B. Stairs drop for 1.2 s (240 steps @ dt = 5 ms): soft kp=25 legs pitch passively onto the step, then settle
    w_stairs = _make_stairs_world()
    s_st = FeatherstoneGpuSolver(g, w_stairs, batch=8, dt=0.005, dtype=torch.float32, pgs_iters=8)
    s_st.q[:, 0] = 0.05
    s_st.q[:, 2] += 0.06  # drop cleanly onto stair edge
    s_st.sync_fk()
    s_st.step(steps=240)
    torch.cuda.synchronize()

    assert int(s_st.failed_mask.sum().item()) == 0
    assert torch.isfinite(s_st.q).all() and torch.isfinite(s_st.qd).all()
    # Check foot penetration into stair SDF < 2 mm
    worst_stair_pen = 0.0
    for cid in tree.foot_collider_ids:
        col = tree.colliders[cid]
        gb = tree.tree_to_graph_body[col.body_id]
        p_b = s_st.x[0, gb, :3].cpu().numpy()
        q_b = s_st.x[0, gb, 3:7].cpu().numpy()
        x, y, z, wq = q_b
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*wq), 2*(x*z + y*wq)],
            [2*(x*y + z*wq), 1 - 2*(x*x + z*z), 2*(y*z - x*wq)],
            [2*(x*z - y*wq), 2*(y*z + x*wq), 1 - 2*(x*x + y*y)],
        ])
        pf = torch.tensor(p_b + R @ np.asarray(col.p_a), dtype=torch.float64)[None]
        phi = float(w_stairs.query(pf).phi[0].item())
        pen = col.radius_m - phi
        worst_stair_pen = max(worst_stair_pen, pen)
    assert worst_stair_pen < 0.002, f'Stairs foot penetration > 2 mm: {worst_stair_pen * 1000:.3f} mm'
    assert abs(float(s_st.v[0, 0, 2].item())) < 0.02, 'Go2 did not settle on stairs'
    s_st.close()


@requires_cuda_nvrtc
def test_go2_static_friction_20deg_slope_dt5ms() -> None:
    slope_deg = 20.0
    theta = math.radians(slope_deg)
    w_slope = _make_slope_world(slope_deg)

    # Rotate robot frame by -theta around Y so its body-Z aligns with the 20 deg slope normal
    # (for HeightFieldSDF(slope_x=tan(theta)), z_surf = tan(theta)*x, normal = (-sin(theta), 0, cos(theta)))
    half = -0.5 * theta
    q_tilt = torch.tensor([0.0, math.sin(half), 0.0, math.cos(half)], dtype=torch.float32)

    # 1. High friction mu = 1.0 > tan(20 deg) = 0.364 -> rock-solid static hold!
    g_hold = build_go2_rigid_quadruped_graph(kp=250.0, kd=10.0, foot_mu=1.0)
    mg = sum(compile_articulation_tree(g_hold).mass) * 9.81
    s_hold = FeatherstoneGpuSolver(g_hold, w_slope, batch=8, dt=0.005, dtype=torch.float32, pgs_iters=8)
    z0 = float(s_hold.q[0, 2].item())
    # Place torso at distance z0 along slope normal from origin
    pos_init = torch.tensor([-z0 * math.sin(theta), 0.0, z0 * math.cos(theta)], dtype=torch.float32)
    s_hold.set_root_state(pos=pos_init, quat_xyzw=q_tilt)
    p_start = s_hold.q[0, :3].cpu().clone()

    # Settle elastic leg deflection (0.25 s), then verify zero static-friction creep over 0.75 s
    s_hold.step(steps=50)
    p_settled = s_hold.q[0, :3].cpu().clone()
    s_hold.step(steps=150)
    torch.cuda.synchronize()

    assert int(s_hold.failed_mask.sum().item()) == 0
    p_end = s_hold.q[0, :3].cpu()
    t_dir = torch.tensor([math.cos(theta), 0.0, math.sin(theta)], dtype=torch.float32)
    tan_drift = abs(float(torch.dot(p_end - p_settled, t_dir).item()))
    lin_speed = float(s_hold.v[0, 0, :3].norm().item())
    f_world = s_hold.foot_contact_forces[0].sum(dim=0).cpu()
    assert tan_drift < 0.003, f'Go2 crept down 20 deg slope with mu=1.0: drift={tan_drift:.4f} m'
    assert lin_speed < 0.01, f'Go2 still moving on 20 deg slope: speed={lin_speed:.4f} m/s'
    # Static equilibrium: total ground reaction balances gravity [0, 0, +mg]
    assert abs(float(f_world[2].item()) - mg) / mg < 0.03
    assert abs(float(f_world[0].item())) / mg < 0.03
    s_hold.close()

    # 2. Low friction mu = 0.20 < tan(20 deg) = 0.364 -> must slide downslope!
    g_slide = build_go2_rigid_quadruped_graph(kp=250.0, kd=10.0, foot_mu=0.20)
    s_slide = FeatherstoneGpuSolver(g_slide, w_slope, batch=4, dt=0.005, dtype=torch.float32, pgs_iters=8)
    s_slide.set_root_state(pos=pos_init, quat_xyzw=q_tilt)
    s_slide.step(steps=150)
    torch.cuda.synchronize()
    assert int(s_slide.failed_mask.sum().item()) == 0
    downslope_disp = -float(torch.dot(s_slide.q[0, :3].cpu() - p_start, t_dir).item())
    assert downslope_disp > 0.20, f'Expected Go2 to slide at mu=0.20 < tan(20 deg), got disp={downslope_disp:.3f} m'
    s_slide.close()


@requires_cuda_nvrtc
def test_humanoid_standing_stability_dt5ms() -> None:
    gh = build_rigid_humanoid_graph(include_arms=False)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    s = FeatherstoneGpuSolver(gh, w, batch=16, dt=0.005, dtype=torch.float32, pgs_iters=8)
    s.step(steps=100)  # 0.5 s
    torch.cuda.synchronize()
    assert int(s.failed_mask.sum().item()) == 0
    assert torch.isfinite(s.q).all() and torch.isfinite(s.qd).all()
    assert float(s.q[0, 2].item()) > 0.65
    s.close()


# ---------------------------------------------------------------------------
# 4. Hybrid Flex-Spine Parity vs Maximal-Coord FlexGraphGpuSolver + Speedup
# ---------------------------------------------------------------------------
@requires_cuda_nvrtc
def test_hybrid_flex_spine_vs_maximal_coord_and_speedup() -> None:
    if not is_gpu_nvrtc_available():
        pytest.skip('FlexGraphGpuSolver NVRTC not available')

    g = build_quadruped_flex_spine_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    # Compare 0.10 s drop trajectories: 24x24 Featherstone Hybrid vs 84x84 Maximal-Coord
    s_fs = FeatherstoneGpuSolver(g, w, batch=2, dt=0.002, dtype=torch.float64, pgs_iters=8)
    s_mc = FlexGraphGpuSolver(g, w, batch=2, dt=0.001, dtype=torch.float64)

    # Also verify FP32 hybrid flex_spine (elements_per_spine=4) matches FP64 with zero drift/crash
    # and handles max_contacts < FS_FAST_C overflow cleanly (regression for #147).
    g_ne4 = build_quadruped_flex_spine_graph(elements_per_spine=4)
    ref_ne4 = FeatherstoneRefSolver(g_ne4, w, dt=0.002, pgs_iters=8)
    for _ in range(50):
        ref_ne4.step(ref_ne4.act_target, steps=1)
    s_fp32 = FeatherstoneGpuSolver(g_ne4, w, batch=4, dt=0.002, dtype=torch.float32, pgs_iters=8)
    for _ in range(5):
        s_fp32.step(steps=10)
    torch.cuda.synchronize()
    assert int(s_fp32.failed_mask.sum().item()) == 0
    assert (s_fp32.q[0].cpu().double() - ref_ne4.q).abs().max().item() < 1e-4
    s_fp32.close()

    s_ovf = FeatherstoneGpuSolver(g_ne4, w, batch=4, dt=0.002, dtype=torch.float32, max_contacts=2)
    s_ovf.step(steps=50)
    torch.cuda.synchronize()
    assert int(s_ovf.failed_mask.sum().item()) == 0
    s_ovf.close()

    s_fs.step(steps=50)   # 0.10 s
    s_mc.step(steps=100)  # 0.10 s
    torch.cuda.synchronize()

    assert not bool(s_fs.failed_mask.any().item())
    assert not bool(s_mc.failed_mask.any().item())

    # Compare front torso (body 0), rear torso (body 1), and interior spine beam nodes
    z_front_fs, z_rear_fs = float(s_fs.x[0, 0, 2].item()), float(s_fs.x[0, 1, 2].item())
    z_front_mc, z_rear_mc = float(s_mc.x[0, 0, 2].item()), float(s_mc.x[0, 1, 2].item())
    assert abs(z_front_fs - z_front_mc) < 0.025, f'Front torso z mismatch: FS={z_front_fs:.4f} vs MC={z_front_mc:.4f}'
    assert abs(z_rear_fs - z_rear_mc) < 0.025, f'Rear torso z mismatch: FS={z_rear_fs:.4f} vs MC={z_rear_mc:.4f}'

    # Interior flexible beam nodes must stay between front and rear torso heights and finite
    beam_z_fs = s_fs.x[0, s_fs.P :, 2].cpu()
    beam_z_mc = s_mc.x[0, s_mc.P :, 2].cpu()
    assert torch.isfinite(beam_z_fs).all()
    assert (beam_z_fs - beam_z_mc).abs().max().item() < 0.03
    s_fs.close()

    # Brief live RTX 5060 speedup ratio on hybrid quadruped_flex_spine (B=4096, 20 ms policy step)
    B = 4096
    fs_fast = FeatherstoneGpuSolver(g, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8, use_cuda_graph=True)
    mc_fast = FlexGraphGpuSolver(g, w, batch=B, dt=0.001, dtype=torch.float32, use_cuda_graph=True)

    for _ in range(5):
        fs_fast.step(steps=4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        fs_fast.step(steps=4)
    torch.cuda.synchronize()
    fs_pol_s = B * 40 / (time.perf_counter() - t0)

    for _ in range(2):
        mc_fast.step(steps=20)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(5):
        mc_fast.step(steps=20)
    torch.cuda.synchronize()
    mc_pol_s = B * 5 / (time.perf_counter() - t1)

    speedup = fs_pol_s / mc_pol_s
    print(
        f'\n[FlexSpine Hybrid 24x24 vs Maximal 84x84 @ B={B}] '
        f'FS={fs_pol_s:,.0f} pol/s | MC={mc_pol_s:,.0f} pol/s | speedup={speedup:.1f}x'
    )
    assert int(fs_fast.failed_mask.sum().item()) == 0
    assert speedup >= 20.0, f'Expected >=20x hybrid speedup on FlexSpine, got {speedup:.1f}x'
    fs_fast.close()


# ---------------------------------------------------------------------------
# 5. CUDAGraph Parity, Selective Reset, Domain Rand & failed_mask Isolation
# ---------------------------------------------------------------------------
@requires_cuda_nvrtc
def test_cuda_graph_dr_reset_and_failed_mask_isolation() -> None:
    g = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    B = 32

    # A. CUDAGraph exact parity vs eager execution
    s_eager = FeatherstoneGpuSolver(g, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8, use_cuda_graph=False)
    s_graph = FeatherstoneGpuSolver(g, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8, use_cuda_graph=True)

    tgt = s_eager.act_default[None].expand(B, -1).clone()
    tgt[:, 1] += 0.12
    for _ in range(10):
        s_eager.step(tgt, steps=4)
        s_graph.step(tgt, steps=4)
    torch.cuda.synchronize()

    assert (s_eager.q - s_graph.q).abs().max().item() < 1e-6
    assert (s_eager.qd - s_graph.qd).abs().max().item() < 1e-5
    assert (s_eager.foot_contact_forces - s_graph.foot_contact_forces).abs().max().item() < 1e-4

    # B. Selective reset_envs(mask) resets ONLY masked envs
    q_before = s_eager.q.clone()
    mask = torch.zeros(B, device='cuda', dtype=torch.bool)
    mask[:8] = True
    s_eager.reset_envs(mask)
    torch.cuda.synchronize()
    assert (s_eager.q[:8] - s_eager.q_default[None]).abs().max().item() < 1e-6
    assert (s_eager.q[8:] - q_before[8:]).abs().max().item() == 0.0

    # C. Per-env apply_domain_rand affects ONLY masked envs (1.5x mass -> 1.5x support force)
    g_dr = build_go2_rigid_quadruped_graph(kp=80.0, kd=3.0)
    s_dr = FeatherstoneGpuSolver(g_dr, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8)
    dr_mask = torch.zeros(B, device='cuda', dtype=torch.bool)
    dr_mask[16:] = True
    s_dr.apply_domain_rand(dr_mask, mass_scale=1.5, mu_scale=0.9, kp_scale=1.2, kd_scale=1.1)
    assert float(s_dr.st_dr_mass_scale[0].item()) == 1.0
    assert abs(float(s_dr.st_dr_mass_scale[20].item()) - 1.5) < 1e-6
    s_dr.step(steps=200)
    torch.cuda.synchronize()
    fz_base = float(s_dr.foot_contact_forces[0, :, 2].sum().item())
    fz_heavy = float(s_dr.foot_contact_forces[20, :, 2].sum().item())
    assert abs(fz_heavy / fz_base - 1.5) < 0.04, f'DR mass_scale failed: {fz_heavy:.2f} vs 1.5*{fz_base:.2f}'

    # D. Strict failed_mask isolation: injecting NaN into env 0 freezes env 0 without harming siblings
    s_iso = FeatherstoneGpuSolver(g, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8)
    s_ctrl = FeatherstoneGpuSolver(g, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8)
    s_iso.q[0, 2] = float('nan')
    s_iso.step(steps=8)
    s_ctrl.step(steps=8)
    torch.cuda.synchronize()

    assert bool(s_iso.failed_mask[0].item()) is True
    assert bool(s_iso.failed.item()) is True
    assert int(s_iso.failed_mask[1:].sum().item()) == 0
    assert torch.isfinite(s_iso.q[1:]).all() and torch.isfinite(s_iso.qd[1:]).all()
    assert (s_iso.q[1:] - s_ctrl.q[1:]).abs().max().item() == 0.0

    # Selective reset clears failed_mask[0] cleanly
    clr = torch.zeros(B, device='cuda', dtype=torch.bool)
    clr[0] = True
    s_iso.reset_envs(clr)
    torch.cuda.synchronize()
    assert bool(s_iso.failed_mask[0].item()) is False
    assert bool(s_iso.failed.item()) is False

    # set_joint_state + sync_fk smoke test
    j_custom = s_iso.act_default.clone()
    j_custom[0] = 0.25
    s_iso.set_joint_state(position=j_custom, env_ids=[0, 1])
    torch.cuda.synchronize()
    assert abs(float(s_iso.joint_pos[0, 0].item()) - 0.25) < 1e-6
    assert abs(float(s_iso.joint_pos[2, 0].item()) - float(s_iso.act_default[0].item())) < 1e-6

    # Zero-sync masked-length apply_domain_rand (#158 bug #4)
    dr_vec_mask = torch.zeros(B, device='cuda', dtype=torch.bool)
    dr_vec_mask[:8] = True
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        s_iso.apply_domain_rand(dr_vec_mask, mass_scale=torch.full((8,), 1.35, device='cuda'))
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)
    torch.cuda.synchronize()
    assert abs(float(s_iso.st_dr_mass_scale[0].item()) - 1.35) < 1e-6
    assert abs(float(s_iso.st_dr_mass_scale[8].item()) - 1.0) < 1e-6

    s_eager.close()
    s_graph.close()
    s_dr.close()
    s_iso.close()
    s_ctrl.close()


@requires_cuda_nvrtc
def test_audit_regressions_armature_restitution_unbound_and_qfs_lim() -> None:
    """Regressions for audit findings #158 (#1-#4) and #161 (#5)."""
    w_zero_g = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, 0.0))
    w_flat = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    # 1. Armature included in momentum RHS -> zero artificial damping (#158 #1)
    g_rot = RigidFlexGraph(
        name='armature_rotor',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=1.0, inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=True,
                collision_radius_m=0.0, com_local=(0.0, 0.0, 0.0),
            ),
            RigidBodySpec(
                name='rotor', mass_kg=1.0, inertia_diag=(0.02, 0.02, 0.02),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False,
                collision_radius_m=0.0, com_local=(0.0, 0.0, 0.0),
            ),
        ],
        beams=[], tendons=[], contact_sites=[], actuators=[],
        joints=[
            JointEdgeSpec(
                name='hinge', body_a=0, body_b=1, joint_type='connector_revolute',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0), actuator_idx=-1,
                kp=0.0, kd=0.0, tau_max=0.0, omega_max=0.0, limits=None, implicit_coupling=True,
            )
        ],
        gravity=(0.0, 0.0, 0.0),
        metadata={'default_armature': 0.02},
    )
    t_rot = compile_articulation_tree(g_rot)
    ref_rot = FeatherstoneRefSolver(t_rot, w_zero_g, dt=0.005, pgs_iters=8)
    gpu_rot = FeatherstoneGpuSolver(t_rot, w_zero_g, batch=2, dt=0.005, dtype=torch.float64, pgs_iters=8)
    ref_rot.qd[0] = 5.0
    gpu_rot.qd[:, 0] = 5.0
    gpu_rot.sync_fk()
    ref_rot.step(steps=10)
    gpu_rot.step(steps=10)
    torch.cuda.synchronize()
    assert abs(float(ref_rot.qd[0].item()) - 5.0) < 1e-12
    assert abs(float(gpu_rot.qd[0, 0].item()) - 5.0) < 1e-12
    gpu_rot.close()

    # 2. Elastic restitution v_rest not clamped by max_baumgarte_vel (#158 #2)
    g_ball = RigidFlexGraph(
        name='bouncy_ball',
        bodies=[
            RigidBodySpec(
                name='ball', mass_kg=1.0, inertia_diag=(0.001, 0.001, 0.001),
                rest_pose_7d=(0.0, 0.0, 0.049, 0.0, 0.0, 0.0, 1.0), fixed=False,
                collision_radius_m=0.05, com_local=(0.0, 0.0, 0.0),
            )
        ],
        beams=[], joints=[], tendons=[], contact_sites=[], actuators=[],
        metadata={
            'capsule_colliders': [
                CapsuleColliderSpec(
                    body_id=0, p_a=(0.0, 0.0, 0.0), p_b=(0.0, 0.0, 0.0),
                    radius_m=0.05, mu=0.5, restitution=0.8, is_foot=True, name='ball_col',
                )
            ]
        },
    )
    ref_b = FeatherstoneRefSolver(g_ball, w_flat, dt=0.005, pgs_iters=8, max_baumgarte_vel=2.0)
    gpu_b = FeatherstoneGpuSolver(g_ball, w_flat, batch=2, dt=0.005, dtype=torch.float64, pgs_iters=8, max_baumgarte_vel=2.0)
    ref_b.qd[5] = -3.139
    gpu_b.qd[:, 5] = -3.139
    gpu_b.sync_fk()
    ref_b.step(steps=1)
    gpu_b.step(steps=1)
    torch.cuda.synchronize()
    expected_vout = 0.8 * 3.139  # 2.5112 m/s > max_baumgarte_vel (2.0)
    assert abs(float(ref_b.qd[5].item()) - expected_vout) < 1e-3
    assert abs(float(gpu_b.qd[0, 5].item()) - float(ref_b.qd[5].item())) < 1e-11
    gpu_b.close()

    # 3. Unbound actuator -1 index safely guarded (#158 #3)
    g_unb = RigidFlexGraph(
        name='unbound_act_arm',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=2.0, inertia_diag=(0.02, 0.02, 0.02),
                rest_pose_7d=(0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0), fixed=False,
                collision_radius_m=0.03, com_local=(0.0, 0.0, 0.0),
            ),
            RigidBodySpec(
                name='link', mass_kg=0.5, inertia_diag=(0.005, 0.005, 0.005),
                rest_pose_7d=(0.2, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0), fixed=False,
                collision_radius_m=0.02, com_local=(0.0, 0.0, 0.0),
            ),
        ],
        beams=[], tendons=[], contact_sites=[],
        actuators=[
            ActuatorMeta(
                name='bound_j', act_type='joint', segment_norm=0.5, side=0.0,
                min_cmd=-1.0, max_cmd=1.0, anchor_local=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0), body_id=0, dof_role='revolute',
            ),
            ActuatorMeta(
                name='unbound_j', act_type='joint', segment_norm=1.0, side=0.0,
                min_cmd=-1.0, max_cmd=1.0, anchor_local=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0), body_id=1, dof_role='revolute',
            ),
        ],
        joints=[
            JointEdgeSpec(
                name='bound_j', body_a=0, body_b=1, joint_type='connector_revolute',
                anchor_a=(0.2, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0), actuator_idx=0,
                kp=20.0, kd=1.0, tau_max=10.0, omega_max=10.0, limits=(-1.0, 1.0), implicit_coupling=True,
            )
        ],
    )
    ref_u = FeatherstoneRefSolver(g_unb, w_flat, dt=0.005)
    gpu_u = FeatherstoneGpuSolver(g_unb, w_flat, batch=2, dt=0.005, dtype=torch.float32)
    gpu_u.set_joint_state(position=torch.tensor([0.35, 9.99], device='cuda'))
    torch.cuda.synchronize()
    assert abs(float(gpu_u.q[0, 7].item()) - 0.35) < 1e-6  # unbound 9.99 must NOT clobber q[:, -1]
    assert abs(float(gpu_u.joint_pos[0, 1].item())) == 0.0
    assert abs(float(ref_u.joint_pos[1].item())) == 0.0
    gpu_u.step(steps=4)
    torch.cuda.synchronize()
    assert int(gpu_u.failed_mask.sum().item()) == 0
    assert abs(float(gpu_u.joint_pos[0, 1].item())) == 0.0
    gpu_u.close()

    # 4. Hybrid qfs FP32 lim_plus_con (#161 bug #5) — exact 1-step & slammed B=33 stress test
    g_qfs = build_quadruped_flex_spine_graph()
    s_qfs = FeatherstoneGpuSolver(g_qfs, w_flat, batch=33, dt=0.002, dtype=torch.float32, max_contacts=4)
    s_qfs.q[:, s_qfs.tree.q_offset[10]] = -0.50
    s_qfs.sync_fk()
    s_qfs.step(steps=1)
    torch.cuda.synchronize()
    assert int(s_qfs.failed_mask.sum().item()) == 0
    # Slam with large alternating targets across 20 steps (driving joints into limits + contacts)
    gen = torch.Generator(device='cuda').manual_seed(42)
    for _ in range(5):
        rand_tgt = torch.empty((33, s_qfs.n_act), device='cuda').uniform_(-2.5, 2.5, generator=gen)
        s_qfs.step(rand_tgt, steps=4)
    torch.cuda.synchronize()
    assert int(s_qfs.failed_mask.sum().item()) == 0
    assert torch.isfinite(s_qfs.q).all() and torch.isfinite(s_qfs.qd).all()
    s_qfs.close()


# ---------------------------------------------------------------------------
# 6. Live RTX 5060 Throughput Benchmark (Go2 B=4096, 8192, 16384, >= 100x)
# ---------------------------------------------------------------------------
@requires_cuda_nvrtc
def test_rtx5060_go2_throughput_benchmark_100x_speedup() -> None:
    if not is_gpu_nvrtc_available():
        pytest.skip('FlexGraphGpuSolver NVRTC not available')

    g = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    # Baseline maximal-coordinate FlexGraphGpuSolver on Go2 (78x78 @ dt = 1 ms, 20 substeps/policy step)
    B_mc = 4096
    mc = FlexGraphGpuSolver(g, w, batch=B_mc, dt=0.001, dtype=torch.float32, use_cuda_graph=True)
    for _ in range(2):
        mc.step(steps=20)
    torch.cuda.synchronize()
    mc_iters = 5
    t0 = time.perf_counter()
    for _ in range(mc_iters):
        mc.step(steps=20)
    torch.cuda.synchronize()
    mc_dt = time.perf_counter() - t0
    mc_pol_s = B_mc * mc_iters / mc_dt
    mc_sub_s = mc_pol_s * 20

    print(
        f'\n[RTX 5060 Baseline] FlexGraphGpuSolver Go2 (78x78, B={B_mc}, dt=1ms, steps=20): '
        f'{mc_pol_s:,.0f} policy/s | {mc_sub_s:,.0f} substeps/s | {mc_dt / mc_iters * 1000:.2f} ms/call'
    )

    peak_pol_s = 0.0
    for B in (4096, 8192, 16384):
        fs = FeatherstoneGpuSolver(
            g, w, batch=B, dt=0.005, dtype=torch.float32, pgs_iters=8, use_cuda_graph=True
        )
        for _ in range(8):
            fs.step(steps=4)
        torch.cuda.synchronize()
        iters = 60
        t1 = time.perf_counter()
        for _ in range(iters):
            fs.step(steps=4)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t1
        pol_s = B * iters / dt_s
        sub_s = pol_s * 4
        ratio = pol_s / mc_pol_s
        peak_pol_s = max(peak_pol_s, pol_s)
        n_fail = int(fs.failed_mask.sum().item())
        print(
            f'[RTX 5060 Featherstone] Go2 (18x18, B={B:5d}, dt=5ms, steps=4): '
            f'{pol_s:10,.0f} policy/s | {sub_s:11,.0f} substeps/s | {dt_s / iters * 1000:.3f} ms/call '
            f'| speedup={ratio:5.1f}x | failed={n_fail}'
        )
        assert n_fail == 0
        fs.close()

    peak_speedup = peak_pol_s / mc_pol_s
    assert peak_speedup >= 100.0, (
        f'Expected >= 100x policy-rate speedup over maximal-coord FlexGraphGpuSolver, '
        f'got {peak_speedup:.1f}x ({peak_pol_s:,.0f} vs {mc_pol_s:,.0f} policy/s)'
    )
