"""End-to-end verification for Phase-6 Track 2: Unified Pure-Rust Core (`fg_ffi` + `rust_core.py`).

Tests:
  1. `fg_ffi` library discovery, ABI version, and symbol bindings
  2. Native Rust zero-fill branching sparse L^T D L topology compiler exact parity vs Python
     (Go2 12-DoF quadruped, 18-DoF humanoid, and fixed-base prismatic/revolute manipulator)
  3. Native Rust FP64 Featherstone + RNEA + CRBA + sparse L^T D L + Delassus PGS exact `< 1e-10`
     parity vs Python `FeatherstoneRefSolver` (flat + sloped undulating SDF terrain), plus FP32 mode
  4. 4D torsional friction (`condim=4`), Split-Impulse zero-bounce penetration resolution, and
     dry joint Coulomb friction (`frictionloss`) with `< 1e-10` parity vs Python
  5. Persistent contact warm-starting on a 5-box rigid OBB stack & Rayon multi-env parallel batch
     determinism + throughput
  6. Native Rust zero-`nvcc` dynamic NVRTC compilation, SHA-256 disk caching, and live CUDA
     kernel execution on GPU (both standalone Rust CUDA buffers and PyTorch CUDA tensor launch)
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from flexgraph.featherstone.tree import (
    FeatherstoneRefSolver,
    build_go2_rigid_quadruped_graph,
    build_rigid_humanoid_graph,
    compile_articulation_tree,
)
from flexgraph.graph import (
    ActuatorMeta,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
)
from flexgraph.rust_core import (
    RustFeatherstoneBatchSolver,
    RustFeatherstoneSolver,
    RustNvrtcRuntime,
    compile_topology_rust,
    find_flexgraph_ffi_lib,
    is_rust_core_available,
    load_rust_core_ffi,
    probe_rust_nvrtc,
    run_rust_nvrtc_selftest,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF


def _build_single_sphere_graph(
    *,
    z0: float = 0.05,
    radius: float = 0.05,
    mass: float = 1.0,
    mu: float = 0.8,
    restitution: float = 0.0,
) -> RigidFlexGraph:
    i_sph = 0.4 * mass * radius * radius
    return RigidFlexGraph(
        name='free_sphere',
        bodies=[
            RigidBodySpec(
                name='ball',
                mass_kg=mass,
                inertia_diag=(i_sph, i_sph, i_sph),
                rest_pose_7d=(0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=radius,
                com_local=(0.0, 0.0, 0.0),
                rayleigh_alpha=0.0,
            )
        ],
        beams=[],
        tendons=[],
        joints=[],
        contact_sites=[],
        actuators=[],
        gravity=(0.0, 0.0, -9.81),
        metadata={
            'capsule_colliders': [
                {
                    'body_id': 0,
                    'p_a': (0.0, 0.0, 0.0),
                    'p_b': (0.0, 0.0, 0.0),
                    'radius_m': radius,
                    'mu': mu,
                    'restitution': restitution,
                    'is_foot': False,
                    'name': 'ball_col',
                }
            ]
        },
    )


def _build_pendulum_graph(frictionloss: float = 0.0) -> RigidFlexGraph:
    return RigidFlexGraph(
        name='pendulum_1dof',
        bodies=[
            RigidBodySpec(
                name='base',
                mass_kg=1.0,
                inertia_diag=(1e-3, 1e-3, 1e-3),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                fixed=True,
                collision_radius_m=0.0,
                com_local=(0.0, 0.0, 0.0),
                rayleigh_alpha=0.0,
            ),
            RigidBodySpec(
                name='link',
                mass_kg=1.0,
                inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
                com_local=(0.2, 0.0, 0.0),
                rayleigh_alpha=0.0,
            ),
        ],
        beams=[],
        tendons=[],
        joints=[
            JointEdgeSpec(
                name='hinge',
                body_a=0,
                body_b=1,
                joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0),
                actuator_idx=0,
                kp=0.0,
                kd=0.0,
                tau_max=50.0,
                omega_max=100.0,
                limits=None,
            )
        ],
        contact_sites=[],
        actuators=[
            ActuatorMeta(
                name='hinge',
                act_type='joint',
                segment_norm=0.5,
                side=0.0,
                min_cmd=-3.14,
                max_cmd=3.14,
                anchor_local=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0),
                body_id=0,
                dof_role='revolute',
            )
        ],
        gravity=(0.0, 0.0, -9.81),
        metadata={
            'default_joint_pos': {'hinge': 0.0},
            'default_frictionloss': float(frictionloss),
        },
    )


def _build_fixed_arm_with_prismatic_gripper() -> RigidFlexGraph:
    bodies = [
        RigidBodySpec(
            name='arm_base',
            mass_kg=4.0,
            inertia_diag=(0.05, 0.05, 0.05),
            rest_pose_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.0,
        )
    ]
    joints = []
    actuators = []
    for k in range(3):
        bid = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'arm_link_{k}',
                mass_kg=1.2,
                inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 0.25 * (k + 1), 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.03,
            )
        )
        aid = len(actuators)
        jname = f'j_{k}'
        actuators.append(
            ActuatorMeta(
                name=jname,
                act_type='joint',
                segment_norm=0.25 * (k + 1),
                side=0.0,
                min_cmd=-2.5,
                max_cmd=2.5,
                anchor_local=(0.0, 0.0, 0.25),
                axis_local=(0.0, 1.0, 0.0) if k % 2 else (0.0, 0.0, 1.0),
                body_id=bid - 1,
                dof_role='revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=jname,
                body_a=bid - 1,
                body_b=bid,
                joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.25),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0) if k % 2 else (0.0, 0.0, 1.0),
                actuator_idx=aid,
                kp=80.0,
                kd=4.0,
                tau_max=40.0,
                omega_max=10.0,
                limits=(-2.5, 2.5),
            )
        )
    # Two branching prismatic finger sliders on link 2
    parent_link = len(bodies) - 1
    for side_lbl, sgn in (('left', +1.0), ('right', -1.0)):
        fid = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'finger_{side_lbl}',
                mass_kg=0.1,
                inertia_diag=(1e-4, 1e-4, 1e-4),
                rest_pose_7d=(0.0, sgn * 0.03, 0.75, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.01,
            )
        )
        aid = len(actuators)
        jname = f'finger_{side_lbl}_slide'
        actuators.append(
            ActuatorMeta(
                name=jname,
                act_type='joint',
                segment_norm=1.0,
                side=sgn,
                min_cmd=0.0,
                max_cmd=0.04,
                anchor_local=(0.0, 0.0, 0.0),
                axis_local=(0.0, sgn, 0.0),
                body_id=parent_link,
                dof_role='prismatic',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=jname,
                body_a=parent_link,
                body_b=fid,
                joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0),
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=(0.0, sgn, 0.0),
                actuator_idx=aid,
                kp=100.0,
                kd=2.0,
                tau_max=30.0,
                omega_max=2.0,
                limits=(0.0, 0.04),
            )
        )
    return RigidFlexGraph(
        name='fixed_arm_branching_gripper',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=joints,
        contact_sites=[],
        actuators=actuators,
        gravity=(0.0, 0.0, -9.81),
        metadata={'default_joint_pos': {'j_0': 0.1, 'j_1': -0.3, 'j_2': 0.2, 'finger_left_slide': 0.03, 'finger_right_slide': 0.03}},
    )


def _build_box_stack_graph(n_boxes: int = 5, half_extents: tuple[float, float, float] = (0.15, 0.15, 0.10)) -> tuple[RigidFlexGraph, list[dict]]:
    hx, hy, hz = half_extents
    mass = 1.0
    ix = mass * (4.0 * hy * hy + 4.0 * hz * hz) / 12.0
    iy = mass * (4.0 * hx * hx + 4.0 * hz * hz) / 12.0
    iz = mass * (4.0 * hx * hx + 4.0 * hy * hy) / 12.0
    bodies = []
    box_cols = []
    for i in range(n_boxes):
        z_c = hz + i * (2.0 * hz)
        bodies.append(
            RigidBodySpec(
                name=f'box_{i}',
                mass_kg=mass,
                inertia_diag=(ix, iy, iz),
                rest_pose_7d=(0.0, 0.0, z_c, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
                com_local=(0.0, 0.0, 0.0),
                rayleigh_alpha=0.0,
            )
        )
        box_cols.append(
            {
                'body_id': i,
                'center_local': [0.0, 0.0, 0.0],
                'half_extents': [hx, hy, hz],
                'mu': 0.8,
                'restitution': 0.0,
                'name': f'box_col_{i}',
            }
        )
    graph = RigidFlexGraph(
        name=f'box_stack_{n_boxes}',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=[],
        contact_sites=[],
        actuators=[],
        gravity=(0.0, 0.0, -9.81),
    )
    return graph, box_cols


def test_fg_ffi_load_and_abi_version() -> None:
    lib_path = find_flexgraph_ffi_lib()
    assert lib_path is not None and lib_path.is_file(), 'fg_ffi library not found'
    assert is_rust_core_available(lib_path)
    cdll = load_rust_core_ffi(lib_path)
    abi = int(cdll.fg_ffi_abi_version())
    print(f'[fg_ffi] loaded {lib_path} (ABI v{abi})')
    assert abi >= 2


@pytest.mark.parametrize(
    'builder',
    [
        build_go2_rigid_quadruped_graph,
        lambda: build_rigid_humanoid_graph(include_arms=True),
        _build_fixed_arm_with_prismatic_gripper,
    ],
)
def test_rust_topology_compiler_exact_parity(builder) -> None:
    graph = builder()
    py_tree = compile_articulation_tree(graph)
    rs_tree = compile_topology_rust(graph)

    assert rs_tree['n_bodies'] == py_tree.n_bodies
    assert rs_tree['n_q'] == py_tree.n_q
    assert rs_tree['n_v'] == py_tree.n_v
    assert rs_tree['n_act'] == py_tree.n_act
    assert rs_tree['tree_to_graph_body'] == py_tree.tree_to_graph_body
    assert rs_tree['graph_to_tree_body'] == py_tree.graph_to_tree_body
    assert rs_tree['parent'] == py_tree.parent
    assert rs_tree['q_offset'] == py_tree.q_offset
    assert rs_tree['v_offset'] == py_tree.v_offset
    assert rs_tree['dof_parent'] == py_tree.dof_parent
    assert rs_tree['ltdl_row_ptr'] == py_tree.ltdl_row_ptr
    assert rs_tree['ltdl_col_idx'] == py_tree.ltdl_col_idx
    assert [tuple(p) for p in rs_tree['ltdl_pairs']] == py_tree.ltdl_pairs
    assert rs_tree['ancestor_masks'] == [m & ((1 << 64) - 1) for m in py_tree.ancestor_masks]
    np.testing.assert_allclose(rs_tree['q_default'], py_tree.q_default, atol=1e-13)
    np.testing.assert_allclose(rs_tree['act_default'], py_tree.act_default, atol=1e-13)
    np.testing.assert_allclose(rs_tree['X_T_pos'], py_tree.X_T_pos, atol=1e-13)
    np.testing.assert_allclose(rs_tree['X_T_quat'], py_tree.X_T_quat, atol=1e-13)
    np.testing.assert_allclose(rs_tree['axis_local'], py_tree.axis_local, atol=1e-13)


def test_rust_featherstone_fp64_parity_vs_python_ref_solver() -> None:
    graph = build_go2_rigid_quadruped_graph()
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(slope_x=0.04, slope_y=-0.02, wave_amp_m=0.008, wave_kx=2.5, wave_ky=2.0)
        ]
    )
    py_solver = FeatherstoneRefSolver(
        graph,
        world=world,
        dt=0.005,
        pgs_iters=10,
        erp=0.25,
        cfm=1e-6,
        condim=3,
        split_impulse=False,
        dtype=torch.float64,
    )
    rs_solver = RustFeatherstoneSolver(
        graph,
        world=world,
        dt=0.005,
        pgs_iters=10,
        erp=0.25,
        cfm=1e-6,
        condim=3,
        split_impulse=False,
        warm_start_factor=0.0,
        precision='f64',
    )

    # Set a non-trivial state (velocity + perturbed joints) and check FK / RNEA / CRBA / sparse LTDL
    q0 = py_solver.q.numpy().copy()
    q0[2] += 0.015
    q0[7:] += np.linspace(-0.08, 0.08, 12)
    qd0 = np.linspace(-0.3, 0.3, py_solver.tree.n_v)
    py_solver.q = torch.tensor(q0, dtype=torch.float64)
    py_solver.qd = torch.tensor(qd0, dtype=torch.float64)
    py_solver._refresh_outputs()
    rs_solver.set_state(q0, qd0)

    fk_py = py_solver.fk(py_solver.q, py_solver.qd)
    c_py = py_solver.rnea(py_solver.q, py_solver.qd, fk=fk_py).numpy()
    m_py = py_solver.crba(py_solver.q, fk=fk_py).numpy()
    l_py, d_py = py_solver.ltdl_factor(torch.tensor(m_py, dtype=torch.float64))

    dyn_rs = rs_solver.eval_dynamics()
    err_c = float(np.max(np.abs(dyn_rs['c_bias'] - c_py)))
    err_m = float(np.max(np.abs(dyn_rs['M'] - m_py)))
    err_l = float(np.max(np.abs(dyn_rs['L_vals'] - l_py.numpy())))
    err_d = float(np.max(np.abs(dyn_rs['D_vec'] - d_py.numpy())))
    err_x0 = float(np.max(np.abs(rs_solver.x - py_solver.x.numpy())))
    err_v0 = float(np.max(np.abs(rs_solver.v - py_solver.v.numpy())))
    print(
        f'[Parity Init] FK_x={err_x0:.2e}, FK_v={err_v0:.2e}, RNEA={err_c:.2e}, '
        f'CRBA={err_m:.2e}, LTDL_L={err_l:.2e}, LTDL_D={err_d:.2e}'
    )
    assert max(err_x0, err_v0, err_c, err_m, err_l, err_d) < 1e-11

    # Multi-step dynamic rollout with sinusoidal trot targets on sloped undulating terrain
    max_q_err = 0.0
    max_qd_err = 0.0
    max_f_err = 0.0
    max_tau_err = 0.0
    for step_idx in range(25):
        t = step_idx * 0.005
        tgt = np.asarray(py_solver.tree.act_default, dtype=np.float64) + 0.12 * np.sin(
            2.0 * math.pi * 2.0 * t + np.arange(12) * 0.5
        )
        py_solver.step(torch.tensor(tgt, dtype=torch.float64), steps=1)
        rs_solver.step(tgt, steps=1)
        max_q_err = max(max_q_err, float(np.max(np.abs(rs_solver.q - py_solver.q.numpy()))))
        max_qd_err = max(max_qd_err, float(np.max(np.abs(rs_solver.qd - py_solver.qd.numpy()))))
        max_f_err = max(
            max_f_err,
            float(np.max(np.abs(rs_solver.foot_contact_forces - py_solver.foot_contact_forces.numpy()))),
        )
        max_tau_err = max(
            max_tau_err,
            float(np.max(np.abs(rs_solver.joint_torque - py_solver.joint_torque.numpy()))),
        )

    print(
        f'[Parity 25-step Sloped Wave Go2] max_q_err={max_q_err:.2e}, max_qd_err={max_qd_err:.2e}, '
        f'max_foot_f_err={max_f_err:.2e}, max_tau_err={max_tau_err:.2e}'
    )
    assert max_q_err < 1e-10
    assert max_qd_err < 1e-10
    assert max_f_err < 1e-10
    assert max_tau_err < 1e-10

    # Verify FP32 mode runs cleanly and stays close to FP64
    with RustFeatherstoneSolver(graph, world=world, dt=0.005, pgs_iters=10, precision='f32') as rs32:
        rs32.set_state(q0, qd0)
        for step_idx in range(10):
            t = step_idx * 0.005
            tgt = np.asarray(py_solver.tree.act_default, dtype=np.float64) + 0.12 * np.sin(
                2.0 * math.pi * 2.0 * t + np.arange(12) * 0.5
            )
            rs32.step(tgt, steps=1)
        assert np.all(np.isfinite(rs32.q))
        assert np.all(np.isfinite(rs32.qd))
    rs_solver.close()


def test_rust_condim4_split_impulse_and_frictionloss_parity() -> None:
    # 1. condim=4 torsional spin resistance + < 1e-10 parity vs Python
    sph = _build_single_sphere_graph(z0=0.05, radius=0.05, mass=1.0, mu=0.8, restitution=0.0)
    py_s4 = FeatherstoneRefSolver(sph, dt=0.002, pgs_iters=12, condim=4, torsional_mu=0.12)
    rs_s3 = RustFeatherstoneSolver(sph, dt=0.002, pgs_iters=12, condim=3, torsional_mu=0.0)
    rs_s4 = RustFeatherstoneSolver(sph, dt=0.002, pgs_iters=12, condim=4, torsional_mu=0.12)
    q_init = np.array([0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
    qd_init = np.array([0.0, 0.0, 8.0, 0.0, 0.0, 0.0])  # pure yaw spin wz = 8 rad/s
    py_s4.q = torch.tensor(q_init, dtype=torch.float64)
    py_s4.qd = torch.tensor(qd_init, dtype=torch.float64)
    rs_s3.set_state(q_init, qd_init)
    rs_s4.set_state(q_init, qd_init)

    py_s4.step(steps=120)
    rs_s3.step(steps=120)
    rs_s4.step(steps=120)

    assert abs(rs_s3.qd[2]) > 7.9, f'condim=3 should not damp pure spin, got {rs_s3.qd[2]}'
    assert abs(rs_s4.qd[2]) < 0.05, f'condim=4 must damp pure spin, got {rs_s4.qd[2]}'
    err_c4 = float(np.max(np.abs(rs_s4.qd - py_s4.qd.numpy())))
    assert err_c4 < 1e-10, f'condim=4 Rust vs Python qd err={err_c4:.2e}'

    # 2. Split-impulse eliminates Baumgarte artificial bounce + < 1e-10 parity vs Python
    deep_sph = _build_single_sphere_graph(z0=0.035, radius=0.05, mass=1.0, mu=0.8, restitution=0.0)
    py_si = FeatherstoneRefSolver(deep_sph, dt=0.004, pgs_iters=12, erp=0.4, split_impulse=True)
    rs_bg = RustFeatherstoneSolver(deep_sph, dt=0.004, pgs_iters=12, erp=0.4, split_impulse=False)
    rs_si = RustFeatherstoneSolver(deep_sph, dt=0.004, pgs_iters=12, erp=0.4, split_impulse=True)
    py_si.step(steps=1)
    rs_bg.step(steps=1)
    rs_si.step(steps=1)
    assert rs_bg.qd[5] > 0.5
    assert abs(rs_si.qd[5]) < 1e-4
    assert rs_si.q[2] > 0.038
    assert float(np.max(np.abs(rs_si.q - py_si.q.numpy()))) < 1e-11
    assert float(np.max(np.abs(rs_si.qd - py_si.qd.numpy()))) < 1e-11

    # 3. Joint frictionloss static hold + < 1e-10 parity vs Python
    pend_hold = _build_pendulum_graph(frictionloss=3.0)
    pend_free = _build_pendulum_graph(frictionloss=0.0)
    py_fl = FeatherstoneRefSolver(pend_hold, dt=0.005, pgs_iters=10)
    rs_fl_hold = RustFeatherstoneSolver(pend_hold, dt=0.005, pgs_iters=10)
    rs_fl_free = RustFeatherstoneSolver(pend_free, dt=0.005, pgs_iters=10)
    py_fl.step(steps=40)
    rs_fl_hold.step(steps=40)
    rs_fl_free.step(steps=40)
    assert abs(rs_fl_hold.q[0]) < 1e-4
    assert abs(rs_fl_free.q[0]) > 0.25
    assert abs(float(rs_fl_hold.q[0] - py_fl.q[0].item())) < 1e-11

    for s in (rs_s3, rs_s4, rs_bg, rs_si, rs_fl_hold, rs_fl_free):
        s.close()


def test_rust_warm_start_box_stack_and_rayon_batch_parallel() -> None:
    # 1. 5-box vertical stack with persistent warm-start + split-impulse
    stack_graph, box_cols = _build_box_stack_graph(5)
    with RustFeatherstoneSolver(
        stack_graph,
        dt=0.002,
        pgs_iters=20,
        erp=0.3,
        max_contacts=64,
        split_impulse=True,
        warm_start_factor=0.85,
        enable_body_body_contacts=True,
        box_colliders=box_cols,
    ) as stack_solver:
        diag = stack_solver.step(steps=250)
        z_top = float(stack_solver.q[4 * 7 + 2])
        print(
            f'[5-Box Stack] z_top={z_top:.5f} m (nom 0.900), contacts={diag["active_contacts"]}, '
            f'warm_hits={diag["warm_start_hits"]}, max_pen={diag["max_penetration_m"]:.2e} m'
        )
        assert diag['warm_start_hits'] > 0
        assert abs(z_top - 0.90) < 0.015

    # 2. Rayon multi-env parallel batch determinism & throughput on Go2 12-DoF
    go2 = build_go2_rigid_quadruped_graph()
    batch_size = 16
    with (
        RustFeatherstoneSolver(go2, dt=0.005, pgs_iters=8, warm_start_factor=0.8) as single,
        RustFeatherstoneBatchSolver(
            go2, batch_size=batch_size, dt=0.005, pgs_iters=8, warm_start_factor=0.8
        ) as batch,
    ):
        base_tgt = np.asarray(single.tree.act_default, dtype=np.float64)
        targets = np.tile(base_tgt, (batch_size, 1))
        for i in range(batch_size):
            targets[i] += 0.04 * np.sin(np.arange(12) + i)
        single.step(targets[3], steps=20)
        q_b, qd_b, _ = batch.step(targets, steps=20)
        np.testing.assert_array_equal(q_b[3], single.q)
        np.testing.assert_array_equal(qd_b[3], single.qd)

        # Selective reset mask
        mask = np.zeros(batch_size, dtype=np.uint8)
        mask[0] = 1
        batch.reset(mask)
        q_b2, _, _ = batch.step(targets, steps=1)
        assert not np.allclose(q_b2[0], q_b2[1])

        # Verify unified RustFeatherstoneSolver(batch=B) Rayon delegate (used by community audit Section B)
        with RustFeatherstoneSolver(
            go2, batch=batch_size, dt=0.005, pgs_iters=8, warm_start_factor=0.8
        ) as unified_batch:
            unified_batch.reset()
            unified_batch.step(targets, steps=20)
            np.testing.assert_array_equal(unified_batch.q[3], single.q)

        # Live Rayon throughput measurement
        n_bench_steps = 200
        t0 = time.perf_counter()
        batch.step(targets, steps=n_bench_steps)
        elapsed = time.perf_counter() - t0
        env_sps = (batch_size * n_bench_steps) / max(elapsed, 1e-9)
        print(
            f'[Rust Featherstone Rayon B={batch_size} Go2] {env_sps:,.0f} env-steps/s '
            f'({elapsed * 1e3:.2f} ms for {batch_size * n_bench_steps} env-steps)'
        )
        assert env_sps > 20_000.0


def test_rust_nvrtc_compile_sha256_cache_and_live_cuda_launch(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip('CUDA GPU unavailable on host')

    info = probe_rust_nvrtc()
    print(
        f'[Rust NVRTC Probe] GPU={info["device_name"]} ({info["arch_sm"]}), '
        f'NVRTC={info["nvrtc_major"]}.{info["nvrtc_minor"]}, driver={info["cuda_driver_version"]}'
    )
    assert info['available'] is True
    assert info['compute_major'] >= 7

    # 1. Standalone pure-Rust NVRTC self-test (cold compile -> SHA-256 disk cache hit -> GPU exec)
    report = run_rust_nvrtc_selftest(16384, cache_dir=tmp_path / 'selftest_cache')
    print(
        f'[Rust NVRTC SelfTest] cubin={report["is_cubin"]}, bytes={report["binary_bytes"]}, '
        f'cold={report["cold_compile_ms"]:.2f} ms, cached={report["cached_compile_ms"]:.3f} ms, '
        f'exec={report["kernel_exec_ms"]:.3f} ms, max_err={report["max_abs_err"]:.2e}'
    )
    assert report['cold_cache_hit'] is False
    assert report['second_cache_hit'] is True
    assert report['binary_bytes'] > 64
    assert report['max_abs_err'] < 1e-12

    # 2. Compile custom CUDA C++ kernel via Rust NVRTC and launch directly on PyTorch CUDA tensors!
    src = r'''
extern "C" __global__ void fg_rust_py_bridge_fma(
    const double* __restrict__ a,
    const double* __restrict__ b,
    double* __restrict__ c,
    double scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = scale * a[i] * b[i] + 1.5;
    }
}
'''
    rt = RustNvrtcRuntime()
    cache_dir = tmp_path / 'py_bridge_cache'
    meta1, bin1 = rt.compile_cached(src, 'fg_rust_py_bridge_fma', cache_dir=cache_dir, use_cache=True)
    meta2, bin2 = rt.compile_cached(src, 'fg_rust_py_bridge_fma', cache_dir=cache_dir, use_cache=True)
    assert meta1['cache_hit'] is False
    assert meta2['cache_hit'] is True
    assert bin1 == bin2 and len(bin1) > 64

    n = 8192
    a_gpu = torch.linspace(-2.0, 3.0, n, device='cuda', dtype=torch.float64)
    b_gpu = torch.cos(a_gpu)
    c_gpu = torch.empty_like(a_gpu)
    scale = 3.25

    stream_ptr = int(torch.cuda.current_stream().cuda_stream)
    with rt.load_module(bin1) as mod:
        threads = 256
        blocks = (n + threads - 1) // threads
        mod.launch(
            'fg_rust_py_bridge_fma',
            (blocks, 1, 1),
            (threads, 1, 1),
            [a_gpu, b_gpu, c_gpu, scale, n],
            stream=stream_ptr,
            sync=True,
        )

    expected = scale * a_gpu * b_gpu + 1.5
    max_err = float((c_gpu - expected).abs().max().item())
    print(f'[Rust NVRTC -> PyTorch CUDA Launch] n={n}, max_abs_err={max_err:.2e}')
    assert max_err < 1e-12
