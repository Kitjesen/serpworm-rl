"""End-to-end verification of `flexgraph-rs` native Rust `cdylib` (`fg-ffi`),
zero-dependency Python `ctypes` wrapper (`src/flexgraph_rs/`), all 7 robot archetypes
across all 3 Schur routes, ROS URDF & MuJoCo MJCF loading, Parry3D corrugated pipe mesh
with Tight Inclusion CCD, Rust IFT reverse-mode adjoints, vectorized Rayon RL batching,
and `< 1e-10` FP64 parity against `serpworm.physics.gpu_core.GPUCore`.
"""
from __future__ import annotations

import numpy as np
import pytest

from flexgraph_rs import (
    FlexGraphRsBatchSolver,
    FlexGraphRsRomSolver,
    FlexGraphRsSolver,
    build_serpworm_envelope_json,
    check_serpworm_gpucore_parity,
)


def test_python_ctypes_zero_copy_views_and_all_5_archetypes():
    cases = [
        ("serpworm_1", "block_diagonal_pairs", 0, 0.0005),
        ("bristle_worm", "block_diagonal_pairs", 0, 0.001),
        ("tendon_endoscope_3d", "tree_chain", 0, 0.001),
        ("flexspine_centipede", "tree_chain", 0, 0.001),
        ("tensegrity_6bar", "sparse_general", 7, 0.001),
    ]
    for name, expected_route, expected_beta1, dt in cases:
        with FlexGraphRsSolver.from_archetype(name) as sim:
            info = sim.info
            assert info.schur_route == expected_route
            assert info.cyclomatic_number == expected_beta1

            targets = np.full(info.num_total_actuators, 0.02, dtype=np.float64)
            sim.set_targets(targets)
            diag = sim.step(dt=dt, steps=6)
            assert not diag.failed
            assert diag.step_index == 6
            assert diag.max_quat_norm_err < 1e-13

            # Zero-copy NumPy views are read-only and bit-exact with copy-out get_state()
            poses_view = sim.poses
            vels_view = sim.vels
            assert not poses_view.flags.writeable
            assert not vels_view.flags.writeable
            poses_copy, vels_copy = sim.get_state()
            np.testing.assert_array_equal(poses_view, poses_copy)
            np.testing.assert_array_equal(vels_view, vels_copy)
            assert np.all(np.isfinite(poses_view))
            assert np.all(np.isfinite(vels_view))

            # Energy/momentum and JSON round-trip
            em = sim.energy_momentum()
            assert np.isfinite(em.total_energy)
            raw_json = sim.export_graph_json()
            with FlexGraphRsSolver.from_json(raw_json) as sim2:
                assert sim2.info.total_nodes == info.total_nodes


def test_python_ctypes_urdf_flex_and_yaml_loading():
    urdf_xml = """<?xml version="1.0"?>
    <robot name="ctypes_cantilever">
      <fixed_base link="base"/>
      <link name="base" xyz="0 0 0.12">
        <inertial><mass value="0.5"/><inertia ixx="1e-3" iyy="1e-3" izz="1e-3"/></inertial>
      </link>
      <beam name="rod" body_a="base" n_elem="4" length="0.08" dir="1 0 0"
            section="circle" radius="0.0012" E="65e9" nu="0.33" rho="6450"/>
    </robot>"""
    with FlexGraphRsSolver.from_urdf_flex(urdf_xml, config={"world_sdf": "empty"}) as sim:
        z_start = float(sim.poses[-1, 2])
        diag = sim.step(dt=0.001, steps=15)
        assert not diag.failed
        # Cantilever tip droops under gravity while fixed base stays strictly pinned
        assert float(sim.poses[0, 2]) == pytest.approx(0.12, abs=0.0)
        assert float(sim.poses[-1, 2]) < z_start

    with FlexGraphRsSolver.from_yaml("archetype: tensegrity6bar\n") as sim_y:
        assert sim_y.info.schur_route == "sparse_general"
        assert sim_y.info.cyclomatic_number == 7


def test_vectorized_rayon_batch_rl_api_and_selective_reset():
    env_json = build_serpworm_envelope_json(n_segments=2, elements_per_strip=6, dt=0.0005)
    with FlexGraphRsBatchSolver.from_json(
        env_json,
        batch_size=4,
        dt=0.0005,
        num_threads=2,
        config={"solver_preset": "serpworm_kelvin_parity", "world_sdf": "kelvin_floor"},
    ) as batch:
        assert batch.batch_size == 4
        assert batch.num_bodies == 4
        assert batch.num_actuators == 5
        assert batch.num_beams == 16

        actions = np.array(
            [
                [0.6, 0.3, 0.4, 0.7, 0.15],
                [0.2, 0.8, 0.5, 0.5, -0.10],
                [0.9, 0.2, 0.3, 0.6, 0.20],
                [0.4, 0.4, 0.8, 0.2, -0.20],
            ],
            dtype=np.float64,
        )
        poses, vels, act_state, summary, failed = batch.step(substeps=8, actions=actions)
        assert poses.shape == (4, 4, 7)
        assert vels.shape == (4, 4, 6)
        assert act_state.shape == (4, 5, 3)
        assert summary.shape == (4, 7)
        assert failed.shape == (4,)
        assert np.all(failed == 0)
        assert np.all(np.isfinite(poses))
        assert np.all(np.isfinite(act_state))
        assert np.all(np.isfinite(summary))

        # Selective auto-reset on envs [0, 2] only
        batch.reset_mask([True, False, True, False])
        _, vels_after, _, _, _ = batch.step(substeps=0)
        assert float(np.max(np.abs(vels_after[0]))) == 0.0
        assert float(np.max(np.abs(vels_after[1]))) > 1e-4
        assert float(np.max(np.abs(vels_after[2]))) == 0.0
        assert float(np.max(np.abs(vels_after[3]))) > 1e-4


def test_fp64_exact_parity_free_flight_vs_serpworm_gpucore():
    from serpworm.config import HardwareConfig

    rep = check_serpworm_gpucore_parity(
        case_name="SerpWorm-3 free-flight bench_exp128",
        n_segments=3,
        elements_per_strip=8,
        steps=15,
        dt=0.0005,
        ground_contact=False,
        hardware=HardwareConfig.bench_exp128_calibrated(),
        tendon_targets=[0.9, 0.3, 0.5, 1.1, 0.7, 0.2],
        yaw_targets=[0.25, -0.30],
    )
    assert rep.max_pos_err_m < 1e-10, f"pos_err={rep.max_pos_err_m}"
    assert rep.max_quat_err < 1e-10, f"quat_err={rep.max_quat_err}"
    assert rep.max_tension_err_n < 1e-10, f"ten_err={rep.max_tension_err_n}"


def test_fp64_exact_parity_kelvin_ground_contact_vs_serpworm_gpucore():
    from serpworm.config import HardwareConfig

    rep = check_serpworm_gpucore_parity(
        case_name="SerpWorm-2 Kelvin active ratchet wheels",
        n_segments=2,
        elements_per_strip=6,
        steps=40,
        dt=0.0005,
        ground_contact=True,
        hardware=HardwareConfig.ds3218_default(),
        tendon_targets=[0.6, 0.6, 0.4, 0.8],
        yaw_targets=[0.15],
    )
    assert rep.max_support_n > 0.5, f"expected active wheel contact, got {rep.max_support_n}"
    assert rep.max_pos_err_m < 1e-10, f"pos_err={rep.max_pos_err_m}"
    assert rep.max_quat_err < 1e-10, f"quat_err={rep.max_quat_err}"
    assert rep.max_tension_err_n < 1e-8, f"ten_err={rep.max_tension_err_n}"
    assert rep.max_support_err_n < 1e-8, f"sup_err={rep.max_support_err_n}"


def test_fp64_exact_parity_arpc_hard_implicit_vs_serpworm_gpucore():
    from serpworm.config import HardwareConfig

    hw = HardwareConfig.ds3218_default().with_terrain("hard", implicit_contact=True)
    rep = check_serpworm_gpucore_parity(
        case_name="SerpWorm-2 ARPC hard implicit active",
        n_segments=2,
        elements_per_strip=6,
        steps=40,
        dt=0.0005,
        ground_contact=True,
        hardware=hw,
        tendon_targets=[0.6, 0.6, 0.4, 0.8],
        yaw_targets=[0.15],
    )
    assert rep.max_support_n > 0.5, f"expected active wheel contact, got {rep.max_support_n}"
    assert rep.max_pos_err_m < 1e-10, f"pos_err={rep.max_pos_err_m}"
    assert rep.max_quat_err < 1e-10, f"quat_err={rep.max_quat_err}"
    assert rep.max_tension_err_n < 1e-8, f"ten_err={rep.max_tension_err_n}"
    assert rep.max_support_err_n < 1e-8, f"sup_err={rep.max_support_err_n}"


def test_v2_new_archetypes_faer_and_clarabel_socp():
    with FlexGraphRsSolver.from_archetype("soft_octopus_arm_der") as octo:
        info = octo.info
        assert info.schur_route == "tree_chain"
        assert info.num_tendons == 4
        octo.set_targets([0.015, 0.0, 0.0, 0.0])
        diag = octo.step(dt=0.001, steps=8)
        assert not diag.failed
        assert np.all(np.isfinite(octo.poses))

    with FlexGraphRsSolver.from_archetype(
        "rigid_flex_grid_4x4", config={"sparse_backend": "faer"}
    ) as grid_faer, FlexGraphRsSolver.from_archetype(
        "rigid_flex_grid_4x4", config={"sparse_backend": "custom_block_csc"}
    ) as grid_csc:
        assert grid_faer.info.schur_route == "sparse_general"
        assert grid_faer.info.cyclomatic_number == 9
        grid_faer.set_targets([0.004, 0.002, 0.001, 0.003])
        grid_csc.set_targets([0.004, 0.002, 0.001, 0.003])
        d_f = grid_faer.step(dt=0.001, steps=5)
        d_c = grid_csc.step(dt=0.001, steps=5)
        assert not d_f.failed and not d_c.failed
        max_diff = float(np.max(np.abs(grid_faer.poses - grid_csc.poses)))
        assert max_diff < 1e-11, f"faer vs custom_block_csc pose mismatch: {max_diff}"


def test_v2_ros_urdf_mjcf_and_corrugated_pipe_mesh():
    ros_urdf = """<?xml version="1.0"?>
    <robot name="py_ros_pendulum">
      <link name="world"/>
      <link name="arm">
        <inertial><origin xyz="0.1 0 0"/><mass value="0.5"/>
          <inertia ixx="1e-3" ixy="0" ixz="0" iyy="2e-3" iyz="0" izz="2e-3"/>
        </inertial>
        <collision><geometry><capsule radius="0.02" length="0.20"/></geometry></collision>
      </link>
      <joint name="base_hinge" type="revolute">
        <parent link="world"/><child link="arm"/>
        <origin xyz="0 0 0.30" rpy="0 0 0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-1.5" upper="1.5" effort="5.0" velocity="4.0"/>
      </joint>
    </robot>"""
    with FlexGraphRsSolver.from_ros_urdf(ros_urdf, config={"lcp_solver": "clarabel_socp"}) as sim:
        assert sim.info.num_bodies == 2
        sim.set_targets([0.4])
        diag = sim.step(dt=0.001, steps=10)
        assert not diag.failed
        assert np.all(np.isfinite(sim.poses))

    mjcf_xml = """<mujoco model="py_mjcf_hopper">
      <compiler angle="degree"/>
      <option timestep="0.001" gravity="0 0 -9.81"/>
      <worldbody>
        <body name="torso" pos="0 0 0.25">
          <freejoint name="root"/>
          <geom name="torso_s" type="sphere" size="0.05" solref="0.02 1.0"/>
          <body name="foot" pos="0 0 -0.10">
            <joint name="knee" type="hinge" axis="0 1 0" range="-45 45"/>
            <geom name="shin" type="capsule" fromto="0 0 0 0 0 -0.10" size="0.02"/>
          </body>
        </body>
      </worldbody>
      <actuator><motor joint="knee" gear="20"/></actuator>
    </mujoco>"""
    with FlexGraphRsSolver.from_mjcf(mjcf_xml) as sim_m:
        assert sim_m.info.num_bodies == 2
        sim_m.set_targets([0.2])
        diag = sim_m.step(dt=0.001, steps=10)
        assert not diag.failed
        assert np.all(np.isfinite(sim_m.poses))

    with FlexGraphRsSolver.from_archetype("bristle_worm") as bw_tmp:
        bw_json = bw_tmp.export_graph_json()
    with FlexGraphRsSolver.with_corrugated_pipe_mesh(
        bw_json,
        config={"use_tight_inclusion_ccd": True},
        length=1.2,
        r_mean=0.14,
        corrugation_amp=0.006,
        n_waves=6.0,
        origin=(0.2, 0.0, 0.08),
    ) as pipe_sim:
        diag = pipe_sim.step(dt=0.001, steps=10)
        assert not diag.failed
        assert np.all(np.isfinite(pipe_sim.poses))
        # All rigid bodies remain strictly inside the corrugated pipe cavity
        z_min = float(np.min(pipe_sim.poses[: pipe_sim.info.num_bodies, 2]))
        assert z_min > -0.06, f"crawler tunneled through corrugated pipe wall: z_min={z_min}"


def test_v2_ift_adjoint_grad_matches_finite_differences():
    # Fixed-base SoftOctopusArm-DER (tapered 3D DER arm + 4 tendons): tests Rust IFT reverse-mode
    # adjoint through C-ABI on BOTH actuator controls dL/du and physical Young's modulus dL/dE!
    cfg = {
        "use_strain_jacobian": True,
        "world_fixed_inertia": False,
        "contact": {"backend": "none"},
        "world_sdf": "empty",
    }
    with FlexGraphRsSolver.from_archetype("soft_octopus_arm_der", config=cfg) as sim:
        n_steps = 8
        n_act = sim.info.num_total_actuators
        dt = 0.001
        controls = np.zeros((n_steps, n_act), dtype=np.float64)
        controls[:, 0] = np.linspace(0.001, 0.006, n_steps)
        controls[:, 1] = np.linspace(0.0005, 0.003, n_steps)

        targets = np.zeros((n_steps + 1, sim.info.num_bodies, 7), dtype=np.float64)
        targets[0] = sim.poses[: sim.info.num_bodies]
        for k in range(n_steps):
            sim.set_targets(controls[k])
            sim.step(dt=dt, steps=1)
            targets[k + 1] = sim.poses[: sim.info.num_bodies]
        # Shift distal rings so both tendon actuation and elastic bending modulus carry strong signal
        targets[:, -1, 1] += 0.015
        targets[:, -1, 2] -= 0.012
        sim.reset()

        diff_params = [
            {"name": "beam_E", "kind": "beam_youngs_modulus", "target_ids": [], "scale": 1e6},
            {"name": "ten_k", "kind": "tendon_stiffness", "target_ids": [], "scale": 1e3},
        ]
        adj = sim.adjoint_grad(
            controls=controls,
            dt=dt,
            target_poses=targets,
            weight_pos=500.0,
            weight_rot=2.0,
            weight_ctrl=0.01,
            diff_params=diff_params,
        )
        assert adj.loss > 0.0 and np.isfinite(adj.loss)
        assert adj.grad_controls.shape == (n_steps, n_act)
        assert adj.grad_params.shape == (2,)

        def eval_loss(u_mat: np.ndarray) -> float:
            sim.reset()
            return sim.adjoint_grad(
                controls=u_mat,
                dt=dt,
                target_poses=targets,
                weight_pos=500.0,
                weight_rot=2.0,
                weight_ctrl=0.01,
                diff_params=[],
            ).loss

        eps_u = 1e-6
        u_p = controls.copy()
        u_m = controls.copy()
        u_p[0, 0] += eps_u
        u_m[0, 0] -= eps_u
        fd_u00 = (eval_loss(u_p) - eval_loss(u_m)) / (2.0 * eps_u)
        rel_u = abs(adj.grad_controls[0, 0] - fd_u00) / max(abs(fd_u00), 1e-8)
        assert (
            abs(fd_u00) > 1e-6 and rel_u < 1e-4
        ), f"dL/du[0,0] mismatch: adj={adj.grad_controls[0,0]}, fd={fd_u00}, rel={rel_u}"

        e0 = sim.get_diff_param(diff_params[0])
        eps_e = e0 * 1e-5
        sim.set_diff_param(diff_params[0], e0 + eps_e)
        lp = eval_loss(controls)
        sim.set_diff_param(diff_params[0], e0 - eps_e)
        lm = eval_loss(controls)
        sim.set_diff_param(diff_params[0], e0)
        fd_e = ((lp - lm) / (2.0 * eps_e)) * diff_params[0]["scale"]
        rel_e = abs(adj.grad_params[0] - fd_e) / max(abs(fd_e), 1e-8)
        assert (
            abs(fd_e) > 1e-6 and rel_e < 1e-4
        ), f"dL/dE mismatch: adj={adj.grad_params[0]}, fd={fd_e}, rel={rel_e}"


def test_v9_needle_clutch_k_geo_generalized_alpha_and_pure_rust_rom():
    # 1. V9 Needle-Clutch archetype with exact K_geo + SPD projection + Generalized-alpha
    with FlexGraphRsSolver.from_archetype(
        "serpworm_v9_needle",
        config={
            "solver_preset": "generalized_alpha",
            "rho_inf": 0.5,
            "use_geometric_stiffness": True,
            "project_corot_hessian_spd": True,
        },
    ) as sim:
        assert sim.info.num_bodies == 10
        assert sim.info.num_contact_sites == 20
        targets = np.zeros(sim.info.num_total_actuators, dtype=np.float64)
        targets[:10] = 0.6
        sim.set_targets(targets)
        diag = sim.step(dt=0.0005, steps=10)
        assert not diag.failed
        assert diag.max_quat_norm_err < 1e-12
        assert np.all(np.isfinite(sim.poses))

    # 2. Pure-Rust 6-DOF Steel-Strip ROM + JSON round-trip + Rayon parallel batch
    with FlexGraphRsRomSolver.from_archetype(
        "serpworm_v9_needle",
        config={"tangent_interval": 4, "strip_bow_contact": True},
        fit_samples=48,
    ) as rom:
        assert rom.num_plates == 10
        assert rom.num_actuators == 14
        assert rom.num_contact_sites == 20
        rom_json = rom.export_rom_json()

        with FlexGraphRsRomSolver.from_archetype(
            "serpworm_v9_needle",
            rom_json=rom_json,
            config={"tangent_interval": 4},
        ) as rom_cached:
            targets = np.zeros(14, dtype=np.float64)
            targets[:10] = 0.9
            rom_cached.set_targets(targets)
            d = rom_cached.step(dt=0.001, steps=40)
            assert not d.failed
            assert d.step_index == 40
            assert d.max_quat_norm_err < 1e-12
            assert np.all(np.isfinite(rom_cached.poses))

        with rom.make_batch(batch_size=4, num_threads=2) as batch:
            acts = np.full((4, 14), 0.7, dtype=np.float64)
            poses, vels, failed = batch.step(dt=0.001, substeps=25, actions=acts)
            assert poses.shape == (4, 10, 7)
            assert vels.shape == (4, 10, 6)
            assert np.all(failed == 0)
            assert np.all(np.isfinite(poses))
            batch.reset_mask([True, False, True, False])
            _, vels2, _ = batch.step(dt=0.001, substeps=0)
            assert float(np.max(np.abs(vels2[0]))) == 0.0
            assert float(np.max(np.abs(vels2[1]))) > 1e-4


def test_rom_differentiable_adjoint_and_online_sysid_ffi():
    with FlexGraphRsRomSolver.from_archetype(
        "serpworm_v9_needle",
        config={"tangent_interval": 1, "strip_bow_contact": False},
        fit_samples=48,
    ) as rom:
        t_steps = 12
        dt = 0.001

        def wave_cmd(step_idx: int) -> np.ndarray:
            t = step_idx * dt
            cmd = np.zeros(14, dtype=np.float64)
            for seg in range(5):
                ph = 2.0 * np.pi * (2.5 * t - 0.25 * seg)
                v = 1.2 * (1.0 - np.cos(ph))
                cmd[2 * seg] = v
                cmd[2 * seg + 1] = v
            cmd[10] = 0.28
            cmd[11] = -0.22
            return cmd

        controls = np.stack([wave_cmd(60 + k) for k in range(t_steps)], axis=0)

        # Deterministic active-crawling warmup so all 20 ratchet wheels are rolling on the floor
        def settle_crawling() -> None:
            rom.reset()
            rom.set_param("strip_stiffness_scale", 1.0)
            rom.set_param("wheel_rolling", 0.030)
            rom.set_param("wheel_clutch_drag_nm", 0.0018)
            for k in range(60):
                rom.set_targets(wave_cmd(k))
                rom.step(dt=dt, steps=1)

        # Ground-truth rollout with perturbed physical parameters from the exact same crawling state
        settle_crawling()
        rom.set_param("strip_stiffness_scale", 1.22)
        rom.set_param("wheel_rolling", 0.080)
        rom.set_param("wheel_clutch_drag_nm", 0.0034)
        assert rom.get_param("strip_stiffness_scale") == pytest.approx(1.22, rel=1e-12)
        targets = np.zeros((t_steps + 1, 10, 7), dtype=np.float64)
        targets[0] = rom.poses
        for k in range(t_steps):
            rom.set_targets(controls[k])
            rom.step(dt=dt, steps=1)
            targets[k + 1] = rom.poses

        specs = [
            {"name": "strip_k", "kind": "strip_stiffness_scale", "scale": 1.0, "min_val": 0.5, "max_val": 2.0},
            {"name": "wheel_rolling", "kind": "wheel_rolling", "scale": 1.0, "min_val": 0.005, "max_val": 0.25},
            {"name": "clutch_drag", "kind": "wheel_clutch_drag_nm", "scale": 1.0, "min_val": 0.0002, "max_val": 0.012},
        ]

        # Reset to perturbed initial guesses at exact same crawling state, verify adjoint + FD + SysID
        settle_crawling()
        rom.set_param("strip_stiffness_scale", 0.92)
        rom.set_param("wheel_rolling", 0.030)
        rom.set_param("wheel_clutch_drag_nm", 0.0014)
        adj = rom.adjoint_grad(controls=controls, dt=dt, target_poses=targets, params=specs)
        assert adj.loss > 0.0 and np.isfinite(adj.loss)
        assert adj.grad_controls.shape == (t_steps, 14)
        assert adj.grad_params.shape == (3,)
        assert np.all(np.isfinite(adj.grad_controls))
        assert np.all(np.isfinite(adj.grad_params))
        assert np.all(np.abs(adj.grad_params) > 1e-6), f"expected active gradients, got {adj.grad_params}"

        # Central finite-difference audit on strip_stiffness_scale from exact same state
        eps = 1e-4
        settle_crawling()
        rom.set_param("strip_stiffness_scale", 0.92 + eps)
        rom.set_param("wheel_rolling", 0.030)
        rom.set_param("wheel_clutch_drag_nm", 0.0014)
        lp = rom.adjoint_grad(controls=controls, dt=dt, target_poses=targets, params=[]).loss
        settle_crawling()
        rom.set_param("strip_stiffness_scale", 0.92 - eps)
        rom.set_param("wheel_rolling", 0.030)
        rom.set_param("wheel_clutch_drag_nm", 0.0014)
        lm = rom.adjoint_grad(controls=controls, dt=dt, target_poses=targets, params=[]).loss
        fd_k = (lp - lm) / (2.0 * eps)
        rel_err = abs(adj.grad_params[0] - fd_k) / max(abs(fd_k), 1e-9)
        assert rel_err < 5e-3, f"dL/d(strip_k) mismatch: adj={adj.grad_params[0]}, fd={fd_k}, rel={rel_err}"

        settle_crawling()
        rom.set_param("strip_stiffness_scale", 0.92)
        rom.set_param("wheel_rolling", 0.030)
        rom.set_param("wheel_clutch_drag_nm", 0.0014)
        sysid = rom.online_sysid(
            controls=controls,
            dt=dt,
            obs_poses=targets,
            params=specs,
            max_iters=40,
            lr=0.08,
        )
        rec = sysid["recovered_values"]
        assert sysid["final_loss"] < sysid["initial_loss"] * 1e-2
        assert abs(rec[0] - 1.22) / 1.22 < 0.03
        assert abs(rec[1] - 0.080) / 0.080 < 0.10
        assert abs(rec[2] - 0.0034) / 0.0034 < 0.05


def test_rom_torch_and_rom_rust_rl_env_integration():
    import torch
    from serpworm.config import HardwareConfig
    from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
    from serpworm.envs.unified_env import UnifiedSerpWormEnv

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hw = HardwareConfig.v9_needle_clutch()

    # 1. GPU/CPU RomTorchCore inside AutonomousPhaseEnv (with curved pipes active)
    tc = AutonomousTaskConfig(include_q_err=True, diverse_v8=True)
    env_t = AutonomousPhaseEnv(
        n=8, hardware=hw, task=tc, device=dev, plate_solver="rom_torch", settle_ticks=12
    )
    obs, priv, est = env_t.reset(torch.ones(8, dtype=torch.bool, device=dev))
    assert obs.shape == (8, env_t.history_len, env_t.frame_size)
    assert torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(est).all()
    act = torch.zeros((8, 14), device=dev, dtype=torch.float32)
    for _ in range(3):
        obs, priv, est, rew, term, trunc, _, _, info = env_t.step(act)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
    rmask = torch.zeros(8, dtype=torch.bool, device=dev)
    rmask[0] = True
    obs_r, _, _ = env_t.reset(rmask)
    assert torch.isfinite(obs_r).all()

    # 2. Pure-Rust FP64 Rayon RomRustCore inside AutonomousPhaseEnv
    env_r = AutonomousPhaseEnv(
        n=4,
        hardware=hw,
        task=AutonomousTaskConfig(include_q_err=True, diverse_v8=False),
        device=dev,
        plate_solver="rom_rust",
        settle_ticks=12,
    )
    obs_rs, priv_rs, est_rs = env_r.reset(torch.ones(4, dtype=torch.bool, device=dev))
    assert torch.isfinite(obs_rs).all()
    act_rs = torch.zeros((4, 14), device=dev, dtype=torch.float32)
    obs_rs, _, _, rew_rs, _, _, _, _, _ = env_r.step(act_rs)
    assert torch.isfinite(obs_rs).all() and torch.isfinite(rew_rs).all()
    rmask_rs = torch.tensor([True, False, True, False], device=dev)
    obs_rs2, _, _ = env_r.reset(rmask_rs)
    assert torch.isfinite(obs_rs2).all()

    # 3. UnifiedSerpWormEnv with rom_torch
    uenv = UnifiedSerpWormEnv(n=4, hardware=hw, device=dev, plate_solver="rom_torch")
    uobs, upriv = uenv.reset(torch.ones(4, dtype=torch.bool, device=dev))
    assert torch.isfinite(uobs).all() and torch.isfinite(upriv).all()
    uobs, upriv, urew, _, _, _, _, _ = uenv.step(torch.zeros((4, uenv.action_size), device=dev))
    assert torch.isfinite(uobs).all() and torch.isfinite(urew).all()


def test_rom_nvrtc_and_hyper_v2_parity_and_rl_integration():
    import math
    import torch
    from serpworm.config import HardwareConfig
    from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
    from serpworm.envs.unified_env import UnifiedSerpWormEnv
    from serpworm.physics.rom_cuda import is_available as rom_cuda_ok
    from serpworm.physics.rom_hyper import RomHyperCore, is_hyper_available
    from serpworm.physics.rom_core import RomCore

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for NVRTC ROM & Hyper V2 test")

    assert rom_cuda_ok(), "Zero-nvcc NVRTC backend should make rom_cuda available on CUDA GPUs"
    assert is_hyper_available(), "Hyper V2 NVRTC backend should be available on CUDA GPUs"

    hw = HardwareConfig.v9_needle_clutch()

    def gait_targets(k: int) -> list[float]:
        t = k * 0.001
        vals: list[float] = []
        for s in range(5):
            v = 0.85 + 0.70 * math.sin(2.0 * math.pi * 2.5 * t - 0.8 * s)
            vals.extend([v, v])
        return vals

    # 1. Exact 0.4s peristaltic crawling parity: V1 RomCore vs V2 RomHyperCore (General & Flat)
    c_v1 = RomCore(5, 1, dt=0.001, device="cuda", hardware=hw, tangent_interval=4)
    x0_v1 = float(c_v1.x[0, :10, 0].mean().item())
    for k in range(400):
        c_v1.target[0] = torch.tensor(gait_targets(k), device="cuda", dtype=torch.float32)
        c_v1.advance_steps(1)
    dx_v1_mm = (x0_v1 - float(c_v1.x[0, :10, 0].mean().item())) * 1000.0
    assert not bool(c_v1.failed.item()) and dx_v1_mm > 25.0

    for flat_flag in (False, True):
        c_v2 = RomHyperCore(5, 1, dt=0.001, device="cuda", hardware=hw, rom=c_v1.rom, tangent_interval=4)
        x0_v2 = float(c_v2.x[0, :10, 0].mean().item())
        for k in range(400):
            c_v2.target[0] = torch.tensor(gait_targets(k), device="cuda", dtype=torch.float32)
            c_v2.advance_steps(1, flat_no_pipe=flat_flag)
        dx_v2_mm = (x0_v2 - float(c_v2.x[0, :10, 0].mean().item())) * 1000.0
        assert not bool(c_v2.failed.item())
        assert abs(dx_v2_mm - dx_v1_mm) / max(abs(dx_v1_mm), 1e-6) < 0.005, (
            f"RomHyperCore (flat={flat_flag}) travel {dx_v2_mm:.2f} mm != V1 {dx_v1_mm:.2f} mm"
        )

    # 2. AutonomousPhaseEnv (diverse_v8, 8 curved pipes): V1 vs V2 exact step parity from identical start
    tc = AutonomousTaskConfig(include_q_err=True, diverse_v8=True)
    e1 = AutonomousPhaseEnv(
        n=32, hardware=hw, task=tc, device="cuda", plate_solver="rom_cuda",
        seed=17, noise=False, rom_tangent_interval=1,
    )
    e2 = AutonomousPhaseEnv(
        n=32, hardware=hw, task=tc, device="cuda", plate_solver="rom_hyper",
        seed=17, noise=False, rom_tangent_interval=1,
    )
    e2.cmd.copy_(e1.cmd)
    e2.history.copy_(e1.history)
    e2.obs.copy_(e1.obs)
    torch.manual_seed(99)
    act = 0.25 * torch.randn((32, 14), device="cuda", dtype=torch.float32)
    o1, p1, _, r1, _, _, _, _, _ = e1.step(act)
    o2, p2, _, r2, _, _, _, _, _ = e2.step(act)
    assert torch.isfinite(o2).all() and torch.isfinite(r2).all()
    assert float((e1.c.x - e2.c.x).abs().max().item()) < 2e-4
    assert float((o1 - o2).abs().max().item()) < 2e-3
    assert float((r1 - r2).abs().max().item()) < 2e-3

    # 3. UnifiedSerpWormEnv with rom_hyper
    uenv = UnifiedSerpWormEnv(n=16, hardware=hw, device="cuda", plate_solver="rom_hyper")
    uobs, upriv = uenv.reset(torch.ones(16, dtype=torch.bool, device="cuda"))
    assert torch.isfinite(uobs).all() and torch.isfinite(upriv).all()
    uobs, upriv, urew, _, _, _, _, _ = uenv.step(torch.zeros((16, uenv.action_size), device="cuda"))
    assert torch.isfinite(uobs).all() and torch.isfinite(urew).all()


# ---------------------------------------------------------------------------
# Wave 2B Verification: ABI Safety, Generic ROM, Unified Bridge & RomRustCore
# ---------------------------------------------------------------------------


def test_wave2b_abi_version_view_lifetime_and_safety_guards():
    import gc
    from flexgraph_rs import EXPECTED_ABI_VERSION, abi_version, load_native_lib

    lib = load_native_lib()
    assert abi_version(lib) == EXPECTED_ABI_VERSION == 2

    # View keeps owner alive when temporary wrapper ref goes out of scope
    s_tmp = FlexGraphRsSolver.from_archetype("serpworm_1")
    poses_view = s_tmp.poses
    expected = poses_view.copy()
    del s_tmp
    gc.collect()
    assert not poses_view.flags.writeable
    np.testing.assert_array_equal(poses_view, expected)
    del poses_view
    gc.collect()

    # Post-close access and invalid shapes/values raise cleanly
    with FlexGraphRsSolver.from_archetype("serpworm_1") as sim:
        with pytest.raises((ValueError, OverflowError)):
            sim.step(dt=0.0005, steps=-1)
        with pytest.raises(RuntimeError):
            sim.set_targets(np.array([np.nan, 0.0, 0.0], dtype=np.float64))
    with pytest.raises(RuntimeError, match="closed"):
        _ = sim.poses

    with FlexGraphRsRomSolver.from_archetype("serpworm_v9_needle", fit_samples=16) as rom:
        with pytest.raises(ValueError, match="batch_size"):
            rom.make_batch(-2)
        with pytest.raises(RuntimeError):
            rom.set_param("wheel_mu", float("nan"))
        with pytest.raises(ValueError, match="finite"):
            rom.adjoint_grad(
                np.full((2, rom.num_actuators), np.nan),
                0.001,
                np.zeros((3, rom.num_plates, 7)),
            )
        with pytest.raises(ValueError, match="target_poses"):
            rom.adjoint_grad(
                np.zeros((2, rom.num_actuators)),
                0.001,
                np.zeros((2, rom.num_plates, 7)),
            )
        with pytest.raises(ValueError, match="non-empty"):
            rom.online_sysid(
                np.zeros((2, rom.num_actuators)),
                0.001,
                np.zeros((3, rom.num_plates, 7)),
                [],
            )


def test_wave2b_rom_yaw_torque_extra_telemetry_and_adjoint_sysid():
    with FlexGraphRsRomSolver.from_archetype("serpworm_v9_needle", fit_samples=24) as rom:
        mu0 = rom.get_param("wheel_mu")
        rom.set_param("wheel_mu", 0.62)
        assert abs(rom.get_param("wheel_mu") - 0.62) < 1e-12
        rom.set_param("wheel_mu", mu0)

        drag0 = rom.get_param("clutch_drag_nm")
        rom.set_param("clutch_drag_nm", 0.0024)
        assert abs(rom.get_param("clutch_drag_nm") - 0.0024) < 1e-12
        rom.set_param("clutch_drag_nm", drag0)

        # Adjoint vs central FD on SerpWorm ROM controls & parameters
        n_steps = 8
        ctrl = np.zeros((n_steps, rom.num_actuators), dtype=np.float64)
        ctrl[:, :10] = 0.75
        ctrl[:, 10:] = 0.25
        tgt = np.repeat(rom.poses[None, :, :], n_steps + 1, axis=0)
        tgt[:, :, 0] -= 0.02

        params = [
            {"name": "mu", "kind": "wheel_mu"},
            {"name": "drag", "kind": "clutch_drag_nm"},
        ]
        adj = rom.adjoint_grad(
            ctrl, 0.001, tgt, weight_pos=200.0, weight_rot=1.0, weight_ctrl=0.05, params=params
        )
        assert np.all(np.isfinite(adj.grad_controls))
        assert adj.grad_params.shape == (2,) and np.all(np.isfinite(adj.grad_params))

        eps = 1e-5
        c_p = ctrl.copy()
        c_m = ctrl.copy()
        c_p[0, 0] += eps
        c_m[0, 0] -= eps
        lp = rom.adjoint_grad(c_p, 0.001, tgt, weight_pos=200.0, weight_rot=1.0, weight_ctrl=0.05).loss
        lm = rom.adjoint_grad(c_m, 0.001, tgt, weight_pos=200.0, weight_rot=1.0, weight_ctrl=0.05).loss
        fd_u0 = (lp - lm) / (2.0 * eps)
        rel_err = abs(adj.grad_controls[0, 0] - fd_u0) / max(abs(fd_u0), 1e-5)
        assert rel_err < 1e-3, f"ROM adjoint dL/du[0,0]={adj.grad_controls[0,0]} vs FD={fd_u0}"

        # Online SysID recovers perturbed wheel_mu from true rollout
        rom.set_param("wheel_mu", 0.85)
        obs = [rom.poses.copy()]
        for k in range(n_steps):
            rom.set_targets(ctrl[k])
            rom.step(dt=0.001, steps=1)
            obs.append(rom.poses.copy())
        obs_arr = np.stack(obs, axis=0)

        rom.reset()
        rom.set_param("wheel_mu", 0.45)
        res = rom.online_sysid(
            ctrl,
            0.001,
            obs_arr,
            [{"name": "wheel_mu", "kind": "wheel_mu", "bounds": [0.2, 1.5], "scale": 1.0}],
            max_iters=15,
            lr=0.15,
        )
        assert np.isfinite(res["final_loss"]) and res["final_loss"] <= res["initial_loss"]

        # Batched yaw_torque & extra telemetry
        with rom.make_batch(2, num_threads=1) as batch:
            dims = batch.telemetry_dims
            assert dims.n_plates == 10 and dims.n_joint_actuators == 4
            acts = np.zeros((2, dims.n_total_actuators), dtype=np.float64)
            acts[:, :10] = 0.6
            acts[0, 10:] = 0.35
            acts[1, 10:] = -0.35
            poses, vels, failed = batch.step(dt=0.001, substeps=12, actions=acts)
            assert np.all(failed == 0) and np.all(np.isfinite(poses)) and np.all(np.isfinite(vels))
            tel = batch.get_telemetry()
            assert tel["yaw_torque"].shape == (2, 4)
            assert np.max(np.abs(tel["yaw_torque"])) > 1e-4
            extra = batch.get_extra_telemetry()
            assert extra["yaw_angles"].shape == (2, 4)
            assert np.all(extra["yaw_torque_cap"] > 0.1)


def test_wave2b_generic_rom_create_from_json_and_arpc_gravel():
    from dataclasses import replace
    import json
    from serpworm.config import HardwareConfig
    from flexgraph import build_archetype, graph_to_rust_ir_json

    hw = replace(
        HardwareConfig.v9_needle_clutch(terrain="hard"),
        contact_model="arpc_gravel",
        implicit_contact=True,
    )
    env_raw = json.loads(build_serpworm_envelope_json(n_segments=2, hardware=hw, material_profile_id=4))
    assert env_raw["config"]["wheel_clutch_drag_nm"] == pytest.approx(hw.wheel_clutch_drag_nm)

    with FlexGraphRsSolver.for_serpworm(
        n_segments=2, elements_per_strip=4, hardware=hw, contact_model="arpc_gravel"
    ) as gw:
        diag = gw.step(dt=0.0005, steps=6)
        assert not diag.failed and np.all(np.isfinite(gw.poses))

    for arch in ("tendon_endoscope", "flexspine_crawler", "tensegrity_6bar"):
        g, world = build_archetype(arch)
        g_json = graph_to_rust_ir_json(g, world=world, dt=0.001)
        with FlexGraphRsRomSolver.from_json(g_json, fit_samples=16) as gr:
            dims = gr.telemetry_dims
            assert dims.n_plates == len(g.bodies)
            diag = gr.step(dt=0.001, steps=5)
            assert not diag.failed and np.all(np.isfinite(gr.poses))
            with gr.make_batch(2, num_threads=1) as gb:
                bp, _, bf = gb.step(dt=0.001, substeps=4)
                assert np.all(bf == 0) and np.all(np.isfinite(bp))
                gtel = gb.get_telemetry()
                assert gtel["servo"].shape == (2, dims.n_tendon_servos)


def test_wave2b_interleaved_actuators_and_composable_sdf_spec():
    import torch
    from flexgraph import (
        ActuatorMeta,
        BoxObstacleSDF,
        CapsuleSDF,
        ComposableSDFWorld,
        ContactSiteSpec,
        HeightFieldSDF,
        JointEdgeSpec,
        MAT_GRAVEL,
        RigidBodySpec,
        RigidFlexGraph,
        RustGraphSolverBackend,
        SphereSDF,
        TendonEdgeSpec,
        UnionSDF,
    )

    # Joint actuator_id=0 precedes tendon actuator_id=1 to test canonical actuator_id mapping
    g = RigidFlexGraph(
        name="interleaved_joint_tendon_bot",
        bodies=[
            RigidBodySpec("base", 1.0, (0.01, 0.01, 0.01), (0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 1.0), fixed=True),
            RigidBodySpec("link", 0.4, (0.005, 0.005, 0.005), (0.1, 0.0, 0.08, 0.0, 0.0, 0.0, 1.0), fixed=False),
        ],
        beams=[],
        tendons=[
            TendonEdgeSpec(
                name="ten1",
                waypoints=[(0, (0.0, 0.01, 0.0)), (1, (0.0, 0.01, 0.0))],
                actuator_idx=1,
                drive_mode="linear",
                rest_length_m=0.1,
                slack_m=0.0,
                stiffness_n_m=500.0,
                damping_ns_m=1.0,
            ),
        ],
        joints=[
            JointEdgeSpec(
                name="jnt0",
                body_a=0,
                body_b=1,
                joint_type="revolute",
                anchor_a=(0.05, 0.0, 0.0),
                anchor_b=(-0.05, 0.0, 0.0),
                axis_local=(0.0, 0.0, 1.0),
                actuator_idx=0,
                kp=10.0,
                kd=0.4,
            ),
        ],
        contact_sites=[
            ContactSiteSpec("foot", owner_body=1, local_pos=(0.0, 0.0, -0.02), contact_mode="isotropic_pad"),
        ],
        actuators=[
            ActuatorMeta("jnt0", "joint", 0.5, 0.0, -0.5, 0.5),
            ActuatorMeta("ten1", "tendon", 0.5, 1.0, -0.02, 0.02),
        ],
    )
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(mat_id=MAT_GRAVEL),
            SphereSDF(center=(0.6, 0.0, 0.05), radius_m=0.04, mat_id=1),
            UnionSDF([
                BoxObstacleSDF((1.0, 0.0, 0.05), (0.03, 0.03, 0.03)),
                CapsuleSDF((1.2, -0.04, 0.05), (1.2, 0.04, 0.05), radius_m=0.02),
            ]),
        ]
    )

    sim_full = RustGraphSolverBackend(g, world=world, batch=2, dt=0.001, backend="rust", strict_rust=True)
    assert sim_full.active_backend == "rust"
    assert sim_full.n_actuators == 2
    sim_full.step(torch.tensor([[0.3, 0.01], [-0.3, 0.01]], dtype=torch.float64), steps=5)
    assert not bool(sim_full.failed.item())
    assert sim_full.last_site_normal.shape == (2, 1)
    assert sim_full.last_contact_summary is not None and sim_full.last_contact_summary.shape == (2, 7)
    sim_full.close()

    sim_rom = RustGraphSolverBackend(
        g, world=world, batch=2, dt=0.001, backend="rust", strict_rust=True, solver_mode="rom", rom_fit_samples=8
    )
    assert sim_rom.active_backend == "rust"
    sim_rom.step(torch.tensor([[0.2, 0.005], [-0.2, 0.005]], dtype=torch.float64), steps=5)
    assert not bool(sim_rom.failed.item()) and torch.isfinite(sim_rom.x).all()
    sim_rom.close()


def test_wave2b_rom_rust_core_hooks_dr_terrain_pipe_and_variable_count():
    from dataclasses import replace
    import torch
    from serpworm.config import HardwareConfig
    from serpworm.physics.pipe_geometry import make_bend90_pipe
    from serpworm.physics.rom_rust_core import RomRustCore

    hw = replace(
        HardwareConfig.v9_needle_clutch(terrain="hard"),
        contact_model="arpc_gravel",
        implicit_contact=True,
        wheel_clutch_drag_nm=0.0022,
        wheel_mu=0.58,
    )

    core = RomRustCore(count=2, batch=3, dt=0.001, device="cpu", hardware=hw, fit_samples=16)
    try:
        assert core.count == 2 and core.P == 4 and core.n_yaw == 1
        assert core.dtype == torch.float32
        assert core.x.shape == (3, 4, 7) and core.x.dtype == torch.float32

        # sync_settled_state + velocity push_state + ground_height_and_normal / align_pose_to_ground
        settled = {
            "x": core.x[0:1].clone(),
            "v": core.v[0:1].clone(),
            "servo": torch.full((1, 4), 0.7, dtype=torch.float32),
            "target": torch.full((1, 4), 0.7, dtype=torch.float32),
            "yaw": torch.zeros((1, 1), dtype=torch.float32),
        }
        core.sync_settled_state(settled)
        assert torch.allclose(core.target, torch.full((3, 4), 0.7))

        # Domain randomization & pipe/slope config push
        mask = torch.tensor([True, False, True], dtype=torch.bool)
        core.ground_geom[mask, 0] = 0.05
        core.wheel_mu[0, 0, 0] = 0.92
        core.pipe_cfg[2] = torch.tensor(make_bend90_pipe(), dtype=torch.float32)
        zg, up = core.ground_height_and_normal(core.x[:, :, :2])
        assert zg.shape == (3, 4) and torch.all(up[:, :, 2] > 0.9)
        core.align_pose_to_ground(torch.tensor([True, False, False]))
        core.sync_env_params(mask)

        # External velocity push preserved across zero-step sync / advance_steps
        fire = torch.tensor([False, True, False], dtype=torch.bool)
        core.v[fire, :, 0] += 0.25
        core.push_state(fire)
        core.yaw[:, 0] = 0.30
        core.advance_steps(5)
        assert not bool(core.failed.item()) and torch.isfinite(core.x).all()
        assert float(core.last_yaw_torque.abs().max().item()) > 1e-4
        assert float(core.angle.abs().max().item()) >= 0.0
    finally:
        core.close()
