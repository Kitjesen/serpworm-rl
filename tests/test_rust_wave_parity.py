"""End-to-end FP64 parity and physics-invariant tests for ``flexgraph.rust_wave`` (Waves 1-16).

Skips cleanly when ``fg_ffi`` has not been built with Wave 1-16 C-ABI exports.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flexgraph.actuators.muscle import (
    MuscleActuatorCfg,
    MuscleActuatorModel,
    muscle_dynamics,
    muscle_fl,
    muscle_fp,
    muscle_fv,
)
from flexgraph.continuum.terramech_heightfield_gpu import TERRAMECH_PRESETS
from flexgraph.control.diff_ik import (
    DifferentialIKCfg,
    DifferentialIKController,
    OperationalSpaceController,
    OperationalSpaceControllerCfg,
    compute_body_fk,
    compute_body_jacobian,
    compute_rnea,
)
from flexgraph.featherstone.tree import (
    build_go2_rigid_quadruped_graph,
    compile_articulation_tree,
)
from flexgraph.rust_wave import (
    RustCosseratRodSolver,
    RustDfsphSolver,
    RustGridHeightField,
    RustTerramechTerrain,
    RustVbdTetSolver,
    RustWaveGpuCcd,
    RustWaveGpuCosserat,
    RustWaveGpuTerramech,
    RustWaveGpuVbd,
    ccd_solve_batch_rust,
    ccd_sphere_plane_rust,
    ccd_sphere_sphere_rust,
    control_body_jacobian_rust,
    control_diff_ik_batch_rust,
    control_osc_torque_rust,
    control_rnea_rust,
    ft_eval_batch_rust,
    imu_eval_batch_rust,
    is_rust_wave_available,
    is_rust_wave_gpu_available,
    mpm_cuda_source_rust,
    mpm_eval_stress_batch_rust,
    muscle_curves_rust,
    muscle_dynamics_rust,
    muscle_step_batch_rust,
    parse_mjcf_extensions_rust,
    probe_wave_gpu_compile_rust,
    sensor_bank_eval_rust,
)
from flexgraph.sensors.imu_contact_gpu import (
    ForceTorqueSensorCfg,
    GpuForceTorqueSensor,
    GpuImuSensor,
    ImuSensorCfg,
)

# Only skip the module if the fg_ffi library itself is missing / Wave 1-16 symbols are not built.
# Real binding, symbol-mismatch, or unexpected import errors must fail instead of silently skipping.
pytestmark = pytest.mark.skipif(
    not is_rust_wave_available(),
    reason='fg_ffi Wave 1-16 C-ABI not built',
)


def test_mjcf_parse_extensions_all_six_sections() -> None:
    xml = """
    <mujoco model="wave_ext_test">
      <asset>
        <hfield name="hf0" nrow="2" ncol="2" size="1.5 2.0 0.5 0.1" elevation="0 0.5 1 0.25"/>
      </asset>
      <worldbody>
        <body name="torso" pos="0 0 0.5">
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <geom name="g0" type="sphere" size="0.05"/>
          <site name="imu_site" pos="0 0 0"/>
        </body>
        <body name="calf" pos="0 0 0.2">
          <geom name="g1" type="sphere" size="0.03"/>
        </body>
      </worldbody>
      <contact>
        <exclude body1="torso" body2="calf"/>
        <pair name="p0" geom1="g0" geom2="g1" condim="4" friction="0.8 0.01 0.001"
              solref="0.02 1.0" solimp="0.9 0.95 0.001" margin="0.002" gap="0.0"/>
      </contact>
      <actuator>
        <muscle name="m0" joint="j0" range="0.75 1.05" scale="250" timeconst="0.015 0.05"/>
      </actuator>
      <sensor>
        <accelerometer name="acc0" site="imu_site" noise="0.01" cutoff="100"/>
        <gyro name="gyr0" site="imu_site"/>
      </sensor>
      <keyframe>
        <key name="stand" time="0.25" qpos="0.1" qvel="0.2" ctrl="0.5"/>
      </keyframe>
    </mujoco>
    """
    ext = parse_mjcf_extensions_rust(xml)
    assert len(ext['hfields']) == 1
    assert ext['hfields'][0]['name'] == 'hf0'
    assert ext['hfields'][0]['nrow'] == 2 and ext['hfields'][0]['ncol'] == 2
    assert len(ext['keyframes']) == 1
    assert ext['keyframes'][0]['name'] == 'stand'
    assert math.isclose(ext['keyframes'][0]['time'], 0.25, abs_tol=1e-12)
    assert len(ext['contact_excludes']) == 1
    assert ext['contact_excludes'][0]['body1'] == 'torso'
    assert len(ext['contact_pairs']) == 1
    assert ext['contact_pairs'][0]['condim'] == 4
    assert len(ext['muscles']) == 1
    assert ext['muscles'][0]['name'] == 'm0'
    assert len(ext['sensors']) == 2
    assert ext['sensors'][0]['name'] == 'acc0'


def test_grid_heightfield_kinds_and_finite_diff_normal() -> None:
    with RustGridHeightField.from_stairs(
        61, 5, (0.0, 3.0), (-0.5, 0.5), 0.5, 0.08, flat_start_x=1.0, ascending=True
    ) as hf:
        phi_n, h_n = hf.sample_batch([(0.4, 0.0), (1.6, 0.0), (2.2, 0.0)])
        assert phi_n is not None and h_n is not None
        assert abs(h_n[0, 0]) < 1e-12
        assert abs(h_n[1, 0] - 0.08) < 1e-12
        assert abs(h_n[2, 0] - 0.16) < 1e-12
        assert abs(phi_n[1, 0] + 0.08 * h_n[1, 3]) < 1e-12

    with RustGridHeightField.from_perlin(
        21, 21, (-2.0, 2.0), (-2.0, 2.0), 0.08, octaves=3, freq=0.7, seed=17, interp='bicubic'
    ) as hf:
        eps = 1e-6
        px, py = 0.23, -0.41
        _, h_n = hf.sample_batch(
            [(px, py), (px + eps, py), (px - eps, py), (px, py + eps), (px, py - eps)],
            want_phi=False,
        )
        assert h_n is not None
        hx = (h_n[1, 0] - h_n[2, 0]) / (2.0 * eps)
        hy = (h_n[3, 0] - h_n[4, 0]) / (2.0 * eps)
        n_fd = np.array([-hx, -hy, 1.0], dtype=np.float64)
        n_fd /= np.linalg.norm(n_fd)
        assert np.linalg.norm(h_n[0, 1:4] - n_fd) < 1e-6

    with RustGridHeightField.from_stepping_stones(
        16, 16, (-1.0, 1.0), (-1.0, 1.0), 0.3, 0.15, 0.2, height_jitter=0.03, seed=5
    ) as hf:
        _, h_n = hf.sample_batch([(0.0, 0.0), (0.35, 0.25)], want_phi=False)
        assert h_n is not None and np.all(np.isfinite(h_n))

    with RustGridHeightField.from_grid(
        [0.0, 0.1, 0.2, 0.3], 2, 2, (0.0, 1.0), (0.0, 1.0), z_offset=0.05, interp='bilinear'
    ) as hf:
        _, h_n = hf.sample_batch([(0.0, 0.0), (0.5, 0.5)], want_phi=False)
        assert h_n is not None
        assert abs(h_n[0, 0] - 0.05) < 1e-12
        assert abs(h_n[1, 0] - 0.20) < 1e-12

    with RustGridHeightField.from_mjcf_hfield(
        [1.0, 1.0, 0.0, 0.0], 2, 2, (1.0, 1.0, 0.5, 0.1), pos=(0.0, 0.0, 0.2), flip_rows=True
    ) as hf:
        _, h_n = hf.sample_batch([(0.0, 1.0), (0.0, -1.0)], want_phi=False)
        assert h_n is not None
        assert abs(h_n[0, 0] - 0.7) < 1e-12
        assert abs(h_n[1, 0] - 0.2) < 1e-12


def test_muscle_curves_dynamics_and_batch_parity() -> None:
    lmin, lmax, fvmax, fpmax = 0.5, 1.6, 1.2, 1.3
    for L in (0.4, 0.6, 0.75, 1.0, 1.2, 1.3, 1.5, 1.75):
        for V in (-1.2, -0.5, 0.0, 0.1, 0.25, 0.6):
            fl_rs, fv_rs, fp_rs = muscle_curves_rust(
                L, V, lmin=lmin, lmax=lmax, fvmax=fvmax, fpmax=fpmax
            )
            fl_py = float(muscle_fl(torch.tensor(L, dtype=torch.float64), lmin, lmax).item())
            fv_py = float(muscle_fv(torch.tensor(V, dtype=torch.float64), fvmax).item())
            fp_py = float(muscle_fp(torch.tensor(L, dtype=torch.float64), lmax, fpmax).item())
            assert abs(fl_rs - fl_py) < 1e-12
            assert abs(fv_rs - fv_py) < 1e-12
            assert abs(fp_rs - fp_py) < 1e-12

    for ctrl in (-0.1, 0.0, 0.25, 0.5, 0.85, 1.2):
        for act in (0.0, 0.2, 0.5, 0.9, 1.0):
            for ts in (0.0, 0.05):
                d_rs = muscle_dynamics_rust(ctrl, act, tau_act=0.012, tau_deact=0.045, tau_smooth=ts)
                d_py = float(
                    muscle_dynamics(
                        torch.tensor(ctrl, dtype=torch.float64),
                        torch.tensor(act, dtype=torch.float64),
                        0.012,
                        0.045,
                        ts,
                    ).item()
                )
                assert abs(d_rs - d_py) < 1e-12

    cfg_dict = {
        'range_min': 0.72,
        'range_max': 1.08,
        'force': -1.0,
        'scale': 320.0,
        'lmin': 0.5,
        'lmax': 1.6,
        'vmax': 1.4,
        'fpmax': 1.3,
        'fvmax': 1.2,
        'tau_act': 0.015,
        'tau_deact': 0.045,
        'tau_smooth': 0.02,
        'gear': 2.5,
        'lengthrange': [-0.8, 0.9],
        'acc0': 1.2,
    }
    py_cfg = MuscleActuatorCfg(**{**cfg_dict, 'lengthrange': tuple(cfg_dict['lengthrange'])})
    length = np.array([-0.5, -0.1, 0.25, 0.7], dtype=np.float64)
    vel = np.array([-0.4, 0.0, 0.15, -0.05], dtype=np.float64)
    ctrl = np.array([1.0, 0.3, 0.0, 0.75], dtype=np.float64)
    act0 = np.array([0.1, 0.6, 0.8, 0.2], dtype=np.float64)
    dt = 0.008

    py_model = MuscleActuatorModel(py_cfg, n_muscles=4, batch=1, device='cpu', dtype=torch.float64)
    py_model.act.copy_(torch.tensor(act0, dtype=torch.float64).unsqueeze(0))
    tau_py, info_py = py_model.step(
        torch.tensor(length, dtype=torch.float64),
        torch.tensor(vel, dtype=torch.float64),
        torch.tensor(ctrl, dtype=torch.float64),
        dt,
    )
    act_rs, force_rs = muscle_step_batch_rust(length, vel, ctrl, act0, dt, cfg=cfg_dict)
    assert np.max(np.abs(act_rs - info_py['act'].squeeze(0).numpy())) < 1e-12
    assert np.max(np.abs(force_rs - info_py['force'].squeeze(0).numpy())) < 1e-12
    assert np.max(np.abs(force_rs * cfg_dict['gear'] - tau_py.squeeze(0).numpy())) < 1e-12


def test_mpm_eval_stress_batch_all_five_materials() -> None:
    src = mpm_cuda_source_rust()
    assert 'mpm' in src.lower() and len(src) > 200

    f_eye = np.eye(3, dtype=np.float64)
    # 1. Drucker-Prager: rest zero stress, tension apex return vc_new > 0 and zero stress
    f_dp = np.stack([f_eye, 1.2 * f_eye], axis=0)
    dp_res = mpm_eval_stress_batch_rust(
        f_dp,
        cfg={
            'kind': 'drucker_prager',
            'youngs_modulus': 2.5e5,
            'poisson_ratio': 0.30,
            'friction_angle_deg': 34.0,
            'cohesion_pa': 0.0,
        },
        vc=[0.0, 0.0],
    )
    assert dp_res['tau'] is not None and np.max(np.abs(dp_res['tau'])) < 1e-9
    assert dp_res['cauchy'] is not None and np.max(np.abs(dp_res['cauchy'])) < 1e-9
    assert dp_res['vc'] is not None and dp_res['vc'][1] > 0.0

    # 2. Snow: rest zero stress + heavy compression yields plastic compaction
    snow_rest = mpm_eval_stress_batch_rust(f_eye, cfg={'kind': 'snow'})
    assert snow_rest['tau'] is not None and np.max(np.abs(snow_rest['tau'])) < 1e-9
    snow_comp = mpm_eval_stress_batch_rust(0.85 * f_eye, cfg={'kind': 'snow'}, vc=[0.0])
    assert snow_comp['vc'] is not None and snow_comp['vc'][0] < 0.0

    # 3. Von Mises: rest zero stress + deviatoric shear yields bounded stress
    vm_rest = mpm_eval_stress_batch_rust(f_eye, cfg={'kind': 'von_mises', 'yield_stress_pa': 2000.0})
    assert vm_rest['tau'] is not None and np.max(np.abs(vm_rest['tau'])) < 1e-9
    f_shear = f_eye.copy()
    f_shear[0, 1] = 0.25
    vm_y = mpm_eval_stress_batch_rust(
        f_shear,
        cfg={'kind': 'von_mises', 'youngs_modulus': 1e5, 'poisson_ratio': 0.3, 'yield_stress_pa': 1000.0},
    )
    assert vm_y['tau'] is not None and np.all(np.isfinite(vm_y['tau']))
    assert vm_y['tau'][0, 0, 1] > 0.0

    # 4. Fluid: rest zero stress + compression gives positive pressure (negative diagonal Cauchy)
    fl_rest = mpm_eval_stress_batch_rust(f_eye, cfg={'kind': 'fluid'})
    assert fl_rest['cauchy'] is not None and np.max(np.abs(fl_rest['cauchy'])) < 1e-9
    fl_comp = mpm_eval_stress_batch_rust(
        0.95 * f_eye,
        cfg={'kind': 'fluid', 'fluid_bulk': 20000.0, 'fluid_gamma': 7.0, 'fluid_visc': 0.05},
    )
    assert fl_comp['cauchy'] is not None
    assert fl_comp['cauchy'][0, 0, 0] < -1000.0
    assert fl_comp['cauchy'][0, 1, 1] < -1000.0
    assert fl_comp['cauchy'][0, 2, 2] < -1000.0

    # 5. Corotated: rest zero stress + uniaxial stretch gives positive diagonal stress
    co_rest = mpm_eval_stress_batch_rust(f_eye, cfg={'kind': 'corotated'})
    assert co_rest['tau'] is not None and np.max(np.abs(co_rest['tau'])) < 1e-9
    f_str = np.diag([1.1, 1.0, 1.0])
    co_str = mpm_eval_stress_batch_rust(f_str, cfg={'kind': 'corotated'})
    assert co_str['tau'] is not None and co_str['tau'][0, 0, 0] > 0.0


def test_ccd_closed_form_and_batch_queries() -> None:
    # Sphere vs plane: z goes 1.0 -> -1.0, r=0.2, plane z=0 => toi = (1.0 - 0.2) / 2.0 = 0.4
    hit, toi, pt, n = ccd_sphere_plane_rust((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), 0.2, (0.0, 0.0, 1.0), 0.0)
    assert hit
    assert abs(toi - 0.4) < 1e-12
    assert np.linalg.norm(pt - np.array([0.0, 0.0, 0.0])) < 1e-12
    assert np.linalg.norm(n - np.array([0.0, 0.0, 1.0])) < 1e-12

    # Head-on spheres: a goes -1 -> 1 (ra=0.2), b goes 1 -> -1 (rb=0.3)
    # Initial distance 2.0, closing speed 4.0, r_sum=0.5 => toi = 1.5 / 4.0 = 0.375
    hit_s, toi_s, pt_s, n_s = ccd_sphere_sphere_rust(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2, (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.3
    )
    assert hit_s
    assert abs(toi_s - 0.375) < 1e-12
    assert np.linalg.norm(pt_s - np.array([-0.05, 0.0, 0.0])) < 1e-12
    assert np.linalg.norm(n_s - np.array([-1.0, 0.0, 0.0])) < 1e-12

    batch_res = ccd_solve_batch_rust(
        [
            {
                'SpherePlane': {
                    'a0': [0.0, 0.0, 1.0],
                    'a1': [0.0, 0.0, -1.0],
                    'radius': 0.2,
                    'plane_normal': [0.0, 0.0, 1.0],
                    'plane_offset': 0.0,
                }
            },
            {
                'SphereSphere': {
                    'a0': [-1.0, 0.0, 0.0],
                    'a1': [1.0, 0.0, 0.0],
                    'ra': 0.2,
                    'b0': [1.0, 0.0, 0.0],
                    'b1': [-1.0, 0.0, 0.0],
                    'rb': 0.3,
                }
            },
            {
                'SpherePlane': {
                    'a0': [0.0, 0.0, 2.0],
                    'a1': [0.0, 0.0, 1.5],
                    'radius': 0.2,
                    'plane_normal': [0.0, 0.0, 1.0],
                    'plane_offset': 0.0,
                }
            },
        ]
    )
    assert len(batch_res) == 3
    assert batch_res[0]['hit'] and abs(batch_res[0]['toi'] - 0.4) < 1e-12
    assert batch_res[1]['hit'] and abs(batch_res[1]['toi'] - 0.375) < 1e-12
    assert (not batch_res[2]['hit']) and abs(batch_res[2]['toi'] - 1.0) < 1e-12


def test_control_rnea_jacobian_diff_ik_and_osc_parity() -> None:
    graph = build_go2_rigid_quadruped_graph()
    tree = compile_articulation_tree(graph)
    nv = tree.n_v
    q = np.asarray(tree.q_default, dtype=np.float64)
    qd = np.array([0.15 * math.sin(i * 0.9) for i in range(nv)], dtype=np.float64)
    qdd = np.array([-0.25 * math.cos(i * 1.2) for i in range(nv)], dtype=np.float64)

    q_t = torch.tensor(q, dtype=torch.float64)
    qd_t = torch.tensor(qd, dtype=torch.float64)
    qdd_t = torch.tensor(qdd, dtype=torch.float64)

    # 1. RNEA + CRBA identity and Python parity
    tau_py = compute_rnea(tree, q_t, qd_t, qdd_t, mass_scale=1.0).squeeze(0).numpy()
    rnea_full = control_rnea_rust(tree, q, qd=qd, qdd=qdd, mass_scale=1.0, include_mass_matrix=True)
    rnea_bias = control_rnea_rust(tree, q, qd=qd, mass_scale=1.0)
    assert np.max(np.abs(rnea_full['tau'] - tau_py)) < 1e-11
    m_mat = rnea_full['mass_matrix']
    c_bias = rnea_bias['tau']
    assert np.max(np.abs(rnea_full['tau'] - (m_mat @ qdd + c_bias))) < 1e-11

    # 2. Body FK & analytical geometric Jacobian parity
    off = (0.0, 0.0, -0.213)
    p_py_t, q_py_t = compute_body_fk(tree, q_t, 3, off, is_graph_body=False)
    j_py = compute_body_jacobian(tree, q_t, 3, off, is_graph_body=False).squeeze(0).numpy()
    jac_rs = control_body_jacobian_rust(tree, q, 3, local_offset=off, is_graph_body=False)
    assert np.linalg.norm(jac_rs['pos'] - p_py_t.squeeze(0).numpy()) < 1e-11
    assert np.linalg.norm(jac_rs['quat_xyzw'] - q_py_t.squeeze(0).numpy()) < 1e-11
    assert np.max(np.abs(jac_rs['jacobian'] - j_py)) < 1e-11

    # 3. Diff-IK DLS batch parity
    tgt1 = jac_rs['pos'] + np.array([0.03, 0.0, 0.02])
    tgt2 = jac_rs['pos'] + np.array([-0.02, 0.01, -0.01])
    ik_py_ctrl = DifferentialIKController(
        DifferentialIKCfg(command_type='position', ik_method='dls', ik_params={'lambda_val': 0.05}),
        tree=tree,
        body_idx=3,
        local_offset=off,
        device='cpu',
        dtype=torch.float64,
    )
    tgts_t = torch.tensor(np.stack([tgt1, tgt2], axis=0), dtype=torch.float64)
    q_batch_t = q_t.unsqueeze(0).repeat(2, 1)
    ik_py_ctrl.set_command(tgts_t)
    q_des_py_t, dq_py_t = ik_py_ctrl.compute(q_batch_t)
    q_des_py = q_des_py_t.numpy()
    dq_py = dq_py_t.numpy()
    ik_rs = control_diff_ik_batch_rust(
        tree,
        np.stack([q, q], axis=0),
        3,
        [{'pos': tgt1.tolist()}, {'pos': tgt2.tolist()}],
        config={'command_type': 'position', 'ik_method': 'dls', 'lambda_val': 0.05, 'local_offset': list(off)},
    )
    assert len(ik_rs) == 2
    assert np.max(np.abs(ik_rs[0]['q_des'] - q_des_py[0])) < 1e-11
    assert np.max(np.abs(ik_rs[1]['q_des'] - q_des_py[1])) < 1e-11
    assert np.max(np.abs(ik_rs[0]['dq'] - dq_py[0])) < 1e-11
    assert np.max(np.abs(ik_rs[1]['dq'] - dq_py[1])) < 1e-11

    # 4. OSC matrix mode parity + state mode sanity
    j_pos = jac_rs['jacobian'][:3, :]
    a_des = np.array([1.0, 0.0, -0.5], dtype=np.float64)
    osc_py = OperationalSpaceController(
        OperationalSpaceControllerCfg(command_type='position', regularization=1e-6),
        device='cpu',
        dtype=torch.float64,
    )
    tau_osc_py = osc_py.compute(
        torch.tensor(m_mat, dtype=torch.float64),
        torch.tensor(c_bias, dtype=torch.float64),
        torch.tensor(j_pos, dtype=torch.float64),
        torch.tensor(a_des, dtype=torch.float64),
    ).numpy()
    osc_rs_m = control_osc_torque_rust(
        None,
        {
            'm_mat': m_mat,
            'c_bias': c_bias,
            'j_task': j_pos,
            'task_dim': 3,
            'nv': nv,
            'a_task_des': a_des,
            'config': {'command_type': 'position', 'regularization': 1e-6},
        },
    )
    assert np.max(np.abs(osc_rs_m['tau'] - tau_osc_py)) < 1e-10

    osc_rs_s = control_osc_torque_rust(
        tree,
        {
            'q': q,
            'qd': qd,
            'body_idx': 3,
            'local_offset': list(off),
            'target': {'pos': tgt1.tolist(), 'quat_xyzw': jac_rs['quat_xyzw'].tolist()},
            'config': {'command_type': 'pose'},
        },
    )
    assert osc_rs_s['tau'].shape == (nv,) and np.all(np.isfinite(osc_rs_s['tau']))


def test_sensors_imu_ft_and_sensor_bank_parity() -> None:
    # 1. IMU lever-arm & orientation parity vs Python GpuImuSensor (CPU float64)
    imu_cfg_py = ImuSensorCfg(offset_pos=(0.1, -0.05, 0.02))
    imu_py = GpuImuSensor(imu_cfg_py, batch_size=2, n_imus=1, device='cpu', dtype=torch.float64)
    q = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, math.sin(0.2), 0.0, math.cos(0.2)]], dtype=np.float64)
    w = np.array([[0.0, 0.0, 0.0], [0.2, -0.3, 0.5]], dtype=np.float64)
    la = np.array([[0.0, 0.0, 0.0], [1.0, -0.5, 0.2]], dtype=np.float64)
    aa = np.array([[0.0, 0.0, 0.0], [-0.4, 0.6, 0.1]], dtype=np.float64)
    acc_py, gyr_py = imu_py.update(
        quat=torch.tensor(q, dtype=torch.float64),
        ang_vel=torch.tensor(w, dtype=torch.float64),
        lin_acc=torch.tensor(la, dtype=torch.float64),
        ang_acc=torch.tensor(aa, dtype=torch.float64),
        dt=0.005,
        add_noise=False,
    )
    imu_rs = imu_eval_batch_rust(
        [
            {
                'quat_xyzw': q[i].tolist(),
                'ang_vel_w': w[i].tolist(),
                'lin_acc_w': la[i].tolist(),
                'ang_acc_w': aa[i].tolist(),
            }
            for i in range(2)
        ],
        0.005,
        cfg={'offset_pos': [0.1, -0.05, 0.02]},
        add_noise=False,
    )
    acc_rs = np.array([r['lin_acc'] for r in imu_rs['readings']], dtype=np.float64)
    gyr_rs = np.array([r['ang_vel'] for r in imu_rs['readings']], dtype=np.float64)
    assert np.max(np.abs(acc_rs - acc_py.squeeze(1).numpy())) < 1e-11
    assert np.max(np.abs(gyr_rs - gyr_py.squeeze(1).numpy())) < 1e-11
    assert abs(acc_rs[0, 2] - 9.81) < 1e-12

    # 2. Force/Torque gravity compensation + tare parity vs Python GpuForceTorqueSensor
    ft_cfg_py = ForceTorqueSensorCfg(sensor_mass=2.0, com_local=(0.0, 0.0, -0.1))
    ft_py = GpuForceTorqueSensor(ft_cfg_py, batch_size=1, n_ft=1, device='cpu', dtype=torch.float64)
    w_in = np.array([[1.5, -0.5, 10.0, 0.2, -1.0, 0.4]], dtype=np.float64)
    q_id = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    out_ft_py = ft_py.update(
        torch.tensor(w_in, dtype=torch.float64),
        torch.tensor(q_id, dtype=torch.float64),
        dt=0.005,
        wrench_frame='body',
        add_noise=False,
    )
    ft_rs1 = ft_eval_batch_rust(
        w_in,
        q_id,
        0.005,
        cfg={'sensor_mass': 2.0, 'com_local': [0.0, 0.0, -0.1]},
        frame='body',
        tare=False,
    )
    w_rs1 = np.array(ft_rs1['readings'][0]['wrench'], dtype=np.float64)
    assert np.max(np.abs(w_rs1 - out_ft_py.reshape(6).numpy())) < 1e-11
    assert abs(w_rs1[2] - 29.62) < 1e-12

    ft_rs2 = ft_eval_batch_rust(
        w_in,
        q_id,
        0.005,
        cfg={'sensor_mass': 2.0, 'com_local': [0.0, 0.0, -0.1]},
        states=ft_rs1['states'],
        frame='body',
        tare=True,
    )
    assert np.max(np.abs(np.array(ft_rs2['readings'][0]['wrench']))) < 1e-12

    # 3. MjcfSensorBank on Go2 (batch = 2)
    tree = compile_articulation_tree(build_go2_rigid_quadruped_graph())
    q_def = np.asarray(tree.q_default, dtype=np.float64)
    bank = sensor_bank_eval_rust(
        tree,
        [
            {'name': 'imu_acc', 'kind': 'accelerometer', 'dim': 3, 'target_kind': 'body', 'body_idx': 0},
            {'name': 'sim_clk', 'kind': 'clock', 'dim': 1},
        ],
        quat_order='wxyz',
        batch=2,
        q_batch=np.stack([q_def, q_def], axis=0),
        sim_time=0.75,
    )
    assert bank['total_dim'] == 4 and bank['data'].shape == (2, 4)
    assert np.allclose(bank['data'][:, 2], 9.81, atol=1e-12)
    assert np.allclose(bank['data'][:, 3], 0.75, atol=1e-12)


def test_terramech_presets_bekker_mass_conservation_batched_reset_and_fit() -> None:
    rs_presets = RustTerramechTerrain.presets()
    assert set(rs_presets.keys()) == set(TERRAMECH_PRESETS.keys())
    for name, py_cfg in TERRAMECH_PRESETS.items():
        rs_cfg = rs_presets[name]
        for field_name, py_val in vars(py_cfg).items():
            assert abs(rs_cfg[field_name] - float(py_val)) < 1e-12, (name, field_name)

    # Bekker-Wong monotonic virgin loading (update_soil=False)
    with RustTerramechTerrain({'nx': 21, 'ny': 21, 'batch': 1}) as ter:
        c_shallow = ter.step_contacts([[0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.05, 0.05]], 0.005, update_soil=False)
        c_deep = ter.step_contacts([[0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.05, 0.05]], 0.005, update_soil=False)
        assert c_deep[0, 8] > c_shallow[0, 8] > 0.0

    # Batched step, mass conservation, sample, and selective reset
    with RustTerramechTerrain({'nx': 21, 'ny': 21, 'batch': 2}) as ter:
        bodies = np.array(
            [
                [[0.0, 0.0, 0.01, 0.1, 0.0, -0.05, 0.05, 0.05]],
                [[0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 0.05, 0.05]],
            ],
            dtype=np.float64,
        )
        out = ter.step_batched(bodies, 0.01, update_terrain=True, avalanche_iters=2)
        assert out[0, 0, 2] > 0.0 and out[0, 0, 11] == 1.0
        assert out[1, 0, 2] == 0.0 and out[1, 0, 11] == 0.0

        h0 = ter.get_heights(0)
        eff0, rut0, rim0 = h0['eff'], h0['rut'], h0['rim']
        assert eff0 is not None and rut0 is not None and rim0 is not None
        assert float(rut0.min()) < -1e-4 and float(rim0.max()) > 1e-4
        assert abs(float((rut0 + rim0).sum())) < 1e-10
        assert np.max(np.abs(eff0 - (rut0 + rim0))) < 1e-14

        hs, ns = ter.sample(0.0, 0.0, env_idx=0)
        assert math.isfinite(hs) and abs(np.linalg.norm(ns) - 1.0) < 1e-12

        ter.reset_envs([1, 0])
        h0_after = ter.get_heights(0, want_eff=False, want_rim=False)
        assert h0_after['rut'] is not None and np.all(h0_after['rut'] == 0.0)

    # Fit calibration round-trip from synthetic Bekker-Wong + Janosi-Hanamoto curves
    z_s = [0.01, 0.02, 0.04, 0.06, 0.08]
    p_b1 = [(1200.0 / 0.05 + 8.0e5) * (z ** 0.95) for z in z_s]
    p_b2 = [(1200.0 / 0.12 + 8.0e5) * (z ** 0.95) for z in z_s]
    j_s = [0.005, 0.01, 0.02, 0.04, 0.08, 0.01, 0.03, 0.06]
    sig_s = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 5000.0, 5000.0, 5000.0]
    tan_phi = math.tan(math.radians(30.0))
    tau_s = [(2000.0 + sg * tan_phi) * (1.0 - math.exp(-j / 0.02)) for j, sg in zip(j_s, sig_s)]
    fitted = RustTerramechTerrain.fit_from_mpm(
        {
            'sinkage_curves': [
                {'plate_width_m': 0.05, 'sinkage_m': z_s, 'pressure_pa': p_b1},
                {'plate_width_m': 0.12, 'sinkage_m': z_s, 'pressure_pa': p_b2},
            ],
            'shear_disp_m': j_s,
            'shear_stress_pa': tau_s,
            'normal_stress_pa': sig_s,
            'base_preset': 'dry_sand',
        }
    )
    assert abs(fitted['n_exp'] - 0.95) < 1e-3
    assert abs(fitted['cohesion_pa'] - 2000.0) < 5.0
    assert abs(fitted['phi_deg'] - 30.0) < 0.1
    assert abs(fitted['k_shear_m'] - 0.02) < 1e-4


def test_vbd_dfsph_and_cosserat_cpu_solvers() -> None:
    # VBD drop box: stays above floor with positive Jacobian determinants
    with RustVbdTetSolver(
        2,
        2,
        2,
        (0.1, 0.1, 0.1),
        origin=(-0.05, -0.05, 0.02),
        cfg={'sdf_k': 20000.0, 'vertex_radius': 0.005},
    ) as vbd:
        for _ in range(20):
            vbd.step()
        pos = vbd.get_positions()
        assert pos.shape == (27, 3) and np.all(np.isfinite(pos))
        min_z, min_det_f = vbd.metrics()
        assert min_z >= 0.0
        assert min_det_f > 0.5

    # DFSPH buoyant sphere over fluid block
    spec = {
        'block_x': [0.0, 0.2],
        'block_y': [0.0, 0.2],
        'block_z': [0.0, 0.15],
        'bodies': [
            {
                'kind': 'sphere',
                'center': [0.1, 0.1, 0.18],
                'radius': 0.04,
                'density': 500.0,
            }
        ],
    }
    with RustDfsphSolver(spec) as dfsph:
        assert dfsph.count() > 0
        for _ in range(5):
            dfsph.step(0.002, substeps=1, integrate_bodies=True)
        pos = dfsph.get_positions()
        assert np.all(np.isfinite(pos))
        assert float(pos[:, 2].min()) >= 0.0

    # Cosserat cantilever rod: root pinned, tip sags, unit quaternions preserved
    with RustCosseratRodSolver(9, 0.4, axis=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.5), pin_root=True) as rod:
        for _ in range(10):
            rod.step(0.002)
        pos, quat = rod.get_state()
        assert pos.shape == (9, 3) and quat.shape == (8, 4)
        assert abs(pos[0, 0]) < 1e-12 and abs(pos[0, 2] - 0.5) < 1e-12
        assert pos[-1, 2] < 0.5
        norms = np.linalg.norm(quat, axis=1)
        assert np.max(np.abs(norms - 1.0)) < 1e-12


def test_wave_gpu_engines_compile_and_ccd_sphere_plane_live() -> None:
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if not is_rust_wave_gpu_available():
        pytest.skip('fg_wavegpu_* exports unavailable')
    # Only skip when the NVRTC/CUDA driver shared library itself is missing on this host.
    # NVRTC syntax/compile failures, missing kernel symbols, and binding errors MUST fail.
    try:
        probe_wave_gpu_compile_rust(is_fp64=True, device_ordinal=0)
    except RuntimeError as exc:
        msg = str(exc).lower()
        missing_runtime = (
            any(
                tok in msg
                for tok in (
                    'failed to load nvrtc shared library',
                    'could not load nvrtc',
                    'cuinit(0) failed',
                    'no cuda driver',
                )
            )
            and not any(
                tok in msg
                for tok in (
                    'compile',
                    'syntax',
                    'cumodulegetfunction',
                    'not exported',
                    'symbol',
                    'binding',
                    'invalid fn name',
                )
            )
        )
        if missing_runtime:
            pytest.skip(f'NVRTC/CUDA driver runtime unavailable: {exc}')
        raise

    with RustWaveGpuTerramech(is_fp64=True), RustWaveGpuVbd(is_fp64=True), RustWaveGpuCosserat(is_fp64=True):
        pass

    with RustWaveGpuCcd(is_fp64=True) as ccd:
        a0 = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], device='cuda', dtype=torch.float64)
        a1 = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.5]], device='cuda', dtype=torch.float64)
        hit, toi, pt, n = ccd.solve_sphere_plane(a0, a1, 0.2, (0.0, 0.0, 1.0), 0.0)
        torch.cuda.synchronize()
        assert hit.tolist() == [True, False]
        assert abs(float(toi[0].item()) - 0.4) < 1e-12
        assert abs(float(toi[1].item()) - 1.0) < 1e-12
        assert torch.linalg.vector_norm(pt[0]).item() < 1e-12
        assert torch.linalg.vector_norm(n[0] - torch.tensor([0.0, 0.0, 1.0], device='cuda', dtype=torch.float64)).item() < 1e-12
