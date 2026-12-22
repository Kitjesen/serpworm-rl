"""Regression tests for FlexGraph-Newton v5 Wave 5 fixes and real-robot loader."""
from __future__ import annotations

import csv
import gc
import math
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

from flexgraph.newton_bridge import (
    NewtonGlRenderBridge,
    NewtonV2RLEnv,
    asset_bundle_to_newton_model,
    calibrate_strip_modulus_from_utm_csv,
    fit_sysid_from_experimental_log,
    load_asset_to_newton_model,
    load_real_snake_aligned_trial,
    newton_kamino_rollout_torch,
)
from flexgraph.newton_rust import (
    RustNewtonV2BatchEnv,
    RustNewtonWorld,
    is_newton_v5_available,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UTM_CSV = REPO_ROOT / 'runs' / 'capstan_1seg_formal' / 'capstan_1seg_formal_timeseries.csv'
REAL_ZIP = Path(
    os.environ.get('SERPWORM_REAL81_ZIP', str(REPO_ROOT / 'data' / '蛇形实验_81组_20261028-1103.zip'))
)

pytestmark = pytest.mark.skipif(
    not is_newton_v5_available(),
    reason='fg_ffi newton v5 native library not built',
)


def _simple_hinge_model() -> dict:
    return {
        'world_gravity': [[0.0, 0.0, -9.81]],
        'world_body_ranges': [[0, 2]],
        'world_joint_ranges': [[0, 1]],
        'world_collider_ranges': [[0, 0]],
        'world_cable_ranges': [[0, 0]],
        'world_mpm_ranges': [[0, 0]],
        'materials': [],
        'colliders': [],
        'sdf_terrains': [],
        'exclude_pairs': [],
        'pair_overrides': [],
        'bodies': [
            {
                'world_id': 0,
                'name': 'base',
                'mass': 0.0,
                'i_body': [0.0, 0.0, 0.0],
                'initial_pose': {'pos': [0.0, 0.0, 0.5], 'rot': [0.0, 0.0, 0.0, 1.0]},
                'initial_vel': [0.0] * 6,
                'is_static': True,
                'linear_damping': 0.0,
                'angular_damping': 0.0,
            },
            {
                'world_id': 0,
                'name': 'arm',
                'mass': 1.0,
                'i_body': [0.05, 0.05, 0.05],
                'initial_pose': {'pos': [0.25, 0.0, 0.5], 'rot': [0.0, 0.0, 0.0, 1.0]},
                'initial_vel': [0.0] * 6,
                'is_static': False,
                'linear_damping': 0.0,
                'angular_damping': 0.0,
            },
        ],
        'joints': [
            {
                'world_id': 0,
                'name': 'hinge',
                'kind': 'Revolute',
                'body_a': 0,
                'body_b': 1,
                'local_anchor_a': [0.0, 0.0, 0.0],
                'local_anchor_b': [-0.25, 0.0, 0.0],
                'local_axis_a': [0.0, 1.0, 0.0],
                'local_axis_b': [0.0, 1.0, 0.0],
                'local_rot_a': [0.0, 0.0, 0.0, 1.0],
                'local_rot_b': [0.0, 0.0, 0.0, 1.0],
                'target_distance': 0.0,
                'limit_lower': None,
                'limit_upper': None,
                'motor_kp': 20.0,
                'motor_kd': 1.0,
                'motor_max_force': 20.0,
                'erp': 0.2,
                'cfm': 1e-8,
            }
        ],
        'cables': [],
        'mpm_clouds': [],
        'cable_vertex_offsets': [0],
        'cable_edge_offsets': [0],
        'total_cable_vertices': 0,
        'total_cable_edges': 0,
        'mpm_particle_offsets': [0],
        'total_mpm_particles': 0,
        'particle_init_pos': [],
        'particle_mass': [],
        'particle_vol': [],
        'particle_cloud_id': [],
        'particle_world_id': [],
        'cable_init_pos': [],
        'cable_vertex_mass': [],
        'cable_vertex_radius': [],
        'cable_vertex_pinned': [],
        'cable_edge_rest_len': [],
        'cable_edge_pairs': [],
        'cable_rest_curvature': [],
    }


def _zero_hinge_state() -> dict:
    return {
        'body_pose': [
            {'pos': [0.0, 0.0, 0.5], 'rot': [0.0, 0.0, 0.0, 1.0]},
            {'pos': [0.25, 0.0, 0.5], 'rot': [0.0, 0.0, 0.0, 1.0]},
        ],
        'body_vel': [[0.0] * 6, [0.0] * 6],
        'body_ext_wrench': [[0.0] * 6, [0.0] * 6],
        'particle_pos': [],
        'particle_vel': [],
        'particle_f': [],
        'particle_c': [],
        'particle_jp': [],
        'particle_vc': [],
        'cable_pos': [],
        'cable_vel': [],
        'cable_edge_quat': [],
        'cable_edge_omega': [],
        'time': 0.0,
        'step_count': 0,
    }


def test_world_view_lifetime_pointer_stability_and_empty_raw_rejection() -> None:
    model = _simple_hinge_model()
    world = RustNewtonWorld(model, {'cell_size': 0.25, 'kamino': {'substeps': 1, 'max_iters': 40}})
    poses = world.body_poses_view
    vels = world.body_vels_view
    assert not poses.flags.writeable
    assert not vels.flags.writeable
    addr_p = poses.ctypes.data
    addr_v = vels.ctypes.data

    with pytest.raises(RuntimeError):
        world.step_raw(0.005, joint_target_pos=np.array([], dtype=np.float64))
    with pytest.raises(RuntimeError):
        world.step_raw(0.005, body_wrench_ext=np.empty((0, 6), dtype=np.float64))

    for _ in range(3):
        world.step_raw(0.005, joint_target_pos=np.array([0.3], dtype=np.float64))
        assert world.body_poses_view.ctypes.data == addr_p
        assert world.body_vels_view.ctypes.data == addr_v
    world.step(None, 0.005)
    assert world.body_poses_view.ctypes.data == addr_p
    snap = poses.copy()
    assert np.all(np.isfinite(snap))

    # Closing the wrapper keeps native buffer alive while view still exists.
    world.close()
    assert world.closed
    assert np.allclose(poses, snap)
    del poses, vels
    gc.collect()


def test_v2_batch_obs_lidar_and_rl_env_reset_terminal_obs() -> None:
    cfg = {'terrain': 'RigidFloor', 'enable_mpm_bed': False}
    with RustNewtonV2BatchEnv([cfg, cfg]) as batch:
        obs0 = batch.get_obs(v_cmd=0.25)
        assert obs0.shape == (2, 71)
        assert np.all(np.isfinite(obs0))
        assert np.any(np.abs(obs0) > 1e-6)
        lidar = batch.get_lidar(0, out_len=104)
        assert lidar.shape == (104,)
        assert np.all(lidar[96:] == 0.0)

    with NewtonV2RLEnv([cfg], history_len=4, v_cmd=0.25) as env:
        h0 = env.reset()
        assert h0.shape == (1, 4, 71)
        assert torch.all(torch.isfinite(h0))
        assert float(torch.abs(h0).max().item()) > 1e-6
        assert torch.allclose(h0[:, 0, :], h0[:, -1, :])

        h1, rew, done, info = env.step(torch.zeros((1, 17)), dt=0.004, v_cmd=0.25)
        assert h1.shape == (1, 4, 71)
        assert 'terminal_obs' in info and 'terminal_env_ids' in info
        assert torch.all(torch.isfinite(rew))
        assert done.shape == (1,)


def test_render_bridge_dynamic_cable_and_body_id_mapping() -> None:
    class _FakeSource:
        def __init__(self) -> None:
            self.poses = np.array([
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.2, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            self.cable = np.array([
                [0.0, 0.0, 1.0],
                [0.1, 0.0, 1.0],
                [0.2, 0.0, 1.0],
                [2.0, 0.0, 1.0],
                [2.1, 0.0, 1.0],
            ], dtype=np.float64)
            self.pts = np.empty((0, 3), dtype=np.float64)

        def get_render_state(self, env_idx: int = 0):
            return self.poses, self.cable, self.pts

    class _FakeBatch(RustNewtonV2BatchEnv):
        def __init__(self) -> None:
            pass

    src = RustNewtonV2BatchEnv.__new__(_FakeBatch)
    src.get_render_state = _FakeSource().get_render_state  # type: ignore[method-assign]
    bridge = NewtonGlRenderBridge()
    shapes = [
        {'body_id': 1, 'shape': {'Box': {'half_extents': [0.05, 0.05, 0.05]}}, 'local_pose': {'pos': [0, 0, 0], 'rot': [0, 0, 0, 1]}},
        {'body_id': 1, 'shape': {'Sphere': {'radius': 0.02}}, 'local_pose': {'pos': [0.05, 0, 0], 'rot': [0, 0, 0, 1]}},
        {'body_id': 0, 'shape': {'Plane': {'normal': [0, 0, 1], 'offset': 0.0}}},
    ]
    specs, _, _, _, _ = bridge.build_visuals(src, body_shapes=shapes, max_auto_edge_len=10.0)
    names = [s.name for s in specs]
    # Body 1 has 2 visuals, body 0 is a Plane (skipped), and cable jump 0.2->2.0 is pruned adaptively.
    assert 'body_1_c0_box' in names
    assert 'body_1_c1_sphere' in names
    cable_specs = [s for s in specs if s.name.startswith('cable_seg_')]
    assert len(cable_specs) == 3
    assert all(s.owner_kind == 'body' for s in cable_specs)

    captured: dict[str, torch.Tensor | None] = {}

    class _FakeCam:
        device = torch.device('cpu')
        particle_visual = None

        def render(self, body_x, cam_pose, particle_pos=None, readback='full'):
            captured['body_x'] = body_x
            return body_x

    bridge.render_frame(_FakeCam(), src)
    bx = captured['body_x']
    assert bx is not None
    assert bx.shape == (1, 2 + 3, 7)


def test_asset_bundle_principal_com_world_eq_and_mjcf_fixed_base(tmp_path: Path) -> None:
    # Off-diagonal inertia + non-zero CoM + world-anchored equality with add_ground_plane=False.
    i_mat = [2.0, 0.3, 0.0, 0.3, 1.5, 0.0, 0.0, 0.0, 1.0]
    body = SimpleNamespace(
        name='link0',
        mass_kg=2.0,
        inertia_diag=(2.0, 1.5, 1.0),
        inertia_mat3=tuple(i_mat),
        com_local=(0.1, 0.2, 0.0),
        rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        fixed=False,
        rayleigh_alpha=0.0,
    )
    j = SimpleNamespace(
        name='j0',
        joint_type='revolute',
        body_a=0,
        body_b=-1,
        anchor_a=(0.1, 0.2, 0.0),
        anchor_b=(0.0, 0.0, 1.0),
        axis_local=(0.0, 0.0, 1.0),
        limits=None,
        kp=1.0,
        kd=0.1,
        tau_max=10.0,
        rel_pose_quat=(0.0, 0.0, math.sin(0.25), math.cos(0.25)),
    )
    eq = SimpleNamespace(
        name='w_eq',
        kind='weld',
        body_a=-1,
        body_b=0,
        anchor_a=(0.0, 0.0, 1.0),
        anchor_b=(0.1, 0.2, 0.0),
        rel_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        erp=0.2,
        cfm=0.0,
        distance=0.0,
    )
    graph = SimpleNamespace(
        gravity=(0.0, 0.0, -9.81),
        bodies=[body],
        joints=[j],
        mesh_colliders=[],
        metadata={'capsule_colliders': []},
    )
    bundle = SimpleNamespace(graph=graph, equalities=[eq])
    model = asset_bundle_to_newton_model(bundle, add_ground_plane=False)
    assert np.allclose(model['bodies'][0]['initial_pose']['pos'], [0.1, 0.2, 1.0])
    # Eigvals sorted ascending: != original diagonal entries.
    assert not np.allclose(model['bodies'][0]['i_body'], [2.0, 1.5, 1.0])
    # Joint local anchor at CoM transforms to [0, 0, 0].
    assert np.allclose(model['joints'][0]['local_anchor_a'], [0.0, 0.0, 0.0], atol=1e-12)
    # World-anchored equality swapped to body_a=0, body_b=None even without ground plane.
    assert len(model['joints']) == 2
    assert model['joints'][1]['body_a'] == 0
    assert model['joints'][1]['body_b'] is None

    # MJCF fixed_base honored.
    mjcf = tmp_path / 'pend.xml'
    mjcf.write_text(
        '<mujoco model="pend"><worldbody>'
        '<body name="root" pos="0 0 1"><freejoint/><geom type="sphere" size="0.05" mass="1"/></body>'
        '</worldbody></mujoco>',
        encoding='utf-8',
    )
    m_fixed = load_asset_to_newton_model(mjcf, fixed_base=True, add_ground_plane=False)
    assert m_fixed['bodies'][0]['is_static'] is True
    m_free = load_asset_to_newton_model(mjcf, fixed_base=False, add_ground_plane=False)
    assert m_free['bodies'][0]['is_static'] is False


def test_kamino_torch_validation_and_dtype_preservation() -> None:
    model = _simple_hinge_model()
    state = _zero_hinge_state()
    loss_spec = {
        'body_pos_targets': [[1, [0.2, 0.0, 0.45]]],
        'body_vel_targets': [],
        'cable_pos_targets': [],
        'mpm_com_target': None,
        'w_body_pos': 1.0,
        'w_body_vel': 0.0,
        'w_cable_pos': 0.0,
        'w_mpm_com': 0.0,
    }
    p_dup = [{'JointMotorKp': {'joint_id': 0}}, {'JointMotorKp': {'joint_id': 0}}]
    with pytest.raises(ValueError, match='duplicate'):
        newton_kamino_rollout_torch(
            model, state, p_dup, torch.tensor([20.0, 20.0]), torch.tensor([[0.4]]),
            loss_spec=loss_spec,
        )
    with pytest.raises(ValueError, match='joint_id'):
        newton_kamino_rollout_torch(
            model, state, [{'JointMotorKp': {'joint_id': 0}}], torch.tensor([20.0]),
            torch.tensor([[0.4]]), joint_ids=[5], loss_spec=loss_spec,
        )
    p = torch.tensor([20.0], dtype=torch.float32, requires_grad=False)
    u = torch.tensor([[0.4]], dtype=torch.float64, requires_grad=True)
    loss = newton_kamino_rollout_torch(
        model, state, [{'JointMotorKp': {'joint_id': 0}}], p, u,
        kamino_cfg={'substeps': 1, 'max_iters': 100, 'erp': 0.2, 'cfm': 1e-8},
        dt=0.01, loss_spec=loss_spec,
    )
    assert loss.dtype == torch.float64
    loss.backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()


def test_sysid_log_validation_and_positive_t0_shift(tmp_path: Path) -> None:
    bad_neg = tmp_path / 'neg.csv'
    bad_neg.write_text('t_s,body_x_m,body_y_m,body_z_m\n-0.1,0,0,0.5\n0.1,0.1,0,0.5\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Negative timestamp'):
        fit_sysid_from_experimental_log(
            bad_neg, _simple_hinge_model(), _zero_hinge_state(), None,
            {'cell_size': 0.25}, 0.01, [{'JointMotorKp': {'joint_id': 0}}], body_id=1,
        )
    bad_nan = tmp_path / 'nan.csv'
    bad_nan.write_text('t_s,body_x_m,body_y_m,body_z_m\n0.0,nan,0,0.5\n0.01,0.1,0,0.5\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Non-finite'):
        fit_sysid_from_experimental_log(
            bad_nan, _simple_hinge_model(), _zero_hinge_state(), None,
            {'cell_size': 0.25}, 0.01, [{'JointMotorKp': {'joint_id': 0}}], body_id=1,
        )
    ok_shift = tmp_path / 'shift.csv'
    ok_shift.write_text(
        't_s,body_x_m,body_y_m,body_z_m\n'
        '10.00,0.25,0.0,0.5\n'
        '10.01,0.24,0.0,0.49\n'
        '10.01,0.23,0.0,0.48\n'
        '10.02,0.22,0.0,0.47\n',
        encoding='utf-8',
    )
    res = fit_sysid_from_experimental_log(
        ok_shift, _simple_hinge_model(), _zero_hinge_state(),
        None,
        {'cell_size': 0.25, 'kamino': {'substeps': 1, 'max_iters': 40}},
        0.01,
        [{'JointMotorKp': {'joint_id': 0}}],
        body_id=1,
        sysid_cfg={'lr': 0.2, 'max_iters': 2, 'fd_eps': 1e-4, 'param_bounds': [[1.0, 200.0]], 'use_log_space': True, 'tol_loss': 1e-12},
    )
    assert res['steps_fitted'] == 2
    assert math.isfinite(res['final_loss'])


def test_calibrate_strip_modulus_utm_csv() -> None:
    if not UTM_CSV.is_file():
        pytest.skip(f'UTM CSV missing: {UTM_CSV}')
    res = calibrate_strip_modulus_from_utm_csv(UTM_CSV, max_samples=5)
    e_pa = res['recovered_youngs_pa']
    assert math.isfinite(e_pa)
    assert 2.0e10 <= e_pa <= 5.0e11, f'unexpected steel modulus E={e_pa:.3e} Pa: {res}'
    assert res['final_loss'] < res['initial_loss']


def test_load_real_snake_aligned_trial_synthetic_and_archive(tmp_path: Path) -> None:
    # 1. Synthetic long-format CSV verifying chirality negation and det=+1 IMU rotation.
    syn_csv = tmp_path / 'synthetic_aligned.csv'
    with syn_csv.open('w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow([
            'time_s', 'frame_number', 'frontend_segment', 'mocap_observed_usable',
            'mocap_interpolated', 'imu_valid', 'ax_mps2', 'ay_mps2', 'az_mps2',
            'gx_radps', 'gy_radps', 'gz_radps', 'px_m', 'py_m', 'pz_m',
        ])
        for fr, t_s, px, py, gy in ((1, -2.0, 0.0, 0.0, -0.1), (2, -1.9, 0.5, -0.5, -0.1)):
            for seg in range(1, 6):
                w.writerow([
                    t_s, fr, seg, 'True', 'False', 'True',
                    0.0, -9.81, 0.2, 0.0, gy, 0.0, px, py, -0.01,
                ])
    out_csv = tmp_path / 'exported_sysid.csv'
    syn = load_real_snake_aligned_trial(syn_csv, export_sysid_csv=out_csv)
    assert syn['time_s'][0] == pytest.approx(0.0)
    assert syn['pos_m'][1, 4, 1] == pytest.approx(0.5)
    assert syn['pos_m'][1, 4, 2] == pytest.approx(0.01)
    assert syn['acc_mps2'][0, 4, 0] == pytest.approx(0.2)
    assert syn['acc_mps2'][0, 4, 2] == pytest.approx(9.81)
    assert syn['gyro_radps'][0, 4, 2] == pytest.approx(0.1)
    assert syn['quality']['mean_omega_z_radps'] == pytest.approx(0.1)
    assert out_csv.is_file()

    # 2. Real archive check (read-only; verify zip mtime & size remain untouched).
    if not REAL_ZIP.is_file():
        pytest.skip(f'Real dataset zip missing: {REAL_ZIP}')
    stat_before = REAL_ZIP.stat()
    with zipfile.ZipFile(REAL_ZIP, 'r') as zf:
        l_members = []
        r_members = []
        for info in zf.infolist():
            name = (
                info.filename
                if (info.flag_bits & 0x800)
                else info.filename.encode('cp437').decode('gbk', 'replace')
            )
            if name.endswith('五节对齐.csv'):
                if '蛇形左转30' in name:
                    l_members.append(name)
                elif '蛇形右转30' in name:
                    r_members.append(name)
    assert l_members and r_members
    l_data = load_real_snake_aligned_trial(REAL_ZIP, member_name=l_members[0])
    r_data = load_real_snake_aligned_trial(REAL_ZIP, member_name=r_members[0])

    # Static/mean vertical specific force should be positive (+Z up ~ +9.8 m/s^2).
    l_acc_z = l_data['acc_mps2'][:, :, 2]
    l_acc_z_fin = l_acc_z[np.isfinite(l_acc_z) & l_data['imu_valid']]
    assert float(np.median(l_acc_z_fin)) > 8.0

    # After chirality fix + det=+1 IMU rotation, L30 turns +Y/+omega_z, R30 turns -Y/-omega_z.
    assert l_data['quality']['head_disp_xy_m'][1] > 0.0
    assert r_data['quality']['head_disp_xy_m'][1] < 0.0
    assert l_data['quality']['mean_omega_z_radps'] > 0.0
    assert r_data['quality']['mean_omega_z_radps'] < 0.0

    stat_after = REAL_ZIP.stat()
    assert stat_after.st_size == stat_before.st_size
    assert stat_after.st_mtime_ns == stat_before.st_mtime_ns
