"""Comprehensive regression tests covering Waves 1-5 PA12 v2 & deployment fixes."""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest
import torch

from flexgraph.collision.shapes import SphereShape
from flexgraph.engine.coupled_kernel import (
    _generate_unified_source,
    compile_unified_scene,
)
from flexgraph.engine.integrated_head_v2 import (
    _apply_bed_floor_contact,
    _apply_overhang_gravity_torques,
    _init_v2_rig,
)
from flexgraph.engine.v2_rl_terrain_env import V2MultiTerrainRLEnv
from flexgraph.engine.world import RigidObjectSpec
from flexgraph.featherstone import TendonCouplingSpec, resolve_frictionloss_for_tree
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from serpworm.control.path_tracker import (
    BatchPathTracker,
    PathTracker,
    PathTrackerConfig,
    make_circle_path,
    make_v2_tracker_config,
    path_from_waypoints,
)
from serpworm.deploy.hardware_io import (
    FS_CMD_QUERY_ANGLE,
    FS_REQ_HEADER,
    FS_RESP_HEADER,
    FashionStarConfig,
    FashionStarSerialBridge,
    SensorReading,
    TelemetryRecorder,
    encode_fs_packet,
)
from serpworm.deploy.policy_runtime import SafetyConfig, SafetyFault, SafetyGuard
from serpworm.physics.rom_hyper import RomHyperCore, is_hyper_available
from serpworm.thesis_v2.spec import load_v2_robot_spec


def test_wave1_v2_mounts_overhang_floor_and_spec() -> None:
    """Verify 14 active / 10 parked mounts, overhang gravity sign, floor contact, and spec constants."""
    spec = load_v2_robot_spec()
    assert math.isclose(spec.intra_spacing_m, 0.086, abs_tol=1e-6)
    assert math.isclose(spec.inter_gap_m, 0.0745, abs_tol=1e-6)
    assert math.isclose(float(spec.manifest['wheel_radius_m']), 0.0115, abs_tol=1e-6)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    env = V2MultiTerrainRLEnv(
        n=2,
        device=dev,
        domain_rand=False,
        dr_mode='none',
        noise=False,
        tracking_mode=True,
        seed=123,
    )
    mounts = env.core.mounts.detach().cpu().numpy()
    active_cnt = 0
    parked_cnt = 0
    for p in range(12):
        for s in range(2):
            z = float(mounts[p, s, 2])
            if p == 11 or p % 2 == 0:
                assert z < 0.0, f'Expected active mount on plate {p}, got z={z}'
                active_cnt += 1
            else:
                assert math.isclose(z, 0.50, abs_tol=1e-9), f'Expected parked odd mount at 0.50, got {z}'
                parked_cnt += 1
    assert active_cnt == 14 and parked_cnt == 10

    # Uniform gravity free-fall must produce ZERO angular acceleration (alpha == 0)
    env.core.v.zero_()
    _apply_overhang_gravity_torques(env.core, 0.002)
    dv0 = env.core.v[:, 0, 3:6].detach().cpu().numpy()
    dv11 = env.core.v[:, 11, 3:6].detach().cpu().numpy()
    assert np.all(np.isfinite(dv0)) and np.all(np.isfinite(dv11))
    assert float(np.max(np.abs(dv0))) < 1e-12 and float(np.max(np.abs(dv11))) < 1e-12

    # Full spatial CoM inertia check on CPU segment_lu (count=1 => zero inter-segment connectors):
    # 1) Free-fall under uniform gravity gives vz == g*t and alpha == 0 (no fake pitch).
    # 2) Unilateral floor support at plate origin creates opposite-sign overhang pitch on p=0 vs p=1.
    from flexgraph.engine.integrated_head_v2 import V2_MESH_DIR, V2_OVERHANG_COM_X_M
    from serpworm.physics.gpu_core import GPUCore

    c_ff = GPUCore(
        1, 1, dt=0.001, device='cpu', dtype=torch.float64,
        ground_contact=False, plate_solver='segment_lu',
        inputs_dir=V2_MESH_DIR, hardware=env.hw, elements_per_strip=8,
    )
    com_off = torch.zeros((2, 3), dtype=torch.float64)
    com_off[0, 0] = V2_OVERHANG_COM_X_M[0]
    com_off[1, 0] = V2_OVERHANG_COM_X_M[1]
    c_ff.plate_com_offsets = com_off
    c_ff.rayleigh_alpha = 0.0
    c_ff.K.zero_()
    c_ff.tension.zero_()
    c_ff.tendon_stiffness = 0.0
    c_ff.target.copy_(c_ff.servo)
    c_ff.yaw.zero_()
    c_ff.v.zero_()
    c_ff.advance_steps(5)
    assert not bool(c_ff.failed)
    assert torch.allclose(c_ff.v[0, :2, 2], torch.full((2,), -9.81 * 0.005, dtype=torch.float64), atol=1e-12)
    assert float(c_ff.v[0, :2, 3:6].abs().max().item()) < 1e-12

    # Supported equilibrium check: upward support force at origin (x=0) on overhanging plates pitches p=0 (+wy) vs p=1 (-wy)
    c_sup = GPUCore(
        1, 1, dt=0.001, device='cpu', dtype=torch.float64,
        ground_contact=True, plate_solver='segment_lu',
        inputs_dir=V2_MESH_DIR, hardware=env.hw, elements_per_strip=8,
    )
    c_sup.plate_com_offsets = com_off.clone()
    c_sup.mounts.zero_()
    c_sup.mounts[:, :, 2] = -float(env.hw.wheel_radius_m)
    c_sup.K.zero_()
    c_sup.tendon_stiffness = 0.0
    c_sup.target.copy_(c_sup.servo)
    c_sup.yaw.zero_()
    c_sup.x[0, :, 2] -= float(c_sup.x[0, 0, 2].item()) + 0.002  # 2 mm ground penetration under plate origins
    c_sup.v.zero_()
    c_sup.advance_steps(5)
    assert not bool(c_sup.failed)
    wy0 = float(c_sup.v[0, 0, 4].item())
    wy1 = float(c_sup.v[0, 1, 4].item())
    assert wy0 > 1e-4 and wy1 < -1e-4, f'Expected opposite overhang pitch under origin support: wy0={wy0:.4e}, wy1={wy1:.4e}'

    # Verify unilateral bed floor contact produces upward +Z impulse on penetrating wheels/hulls
    rig = _init_v2_rig(torch.device(dev), 1, 0.0005, 0.002, (0.0205, 0.0145, 0.034), (0.005, 1.0, 0.95), 0.004)
    core = rig['core']
    core.v.zero_()
    # Push robot 15 mm below z_floor = 0.0
    core.x[..., 2].sub_(0.015)
    wheel_poses = core.x[:, :12, :7].clone()
    wheel_poses[..., 2] = -0.003
    _apply_bed_floor_contact(core, rig, wheel_poses, z_floor=0.0, dt_c=0.002)
    vz = core.v[0, :, 2].detach().cpu().numpy()
    wy = core.v[0, :, 4].detach().cpu().numpy()
    vz_com_0 = float(vz[0] - wy[0] * V2_OVERHANG_COM_X_M[0])
    vz_com_11 = float(vz[11] - wy[11] * V2_OVERHANG_COM_X_M[1])
    assert vz_com_0 > 0.0 and vz_com_11 > 0.0, f'Expected positive CoM +Z impulse: vz_com_0={vz_com_0}, vz_com_11={vz_com_11}'
    # Forward caster hit at x=-0.1112 (< CoM x=-0.0639) must pitch head nose up (+wy)
    assert float(wy[11]) > 0.0


@pytest.mark.skipif(not is_hyper_available(), reason='CUDA + NVRTC required for RomHyperCore')
def test_wave1_rom_hyper_core_count6_smoke() -> None:
    """Verify RomHyperCore(count=6) and full V2MultiTerrainRLEnv(physics_backend='rom_hyper') construct and step."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    core = RomHyperCore(count=6, batch=4, dt=0.0005, device=dev, ground_contact=True)
    assert math.isclose(core._get_gravity_z(), -9.81, abs_tol=1e-9)
    core.target.fill_(math.radians(90.0))
    core.advance_steps(20)
    assert not bool(core.failed)
    assert torch.isfinite(core.x).all()
    assert torch.isfinite(core.v).all()

    env = V2MultiTerrainRLEnv(
        n=2,
        device=dev,
        physics_backend='rom_hyper',
        domain_rand=False,
        dr_mode='none',
        noise=False,
        seed=7,
    )
    assert isinstance(env.core, RomHyperCore)
    assert env._strip_mass_kg == 0.0
    obs, _, _ = env.reset()
    assert torch.isfinite(obs).all()
    act = torch.zeros((2, 17), device=dev, dtype=torch.float32)
    step_out = env.step(act)
    assert torch.isfinite(step_out[0]).all()


def test_wave2_path_tracker_nan_wrap_arrival_and_batch_isolation() -> None:
    """Verify NaN/Inf safety, reverse lap decrement, strict arrival latch, and isolated BatchPathTracker."""
    path = path_from_waypoints([(0.0, 0.0), (-1.5, 0.0)], name='straight', ds=0.01)
    tr = PathTracker(path, make_v2_tracker_config())
    tr.step(np.array([-0.4, 0.01]), math.pi, dt_s=0.02)
    idx_before = tr._idx
    filt_before = None if tr._filt_fwd is None else tr._filt_fwd.copy()
    cmd_nan, diag_nan = tr.step(np.array([float('nan'), 0.0]), math.pi, dt_s=0.02)
    assert np.allclose(cmd_nan, [0.0, 0.0, 1.0])
    assert tr._idx == idx_before
    if filt_before is not None:
        assert np.allclose(tr._filt_fwd, filt_before)
    assert diag_nan['arrived'] == 0.0

    # Strict open-path arrival does not latch mid-path or at large CTE
    _, d_far = tr.step(np.array([-1.48, 0.35]), math.pi, dt_s=0.02)
    assert d_far['arrived'] == 0.0 and not tr.arrived
    cmd_end, d_end = tr.step(np.array([-1.48, 0.01]), math.pi, dt_s=0.02)
    assert tr.arrived and d_end['arrived'] == 1.0 and np.allclose(cmd_end, [0.0, 0.0, 1.0])

    # Closed circle reverse wrap decrements laps cleanly
    circ = make_circle_path(radius_m=0.5, turn_sgn=-1.0, start_x=0.0, ds=0.01)
    m = circ.waypoints.shape[0]
    tr_c = PathTracker(circ, PathTrackerConfig())
    tr_c._initialized = True
    tr_c._laps = 2
    tr_c._idx = 1
    tr_c.step(circ.waypoints[m - 2], math.pi, dt_s=0.02)
    assert tr_c._laps == 1

    # BatchPathTracker deep-copies configs per env & reset(mask=...) leaves unmasked envs intact
    cfg = make_v2_tracker_config()
    btr = BatchPathTracker([path, path], cfg)
    btr.trackers[0].cfg.lookahead_m = 0.55
    assert math.isclose(btr.trackers[1].cfg.lookahead_m, cfg.lookahead_m, abs_tol=1e-9)
    btr.trackers[0]._idx = 25
    btr.trackers[1]._idx = 25
    btr.reset(mask=[True, False])
    assert btr.trackers[0]._idx == 0 and btr.trackers[1]._idx == 25


def test_wave4_v2_hardware_io_resync_and_safety_guard() -> None:
    """Verify 17-DOF config, TX-echo draining, binary IMU 0xAA 0x55 resync, and V2 SafetyGuard."""
    cfg = FashionStarConfig.pa12_v2_default()
    assert len(cfg.servo_ids) == 17
    assert cfg.require_imu is True
    assert cfg.strict_hardware is True
    assert cfg.servo_baudrate == 1_000_000

    # Mock serial injecting TX echo before valid 0x05 0x1C response + noisy binary IMU stream
    class _EchoServoSer:
        def __init__(self) -> None:
            self.is_open = True
            self.rx = bytearray()

        def write(self, data: bytes) -> int:
            if len(data) == 6 and data[2] == FS_CMD_QUERY_ANGLE:
                sid = data[4]
                raw = 900 if sid < 12 else 0
                echo = encode_fs_packet(FS_CMD_QUERY_ANGLE, struct.pack('<B', sid), header=FS_REQ_HEADER)
                resp = encode_fs_packet(FS_CMD_QUERY_ANGLE, struct.pack('<Bh', sid, raw), header=FS_RESP_HEADER)
                self.rx.extend(echo + resp)
            return len(data)

        def read(self, size: int) -> bytes:
            out = bytes(self.rx[:size])
            del self.rx[:size]
            return out

    class _BinaryImuSer:
        def __init__(self) -> None:
            self.is_open = True
            payload = struct.pack('<6f', 0.01, -0.02, 0.03, 0.0, 0.0, -9.81)
            chk = sum(b'\xAA\x55' + payload) & 0xFFFF
            frame = b'\xAA\x55' + payload + struct.pack('<H', chk)
            # Prepend garbage bytes + trailing partial header to test stream resynchronization
            self._buf = bytearray(b'\x99\x00\xAA\x01' + frame + b'\xAA\x55\x12')

        @property
        def in_waiting(self) -> int:
            return len(self._buf)

        def read(self, size: int) -> bytes:
            out = bytes(self._buf[:size])
            del self._buf[:size]
            return out

    bridge = FashionStarSerialBridge(FashionStarConfig.pa12_v2_default(control_hz=200.0))
    bridge._servo_ser = _EchoServoSer()
    bridge._imu_ser = _BinaryImuSer()
    bridge.is_dry_run = False
    bridge._connected = True
    reading = bridge.read_sensors()
    assert reading.bus_ok is True
    assert reading.servo_rad.shape == (12,) and reading.yaw_rad.shape == (5,)
    assert np.allclose(reading.servo_rad, 0.5 * math.pi, atol=1e-3)
    assert np.allclose(reading.proj_g, [0.0, 0.0, -1.0], atol=1e-5)

    # TelemetryRecorder accepts dynamic (12, 5, 11) shapes
    rec = TelemetryRecorder()
    rec.record(
        timestamp_s=0.0,
        sensor=reading,
        servo_cmd_rad=reading.servo_rad,
        yaw_cmd_rad=reading.yaw_rad,
        cmd=np.zeros(3),
        action=np.zeros(17),
        est_pred=np.zeros(11),
    )
    arrs = rec.to_arrays()
    assert arrs['servo_meas_rad'].shape == (1, 12)
    assert arrs['yaw_meas_rad'].shape == (1, 5)
    assert arrs['est_pred'].shape == (1, 11)

    # V2 SafetyGuard enforces 17-DOF finite, backward timestamp, soft-start homing & hard-timeout latch
    scfg = SafetyConfig.for_pa12_v2()
    assert scfg.estop_on_hard_timeout is True
    guard = SafetyGuard(scfg, n_servo=12, n_yaw=5)
    init_s = np.full(12, 1.1)
    init_y = np.full(5, 0.2)
    guard.reset(init_s, init_y, timestamp_s=0.0, soft_start_s=1.0)
    s_cmd = np.full(12, 2.0)
    y_cmd = np.full(5, 0.0)
    r0 = SensorReading(init_s, init_y, np.zeros(3), np.array([0.0, 0.0, -1.0]), timestamp_s=0.0, bus_ok=True)
    o0, oy0, st0 = guard.filter_targets(s_cmd, y_cmd, r0, dt_s=0.02, now_s=0.0)
    assert st0.ok and np.allclose(o0, init_s, atol=1e-6) and np.allclose(oy0, init_y, atol=1e-6)

    # Mid soft-start at 0.5 s (~50% blend toward target)
    r_mid = SensorReading(init_s, init_y, np.zeros(3), np.array([0.0, 0.0, -1.0]), timestamp_s=0.5, bus_ok=True)
    o_mid, _, st_mid = guard.filter_targets(s_cmd, y_cmd, r_mid, dt_s=0.02, now_s=0.5)
    assert st_mid.ok and np.allclose(o_mid, 1.55, atol=1e-6)

    # Hard timeout (> 0.25 s) latches estop when estop_on_hard_timeout=True
    _, _, st_to = guard.filter_targets(s_cmd, y_cmd, r_mid, dt_s=0.02, now_s=0.85)
    assert st_to.estop_active and (SafetyFault.BUS_TIMEOUT in st_to.faults)

    # Clear, test backward timestamp rejection & NaN E-stop trap
    guard.clear_estop()
    r_fwd = SensorReading(init_s, init_y, np.zeros(3), np.array([0.0, 0.0, -1.0]), timestamp_s=1.0, bus_ok=True)
    _, _, st_fwd = guard.filter_targets(s_cmd, y_cmd, r_fwd, dt_s=0.02, now_s=1.0)
    assert st_fwd.ok
    r_back = SensorReading(init_s, init_y, np.zeros(3), np.array([0.0, 0.0, -1.0]), timestamp_s=0.95, bus_ok=True)
    _, _, st_back = guard.filter_targets(s_cmd, y_cmd, r_back, dt_s=0.02, now_s=None)
    assert SafetyFault.BUS_TIMEOUT in st_back.faults
    r_nan = SensorReading(np.array([float('nan')] + [1.1] * 11), init_y, np.zeros(3), np.array([0.0, 0.0, -1.0]), timestamp_s=1.02, bus_ok=True)
    _, _, st_nan = guard.filter_targets(s_cmd, y_cmd, r_nan, dt_s=0.02, now_s=1.02)
    assert st_nan.estop_active and (SafetyFault.NONFINITE in st_nan.faults)

    # Default v1 SafetyGuard still uses soft_neutral_ramp without latching on hard timeout
    v1_guard = SafetyGuard(SafetyConfig())
    v1_guard.reset(timestamp_s=0.0)
    r_v1 = SensorReading(np.full(10, 1.57), np.zeros(4), np.zeros(3), np.array([0.0, 0.0, -1.0]), timestamp_s=0.0)
    _, _, st_v1 = v1_guard.filter_targets(np.full(10, 1.57), np.zeros(4), r_v1, dt_s=0.02, now_s=0.5)
    assert not st_v1.estop_active and (SafetyFault.BUS_TIMEOUT in st_v1.faults)


def test_wave5_featherstone_exports_and_coupled_kernel_solref_noslip() -> None:
    """Verify Featherstone exports and coupled_kernel SOLREF + noslip normal/limit reprojection."""
    assert TendonCouplingSpec is not None
    assert callable(resolve_frictionloss_for_tree)

    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0, mat_id=0)])
    obj = RigidObjectSpec(
        name='ball',
        shape=SphereShape(radius=0.05),
        mass=1.0,
        pose=(0.0, 0.0, 0.1),
    )
    scene = compile_unified_scene([], [obj], sdf_world=world, bvhs=[], gravity=(0.0, 0.0, -9.81))
    src, _ = _generate_unified_source(
        scene,
        use_fp64=True,
        sdf_code='__device__ __noinline__ SdfHit sdf_world_query(real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) { return sdf_empty(px, py, pz); }',
        has_sdf=False,
        n_mats=1,
        max_contacts=16,
        max_robot_contacts=8,
        pgs_iters=20,
        proj_iters=4,
        erp=0.2,
        cfm=1e-6,
        margin=0.002,
        max_baum=2.0,
        env_mu=0.8,
        env_rest=0.0,
        env_torsional_mu=0.005,
        env_rolling_mu=0.0005,
        condim=4,
        warm_start_factor=0.5,
        split_impulse=True,
        split_impulse_iters=8,
        ccd_enabled=False,
        sleep_enabled=False,
        sleep_lin_thresh=0.05,
        sleep_ang_thresh=0.1,
        sleep_time_thresh=0.35,
        obj_sdf_k=1,
        obj_sdf_pts_flat=[-1.0, -1.0, -1.0, -1.0],
        n_beam_z=0,
        noslip_iters=5,
        solref=(0.02, 1.0),
    )
    assert '#define UF_USE_SOLREF 1' in src
    assert '#define UF_SPLIT_IMPULSE 0' in src
    assert 'uf_noslip_solve(w, nc, nl, nf, ds, ost);' in src
    assert 'Re-project normal complementarity (lam_n >= 0)' in src
    assert '#if UF_NLIM_RAW > 0 && UF_NV_RAW > 0' in src.split('uf_noslip_solve(')[1].split('uf_split_impulse_solve(')[0]
