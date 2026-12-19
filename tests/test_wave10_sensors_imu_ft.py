"""Wave 10 unit & MuJoCo-4.1.0 parity tests for GPU Sim2Real IMU, 6-axis FT, and MJCF SensorBank."""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.assets_zoo.importers import load_industrial_mjcf
from flexgraph.featherstone.tree import FeatherstoneRefSolver, compile_articulation_tree
from flexgraph.math3d import cross, quat_conj, quat_mul, quat_rotate, quat_to_mat
from flexgraph.sensors.imu_contact_gpu import (
    ForceTorqueSensorCfg,
    GpuForceTorqueSensor,
    GpuImuSensor,
    ImuSensorCfg,
    MjcfSensorBank,
    is_gpu_imu_available,
)


def _devices() -> list[str]:
    devs = ['cpu']
    if is_gpu_imu_available():
        devs.append('cuda')
    return devs


def _axis_angle_quat(axis: tuple[float, float, float], angle_rad: float, device: str, dtype: torch.dtype) -> torch.Tensor:
    ax = torch.tensor(axis, device=device, dtype=dtype)
    ax = ax / torch.linalg.vector_norm(ax)
    s = math.sin(0.5 * angle_rad)
    c = math.cos(0.5 * angle_rad)
    return torch.tensor([ax[0] * s, ax[1] * s, ax[2] * s, c], device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. GpuImuSensor Physics Tests (Free Fall, Static Upright/Tilted, Lever Arm)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('device', _devices())
def test_imu_free_fall_zero_specific_force(device: str) -> None:
    B = 4
    cfg = ImuSensorCfg(gravity=(0.0, 0.0, -9.81))
    imu = GpuImuSensor(cfg, batch_size=B, n_imus=1, device=device, dtype=torch.float64)

    # Arbitrary body orientations in free fall (analytical acceleration mode)
    q0 = _axis_angle_quat((1.0, 0.0, 0.0), math.radians(25.0), device, torch.float64)
    q1 = _axis_angle_quat((0.0, 1.0, 0.0), math.radians(-40.0), device, torch.float64)
    q2 = _axis_angle_quat((0.0, 0.0, 1.0), math.radians(75.0), device, torch.float64)
    q3 = _axis_angle_quat((1.0, 1.0, 1.0), math.radians(60.0), device, torch.float64)
    quats = torch.stack((q0, q1, q2, q3), dim=0)

    a_grav = torch.tensor([[0.0, 0.0, -9.81]], device=device, dtype=torch.float64).expand(B, 3)
    omega = torch.zeros((B, 3), device=device, dtype=torch.float64)

    acc_b, gyro_b = imu.update(quat=quats, ang_vel=omega, lin_acc=a_grav)
    assert acc_b.shape == (B, 1, 3)
    assert gyro_b.shape == (B, 1, 3)
    assert float(acc_b.abs().max().item()) < 1e-12
    assert float(gyro_b.abs().max().item()) < 1e-12

    # Finite-difference velocity free-fall mode: v_z(t) = -9.81 * t
    imu.reset()
    dt = 0.005
    v0 = torch.zeros((B, 3), device=device, dtype=torch.float64)
    v1 = torch.tensor([[0.0, 0.0, -9.81 * dt]], device=device, dtype=torch.float64).expand(B, 3)
    imu.update(quat=quats, lin_vel=v0, ang_vel=omega, dt=dt)
    acc_fd, gyro_fd = imu.update(quat=quats, lin_vel=v1, ang_vel=omega, dt=dt)
    assert float(acc_fd.abs().max().item()) < 1e-12
    assert float(gyro_fd.abs().max().item()) < 1e-12


@pytest.mark.parametrize('device', _devices())
def test_imu_static_upright_and_30deg_tilted(device: str) -> None:
    B = 4
    dtp = torch.float64
    cfg_upright = ImuSensorCfg(gravity=(0.0, 0.0, -9.81))
    imu_up = GpuImuSensor(cfg_upright, batch_size=B, device=device, dtype=dtp)

    q_id = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtp).expand(B, 4)
    acc_up, gyro_up = imu_up.update(quat=q_id, ang_vel=torch.zeros((B, 3), device=device, dtype=dtp))
    expected_up = torch.tensor([0.0, 0.0, 9.81], device=device, dtype=dtp).view(1, 1, 3).expand(B, 1, 3)
    assert float((acc_up - expected_up).abs().max().item()) < 1e-12
    assert float(gyro_up.abs().max().item()) < 1e-12

    # 30-deg roll about X, 30-deg pitch about Y, and combined body + mount offset_quat
    theta = math.radians(30.0)
    q_roll30 = _axis_angle_quat((1.0, 0.0, 0.0), theta, device, dtp)
    q_pitch30 = _axis_angle_quat((0.0, 1.0, 0.0), theta, device, dtp)
    q_off = _axis_angle_quat((0.0, 0.0, 1.0), math.radians(45.0), device, dtp)

    cfg_multi = [
        ImuSensorCfg(gravity=(0.0, 0.0, -9.81)),
        ImuSensorCfg(gravity=(0.0, 0.0, -9.81), offset_quat=tuple(float(x) for x in q_off.tolist())),
    ]
    imu_tilt = GpuImuSensor(cfg_multi, batch_size=B, device=device, dtype=dtp)
    q_body = torch.stack((q_roll30, q_pitch30, q_roll30, q_pitch30), dim=0)
    acc_tilt, _ = imu_tilt.update(quat=q_body)

    g_neg = torch.tensor([0.0, 0.0, 9.81], device=device, dtype=dtp)
    for b in range(B):
        qb = q_body[b]
        R_b = quat_to_mat(qb)
        exp0 = R_b.T @ g_neg
        R_imu1 = quat_to_mat(quat_mul(qb, q_off))
        exp1 = R_imu1.T @ g_neg
        assert float((acc_tilt[b, 0] - exp0).abs().max().item()) < 1e-12
        assert float((acc_tilt[b, 1] - exp1).abs().max().item()) < 1e-12


@pytest.mark.parametrize('device', _devices())
def test_imu_off_com_centripetal_and_tangential_acceleration(device: str) -> None:
    B = 4
    dtp = torch.float64
    r_local = (0.3, -0.15, 0.25)
    q_off = _axis_angle_quat((0.0, 1.0, 0.0), math.radians(20.0), device, dtp)
    cfg = ImuSensorCfg(
        gravity=(0.0, 0.0, -9.81),
        offset_pos=r_local,
        offset_quat=tuple(float(x) for x in q_off.tolist()),
    )
    imu = GpuImuSensor(cfg, batch_size=B, device=device, dtype=dtp)

    # Pure centripetal check: r = (0.2, 0, 0), omega = (0, 0, 5), q_body = I, q_off = I
    imu_cent = GpuImuSensor(
        ImuSensorCfg(offset_pos=(0.2, 0.0, 0.0)),
        batch_size=B,
        device=device,
        dtype=dtp,
    )
    q_id = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtp).expand(B, 4)
    w_spin = torch.tensor([0.0, 0.0, 5.0], device=device, dtype=dtp).expand(B, 3)
    acc_c, gyro_c = imu_cent.update(
        quat=q_id,
        ang_vel=w_spin,
        lin_acc=torch.zeros((B, 3), device=device, dtype=dtp),
        ang_acc=torch.zeros((B, 3), device=device, dtype=dtp),
    )
    # omega x (omega x r) = (-25 * 0.2, 0, 0) = (-5.0, 0, 0), plus -g = (0, 0, +9.81)
    expected_c = torch.tensor([-5.0, 0.0, 9.81], device=device, dtype=dtp).view(1, 1, 3).expand(B, 1, 3)
    assert float((acc_c - expected_c).abs().max().item()) < 1e-12
    assert float((gyro_c - w_spin[:, None, :]).abs().max().item()) < 1e-12

    # Full general 3D off-COM lever arm: a_body + alpha x r_w + omega x (omega x r_w) - g
    q_body = torch.stack(
        [
            _axis_angle_quat((1.0, 2.0, -0.5), 0.35 * (b + 1), device, dtp)
            for b in range(B)
        ],
        dim=0,
    )
    lin_acc = torch.tensor(
        [[1.2, -0.7, 2.5], [0.0, 0.0, -9.81], [-3.1, 1.4, 0.2], [0.5, 0.5, 0.5]],
        device=device,
        dtype=dtp,
    )
    ang_vel = torch.tensor(
        [[1.5, -2.0, 3.0], [-0.5, 4.0, 1.0], [2.2, 1.1, -3.5], [0.0, 0.0, 5.0]],
        device=device,
        dtype=dtp,
    )
    ang_acc = torch.tensor(
        [[2.0, -1.0, 0.5], [0.0, 0.0, 0.0], [-1.5, 3.2, -2.1], [4.0, -2.0, 1.0]],
        device=device,
        dtype=dtp,
    )

    acc_b, gyro_b = imu.update(quat=q_body, ang_vel=ang_vel, lin_acc=lin_acc, ang_acc=ang_acc)
    r_loc_t = torch.tensor(r_local, device=device, dtype=dtp).expand(B, 3)
    r_w = quat_rotate(q_body, r_loc_t)
    a_site = lin_acc + cross(ang_acc, r_w) + cross(ang_vel, cross(ang_vel, r_w))
    g_w = torch.tensor([0.0, 0.0, -9.81], device=device, dtype=dtp).expand(B, 3)
    q_imu = quat_mul(q_body, q_off.expand(B, 4))
    q_imu_inv = quat_conj(q_imu)
    exp_acc = quat_rotate(q_imu_inv, a_site - g_w)[:, None, :]
    exp_gyro = quat_rotate(q_imu_inv, ang_vel)[:, None, :]

    assert float((acc_b - exp_acc).abs().max().item()) < 1e-12
    assert float((gyro_b - exp_gyro).abs().max().item()) < 1e-12


def test_imu_allan_variance_bias_random_walk_gpu() -> None:
    if not is_gpu_imu_available():
        pytest.skip('CUDA / NVRTC not available')

    B = 64
    dt = 0.01
    sigma_a_rw = 0.25
    sigma_g_rw = 0.08
    cfg = ImuSensorCfg(
        gravity=(0.0, 0.0, -9.81),
        accel_noise_std=0.0,
        gyro_noise_std=0.0,
        accel_bias_init_std=0.0,
        gyro_bias_init_std=0.0,
        accel_bias_rw=sigma_a_rw,
        gyro_bias_rw=sigma_g_rw,
        seed=1234,
    )
    imu = GpuImuSensor(cfg, batch_size=B, n_imus=1, device='cuda', dtype=torch.float64)

    q_id = torch.tensor([0.0, 0.0, 0.0, 1.0], device='cuda', dtype=torch.float64).expand(B, 4)
    a_ff = torch.tensor([0.0, 0.0, -9.81], device='cuda', dtype=torch.float64).expand(B, 3)
    w_zero = torch.zeros((B, 3), device='cuda', dtype=torch.float64)

    rms_a_hist: list[float] = []
    rms_g_hist: list[float] = []
    for _ in range(100):
        acc_b, gyro_b = imu.update(quat=q_id, ang_vel=w_zero, lin_acc=a_ff, dt=dt)
        rms_a_hist.append(float(torch.sqrt((acc_b ** 2).mean()).item()))
        rms_g_hist.append(float(torch.sqrt((gyro_b ** 2).mean()).item()))

    # Compare 5 evenly-spaced 20-step checkpoints (t = 0.2, 0.4, 0.6, 0.8, 1.0 s)
    checkpoints = [19, 39, 59, 79, 99]
    rms_a_cp = [rms_a_hist[i] for i in checkpoints]
    rms_g_cp = [rms_g_hist[i] for i in checkpoints]
    for i in range(len(checkpoints) - 1):
        assert rms_a_cp[i] < rms_a_cp[i + 1], f'Accel bias RMS did not grow monotonically: {rms_a_cp}'
        assert rms_g_cp[i] < rms_g_cp[i + 1], f'Gyro bias RMS did not grow monotonically: {rms_g_cp}'

    # Check sqrt(t) scaling law: RMS(t) / (sigma_rw * sqrt(t)) ~ 1.0
    t_end = 100 * dt
    expected_a_end = sigma_a_rw * math.sqrt(t_end)
    expected_g_end = sigma_g_rw * math.sqrt(t_end)
    assert 0.70 * expected_a_end < rms_a_hist[-1] < 1.30 * expected_a_end
    assert 0.70 * expected_g_end < rms_g_hist[-1] < 1.30 * expected_g_end
    # Ratio of end RMS (t=1.0) to step-25 RMS (t=0.25) should be ~ sqrt(4) = 2.0
    ratio_a = rms_a_hist[99] / rms_a_hist[24]
    assert 1.5 < ratio_a < 2.6


@pytest.mark.parametrize('device', _devices())
def test_imu_misalignment_scale_clip_and_selective_reset(device: str) -> None:
    B = 4
    dtp = torch.float64
    cfg = ImuSensorCfg(
        accel_scale=(1.1, 0.9, 1.0),
        gyro_scale=(1.0, 1.0, 1.2),
        cross_axis_misalignment=0.05,
        accel_bias_init_std=0.2,
        accel_clip=12.0,
        gyro_clip=(-2.0, 2.0),
        seed=7,
    )
    imu = GpuImuSensor(cfg, batch_size=B, device=device, dtype=dtp)
    q_id = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=dtp).expand(B, 4)
    w = torch.tensor([0.0, 0.0, 3.0], device=device, dtype=dtp).expand(B, 3)
    la = torch.tensor([0.0, 0.0, 5.0], device=device, dtype=dtp).expand(B, 3)

    acc_b, gyro_b = imu.update(quat=q_id, ang_vel=w, lin_acc=la)
    assert float(acc_b.abs().max().item()) <= 12.0 + 1e-12
    assert float(gyro_b.min().item()) >= -2.0 - 1e-12
    assert float(gyro_b.max().item()) <= 2.0 + 1e-12

    # Selective reset only changes env_ids=[1, 3]
    bias_before = imu.accel_bias.clone()
    imu.reset(env_ids=[1, 3])
    assert float((imu.accel_bias[0] - bias_before[0]).abs().max().item()) == 0.0
    assert float((imu.accel_bias[2] - bias_before[2]).abs().max().item()) == 0.0
    assert float((imu.accel_bias[1] - bias_before[1]).abs().max().item()) > 1e-9
    assert float((imu.accel_bias[3] - bias_before[3]).abs().max().item()) > 1e-9


# ---------------------------------------------------------------------------
# 2. GpuForceTorqueSensor Tests (Gravity Compensation, Tare, LPF, Drift)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('device', _devices())
def test_force_torque_gravity_tare_and_lpf_attenuation(device: str) -> None:
    B = 4
    dtp = torch.float64
    mass = 2.5
    com_loc = (0.12, -0.08, 0.20)
    cfg = ForceTorqueSensorCfg(
        gravity=(0.0, 0.0, -9.81),
        sensor_mass=mass,
        com_local=com_loc,
        cutoff_hz=10.0,
        drift_rate_per_s=0.0,
    )
    ft = GpuForceTorqueSensor(cfg, batch_size=B, n_ft=1, device=device, dtype=dtp)

    # Arbitrary tilted orientations + payload weight m*g and com x (m*g)
    quats = torch.stack(
        [_axis_angle_quat((1.0, 1.0, 0.5), 0.3 * (b + 1), device, dtp) for b in range(B)],
        dim=0,
    )
    g_w = torch.tensor([0.0, 0.0, -9.81], device=device, dtype=dtp).expand(B, 3)
    g_loc = quat_rotate(quat_conj(quats), g_w)
    mg_loc = mass * g_loc
    tau_g_loc = cross(torch.tensor(com_loc, device=device, dtype=dtp).expand(B, 3), mg_loc)
    grav_wrench = torch.cat((mg_loc, tau_g_loc), dim=-1)  # [B, 6]

    # Exact cancellation of gravity wrench
    w_zero = ft.update(grav_wrench, quat=quats, dt=0.001)
    assert w_zero.shape == (B, 1, 6)
    assert float(w_zero.abs().max().item()) < 1e-12

    # Tare steady external offset + gravity load
    ext_offset = torch.tensor([15.0, -4.0, 8.5, 0.6, -1.2, 0.3], device=device, dtype=dtp).expand(B, 6)
    ft.reset()
    _ = ft.update(grav_wrench + ext_offset, quat=quats, dt=0.001)
    ft.tare()
    after_tare = ft.update(grav_wrench + ext_offset, quat=quats, dt=0.001)
    assert float(after_tare.abs().max().item()) < 1e-12

    # Feed 200 Hz high-frequency sinusoid jitter (sampling at 1000 Hz, dt=0.001) with 10 Hz LPF cutoff
    dt = 0.001
    amp = 10.0
    freq_hz = 200.0
    out_peak_tail = 0.0
    for k in range(1, 251):
        t = k * dt
        jit = amp * math.sin(2.0 * math.pi * freq_hz * t)
        w_jit = grav_wrench + ext_offset + jit
        out = ft.update(w_jit, quat=quats, dt=dt)
        if k >= 150:
            out_peak_tail = max(out_peak_tail, float(out.abs().max().item()))

    # Theoretical 1st-order LPF gain at f=200 Hz, fc=10 Hz is ~ 1 / sqrt(1 + 20^2) ~ 0.050 -> ~0.5 N
    assert out_peak_tail < 0.07 * amp, f'200 Hz jitter not attenuated enough by 10 Hz LPF: peak={out_peak_tail}'


@pytest.mark.parametrize('device', _devices())
def test_force_torque_tare_before_first_update_and_drift(device: str) -> None:
    B = 2
    dtp = torch.float64
    cfg = ForceTorqueSensorCfg(
        drift_rate_per_s=(0.5, 0.0, -0.2, 0.0, 0.0, 0.1),
        cutoff_hz=0.0,
    )
    # Lazy batch_size + tare() before first update()
    ft = GpuForceTorqueSensor(cfg, device=device, dtype=dtp)
    ft.tare()
    w0 = torch.tensor([[3.0, -1.0, 5.0, 0.2, 0.4, -0.6], [1.0, 2.0, -3.0, 0.0, 0.1, 0.2]], device=device, dtype=dtp)
    out0 = ft.update(w0, dt=0.0)
    assert float(out0.abs().max().item()) < 1e-12

    # Advance 10 steps of dt=0.1 -> total t=1.0 s -> drift = (0.5, 0, -0.2, 0, 0, 0.1)
    for _ in range(10):
        out = ft.update(w0, dt=0.1)
    expected_drift = torch.tensor([0.5, 0.0, -0.2, 0.0, 0.0, 0.1], device=device, dtype=dtp).view(1, 1, 6).expand(B, 1, 6)
    assert float((out - expected_drift).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# 3. MjcfSensorBank Live Cross-Check vs MuJoCo 4.1.0 d.sensordata
# ---------------------------------------------------------------------------
_FIXED_ARM_MJCF = """
<mujoco model="sensor_arm_3dof">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>
  <worldbody>
    <body name="link1" pos="0 0 0.5" euler="0.2 -0.1 0.3">
      <inertial pos="0.05 0 0" mass="1.2" diaginertia="0.01 0.02 0.02"/>
      <joint name="j1" type="hinge" pos="0.04 -0.02 0.01" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.03"/>
      <site name="site1" pos="0.12 0.03 -0.02"/>
      <body name="link2" pos="0.25 0.02 0.01" euler="0.1 0.3 -0.2">
        <inertial pos="0.1 0 0" mass="0.8" diaginertia="0.008 0.01 0.01"/>
        <joint name="j2" type="hinge" pos="0 0 0" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.025"/>
        <site name="imu_site" pos="0.18 -0.04 0.03"/>
        <body name="link3" pos="0.22 0 0">
          <inertial pos="0.06 0 0" mass="0.5" diaginertia="0.004 0.005 0.005"/>
          <joint name="j3" type="slide" pos="0 0 0" axis="1 0 0"/>
          <geom type="sphere" pos="0.1 0 0" size="0.03"/>
          <site name="tip_site" pos="0.1 0.01 -0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" gear="1"/>
    <motor name="m2" joint="j2" gear="1"/>
    <motor name="m3" joint="j3" gear="1"/>
  </actuator>
  <sensor>
    <jointpos name="s_j1_pos" joint="j1"/>
    <jointpos name="s_j2_pos" joint="j2"/>
    <jointpos name="s_j3_pos" joint="j3"/>
    <jointvel name="s_j1_vel" joint="j1"/>
    <jointvel name="s_j2_vel" joint="j2"/>
    <jointvel name="s_j3_vel" joint="j3"/>
    <framepos name="s_pos1" objtype="site" objname="site1"/>
    <framequat name="s_quat1" objtype="site" objname="site1"/>
    <framepos name="s_imu_pos" objtype="site" objname="imu_site"/>
    <framequat name="s_imu_quat" objtype="site" objname="imu_site"/>
    <accelerometer name="s_imu_acc" site="imu_site"/>
    <gyro name="s_imu_gyro" site="imu_site"/>
    <velocimeter name="s_imu_vel" site="imu_site"/>
    <framepos name="s_tip_pos" objtype="site" objname="tip_site"/>
    <accelerometer name="s_tip_acc" site="tip_site"/>
    <gyro name="s_tip_gyro" site="tip_site"/>
  </sensor>
</mujoco>
"""

_FLOATING_ARM_MJCF = """
<mujoco model="floating_sensor_bot">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>
  <worldbody>
    <body name="chassis" pos="0.1 -0.2 1.2">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.05 0.06 0.07"/>
      <geom type="box" size="0.12 0.08 0.05"/>
      <site name="chassis_imu" pos="0.07 -0.03 0.04"/>
      <body name="arm1" pos="0.12 0 0">
        <inertial pos="0.1 0 0" mass="0.6" diaginertia="0.005 0.006 0.006"/>
        <joint name="shoulder" type="hinge" pos="0 0 0" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
        <site name="arm_imu" pos="0.15 0.02 -0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_shoulder" joint="shoulder" gear="1"/>
  </actuator>
  <sensor>
    <framepos name="f_pos" objtype="site" objname="chassis_imu"/>
    <framequat name="f_quat" objtype="site" objname="chassis_imu"/>
    <accelerometer name="f_acc" site="chassis_imu"/>
    <gyro name="f_gyro" site="chassis_imu"/>
    <velocimeter name="f_vel" site="chassis_imu"/>
    <jointpos name="j_pos" joint="shoulder"/>
    <jointvel name="j_vel" joint="shoulder"/>
    <framepos name="a_pos" objtype="site" objname="arm_imu"/>
    <framequat name="a_quat" objtype="site" objname="arm_imu"/>
    <accelerometer name="a_acc" site="arm_imu"/>
    <gyro name="a_gyro" site="arm_imu"/>
  </sensor>
</mujoco>
"""


def _mj_free_state_to_fg(
    mj_qpos: torch.Tensor,
    mj_qvel: torch.Tensor,
    mj_qacc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert MuJoCo freejoint+hinge (qpos, qvel, qacc) to FlexGraph (q, qd, qdd)."""
    q = mj_qpos.clone()
    q[3:7] = torch.tensor([mj_qpos[4], mj_qpos[5], mj_qpos[6], mj_qpos[3]], dtype=mj_qpos.dtype)
    R_b = quat_to_mat(q[3:7])

    qd = mj_qvel.clone()
    w_b = mj_qvel[3:6]
    v_b = R_b.T @ mj_qvel[:3]
    qd[:3] = w_b
    qd[3:6] = v_b

    qdd = mj_qacc.clone()
    alpha_b = mj_qacc[3:6]
    a_sp_b = R_b.T @ mj_qacc[:3] - torch.linalg.cross(w_b, v_b)
    qdd[:3] = alpha_b
    qdd[3:6] = a_sp_b
    return q, qd, qdd


@pytest.mark.parametrize('device', _devices())
def test_mjcf_sensor_bank_parity_against_mujoco(device: str) -> None:
    mujoco = pytest.importorskip('mujoco')

    # 1. Fixed-base multi-joint arm (includes nonzero anchor_b, rotated bodies, hinge + slide joints)
    bundle = load_industrial_mjcf(_FIXED_ARM_MJCF)
    tree = compile_articulation_tree(bundle.graph)
    bank = MjcfSensorBank(bundle.sensors, tree, quat_order='wxyz', device=device, dtype=torch.float64)

    mj_model = mujoco.MjModel.from_xml_string(_FIXED_ARM_MJCF)
    mj_data = mujoco.MjData(mj_model)
    assert bank.total_dim == mj_model.nsensordata

    test_states = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.45, -0.32, 0.08], [1.2, -2.5, 0.4], [3.0, -1.5, 0.8]),
        ([-0.7, 0.55, -0.04], [-2.1, 1.8, -0.9], [0.5, 4.2, -1.2]),
        ([0.25, 0.40, 0.02], [0.8, 1.1, 0.3], [1.5, -0.9, 0.2]),
    ]
    q_list, qd_list, qdd_list, mj_sd_list = [], [], [], []
    for qp, qv, ctrl in test_states:
        mj_data.qpos[:] = qp
        mj_data.qvel[:] = qv
        mj_data.ctrl[:] = ctrl
        mujoco.mj_forward(mj_model, mj_data)
        q_list.append(torch.tensor(mj_data.qpos, dtype=torch.float64))
        qd_list.append(torch.tensor(mj_data.qvel, dtype=torch.float64))
        qdd_list.append(torch.tensor(mj_data.qacc, dtype=torch.float64))
        mj_sd_list.append(torch.tensor(mj_data.sensordata, dtype=torch.float64))

    q_b = torch.stack(q_list, dim=0).to(device)
    qd_b = torch.stack(qd_list, dim=0).to(device)
    qdd_b = torch.stack(qdd_list, dim=0).to(device)
    mj_sd = torch.stack(mj_sd_list, dim=0).to(device)

    fg_sd = bank.evaluate(q_b, qd_b, qdd=qdd_b)
    assert fg_sd.shape == mj_sd.shape
    max_err_fixed = float((fg_sd - mj_sd).abs().max().item())
    assert max_err_fixed < 1e-5, f'Fixed-base MjcfSensorBank vs MuJoCo max_err={max_err_fixed:.3e}'

    # 2. Floating-base multi-joint robot (<freejoint/> + hinge)
    bundle_f = load_industrial_mjcf(_FLOATING_ARM_MJCF)
    ref_f = FeatherstoneRefSolver(bundle_f.graph, device=device, dtype=torch.float64)
    bank_f = MjcfSensorBank(bundle_f.sensors, ref_f, quat_order='wxyz', device=device, dtype=torch.float64)

    mj_m_f = mujoco.MjModel.from_xml_string(_FLOATING_ARM_MJCF)
    mj_d_f = mujoco.MjData(mj_m_f)
    assert bank_f.total_dim == mj_m_f.nsensordata

    float_states = [
        # Free fall with spin + arm motion
        ([0.1, -0.2, 1.2, 1.0, 0.0, 0.0, 0.0, 0.3], [0.4, -0.3, -0.5, 1.2, -0.8, 2.1, -1.4], [0.8]),
        # Tilted free fall
        (
            [0.0, 0.0, 1.5, math.cos(0.25), math.sin(0.25) * 0.6, math.sin(0.25) * 0.8, 0.0, -0.5],
            [-0.5, 0.7, 0.2, -1.5, 2.0, -0.9, 2.2],
            [-1.2],
        ),
    ]
    fq_l, fqd_l, fqdd_l, fmj_l = [], [], [], []
    for qp, qv, ctrl in float_states:
        mj_d_f.qpos[:] = qp
        mj_d_f.qvel[:] = qv
        mj_d_f.ctrl[:] = ctrl
        mujoco.mj_forward(mj_m_f, mj_d_f)
        qf, qdf, qddf = _mj_free_state_to_fg(
            torch.tensor(mj_d_f.qpos, dtype=torch.float64),
            torch.tensor(mj_d_f.qvel, dtype=torch.float64),
            torch.tensor(mj_d_f.qacc, dtype=torch.float64),
        )
        fq_l.append(qf)
        fqd_l.append(qdf)
        fqdd_l.append(qddf)
        fmj_l.append(torch.tensor(mj_d_f.sensordata, dtype=torch.float64))

    fg_sd_f = bank_f.evaluate(
        torch.stack(fq_l, dim=0).to(device),
        torch.stack(fqd_l, dim=0).to(device),
        qdd=torch.stack(fqdd_l, dim=0).to(device),
    )
    mj_sd_f = torch.stack(fmj_l, dim=0).to(device)
    max_err_float = float((fg_sd_f - mj_sd_f).abs().max().item())
    assert max_err_float < 1e-5, f'Floating-base MjcfSensorBank vs MuJoCo max_err={max_err_float:.3e}'

    # Verify quat_order='xyzw' conversion matches wxyz slice
    bank_xyzw = MjcfSensorBank(bundle_f.sensors, ref_f, quat_order='xyzw', device=device, dtype=torch.float64)
    sd_xyzw = bank_xyzw.evaluate(
        torch.stack(fq_l, dim=0).to(device),
        torch.stack(fqd_l, dim=0).to(device),
        qdd=torch.stack(fqdd_l, dim=0).to(device),
    )
    sl = bank_f.sensor_slices['f_quat']
    q_wxyz = fg_sd_f[:, sl]
    q_xyzw = sd_xyzw[:, sl]
    assert float((q_wxyz[:, 0] - q_xyzw[:, 3]).abs().max().item()) < 1e-12
    assert float((q_wxyz[:, 1:4] - q_xyzw[:, 0:3]).abs().max().item()) < 1e-12


@pytest.mark.parametrize('device', _devices())
def test_mjcf_sensor_bank_touch_force_torque_and_direct_body_mode(device: str) -> None:
    xml = """
    <mujoco model="touch_ft_bot">
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          <geom type="sphere" size="0.05"/>
          <site name="foot_site" pos="0 0 -0.05"/>
        </body>
      </worldbody>
      <sensor>
        <touch name="foot_touch" site="foot_site"/>
        <force name="foot_force" site="foot_site"/>
        <torque name="foot_torque" site="foot_site"/>
      </sensor>
    </mujoco>
    """
    bundle = load_industrial_mjcf(xml)
    tree = compile_articulation_tree(bundle.graph)
    bank = MjcfSensorBank(bundle, tree, device=device, dtype=torch.float64)

    B = 2
    q_90z = _axis_angle_quat((0.0, 0.0, 1.0), math.pi / 2.0, device, torch.float64)
    q_id = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float64)
    body_pos = torch.tensor([[[0.0, 0.0, 0.5]], [[1.0, 2.0, 0.5]]], device=device, dtype=torch.float64)
    body_quat = torch.stack((q_id, q_90z), dim=0).unsqueeze(1)
    # 6D world wrench [fx, fy, fz, tx, ty, tz]
    wrench_w = torch.tensor(
        [[[3.0, 4.0, 12.0, 1.0, 0.0, 0.0]], [[3.0, 4.0, 12.0, 1.0, 0.0, 0.0]]],
        device=device,
        dtype=torch.float64,
    )

    out = bank.evaluate(body_pos=body_pos, body_quat=body_quat, contact_force=wrench_w)
    assert out.shape == (B, 7)
    # Touch = ||[3, 4, 12]|| = 13
    assert float((out[:, bank.sensor_slices['foot_touch']] - 13.0).abs().max().item()) < 1e-12
    # Env 0 (identity): force = [3, 4, 12], torque = [1, 0, 0]
    assert float((out[0, bank.sensor_slices['foot_force']] - torch.tensor([3.0, 4.0, 12.0], device=device, dtype=torch.float64)).abs().max().item()) < 1e-12
    # Env 1 (+90 deg Z): R^T [3, 4, 12] = [4, -3, 12], R^T [1, 0, 0] = [0, -1, 0]
    assert float((out[1, bank.sensor_slices['foot_force']] - torch.tensor([4.0, -3.0, 12.0], device=device, dtype=torch.float64)).abs().max().item()) < 1e-12
    assert float((out[1, bank.sensor_slices['foot_torque']] - torch.tensor([0.0, -1.0, 0.0], device=device, dtype=torch.float64)).abs().max().item()) < 1e-12


def test_imu_and_ft_fp32_gpu_cpu_parity() -> None:
    if not is_gpu_imu_available():
        pytest.skip('CUDA / NVRTC not available')

    B = 4
    imu_cfg = ImuSensorCfg(offset_pos=(0.1, -0.2, 0.05), accel_scale=(1.02, 0.98, 1.0), cross_axis_misalignment=0.02)
    imu_gpu = GpuImuSensor(imu_cfg, batch_size=B, device='cuda', dtype=torch.float32)
    imu_cpu = GpuImuSensor(imu_cfg, batch_size=B, device='cpu', dtype=torch.float32)

    q = torch.stack([_axis_angle_quat((1.0, -0.5, 0.3), 0.25 * (b + 1), 'cpu', torch.float32) for b in range(B)], dim=0)
    w = torch.tensor([[0.5, -1.0, 2.0]] * B, dtype=torch.float32)
    la = torch.tensor([[1.0, -0.5, 0.2]] * B, dtype=torch.float32)
    aa = torch.tensor([[-0.3, 0.7, 1.1]] * B, dtype=torch.float32)

    ag, wg = imu_gpu.update(quat=q.cuda(), ang_vel=w.cuda(), lin_acc=la.cuda(), ang_acc=aa.cuda())
    ac, wc = imu_cpu.update(quat=q, ang_vel=w, lin_acc=la, ang_acc=aa)
    assert float((ag.cpu() - ac).abs().max().item()) < 1e-5
    assert float((wg.cpu() - wc).abs().max().item()) < 1e-5

    ft_cfg = ForceTorqueSensorCfg(sensor_mass=1.2, com_local=(0.05, 0.02, -0.1), cutoff_hz=12.0, drift_rate_per_s=0.1)
    ft_gpu = GpuForceTorqueSensor(ft_cfg, batch_size=B, device='cuda', dtype=torch.float32)
    ft_cpu = GpuForceTorqueSensor(ft_cfg, batch_size=B, device='cpu', dtype=torch.float32)
    wr = torch.tensor([[4.0, -2.0, 12.0, 0.5, -0.3, 0.1]] * B, dtype=torch.float32)
    wg1 = ft_gpu.update(wr.cuda(), quat=q.cuda(), dt=0.005)
    wc1 = ft_cpu.update(wr, quat=q, dt=0.005)
    assert float((wg1.cpu() - wc1).abs().max().item()) < 1e-5

