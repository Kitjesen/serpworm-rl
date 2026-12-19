"""Hardware abstraction, serial bus adapter, HIL mock bridge, and telemetry logging.

Supports the 5-segment SerpWorm robot (10 tendon servos + 4 inter-segment yaw
FashionStar 26KG serial bus servos + single 6-axis IMU) with clean separation
between the abstract protocol, deterministic HIL simulation, real UART bus
driver (with safe dry-run fallback), and compressed ``.npz`` telemetry capture.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Sequence

import numpy as np

from serpworm.config import HardwareConfig

try:
    import serial as _pyserial  # type: ignore[import-untyped]
except ImportError:
    _pyserial = None

__all__ = [
    'FS_REQ_HEADER',
    'FS_RESP_HEADER',
    'FS_CMD_PING',
    'FS_CMD_SET_ANGLE',
    'FS_CMD_SET_DAMPING',
    'FS_CMD_QUERY_ANGLE',
    'FS_CMD_QUERY_MONITOR',
    'FS_SET_ANGLE_FRAME_BYTES',
    'FS_QUERY_ANGLE_REQ_BYTES',
    'FS_QUERY_ANGLE_RESP_BYTES',
    'FS_CYCLE_BYTES_PER_SERVO',
    'SensorReading',
    'HardwareBridge',
    'MockHardwareConfig',
    'MockHardwareBridge',
    'FashionStarConfig',
    'FashionStarSerialBridge',
    'TelemetryRecorder',
    'estimate_serial_cycle_ms',
    'validate_serial_control_rate',
    'encode_fs_packet',
    'decode_fs_packet',
    'parse_imu_line',
    'parse_imu_binary_frame',
]

# FashionStar UART serial bus servo protocol constants (- + S half-duplex bus)
FS_REQ_HEADER = b'\x12\x4C'
FS_RESP_HEADER = b'\x05\x1C'
FS_CMD_PING = 0x01
FS_CMD_SET_ANGLE = 0x08
FS_CMD_SET_DAMPING = 0x09
FS_CMD_QUERY_ANGLE = 0x0A
FS_CMD_QUERY_MONITOR = 0x16

# Exact half-duplex wire byte counts per servo per full control cycle (8N1 = 10 bits/byte)
FS_SET_ANGLE_FRAME_BYTES = 12   # 2B hdr + 1B cmd + 1B len(=7) + 7B <BhHH + 1B chk
FS_QUERY_ANGLE_REQ_BYTES = 6    # 2B hdr + 1B cmd + 1B len(=1) + 1B <B + 1B chk
FS_QUERY_ANGLE_RESP_BYTES = 8   # 2B hdr + 1B cmd + 1B len(=3) + 3B <Bh + 1B chk
FS_CYCLE_BYTES_PER_SERVO = (
    FS_SET_ANGLE_FRAME_BYTES + FS_QUERY_ANGLE_REQ_BYTES + FS_QUERY_ANGLE_RESP_BYTES
)  # 26 bytes/servo/cycle


def estimate_serial_cycle_ms(
    n_servos: int = 14,
    baudrate: int = 115200,
    *,
    bits_per_byte: float = 10.0,
    n_buses: int = 1,
) -> float:
    """Compute deterministic minimum UART wire time (ms) for one write+query cycle.

    Each FashionStar servo requires 12 B (SET_ANGLE) + 6 B (QUERY_ANGLE req) +
    8 B (QUERY_ANGLE resp) = 26 B at 10 bits/byte (8N1):
      - 14 servos @ 115200 bps (1 bus): 31.60 ms (31.65 Hz max; 50 Hz infeasible)
      - 14 servos @ 1_000_000 bps (1 bus): 3.64 ms (274.73 Hz max; 50 Hz feasible)
    """
    if int(n_servos) <= 0:
        raise ValueError(f'n_servos must be positive, got {n_servos}')
    if int(baudrate) <= 0:
        raise ValueError(f'baudrate must be positive, got {baudrate}')
    if float(bits_per_byte) <= 0.0:
        raise ValueError(f'bits_per_byte must be positive, got {bits_per_byte}')
    if int(n_buses) <= 0:
        raise ValueError(f'n_buses must be positive, got {n_buses}')
    servos_per_bus = math.ceil(int(n_servos) / int(n_buses))
    return (
        servos_per_bus
        * float(FS_CYCLE_BYTES_PER_SERVO)
        * float(bits_per_byte)
        / float(baudrate)
        * 1000.0
    )


def validate_serial_control_rate(
    control_hz: float,
    *,
    n_servos: int = 14,
    baudrate: int = 115200,
    n_buses: int = 1,
    strict: bool = False,
) -> tuple[bool, float, float, str]:
    """Validate whether ``control_hz`` fits within half-duplex UART wire time.

    Returns ``(feasible, min_wire_ms, headroom_ms, recommendation)``. When
    ``strict=True`` and ``not feasible``, raises ``ValueError`` with exact
    wire-time math and actionable remediation.
    """
    hz = float(control_hz)
    if not math.isfinite(hz) or hz <= 0.0:
        raise ValueError(f'control_hz must be a positive finite number, got {control_hz!r}')
    min_wire_ms = estimate_serial_cycle_ms(n_servos=n_servos, baudrate=baudrate, n_buses=n_buses)
    period_ms = 1000.0 / hz
    headroom_ms = period_ms - min_wire_ms
    max_hz = 1000.0 / min_wire_ms
    feasible = headroom_ms >= 0.0
    if feasible:
        recommendation = (
            f'Feasible: {n_servos} servos @ {baudrate} bps ({n_buses} bus) require '
            f'{min_wire_ms:.2f} ms wire time (max {max_hz:.2f} Hz), leaving '
            f'{headroom_ms:.2f} ms headroom for {hz:.1f} Hz ({period_ms:.2f} ms period).'
        )
    else:
        recommendation = (
            f'Infeasible control rate {hz:.1f} Hz ({period_ms:.2f} ms period): '
            f'{n_servos} servos * {FS_CYCLE_BYTES_PER_SERVO} B * 10 bits / {baudrate} bps = '
            f'{min_wire_ms:.2f} ms wire time (max {max_hz:.2f} Hz, deficit {-headroom_ms:.2f} ms). '
            f'Lower control_hz to <= 25 Hz or upgrade baudrate to 1_000_000 bps / dual bus.'
        )
        if strict:
            raise ValueError(recommendation)
    return feasible, min_wire_ms, headroom_ms, recommendation


@dataclass
class SensorReading:
    """Single 50 Hz proprioceptive sensor snapshot from 14 bus servos + 6-axis IMU.

    Conventions (matching ``AutonomousPhaseEnv._read_sensors``):
      - ``servo_rad``: 10 tendon servo measured angles (rad).
      - ``yaw_rad``: 4 inter-segment yaw joint measured angles (rad).
      - ``gyro_rad_s``: 3-axis angular rate (rad/s) in IMU/plate frame.
      - ``proj_g``: 3-axis projected unit gravity vector in IMU/plate frame
        (upright robot has ``proj_g ≈ [0, 0, -1]``).
      - ``timestamp_s``: monotonic capture time (s).
      - ``bus_ok``: False if a serial bus timeout or CRC error occurred.
    """

    servo_rad: np.ndarray
    yaw_rad: np.ndarray
    gyro_rad_s: np.ndarray
    proj_g: np.ndarray
    timestamp_s: float
    bus_ok: bool = True
    servo_temps_c: np.ndarray | None = None
    servo_voltage_v: np.ndarray | None = None
    servo_current_ma: np.ndarray | None = None

    def __post_init__(self) -> None:
        s_arr = np.array(self.servo_rad, dtype=np.float64, copy=True).reshape(-1)
        y_arr = np.array(self.yaw_rad, dtype=np.float64, copy=True).reshape(-1)
        if (s_arr.size, y_arr.size) not in ((10, 4), (12, 5)):
            raise ValueError(
                f'SensorReading expects (10, 4) or (12, 5) servo/yaw angles, got ({s_arr.size}, {y_arr.size})'
            )
        self.servo_rad = s_arr
        self.yaw_rad = y_arr
        self.gyro_rad_s = np.array(self.gyro_rad_s, dtype=np.float64, copy=True).reshape(3)
        self.proj_g = np.array(self.proj_g, dtype=np.float64, copy=True).reshape(3)
        self.timestamp_s = float(self.timestamp_s)
        self.bus_ok = bool(self.bus_ok)

    @property
    def angles_rad(self) -> np.ndarray:
        """Concatenated 14D joint angles ``[servo(10), yaw(4)]``."""
        return np.concatenate((self.servo_rad, self.yaw_rad))


class HardwareBridge(ABC):
    """Abstract real-time I/O interface for SerpWorm deployment & HIL loops."""

    def connect(self) -> None:
        """Open hardware transports if applicable."""

    def close(self) -> None:
        """Release hardware transports safely."""

    @abstractmethod
    def read_sensors(self) -> SensorReading:
        """Read current 14D servo/yaw angles and 6-axis IMU gyro + gravity."""

    @abstractmethod
    def write_targets(self, servo_rad: np.ndarray, yaw_rad: np.ndarray) -> None:
        """Command 10 tendon servo targets (rad) and 4 yaw servo targets (rad)."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately put all 14 actuators into safe damped / neutral / torque-off state."""

    def __enter__(self) -> HardwareBridge:
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@dataclass
class MockHardwareConfig:
    """Configuration for deterministic first-order HIL mock robot plant."""

    dt_s: float = 0.02
    servo_tau_s: float = 0.06
    yaw_tau_s: float = 0.06
    servo_speed_limit_rad_s: float = 8.2
    yaw_speed_limit_rad_s: float = 8.2
    servo_min_rad: float = 0.0
    servo_max_rad: float = math.pi
    servo_neutral_rad: float = 0.5 * math.pi
    yaw_hard_limit_rad: float = math.radians(34.0)
    latency_ticks: int = 1
    angle_noise_std: float = 0.002
    gyro_noise_std: float = 0.01
    gravity_noise_std: float = 0.005
    seed: int = 42

    @classmethod
    def from_hardware(
        cls,
        hw: HardwareConfig,
        dt_s: float = 0.02,
        latency_ticks: int = 1,
        noise: bool = True,
        seed: int = 42,
    ) -> MockHardwareConfig:
        return cls(
            dt_s=float(dt_s),
            servo_tau_s=float(hw.servo_filter_tau_s),
            yaw_tau_s=float(hw.yaw_filter_tau_s),
            servo_speed_limit_rad_s=float(hw.servo_speed_limit_rad_s),
            yaw_speed_limit_rad_s=float(hw.yaw_speed_limit_rad_s),
            servo_min_rad=float(hw.servo_min_rad),
            servo_max_rad=float(hw.servo_max_rad),
            servo_neutral_rad=float(hw.servo_neutral_rad),
            yaw_hard_limit_rad=float(hw.yaw_hard_limit_rad),
            latency_ticks=int(max(0, latency_ticks)),
            angle_noise_std=0.002 if noise else 0.0,
            gyro_noise_std=0.01 if noise else 0.0,
            gravity_noise_std=0.005 if noise else 0.0,
            seed=int(seed),
        )


class MockHardwareBridge(HardwareBridge):
    """First-order servo lag + configurable bus latency/noise HIL mock bridge."""

    def __init__(self, config: MockHardwareConfig | None = None):
        self.cfg = config or MockHardwareConfig()
        self._rng = np.random.default_rng(self.cfg.seed)
        self._servo_pos = np.full(10, self.cfg.servo_neutral_rad, dtype=np.float64)
        self._yaw_pos = np.zeros(4, dtype=np.float64)
        self._prev_yaw_pos = np.zeros(4, dtype=np.float64)
        self._servo_cmd = self._servo_pos.copy()
        self._yaw_cmd = self._yaw_pos.copy()
        self._cmd_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._t_s = 0.0
        self._tick_count = 0
        self.estop_called = False
        self.estop_count = 0

        # Fault-injection overrides for safety watchdog HIL verification
        self._injected_tilt_rad = 0.0
        self._injected_bus_timeout = False
        self._injected_yaw_override: tuple[int, float] | None = None

        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._servo_pos = np.full(10, self.cfg.servo_neutral_rad, dtype=np.float64)
        self._yaw_pos = np.zeros(4, dtype=np.float64)
        self._prev_yaw_pos = np.zeros(4, dtype=np.float64)
        self._servo_cmd = self._servo_pos.copy()
        self._yaw_cmd = self._yaw_pos.copy()
        self._cmd_queue.clear()
        for _ in range(self.cfg.latency_ticks):
            self._cmd_queue.append((self._servo_pos.copy(), self._yaw_pos.copy()))
        self._t_s = 0.0
        self._tick_count = 0
        self.estop_called = False
        self.estop_count = 0
        self.clear_faults()

    def inject_tilt(self, tilt_deg: float) -> None:
        """Inject a simulated body roll tilt (deg) into IMU projected gravity."""
        self._injected_tilt_rad = math.radians(float(tilt_deg))

    def inject_bus_timeout(self, active: bool = True) -> None:
        """Force ``read_sensors()`` to return stale / bus_ok=False packets."""
        self._injected_bus_timeout = bool(active)

    def inject_joint_limit(self, yaw_index: int, angle_rad: float) -> None:
        """Force a single measured yaw joint angle to test hard-limit E-stop."""
        self._injected_yaw_override = (int(yaw_index), float(angle_rad))

    def clear_faults(self) -> None:
        self._injected_tilt_rad = 0.0
        self._injected_bus_timeout = False
        self._injected_yaw_override = None

    def _step_plant(self, target_servo: np.ndarray, target_yaw: np.ndarray, dt: float) -> None:
        self._prev_yaw_pos = self._yaw_pos.copy()
        s_alpha = 1.0 - math.exp(-dt / max(self.cfg.servo_tau_s, 1e-4))
        y_alpha = 1.0 - math.exp(-dt / max(self.cfg.yaw_tau_s, 1e-4))
        s_max_step = self.cfg.servo_speed_limit_rad_s * dt
        y_max_step = self.cfg.yaw_speed_limit_rad_s * dt

        ds = np.clip(s_alpha * (target_servo - self._servo_pos), -s_max_step, s_max_step)
        dy = np.clip(y_alpha * (target_yaw - self._yaw_pos), -y_max_step, y_max_step)
        self._servo_pos = np.clip(self._servo_pos + ds, self.cfg.servo_min_rad, self.cfg.servo_max_rad)
        self._yaw_pos = np.clip(self._yaw_pos + dy, -self.cfg.yaw_hard_limit_rad * 1.2, self.cfg.yaw_hard_limit_rad * 1.2)
        self._t_s += dt
        self._tick_count += 1

    def write_targets(self, servo_rad: np.ndarray, yaw_rad: np.ndarray) -> None:
        s_in = np.asarray(servo_rad, dtype=np.float64).reshape(10).copy()
        y_in = np.asarray(yaw_rad, dtype=np.float64).reshape(4).copy()
        self._servo_cmd = s_in
        self._yaw_cmd = y_in
        if self.cfg.latency_ticks > 0:
            self._cmd_queue.append((s_in, y_in))
            eff_servo, eff_yaw = self._cmd_queue.popleft()
        else:
            eff_servo, eff_yaw = s_in, y_in
        if self.estop_called:
            eff_servo = self._servo_pos.copy()
            eff_yaw = self._yaw_pos.copy()
        self._step_plant(eff_servo, eff_yaw, self.cfg.dt_s)

    def read_sensors(self) -> SensorReading:
        dt = max(self.cfg.dt_s, 1e-4)
        yaw_vel = (self._yaw_pos - self._prev_yaw_pos) / dt
        # Physically plausible plate-4 IMU gyro from center yaw joint motion
        wz = 0.25 * float(yaw_vel[1] + yaw_vel[2])
        wx = 0.02 * math.sin(2.0 * math.pi * 0.8 * self._t_s)
        wy = 0.02 * math.cos(2.0 * math.pi * 0.8 * self._t_s)
        gyro = np.array([wx, wy, wz], dtype=np.float64)

        tilt = self._injected_tilt_rad
        proj_g = np.array([0.0, -math.sin(tilt), -math.cos(tilt)], dtype=np.float64)

        servo_meas = self._servo_pos.copy()
        yaw_meas = self._yaw_pos.copy()
        if self._injected_yaw_override is not None:
            idx, val = self._injected_yaw_override
            yaw_meas[idx] = val

        if self.cfg.angle_noise_std > 0.0:
            servo_meas = servo_meas + self._rng.normal(0.0, self.cfg.angle_noise_std, size=10)
            yaw_meas = yaw_meas + self._rng.normal(0.0, self.cfg.angle_noise_std, size=4)
        if self.cfg.gyro_noise_std > 0.0:
            gyro = gyro + self._rng.normal(0.0, self.cfg.gyro_noise_std, size=3)
        if self.cfg.gravity_noise_std > 0.0:
            proj_g = proj_g + self._rng.normal(0.0, self.cfg.gravity_noise_std, size=3)
            norm = float(np.linalg.norm(proj_g))
            if norm > 1e-6:
                proj_g = proj_g / norm

        return SensorReading(
            servo_rad=servo_meas,
            yaw_rad=yaw_meas,
            gyro_rad_s=gyro,
            proj_g=proj_g,
            timestamp_s=self._t_s,
            bus_ok=not self._injected_bus_timeout,
            servo_temps_c=np.full(14, 34.0, dtype=np.float32),
            servo_voltage_v=np.full(14, 7.4, dtype=np.float32),
            servo_current_ma=np.full(14, 240.0, dtype=np.float32),
        )

    def emergency_stop(self) -> None:
        self.estop_called = True
        self.estop_count += 1
        self._t_s += self.cfg.dt_s

    def clear_estop(self) -> None:
        self.estop_called = False


# ---------------------------------------------------------------------------
# FashionStar 26KG Serial Bus Servo (- + S) + IMU UART Protocol Adapter
# ---------------------------------------------------------------------------

def encode_fs_packet(cmd_id: int, payload: bytes = b'', header: bytes = FS_REQ_HEADER) -> bytes:
    """Encode a FashionStar UART serial bus packet with 8-bit sum checksum."""
    if not (0 <= cmd_id <= 0xFF):
        raise ValueError(f'cmd_id out of byte range: {cmd_id}')
    if len(payload) > 0xFF:
        raise ValueError(f'payload exceeds 255 bytes: {len(payload)}')
    body = header + bytes((cmd_id, len(payload))) + payload
    checksum = sum(body) & 0xFF
    return body + bytes((checksum,))


def decode_fs_packet(buf: bytes, expected_header: bytes = FS_RESP_HEADER) -> tuple[int, bytes]:
    """Decode and validate a FashionStar UART packet; returns ``(cmd_id, payload)``."""
    if len(buf) < 5:
        raise ValueError(f'Packet too short ({len(buf)} bytes)')
    if buf[:2] != expected_header:
        raise ValueError(f'Unexpected header {buf[:2].hex()!r} (expected {expected_header.hex()!r})')
    cmd_id = buf[2]
    data_len = buf[3]
    expected_len = 5 + data_len
    if len(buf) < expected_len:
        raise ValueError(f'Truncated packet: need {expected_len} bytes, got {len(buf)}')
    frame = buf[:expected_len]
    checksum = sum(frame[:-1]) & 0xFF
    if checksum != frame[-1]:
        raise ValueError(f'Checksum mismatch: computed 0x{checksum:02X}, got 0x{frame[-1]:02X}')
    return cmd_id, frame[4:-1]


def parse_imu_line(line: str | bytes) -> tuple[np.ndarray, np.ndarray]:
    """Parse ASCII CSV IMU line ``wx,wy,wz,gx,gy,gz`` into ``(gyro_rad_s, proj_g)``."""
    text = line.decode('ascii', errors='strict') if isinstance(line, (bytes, bytearray)) else str(line)
    parts = [p.strip() for p in text.strip().split(',') if p.strip()]
    if len(parts) != 6:
        raise ValueError(f'Expected 6 comma-separated IMU floats, got {len(parts)}: {text!r}')
    vals = np.array([float(p) for p in parts], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError('Non-finite IMU value in ASCII frame')
    gyro = vals[:3]
    proj_g = vals[3:6]
    g_norm = float(np.linalg.norm(proj_g))
    if g_norm > 1e-6:
        proj_g = proj_g / g_norm
    return gyro, proj_g


def parse_imu_binary_frame(frame: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Parse 28-byte binary IMU packet: ``0xAA 0x55`` + 6x float32 LE + uint16 sum checksum."""
    if len(frame) < 28 or frame[0] != 0xAA or frame[1] != 0x55:
        raise ValueError('Invalid binary IMU frame header/length')
    payload = frame[2:26]
    expected_chk = sum(frame[:26]) & 0xFFFF
    got_chk = struct.unpack('<H', frame[26:28])[0]
    if expected_chk != got_chk:
        raise ValueError(f'Binary IMU checksum mismatch: {expected_chk} != {got_chk}')
    vals = np.array(struct.unpack('<6f', payload), dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError('Non-finite IMU value in binary frame')
    gyro = vals[:3]
    proj_g = vals[3:6]
    g_norm = float(np.linalg.norm(proj_g))
    if g_norm > 1e-6:
        proj_g = proj_g / g_norm
    return gyro, proj_g


# Derated actuator defaults matching assets/cad/meshes/integrated_head_v2/parameters.json
# (0.5 N*m * 2.0 rad/s = 1.0 W mechanical; 2000 mW conservative electrical cap).
V2_DERATED_TENDON_TORQUE_NM = 0.5
V2_DERATED_TENDON_SPEED_RAD_S = 2.0
V2_DERATED_YAW_TORQUE_NM = 0.5
V2_DERATED_POWER_LIMIT_MW = 2000


def _is_validated_hw_profile(profile: dict[str, Any] | None) -> bool:
    return (
        isinstance(profile, dict)
        and profile.get('validated') is True
        and bool(str(profile.get('profile_name', '')).strip())
        and bool(str(profile.get('validation_ref', '')).strip())
    )


@dataclass
class FashionStarConfig:
    """Serial bus + calibration configuration for 14 (v1) or 17 (PA12 v2) FashionStar servos & IMU."""

    servo_port: str | None = None
    servo_baudrate: int = 115200
    imu_port: str | None = None
    imu_baudrate: int = 115200
    timeout_s: float = 0.008
    servo_ids: tuple[int, ...] = tuple(range(14))  # 14 (10+4) or 17 (12+5)
    zero_offsets_rad: tuple[float, ...] = ()
    directions: tuple[float, ...] = ()
    move_interval_ms: int = 20
    power_limit_mw: int = V2_DERATED_POWER_LIMIT_MW  # 0 (full rated power) requires validated_hw_profile
    damping_estop_mw: int = 600
    max_torque_nm: float = V2_DERATED_TENDON_TORQUE_NM
    max_speed_rad_s: float = V2_DERATED_TENDON_SPEED_RAD_S
    yaw_max_torque_nm: float = V2_DERATED_YAW_TORQUE_NM
    validated_hw_profile: dict[str, Any] | None = None
    servo_neutral_rad: float = 0.5 * math.pi
    dry_run: bool = False
    allow_dry_run_fallback: bool = True
    strict_hardware: bool = False
    require_imu: bool = False
    control_hz: float | None = None

    def __post_init__(self) -> None:
        n_s = len(self.servo_ids)
        if n_s not in (14, 17):
            raise ValueError(f'FashionStarConfig requires 14 (10+4) or 17 (12+5) servo_ids, got {n_s}')
        if len(self.zero_offsets_rad) == 0:
            self.zero_offsets_rad = (0.0,) * n_s
        if len(self.directions) == 0:
            self.directions = (1.0,) * n_s
        if len(self.zero_offsets_rad) != n_s or len(self.directions) != n_s:
            raise ValueError(f'zero_offsets_rad and directions must each have length {n_s}')
        if int(self.servo_baudrate) <= 0:
            raise ValueError(f'servo_baudrate must be positive, got {self.servo_baudrate}')
        has_validated_profile = _is_validated_hw_profile(self.validated_hw_profile)
        if self.validated_hw_profile is not None and not has_validated_profile:
            raise ValueError(
                'validated_hw_profile must set validated=True with non-empty profile_name and validation_ref'
            )
        pwr = int(self.power_limit_mw)
        if (pwr <= 0 or pwr > V2_DERATED_POWER_LIMIT_MW) and not has_validated_profile:
            raise ValueError(
                f'power_limit_mw={pwr} exceeds derated limit ({V2_DERATED_POWER_LIMIT_MW} mW) '
                'or requests full rated power (0); supply validated_hw_profile to override.'
            )
        if pwr < 0 or pwr > 65535:
            raise ValueError(f'power_limit_mw out of uint16 range: {pwr}')
        for name, val, cap in (
            ('max_torque_nm', float(self.max_torque_nm), V2_DERATED_TENDON_TORQUE_NM),
            ('max_speed_rad_s', float(self.max_speed_rad_s), V2_DERATED_TENDON_SPEED_RAD_S),
            ('yaw_max_torque_nm', float(self.yaw_max_torque_nm), V2_DERATED_YAW_TORQUE_NM),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f'{name} must be positive and finite, got {val!r}')
            if val > cap + 1e-12 and not has_validated_profile:
                raise ValueError(
                    f'{name}={val} exceeds derated asset limit ({cap}); supply validated_hw_profile to override.'
                )
        if self.strict_hardware:
            if self.dry_run:
                raise ValueError('strict_hardware=True forbids dry_run=True')
            self.allow_dry_run_fallback = False
        if self.control_hz is not None and (not math.isfinite(float(self.control_hz)) or float(self.control_hz) <= 0.0):
            raise ValueError(f'control_hz must be a positive finite number, got {self.control_hz!r}')

    @classmethod
    def pa12_v2_default(
        cls,
        *,
        servo_port: str | None = None,
        imu_port: str | None = None,
        **overrides: Any,
    ) -> FashionStarConfig:
        params: dict[str, Any] = dict(
            servo_port=servo_port,
            servo_baudrate=1_000_000,
            imu_port=imu_port,
            imu_baudrate=115200,
            servo_ids=tuple(range(17)),
            zero_offsets_rad=(0.0,) * 17,
            directions=(1.0,) * 17,
            require_imu=True,
            strict_hardware=True,
        )
        params.update(overrides)
        return cls(**params)


class FashionStarSerialBridge(HardwareBridge):
    """FashionStar 26KG UART serial bus adapter (``- + S``) + 6-axis IMU parser.

    Operates against real serial ports when ``pyserial`` and ports are available,
    or runs in safe dry-run mode (encoding/validating real wire packets without
    opening hardware ports) when ``dry_run=True`` or ``allow_dry_run_fallback=True``
    and no port / ``pyserial`` is present. When ``strict_hardware=True`` or
    ``allow_dry_run_fallback=False``, dry-run fallback is disabled and
    ``read_sensors()`` never reports ``bus_ok=True`` without an open serial bus.
    """

    def __init__(
        self,
        config: FashionStarConfig | None = None,
        *,
        strict_hardware: bool | None = None,
        control_hz: float | None = None,
    ):
        self.cfg = config or FashionStarConfig()
        self.strict_hardware: bool = (
            bool(self.cfg.strict_hardware) if strict_hardware is None else bool(strict_hardware)
        )
        if self.strict_hardware and self.cfg.dry_run:
            raise ValueError('strict_hardware=True forbids dry_run=True')
        self._allow_dry_run_fallback: bool = (
            False if self.strict_hardware else bool(self.cfg.allow_dry_run_fallback)
        )
        self._control_hz: float | None = (
            self.cfg.control_hz if control_hz is None else float(control_hz)
        )
        self._servo_ser: Any = None
        self._imu_ser: Any = None
        self.is_dry_run: bool = False if self.strict_hardware else bool(self.cfg.dry_run)
        self._connected: bool = False
        self._estop_active: bool = False

        self._zero_offsets = np.asarray(self.cfg.zero_offsets_rad, dtype=np.float64)
        self._directions = np.asarray(self.cfg.directions, dtype=np.float64)
        self._n_servos: int = len(self.cfg.servo_ids)
        self._n_ten: int = 12 if self._n_servos == 17 else 10
        self._n_yaw: int = 5 if self._n_servos == 17 else 4
        self._servo_rx_buf = bytearray()
        self._imu_rx_buf = bytearray()

        # Last known/echoed state & wire-frame inspection buffer
        self._echo_servo = np.full(self._n_ten, self.cfg.servo_neutral_rad, dtype=np.float64)
        self._echo_yaw = np.zeros(self._n_yaw, dtype=np.float64)
        self._last_cmd_servo = self._echo_servo.copy()
        self._last_cmd_yaw = self._echo_yaw.copy()
        self._last_gyro = np.zeros(3, dtype=np.float64)
        self._last_proj_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.last_tx_frames: list[bytes] = []
        self._t0 = time.monotonic()

        if self._control_hz is not None and self.strict_hardware:
            self.validate_control_rate(self._control_hz)

    @property
    def _dry_run(self) -> bool:
        return self.is_dry_run

    def _has_open_serial(self) -> bool:
        return (
            (not self.is_dry_run)
            and (self._servo_ser is not None)
            and bool(getattr(self._servo_ser, 'is_open', True))
        )

    def estimate_serial_cycle_ms(
        self,
        n_servos: int | None = None,
        baudrate: int | None = None,
        *,
        n_buses: int = 1,
    ) -> float:
        """Estimate minimum half-duplex UART wire time (ms) for one write+query cycle."""
        return estimate_serial_cycle_ms(
            n_servos=len(self.cfg.servo_ids) if n_servos is None else int(n_servos),
            baudrate=int(self.cfg.servo_baudrate) if baudrate is None else int(baudrate),
            n_buses=n_buses,
        )

    def validate_control_rate(
        self,
        control_hz: float,
        *,
        n_buses: int = 1,
    ) -> tuple[bool, float, float, str]:
        """Check UART wire-time feasibility for ``control_hz``; raises in ``strict_hardware`` mode."""
        return validate_serial_control_rate(
            control_hz=control_hz,
            n_servos=len(self.cfg.servo_ids),
            baudrate=int(self.cfg.servo_baudrate),
            n_buses=n_buses,
            strict=self.strict_hardware,
        )

    def connect(self) -> None:
        if self._connected:
            return
        if self._control_hz is not None and self.strict_hardware:
            self.validate_control_rate(self._control_hz)
        if self.strict_hardware and self.cfg.dry_run:
            raise RuntimeError('FashionStarSerialBridge forbids dry_run when strict_hardware=True.')
        if self.cfg.dry_run and not self.strict_hardware:
            self.is_dry_run = True
            self._connected = True
            return
        if _pyserial is None or not self.cfg.servo_port:
            if self._allow_dry_run_fallback and not self.strict_hardware:
                self.is_dry_run = True
                self._connected = True
                return
            self.is_dry_run = False
            self._connected = False
            raise RuntimeError(
                'FashionStarSerialBridge requires pyserial and a valid servo_port '
                '(strict_hardware=True / allow_dry_run_fallback=False forbids dry-run fallback).'
            )
        try:
            self._servo_ser = _pyserial.Serial(
                self.cfg.servo_port,
                baudrate=self.cfg.servo_baudrate,
                timeout=self.cfg.timeout_s,
            )
            if self.cfg.imu_port:
                self._imu_ser = _pyserial.Serial(
                    self.cfg.imu_port,
                    baudrate=self.cfg.imu_baudrate,
                    timeout=self.cfg.timeout_s,
                )
            elif self.cfg.require_imu:
                raise RuntimeError('imu_port is required when FashionStarConfig.require_imu=True')
            self._servo_rx_buf.clear()
            self._imu_rx_buf.clear()
            self.is_dry_run = False
            self._connected = True
        except Exception as exc:
            self.close()
            if self._allow_dry_run_fallback and not self.strict_hardware:
                self.is_dry_run = True
                self._connected = True
                return
            self.is_dry_run = False
            raise RuntimeError(f'Failed to open serial bus ({self.cfg.servo_port}): {exc}') from exc

    def close(self) -> None:
        for attr in ('_servo_ser', '_imu_ser'):
            ser = getattr(self, attr, None)
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._connected = False

    def rad_to_raw_0p1deg(self, joint_index: int, angle_rad: float) -> int:
        deg = math.degrees((float(angle_rad) - float(self._zero_offsets[joint_index])) * float(self._directions[joint_index]))
        raw = int(round(deg * 10.0))
        return max(-32768, min(32767, raw))

    def raw_0p1deg_to_rad(self, joint_index: int, raw_0p1deg: int) -> float:
        deg = float(raw_0p1deg) * 0.1
        return math.radians(deg) * float(self._directions[joint_index]) + float(self._zero_offsets[joint_index])

    def build_set_angle_packet(self, joint_index: int, angle_rad: float, interval_ms: int | None = None) -> bytes:
        sid = int(self.cfg.servo_ids[joint_index])
        raw_ang = self.rad_to_raw_0p1deg(joint_index, angle_rad)
        dt_ms = max(0, min(65535, int(self.cfg.move_interval_ms if interval_ms is None else interval_ms)))
        pwr = int(self.cfg.power_limit_mw)
        if not _is_validated_hw_profile(self.cfg.validated_hw_profile):
            if pwr <= 0 or pwr > V2_DERATED_POWER_LIMIT_MW:
                raise ValueError(
                    f'Refusing power_limit_mw={pwr} without validated_hw_profile '
                    f'(derated cap {V2_DERATED_POWER_LIMIT_MW} mW).'
                )
        pwr = max(0, min(65535, pwr))
        payload = struct.pack('<BhHH', sid, raw_ang, dt_ms, pwr)
        return encode_fs_packet(FS_CMD_SET_ANGLE, payload)

    def build_query_angle_packet(self, joint_index: int) -> bytes:
        sid = int(self.cfg.servo_ids[joint_index])
        return encode_fs_packet(FS_CMD_QUERY_ANGLE, struct.pack('<B', sid))

    def build_damping_packet(self, joint_index: int, power_mw: int | None = None) -> bytes:
        sid = int(self.cfg.servo_ids[joint_index])
        pwr = max(0, min(65535, int(self.cfg.damping_estop_mw if power_mw is None else power_mw)))
        return encode_fs_packet(FS_CMD_SET_DAMPING, struct.pack('<BH', sid, pwr))

    def build_query_monitor_packet(self, joint_index: int) -> bytes:
        sid = int(self.cfg.servo_ids[joint_index])
        return encode_fs_packet(FS_CMD_QUERY_MONITOR, struct.pack('<B', sid))

    @property
    def estop_active(self) -> bool:
        return self._estop_active

    def clear_estop(self) -> None:
        """Explicitly release latched hardware E-stop before resuming angle commands."""
        self._estop_active = False
        self._last_cmd_servo = self._echo_servo.copy()
        self._last_cmd_yaw = self._echo_yaw.copy()

    def write_targets(self, servo_rad: np.ndarray, yaw_rad: np.ndarray) -> None:
        if not self._connected:
            self.connect()
        if self._estop_active:
            # Never override hardware damping E-stop with full-power angle commands
            self.last_tx_frames = []
            return
        s_in = np.asarray(servo_rad, dtype=np.float64).reshape(self._n_ten)
        y_in = np.asarray(yaw_rad, dtype=np.float64).reshape(self._n_yaw)
        if not (np.all(np.isfinite(s_in)) and np.all(np.isfinite(y_in))):
            self.last_tx_frames = []
            raise ValueError('Refusing to transmit non-finite servo/yaw target(s)')
        eff_speed = (
            float(self.cfg.max_speed_rad_s)
            if _is_validated_hw_profile(self.cfg.validated_hw_profile)
            else min(float(self.cfg.max_speed_rad_s), V2_DERATED_TENDON_SPEED_RAD_S)
        )
        max_step = max(eff_speed, 1e-3) * max(int(self.cfg.move_interval_ms), 1) * 1e-3
        s_cmd = self._last_cmd_servo + np.clip(s_in - self._last_cmd_servo, -max_step, max_step)
        y_cmd = self._last_cmd_yaw + np.clip(y_in - self._last_cmd_yaw, -max_step, max_step)
        targets = np.concatenate((s_cmd, y_cmd))
        frames = [self.build_set_angle_packet(i, float(targets[i])) for i in range(self._n_servos)]
        self.last_tx_frames = frames
        if not self._has_open_serial():
            if self.strict_hardware or not self._allow_dry_run_fallback:
                raise RuntimeError(
                    'Cannot write targets without an open serial connection '
                    '(strict_hardware=True / allow_dry_run_fallback=False).'
                )
            self._last_cmd_servo = s_cmd.copy()
            self._last_cmd_yaw = y_cmd.copy()
            # First-order echo tracking in dry-run so closed-loop HIL behaves smoothly
            self._echo_servo = self._echo_servo + 0.35 * (s_cmd - self._echo_servo)
            self._echo_yaw = self._echo_yaw + 0.35 * (y_cmd - self._echo_yaw)
            return
        self._last_cmd_servo = s_cmd.copy()
        self._last_cmd_yaw = y_cmd.copy()
        self._servo_ser.write(b''.join(frames))

    def _read_servo_response_packet(self) -> tuple[int, bytes] | None:
        """Read and resynchronize one response frame (`0x05 0x1C`), skipping half-duplex TX echoes."""
        buf = self._servo_rx_buf
        # Read expected 8B response directly on clean links/mocks first
        if len(buf) < 8:
            chunk = self._servo_ser.read(8 - len(buf))
            if chunk:
                buf.extend(chunk)
        for _ in range(6):
            idx = buf.find(FS_RESP_HEADER)
            if idx < 0:
                # Preserve potential trailing 0x05 byte in case header straddles reads
                if len(buf) > 1 and buf[-1] == FS_RESP_HEADER[0]:
                    del buf[:-1]
                else:
                    buf.clear()
                more = self._servo_ser.read(8)
                if not more:
                    return None
                buf.extend(more)
                continue
            if idx > 0:
                del buf[:idx]
            if len(buf) < 5:
                more = self._servo_ser.read(5 - len(buf))
                if not more:
                    return None
                buf.extend(more)
            data_len = buf[3]
            need_len = 5 + data_len
            if len(buf) < need_len:
                more = self._servo_ser.read(need_len - len(buf))
                if not more:
                    return None
                buf.extend(more)
            frame = bytes(buf[:need_len])
            try:
                cmd_id, payload = decode_fs_packet(frame)
                del buf[:need_len]
                return cmd_id, payload
            except ValueError:
                # Advance past false sync bytes and keep scanning
                del buf[:2]
        return None

    def _read_imu_hw(self) -> tuple[np.ndarray, np.ndarray, bool]:
        if self._imu_ser is None:
            if self.cfg.require_imu or self.cfg.imu_port is not None:
                return self._last_gyro.copy(), self._last_proj_g.copy(), False
            return self._last_gyro.copy(), self._last_proj_g.copy(), True
        n_wait = int(getattr(self._imu_ser, 'in_waiting', 0) or 0)
        if n_wait > 0:
            raw = self._imu_ser.read(min(n_wait, 512))
        else:
            raw = self._imu_ser.read(28) if hasattr(self._imu_ser, 'read') else b''
            if not raw and hasattr(self._imu_ser, 'readline'):
                raw = self._imu_ser.readline()
        if not raw:
            return self._last_gyro.copy(), self._last_proj_g.copy(), False
        self._imu_rx_buf.extend(raw)
        if len(self._imu_rx_buf) > 1024:
            del self._imu_rx_buf[:-256]

        # Binary frame scan (`0xAA 0x55` + 24B + 2B sum = 28B)
        sync_pos = self._imu_rx_buf.find(b'\xAA\x55')
        if sync_pos >= 0:
            last_good: tuple[np.ndarray, np.ndarray] | None = None
            pos = sync_pos
            consumed_to = 0
            while pos >= 0 and pos + 28 <= len(self._imu_rx_buf):
                cand = bytes(self._imu_rx_buf[pos : pos + 28])
                try:
                    last_good = parse_imu_binary_frame(cand)
                    consumed_to = pos + 28
                    pos = self._imu_rx_buf.find(b'\xAA\x55', consumed_to)
                except ValueError:
                    pos = self._imu_rx_buf.find(b'\xAA\x55', pos + 2)
            if consumed_to > 0:
                del self._imu_rx_buf[:consumed_to]
            if last_good is not None:
                self._last_gyro, self._last_proj_g = last_good
                return self._last_gyro.copy(), self._last_proj_g.copy(), True
            return self._last_gyro.copy(), self._last_proj_g.copy(), False

        # ASCII fallback line parse
        try:
            if b'\n' in self._imu_rx_buf:
                lines = bytes(self._imu_rx_buf).splitlines(keepends=True)
                complete = [ln for ln in lines if ln.endswith(b'\n')]
                rem = b'' if lines[-1].endswith(b'\n') else lines[-1]
                self._imu_rx_buf[:] = rem
                raw_line = complete[-1] if complete else bytes(raw)
            else:
                raw_line = bytes(self._imu_rx_buf)
                self._imu_rx_buf.clear()
            gyro, proj_g = parse_imu_line(raw_line)
            self._last_gyro = gyro
            self._last_proj_g = proj_g
            return gyro, proj_g, True
        except ValueError:
            self._imu_rx_buf.clear()
            return self._last_gyro.copy(), self._last_proj_g.copy(), False

    def query_servo_monitor(self, joint_index: int) -> dict[str, float] | None:
        """Query servo telemetry (voltage/temp/current) if connected to hardware."""
        if not self._has_open_serial():
            return None
        pkt = self.build_query_monitor_packet(joint_index)
        self._servo_ser.write(pkt)
        parsed = self._read_servo_response_packet()
        if parsed is None:
            return None
        cmd_id, payload = parsed
        if cmd_id != FS_CMD_QUERY_MONITOR or len(payload) < 5:
            return None
        sid = payload[0]
        if sid != int(self.cfg.servo_ids[joint_index]):
            return None
        mv = int.from_bytes(payload[1:3], 'little', signed=False)
        cur_ma = int.from_bytes(payload[3:5], 'little', signed=True)
        temp_c = float(payload[5]) if len(payload) > 5 else 0.0
        return {'servo_id': float(sid), 'voltage_v': mv * 1e-3, 'current_ma': float(cur_ma), 'temp_c': temp_c}

    def calibrate_zero_offsets(self, n_samples: int = 10) -> np.ndarray:
        """Average ``n_samples`` live readings relative to neutral/zero and store as ``zero_offsets_rad``."""
        samples: list[np.ndarray] = []
        target_zero = np.concatenate((
            np.full(self._n_ten, self.cfg.servo_neutral_rad, dtype=np.float64),
            np.zeros(self._n_yaw, dtype=np.float64),
        ))
        self._zero_offsets.fill(0.0)
        for _ in range(max(1, int(n_samples))):
            r = self.read_sensors()
            samples.append(r.angles_rad)
        mean_raw = np.mean(samples, axis=0)
        self._zero_offsets = target_zero - mean_raw
        return self._zero_offsets.copy()

    def read_sensors(self) -> SensorReading:
        if not self._connected:
            self.connect()
        now = time.monotonic() - self._t0
        if not self._has_open_serial():
            dry_bus_ok = (
                self.is_dry_run
                and (not self.strict_hardware)
                and self._allow_dry_run_fallback
            )
            return SensorReading(
                servo_rad=self._echo_servo.copy(),
                yaw_rad=self._echo_yaw.copy(),
                gyro_rad_s=self._last_gyro.copy(),
                proj_g=self._last_proj_g.copy(),
                timestamp_s=now,
                bus_ok=dry_bus_ok,
            )

        angles = np.concatenate((self._echo_servo, self._echo_yaw))
        bus_ok = True
        for i in range(self._n_servos):
            in_wait = int(getattr(self._servo_ser, 'in_waiting', 0) or 0)
            if in_wait > 0:
                _ = self._servo_ser.read(in_wait)
                self._servo_rx_buf.clear()
            pkt = self.build_query_angle_packet(i)
            self._servo_ser.write(pkt)
            parsed = self._read_servo_response_packet()
            if parsed is None:
                bus_ok = False
                continue
            cmd_id, payload = parsed
            if cmd_id != FS_CMD_QUERY_ANGLE or len(payload) < 3:
                bus_ok = False
                continue
            sid, raw_ang = struct.unpack('<Bh', payload[:3])
            if sid != int(self.cfg.servo_ids[i]):
                bus_ok = False
                continue
            angles[i] = self.raw_0p1deg_to_rad(i, raw_ang)

        self._echo_servo = angles[: self._n_ten].copy()
        self._echo_yaw = angles[self._n_ten : self._n_servos].copy()
        gyro, proj_g, imu_ok = self._read_imu_hw()
        return SensorReading(
            servo_rad=self._echo_servo.copy(),
            yaw_rad=self._echo_yaw.copy(),
            gyro_rad_s=gyro,
            proj_g=proj_g,
            timestamp_s=now,
            bus_ok=bool(bus_ok and imu_ok),
        )

    def emergency_stop(self) -> None:
        if not self._connected:
            self.connect()
        self._estop_active = True
        frames = [self.build_damping_packet(i) for i in range(self._n_servos)]
        self.last_tx_frames = frames
        if (not self.is_dry_run) and self._servo_ser is not None:
            self._servo_ser.write(b''.join(frames))


# ---------------------------------------------------------------------------
# Compressed .npz Real-Robot / HIL Telemetry Recorder
# ---------------------------------------------------------------------------

class TelemetryRecorder:
    """Records synchronized sensor, command, EstNet, latency, and safety logs to ``.npz``."""

    def __init__(self, metadata: dict[str, Any] | None = None):
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._n_servo: int | None = None
        self._n_yaw: int | None = None
        self._est_dim: int | None = None
        self._timestamps: list[float] = []
        self._servo_meas: list[np.ndarray] = []
        self._yaw_meas: list[np.ndarray] = []
        self._servo_cmd: list[np.ndarray] = []
        self._yaw_cmd: list[np.ndarray] = []
        self._gyro: list[np.ndarray] = []
        self._proj_g: list[np.ndarray] = []
        self._cmd: list[np.ndarray] = []
        self._action: list[np.ndarray] = []
        self._est_pred: list[np.ndarray] = []
        self._policy_lat_ms: list[float] = []
        self._tick_lat_ms: list[float] = []
        self._safety_flags: list[int] = []
        self._estop: list[bool] = []

    def __len__(self) -> int:
        return len(self._timestamps)

    def record(
        self,
        *,
        timestamp_s: float,
        sensor: SensorReading,
        servo_cmd_rad: np.ndarray,
        yaw_cmd_rad: np.ndarray,
        cmd: Sequence[float] | np.ndarray,
        action: Sequence[float] | np.ndarray,
        est_pred: Sequence[float] | np.ndarray | None = None,
        policy_latency_ms: float = 0.0,
        tick_latency_ms: float = 0.0,
        safety_flags: int = 0,
        estop: bool = False,
    ) -> None:
        s_meas = np.asarray(sensor.servo_rad, dtype=np.float32).reshape(-1).copy()
        y_meas = np.asarray(sensor.yaw_rad, dtype=np.float32).reshape(-1).copy()
        if self._n_servo is None:
            self._n_servo = int(s_meas.size)
            self._n_yaw = int(y_meas.size)
        self._timestamps.append(float(timestamp_s))
        self._servo_meas.append(s_meas)
        self._yaw_meas.append(y_meas)
        self._servo_cmd.append(np.asarray(servo_cmd_rad, dtype=np.float32).reshape(self._n_servo).copy())
        self._yaw_cmd.append(np.asarray(yaw_cmd_rad, dtype=np.float32).reshape(self._n_yaw or 4).copy())
        self._gyro.append(np.asarray(sensor.gyro_rad_s, dtype=np.float32).reshape(3).copy())
        self._proj_g.append(np.asarray(sensor.proj_g, dtype=np.float32).reshape(3).copy())
        self._cmd.append(np.asarray(cmd, dtype=np.float32).reshape(3).copy())
        self._action.append(np.asarray(action, dtype=np.float32).reshape(-1).copy())
        if est_pred is None:
            self._est_pred.append(np.full(self._est_dim or 7, np.nan, dtype=np.float32))
        else:
            est_arr = np.asarray(est_pred, dtype=np.float32).reshape(-1).copy()
            if self._est_dim is None:
                self._est_dim = int(est_arr.size)
            self._est_pred.append(est_arr)
        self._policy_lat_ms.append(float(policy_latency_ms))
        self._tick_lat_ms.append(float(tick_latency_ms))
        self._safety_flags.append(int(safety_flags))
        self._estop.append(bool(estop))

    def to_arrays(self) -> dict[str, np.ndarray]:
        n = len(self._timestamps)
        if n == 0:
            ns = self._n_servo or 10
            ny = self._n_yaw or 4
            ne = self._est_dim or 7
            return {
                'timestamps_s': np.zeros((0,), dtype=np.float64),
                'servo_meas_rad': np.zeros((0, ns), dtype=np.float32),
                'yaw_meas_rad': np.zeros((0, ny), dtype=np.float32),
                'servo_cmd_rad': np.zeros((0, ns), dtype=np.float32),
                'yaw_cmd_rad': np.zeros((0, ny), dtype=np.float32),
                'gyro_rad_s': np.zeros((0, 3), dtype=np.float32),
                'proj_g': np.zeros((0, 3), dtype=np.float32),
                'cmd': np.zeros((0, 3), dtype=np.float32),
                'action': np.zeros((0, ns + ny), dtype=np.float32),
                'est_pred': np.zeros((0, ne), dtype=np.float32),
                'policy_latency_ms': np.zeros((0,), dtype=np.float32),
                'tick_latency_ms': np.zeros((0,), dtype=np.float32),
                'safety_flags': np.zeros((0,), dtype=np.int32),
                'estop': np.zeros((0,), dtype=bool),
                'meta_json': np.array(json.dumps(self.metadata)),
            }
        return {
            'timestamps_s': np.asarray(self._timestamps, dtype=np.float64),
            'servo_meas_rad': np.stack(self._servo_meas, axis=0),
            'yaw_meas_rad': np.stack(self._yaw_meas, axis=0),
            'servo_cmd_rad': np.stack(self._servo_cmd, axis=0),
            'yaw_cmd_rad': np.stack(self._yaw_cmd, axis=0),
            'gyro_rad_s': np.stack(self._gyro, axis=0),
            'proj_g': np.stack(self._proj_g, axis=0),
            'cmd': np.stack(self._cmd, axis=0),
            'action': np.stack(self._action, axis=0),
            'est_pred': np.stack(self._est_pred, axis=0),
            'policy_latency_ms': np.asarray(self._policy_lat_ms, dtype=np.float32),
            'tick_latency_ms': np.asarray(self._tick_lat_ms, dtype=np.float32),
            'safety_flags': np.asarray(self._safety_flags, dtype=np.int32),
            'estop': np.asarray(self._estop, dtype=bool),
            'meta_json': np.array(json.dumps(self.metadata)),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **self.to_arrays())
        return out

    @classmethod
    def load(cls, path: str | Path) -> dict[str, Any]:
        with np.load(Path(path), allow_pickle=False) as data:
            result: dict[str, Any] = {k: data[k] for k in data.files}
        if 'meta_json' in result:
            result['meta'] = json.loads(str(result['meta_json'].item()))
        else:
            result['meta'] = {}
        return result
