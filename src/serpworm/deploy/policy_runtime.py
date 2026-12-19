"""Real-time SerpWorm policy deployment runtime, TorchScript export, and safety watchdog.

Runs trained v5 (``TemporalActorCritic``) and v6/v7 (``ProprioceptiveEstimatorActorCritic``,
both 51D pure-proprioceptive and 65D with software ``q_err = (q_target - q_meas) / scale``)
checkpoints or exported TorchScript ``.ts`` bundles at 10 Hz policy / 50 Hz servo tick with
exact bit-compatible sensor preprocessing, live EstNet telemetry, and hardware safety guards.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields as dc_fields
from enum import IntFlag
import json
import math
from pathlib import Path
import time
from typing import Any, Literal, Sequence

import numpy as np
import torch
from torch import nn

from serpworm.config import HardwareConfig
from serpworm.deploy.hardware_io import HardwareBridge, MockHardwareBridge, SensorReading, TelemetryRecorder
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic, TemporalActorCritic
from serpworm.rl.world_model import ProprioWorldModelActorCritic, build_autonomous_model_from_ckpt

__all__ = [
    'SafetyFault',
    'SafetyConfig',
    'SafetyStatus',
    'SafetyGuard',
    'LatencyTracker',
    'EstNetPrediction',
    'FlexWMRiskPrediction',
    'DeployMetadata',
    'PolicyStepResult',
    'ServoTickResult',
    'DeployableTemporalActor',
    'DeployableEstimatorActor',
    'DeployableFlexWMActor',
    'SerpWormPolicyRuntime',
    'export_checkpoint_to_torchscript',
    'load_checkpoint_model_and_meta',
]


class SafetyFault(IntFlag):
    """Bitmask of active real-robot safety watchdog conditions."""

    NONE = 0
    JOINT_LIMIT = 1 << 0
    TILT = 1 << 1
    BUS_TIMEOUT = 1 << 2
    NONFINITE = 1 << 3
    MANUAL_ESTOP = 1 << 4
    COMMAND_CLAMPED = 1 << 5


@dataclass
class SafetyConfig:
    """Real-robot watchdog thresholds and fallback behavior."""

    yaw_hard_limit_deg: float = 34.0
    servo_min_deg: float = 0.0
    servo_max_deg: float = 180.0
    servo_neutral_deg: float = 90.0
    min_upright_cos: float = 0.70  # upright has proj_g_z ≈ -1.0 -> upright_cos = -proj_g_z
    bus_timeout_s: float = 0.08
    hard_timeout_s: float = 0.25
    timeout_mode: Literal['hold_last_safe', 'soft_neutral_ramp'] = 'soft_neutral_ramp'
    neutral_ramp_rate_rad_s: float = 1.5
    estop_on_joint_limit: bool = True
    estop_on_tilt: bool = True
    estop_on_hard_timeout: bool = False
    risk_damping_enabled: bool = False
    risk_damping_threshold: float = 0.65
    risk_damping_min_scale: float = 0.45

    @classmethod
    def from_hardware(cls, hw: HardwareConfig, **overrides: Any) -> SafetyConfig:
        base = dict(
            yaw_hard_limit_deg=float(hw.yaw_hard_limit_deg),
            servo_min_deg=float(hw.servo_min_deg),
            servo_max_deg=float(hw.servo_max_deg),
            servo_neutral_deg=float(hw.servo_neutral_deg),
            min_upright_cos=float(hw.min_upright_cos),
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def for_pa12_v2(cls, **overrides: Any) -> SafetyConfig:
        base = dict(
            yaw_hard_limit_deg=35.0,
            servo_min_deg=26.0,
            servo_max_deg=154.0,
            servo_neutral_deg=90.0,
            min_upright_cos=0.35,
            estop_on_hard_timeout=True,
        )
        base.update(overrides)
        return cls(**base)

    @property
    def yaw_hard_limit_rad(self) -> float:
        return math.radians(self.yaw_hard_limit_deg)

    @property
    def servo_min_rad(self) -> float:
        return math.radians(self.servo_min_deg)

    @property
    def servo_max_rad(self) -> float:
        return math.radians(self.servo_max_deg)

    @property
    def servo_neutral_rad(self) -> float:
        return math.radians(self.servo_neutral_deg)


@dataclass
class SafetyStatus:
    """Per-tick safety watchdog assessment."""

    ok: bool
    estop_active: bool
    faults: SafetyFault
    reasons: tuple[str, ...]
    upright_cos: float
    max_abs_yaw_deg: float
    sensor_age_s: float
    mode: Literal['normal', 'hold_last_safe', 'soft_neutral_ramp']


class SafetyGuard:
    """Hard joint-limit clamp, tilt E-stop, and bus-timeout hold/neutral-ramp watchdog."""

    def __init__(self, config: SafetyConfig | None = None, *, n_servo: int = 10, n_yaw: int = 4):
        self.cfg = config or SafetyConfig()
        self.n_servo = int(n_servo)
        self.n_yaw = int(n_yaw)
        self.estop_latched: bool = False
        self.latched_faults: SafetyFault = SafetyFault.NONE
        self._last_valid_ts: float | None = None
        self._last_advance_now_s: float | None = None
        self._last_advance_mono: float | None = None
        self._stalled_dt_s: float = 0.0
        self._last_safe_servo = np.full(self.n_servo, self.cfg.servo_neutral_rad, dtype=np.float64)
        self._last_safe_yaw = np.zeros(self.n_yaw, dtype=np.float64)
        self._soft_start_s: float = 0.0
        self._soft_start_origin_ts: float | None = None
        self._soft_start_servo = np.full(self.n_servo, self.cfg.servo_neutral_rad, dtype=np.float64)
        self._soft_start_yaw = np.zeros(self.n_yaw, dtype=np.float64)

    def reset(
        self,
        servo_rad: np.ndarray | None = None,
        yaw_rad: np.ndarray | None = None,
        timestamp_s: float | None = None,
        soft_start_s: float = 0.0,
    ) -> None:
        # Preserve estop_latched and latched_faults across reset; require explicit clear_estop().
        self._last_valid_ts = (
            float(timestamp_s) if (timestamp_s is not None and math.isfinite(float(timestamp_s))) else None
        )
        self._last_advance_now_s = None
        self._last_advance_mono = time.monotonic() if self._last_valid_ts is not None else None
        self._stalled_dt_s = 0.0
        self._soft_start_s = max(0.0, float(soft_start_s))
        self._soft_start_origin_ts = self._last_valid_ts if self._soft_start_s > 0.0 else None
        if servo_rad is not None:
            s_arr = np.asarray(servo_rad, dtype=np.float64).reshape(self.n_servo)
            s_clean = np.where(np.isfinite(s_arr), s_arr, self.cfg.servo_neutral_rad)
            self._last_safe_servo = np.clip(
                s_clean,
                self.cfg.servo_min_rad,
                self.cfg.servo_max_rad,
            )
        else:
            self._last_safe_servo = np.full(self.n_servo, self.cfg.servo_neutral_rad, dtype=np.float64)
        if yaw_rad is not None:
            y_arr = np.asarray(yaw_rad, dtype=np.float64).reshape(self.n_yaw)
            y_clean = np.where(np.isfinite(y_arr), y_arr, 0.0)
            self._last_safe_yaw = np.clip(
                y_clean,
                -self.cfg.yaw_hard_limit_rad,
                self.cfg.yaw_hard_limit_rad,
            )
        else:
            self._last_safe_yaw = np.zeros(self.n_yaw, dtype=np.float64)
        self._soft_start_servo = self._last_safe_servo.copy()
        self._soft_start_yaw = self._last_safe_yaw.copy()

    def trigger_manual_estop(self) -> None:
        self.estop_latched = True
        self.latched_faults |= SafetyFault.MANUAL_ESTOP

    def clear_estop(self) -> None:
        self.estop_latched = False
        self.latched_faults = SafetyFault.NONE
        self._last_advance_now_s = None
        self._last_advance_mono = None
        self._stalled_dt_s = 0.0

    def _step_toward_neutral(self, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        max_step = max(self.cfg.neutral_ramp_rate_rad_s, 0.05) * max(dt_s, 1e-4)
        neutral_s = np.full(self.n_servo, self.cfg.servo_neutral_rad, dtype=np.float64)
        neutral_y = np.zeros(self.n_yaw, dtype=np.float64)
        s_next = self._last_safe_servo + np.clip(neutral_s - self._last_safe_servo, -max_step, max_step)
        y_next = self._last_safe_yaw + np.clip(neutral_y - self._last_safe_yaw, -max_step, max_step)
        s_next = np.clip(s_next, self.cfg.servo_min_rad, self.cfg.servo_max_rad)
        y_next = np.clip(y_next, -self.cfg.yaw_hard_limit_rad, self.cfg.yaw_hard_limit_rad)
        self._last_safe_servo = s_next
        self._last_safe_yaw = y_next
        return s_next.copy(), y_next.copy()

    def filter_targets(
        self,
        servo_target: np.ndarray,
        yaw_target: np.ndarray,
        sensor: SensorReading,
        *,
        dt_s: float = 0.02,
        now_s: float | None = None,
        proj_g_flu: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, SafetyStatus]:
        """Validate sensor health & clamp or override actuator targets safely."""
        s_req = np.asarray(servo_target, dtype=np.float64).reshape(self.n_servo)
        y_req = np.asarray(yaw_target, dtype=np.float64).reshape(self.n_yaw)
        faults = self.latched_faults
        reasons: list[str] = []

        # 1. Non-finite protection on sensors, timestamps, dt_s, and commands
        finite_sensor = (
            np.all(np.isfinite(sensor.servo_rad))
            and np.all(np.isfinite(sensor.yaw_rad))
            and np.all(np.isfinite(sensor.gyro_rad_s))
            and np.all(np.isfinite(sensor.proj_g))
            and math.isfinite(float(sensor.timestamp_s))
            and math.isfinite(float(dt_s))
            and (now_s is None or math.isfinite(float(now_s)))
        )
        finite_cmd = np.all(np.isfinite(s_req)) and np.all(np.isfinite(y_req))
        if not (finite_sensor and finite_cmd):
            faults |= SafetyFault.NONFINITE
            self.latched_faults |= SafetyFault.NONFINITE
            self.estop_latched = True
            reasons.append('nonfinite_values')

        # 2. Bus timeout check (independent monotonic receive clock; refresh only on strictly advancing timestamps)
        rx_now = time.monotonic()
        pos_dt = float(dt_s) if (math.isfinite(float(dt_s)) and float(dt_s) > 0.0) else 0.0
        mono_age = (rx_now - self._last_advance_mono) if self._last_advance_mono is not None else 0.0
        sensor_ts = float(sensor.timestamp_s) if math.isfinite(float(sensor.timestamp_s)) else 0.0
        if now_s is not None and math.isfinite(float(now_s)):
            cur_t = float(now_s)
            if sensor.bus_ok and finite_sensor:
                if cur_t + 1e-9 < sensor_ts:
                    self._stalled_dt_s += pos_dt
                    ref_t = self._last_valid_ts if self._last_valid_ts is not None else cur_t
                    sensor_age_s = max(self.cfg.bus_timeout_s + 1e-6, abs(cur_t - ref_t), mono_age, self._stalled_dt_s)
                elif self._last_valid_ts is not None and sensor_ts + 1e-9 < self._last_valid_ts:
                    self._stalled_dt_s += pos_dt
                    sensor_age_s = max(
                        self.cfg.bus_timeout_s + 1e-6,
                        abs(self._last_valid_ts - sensor_ts),
                        mono_age,
                        self._stalled_dt_s,
                    )
                else:
                    ts_age = max(0.0, cur_t - sensor_ts)
                    strictly_adv = (self._last_valid_ts is None) or (sensor_ts > self._last_valid_ts + 1e-9)
                    init_same_ts = (
                        (not strictly_adv)
                        and (self._last_advance_now_s is None)
                        and (self._last_valid_ts is not None)
                        and (abs(sensor_ts - self._last_valid_ts) <= 1e-9)
                    )
                    if (strictly_adv or init_same_ts) and ts_age <= self.cfg.bus_timeout_s:
                        self._last_valid_ts = sensor_ts
                        self._last_advance_now_s = cur_t
                        self._last_advance_mono = rx_now
                        self._stalled_dt_s = 0.0
                        sensor_age_s = ts_age
                    else:
                        self._stalled_dt_s += pos_dt
                        adv_now_age = (
                            max(0.0, cur_t - self._last_advance_now_s)
                            if self._last_advance_now_s is not None
                            else 0.0
                        )
                        sensor_age_s = max(ts_age, adv_now_age, mono_age, self._stalled_dt_s)
            else:
                self._stalled_dt_s += pos_dt
                ref_t = self._last_valid_ts if self._last_valid_ts is not None else cur_t
                adv_now_age = (
                    max(0.0, cur_t - self._last_advance_now_s)
                    if self._last_advance_now_s is not None
                    else 0.0
                )
                sensor_age_s = max(self.cfg.bus_timeout_s + 1e-6, cur_t - ref_t, adv_now_age, mono_age, self._stalled_dt_s)
        elif sensor.bus_ok and finite_sensor:
            cur_t = sensor_ts
            if self._last_valid_ts is None:
                self._last_valid_ts = cur_t
                self._last_advance_now_s = None
                self._last_advance_mono = rx_now
                self._stalled_dt_s = 0.0
                sensor_age_s = 0.0
            elif cur_t + 1e-9 < self._last_valid_ts:
                self._stalled_dt_s += pos_dt
                sensor_age_s = max(
                    self.cfg.bus_timeout_s + 1e-6,
                    abs(self._last_valid_ts - cur_t),
                    mono_age,
                    self._stalled_dt_s,
                )
            elif cur_t > self._last_valid_ts + 1e-9:
                sensor_age_s = max(0.0, cur_t - self._last_valid_ts)
                self._last_valid_ts = cur_t
                self._last_advance_now_s = None
                self._last_advance_mono = rx_now
                self._stalled_dt_s = 0.0
            else:
                # Frozen sensor timestamp without explicit clock: never refresh deadline.
                self._stalled_dt_s += pos_dt
                sensor_age_s = max(mono_age, self._stalled_dt_s)
        else:
            self._stalled_dt_s += pos_dt
            cur_t = sensor_ts
            ref_t = self._last_valid_ts if self._last_valid_ts is not None else cur_t
            sensor_age_s = max(self.cfg.bus_timeout_s + 1e-6, cur_t - ref_t, mono_age, self._stalled_dt_s)

        bus_timeout = (not sensor.bus_ok) or (sensor_age_s > self.cfg.bus_timeout_s)
        if bus_timeout:
            faults |= SafetyFault.BUS_TIMEOUT
            reasons.append(f'bus_timeout({sensor_age_s * 1e3:.1f}ms)')
            if self.cfg.estop_on_hard_timeout and sensor_age_s > self.cfg.hard_timeout_s:
                self.latched_faults |= SafetyFault.BUS_TIMEOUT
                self.estop_latched = True
                reasons.append('hard_timeout_estop')

        # 3. Tilt E-stop check (upright has proj_g_z ≈ -1.0 -> upright_cos = -proj_g_z)
        g_vec = sensor.proj_g if proj_g_flu is None else np.asarray(proj_g_flu, dtype=np.float64).reshape(3)
        upright_cos = float(-g_vec[2]) if np.isfinite(g_vec[2]) else -1.0
        if finite_sensor and self.cfg.estop_on_tilt and upright_cos < self.cfg.min_upright_cos:
            faults |= SafetyFault.TILT
            self.latched_faults |= SafetyFault.TILT
            self.estop_latched = True
            reasons.append(f'tilt_estop(cos={upright_cos:.3f}<{self.cfg.min_upright_cos:.2f})')

        # 4. Measured hard yaw-joint limit check
        max_abs_yaw_rad = float(np.max(np.abs(sensor.yaw_rad))) if finite_sensor else float('inf')
        max_abs_yaw_deg = math.degrees(max_abs_yaw_rad) if math.isfinite(max_abs_yaw_rad) else float('inf')
        if finite_sensor and self.cfg.estop_on_joint_limit and max_abs_yaw_rad > self.cfg.yaw_hard_limit_rad:
            faults |= SafetyFault.JOINT_LIMIT
            self.latched_faults |= SafetyFault.JOINT_LIMIT
            self.estop_latched = True
            reasons.append(f'yaw_hard_limit({max_abs_yaw_deg:.1f}deg>{self.cfg.yaw_hard_limit_deg:.1f}deg)')

        if SafetyFault.MANUAL_ESTOP in self.latched_faults:
            reasons.append('manual_estop')

        # 5. Select output target mode: E-stop -> soft neutral ramp; bus timeout -> hold or soft ramp; normal -> hard clamp
        if self.estop_latched:
            s_out, y_out = self._step_toward_neutral(dt_s)
            mode: Literal['normal', 'hold_last_safe', 'soft_neutral_ramp'] = 'soft_neutral_ramp'
        elif bus_timeout:
            if self.cfg.timeout_mode == 'hold_last_safe' and sensor_age_s <= self.cfg.hard_timeout_s:
                s_out = self._last_safe_servo.copy()
                y_out = self._last_safe_yaw.copy()
                mode = 'hold_last_safe'
            else:
                s_out, y_out = self._step_toward_neutral(dt_s)
                mode = 'soft_neutral_ramp'
        else:
            if self._soft_start_s > 1e-6 and finite_sensor:
                if self._soft_start_origin_ts is None:
                    self._soft_start_origin_ts = cur_t
                alpha = min(1.0, max(0.0, (cur_t - self._soft_start_origin_ts) / self._soft_start_s))
                s_req = self._soft_start_servo + alpha * (s_req - self._soft_start_servo)
                y_req = self._soft_start_yaw + alpha * (y_req - self._soft_start_yaw)
            s_out = np.clip(s_req, self.cfg.servo_min_rad, self.cfg.servo_max_rad)
            y_out = np.clip(y_req, -self.cfg.yaw_hard_limit_rad, self.cfg.yaw_hard_limit_rad)
            if np.max(np.abs(s_out - s_req)) > 1e-9 or np.max(np.abs(y_out - y_req)) > 1e-9:
                faults |= SafetyFault.COMMAND_CLAMPED
            self._last_safe_servo = s_out.copy()
            self._last_safe_yaw = y_out.copy()
            mode = 'normal'

        critical_faults = faults & ~SafetyFault.COMMAND_CLAMPED
        status = SafetyStatus(
            ok=(critical_faults == SafetyFault.NONE) and (not self.estop_latched),
            estop_active=bool(self.estop_latched),
            faults=faults,
            reasons=tuple(reasons),
            upright_cos=upright_cos,
            max_abs_yaw_deg=max_abs_yaw_deg,
            sensor_age_s=sensor_age_s,
            mode=mode,
        )
        return s_out, y_out, status

    def compute_risk_scale(self, risk_pred: FlexWMRiskPrediction | None) -> float:
        """O(1) deterministic risk-gated action-damping multiplier in ``[min_scale, 1.0]``."""
        if (not self.cfg.risk_damping_enabled) or risk_pred is None:
            return 1.0
        peak = max(float(risk_pred.wall_force_norm), float(risk_pred.clearance_risk))
        thresh = float(self.cfg.risk_damping_threshold)
        if peak <= thresh:
            return 1.0
        frac = min(1.0, (peak - thresh) / max(1.0 - thresh, 1e-6))
        min_s = min(1.0, max(0.05, float(self.cfg.risk_damping_min_scale)))
        return 1.0 - frac * (1.0 - min_s)


class LatencyTracker:
    """Lightweight rolling-window per-tick execution latency telemetry (ms)."""

    def __init__(self, budget_ms: float, max_samples: int = 10000):
        self.budget_ms = float(budget_ms)
        self._max_samples = max(1, int(max_samples))
        self._samples: list[float] = []
        self._write_idx: int = 0
        self._total_count: int = 0
        self._last_ms: float = 0.0
        self.overruns: int = 0

    def reset(self) -> None:
        self._samples.clear()
        self._write_idx = 0
        self._total_count = 0
        self._last_ms = 0.0
        self.overruns = 0

    def record(self, latency_ms: float) -> float:
        val = float(latency_ms)
        if len(self._samples) < self._max_samples:
            self._samples.append(val)
        else:
            self._samples[self._write_idx] = val
        self._write_idx = (self._write_idx + 1) % self._max_samples
        self._total_count += 1
        self._last_ms = val
        if val > self.budget_ms:
            self.overruns += 1
        return val

    def summary(self) -> dict[str, float]:
        if self._total_count == 0:
            return {
                'count': 0.0,
                'last_ms': 0.0,
                'mean_ms': 0.0,
                'p50_ms': 0.0,
                'p95_ms': 0.0,
                'p99_ms': 0.0,
                'max_ms': 0.0,
                'budget_ms': self.budget_ms,
                'overruns': 0.0,
            }
        arr = np.asarray(self._samples, dtype=np.float64)
        return {
            'count': float(self._total_count),
            'last_ms': float(self._last_ms),
            'mean_ms': float(arr.mean()),
            'p50_ms': float(np.percentile(arr, 50)),
            'p95_ms': float(np.percentile(arr, 95)),
            'p99_ms': float(np.percentile(arr, 99)),
            'max_ms': float(arr.max()),
            'budget_ms': self.budget_ms,
            'overruns': float(self.overruns),
        }


@dataclass(frozen=True)
class EstNetPrediction:
    """Live pure-proprioceptive EstNet prediction (v6/v7 checkpoints).

    Physical fields match ``AutonomousPhaseEnv._build_est_target`` denormalization:
      - ``vx`` (m/s), ``vy`` (m/s), ``wz`` (rad/s)
      - ``wall_conf`` in ``[0, 1]`` (pipe confinement intensity)
      - ``wall_side`` in ``[-1, 1]`` (signed lateral wall bias)
      - ``terrain_drag`` in ``[0, 1]`` (soft terrain rolling drag index)
      - ``slip`` in ``[0, 1]`` (normalized wheel slip intensity; ``slip_mm_s = slip * 80``)
    """

    vx: float
    vy: float
    wz: float
    wall_conf: float
    wall_side: float
    terrain_drag: float
    slip: float
    raw: tuple[float, ...]

    @classmethod
    def from_raw(cls, raw_vec: Sequence[float] | np.ndarray, vx_scale: float, wz_scale: float) -> EstNetPrediction:
        arr = np.asarray(raw_vec, dtype=np.float64).reshape(-1)
        if arr.size < 7:
            raise ValueError(f'Expected 7D EstNet prediction, got shape {arr.shape}')
        return cls(
            vx=float(arr[0] * vx_scale),
            vy=float(arr[1] * 0.04),
            wz=float(arr[2] * wz_scale),
            wall_conf=float(arr[3]),
            wall_side=float(arr[4]),
            terrain_drag=float(arr[5]),
            slip=float(arr[6]),
            raw=tuple(float(x) for x in arr),
        )

    @property
    def vx_mm_s(self) -> float:
        return self.vx * 1000.0

    @property
    def vy_mm_s(self) -> float:
        return self.vy * 1000.0

    @property
    def slip_mm_s(self) -> float:
        return self.slip * 80.0

    def to_dict(self) -> dict[str, Any]:
        return {
            'vx_m_s': self.vx,
            'vx_mm_s': self.vx_mm_s,
            'vy_m_s': self.vy,
            'vy_mm_s': self.vy_mm_s,
            'wz_rad_s': self.wz,
            'wall_conf': self.wall_conf,
            'wall_side': self.wall_side,
            'terrain_drag': self.terrain_drag,
            'slip': self.slip,
            'slip_mm_s': self.slip_mm_s,
            'raw': list(self.raw),
        }


@dataclass(frozen=True)
class FlexWMRiskPrediction:
    """Anticipatory 3D safety-risk summary predicted over ``K_plan`` steps by FlexWM."""

    wall_force_norm: float
    slip_norm: float
    clearance_risk: float
    raw: tuple[float, float, float]

    @classmethod
    def from_raw(cls, raw_vec: Sequence[float] | np.ndarray) -> FlexWMRiskPrediction:
        arr = np.asarray(raw_vec, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            raise ValueError(f'Expected 3D FlexWM risk prediction, got shape {arr.shape}')
        r0, r1, r2 = float(arr[0]), float(arr[1]), float(arr[2])
        return cls(
            wall_force_norm=r0,
            slip_norm=r1,
            clearance_risk=r2,
            raw=(r0, r1, r2),
        )

    @property
    def wall_force_n(self) -> float:
        return self.wall_force_norm * 4.0

    @property
    def slip_mm_s(self) -> float:
        return self.slip_norm * 80.0

    @property
    def max_risk(self) -> float:
        return max(self.wall_force_norm, self.slip_norm, self.clearance_risk)

    def to_dict(self) -> dict[str, Any]:
        return {
            'wall_force_norm': self.wall_force_norm,
            'wall_force_n': self.wall_force_n,
            'slip_norm': self.slip_norm,
            'slip_mm_s': self.slip_mm_s,
            'clearance_risk': self.clearance_risk,
            'max_risk': self.max_risk,
            'raw': list(self.raw),
        }


@dataclass
class DeployMetadata:
    """Self-contained deployment contract serialized alongside exported TorchScript ``.ts``."""

    schema: str = 'serpworm_deploy_v1'
    model_type: Literal['autonomous_est', 'autonomous_flexwm', 'unified_temporal'] = 'autonomous_est'
    source_schema: str = 'serpworm_autonomous_v6'
    frame_size: int = 65
    history_len: int = 16
    action_size: int = 14
    est_size: int = 7
    risk_size: int = 0
    include_q_err: bool = True
    include_path_obs: bool = False
    tendon_pairing: Literal['paired_5d', 'independent_10d', 'independent_12d'] = 'independent_10d'
    action_mode: Literal['delta', 'absolute'] = 'delta'
    delta_step_scale: float = 0.50
    mean_bound: float = 4.0
    policy_dt_s: float = 0.10
    sensor_dt_s: float = 0.02
    vx_max_mm_s: float = 175.0
    wz_max_rad_s: float = 0.26
    vx_scale_floor: float = 0.05  # 0.05 in AutonomousPhaseEnv, 0.04 in UnifiedSerpWormEnv
    dq_ema_alpha: float = 0.35
    frame_flip: tuple[float, float, float] = (-1.0, -1.0, 1.0)
    hardware: dict[str, Any] = field(
        default_factory=lambda: HardwareConfig.v5_realistic(tendon_pairing='independent_10d').to_dict()
    )
    wm_config: dict[str, Any] | None = None
    torchscript_file: str = 'policy_actor.ts'
    rollout: int = -1
    stage: int = 3
    source_checkpoint: str = ''

    def __post_init__(self) -> None:
        self.frame_flip = tuple(float(v) for v in self.frame_flip)  # type: ignore[assignment]
        if int(self.frame_size) in (55, 69):
            self.include_path_obs = True

    @property
    def cmd_dim(self) -> int:
        return 7 if self.include_path_obs else 3

    def build_hardware_config(self) -> HardwareConfig:
        valid_fields = {f.name for f in dc_fields(HardwareConfig)}
        filtered = {k: v for k, v in self.hardware.items() if k in valid_fields}
        if isinstance(filtered.get('plate_masses_kg'), list):
            filtered['plate_masses_kg'] = tuple(float(v) for v in filtered['plate_masses_kg'])
        return HardwareConfig(**filtered)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['frame_flip'] = list(self.frame_flip)
        return d

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')
        return out

    @classmethod
    def load(cls, path: str | Path) -> DeployMetadata:
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
        valid = {f.name for f in dc_fields(cls)}
        data = {k: v for k, v in raw.items() if k in valid}
        if 'frame_flip' in data:
            data['frame_flip'] = tuple(float(v) for v in data['frame_flip'])
        return cls(**data)


@dataclass
class PolicyStepResult:
    """Output of a single 10 Hz policy inference step."""

    raw_action: np.ndarray
    physical_action: np.ndarray
    servo_des_rad: np.ndarray
    yaw_des_rad: np.ndarray
    est_pred: EstNetPrediction | None
    latency_ms: float
    risk_pred: FlexWMRiskPrediction | None = None


@dataclass
class ServoTickResult:
    """Output of a single 50 Hz actuator filter + safety tick."""

    servo_cmd_rad: np.ndarray
    yaw_cmd_rad: np.ndarray
    safety: SafetyStatus
    latency_ms: float


# ---------------------------------------------------------------------------
# Inference-Only TorchScript-Exportable Actor Wrappers
# ---------------------------------------------------------------------------

class DeployableTemporalActor(nn.Module):
    """Critic-free deployable wrapper for ``TemporalActorCritic`` (v3/v5)."""

    def __init__(self, model: TemporalActorCritic):
        super().__init__()
        self.obs_clip = float(model.obs_norm.clip)
        mean_f32 = model.obs_norm.mean.detach().to(dtype=torch.float32)
        inv_std_f32 = model.obs_norm.var.detach().clamp_min(1e-8).rsqrt().to(dtype=torch.float32)
        self.register_buffer('obs_mean', mean_f32)
        self.register_buffer('obs_inv_std', inv_std_f32)
        self.actor_tcn = model.actor_tcn
        self.actor_mlp = model.actor_mlp

    def forward(self, obs_seq: torch.Tensor) -> torch.Tensor:
        seq_n = ((obs_seq - self.obs_mean) * self.obs_inv_std).clamp(-self.obs_clip, self.obs_clip)
        feat = self.actor_tcn(seq_n.transpose(1, 2))
        enc = torch.cat((feat.flatten(1), seq_n[:, -1, :]), dim=-1)
        return self.actor_mlp(enc).tanh()


class DeployableEstimatorActor(nn.Module):
    """Critic-free deployable wrapper for ``ProprioceptiveEstimatorActorCritic`` (v6/v7/v8)."""

    def __init__(self, model: ProprioceptiveEstimatorActorCritic):
        super().__init__()
        self.obs_clip = float(model.obs_norm.clip)
        self.est_size = int(model.est_size)
        self.mean_bound = float(model.mean_bound)
        mean_f32 = model.obs_norm.mean.detach().to(dtype=torch.float32)
        inv_std_f32 = model.obs_norm.var.detach().clamp_min(1e-8).rsqrt().to(dtype=torch.float32)
        self.register_buffer('obs_mean', mean_f32)
        self.register_buffer('obs_inv_std', inv_std_f32)
        self.est_tcn = model.est_tcn
        self.est_mlp = model.est_mlp
        self.actor_tcn = model.actor_tcn
        self.actor_mlp = model.actor_mlp

    def forward(self, obs_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_n = ((obs_seq - self.obs_mean) * self.obs_inv_std).clamp(-self.obs_clip, self.obs_clip)
        seq_t = seq_n.transpose(1, 2)
        latest = seq_n[:, -1, :]

        est_enc = torch.cat((self.est_tcn(seq_t).flatten(1), latest), dim=-1)
        raw_est = self.est_mlp(est_enc)
        if self.est_size == 7:
            vel = raw_est[:, :3]
            w_conf = torch.sigmoid(raw_est[:, 3:4])
            w_side = torch.tanh(raw_est[:, 4:5])
            drag_slip = torch.sigmoid(raw_est[:, 5:7])
            est_pred = torch.cat((vel, w_conf, w_side, drag_slip), dim=-1)
        else:
            est_pred = raw_est

        act_enc = torch.cat((self.actor_tcn(seq_t).flatten(1), latest, est_pred), dim=-1)
        raw_mean = self.actor_mlp(act_enc)
        mean = self.mean_bound * torch.tanh(raw_mean / self.mean_bound)
        action = mean.float().tanh()
        return action, est_pred


class DeployableFlexWMActor(nn.Module):
    """Critic-free, TorchScript-traceable deploy wrapper for ``ProprioWorldModelActorCritic`` (v9.0/v9.1).

    Freezes Welford ``obs_norm`` stats into FP32 buffers, pins causal TCN padding statically for
    zero ``TracerWarning``, batches step-0 + ``K_plan`` physics/risk decoding into one GEMM, and
    returns pure tensors ``(action, est_pred, future_risk_max)``.
    """

    def __init__(self, model: ProprioWorldModelActorCritic):
        super().__init__()
        self.obs_clip = float(model.obs_norm.clip)
        self.history_len = int(model.history_len)
        self.frame_size = int(model.frame_size)
        self.est_size = int(model.est_size)
        self.risk_size = int(model.risk_size)
        self.action_size = int(model.action_size)
        self.cmd_dim = int(model.cmd_dim)
        self.plan_horizon = int(model.cfg.plan_horizon)
        self.raw_skip_frames = int(model.raw_skip_frames)
        self.use_wm_gate = bool(model.use_wm_gate and model.wm_gate is not None and model.f_wm_norm is not None)
        self.prev_act_end = self.frame_size - self.cmd_dim
        self.prev_act_start = self.prev_act_end - self.action_size
        self.has_prev_act = self.frame_size >= (self.action_size + self.cmd_dim)

        mean_f32 = model.obs_norm.mean.detach().to(dtype=torch.float32)
        inv_std_f32 = model.obs_norm.var.detach().clamp_min(1e-8).rsqrt().to(dtype=torch.float32)
        self.register_buffer('obs_mean', mean_f32)
        self.register_buffer('obs_inv_std', inv_std_f32)

        # Deep-copy context_tcn and freeze static left-padding for fixed history_len -> zero TracerWarning
        self.context_tcn = copy.deepcopy(model.context_tcn)
        l1 = self.history_len
        l2 = math.ceil(l1 / 2)
        for branch in (self.context_tcn.fast_branch, self.context_tcn.slow_branch):
            branch[0].set_fixed_input_len(l1)
            branch[2].set_fixed_input_len(l2)

        self.encoder_trunk = model.encoder_trunk
        self.init_h_head = model.init_h_head
        self.latent_head = model.latent_head
        self.dyn_in_proj = model.dyn_in_proj
        self.dyn_gru = model.dyn_gru
        self.dyn_delta = model.dyn_delta
        self.dyn_z_norm = model.dyn_z_norm
        self.est_head = model.est_head
        self.risk_head = model.risk_head
        self.latent_action_head = model.latent_action_head
        self.raw_skip_proj = model.raw_skip_proj
        self.f_wm_norm = model.f_wm_norm
        self.wm_gate = model.wm_gate
        self.actor_moe = model.actor_moe

    def _activate_est(self, raw: torch.Tensor) -> torch.Tensor:
        if self.est_size == 7:
            vel = raw[..., :3]
            w_conf = torch.sigmoid(raw[..., 3:4])
            w_side = torch.tanh(raw[..., 4:5])
            drag_slip = torch.sigmoid(raw[..., 5:7])
            return torch.cat((vel, w_conf, w_side, drag_slip), dim=-1)
        return raw

    def forward(self, obs_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_n = ((obs_seq - self.obs_mean) * self.obs_inv_std).clamp(-self.obs_clip, self.obs_clip)
        tcn_feat = self.context_tcn(seq_n.transpose(1, 2))
        ctx_enc = torch.cat((tcn_feat.flatten(1), seq_n[:, -1, :]), dim=-1)
        trunk = self.encoder_trunk(ctx_enc)
        h0 = torch.tanh(self.init_h_head(trunk))
        z0 = self.latent_head(trunk)
        hz0 = torch.cat((h0, z0), dim=-1)

        if self.plan_horizon > 0:
            if self.cmd_dim > 0:
                cmd = obs_seq[:, -1, -self.cmd_dim :]
            else:
                cmd = obs_seq[:, -1, :0]
            if self.has_prev_act:
                pa_cur = obs_seq[:, -1, self.prev_act_start : self.prev_act_end]
            else:
                pa_cur = torch.zeros((obs_seq.shape[0], self.action_size), device=obs_seq.device, dtype=obs_seq.dtype)

            h_cur, z_cur = h0, z0
            hz_list: list[torch.Tensor] = [hz0]
            z_list: list[torch.Tensor] = []
            for _ in range(self.plan_horizon):
                if self.cmd_dim > 0:
                    la_in = torch.cat((h_cur, z_cur, cmd, pa_cur), dim=-1)
                else:
                    la_in = torch.cat((h_cur, z_cur, pa_cur), dim=-1)
                a_k = torch.tanh(self.latent_action_head(la_in))
                pa_cur = a_k
                inp = self.dyn_in_proj(torch.cat((z_cur, a_k), dim=-1))
                h_cur = self.dyn_gru(inp, h_cur)
                dz = self.dyn_delta(torch.cat((h_cur, z_cur, a_k), dim=-1))
                z_cur = self.dyn_z_norm(z_cur + dz)
                hz_list.append(torch.cat((h_cur, z_cur), dim=-1))
                z_list.append(z_cur)

            hz_all = torch.cat(hz_list, dim=0)  # [(1 + K_plan) * B, D_h + D_z]
            est_all = self._activate_est(self.est_head(hz_all)).view(1 + self.plan_horizon, -1, self.est_size)
            risk_all = torch.sigmoid(self.risk_head(hz_all)).view(1 + self.plan_horizon, -1, self.risk_size)
            est0 = est_all[0]
            fut_z_mean = torch.stack(z_list, dim=0).mean(dim=0)
            fut_risk_max = risk_all[1:].amax(dim=0)
            fut_est_end = est_all[-1]
            f_wm = torch.cat((fut_z_mean, fut_risk_max, fut_est_end), dim=-1)
        else:
            est0 = self._activate_est(self.est_head(hz0))
            fut_risk_max = torch.sigmoid(self.risk_head(hz0))
            f_wm = torch.cat((z0, fut_risk_max, est0), dim=-1)

        if self.use_wm_gate and self.wm_gate is not None and self.f_wm_norm is not None:
            f_wm_eff = torch.tanh(self.wm_gate) * self.f_wm_norm(f_wm)
        else:
            f_wm_eff = f_wm

        if self.raw_skip_proj is not None and self.raw_skip_frames > 0:
            if self.history_len >= self.raw_skip_frames:
                win = seq_n[:, -self.raw_skip_frames :, :]
            else:
                pad_n = self.raw_skip_frames - self.history_len
                win = torch.cat((seq_n[:, :1, :].expand(-1, pad_n, -1), seq_n), dim=1)
            raw_skip = self.raw_skip_proj(win.reshape(-1, self.raw_skip_frames * self.frame_size))
            actor_in = torch.cat((raw_skip, ctx_enc, h0, z0, est0, f_wm_eff), dim=-1)
        else:
            actor_in = torch.cat((ctx_enc, h0, z0, est0, f_wm_eff), dim=-1)

        mean, _ = self.actor_moe(actor_in)
        action = mean.float().tanh()
        return action, est0, fut_risk_max


def load_checkpoint_model_and_meta(
    ckpt_path: str | Path,
    device: str | torch.device = 'cpu',
) -> tuple[TemporalActorCritic | ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic, DeployMetadata]:
    """Load any v3/v5/v6/v7/v8/v9 ``.pt`` checkpoint and construct its ``DeployMetadata``."""
    path = Path(ckpt_path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state_dict = ckpt['model']
    source_schema = str(ckpt.get('schema', ''))
    arch = str(ckpt.get('arch', '')).lower()
    is_flexwm = (
        (arch == 'flexwm')
        or (ckpt.get('wm_config') is not None)
        or ('flexwm' in source_schema.lower())
        or ('actor_moe.router.weight' in state_dict)
    )
    is_autonomous = (not is_flexwm) and (
        ('est_size' in ckpt) or ('est_tcn.0.weight' in state_dict) or ('autonomous' in source_schema)
    )

    hw_dict = dict(ckpt['hardware'])
    task_dict = dict(ckpt['task'])
    frame_size = int(ckpt['frame_size'])
    history_len = int(ckpt['history_len'])
    privileged_size = int(ckpt['privileged_size'])
    action_size = int(ckpt['action_size'])

    if is_flexwm:
        model: TemporalActorCritic | ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic = (
            build_autonomous_model_from_ckpt(ckpt, device=device)
        )
        assert isinstance(model, ProprioWorldModelActorCritic)
        est_size = int(model.est_size)
        include_q_err = bool(ckpt.get('include_q_err', task_dict.get('include_q_err', frame_size >= 65)))
        include_path_obs = bool(
            ckpt.get('include_path_obs', task_dict.get('include_path_obs', frame_size in (55, 69)))
        )
        meta = DeployMetadata(
            model_type='autonomous_flexwm',
            source_schema=source_schema or 'serpworm_autonomous_v9_flexwm',
            frame_size=frame_size,
            history_len=history_len,
            action_size=action_size,
            est_size=est_size,
            risk_size=int(model.risk_size),
            include_q_err=include_q_err,
            include_path_obs=include_path_obs,
            tendon_pairing='independent_10d',
            action_mode=str(task_dict.get('action_mode', 'delta')),  # type: ignore[arg-type]
            delta_step_scale=float(task_dict.get('delta_step_scale', 0.50)),
            mean_bound=float(model.mean_bound),
            policy_dt_s=float(task_dict.get('policy_dt_s', 0.10)),
            sensor_dt_s=float(task_dict.get('sensor_dt_s', 0.02)),
            vx_max_mm_s=float(task_dict.get('vx_max_mm_s', 175.0)),
            wz_max_rad_s=float(task_dict.get('wz_max_rad_s', 0.26)),
            vx_scale_floor=0.05,
            dq_ema_alpha=0.35,
            frame_flip=(-1.0, -1.0, 1.0),
            hardware=hw_dict,
            wm_config=asdict(model.cfg),
            rollout=int(ckpt.get('rollout', -1)),
            stage=int(ckpt.get('stage', 3)),
            source_checkpoint=str(path),
        )
    elif is_autonomous:
        est_size = int(ckpt.get('est_size', 7))
        mean_bound = float(ckpt.get('mean_bound', 4.0))
        include_q_err = bool(ckpt.get('include_q_err', task_dict.get('include_q_err', frame_size >= 65)))
        include_path_obs = bool(
            ckpt.get('include_path_obs', task_dict.get('include_path_obs', frame_size in (55, 69)))
        )
        model = ProprioceptiveEstimatorActorCritic(
            frame_size=frame_size,
            history_len=history_len,
            privileged_size=privileged_size,
            est_size=est_size,
            action_size=action_size,
            mean_bound=mean_bound,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        meta = DeployMetadata(
            model_type='autonomous_est',
            source_schema=source_schema or 'serpworm_autonomous_v6',
            frame_size=frame_size,
            history_len=history_len,
            action_size=action_size,
            est_size=est_size,
            risk_size=0,
            include_q_err=include_q_err,
            include_path_obs=include_path_obs,
            tendon_pairing='independent_10d',
            action_mode=str(task_dict.get('action_mode', 'delta')),  # type: ignore[arg-type]
            delta_step_scale=float(task_dict.get('delta_step_scale', 0.50)),
            mean_bound=mean_bound,
            policy_dt_s=float(task_dict.get('policy_dt_s', 0.10)),
            sensor_dt_s=float(task_dict.get('sensor_dt_s', 0.02)),
            vx_max_mm_s=float(task_dict.get('vx_max_mm_s', 175.0)),
            wz_max_rad_s=float(task_dict.get('wz_max_rad_s', 0.26)),
            vx_scale_floor=0.05,
            dq_ema_alpha=0.35,
            frame_flip=(-1.0, -1.0, 1.0),
            hardware=hw_dict,
            rollout=int(ckpt.get('rollout', -1)),
            stage=int(ckpt.get('stage', 3)),
            source_checkpoint=str(path),
        )
    else:
        model = TemporalActorCritic(
            frame_size=frame_size,
            history_len=history_len,
            privileged_size=privileged_size,
            action_size=action_size,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        pairing = str(hw_dict.get('tendon_pairing', 'paired_5d' if action_size == 9 else 'independent_10d'))
        meta = DeployMetadata(
            model_type='unified_temporal',
            source_schema=source_schema or 'serpworm_unified_ppo_v1',
            frame_size=frame_size,
            history_len=history_len,
            action_size=action_size,
            est_size=0,
            risk_size=0,
            include_q_err=False,
            tendon_pairing=pairing,  # type: ignore[arg-type]
            action_mode=str(task_dict.get('action_mode', 'delta')),  # type: ignore[arg-type]
            delta_step_scale=float(task_dict.get('delta_step_scale', 0.38)),
            mean_bound=0.0,
            policy_dt_s=float(task_dict.get('policy_dt_s', 0.10)),
            sensor_dt_s=float(task_dict.get('sensor_dt_s', 0.02)),
            vx_max_mm_s=float(task_dict.get('vx_max_mm_s', 90.0)),
            wz_max_rad_s=float(task_dict.get('wz_max_rad_s', 0.22)),
            vx_scale_floor=0.04,
            dq_ema_alpha=0.35,
            frame_flip=(-1.0, -1.0, 1.0),
            hardware=hw_dict,
            rollout=int(ckpt.get('rollout', -1)),
            stage=int(ckpt.get('stage', 3)),
            source_checkpoint=str(path),
        )
    return model, meta


def export_checkpoint_to_torchscript(
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    device: str = 'cpu',
    ts_filename: str = 'policy_actor.ts',
    meta_filename: str = 'deploy_meta.json',
    verify_samples: int = 16,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Export a ``.pt`` checkpoint to frozen TorchScript ``.ts`` + ``deploy_meta.json`` with parity verification."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_checkpoint_model_and_meta(ckpt_path, device=device)
    model.eval()

    if isinstance(model, ProprioWorldModelActorCritic):
        deploy_mod: nn.Module = DeployableFlexWMActor(model).to(device).eval()
    elif isinstance(model, ProprioceptiveEstimatorActorCritic):
        deploy_mod = DeployableEstimatorActor(model).to(device).eval()
    else:
        deploy_mod = DeployableTemporalActor(model).to(device).eval()

    example = torch.zeros((1, meta.history_len, meta.frame_size), device=device, dtype=torch.float32)
    with torch.inference_mode():
        traced = torch.jit.trace(deploy_mod, example, strict=False)
        frozen = torch.jit.freeze(traced)

    ts_path = out / ts_filename
    frozen.save(str(ts_path))
    meta.torchscript_file = ts_filename
    meta_path = meta.save(out / meta_filename)

    # Reload from disk and verify numerical parity against raw PyTorch model
    reloaded = torch.jit.load(str(ts_path), map_location=device)
    reloaded.eval()
    gen = torch.Generator(device=device).manual_seed(12345)
    test_obs = torch.randn((max(1, int(verify_samples)), meta.history_len, meta.frame_size), generator=gen, device=device, dtype=torch.float32)

    action_max_diff = 0.0
    est_max_diff = 0.0
    risk_max_diff = 0.0
    with torch.inference_mode():
        for i in range(test_obs.shape[0]):
            x = test_obs[i:i + 1]
            if isinstance(model, ProprioWorldModelActorCritic):
                ref_act, ref_ws, _ = model.action_with_world_model(x)
                ref_risk = ref_ws.future_risk.amax(dim=1) if model.cfg.plan_horizon > 0 else ref_ws.risk_pred
                ts_act, ts_est, ts_risk = reloaded(x)
                action_max_diff = max(action_max_diff, float((ref_act - ts_act).abs().max().item()))
                est_max_diff = max(est_max_diff, float((ref_ws.est_pred - ts_est).abs().max().item()))
                risk_max_diff = max(risk_max_diff, float((ref_risk - ts_risk).abs().max().item()))
            elif isinstance(model, ProprioceptiveEstimatorActorCritic):
                ref_act, ref_est = model.action_with_estimate(x)
                ts_act, ts_est = reloaded(x)
                action_max_diff = max(action_max_diff, float((ref_act - ts_act).abs().max().item()))
                est_max_diff = max(est_max_diff, float((ref_est - ts_est).abs().max().item()))
            else:
                ref_act = model.action(x)
                ts_act = reloaded(x)
                action_max_diff = max(action_max_diff, float((ref_act - ts_act).abs().max().item()))

    has_est = meta.model_type in ('autonomous_est', 'autonomous_flexwm')
    has_risk = meta.model_type == 'autonomous_flexwm'
    if action_max_diff >= atol or (has_est and est_max_diff >= atol) or (has_risk and risk_max_diff >= atol):
        raise RuntimeError(
            f'TorchScript export parity failed (atol={atol}): '
            f'action_max_diff={action_max_diff:.3e}, est_max_diff={est_max_diff:.3e}, risk_max_diff={risk_max_diff:.3e}'
        )

    return {
        'checkpoint': str(ckpt_path),
        'torchscript_path': str(ts_path),
        'meta_path': str(meta_path),
        'model_type': meta.model_type,
        'frame_size': meta.frame_size,
        'history_len': meta.history_len,
        'action_size': meta.action_size,
        'include_q_err': meta.include_q_err,
        'est_size': meta.est_size,
        'risk_size': meta.risk_size,
        'verify_samples': int(verify_samples),
        'action_max_abs_diff': action_max_diff,
        'est_max_abs_diff': est_max_diff if has_est else None,
        'risk_max_abs_diff': risk_max_diff if has_risk else None,
        'parity_ok': True,
    }


# ---------------------------------------------------------------------------
# Real-Time Policy Runtime (10 Hz policy / 50 Hz servo tick)
# ---------------------------------------------------------------------------

class SerpWormPolicyRuntime:
    """Production real-robot runtime replicating exact training preprocessing & actuator filtering."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        meta_path: str | Path | None = None,
        device: str = 'cpu',
        num_threads: int | None = 1,
        apply_frame_flip: bool = True,
        simulate_bus_delay: bool = False,
        safety_config: SafetyConfig | None = None,
    ):
        if device == 'cpu' and num_threads is not None:
            torch.set_num_threads(int(num_threads))

        path = Path(model_path)
        self.device = torch.device(device)
        self.apply_frame_flip = bool(apply_frame_flip)
        self.simulate_bus_delay = bool(simulate_bus_delay)

        if path.suffix.lower() in ('.ts', '.torchscript'):
            resolved_meta = Path(meta_path) if meta_path is not None else (path.parent / 'deploy_meta.json')
            if not resolved_meta.exists():
                raise FileNotFoundError(f'Missing deploy metadata JSON for TorchScript model: {resolved_meta}')
            self.meta = DeployMetadata.load(resolved_meta)
            self._backend = 'torchscript'
            self._runner: nn.Module = torch.jit.load(str(path), map_location=self.device)
            self._runner.eval()
            self._raw_model: nn.Module | None = None
        else:
            raw_model, self.meta = load_checkpoint_model_and_meta(path, device=self.device)
            self._backend = 'pytorch'
            self._raw_model = raw_model
            if isinstance(raw_model, ProprioWorldModelActorCritic):
                self._runner = DeployableFlexWMActor(raw_model).to(self.device).eval()
            elif isinstance(raw_model, ProprioceptiveEstimatorActorCritic):
                self._runner = DeployableEstimatorActor(raw_model).to(self.device).eval()
            else:
                self._runner = DeployableTemporalActor(raw_model).to(self.device).eval()

        self._init_runtime_state(safety_config=safety_config)

    @classmethod
    def from_model(
        cls,
        model: TemporalActorCritic | ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic,
        meta: DeployMetadata,
        *,
        device: str = 'cpu',
        num_threads: int | None = 1,
        apply_frame_flip: bool = True,
        simulate_bus_delay: bool = False,
        safety_config: SafetyConfig | None = None,
    ) -> SerpWormPolicyRuntime:
        """Build runtime directly from an in-memory PyTorch model and ``DeployMetadata``."""
        obj = cls.__new__(cls)
        if device == 'cpu' and num_threads is not None:
            torch.set_num_threads(int(num_threads))
        obj.device = torch.device(device)
        obj.apply_frame_flip = bool(apply_frame_flip)
        obj.simulate_bus_delay = bool(simulate_bus_delay)
        obj.meta = meta
        obj._backend = 'pytorch'
        obj._raw_model = model.to(obj.device).eval()
        if isinstance(model, ProprioWorldModelActorCritic):
            obj._runner = DeployableFlexWMActor(model).to(obj.device).eval()
        elif isinstance(model, ProprioceptiveEstimatorActorCritic):
            obj._runner = DeployableEstimatorActor(model).to(obj.device).eval()
        else:
            obj._runner = DeployableTemporalActor(model).to(obj.device).eval()
        obj._init_runtime_state(safety_config=safety_config)
        return obj

    def _init_runtime_state(self, safety_config: SafetyConfig | None) -> None:
        self.hw = self.meta.build_hardware_config()
        self.sensor_dt = float(self.meta.sensor_dt_s)
        self.policy_dt = float(self.meta.policy_dt_s)
        self.steps_per_action = max(1, round(self.policy_dt / self.sensor_dt))
        self.history_len = int(self.meta.history_len)
        self.frame_size = int(self.meta.frame_size)
        self.action_size = int(self.meta.action_size)
        self.n_servo = 12 if (self.action_size == 17 or self.meta.tendon_pairing == 'independent_12d') else 10
        self.n_yaw = 5 if self.n_servo == 12 else 4
        self.n_joints = self.n_servo + self.n_yaw
        self.packet_size = self.n_joints + 6
        self.is_v2 = bool(self.action_size == 17 or self.n_servo == 12 or self.frame_size in (71, 72))
        self.tracking_mode = bool(self.is_v2 and self.frame_size == 72)
        self.include_q_err = bool(self.meta.include_q_err)
        self.include_path_obs = bool(getattr(self.meta, 'include_path_obs', False) or self.frame_size in (55, 69))
        self.cmd_dim = 7 if self.include_path_obs else (2 if (self.is_v2 and not self.tracking_mode) else 3)
        self.has_flexwm = (self.meta.model_type == 'autonomous_flexwm')
        self.has_estnet = (self.meta.model_type in ('autonomous_est', 'autonomous_flexwm')) and (self.meta.est_size > 0)
        self.last_risk: FlexWMRiskPrediction | None = None

        # Exact filter gains & slew limits per sensor tick (matching AutonomousPhaseEnv / UnifiedSerpWormEnv / V2)
        self.servo_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.servo_filter_tau_s, 1e-4))
        self.servo_slew = self.hw.servo_slew_rad_s * self.sensor_dt
        self.yaw_gain = 1.0 - math.exp(-self.sensor_dt / max(self.hw.yaw_filter_tau_s, 1e-4))
        self.yaw_slew = self.hw.yaw_slew_rad_s * self.sensor_dt

        v2_span_raw = min(
            float(self.hw.servo_max_rad) - float(self.hw.servo_neutral_rad),
            float(self.hw.servo_neutral_rad) - float(self.hw.servo_min_rad),
        )
        self.ten_span = (
            v2_span_raw
            if (1e-3 < v2_span_raw <= math.radians(64.0) + 1e-6)
            else math.radians(64.0)
        )
        self.yaw_span = max(float(self.hw.yaw_action_limit_rad), 1e-3)
        self.angle_scale = np.array(
            [max(self.ten_span if self.is_v2 else self.hw.servo_max_rad, 1e-3)] * self.n_servo
            + [self.yaw_span] * self.n_yaw,
            dtype=np.float64,
        )
        self.frame_flip = np.asarray(self.meta.frame_flip, dtype=np.float64).reshape(3)
        self.dq_ema_alpha = float(self.meta.dq_ema_alpha)
        self.vx_scale = max(float(self.meta.vx_scale_floor), float(self.meta.vx_max_mm_s) * 1e-3)
        self.wz_scale = max(0.10, float(self.meta.wz_max_rad_s))

        self.safety = SafetyGuard(
            safety_config or SafetyConfig.from_hardware(self.hw),
            n_servo=self.n_servo,
            n_yaw=self.n_yaw,
        )
        self.policy_latency = LatencyTracker(budget_ms=self.policy_dt * 1000.0)
        self.tick_latency = LatencyTracker(budget_ms=self.sensor_dt * 1000.0)

        # Runtime state buffers
        self.servo_neutral = np.full(self.n_servo, self.hw.servo_neutral_rad, dtype=np.float64)
        self.servo_targets = self.servo_neutral.copy()
        self.yaw_targets = np.zeros(self.n_yaw, dtype=np.float64)
        self.servo_des = self.servo_neutral.copy()
        self.yaw_des = np.zeros(self.n_yaw, dtype=np.float64)
        self.prev_action = np.zeros(self.action_size, dtype=np.float64)
        self._pending_phys_action = np.zeros(self.action_size, dtype=np.float64)
        self._last_raw_action = np.zeros(self.action_size, dtype=np.float64)

        self.prev_angles = np.zeros(self.n_joints, dtype=np.float64)
        self.dq = np.zeros(self.n_joints, dtype=np.float64)
        self.delayed_raw = np.zeros(self.packet_size, dtype=np.float64)
        self._last_packet = np.zeros(self.packet_size, dtype=np.float64)
        self.history = np.zeros((self.history_len, self.frame_size), dtype=np.float32)
        self._obs_tensor = torch.zeros((1, self.history_len, self.frame_size), device=self.device, dtype=torch.float32)

        self.cmd = np.zeros(3, dtype=np.float64)
        self.v_cmd: float = 0.22
        self.stop_override: bool = False
        self.path_obs = np.zeros(4, dtype=np.float64)
        self.mode_id: int = 2  # mixed default for v5
        self.last_est: EstNetPrediction | None = None
        self.last_safety: SafetyStatus | None = None
        self._hw_mono_origin: tuple[float, float] | None = None
        self._initialized = False

    def _pack_raw_sensor(self, sensor: SensorReading) -> np.ndarray:
        angles = sensor.angles_rad
        if self.apply_frame_flip:
            gyro = sensor.gyro_rad_s * self.frame_flip
            proj_g = sensor.proj_g * self.frame_flip
        else:
            gyro = sensor.gyro_rad_s.copy()
            proj_g = sensor.proj_g.copy()
        return np.concatenate((angles, gyro, proj_g))

    def ingest_sensor(self, sensor: SensorReading, *, is_reset: bool = False) -> np.ndarray:
        """Ingest one 50 Hz sensor reading, updating optional 1-tick bus delay & EMA ``dq``."""
        raw = self._pack_raw_sensor(sensor)
        nj = self.n_joints
        if is_reset:
            packet = raw.copy()
            self.delayed_raw = raw.copy()
            self.prev_angles = packet[:nj].copy()
            self.dq = np.zeros(nj, dtype=np.float64)
        else:
            if self.simulate_bus_delay:
                packet = self.delayed_raw.copy()
                self.delayed_raw = raw.copy()
            else:
                packet = raw.copy()
                self.delayed_raw = raw.copy()
            dq_inst = (packet[:nj] - self.prev_angles) / self.sensor_dt
            self.dq = self.dq + self.dq_ema_alpha * (dq_inst - self.dq)
            self.prev_angles = packet[:nj].copy()
        self._last_packet = packet
        return packet

    def _apply_command_update(self, cmd: Sequence[float] | np.ndarray) -> None:
        c = np.asarray(cmd, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(c)):
            raise ValueError(f'Non-finite command: {c!r}')
        if self.is_v2 and not self.tracking_mode:
            stop_req = float(c[2]) > 0.5
            if stop_req:
                self.stop_override = True
                self.v_cmd = 0.0
                self.cmd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(c[1])) > 1e-6:
                raise ValueError(f'71D V2 policy does not support steering command wz={float(c[1])}')
            if float(c[0]) < -1e-6:
                raise ValueError(f'71D V2 policy does not support negative velocity vx={float(c[0])}')
            if not stop_req:
                if float(c[0]) <= 1e-6:
                    self.stop_override = True
                    self.v_cmd = 0.0
                    self.cmd = np.zeros(3, dtype=np.float64)
                else:
                    self.stop_override = False
                    self.v_cmd = float(np.clip(c[0], 0.0, self.vx_scale))
                    self.cmd = np.array([self.v_cmd, 0.0, 0.0], dtype=np.float64)
        elif self.is_v2:
            if float(c[2]) > 0.5:
                self.stop_override = True
                self.cmd = np.array([0.0, 0.0, min(1.0, float(c[2]))], dtype=np.float64)
            else:
                self.stop_override = False
                self.cmd = c.copy()
        else:
            self.cmd = c.copy()

    def build_frame(
        self,
        packet: np.ndarray | None = None,
        cmd: Sequence[float] | np.ndarray | None = None,
        mode_id: int | None = None,
        path_obs: Sequence[float] | np.ndarray | None = None,
        *,
        com_y: float = 0.0,
    ) -> np.ndarray:
        """Construct single observation frame matching training (v1 51/55/65/69D or V2 71/72D)."""
        pkt = self._last_packet if packet is None else np.asarray(packet, dtype=np.float64).reshape(self.packet_size)
        c = self.cmd if cmd is None else np.asarray(cmd, dtype=np.float64).reshape(3)
        mid = self.mode_id if mode_id is None else int(mode_id)

        if self.is_v2:
            q_ten = pkt[:12]
            q_yaw = pkt[12:17]
            gyro_n = pkt[17:20]
            proj_gn = pkt[20:23]
            q_ten_norm = (q_ten - self.servo_neutral) / max(self.ten_span, 1e-6)
            dq_ten_norm = np.clip(self.dq[:12] / 3.5, -3.0, 3.0)
            q_err = np.clip((self.servo_des - q_ten) / max(self.ten_span, 1e-6), -2.0, 2.0)
            q_yaw_norm = np.clip(q_yaw / self.yaw_span, -2.0, 2.0)
            dq_yaw_norm = np.clip(self.dq[12:17] / 2.5, -3.0, 3.0)
            if self.tracking_mode:
                cmd_vec = np.array([c[0] / self.vx_scale, c[1] / self.wz_scale, c[2]], dtype=np.float64)
            else:
                v_eff = 0.0 if (self.stop_override or float(c[2]) > 0.5) else float(self.v_cmd)
                y_err = float(np.clip(-float(com_y) / 0.15, -2.0, 2.0))
                cmd_vec = np.array([v_eff / 0.25, y_err], dtype=np.float64)
            frame = np.concatenate(
                (q_ten_norm, dq_ten_norm, q_err, q_yaw_norm, dq_yaw_norm, gyro_n, proj_gn, self.prev_action, cmd_vec)
            ).astype(np.float32)
            return np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)

        ang_norm = pkt[:14] / self.angle_scale
        dq_norm = np.clip(self.dq / 3.0, -3.0, 3.0)
        cmd_norm = np.array([c[0] / self.vx_scale, c[1] / self.wz_scale, c[2]], dtype=np.float64)

        parts: list[np.ndarray] = [ang_norm, dq_norm]
        if self.include_q_err:
            tgt_all = np.concatenate((self.servo_targets, self.yaw_targets))
            q_err = np.clip((tgt_all - pkt[:14]) / self.angle_scale, -2.0, 2.0)
            parts.append(q_err)

        parts.append(pkt[14:20])
        parts.append(self.prev_action)

        if self.meta.model_type == 'unified_temporal':
            mode_oh = np.zeros(3, dtype=np.float64)
            mode_oh[max(0, min(2, mid))] = 1.0
            parts.append(mode_oh)

        parts.append(cmd_norm)
        if self.include_path_obs:
            p_arr = self.path_obs if path_obs is None else np.asarray(path_obs, dtype=np.float64).reshape(4)
            parts.append(p_arr)
        frame = np.concatenate(parts).astype(np.float32)
        return np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(
        self,
        initial_sensor: SensorReading,
        cmd: Sequence[float] = (0.0, 0.0, 0.0),
        mode_id: int = 2,
        path_obs: Sequence[float] | np.ndarray | None = None,
        soft_start_s: float = 0.0,
    ) -> np.ndarray:
        """Reset all filters, rolling 16-frame causal history buffer, and safety watchdog."""
        if soft_start_s > 0.0:
            self.servo_targets = np.clip(
                np.asarray(initial_sensor.servo_rad, dtype=np.float64).reshape(self.n_servo),
                self.safety.cfg.servo_min_rad,
                self.safety.cfg.servo_max_rad,
            )
            self.yaw_targets = np.clip(
                np.asarray(initial_sensor.yaw_rad, dtype=np.float64).reshape(self.n_yaw),
                -self.safety.cfg.yaw_hard_limit_rad,
                self.safety.cfg.yaw_hard_limit_rad,
            )
        else:
            self.servo_targets = self.servo_neutral.copy()
            self.yaw_targets = np.zeros(self.n_yaw, dtype=np.float64)
        self.servo_des = self.servo_targets.copy()
        self.yaw_des = self.yaw_targets.copy()
        self.prev_action = np.zeros(self.action_size, dtype=np.float64)
        self._pending_phys_action = np.zeros(self.action_size, dtype=np.float64)
        self._last_raw_action = np.zeros(self.action_size, dtype=np.float64)
        self._apply_command_update(cmd)
        self._hw_mono_origin = None
        self.path_obs = (
            np.zeros(4, dtype=np.float64)
            if path_obs is None
            else np.asarray(path_obs, dtype=np.float64).reshape(4).copy()
        )
        self.mode_id = int(mode_id)
        self.last_est = None
        self.last_risk = None
        self.last_safety = None
        self.policy_latency.reset()
        self.tick_latency.reset()
        self.safety.reset(
            self.servo_targets,
            self.yaw_targets,
            timestamp_s=initial_sensor.timestamp_s,
            soft_start_s=soft_start_s,
        )

        packet = self.ingest_sensor(initial_sensor, is_reset=True)
        frame = self.build_frame(packet, self.cmd, self.mode_id, self.path_obs)
        self.history[:] = frame[None, :]
        self._initialized = True
        return self.history.copy()

    def reset_for_hardware(
        self,
        initial_sensor: SensorReading,
        cmd: Sequence[float] = (0.0, 0.0, 0.0),
        mode_id: int = 2,
        path_obs: Sequence[float] | np.ndarray | None = None,
        soft_start_s: float = 2.0,
    ) -> np.ndarray:
        """Hardware-safe reset engaging a 2s soft-start ramp and hard-timeout E-stop escalation."""
        self.safety.cfg.estop_on_hard_timeout = True
        return self.reset(
            initial_sensor,
            cmd=cmd,
            mode_id=mode_id,
            path_obs=path_obs,
            soft_start_s=soft_start_s,
        )

    def map_action(
        self,
        raw_action: Sequence[float] | np.ndarray,
        mode_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact delta/absolute action mapping + optional v5 mode mask to desired rad targets."""
        a = np.clip(np.asarray(raw_action, dtype=np.float64).reshape(self.action_size), -1.0, 1.0)
        if self.meta.action_mode == 'delta':
            u = np.clip(self.prev_action + a * float(self.meta.delta_step_scale), -1.0, 1.0)
        else:
            u = a

        pos_span = self.hw.servo_max_rad - self.hw.servo_neutral_rad
        neg_span = self.hw.servo_neutral_rad - self.hw.servo_min_rad

        if self.is_v2:
            c = u[:12]
            y_eff = u[12:17]
            servo_des = np.clip(
                self.servo_neutral + c * self.ten_span,
                self.hw.servo_min_rad,
                self.hw.servo_max_rad,
            )
            yaw_des = np.clip(y_eff * self.yaw_span, -self.yaw_span, self.yaw_span)
            return servo_des, yaw_des, u

        if self.meta.model_type == 'unified_temporal':
            mid = self.mode_id if mode_id is None else int(mode_id)
            t_sz = 5 if self.meta.tendon_pairing == 'paired_5d' else 10
            t_act = u[:t_sz]
            y_act = u[t_sz:t_sz + 4]
            t_eff = np.zeros_like(t_act) if mid == 0 else t_act
            y_eff = np.zeros_like(y_act) if mid == 1 else y_act
            c = np.repeat(t_eff, 2) if self.meta.tendon_pairing == 'paired_5d' else t_eff
            phys_act = np.concatenate((t_eff, y_eff))
        else:
            c = u[:10]
            y_eff = u[10:14]
            phys_act = u

        servo_des = self.servo_neutral + np.maximum(c, 0.0) * pos_span + np.minimum(c, 0.0) * neg_span
        servo_des = np.clip(servo_des, self.hw.servo_min_rad, self.hw.servo_max_rad)
        yaw_des = y_eff * self.hw.yaw_action_limit_rad
        return servo_des, yaw_des, phys_act

    def infer_action(self, history_override: np.ndarray | None = None) -> tuple[np.ndarray, EstNetPrediction | None, float]:
        """Run deterministic policy (+ EstNet / FlexWM) inference on ``[1, H, D]`` causal history."""
        hist = self.history if history_override is None else np.asarray(history_override, dtype=np.float32)
        t0 = time.perf_counter()
        self._obs_tensor[0].copy_(torch.from_numpy(hist))
        with torch.inference_mode():
            if self.has_flexwm:
                act_t, est_t, risk_t = self._runner(self._obs_tensor)
                act_np = act_t[0].detach().cpu().numpy().astype(np.float64)
                est_np = est_t[0].detach().cpu().numpy().astype(np.float64)
                risk_np = risk_t[0].detach().cpu().numpy().astype(np.float64)
                est_pred: EstNetPrediction | None = EstNetPrediction.from_raw(est_np, self.vx_scale, self.wz_scale)
                self.last_risk = FlexWMRiskPrediction.from_raw(risk_np)
            elif self.has_estnet:
                act_t, est_t = self._runner(self._obs_tensor)
                act_np = act_t[0].detach().cpu().numpy().astype(np.float64)
                est_np = est_t[0].detach().cpu().numpy().astype(np.float64)
                est_pred = EstNetPrediction.from_raw(est_np, self.vx_scale, self.wz_scale)
                self.last_risk = None
            else:
                act_t = self._runner(self._obs_tensor)
                act_np = act_t[0].detach().cpu().numpy().astype(np.float64)
                est_pred = None
                self.last_risk = None
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.policy_latency.record(lat_ms)
        return act_np, est_pred, lat_ms

    def _sync_latest_frame_command(self) -> None:
        """Reflect live cmd/path_obs/mode_id updates into ``history[-1]`` before inference (zero switch lag)."""
        if self.is_v2 and not self.tracking_mode:
            v_eff = 0.0 if self.stop_override else float(self.v_cmd)
            self.history[-1, -2] = float(v_eff / 0.25) if math.isfinite(v_eff) else 0.0
            return
        cmd_norm = np.array(
            [self.cmd[0] / self.vx_scale, self.cmd[1] / self.wz_scale, self.cmd[2]],
            dtype=np.float32,
        )
        cmd_end = -self.cmd_dim + 3 if self.cmd_dim > 3 else None
        self.history[-1, -self.cmd_dim : cmd_end] = np.nan_to_num(cmd_norm, nan=0.0, posinf=0.0, neginf=0.0)
        if self.include_path_obs:
            self.history[-1, -4:] = np.nan_to_num(self.path_obs.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.meta.model_type == 'unified_temporal':
            mode_oh = np.zeros(3, dtype=np.float32)
            mode_oh[max(0, min(2, self.mode_id))] = 1.0
            mode_end = -self.cmd_dim
            self.history[-1, mode_end - 3 : mode_end] = mode_oh

    def begin_policy_step(
        self,
        cmd: Sequence[float] | np.ndarray | None = None,
        mode_id: int | None = None,
        path_obs: Sequence[float] | np.ndarray | None = None,
    ) -> PolicyStepResult:
        """Execute 10 Hz policy inference and latch desired targets for the next 5 servo ticks."""
        if not self._initialized:
            raise RuntimeError('SerpWormPolicyRuntime.reset() must be called before stepping')
        updated_ctrl = False
        if cmd is not None:
            self._apply_command_update(cmd)
            updated_ctrl = True
        if path_obs is not None:
            self.path_obs = np.asarray(path_obs, dtype=np.float64).reshape(4).copy()
            updated_ctrl = True
        if mode_id is not None:
            self.mode_id = int(mode_id)
            updated_ctrl = True
        if updated_ctrl:
            self._sync_latest_frame_command()

        if self.is_v2 and self.stop_override:
            zero_a = np.zeros(self.action_size, dtype=np.float64)
            self.servo_des = self.servo_neutral.copy()
            self.yaw_des = np.zeros(self.n_yaw, dtype=np.float64)
            self._pending_phys_action = zero_a.copy()
            self._last_raw_action = zero_a.copy()
            return PolicyStepResult(
                raw_action=zero_a,
                physical_action=zero_a.copy(),
                servo_des_rad=self.servo_des.copy(),
                yaw_des_rad=self.yaw_des.copy(),
                est_pred=None,
                latency_ms=0.0,
                risk_pred=None,
            )

        raw_act, est_pred, lat_ms = self.infer_action()
        est_nonfinite = (est_pred is not None) and (not all(math.isfinite(x) for x in est_pred.raw))
        if (not np.all(np.isfinite(raw_act))) or est_nonfinite:
            self.safety.latched_faults |= SafetyFault.NONFINITE
            self.safety.estop_latched = True
            return PolicyStepResult(
                raw_action=raw_act,
                physical_action=self._pending_phys_action.copy(),
                servo_des_rad=self.servo_des.copy(),
                yaw_des_rad=self.yaw_des.copy(),
                est_pred=est_pred,
                latency_ms=lat_ms,
                risk_pred=self.last_risk,
            )
        risk_pred = self.last_risk
        risk_scale = self.safety.compute_risk_scale(risk_pred)
        eff_raw_act = raw_act * risk_scale if risk_scale < 1.0 else raw_act
        servo_des, yaw_des, phys_act = self.map_action(eff_raw_act, self.mode_id)
        self.servo_des = servo_des
        self.yaw_des = yaw_des
        self._pending_phys_action = phys_act
        self._last_raw_action = eff_raw_act
        self.last_est = est_pred
        return PolicyStepResult(
            raw_action=eff_raw_act,
            physical_action=phys_act,
            servo_des_rad=servo_des.copy(),
            yaw_des_rad=yaw_des.copy(),
            est_pred=est_pred,
            latency_ms=lat_ms,
            risk_pred=risk_pred,
        )

    def compute_servo_command(
        self,
        sensor: SensorReading,
        *,
        dt_s: float | None = None,
        now_s: float | None = None,
    ) -> ServoTickResult:
        """Advance 50 Hz first-order filter + slew cap and run ``SafetyGuard``."""
        t0 = time.perf_counter()
        dt = self.sensor_dt if dt_s is None else float(dt_s)
        if abs(dt - self.sensor_dt) <= 1e-9:
            s_gain, s_slew = self.servo_gain, self.servo_slew
            y_gain, y_slew = self.yaw_gain, self.yaw_slew
        else:
            s_gain = 1.0 - math.exp(-dt / max(self.hw.servo_filter_tau_s, 1e-4))
            s_slew = self.hw.servo_slew_rad_s * dt
            y_gain = 1.0 - math.exp(-dt / max(self.hw.yaw_filter_tau_s, 1e-4))
            y_slew = self.hw.yaw_slew_rad_s * dt

        cand_servo = self.servo_targets + np.clip(s_gain * (self.servo_des - self.servo_targets), -s_slew, s_slew)
        cand_yaw = self.yaw_targets + np.clip(y_gain * (self.yaw_des - self.yaw_targets), -y_slew, y_slew)

        proj_g_flu = sensor.proj_g * self.frame_flip if self.apply_frame_flip else sensor.proj_g
        safe_servo, safe_yaw, status = self.safety.filter_targets(
            cand_servo,
            cand_yaw,
            sensor,
            dt_s=dt,
            now_s=now_s,
            proj_g_flu=proj_g_flu,
        )
        self.servo_targets = safe_servo.copy()
        self.yaw_targets = safe_yaw.copy()
        self.last_safety = status
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.tick_latency.record(lat_ms)
        return ServoTickResult(
            servo_cmd_rad=safe_servo,
            yaw_cmd_rad=safe_yaw,
            safety=status,
            latency_ms=lat_ms,
        )

    def end_policy_step(
        self,
        cmd: Sequence[float] | np.ndarray | None = None,
        mode_id: int | None = None,
        path_obs: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Commit ``prev_action`` and append latest preprocessed frame into 16-frame history."""
        if cmd is not None:
            self.cmd = np.asarray(cmd, dtype=np.float64).reshape(3).copy()
        if path_obs is not None:
            self.path_obs = np.asarray(path_obs, dtype=np.float64).reshape(4).copy()
        if mode_id is not None:
            self.mode_id = int(mode_id)
        self.prev_action = self._pending_phys_action.copy()
        frame = self.build_frame(self._last_packet, self.cmd, self.mode_id, self.path_obs)
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame
        return self.history.copy()

    def run_policy_cycle(
        self,
        bridge: HardwareBridge,
        cmd: Sequence[float] = (0.10, 0.0, 0.0),
        *,
        mode_id: int | None = None,
        recorder: TelemetryRecorder | None = None,
        sleep_realtime: bool = False,
        last_sensor: SensorReading | None = None,
    ) -> tuple[PolicyStepResult, ServoTickResult, SensorReading]:
        """Run one full 10 Hz policy step + ``steps_per_action`` (5x) 50 Hz servo ticks."""
        is_mock = isinstance(bridge, MockHardwareBridge)
        sensor_cur = bridge.read_sensors() if last_sensor is None else last_sensor
        if not self._initialized:
            if is_mock:
                self.reset(sensor_cur, cmd=cmd, mode_id=self.mode_id if mode_id is None else mode_id)
            else:
                self.reset_for_hardware(sensor_cur, cmd=cmd, mode_id=self.mode_id if mode_id is None else mode_id)

        policy_res = self.begin_policy_step(cmd=cmd, mode_id=mode_id)
        last_tick: ServoTickResult | None = None
        next_deadline = time.perf_counter()
        bridge_t0 = getattr(bridge, '_t0', None)
        cycle_healthy = True
        for sub in range(self.steps_per_action):
            if is_mock:
                now_arg: float | None = None
            elif bridge_t0 is not None and math.isfinite(float(bridge_t0)):
                now_arg = time.monotonic() - float(bridge_t0)
            else:
                if self._hw_mono_origin is None:
                    ts0 = float(sensor_cur.timestamp_s) if math.isfinite(float(sensor_cur.timestamp_s)) else 0.0
                    self._hw_mono_origin = (time.monotonic(), ts0)
                mono0, ts0 = self._hw_mono_origin
                now_arg = ts0 + (time.monotonic() - mono0)
            last_tick = self.compute_servo_command(sensor_cur, now_s=now_arg)
            if last_tick.safety.estop_active or (
                not is_mock
                and last_tick.safety.mode == 'soft_neutral_ramp'
                and SafetyFault.BUS_TIMEOUT in last_tick.safety.faults
            ):
                cycle_healthy = False
                bridge.emergency_stop()
            elif not last_tick.safety.ok:
                cycle_healthy = False
                bridge.write_targets(last_tick.servo_cmd_rad, last_tick.yaw_cmd_rad)
            else:
                bridge.write_targets(last_tick.servo_cmd_rad, last_tick.yaw_cmd_rad)
            sensor_cur = bridge.read_sensors()
            if cycle_healthy and sensor_cur.bus_ok:
                self.ingest_sensor(sensor_cur, is_reset=False)

            if recorder is not None:
                recorder.record(
                    timestamp_s=sensor_cur.timestamp_s,
                    sensor=sensor_cur,
                    servo_cmd_rad=last_tick.servo_cmd_rad,
                    yaw_cmd_rad=last_tick.yaw_cmd_rad,
                    cmd=self.cmd,
                    action=policy_res.physical_action,
                    est_pred=policy_res.est_pred.raw if policy_res.est_pred is not None else None,
                    policy_latency_ms=policy_res.latency_ms if sub == 0 else 0.0,
                    tick_latency_ms=last_tick.latency_ms,
                    safety_flags=int(last_tick.safety.faults),
                    estop=last_tick.safety.estop_active,
                )
            if sleep_realtime:
                next_deadline += self.sensor_dt
                remain = next_deadline - time.perf_counter()
                if remain > 0.0:
                    time.sleep(remain)

        if cycle_healthy:
            self.end_policy_step(cmd=self.cmd, mode_id=self.mode_id)
        assert last_tick is not None
        return policy_res, last_tick, sensor_cur
