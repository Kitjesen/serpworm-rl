//! Exact port of `SafetyFault`, `SafetyConfig`, `SafetyStatus`, and `SafetyGuard`
//! from `serpworm.deploy.policy_runtime`, plus `GenericSafetyGuard` for arbitrary N-DoF robots
//! (`unitree_go2`, `unitree_g1`, `franka_panda`, etc.) with zero heap allocations in hot ticks.

use std::time::Instant;

pub const MAX_MLP_OBS_DIM: usize = 1024;
pub const MAX_MLP_ACT_DIM: usize = 64;

#[allow(clippy::too_many_arguments)]
fn eval_sensor_age_monotonic(
    sensor_ts: f64,
    bus_ok: bool,
    finite_sensor: bool,
    dt_s: f64,
    now_s: Option<f64>,
    bus_timeout_s: f64,
    reject_future_ts: bool,
    last_valid_ts: &mut Option<f64>,
    last_advance_now_s: &mut Option<f64>,
    last_advance_rx: &mut Option<Instant>,
    stalled_dt_s: &mut f64,
) -> (f64, f64) {
    let rx_now = Instant::now();
    let cur_t = match (now_s, finite_sensor) {
        (Some(t), _) if t.is_finite() => t,
        (_, true) => sensor_ts,
        _ => 0.0,
    };
    let pos_dt = if dt_s.is_finite() && dt_s > 0.0 {
        dt_s
    } else {
        0.0
    };
    let mono_age = last_advance_rx
        .map(|t0| rx_now.duration_since(t0).as_secs_f64())
        .unwrap_or(0.0);

    let age = if let Some(explicit_now) = now_s {
        if bus_ok && finite_sensor {
            if reject_future_ts && explicit_now + 1e-9 < sensor_ts {
                *stalled_dt_s += pos_dt;
                let ref_t = last_valid_ts.unwrap_or(explicit_now);
                (bus_timeout_s + 1e-6)
                    .max((explicit_now - ref_t).abs())
                    .max(mono_age)
                    .max(*stalled_dt_s)
            } else if let Some(prev_t) = *last_valid_ts {
                if sensor_ts + 1e-9 < prev_t {
                    *stalled_dt_s += pos_dt;
                    (bus_timeout_s + 1e-6)
                        .max((prev_t - sensor_ts).abs())
                        .max(mono_age)
                        .max(*stalled_dt_s)
                } else {
                    let ts_age = (explicit_now - sensor_ts).max(0.0);
                    let strictly_advanced = sensor_ts > prev_t + 1e-9;
                    let init_same_ts = !strictly_advanced
                        && last_advance_now_s.is_none()
                        && (sensor_ts - prev_t).abs() <= 1e-9;
                    if (strictly_advanced || init_same_ts) && ts_age <= bus_timeout_s {
                        *last_valid_ts = Some(sensor_ts);
                        *last_advance_now_s = Some(explicit_now);
                        *last_advance_rx = Some(rx_now);
                        *stalled_dt_s = 0.0;
                        ts_age
                    } else {
                        *stalled_dt_s += pos_dt;
                        let adv_now_age = last_advance_now_s
                            .map(|t0| (explicit_now - t0).max(0.0))
                            .unwrap_or(0.0);
                        ts_age.max(adv_now_age).max(mono_age).max(*stalled_dt_s)
                    }
                }
            } else {
                let ts_age = (explicit_now - sensor_ts).max(0.0);
                if ts_age <= bus_timeout_s {
                    *last_valid_ts = Some(sensor_ts);
                    *last_advance_now_s = Some(explicit_now);
                    *last_advance_rx = Some(rx_now);
                    *stalled_dt_s = 0.0;
                } else {
                    *stalled_dt_s += pos_dt;
                }
                ts_age
            }
        } else {
            *stalled_dt_s += pos_dt;
            let ref_t = last_valid_ts.unwrap_or(cur_t);
            let adv_now_age = last_advance_now_s
                .map(|t0| (cur_t - t0).max(0.0))
                .unwrap_or(0.0);
            (bus_timeout_s + 1e-6)
                .max(cur_t - ref_t)
                .max(adv_now_age)
                .max(mono_age)
                .max(*stalled_dt_s)
        }
    } else if bus_ok && finite_sensor {
        match *last_valid_ts {
            Some(prev_t) => {
                if sensor_ts + 1e-9 < prev_t {
                    *stalled_dt_s += pos_dt;
                    (bus_timeout_s + 1e-6)
                        .max((prev_t - sensor_ts).abs())
                        .max(mono_age)
                        .max(*stalled_dt_s)
                } else if sensor_ts > prev_t + 1e-9 {
                    let gap = (sensor_ts - prev_t).max(0.0);
                    *last_valid_ts = Some(sensor_ts);
                    *last_advance_now_s = None;
                    *last_advance_rx = Some(rx_now);
                    *stalled_dt_s = 0.0;
                    gap
                } else {
                    // Frozen sensor timestamp without explicit clock: never refresh deadline.
                    *stalled_dt_s += pos_dt;
                    mono_age.max(*stalled_dt_s)
                }
            }
            None => {
                *last_valid_ts = Some(sensor_ts);
                *last_advance_now_s = None;
                *last_advance_rx = Some(rx_now);
                *stalled_dt_s = 0.0;
                0.0
            }
        }
    } else {
        *stalled_dt_s += pos_dt;
        let ref_t = last_valid_ts.unwrap_or(cur_t);
        (bus_timeout_s + 1e-6)
            .max(cur_t - ref_t)
            .max(mono_age)
            .max(*stalled_dt_s)
    };
    (cur_t, age)
}

/// Bitmask of active real-robot safety watchdog conditions (matches Python `SafetyFault`).
pub mod safety_fault {
    pub const NONE: u32 = 0;
    pub const JOINT_LIMIT: u32 = 1 << 0;
    pub const TILT: u32 = 1 << 1;
    pub const BUS_TIMEOUT: u32 = 1 << 2;
    pub const NONFINITE: u32 = 1 << 3;
    pub const MANUAL_ESTOP: u32 = 1 << 4;
    pub const COMMAND_CLAMPED: u32 = 1 << 5;
    pub const VEL_LIMIT: u32 = 1 << 6;
    pub const TORQUE_CLAMPED: u32 = 1 << 7;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeoutMode {
    HoldLastSafe = 0,
    SoftNeutralRamp = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyMode {
    Normal = 0,
    HoldLastSafe = 1,
    SoftNeutralRamp = 2,
}

impl SafetyMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SafetyMode::Normal => "normal",
            SafetyMode::HoldLastSafe => "hold_last_safe",
            SafetyMode::SoftNeutralRamp => "soft_neutral_ramp",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SensorReading {
    pub servo_rad: [f64; 10],
    pub yaw_rad: [f64; 4],
    pub gyro_rad_s: [f64; 3],
    pub proj_g: [f64; 3],
    pub timestamp_s: f64,
    pub bus_ok: bool,
}

impl Default for SensorReading {
    fn default() -> Self {
        Self {
            servo_rad: [std::f64::consts::FRAC_PI_2; 10],
            yaw_rad: [0.0; 4],
            gyro_rad_s: [0.0; 3],
            proj_g: [0.0, 0.0, -1.0],
            timestamp_s: 0.0,
            bus_ok: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyConfig {
    pub yaw_hard_limit_deg: f64,
    pub servo_min_deg: f64,
    pub servo_max_deg: f64,
    pub servo_neutral_deg: f64,
    pub min_upright_cos: f64,
    pub bus_timeout_s: f64,
    pub hard_timeout_s: f64,
    pub timeout_mode: TimeoutMode,
    pub neutral_ramp_rate_rad_s: f64,
    pub estop_on_joint_limit: bool,
    pub estop_on_tilt: bool,
    pub risk_damping_enabled: bool,
    pub risk_damping_threshold: f64,
    pub risk_damping_min_scale: f64,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            yaw_hard_limit_deg: 34.0,
            servo_min_deg: 0.0,
            servo_max_deg: 180.0,
            servo_neutral_deg: 90.0,
            min_upright_cos: 0.70,
            bus_timeout_s: 0.08,
            hard_timeout_s: 0.25,
            timeout_mode: TimeoutMode::SoftNeutralRamp,
            neutral_ramp_rate_rad_s: 1.5,
            estop_on_joint_limit: true,
            estop_on_tilt: true,
            risk_damping_enabled: false,
            risk_damping_threshold: 0.65,
            risk_damping_min_scale: 0.45,
        }
    }
}

impl SafetyConfig {
    #[inline]
    pub fn yaw_hard_limit_rad(&self) -> f64 {
        self.yaw_hard_limit_deg.to_radians()
    }
    #[inline]
    pub fn servo_min_rad(&self) -> f64 {
        self.servo_min_deg.to_radians()
    }
    #[inline]
    pub fn servo_max_rad(&self) -> f64 {
        self.servo_max_deg.to_radians()
    }
    #[inline]
    pub fn servo_neutral_rad(&self) -> f64 {
        self.servo_neutral_deg.to_radians()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyStatus {
    pub ok: bool,
    pub estop_active: bool,
    pub faults: u32,
    pub upright_cos: f64,
    pub max_abs_yaw_deg: f64,
    pub sensor_age_s: f64,
    pub mode: SafetyMode,
}

#[derive(Debug, Clone)]
pub struct SafetyGuard {
    pub cfg: SafetyConfig,
    pub estop_latched: bool,
    pub latched_faults: u32,
    last_valid_ts: Option<f64>,
    last_advance_now_s: Option<f64>,
    last_advance_rx: Option<Instant>,
    stalled_dt_s: f64,
    last_safe_servo: [f64; 10],
    last_safe_yaw: [f64; 4],
}

impl SafetyGuard {
    pub fn new(cfg: SafetyConfig) -> Self {
        let neutral = cfg.servo_neutral_rad();
        Self {
            cfg,
            estop_latched: false,
            latched_faults: safety_fault::NONE,
            last_valid_ts: None,
            last_advance_now_s: None,
            last_advance_rx: None,
            stalled_dt_s: 0.0,
            last_safe_servo: [neutral; 10],
            last_safe_yaw: [0.0; 4],
        }
    }

    pub fn reset(
        &mut self,
        servo_rad: Option<&[f64; 10]>,
        yaw_rad: Option<&[f64; 4]>,
        timestamp_s: Option<f64>,
    ) {
        // Preserve estop_latched and latched_faults across reset; require explicit clear_estop().
        self.last_valid_ts = timestamp_s.filter(|t| t.is_finite());
        self.last_advance_now_s = None;
        self.last_advance_rx = self.last_valid_ts.map(|_| Instant::now());
        self.stalled_dt_s = 0.0;
        let s_min = self.cfg.servo_min_rad();
        let s_max = self.cfg.servo_max_rad();
        let s_neu = self.cfg.servo_neutral_rad();
        let y_lim = self.cfg.yaw_hard_limit_rad();
        match servo_rad {
            Some(s) => {
                for i in 0..10 {
                    self.last_safe_servo[i] = s[i].clamp(s_min, s_max);
                }
            }
            None => self.last_safe_servo = [s_neu; 10],
        }
        match yaw_rad {
            Some(y) => {
                for i in 0..4 {
                    self.last_safe_yaw[i] = y[i].clamp(-y_lim, y_lim);
                }
            }
            None => self.last_safe_yaw = [0.0; 4],
        }
    }

    #[inline]
    pub fn trigger_manual_estop(&mut self) {
        self.estop_latched = true;
        self.latched_faults |= safety_fault::MANUAL_ESTOP;
    }

    #[inline]
    pub fn clear_estop(&mut self) {
        self.estop_latched = false;
        self.latched_faults = safety_fault::NONE;
        self.last_advance_now_s = None;
        self.last_advance_rx = None;
        self.stalled_dt_s = 0.0;
    }

    #[inline]
    fn step_toward_neutral(&mut self, dt_s: f64) -> ([f64; 10], [f64; 4]) {
        let max_step = self.cfg.neutral_ramp_rate_rad_s.max(0.05) * dt_s.max(1e-4);
        let s_neu = self.cfg.servo_neutral_rad();
        let s_min = self.cfg.servo_min_rad();
        let s_max = self.cfg.servo_max_rad();
        let y_lim = self.cfg.yaw_hard_limit_rad();

        let mut s_next = [0.0f64; 10];
        let mut y_next = [0.0f64; 4];
        for i in 0..10 {
            let delta = (s_neu - self.last_safe_servo[i]).clamp(-max_step, max_step);
            s_next[i] = (self.last_safe_servo[i] + delta).clamp(s_min, s_max);
        }
        for i in 0..4 {
            let delta = (0.0 - self.last_safe_yaw[i]).clamp(-max_step, max_step);
            y_next[i] = (self.last_safe_yaw[i] + delta).clamp(-y_lim, y_lim);
        }
        self.last_safe_servo = s_next;
        self.last_safe_yaw = y_next;
        (s_next, y_next)
    }

    /// Validate sensor health & clamp or override actuator targets safely (zero-allocation).
    pub fn filter_targets(
        &mut self,
        servo_target: &[f64; 10],
        yaw_target: &[f64; 4],
        sensor: &SensorReading,
        dt_s: f64,
        now_s: Option<f64>,
        proj_g_flu: Option<&[f64; 3]>,
    ) -> ([f64; 10], [f64; 4], SafetyStatus) {
        let mut faults = self.latched_faults;

        // 1. Non-finite protection on both sensors and commands
        let finite_sensor = sensor.servo_rad.iter().all(|v| v.is_finite())
            && sensor.yaw_rad.iter().all(|v| v.is_finite())
            && sensor.gyro_rad_s.iter().all(|v| v.is_finite())
            && sensor.proj_g.iter().all(|v| v.is_finite())
            && sensor.timestamp_s.is_finite()
            && now_s.is_none_or(|t| t.is_finite())
            && dt_s.is_finite();
        let finite_cmd =
            servo_target.iter().all(|v| v.is_finite()) && yaw_target.iter().all(|v| v.is_finite());
        if !(finite_sensor && finite_cmd) {
            faults |= safety_fault::NONFINITE;
            self.latched_faults |= safety_fault::NONFINITE;
            self.estop_latched = true;
        }

        // 2. Bus timeout check (monotonic receive clock; refresh only on strictly advancing timestamps)
        let (_, sensor_age_s) = eval_sensor_age_monotonic(
            sensor.timestamp_s,
            sensor.bus_ok,
            finite_sensor,
            dt_s,
            now_s,
            self.cfg.bus_timeout_s,
            true,
            &mut self.last_valid_ts,
            &mut self.last_advance_now_s,
            &mut self.last_advance_rx,
            &mut self.stalled_dt_s,
        );

        let bus_timeout = (!sensor.bus_ok) || (sensor_age_s > self.cfg.bus_timeout_s);
        if bus_timeout {
            faults |= safety_fault::BUS_TIMEOUT;
        }

        // 3. Tilt E-stop check (upright has proj_g_z ≈ -1.0 -> upright_cos = -proj_g_z)
        let g_vec = proj_g_flu.unwrap_or(&sensor.proj_g);
        let upright_cos = if g_vec[2].is_finite() { -g_vec[2] } else { -1.0 };
        if finite_sensor && self.cfg.estop_on_tilt && upright_cos < self.cfg.min_upright_cos {
            faults |= safety_fault::TILT;
            self.latched_faults |= safety_fault::TILT;
            self.estop_latched = true;
        }

        // 4. Measured hard yaw-joint limit check
        let max_abs_yaw_rad = if finite_sensor {
            sensor
                .yaw_rad
                .iter()
                .fold(0.0f64, |acc, &v| acc.max(v.abs()))
        } else {
            f64::INFINITY
        };
        let max_abs_yaw_deg = if max_abs_yaw_rad.is_finite() {
            max_abs_yaw_rad.to_degrees()
        } else {
            f64::INFINITY
        };
        if finite_sensor
            && self.cfg.estop_on_joint_limit
            && max_abs_yaw_rad > self.cfg.yaw_hard_limit_rad()
        {
            faults |= safety_fault::JOINT_LIMIT;
            self.latched_faults |= safety_fault::JOINT_LIMIT;
            self.estop_latched = true;
        }

        // 5. Output target mode selection
        let (s_out, y_out, mode) = if self.estop_latched {
            let (s, y) = self.step_toward_neutral(dt_s);
            (s, y, SafetyMode::SoftNeutralRamp)
        } else if bus_timeout {
            if self.cfg.timeout_mode == TimeoutMode::HoldLastSafe
                && sensor_age_s <= self.cfg.hard_timeout_s
            {
                (
                    self.last_safe_servo,
                    self.last_safe_yaw,
                    SafetyMode::HoldLastSafe,
                )
            } else {
                let (s, y) = self.step_toward_neutral(dt_s);
                (s, y, SafetyMode::SoftNeutralRamp)
            }
        } else {
            let s_min = self.cfg.servo_min_rad();
            let s_max = self.cfg.servo_max_rad();
            let y_lim = self.cfg.yaw_hard_limit_rad();
            let mut s = [0.0f64; 10];
            let mut y = [0.0f64; 4];
            let mut clamped = false;
            for i in 0..10 {
                s[i] = servo_target[i].clamp(s_min, s_max);
                if (s[i] - servo_target[i]).abs() > 1e-9 {
                    clamped = true;
                }
            }
            for i in 0..4 {
                y[i] = yaw_target[i].clamp(-y_lim, y_lim);
                if (y[i] - yaw_target[i]).abs() > 1e-9 {
                    clamped = true;
                }
            }
            if clamped {
                faults |= safety_fault::COMMAND_CLAMPED;
            }
            self.last_safe_servo = s;
            self.last_safe_yaw = y;
            (s, y, SafetyMode::Normal)
        };

        let critical_faults = faults & !safety_fault::COMMAND_CLAMPED;
        let status = SafetyStatus {
            ok: (critical_faults == safety_fault::NONE) && (!self.estop_latched),
            estop_active: self.estop_latched,
            faults,
            upright_cos,
            max_abs_yaw_deg,
            sensor_age_s,
            mode,
        };
        (s_out, y_out, status)
    }

    /// O(1) deterministic risk-gated action-damping multiplier in `[min_scale, 1.0]`.
    #[inline]
    pub fn compute_risk_scale(&self, risk: Option<&[f64]>) -> f64 {
        if !self.cfg.risk_damping_enabled {
            return 1.0;
        }
        let r = match risk {
            Some(v) if v.len() >= 3 => v,
            _ => return 1.0,
        };
        let peak = r[0].max(r[2]); // max(wall_force_norm, clearance_risk)
        let thresh = self.cfg.risk_damping_threshold;
        if peak <= thresh {
            return 1.0;
        }
        let frac = ((peak - thresh) / (1.0 - thresh).max(1e-6)).min(1.0);
        let min_s = self.cfg.risk_damping_min_scale.clamp(0.05, 1.0);
        1.0 - frac * (1.0 - min_s)
    }
}

// ---------------------------------------------------------------------------
// Generic N-DoF Safety Watchdog & PD Torque Clamp (Go2 / G1 / Franka / etc.)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct GenericSafetyConfig {
    pub act_dim: usize,
    pub q_default: [f64; MAX_MLP_ACT_DIM],
    pub q_min: [f64; MAX_MLP_ACT_DIM],
    pub q_max: [f64; MAX_MLP_ACT_DIM],
    pub qd_max: [f64; MAX_MLP_ACT_DIM],
    pub kp: [f64; MAX_MLP_ACT_DIM],
    pub kd: [f64; MAX_MLP_ACT_DIM],
    pub tau_max: [f64; MAX_MLP_ACT_DIM],
    pub omega_max: [f64; MAX_MLP_ACT_DIM],
    pub min_upright_cos: f64,
    pub bus_timeout_s: f64,
    pub hard_timeout_s: f64,
    pub timeout_mode: TimeoutMode,
    pub neutral_ramp_rate_rad_s: f64,
    pub estop_on_joint_limit: bool,
    pub estop_on_tilt: bool,
    pub estop_on_vel_limit: bool,
    pub clamp_q_target: bool,
    pub estop_damping_only: bool,
}

impl GenericSafetyConfig {
    pub fn default_for_dof(act_dim: usize) -> Self {
        let n = act_dim.clamp(1, MAX_MLP_ACT_DIM);
        Self {
            act_dim: n,
            q_default: [0.0; MAX_MLP_ACT_DIM],
            q_min: [-std::f64::consts::PI; MAX_MLP_ACT_DIM],
            q_max: [std::f64::consts::PI; MAX_MLP_ACT_DIM],
            qd_max: [0.0; MAX_MLP_ACT_DIM],
            kp: [25.0; MAX_MLP_ACT_DIM],
            kd: [0.5; MAX_MLP_ACT_DIM],
            tau_max: [40.0; MAX_MLP_ACT_DIM],
            omega_max: [0.0; MAX_MLP_ACT_DIM],
            min_upright_cos: 0.50,
            bus_timeout_s: 0.08,
            hard_timeout_s: 0.25,
            timeout_mode: TimeoutMode::SoftNeutralRamp,
            neutral_ramp_rate_rad_s: 2.0,
            estop_on_joint_limit: true,
            estop_on_tilt: true,
            estop_on_vel_limit: false,
            clamp_q_target: true,
            estop_damping_only: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GenericSafetyStatus {
    pub ok: bool,
    pub estop_active: bool,
    pub faults: u32,
    pub upright_cos: f64,
    pub max_joint_excess_rad: f64,
    pub sensor_age_s: f64,
    pub mode: SafetyMode,
}

#[derive(Debug, Clone)]
pub struct GenericSafetyGuard {
    pub cfg: GenericSafetyConfig,
    pub estop_latched: bool,
    pub latched_faults: u32,
    last_valid_ts: Option<f64>,
    last_advance_now_s: Option<f64>,
    last_advance_rx: Option<Instant>,
    stalled_dt_s: f64,
    last_safe_q: [f64; MAX_MLP_ACT_DIM],
}

impl GenericSafetyGuard {
    pub fn new(cfg: GenericSafetyConfig) -> Self {
        let mut last_safe_q = [0.0; MAX_MLP_ACT_DIM];
        let n = cfg.act_dim.min(MAX_MLP_ACT_DIM);
        for i in 0..n {
            last_safe_q[i] = cfg.q_default[i].clamp(cfg.q_min[i], cfg.q_max[i]);
        }
        Self {
            cfg,
            estop_latched: false,
            latched_faults: safety_fault::NONE,
            last_valid_ts: None,
            last_advance_now_s: None,
            last_advance_rx: None,
            stalled_dt_s: 0.0,
            last_safe_q,
        }
    }

    pub fn reset(&mut self, q_init: Option<&[f64]>, timestamp_s: Option<f64>) {
        // Preserve estop_latched and latched_faults across reset; require explicit clear_estop().
        self.last_valid_ts = timestamp_s.filter(|t| t.is_finite());
        self.last_advance_now_s = None;
        self.last_advance_rx = self.last_valid_ts.map(|_| Instant::now());
        self.stalled_dt_s = 0.0;
        let n = self.cfg.act_dim.min(MAX_MLP_ACT_DIM);
        match q_init {
            Some(q) if q.len() >= n => {
                for i in 0..n {
                    let v = if q[i].is_finite() {
                        q[i]
                    } else {
                        self.cfg.q_default[i]
                    };
                    self.last_safe_q[i] = v.clamp(self.cfg.q_min[i], self.cfg.q_max[i]);
                }
            }
            _ => {
                for i in 0..n {
                    self.last_safe_q[i] = self.cfg.q_default[i].clamp(self.cfg.q_min[i], self.cfg.q_max[i]);
                }
            }
        }
    }

    #[inline]
    pub fn trigger_manual_estop(&mut self) {
        self.estop_latched = true;
        self.latched_faults |= safety_fault::MANUAL_ESTOP;
    }

    #[inline]
    pub fn clear_estop(&mut self) {
        self.estop_latched = false;
        self.latched_faults = safety_fault::NONE;
        self.last_advance_now_s = None;
        self.last_advance_rx = None;
        self.stalled_dt_s = 0.0;
    }

    #[inline]
    fn step_toward_default(&mut self, dt_s: f64, out_q: &mut [f64]) {
        let n = self.cfg.act_dim.min(MAX_MLP_ACT_DIM);
        let max_step = self.cfg.neutral_ramp_rate_rad_s.max(0.05) * dt_s.max(1e-4);
        for i in 0..n {
            let delta = (self.cfg.q_default[i] - self.last_safe_q[i]).clamp(-max_step, max_step);
            let q_next = (self.last_safe_q[i] + delta).clamp(self.cfg.q_min[i], self.cfg.q_max[i]);
            self.last_safe_q[i] = q_next;
            out_q[i] = q_next;
        }
    }

    /// Validate N-DoF sensor health, filter joint targets, and compute speed-derated PD torques
    /// with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn filter_and_compute_pd(
        &mut self,
        q_des: &[f64],
        q_meas: &[f64],
        qd_meas: &[f64],
        proj_g_z: f64,
        timestamp_s: f64,
        dt_s: f64,
        now_s: Option<f64>,
        bus_ok: bool,
        extra_nonfinite: bool,
        q_target_out: &mut [f64],
        tau_cmd_out: &mut [f64],
    ) -> GenericSafetyStatus {
        let n = self.cfg.act_dim.min(MAX_MLP_ACT_DIM);
        assert!(q_des.len() >= n, "q_des shorter than act_dim");
        assert!(q_meas.len() >= n, "q_meas shorter than act_dim");
        assert!(qd_meas.len() >= n, "qd_meas shorter than act_dim");
        assert!(q_target_out.len() >= n, "q_target_out shorter than act_dim");
        assert!(tau_cmd_out.len() >= n, "tau_cmd_out shorter than act_dim");

        let mut faults = self.latched_faults;

        // 1. Non-finite protection on sensors, timestamps, observations, and targets
        let finite_sensor = q_meas[..n].iter().all(|v| v.is_finite())
            && qd_meas[..n].iter().all(|v| v.is_finite())
            && proj_g_z.is_finite()
            && timestamp_s.is_finite()
            && dt_s.is_finite()
            && now_s.is_none_or(|t| t.is_finite());
        let finite_cmd = (!extra_nonfinite) && q_des[..n].iter().all(|v| v.is_finite());
        if !(finite_sensor && finite_cmd) {
            faults |= safety_fault::NONFINITE;
            self.latched_faults |= safety_fault::NONFINITE;
            self.estop_latched = true;
        }

        // 2. Bus / sensor timeout watchdog (monotonic receive clock; refresh only on strictly advancing timestamps)
        let (_, sensor_age_s) = eval_sensor_age_monotonic(
            timestamp_s,
            bus_ok,
            finite_sensor,
            dt_s,
            now_s,
            self.cfg.bus_timeout_s,
            false,
            &mut self.last_valid_ts,
            &mut self.last_advance_now_s,
            &mut self.last_advance_rx,
            &mut self.stalled_dt_s,
        );

        let bus_timeout = (!bus_ok) || (sensor_age_s > self.cfg.bus_timeout_s);
        if bus_timeout {
            faults |= safety_fault::BUS_TIMEOUT;
        }

        // 3. Tilt E-stop check (upright body has proj_g_z ≈ -1.0 -> upright_cos = -proj_g_z)
        let upright_cos = if proj_g_z.is_finite() { -proj_g_z } else { -1.0 };
        if finite_sensor && self.cfg.estop_on_tilt && upright_cos < self.cfg.min_upright_cos {
            faults |= safety_fault::TILT;
            self.latched_faults |= safety_fault::TILT;
            self.estop_latched = true;
        }

        // 4. Hard measured joint-limit check across all N DoFs
        let max_joint_excess_rad = if finite_sensor {
            let mut max_ex = 0.0f64;
            for i in 0..n {
                let lo_ex = (self.cfg.q_min[i] - q_meas[i]).max(0.0);
                let hi_ex = (q_meas[i] - self.cfg.q_max[i]).max(0.0);
                max_ex = max_ex.max(lo_ex.max(hi_ex));
            }
            max_ex
        } else {
            f64::INFINITY
        };
        if finite_sensor && self.cfg.estop_on_joint_limit && max_joint_excess_rad > 0.0 {
            faults |= safety_fault::JOINT_LIMIT;
            self.latched_faults |= safety_fault::JOINT_LIMIT;
            self.estop_latched = true;
        }

        // 5. Optional measured joint velocity limit check
        if finite_sensor && self.cfg.estop_on_vel_limit {
            let mut vel_exceeded = false;
            for i in 0..n {
                let lim = self.cfg.qd_max[i];
                if lim > 0.0 && qd_meas[i].abs() > lim {
                    vel_exceeded = true;
                    break;
                }
            }
            if vel_exceeded {
                faults |= safety_fault::VEL_LIMIT;
                self.latched_faults |= safety_fault::VEL_LIMIT;
                self.estop_latched = true;
            }
        }

        // 6. Output target mode selection
        let mode = if self.estop_latched {
            self.step_toward_default(dt_s, q_target_out);
            SafetyMode::SoftNeutralRamp
        } else if bus_timeout {
            if self.cfg.timeout_mode == TimeoutMode::HoldLastSafe
                && sensor_age_s <= self.cfg.hard_timeout_s
            {
                q_target_out[..n].copy_from_slice(&self.last_safe_q[..n]);
                SafetyMode::HoldLastSafe
            } else {
                self.step_toward_default(dt_s, q_target_out);
                SafetyMode::SoftNeutralRamp
            }
        } else {
            let mut clamped = false;
            for i in 0..n {
                let q_out = if self.cfg.clamp_q_target {
                    let c = q_des[i].clamp(self.cfg.q_min[i], self.cfg.q_max[i]);
                    if (c - q_des[i]).abs() > 1e-9 {
                        clamped = true;
                    }
                    c
                } else {
                    q_des[i]
                };
                q_target_out[i] = q_out;
                self.last_safe_q[i] = q_out.clamp(self.cfg.q_min[i], self.cfg.q_max[i]);
            }
            if clamped {
                faults |= safety_fault::COMMAND_CLAMPED;
            }
            SafetyMode::Normal
        };

        // 7. Speed-derated PD torque control law with hard torque clamp
        if !finite_sensor {
            tau_cmd_out[..n].fill(0.0);
        } else {
            let mut torque_clamped = false;
            for i in 0..n {
                let tau_pd = if self.estop_latched && self.cfg.estop_damping_only {
                    -self.cfg.kd[i] * qd_meas[i]
                } else {
                    self.cfg.kp[i] * (q_target_out[i] - q_meas[i]) - self.cfg.kd[i] * qd_meas[i]
                };
                let tmax = self.cfg.tau_max[i].max(0.0);
                let wmax = self.cfg.omega_max[i];
                let tcap = if wmax > 0.0 && tau_pd * qd_meas[i] > 0.0 {
                    tmax * (1.0 - qd_meas[i].abs() / wmax).clamp(0.0, 1.0)
                } else {
                    tmax
                };
                let tau_c = tau_pd.clamp(-tcap, tcap);
                if (tau_c - tau_pd).abs() > 1e-9 {
                    torque_clamped = true;
                }
                tau_cmd_out[i] = tau_c;
            }
            if torque_clamped {
                faults |= safety_fault::TORQUE_CLAMPED;
            }
        }

        let critical_faults =
            faults & !(safety_fault::COMMAND_CLAMPED | safety_fault::TORQUE_CLAMPED);
        GenericSafetyStatus {
            ok: (critical_faults == safety_fault::NONE) && (!self.estop_latched),
            estop_active: self.estop_latched,
            faults,
            upright_cos,
            max_joint_excess_rad,
            sensor_age_s,
            mode,
        }
    }
}

// ---------------------------------------------------------------------------
// Native PA12 v2 17-DoF (12 Tendon + 5 Yaw) Safety Watchdog
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct V2SensorReading {
    pub servo_rad: [f64; 12],
    pub yaw_rad: [f64; 5],
    pub gyro_rad_s: [f64; 3],
    pub proj_g: [f64; 3],
    pub timestamp_s: f64,
    pub bus_ok: bool,
}

impl Default for V2SensorReading {
    fn default() -> Self {
        Self {
            servo_rad: [std::f64::consts::FRAC_PI_2; 12],
            yaw_rad: [0.0; 5],
            gyro_rad_s: [0.0; 3],
            proj_g: [0.0, 0.0, -1.0],
            timestamp_s: 0.0,
            bus_ok: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct V2SafetyConfig {
    pub yaw_hard_limit_deg: f64,
    pub servo_min_deg: f64,
    pub servo_max_deg: f64,
    pub servo_neutral_deg: f64,
    pub min_upright_cos: f64,
    pub bus_timeout_s: f64,
    pub hard_timeout_s: f64,
    pub timeout_mode: TimeoutMode,
    pub neutral_ramp_rate_rad_s: f64,
    pub estop_on_joint_limit: bool,
    pub estop_on_tilt: bool,
    pub estop_on_hard_timeout: bool,
    pub soft_start_s: f64,
}

impl V2SafetyConfig {
    pub fn pa12_v2_default() -> Self {
        Self {
            yaw_hard_limit_deg: 35.0,
            servo_min_deg: 26.0,
            servo_max_deg: 154.0,
            servo_neutral_deg: 90.0,
            min_upright_cos: 0.35,
            bus_timeout_s: 0.08,
            hard_timeout_s: 0.25,
            timeout_mode: TimeoutMode::SoftNeutralRamp,
            neutral_ramp_rate_rad_s: 1.5,
            estop_on_joint_limit: true,
            estop_on_tilt: true,
            estop_on_hard_timeout: true,
            soft_start_s: 0.0,
        }
    }

    pub fn from_safety_config(s: &SafetyConfig, estop_on_hard_timeout: bool) -> Self {
        Self {
            yaw_hard_limit_deg: s.yaw_hard_limit_deg,
            servo_min_deg: s.servo_min_deg,
            servo_max_deg: s.servo_max_deg,
            servo_neutral_deg: s.servo_neutral_deg,
            min_upright_cos: s.min_upright_cos,
            bus_timeout_s: s.bus_timeout_s,
            hard_timeout_s: s.hard_timeout_s,
            timeout_mode: s.timeout_mode,
            neutral_ramp_rate_rad_s: s.neutral_ramp_rate_rad_s,
            estop_on_joint_limit: s.estop_on_joint_limit,
            estop_on_tilt: s.estop_on_tilt,
            estop_on_hard_timeout,
            soft_start_s: 0.0,
        }
    }

    #[inline]
    pub fn yaw_hard_limit_rad(&self) -> f64 {
        self.yaw_hard_limit_deg.to_radians()
    }
    #[inline]
    pub fn servo_min_rad(&self) -> f64 {
        self.servo_min_deg.to_radians()
    }
    #[inline]
    pub fn servo_max_rad(&self) -> f64 {
        self.servo_max_deg.to_radians()
    }
    #[inline]
    pub fn servo_neutral_rad(&self) -> f64 {
        self.servo_neutral_deg.to_radians()
    }
}

impl Default for V2SafetyConfig {
    fn default() -> Self {
        Self::pa12_v2_default()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct V2SafetyStatus {
    pub ok: bool,
    pub estop_active: bool,
    pub faults: u32,
    pub upright_cos: f64,
    pub max_abs_yaw_deg: f64,
    pub sensor_age_s: f64,
    pub mode: SafetyMode,
    pub soft_start_scale: f64,
}

#[derive(Debug, Clone)]
pub struct V2SafetyGuard {
    pub cfg: V2SafetyConfig,
    pub estop_latched: bool,
    pub latched_faults: u32,
    last_valid_ts: Option<f64>,
    last_advance_now_s: Option<f64>,
    last_advance_rx: Option<Instant>,
    stalled_dt_s: f64,
    last_safe_servo: [f64; 12],
    last_safe_yaw: [f64; 5],
    soft_start_servo: [f64; 12],
    soft_start_yaw: [f64; 5],
    soft_start_origin_ts: Option<f64>,
}

impl V2SafetyGuard {
    pub fn new(cfg: V2SafetyConfig) -> Self {
        let neutral = cfg.servo_neutral_rad();
        Self {
            cfg,
            estop_latched: false,
            latched_faults: safety_fault::NONE,
            last_valid_ts: None,
            last_advance_now_s: None,
            last_advance_rx: None,
            stalled_dt_s: 0.0,
            last_safe_servo: [neutral; 12],
            last_safe_yaw: [0.0; 5],
            soft_start_servo: [neutral; 12],
            soft_start_yaw: [0.0; 5],
            soft_start_origin_ts: None,
        }
    }

    pub fn reset(
        &mut self,
        servo_rad: Option<&[f64; 12]>,
        yaw_rad: Option<&[f64; 5]>,
        timestamp_s: Option<f64>,
    ) {
        let ss = self.cfg.soft_start_s;
        self.reset_with_soft_start(servo_rad, yaw_rad, timestamp_s, ss);
    }

    pub fn reset_with_soft_start(
        &mut self,
        servo_rad: Option<&[f64; 12]>,
        yaw_rad: Option<&[f64; 5]>,
        timestamp_s: Option<f64>,
        soft_start_s: f64,
    ) {
        // Preserve estop_latched and latched_faults across init/reset; require explicit clear_estop().
        self.last_valid_ts = timestamp_s.filter(|t| t.is_finite());
        self.last_advance_now_s = None;
        self.last_advance_rx = self.last_valid_ts.map(|_| Instant::now());
        self.stalled_dt_s = 0.0;
        self.cfg.soft_start_s = soft_start_s.max(0.0);
        self.soft_start_origin_ts = if self.cfg.soft_start_s > 0.0 {
            self.last_valid_ts
        } else {
            None
        };
        let s_min = self.cfg.servo_min_rad();
        let s_max = self.cfg.servo_max_rad();
        let s_neu = self.cfg.servo_neutral_rad();
        let y_lim = self.cfg.yaw_hard_limit_rad();
        match servo_rad {
            Some(s) => {
                for i in 0..12 {
                    let v = if s[i].is_finite() {
                        s[i].clamp(s_min, s_max)
                    } else {
                        s_neu
                    };
                    self.last_safe_servo[i] = v;
                    self.soft_start_servo[i] = v;
                }
            }
            None => {
                self.last_safe_servo = [s_neu; 12];
                self.soft_start_servo = [s_neu; 12];
            }
        }
        match yaw_rad {
            Some(y) => {
                for j in 0..5 {
                    let v = if y[j].is_finite() {
                        y[j].clamp(-y_lim, y_lim)
                    } else {
                        0.0
                    };
                    self.last_safe_yaw[j] = v;
                    self.soft_start_yaw[j] = v;
                }
            }
            None => {
                self.last_safe_yaw = [0.0; 5];
                self.soft_start_yaw = [0.0; 5];
            }
        }
    }

    #[inline]
    pub fn trigger_manual_estop(&mut self) {
        self.estop_latched = true;
        self.latched_faults |= safety_fault::MANUAL_ESTOP;
    }

    #[inline]
    pub fn clear_estop(&mut self) {
        self.estop_latched = false;
        self.latched_faults = safety_fault::NONE;
        self.last_advance_now_s = None;
        self.last_advance_rx = None;
        self.stalled_dt_s = 0.0;
    }

    #[inline]
    pub fn latch_nonfinite(&mut self) {
        self.estop_latched = true;
        self.latched_faults |= safety_fault::NONFINITE;
    }

    #[inline]
    pub fn sync_last_safe(&mut self, servo_rad: &[f64; 12], yaw_rad: &[f64; 5]) {
        let s_min = self.cfg.servo_min_rad();
        let s_max = self.cfg.servo_max_rad();
        let s_neu = self.cfg.servo_neutral_rad();
        let y_lim = self.cfg.yaw_hard_limit_rad();
        for i in 0..12 {
            self.last_safe_servo[i] = if servo_rad[i].is_finite() {
                servo_rad[i].clamp(s_min, s_max)
            } else {
                s_neu
            };
        }
        for j in 0..5 {
            self.last_safe_yaw[j] = if yaw_rad[j].is_finite() {
                yaw_rad[j].clamp(-y_lim, y_lim)
            } else {
                0.0
            };
        }
    }

    pub fn restart_soft_start(
        &mut self,
        servo_rad: &[f64; 12],
        yaw_rad: &[f64; 5],
        origin_ts: Option<f64>,
    ) {
        self.sync_last_safe(servo_rad, yaw_rad);
        self.soft_start_servo = self.last_safe_servo;
        self.soft_start_yaw = self.last_safe_yaw;
        self.soft_start_origin_ts = if self.cfg.soft_start_s > 1e-6 {
            origin_ts.filter(|t| t.is_finite())
        } else {
            None
        };
    }

    pub fn step_nonfinite_fallback(
        &mut self,
        dt_s: f64,
        upright_cos: f64,
        max_abs_yaw_deg: f64,
        sensor_age_s: f64,
        soft_start_scale: f64,
    ) -> ([f64; 12], [f64; 5], V2SafetyStatus) {
        self.latch_nonfinite();
        let (s, y) = self.step_toward_neutral(dt_s);
        let status = V2SafetyStatus {
            ok: false,
            estop_active: true,
            faults: self.latched_faults,
            upright_cos,
            max_abs_yaw_deg,
            sensor_age_s,
            mode: SafetyMode::SoftNeutralRamp,
            soft_start_scale,
        };
        (s, y, status)
    }

    pub fn step_missing_clock_fallback(&mut self, dt_s: f64) -> ([f64; 12], [f64; 5], V2SafetyStatus) {
        let (s, y) = self.step_toward_neutral(dt_s);
        let status = V2SafetyStatus {
            ok: false,
            estop_active: self.estop_latched,
            faults: self.latched_faults | safety_fault::BUS_TIMEOUT,
            upright_cos: 0.0,
            max_abs_yaw_deg: 0.0,
            sensor_age_s: f64::INFINITY,
            mode: SafetyMode::SoftNeutralRamp,
            soft_start_scale: 0.0,
        };
        (s, y, status)
    }

    #[inline]
    fn step_toward_neutral(&mut self, dt_s: f64) -> ([f64; 12], [f64; 5]) {
        let max_step = self.cfg.neutral_ramp_rate_rad_s.max(0.05) * dt_s.max(1e-4);
        let s_neu = self.cfg.servo_neutral_rad();
        let s_min = self.cfg.servo_min_rad();
        let s_max = self.cfg.servo_max_rad();
        let y_lim = self.cfg.yaw_hard_limit_rad();

        let mut s_next = [0.0f64; 12];
        let mut y_next = [0.0f64; 5];
        for i in 0..12 {
            let delta = (s_neu - self.last_safe_servo[i]).clamp(-max_step, max_step);
            s_next[i] = (self.last_safe_servo[i] + delta).clamp(s_min, s_max);
        }
        for j in 0..5 {
            let delta = (0.0 - self.last_safe_yaw[j]).clamp(-max_step, max_step);
            y_next[j] = (self.last_safe_yaw[j] + delta).clamp(-y_lim, y_lim);
        }
        self.last_safe_servo = s_next;
        self.last_safe_yaw = y_next;
        (s_next, y_next)
    }

    pub fn filter_targets(
        &mut self,
        servo_target: &[f64; 12],
        yaw_target: &[f64; 5],
        sensor: &V2SensorReading,
        dt_s: f64,
        now_s: Option<f64>,
        proj_g_flu: Option<&[f64; 3]>,
    ) -> ([f64; 12], [f64; 5], V2SafetyStatus) {
        let mut faults = self.latched_faults;

        // 1. Non-finite protection on sensors, timestamps, dt_s, and commands
        let finite_sensor = sensor.servo_rad.iter().all(|v| v.is_finite())
            && sensor.yaw_rad.iter().all(|v| v.is_finite())
            && sensor.gyro_rad_s.iter().all(|v| v.is_finite())
            && sensor.proj_g.iter().all(|v| v.is_finite())
            && sensor.timestamp_s.is_finite()
            && dt_s.is_finite()
            && now_s.is_none_or(|t| t.is_finite());
        let finite_cmd =
            servo_target.iter().all(|v| v.is_finite()) && yaw_target.iter().all(|v| v.is_finite());
        if !(finite_sensor && finite_cmd) {
            faults |= safety_fault::NONFINITE;
            self.latched_faults |= safety_fault::NONFINITE;
            self.estop_latched = true;
        }

        // 2. Bus timeout check (monotonic receive clock; refresh only on strictly advancing timestamps)
        let (cur_t, sensor_age_s) = eval_sensor_age_monotonic(
            sensor.timestamp_s,
            sensor.bus_ok,
            finite_sensor,
            dt_s,
            now_s,
            self.cfg.bus_timeout_s,
            true,
            &mut self.last_valid_ts,
            &mut self.last_advance_now_s,
            &mut self.last_advance_rx,
            &mut self.stalled_dt_s,
        );

        let bus_timeout = (!sensor.bus_ok) || (sensor_age_s > self.cfg.bus_timeout_s);
        if bus_timeout {
            faults |= safety_fault::BUS_TIMEOUT;
            if self.cfg.estop_on_hard_timeout && sensor_age_s > self.cfg.hard_timeout_s {
                self.latched_faults |= safety_fault::BUS_TIMEOUT;
                self.estop_latched = true;
            }
        }

        // 3. Tilt E-stop check
        let g_vec = proj_g_flu.unwrap_or(&sensor.proj_g);
        let upright_cos = if g_vec[2].is_finite() { -g_vec[2] } else { -1.0 };
        if finite_sensor && self.cfg.estop_on_tilt && upright_cos < self.cfg.min_upright_cos {
            faults |= safety_fault::TILT;
            self.latched_faults |= safety_fault::TILT;
            self.estop_latched = true;
        }

        // 4. Hard yaw joint limit check across 5 inter-segment joints
        let max_abs_yaw_rad = if finite_sensor {
            sensor.yaw_rad.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()))
        } else {
            f64::INFINITY
        };
        let max_abs_yaw_deg = if max_abs_yaw_rad.is_finite() {
            max_abs_yaw_rad.to_degrees()
        } else {
            f64::INFINITY
        };
        if finite_sensor
            && self.cfg.estop_on_joint_limit
            && max_abs_yaw_rad > self.cfg.yaw_hard_limit_rad()
        {
            faults |= safety_fault::JOINT_LIMIT;
            self.latched_faults |= safety_fault::JOINT_LIMIT;
            self.estop_latched = true;
        }

        // 5. Optional soft-start linear homing blend from initial pose
        let soft_start_scale = if self.cfg.soft_start_s > 1e-6 && finite_sensor {
            let t0 = *self.soft_start_origin_ts.get_or_insert(cur_t);
            ((cur_t - t0).max(0.0) / self.cfg.soft_start_s).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // 6. Mode selection
        let (s_out, y_out, mode) = if self.estop_latched {
            let (s, y) = self.step_toward_neutral(dt_s);
            (s, y, SafetyMode::SoftNeutralRamp)
        } else if bus_timeout {
            if self.cfg.timeout_mode == TimeoutMode::HoldLastSafe
                && sensor_age_s <= self.cfg.hard_timeout_s
            {
                (
                    self.last_safe_servo,
                    self.last_safe_yaw,
                    SafetyMode::HoldLastSafe,
                )
            } else {
                let (s, y) = self.step_toward_neutral(dt_s);
                (s, y, SafetyMode::SoftNeutralRamp)
            }
        } else {
            let s_min = self.cfg.servo_min_rad();
            let s_max = self.cfg.servo_max_rad();
            let y_lim = self.cfg.yaw_hard_limit_rad();
            let mut s = [0.0f64; 12];
            let mut y = [0.0f64; 5];
            let mut clamped = false;
            for i in 0..12 {
                let req = self.soft_start_servo[i]
                    + soft_start_scale * (servo_target[i] - self.soft_start_servo[i]);
                s[i] = req.clamp(s_min, s_max);
                if (s[i] - req).abs() > 1e-9 {
                    clamped = true;
                }
            }
            for j in 0..5 {
                let req = self.soft_start_yaw[j]
                    + soft_start_scale * (yaw_target[j] - self.soft_start_yaw[j]);
                y[j] = req.clamp(-y_lim, y_lim);
                if (y[j] - req).abs() > 1e-9 {
                    clamped = true;
                }
            }
            if clamped {
                faults |= safety_fault::COMMAND_CLAMPED;
            }
            self.last_safe_servo = s;
            self.last_safe_yaw = y;
            (s, y, SafetyMode::Normal)
        };

        let critical_faults = faults & !safety_fault::COMMAND_CLAMPED;
        let status = V2SafetyStatus {
            ok: (critical_faults == safety_fault::NONE) && (!self.estop_latched),
            estop_active: self.estop_latched,
            faults,
            upright_cos,
            max_abs_yaw_deg,
            sensor_age_s,
            mode,
            soft_start_scale,
        };
        (s_out, y_out, status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn test_v2_reset_preserves_latched_manual_estop() {
        let mut guard = V2SafetyGuard::new(V2SafetyConfig::pa12_v2_default());
        guard.trigger_manual_estop();
        assert!(guard.estop_latched);
        assert_ne!(guard.latched_faults & safety_fault::MANUAL_ESTOP, 0);

        let s = V2SensorReading::default();
        guard.reset_with_soft_start(Some(&s.servo_rad), Some(&s.yaw_rad), Some(0.0), 0.5);
        assert!(guard.estop_latched, "reset_with_soft_start must preserve estop_latched");
        assert_ne!(guard.latched_faults & safety_fault::MANUAL_ESTOP, 0);

        let (_, _, st) = guard.filter_targets(&s.servo_rad, &s.yaw_rad, &s, 0.02, Some(0.02), None);
        assert!(!st.ok);
        assert!(st.estop_active);
        assert_ne!(st.faults & safety_fault::MANUAL_ESTOP, 0);

        guard.clear_estop();
        assert!(!guard.estop_latched);
        assert_eq!(guard.latched_faults, safety_fault::NONE);
        let mut s_ok = s;
        s_ok.timestamp_s = 0.04;
        let (_, _, st_ok) = guard.filter_targets(&s_ok.servo_rad, &s_ok.yaw_rad, &s_ok, 0.02, Some(0.04), None);
        assert!(st_ok.ok && !st_ok.estop_active);
    }

    #[test]
    fn test_v2_frozen_sensor_timestamp_triggers_watchdog_without_now_s() {
        let mut guard = V2SafetyGuard::new(V2SafetyConfig::pa12_v2_default());
        let mut s_frozen = V2SensorReading::default();
        s_frozen.timestamp_s = 1.0;
        s_frozen.bus_ok = true;

        // First sample seeds timestamp & receive clock
        let (_, _, st0) = guard.filter_targets(&s_frozen.servo_rad, &s_frozen.yaw_rad, &s_frozen, 0.02, None, None);
        assert!(st0.ok);

        // Repeated identical timestamps must accumulate stalled time and trip timeout + hard E-stop
        let mut saw_timeout = false;
        let mut saw_estop = false;
        for _ in 0..20 {
            let (_, _, st) = guard.filter_targets(&s_frozen.servo_rad, &s_frozen.yaw_rad, &s_frozen, 0.02, None, None);
            if (st.faults & safety_fault::BUS_TIMEOUT) != 0 {
                saw_timeout = true;
            }
            if st.estop_active {
                saw_estop = true;
                break;
            }
        }
        assert!(saw_timeout, "frozen timestamp with now_s=None must trip BUS_TIMEOUT");
        assert!(saw_estop, "frozen timestamp with now_s=None must latch hard-timeout E-stop");

        // Wall-clock monotonic check also catches frozen explicit now_s + frozen timestamp_s
        guard.clear_estop();
        let mut s2 = V2SensorReading::default();
        s2.timestamp_s = 2.0;
        let (_, _, st_adv) = guard.filter_targets(&s2.servo_rad, &s2.yaw_rad, &s2, 0.02, Some(2.0), None);
        assert!(st_adv.ok);
        thread::sleep(Duration::from_millis(95));
        let (_, _, st_wall) = guard.filter_targets(&s2.servo_rad, &s2.yaw_rad, &s2, 0.0, Some(2.0), None);
        assert!(!st_wall.ok);
        assert_ne!(st_wall.faults & safety_fault::BUS_TIMEOUT, 0);
    }

    #[test]
    fn test_v1_and_generic_reset_preserve_estop_and_catch_frozen_ts() {
        let mut sg = SafetyGuard::new(SafetyConfig::default());
        sg.trigger_manual_estop();
        sg.reset(None, None, Some(0.0));
        assert!(sg.estop_latched);
        sg.clear_estop();
        let mut s1 = SensorReading::default();
        s1.timestamp_s = 0.02;
        assert!(sg.filter_targets(&s1.servo_rad, &s1.yaw_rad, &s1, 0.02, None, None).2.ok);
        let mut timed_out = false;
        for _ in 0..8 {
            if (sg.filter_targets(&s1.servo_rad, &s1.yaw_rad, &s1, 0.02, None, None).2.faults
                & safety_fault::BUS_TIMEOUT)
                != 0
            {
                timed_out = true;
                break;
            }
        }
        assert!(timed_out);

        let mut g = GenericSafetyGuard::new(GenericSafetyConfig::default_for_dof(4));
        g.trigger_manual_estop();
        g.reset(None, Some(0.0));
        assert!(g.estop_latched);
    }
}
