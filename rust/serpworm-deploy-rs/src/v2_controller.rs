//! Closed-loop 17-DOF PA12 v2 6-segment proprioceptive EstNet+PPO controller.
//!
//! Matches `flexgraph.engine.integrated_head_v2._V2RLPolicyController` exactly
//! with zero heap allocations inside `step_tick`.

use std::path::Path;
use std::time::Instant;

use crate::model::{InferOutput, InferenceWorkspace, PolicyModel};
use crate::runtime::BenchStats;
use crate::safety::{V2SafetyConfig, V2SafetyGuard, V2SafetyStatus, V2SensorReading};
use crate::swb::{ActionMode, SwbArchive, SwbMetadata};

/// Quaternion `(x, y, z, w)` -> row-major 3x3 rotation matrix.
#[inline]
pub fn quat_xyzw_to_mat3(q: &[f64]) -> [[f64; 3]; 3] {
    let (qx, qy, qz, qw) = (q[0], q[1], q[2], q[3]);
    [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
        ],
        [
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
        ],
        [
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
    ]
}

/// Compute actual 5 inter-plate yaw angles `atan2((Ra^T Rb)[1,0], (Ra^T Rb)[0,0])`.
#[inline]
pub fn compute_actual_yaws_12(plate_x: &[[f64; 7]; 12]) -> [f64; 5] {
    let mut yaws = [0.0f64; 5];
    for j in 0..5 {
        let ra = quat_xyzw_to_mat3(&plate_x[2 * j + 1][3..7]);
        let rb = quat_xyzw_to_mat3(&plate_x[2 * j + 2][3..7]);
        let rel_00 = ra[0][0] * rb[0][0] + ra[1][0] * rb[1][0] + ra[2][0] * rb[2][0];
        let rel_10 = ra[0][1] * rb[0][0] + ra[1][1] * rb[1][0] + ra[2][1] * rb[2][0];
        yaws[j] = rel_10.atan2(rel_00);
    }
    yaws
}

/// Pure-Rust closed-loop 17-DOF PA12 v2 controller (`frame_size=71` or `72`, `action_size=17`).
pub struct V2PolicyController {
    pub meta: SwbMetadata,
    pub model: PolicyModel,
    pub workspace: InferenceWorkspace,

    pub tracking_mode: bool,
    pub vx_scale: f64,
    pub wz_scale: f64,

    pub ten_neutral: f64,
    pub ten_span: f64,
    pub ten_lo: f64,
    pub ten_hi: f64,
    pub yaw_span: f64,

    pub sensor_dt_s: f64,
    pub policy_dt_s: f64,
    pub action_mode: ActionMode,
    pub delta_step_scale: f64,

    pub servo_filter_tau_s: f64,
    pub servo_slew_rad_s: f64,
    pub yaw_filter_tau_s: f64,
    pub yaw_slew_rad_s: f64,

    pub prev_action: [f64; 17],
    pub servo_des: [f64; 12],
    pub yaw_des: [f64; 5],
    pub servo_targets: [f64; 12],
    pub yaw_targets: [f64; 5],
    pub prev_ten: [f64; 12],
    pub prev_yaw: [f64; 5],
    pub dq_ten: [f64; 12],
    pub dq_yaw: [f64; 5],
    pub history: Vec<f32>,
    frame_scratch: Vec<f32>,
    pub v_cmd: f64,
    pub cmd: [f64; 3],
    pub safety: V2SafetyGuard,

    sensor_acc: f64,
    policy_acc: f64,
    active_started: bool,
    just_reset: bool,
}

impl V2PolicyController {
    pub fn from_swb_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let archive = SwbArchive::from_file(path)?;
        Self::from_archive(archive)
    }

    pub fn from_archive(archive: SwbArchive) -> Result<Self, String> {
        let model = PolicyModel::from_swb(&archive)?;
        let workspace = model.new_workspace();
        let meta = archive.meta;
        if meta.frame_size != 71 && meta.frame_size != 72 {
            return Err(format!(
                "V2PolicyController expects frame_size=71 or 72, got {}",
                meta.frame_size
            ));
        }
        if meta.action_size != 17 {
            return Err(format!(
                "V2PolicyController expects action_size=17, got {}",
                meta.action_size
            ));
        }
        let tracking_mode = meta.frame_size == 72;
        let vx_scale = if tracking_mode {
            (meta.vx_max_mm_s * 1e-3).max(0.05)
        } else {
            0.25
        };
        let wz_scale = if tracking_mode {
            meta.wz_max_rad_s.max(0.10)
        } else {
            0.50
        };

        let ten_neutral = meta.hardware.servo_neutral_deg.to_radians();
        let ten_span = 64.0_f64.to_radians();
        let ten_lo = meta.hardware.servo_min_deg.max(4.0).to_radians();
        let ten_hi = meta.hardware.servo_max_deg.min(176.0).to_radians();
        let yaw_span = meta.hardware.yaw_action_limit_deg.to_radians();

        let hist_len = meta.history_len * meta.frame_size;
        let frame_size = meta.frame_size;
        let sensor_dt_s = if meta.sensor_dt_s.is_finite() && meta.sensor_dt_s > 0.0 {
            meta.sensor_dt_s
        } else {
            0.02
        };
        let policy_dt_s = if meta.policy_dt_s.is_finite() && meta.policy_dt_s > 0.0 {
            meta.policy_dt_s
        } else {
            0.06
        };
        let servo_filter_tau_s = meta.hardware.servo_filter_tau_s.max(1e-4);
        let servo_slew_rad_s = meta.hardware.servo_slew_rad_s.max(1e-3);
        let yaw_filter_tau_s = meta.hardware.yaw_filter_tau_s.max(1e-4);
        let yaw_slew_rad_s = meta.hardware.yaw_slew_rad_s.max(1e-3);
        let safety_cfg = V2SafetyConfig::from_safety_config(&meta.safety, false);
        let safety = V2SafetyGuard::new(safety_cfg);
        let action_mode = meta.action_mode;
        let delta_step_scale = meta.delta_step_scale;

        Ok(Self {
            meta,
            model,
            workspace,
            tracking_mode,
            vx_scale,
            wz_scale,
            ten_neutral,
            ten_span,
            ten_lo,
            ten_hi,
            yaw_span,
            sensor_dt_s,
            policy_dt_s,
            action_mode,
            delta_step_scale,
            servo_filter_tau_s,
            servo_slew_rad_s,
            yaw_filter_tau_s,
            yaw_slew_rad_s,
            prev_action: [0.0; 17],
            servo_des: [ten_neutral; 12],
            yaw_des: [0.0; 5],
            servo_targets: [ten_neutral; 12],
            yaw_targets: [0.0; 5],
            prev_ten: [ten_neutral; 12],
            prev_yaw: [0.0; 5],
            dq_ten: [0.0; 12],
            dq_yaw: [0.0; 5],
            history: vec![0.0f32; hist_len],
            frame_scratch: vec![0.0f32; frame_size],
            v_cmd: 0.22,
            cmd: [0.18, 0.0, 0.0],
            safety,
            sensor_acc: 0.0,
            policy_acc: 0.0,
            active_started: false,
            just_reset: true,
        })
    }

    #[inline]
    pub fn set_command(&mut self, vx_cmd: f64, wz_cmd: f64, stop_flag: f64) {
        self.cmd = [vx_cmd, wz_cmd, stop_flag];
    }

    #[inline]
    pub fn infer_raw_history(&mut self, obs_seq: &[f32]) -> Result<InferOutput, String> {
        let expected = self.meta.history_len * self.meta.frame_size;
        if obs_seq.len() != expected {
            return Err(format!(
                "obs_seq length {} != expected {}",
                obs_seq.len(),
                expected
            ));
        }
        Ok(self.model.infer(obs_seq, &mut self.workspace))
    }

    #[inline]
    fn sanitize_f32(v: f64) -> f32 {
        let f = v as f32;
        if f.is_finite() {
            f
        } else {
            0.0
        }
    }

    fn encode_obs_scratch(
        &mut self,
        servo: &[f64; 12],
        q_yaw: &[f64; 5],
        gyro: &[f64; 3],
        proj_g: &[f64; 3],
        com_y: f64,
        update_dq: bool,
    ) {
        if update_dq && !self.just_reset {
            let inv_dt = 1.0 / self.sensor_dt_s.max(1e-4);
            for i in 0..12 {
                let d = if servo[i].is_finite() && self.prev_ten[i].is_finite() {
                    (servo[i] - self.prev_ten[i]) * inv_dt
                } else {
                    0.0
                };
                self.dq_ten[i] = 0.65 * self.dq_ten[i] + 0.35 * d;
                if servo[i].is_finite() {
                    self.prev_ten[i] = servo[i];
                }
            }
            for j in 0..5 {
                let d = if q_yaw[j].is_finite() && self.prev_yaw[j].is_finite() {
                    (q_yaw[j] - self.prev_yaw[j]) * inv_dt
                } else {
                    0.0
                };
                self.dq_yaw[j] = 0.65 * self.dq_yaw[j] + 0.35 * d;
                if q_yaw[j].is_finite() {
                    self.prev_yaw[j] = q_yaw[j];
                }
            }
        } else {
            self.dq_ten = [0.0; 12];
            self.dq_yaw = [0.0; 5];
            for i in 0..12 {
                self.prev_ten[i] = if servo[i].is_finite() { servo[i] } else { self.ten_neutral };
            }
            for j in 0..5 {
                self.prev_yaw[j] = if q_yaw[j].is_finite() { q_yaw[j] } else { 0.0 };
            }
            self.just_reset = false;
        }

        let mut pos = 0usize;
        for i in 0..12 {
            self.frame_scratch[pos] = Self::sanitize_f32((servo[i] - self.ten_neutral) / self.ten_span);
            pos += 1;
        }
        for i in 0..12 {
            self.frame_scratch[pos] = Self::sanitize_f32((self.dq_ten[i] / 3.5).clamp(-3.0, 3.0));
            pos += 1;
        }
        for i in 0..12 {
            self.frame_scratch[pos] =
                Self::sanitize_f32(((self.servo_des[i] - servo[i]) / self.ten_span).clamp(-2.0, 2.0));
            pos += 1;
        }
        for j in 0..5 {
            self.frame_scratch[pos] = Self::sanitize_f32((q_yaw[j] / self.yaw_span).clamp(-2.0, 2.0));
            pos += 1;
        }
        for j in 0..5 {
            self.frame_scratch[pos] = Self::sanitize_f32((self.dq_yaw[j] / 2.5).clamp(-3.0, 3.0));
            pos += 1;
        }
        for k in 0..3 {
            self.frame_scratch[pos] = Self::sanitize_f32(gyro[k]);
            pos += 1;
        }
        for k in 0..3 {
            self.frame_scratch[pos] = Self::sanitize_f32(proj_g[k]);
            pos += 1;
        }
        for i in 0..17 {
            self.frame_scratch[pos] = Self::sanitize_f32(self.prev_action[i]);
            pos += 1;
        }
        if self.tracking_mode {
            self.frame_scratch[pos] = Self::sanitize_f32(self.cmd[0] / self.vx_scale);
            self.frame_scratch[pos + 1] = Self::sanitize_f32(self.cmd[1] / self.wz_scale);
            self.frame_scratch[pos + 2] = Self::sanitize_f32(self.cmd[2]);
            debug_assert_eq!(pos + 3, 72);
        } else {
            let y_err = (-com_y / 0.15).clamp(-2.0, 2.0);
            self.frame_scratch[pos] = Self::sanitize_f32(self.v_cmd / 0.25);
            self.frame_scratch[pos + 1] = Self::sanitize_f32(y_err);
            debug_assert_eq!(pos + 2, 71);
        }
    }

    fn build_frame_into(
        &mut self,
        plate_x: &[[f64; 7]; 12],
        plate_v: &[[f64; 6]; 12],
        servo: &[f64; 12],
        update_dq: bool,
    ) {
        let q_yaw = compute_actual_yaws_12(plate_x);
        let r_h = quat_xyzw_to_mat3(&plate_x[11][3..7]);
        let w_h = &plate_v[11][3..6];
        let gyro = [
            r_h[0][0] * w_h[0] + r_h[1][0] * w_h[1] + r_h[2][0] * w_h[2],
            r_h[0][1] * w_h[0] + r_h[1][1] * w_h[1] + r_h[2][1] * w_h[2],
            r_h[0][2] * w_h[0] + r_h[1][2] * w_h[1] + r_h[2][2] * w_h[2],
        ];
        let proj_g = [-r_h[2][0], -r_h[2][1], -r_h[2][2]];
        let com_y: f64 = plate_x.iter().map(|p| p[1]).sum::<f64>() / 12.0;
        self.encode_obs_scratch(servo, &q_yaw, &gyro, &proj_g, com_y, update_dq);
    }

    pub fn reset(&mut self, plate_x: &[[f64; 7]; 12], plate_v: &[[f64; 6]; 12], servo: &[f64; 12]) {
        self.prev_action = [0.0; 17];
        self.servo_des = [self.ten_neutral; 12];
        self.yaw_des = [0.0; 5];
        self.servo_targets = [self.ten_neutral; 12];
        self.yaw_targets = [0.0; 5];
        self.prev_ten = *servo;
        self.prev_yaw = compute_actual_yaws_12(plate_x);
        self.dq_ten = [0.0; 12];
        self.dq_yaw = [0.0; 5];
        self.just_reset = true;
        self.safety.cfg.estop_on_hard_timeout = false;
        self.safety.reset_with_soft_start(Some(servo), Some(&self.prev_yaw), Some(0.0), 0.0);
        self.build_frame_into(plate_x, plate_v, servo, false);
        let f = self.meta.frame_size;
        for t in 0..self.meta.history_len {
            self.history[t * f..(t + 1) * f].copy_from_slice(&self.frame_scratch[..f]);
        }
        self.sensor_acc = 0.0;
        self.policy_acc = 0.0;
        self.active_started = false;
    }

    pub fn reset_from_hardware(&mut self, sensor: &V2SensorReading, soft_start_s: f64) {
        self.prev_action = [0.0; 17];
        for i in 0..12 {
            let s = if sensor.servo_rad[i].is_finite() {
                sensor.servo_rad[i].clamp(self.ten_lo, self.ten_hi)
            } else {
                self.ten_neutral
            };
            self.servo_targets[i] = s;
            self.servo_des[i] = s;
            self.prev_ten[i] = s;
        }
        for j in 0..5 {
            let y = if sensor.yaw_rad[j].is_finite() {
                sensor.yaw_rad[j].clamp(-self.yaw_span, self.yaw_span)
            } else {
                0.0
            };
            self.yaw_targets[j] = y;
            self.yaw_des[j] = y;
            self.prev_yaw[j] = y;
        }
        self.dq_ten = [0.0; 12];
        self.dq_yaw = [0.0; 5];
        self.just_reset = true;
        self.safety.cfg.estop_on_hard_timeout = true;
        self.safety.reset_with_soft_start(
            Some(&self.servo_targets),
            Some(&self.yaw_targets),
            Some(sensor.timestamp_s),
            soft_start_s,
        );
        let ff = self.meta.frame_flip;
        let gyro = [
            sensor.gyro_rad_s[0] * ff[0],
            sensor.gyro_rad_s[1] * ff[1],
            sensor.gyro_rad_s[2] * ff[2],
        ];
        let proj_g = [
            sensor.proj_g[0] * ff[0],
            sensor.proj_g[1] * ff[1],
            sensor.proj_g[2] * ff[2],
        ];
        self.encode_obs_scratch(&sensor.servo_rad, &sensor.yaw_rad, &gyro, &proj_g, 0.0, false);
        let f = self.meta.frame_size;
        for t in 0..self.meta.history_len {
            self.history[t * f..(t + 1) * f].copy_from_slice(&self.frame_scratch[..f]);
        }
        self.sensor_acc = 0.0;
        self.policy_acc = 0.0;
        self.active_started = true;
        self.select_action();
    }

    #[inline]
    pub fn trigger_manual_estop(&mut self) {
        self.safety.trigger_manual_estop();
    }

    #[inline]
    pub fn clear_estop(&mut self) {
        self.safety.clear_estop();
    }

    pub fn infer_raw(
        &mut self,
        history_flat: &[f32],
    ) -> Result<([f32; 17], Option<Vec<f32>>), String> {
        let expected = self.meta.history_len * self.meta.frame_size;
        if history_flat.len() != expected {
            return Err(format!(
                "history_flat length {} != expected {}",
                history_flat.len(),
                expected
            ));
        }
        let out = self.model.infer(history_flat, &mut self.workspace);
        let mut act = [0.0f32; 17];
        for i in 0..17 {
            let v = out.action[i];
            act[i] = if v.is_finite() { v } else { 0.0 };
        }
        let est = if self.meta.est_size > 0 {
            Some(out.est[..self.meta.est_size].to_vec())
        } else {
            None
        };
        Ok((act, est))
    }

    pub fn bench_inference(&mut self, iters: usize, warmup: usize) -> BenchStats {
        let obs = self.history.clone();
        for _ in 0..warmup {
            let _ = self.model.infer(&obs, &mut self.workspace);
        }
        let mut times = Vec::with_capacity(iters.max(1));
        let mut sum_us = 0.0f64;
        for _ in 0..iters.max(1) {
            let t0 = Instant::now();
            let _ = std::hint::black_box(self.model.infer(&obs, &mut self.workspace));
            let us = t0.elapsed().as_secs_f64() * 1e6;
            sum_us += us;
            times.push(us);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let n = times.len();
        let pct = |q: f64| -> f64 { times[((n - 1) as f64 * q).round() as usize] };
        BenchStats {
            iters: n,
            min_us: times[0],
            mean_us: sum_us / (n as f64),
            p50_us: pct(0.50),
            p95_us: pct(0.95),
            p99_us: pct(0.99),
            p99_9_us: pct(0.999),
            max_us: times[n - 1],
        }
    }

    fn select_action(&mut self) {
        let out = self.model.infer(&self.history, &mut self.workspace);
        for i in 0..17 {
            let raw = out.action[i] as f64;
            let a = if raw.is_finite() { raw.clamp(-1.0, 1.0) } else { 0.0 };
            let u = match self.action_mode {
                ActionMode::Delta => (self.prev_action[i] + a * self.delta_step_scale).clamp(-1.0, 1.0),
                ActionMode::Absolute => a,
            };
            self.prev_action[i] = u;
        }
        for i in 0..12 {
            self.servo_des[i] = (self.ten_neutral + self.prev_action[i] * self.ten_span)
                .clamp(self.ten_lo, self.ten_hi);
        }
        for j in 0..5 {
            self.yaw_des[j] = (self.prev_action[12 + j] * self.yaw_span)
                .clamp(-self.yaw_span, self.yaw_span);
        }
    }

    fn step_actuator(
        &mut self,
        core_target: &mut [f64; 12],
        core_yaw: &mut [f64; 5],
        dt_tick: f64,
    ) {
        let dt = if dt_tick.is_finite() { dt_tick.max(1e-5) } else { self.sensor_dt_s };
        let a_s = 1.0 - (-dt / self.servo_filter_tau_s.max(1e-4)).exp();
        let s_slew = self.servo_slew_rad_s * dt;
        for i in 0..12 {
            let delta = (a_s * (self.servo_des[i] - core_target[i])).clamp(-s_slew, s_slew);
            core_target[i] = (core_target[i] + delta).clamp(self.ten_lo, self.ten_hi);
        }
        let a_y = 1.0 - (-dt / self.yaw_filter_tau_s.max(1e-4)).exp();
        let y_slew = self.yaw_slew_rad_s * dt;
        for j in 0..5 {
            let delta = (a_y * (self.yaw_des[j] - core_yaw[j])).clamp(-y_slew, y_slew);
            core_yaw[j] = (core_yaw[j] + delta).clamp(-self.yaw_span, self.yaw_span);
        }
    }

    pub fn step_hardware_tick(
        &mut self,
        sensor: &V2SensorReading,
        dt_s: f64,
        now_s: Option<f64>,
    ) -> ([f64; 12], [f64; 5], V2SafetyStatus) {
        if !self.active_started {
            self.reset_from_hardware(sensor, self.safety.cfg.soft_start_s);
        }
        let mut cand_s = self.servo_targets;
        let mut cand_y = self.yaw_targets;
        self.step_actuator(&mut cand_s, &mut cand_y, dt_s);

        let ff = self.meta.frame_flip;
        let gyro = [
            sensor.gyro_rad_s[0] * ff[0],
            sensor.gyro_rad_s[1] * ff[1],
            sensor.gyro_rad_s[2] * ff[2],
        ];
        let proj_g_flu = [
            sensor.proj_g[0] * ff[0],
            sensor.proj_g[1] * ff[1],
            sensor.proj_g[2] * ff[2],
        ];
        let (safe_s, safe_y, status) = self.safety.filter_targets(
            &cand_s,
            &cand_y,
            sensor,
            dt_s,
            now_s,
            Some(&proj_g_flu),
        );
        self.servo_targets = safe_s;
        self.yaw_targets = safe_y;

        if dt_s.is_finite() && dt_s > 0.0 {
            self.sensor_acc += dt_s;
            if self.sensor_acc >= self.sensor_dt_s - 1e-9 {
                self.sensor_acc = (self.sensor_acc - self.sensor_dt_s).min(self.sensor_dt_s);
                self.encode_obs_scratch(&sensor.servo_rad, &sensor.yaw_rad, &gyro, &proj_g_flu, 0.0, true);
                self.policy_acc += self.sensor_dt_s;
                if self.policy_acc >= self.policy_dt_s - 1e-9 {
                    self.policy_acc = (self.policy_acc - self.policy_dt_s).min(self.policy_dt_s);
                    let f = self.meta.frame_size;
                    let h = self.meta.history_len;
                    if h > 1 {
                        self.history.copy_within(f..h * f, 0);
                    }
                    self.history[(h - 1) * f..h * f].copy_from_slice(&self.frame_scratch[..f]);
                    self.select_action();
                }
            }
        }
        (safe_s, safe_y, status)
    }

    /// Whether `step_tick` will consume `plate_x`, `plate_v`, and `servo` on this tick.
    #[inline]
    pub fn needs_sensor_sync(&self, dt_tick: f64, sim_time_s: f64, settle_s: f64) -> bool {
        sim_time_s >= settle_s
            && (!self.active_started || self.sensor_acc + dt_tick >= self.sensor_dt_s - 1e-9)
    }

    /// Returns `true` whenever `core_target` / `core_yaw` changed or initial settle targets need upload,
    /// though in active mode targets change every tick.
    pub fn step_tick(
        &mut self,
        plate_x: &[[f64; 7]; 12],
        plate_v: &[[f64; 6]; 12],
        servo: &[f64; 12],
        core_target: &mut [f64; 12],
        core_yaw: &mut [f64; 5],
        dt_tick: f64,
        sim_time_s: f64,
        settle_s: f64,
    ) {
        if sim_time_s < settle_s {
            *core_target = [self.ten_neutral; 12];
            *core_yaw = [0.0; 5];
            self.servo_targets = [self.ten_neutral; 12];
            self.yaw_targets = [0.0; 5];
            return;
        }

        if !self.active_started {
            self.active_started = true;
            self.prev_ten = *servo;
            self.prev_yaw = compute_actual_yaws_12(plate_x);
            self.just_reset = true;
            self.build_frame_into(plate_x, plate_v, servo, false);
            let f = self.meta.frame_size;
            for t in 0..self.meta.history_len {
                self.history[t * f..(t + 1) * f].copy_from_slice(&self.frame_scratch[..f]);
            }
            self.select_action();
            self.sensor_acc = 0.0;
            self.policy_acc = 0.0;
        }

        self.step_actuator(core_target, core_yaw, dt_tick);
        self.servo_targets = *core_target;
        self.yaw_targets = *core_yaw;
        self.sensor_acc += dt_tick;
        if self.sensor_acc >= self.sensor_dt_s - 1e-9 {
            self.sensor_acc -= self.sensor_dt_s;
            self.build_frame_into(plate_x, plate_v, servo, true);
            self.policy_acc += self.sensor_dt_s;
            if self.policy_acc >= self.policy_dt_s - 1e-9 {
                self.policy_acc -= self.policy_dt_s;
                let f = self.meta.frame_size;
                let h = self.meta.history_len;
                if h > 1 {
                    self.history.copy_within(f..h * f, 0);
                }
                self.history[(h - 1) * f..h * f].copy_from_slice(&self.frame_scratch[..f]);
                self.select_action();
            }
        }
    }
}
