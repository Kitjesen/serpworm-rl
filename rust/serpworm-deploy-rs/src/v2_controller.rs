//! Closed-loop 17-DOF PA12 v2 6-segment proprioceptive EstNet+PPO controller.
//!
//! Matches `flexgraph.engine.integrated_head_v2._V2RLPolicyController` exactly
//! with zero heap allocations inside `step_tick`.

use std::path::Path;
use std::time::Instant;

use crate::model::{InferOutput, InferenceWorkspace, PolicyModel};
use crate::runtime::BenchStats;
use crate::safety::{safety_fault, V2SafetyConfig, V2SafetyGuard, V2SafetyStatus, V2SensorReading};
use crate::swb::{ActionMode, SwbArchive, SwbMetadata};

/// Derated engineering actuator envelope from `assets/cad/meshes/integrated_head_v2/parameters.json`.
pub const V2_DERATED_SERVO_TORQUE_LIMIT_NM: f64 = 0.5;
pub const V2_DERATED_SERVO_SPEED_LIMIT_RAD_S: f64 = 2.0;
pub const V2_DERATED_YAW_TORQUE_LIMIT_NM: f64 = 0.5;
pub const V2_DERATED_YAW_SPEED_LIMIT_RAD_S: f64 = 2.0;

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
    pub servo_speed_limit_rad_s: f64,
    pub servo_torque_limit_nm: f64,
    pub yaw_filter_tau_s: f64,
    pub yaw_slew_rad_s: f64,
    pub yaw_speed_limit_rad_s: f64,
    pub yaw_torque_limit_nm: f64,
    pub override_profile_validated: bool,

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
    pub stop_override: bool,
    pub safety: V2SafetyGuard,

    sensor_acc: f64,
    policy_acc: f64,
    active_started: bool,
    just_reset: bool,
    needs_recovery_reinit: bool,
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
        let servo_speed_limit_rad_s = meta
            .hardware
            .servo_speed_limit_rad_s
            .max(1e-3)
            .min(V2_DERATED_SERVO_SPEED_LIMIT_RAD_S);
        let servo_slew_rad_s = meta
            .hardware
            .servo_slew_rad_s
            .max(1e-3)
            .min(servo_speed_limit_rad_s);
        let yaw_filter_tau_s = meta.hardware.yaw_filter_tau_s.max(1e-4);
        let yaw_speed_limit_rad_s = meta
            .hardware
            .yaw_speed_limit_rad_s
            .max(1e-3)
            .min(V2_DERATED_YAW_SPEED_LIMIT_RAD_S);
        let yaw_slew_rad_s = meta
            .hardware
            .yaw_slew_rad_s
            .max(1e-3)
            .min(yaw_speed_limit_rad_s);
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
            servo_speed_limit_rad_s,
            servo_torque_limit_nm: V2_DERATED_SERVO_TORQUE_LIMIT_NM,
            yaw_filter_tau_s,
            yaw_slew_rad_s,
            yaw_speed_limit_rad_s,
            yaw_torque_limit_nm: V2_DERATED_YAW_TORQUE_LIMIT_NM,
            override_profile_validated: false,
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
            stop_override: false,
            safety,
            sensor_acc: 0.0,
            policy_acc: 0.0,
            active_started: false,
            just_reset: true,
            needs_recovery_reinit: false,
        })
    }

    #[inline]
    pub fn effective_servo_slew_rad_s(&self) -> f64 {
        let base = self.servo_slew_rad_s.max(1e-3).min(self.servo_speed_limit_rad_s.max(1e-3));
        if self.override_profile_validated {
            base
        } else {
            base.min(V2_DERATED_SERVO_SPEED_LIMIT_RAD_S)
        }
    }

    #[inline]
    pub fn effective_yaw_slew_rad_s(&self) -> f64 {
        let base = self.yaw_slew_rad_s.max(1e-3).min(self.yaw_speed_limit_rad_s.max(1e-3));
        if self.override_profile_validated {
            base
        } else {
            base.min(V2_DERATED_YAW_SPEED_LIMIT_RAD_S)
        }
    }

    /// Explicitly raise actuator limits above the derated asset envelope with a validated profile.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_validated_actuator_profile(
        &mut self,
        profile_name: &str,
        validation_ref: &str,
        servo_torque_limit_nm: f64,
        servo_speed_limit_rad_s: f64,
        servo_slew_rad_s: f64,
        yaw_torque_limit_nm: f64,
        yaw_speed_limit_rad_s: f64,
        yaw_slew_rad_s: f64,
    ) -> Result<(), String> {
        if profile_name.trim().is_empty() || validation_ref.trim().is_empty() {
            return Err("validated actuator profile requires non-empty profile_name and validation_ref".to_string());
        }
        let vals = [
            servo_torque_limit_nm,
            servo_speed_limit_rad_s,
            servo_slew_rad_s,
            yaw_torque_limit_nm,
            yaw_speed_limit_rad_s,
            yaw_slew_rad_s,
        ];
        if !vals.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err("validated actuator profile limits must be finite and positive".to_string());
        }
        if servo_slew_rad_s > servo_speed_limit_rad_s || yaw_slew_rad_s > yaw_speed_limit_rad_s {
            return Err("slew limit must not exceed speed limit in validated actuator profile".to_string());
        }
        self.servo_torque_limit_nm = servo_torque_limit_nm;
        self.servo_speed_limit_rad_s = servo_speed_limit_rad_s;
        self.servo_slew_rad_s = servo_slew_rad_s;
        self.yaw_torque_limit_nm = yaw_torque_limit_nm;
        self.yaw_speed_limit_rad_s = yaw_speed_limit_rad_s;
        self.yaw_slew_rad_s = yaw_slew_rad_s;
        self.override_profile_validated = true;
        Ok(())
    }

    fn sync_latest_frame_command(&mut self) {
        let f = self.meta.frame_size;
        let h = self.meta.history_len;
        if h == 0 || self.history.len() < h * f {
            return;
        }
        let base = (h - 1) * f;
        if self.tracking_mode && f == 72 {
            self.history[base + 69] = Self::sanitize_f32(self.cmd[0] / self.vx_scale);
            self.history[base + 70] = Self::sanitize_f32(self.cmd[1] / self.wz_scale);
            self.history[base + 71] = Self::sanitize_f32(self.cmd[2]);
        } else if !self.tracking_mode && f == 71 {
            self.history[base + 69] = Self::sanitize_f32(self.v_cmd / 0.25);
        }
    }

    pub fn try_set_command(
        &mut self,
        vx_cmd: f64,
        wz_cmd: f64,
        stop_flag: f64,
    ) -> Result<(), String> {
        if !(vx_cmd.is_finite() && wz_cmd.is_finite() && stop_flag.is_finite()) {
            return Err("non-finite command argument".to_string());
        }
        let stop_req = stop_flag > 0.5;
        if self.tracking_mode {
            if stop_req {
                self.stop_override = true;
                self.cmd = [0.0, 0.0, stop_flag.clamp(0.0, 1.0)];
            } else {
                self.stop_override = false;
                self.cmd = [vx_cmd, wz_cmd, stop_flag];
            }
        } else {
            if stop_req {
                // Honor stop override immediately even if unsupported steering was also requested.
                self.stop_override = true;
                self.v_cmd = 0.0;
                self.cmd = [0.0, 0.0, 1.0];
                if self.active_started && !self.safety.estop_latched {
                    self.sync_latest_frame_command();
                }
            }
            if wz_cmd.abs() > 1e-6 {
                return Err(format!(
                    "71D V2 controller does not support steering command wz_cmd={wz_cmd}"
                ));
            }
            if vx_cmd < -1e-6 {
                return Err(format!(
                    "71D V2 controller does not support negative velocity command vx_cmd={vx_cmd}"
                ));
            }
            if !stop_req {
                if vx_cmd <= 1e-6 {
                    self.stop_override = true;
                    self.v_cmd = 0.0;
                    self.cmd = [0.0, 0.0, 0.0];
                } else {
                    self.stop_override = false;
                    self.v_cmd = vx_cmd.clamp(0.0, self.vx_scale);
                    self.cmd = [self.v_cmd, 0.0, 0.0];
                }
            }
        }
        if self.active_started && !self.safety.estop_latched {
            self.sync_latest_frame_command();
        }
        Ok(())
    }

    #[inline]
    pub fn set_command(&mut self, vx_cmd: f64, wz_cmd: f64, stop_flag: f64) {
        if let Err(err) = self.try_set_command(vx_cmd, wz_cmd, stop_flag) {
            eprintln!("V2PolicyController::set_command rejected: {err}");
        }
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
        self.needs_recovery_reinit = self.safety.estop_latched;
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
        let finite_sensor = sensor.servo_rad.iter().all(|v| v.is_finite())
            && sensor.yaw_rad.iter().all(|v| v.is_finite())
            && sensor.gyro_rad_s.iter().all(|v| v.is_finite())
            && sensor.proj_g.iter().all(|v| v.is_finite())
            && sensor.timestamp_s.is_finite();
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
        self.sensor_acc = 0.0;
        self.policy_acc = 0.0;
        self.active_started = true;
        if finite_sensor && sensor.bus_ok && !self.safety.estop_latched {
            self.encode_obs_scratch(&sensor.servo_rad, &sensor.yaw_rad, &gyro, &proj_g, 0.0, false);
            let f = self.meta.frame_size;
            for t in 0..self.meta.history_len {
                self.history[t * f..(t + 1) * f].copy_from_slice(&self.frame_scratch[..f]);
            }
            self.needs_recovery_reinit = false;
            if self.stop_override {
                self.servo_des = [self.ten_neutral; 12];
                self.yaw_des = [0.0; 5];
            } else {
                let _ = self.select_action();
            }
        } else {
            self.needs_recovery_reinit = true;
        }
    }

    #[inline]
    pub fn trigger_manual_estop(&mut self) {
        self.safety.trigger_manual_estop();
        self.needs_recovery_reinit = true;
    }

    #[inline]
    pub fn clear_estop(&mut self) {
        let was_latched =
            self.safety.estop_latched || self.safety.latched_faults != safety_fault::NONE;
        self.safety.clear_estop();
        if was_latched {
            self.needs_recovery_reinit = true;
        }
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
        if !out.action[..17].iter().all(|v| v.is_finite()) {
            self.safety.latch_nonfinite();
            self.needs_recovery_reinit = true;
            return Err("non-finite policy action output".to_string());
        }
        if self.meta.est_size > 0 && !out.est[..self.meta.est_size].iter().all(|v| v.is_finite()) {
            self.safety.latch_nonfinite();
            self.needs_recovery_reinit = true;
            return Err("non-finite policy estimator output".to_string());
        }
        let mut act = [0.0f32; 17];
        act.copy_from_slice(&out.action[..17]);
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

    fn apply_raw_action(&mut self, raw_action: &[f32]) -> bool {
        if raw_action.len() < 17 || !raw_action[..17].iter().all(|v| v.is_finite()) {
            self.safety.latch_nonfinite();
            self.needs_recovery_reinit = true;
            return false;
        }
        for i in 0..17 {
            let a = (raw_action[i] as f64).clamp(-1.0, 1.0);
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
        true
    }

    fn select_action(&mut self) -> bool {
        let out = self.model.infer(&self.history, &mut self.workspace);
        if self.meta.est_size > 0 && !out.est[..self.meta.est_size].iter().all(|v| v.is_finite()) {
            self.safety.latch_nonfinite();
            self.needs_recovery_reinit = true;
            return false;
        }
        self.apply_raw_action(&out.action[..17])
    }

    fn clamp_final_command_slew(
        &self,
        prev_s: &[f64; 12],
        prev_y: &[f64; 5],
        safe_s: &mut [f64; 12],
        safe_y: &mut [f64; 5],
        dt_s: f64,
    ) {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return;
        }
        let max_s_step = self.effective_servo_slew_rad_s() * dt_s;
        let max_y_step = self.effective_yaw_slew_rad_s() * dt_s;
        for i in 0..12 {
            if safe_s[i].is_finite() && prev_s[i].is_finite() {
                safe_s[i] = (prev_s[i] + (safe_s[i] - prev_s[i]).clamp(-max_s_step, max_s_step))
                    .clamp(self.ten_lo, self.ten_hi);
            }
        }
        for j in 0..5 {
            if safe_y[j].is_finite() && prev_y[j].is_finite() {
                safe_y[j] = (prev_y[j] + (safe_y[j] - prev_y[j]).clamp(-max_y_step, max_y_step))
                    .clamp(-self.yaw_span, self.yaw_span);
            }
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
        let s_slew = self.effective_servo_slew_rad_s() * dt;
        for i in 0..12 {
            let delta = (a_s * (self.servo_des[i] - core_target[i])).clamp(-s_slew, s_slew);
            core_target[i] = (core_target[i] + delta).clamp(self.ten_lo, self.ten_hi);
        }
        let a_y = 1.0 - (-dt / self.yaw_filter_tau_s.max(1e-4)).exp();
        let y_slew = self.effective_yaw_slew_rad_s() * dt;
        for j in 0..5 {
            let delta = (a_y * (self.yaw_des[j] - core_yaw[j])).clamp(-y_slew, y_slew);
            core_yaw[j] = (core_yaw[j] + delta).clamp(-self.yaw_span, self.yaw_span);
        }
    }

    pub fn step_hardware_missing_clock(
        &mut self,
        dt_s: f64,
    ) -> ([f64; 12], [f64; 5], V2SafetyStatus) {
        let prev_s = self.servo_targets;
        let prev_y = self.yaw_targets;
        let (mut safe_s, mut safe_y, status) = self.safety.step_missing_clock_fallback(dt_s);
        self.clamp_final_command_slew(&prev_s, &prev_y, &mut safe_s, &mut safe_y, dt_s);
        self.safety.sync_last_safe(&safe_s, &safe_y);
        self.servo_targets = safe_s;
        self.yaw_targets = safe_y;
        self.needs_recovery_reinit = true;
        (safe_s, safe_y, status)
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
        let prev_s = self.servo_targets;
        let prev_y = self.yaw_targets;
        let mut cand_s = prev_s;
        let mut cand_y = prev_y;
        if !self.safety.estop_latched {
            if self.stop_override {
                self.servo_des = [self.ten_neutral; 12];
                self.yaw_des = [0.0; 5];
                self.prev_action = [0.0; 17];
            }
            self.step_actuator(&mut cand_s, &mut cand_y, dt_s);
        }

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
        let (mut safe_s, mut safe_y, mut status) = self.safety.filter_targets(
            &cand_s,
            &cand_y,
            sensor,
            dt_s,
            now_s,
            Some(&proj_g_flu),
        );
        self.clamp_final_command_slew(&prev_s, &prev_y, &mut safe_s, &mut safe_y, dt_s);
        self.safety.sync_last_safe(&safe_s, &safe_y);
        self.servo_targets = safe_s;
        self.yaw_targets = safe_y;

        // Freeze all observation history, derivatives, and policy inference on unsafe/E-stop ticks.
        if !status.ok || status.estop_active {
            self.needs_recovery_reinit = true;
            return (safe_s, safe_y, status);
        }

        if self.needs_recovery_reinit {
            self.prev_action = [0.0; 17];
            self.servo_des = if self.stop_override {
                [self.ten_neutral; 12]
            } else {
                safe_s
            };
            self.yaw_des = if self.stop_override {
                [0.0; 5]
            } else {
                safe_y
            };
            self.just_reset = true;
            self.encode_obs_scratch(&sensor.servo_rad, &sensor.yaw_rad, &gyro, &proj_g_flu, 0.0, false);
            let f = self.meta.frame_size;
            for t in 0..self.meta.history_len {
                self.history[t * f..(t + 1) * f].copy_from_slice(&self.frame_scratch[..f]);
            }
            self.sensor_acc = 0.0;
            self.policy_acc = 0.0;
            self.needs_recovery_reinit = false;
            self.safety
                .restart_soft_start(&safe_s, &safe_y, now_s.or(Some(sensor.timestamp_s)));
            if self.safety.cfg.soft_start_s > 1e-6 {
                status.soft_start_scale = 0.0;
            }
            return (safe_s, safe_y, status);
        }

        if self.stop_override {
            return (safe_s, safe_y, status);
        }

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
                    if !self.select_action() {
                        let (mut fb_s, mut fb_y, fb_st) = self.safety.step_nonfinite_fallback(
                            dt_s,
                            status.upright_cos,
                            status.max_abs_yaw_deg,
                            status.sensor_age_s,
                            status.soft_start_scale,
                        );
                        self.clamp_final_command_slew(&prev_s, &prev_y, &mut fb_s, &mut fb_y, dt_s);
                        self.safety.sync_last_safe(&fb_s, &fb_y);
                        self.servo_targets = fb_s;
                        self.yaw_targets = fb_y;
                        self.needs_recovery_reinit = true;
                        return (fb_s, fb_y, fb_st);
                    }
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
            if self.stop_override {
                self.servo_des = [self.ten_neutral; 12];
                self.yaw_des = [0.0; 5];
                self.prev_action = [0.0; 17];
            } else {
                let _ = self.select_action();
            }
            self.sensor_acc = 0.0;
            self.policy_acc = 0.0;
        }

        if self.stop_override {
            self.servo_des = [self.ten_neutral; 12];
            self.yaw_des = [0.0; 5];
            self.prev_action = [0.0; 17];
        }
        self.step_actuator(core_target, core_yaw, dt_tick);
        self.servo_targets = *core_target;
        self.yaw_targets = *core_yaw;
        if self.stop_override {
            return;
        }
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
                let _ = self.select_action();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ctrl(frame_size: usize) -> V2PolicyController {
        let raw = crate::hil_udp::tests::make_synthetic_v2_swb_bytes(frame_size, 16);
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic v2 swb");
        V2PolicyController::from_archive(archive).expect("V2PolicyController")
    }

    #[test]
    fn test_first_hardware_tick_preserves_latched_manual_estop() {
        let mut ctrl = make_ctrl(72);
        ctrl.trigger_manual_estop();
        let mut s = V2SensorReading::default();
        s.timestamp_s = 0.0;
        let (_, _, st) = ctrl.step_hardware_tick(&s, 0.02, Some(0.0));
        assert!(!st.ok);
        assert!(st.estop_active);
        assert_ne!(st.faults & safety_fault::MANUAL_ESTOP, 0);

        // Explicit clear_estop permits subsequent healthy ticks
        ctrl.clear_estop();
        s.timestamp_s = 0.02;
        let (_, _, st2) = ctrl.step_hardware_tick(&s, 0.02, Some(0.02));
        assert!(st2.ok && !st2.estop_active);
    }

    #[test]
    fn test_71d_command_updates_v_cmd_rejects_steering_and_overrides_stop() {
        let mut ctrl = make_ctrl(71);
        assert!(!ctrl.tracking_mode);
        assert!((ctrl.v_cmd - 0.22).abs() < 1e-12);

        // Reject unsupported steering on 71D
        assert!(ctrl.try_set_command(0.15, 0.25, 0.0).is_err());
        // Reject negative velocity on 71D
        assert!(ctrl.try_set_command(-0.1, 0.0, 0.0).is_err());

        // Stop command updates v_cmd=0 and activates stop_override outside neural inference
        ctrl.try_set_command(0.0, 0.0, 1.0).expect("stop accepted");
        assert_eq!(ctrl.v_cmd, 0.0);
        assert!(ctrl.stop_override);
        let mut s = V2SensorReading::default();
        s.servo_rad = [1.2; 12];
        s.yaw_rad = [0.15; 5];
        s.timestamp_s = 0.0;
        ctrl.reset_from_hardware(&s, 0.0);
        for k in 1..=10 {
            s.timestamp_s = k as f64 * 0.02;
            let (sc, yc, st) = ctrl.step_hardware_tick(&s, 0.02, Some(s.timestamp_s));
            assert!(st.ok);
            assert_eq!(ctrl.prev_action, [0.0; 17]);
            assert!(ctrl.servo_des.iter().all(|&v| (v - ctrl.ten_neutral).abs() < 1e-12));
            assert!(ctrl.yaw_des.iter().all(|&v| v.abs() < 1e-12));
            // Moves toward neutral without running policy inference
            assert!(sc[0] >= 1.2 - 1e-9 && yc[0] <= 0.15 + 1e-9);
        }
        // 71D encoding reflects v_cmd == 0.0 (never stale 0.88)
        ctrl.encode_obs_scratch(&s.servo_rad, &s.yaw_rad, &s.gyro_rad_s, &s.proj_g, 0.0, false);
        assert_eq!(ctrl.frame_scratch[69], 0.0);

        // Stop+steering returns error AND still honors stop override
        ctrl.try_set_command(0.20, 0.0, 0.0).expect("resume");
        assert!(!ctrl.stop_override);
        assert!(ctrl.try_set_command(0.0, 0.3, 1.0).is_err());
        assert!(ctrl.stop_override);
        assert_eq!(ctrl.v_cmd, 0.0);
    }

    #[test]
    fn test_derated_actuator_envelope_and_validated_override() {
        let mut ctrl = make_ctrl(72);
        // Synthetic SWB header specifies 6.0 / 8.2 rad/s, but controller must enforce 2.0 rad/s (0.04 rad/20ms)
        assert_eq!(ctrl.servo_torque_limit_nm, 0.5);
        assert_eq!(ctrl.yaw_torque_limit_nm, 0.5);
        assert_eq!(ctrl.servo_speed_limit_rad_s, 2.0);
        assert_eq!(ctrl.effective_servo_slew_rad_s(), 2.0);

        // Attempted unvalidated mutation must still be capped at final boundary
        ctrl.servo_slew_rad_s = 10.0;
        ctrl.servo_speed_limit_rad_s = 10.0;
        assert_eq!(ctrl.effective_servo_slew_rad_s(), 2.0);
        let mut s = V2SensorReading::default();
        s.servo_rad = [0.6; 12];
        s.timestamp_s = 0.0;
        ctrl.reset_from_hardware(&s, 0.0);
        ctrl.servo_des = [2.4; 12];
        s.timestamp_s = 0.02;
        let (sc, _, st) = ctrl.step_hardware_tick(&s, 0.02, Some(0.02));
        assert!(st.ok);
        for i in 0..12 {
            assert!(
                (sc[i] - 0.6).abs() <= 0.04 + 1e-12,
                "servo[{i}] stepped {} > 0.04 rad in 20ms",
                (sc[i] - 0.6).abs()
            );
        }

        // Empty validation_ref must be rejected
        assert!(ctrl
            .apply_validated_actuator_profile("high_power", "  ", 1.77, 6.5, 6.0, 1.77, 6.5, 5.0)
            .is_err());
        assert!(!ctrl.override_profile_validated);

        // Properly validated override profile unlocks requested envelope
        ctrl.apply_validated_actuator_profile("bench_v2", "LAB-2026-001", 1.77, 6.5, 6.0, 1.77, 6.5, 5.0)
            .expect("validated profile");
        assert!(ctrl.override_profile_validated);
        assert_eq!(ctrl.effective_servo_slew_rad_s(), 6.0);
    }

    #[test]
    fn test_nonfinite_policy_output_latches_without_mutating_state() {
        let mut ctrl = make_ctrl(72);
        let mut s = V2SensorReading::default();
        s.timestamp_s = 0.0;
        ctrl.reset_from_hardware(&s, 0.0);
        ctrl.prev_action = [0.25; 17];
        ctrl.servo_des = [1.8; 12];
        ctrl.yaw_des = [0.1; 5];

        let mut bad = [0.1f32; 17];
        bad[7] = f32::NAN;
        assert!(!ctrl.apply_raw_action(&bad));
        assert!(ctrl.safety.estop_latched);
        assert_ne!(ctrl.safety.latched_faults & safety_fault::NONFINITE, 0);
        assert_eq!(ctrl.prev_action, [0.25; 17]);
        assert_eq!(ctrl.servo_des, [1.8; 12]);
        assert_eq!(ctrl.yaw_des, [0.1; 5]);

        ctrl.clear_estop();
        let mut inf_act = [0.0f32; 17];
        inf_act[16] = f32::INFINITY;
        assert!(!ctrl.apply_raw_action(&inf_act));
        assert!(ctrl.safety.estop_latched);
        assert_ne!(ctrl.safety.latched_faults & safety_fault::NONFINITE, 0);
        assert_eq!(ctrl.prev_action, [0.25; 17]);
    }

    #[test]
    fn test_rejected_ticks_freeze_policy_state_and_recovery_reinits() {
        let mut ctrl = make_ctrl(72);
        let mut s = V2SensorReading::default();
        s.servo_rad = [1.3; 12];
        s.timestamp_s = 0.0;
        ctrl.reset_from_hardware(&s, 0.5);
        let hist_before = ctrl.history.clone();
        let prev_act_before = ctrl.prev_action;
        let prev_ten_before = ctrl.prev_ten;
        let dq_before = ctrl.dq_ten;
        let s_acc_before = ctrl.sensor_acc;
        let p_acc_before = ctrl.policy_acc;

        // Send rejected packets (bus_ok = false) across multiple policy intervals
        for k in 1..=6 {
            let mut s_bad = s;
            s_bad.bus_ok = false;
            s_bad.servo_rad = [2.2; 12];
            s_bad.timestamp_s = k as f64 * 0.02;
            let (_, _, st) = ctrl.step_hardware_tick(&s_bad, 0.02, Some(s_bad.timestamp_s));
            assert!(!st.ok);
        }
        assert_eq!(ctrl.history, hist_before);
        assert_eq!(ctrl.prev_action, prev_act_before);
        assert_eq!(ctrl.prev_ten, prev_ten_before);
        assert_eq!(ctrl.dq_ten, dq_before);
        assert_eq!(ctrl.sensor_acc, s_acc_before);
        assert_eq!(ctrl.policy_acc, p_acc_before);

        // Recover with a fresh healthy reading: reinitializes history/dq and restarts soft-start ramp
        let mut s_rec = V2SensorReading::default();
        s_rec.servo_rad = [1.45; 12];
        s_rec.timestamp_s = 0.14;
        let (_, _, st_rec) = ctrl.step_hardware_tick(&s_rec, 0.02, Some(0.14));
        assert!(st_rec.ok);
        assert_eq!(st_rec.soft_start_scale, 0.0);
        assert_eq!(ctrl.dq_ten, [0.0; 12]);
        assert_eq!(ctrl.prev_ten, [1.45; 12]);
        assert_eq!(ctrl.prev_action, [0.0; 17]);
    }
}
