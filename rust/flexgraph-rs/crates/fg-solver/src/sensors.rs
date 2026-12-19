//! Sim2Real IMU, 6-Axis Force/Torque Wrench Sensor, and `MjcfSensorBank` (`sensors`).
//!
//! Pure-Rust CPU/Rayon port of `flexgraph.sensors.imu_contact_gpu`:
//! - Deterministic counter-based SplitMix64 + Box-Muller Gaussian PRNG matching the FP64
//!   CUDA `fg_imu_randn_pair` kernel bit-for-bit.
//! - [`ImuSensor`]: lever-arm kinematics `a_site = a_body + alpha x r_w + w x (w x r_w)`,
//!   proper acceleration `R_imu^T (a_site - gravity)`, gyro, optional magnetometer,
//!   cross-axis misalignment & scale, constant bias, Allan-variance Brownian bias walk,
//!   white Gaussian noise, and saturation.
//! - [`ForceTorqueSensor`]: spatial wrench frame transform with optional mounting lever-arm
//!   shift, gravity compensation (`m * g_loc` and `com_local x m * g_loc`), 1st-order low-pass
//!   filter, thermal drift, tare baseline subtraction, noise, clipping, and order packing.
//! - [`MjcfSensorBank`]: compiled from `SensorSpecRs` + `ArticulationTreeRs` producing flat
//!   observation vectors in MuJoCo `d.sensordata` declaration order with Rayon batch support.

use crate::featherstone::ArticulationTreeRs;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

const JOINT_FREE_CODE: u8 = 0;
const JOINT_FIXED_CODE: u8 = 1;
const JOINT_REVOLUTE_CODE: u8 = 2;
const JOINT_PRISMATIC_CODE: u8 = 3;
const JOINT_SPHERICAL_CODE: u8 = 4;

// ============================================================================
// Compact Pure-Rust Math & Deterministic PRNG Helpers
// ============================================================================

#[inline(always)]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline(always)]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline(always)]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

#[inline(always)]
fn v3_unit(a: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(a).max(1e-15);
    [a[0] / n, a[1] / n, a[2] / n]
}

#[inline(always)]
fn q4_unit(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1e-15 {
        let inv = 1.0 / n;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline(always)]
fn q4_conj(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline(always)]
fn q4_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + b[3] * a[0] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] + b[3] * a[1] + a[2] * b[0] - a[0] * b[2],
        a[3] * b[2] + b[3] * a[2] + a[0] * b[1] - a[1] * b[0],
        a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
    ]
}

#[inline(always)]
fn q4_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[0], q[1], q[2]];
    let t = v3_scale(v3_cross(qv, v), 2.0);
    v3_add(v3_add(v, v3_scale(t, q[3])), v3_cross(qv, t))
}

#[inline(always)]
fn q4_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

#[inline(always)]
fn m3_eye() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

#[inline(always)]
fn m3_transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline(always)]
fn m3_mul_v3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
fn m3_mul_t_v3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
fn m3_mul_m3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            let aik = a[i][k];
            for j in 0..3 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

#[inline(always)]
fn mat9_mul_v3(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

#[inline(always)]
fn v6_add(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

#[inline(always)]
fn plucker_motion(e: [[f64; 3]; 3], r: [f64; 3], vp: [f64; 6]) -> [f64; 6] {
    let wp = [vp[0], vp[1], vp[2]];
    let up = [vp[3], vp[4], vp[5]];
    let wi = m3_mul_v3(e, wp);
    let ui = m3_mul_v3(e, v3_add(up, v3_cross(wp, r)));
    [wi[0], wi[1], wi[2], ui[0], ui[1], ui[2]]
}

#[inline(always)]
fn spatial_cross_motion(v1: [f64; 6], v2: [f64; 6]) -> [f64; 6] {
    let w1 = [v1[0], v1[1], v1[2]];
    let u1 = [v1[3], v1[4], v1[5]];
    let w2 = [v2[0], v2[1], v2[2]];
    let u2 = [v2[3], v2[4], v2[5]];
    let cw = v3_cross(w1, w2);
    let cu = v3_add(v3_cross(w1, u2), v3_cross(u1, w2));
    [cw[0], cw[1], cw[2], cu[0], cu[1], cu[2]]
}

/// SplitMix64 mixing identical to CUDA `fg_imu_randn_pair`.
#[inline(always)]
fn splitmix64(mut s: u64) -> u64 {
    s = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    s = (s ^ (s >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    s ^ (s >> 31)
}

/// Deterministic Box-Muller pair matching FP64 `fg_imu_randn_pair` bit-for-bit.
#[inline]
fn randn_pair(seed: u64, idx: u64) -> (f64, f64) {
    let s0 = seed
        ^ idx
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0x243f_6a88_85a3_08d3);
    let h1 = splitmix64(s0);
    let h2 = splitmix64(h1.wrapping_add(0x9e37_79b9_7f4a_7c15));
    let u1 = (((h1 >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
    let u2 = (((h2 >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0);
    let rad = (-2.0 * u1.clamp(1e-15, 1.0).ln()).sqrt();
    let ang = TAU * u2;
    (rad * ang.cos(), rad * ang.sin())
}

#[inline]
fn scale_misalignment(scale: [f64; 3], raw: &[f64; 9]) -> [f64; 9] {
    [
        scale[0] * raw[0],
        scale[0] * raw[1],
        scale[0] * raw[2],
        scale[1] * raw[3],
        scale[1] * raw[4],
        scale[1] * raw[5],
        scale[2] * raw[6],
        scale[2] * raw[7],
        scale[2] * raw[8],
    ]
}

// ============================================================================
// 1. Sim2Real IMU Sensor (Accelerometer, Gyro, Optional Magnetometer)
// ============================================================================

/// Configuration for a Sim2Real IMU (`xyzw` quaternions, `+Z` up world).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImuSensorCfg {
    pub gravity: [f64; 3],
    pub offset_pos: [f64; 3],
    pub offset_quat: [f64; 4],
    pub accel_noise_std: [f64; 3],
    pub gyro_noise_std: [f64; 3],
    pub accel_bias_const: [f64; 3],
    pub gyro_bias_const: [f64; 3],
    pub accel_bias_init_std: f64,
    pub gyro_bias_init_std: f64,
    pub accel_bias_rw: f64,
    pub gyro_bias_rw: f64,
    pub accel_scale: [f64; 3],
    pub gyro_scale: [f64; 3],
    pub cross_axis_misalignment: [f64; 9],
    pub mag_field_world: Option<[f64; 3]>,
    pub mag_noise_std: [f64; 3],
    pub accel_clip: Option<[f64; 2]>,
    pub gyro_clip: Option<[f64; 2]>,
    pub seed: u64,
}

impl Default for ImuSensorCfg {
    fn default() -> Self {
        Self {
            gravity: [0.0, 0.0, -9.81],
            offset_pos: [0.0; 3],
            offset_quat: [0.0, 0.0, 0.0, 1.0],
            accel_noise_std: [0.0; 3],
            gyro_noise_std: [0.0; 3],
            accel_bias_const: [0.0; 3],
            gyro_bias_const: [0.0; 3],
            accel_bias_init_std: 0.0,
            gyro_bias_init_std: 0.0,
            accel_bias_rw: 0.0,
            gyro_bias_rw: 0.0,
            accel_scale: [1.0; 3],
            gyro_scale: [1.0; 3],
            cross_axis_misalignment: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            mag_field_world: None,
            mag_noise_std: [0.0; 3],
            accel_clip: None,
            gyro_clip: None,
            seed: 0,
        }
    }
}

impl ImuSensorCfg {
    /// Skew-symmetric small-angle misalignment matrix matching `_parse_misalignment_matrix(eps)`.
    #[inline]
    pub fn misalignment_from_eps(eps: f64) -> [f64; 9] {
        if eps == 0.0 {
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, -eps, eps, eps, 1.0, -eps, -eps, eps, 1.0]
        }
    }
}

/// Persistent filter/drift/PRNG state for one IMU instance.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ImuState {
    pub prev_lin_vel: [f64; 3],
    pub prev_ang_vel: [f64; 3],
    pub has_prev: bool,
    pub accel_bias: [f64; 3],
    pub gyro_bias: [f64; 3],
    pub rng_step: u64,
}

/// Input rigid-body kinematic state for updating an IMU.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImuInput {
    pub quat_xyzw: [f64; 4],
    pub ang_vel_w: [f64; 3],
    pub lin_acc_w: Option<[f64; 3]>,
    pub ang_acc_w: Option<[f64; 3]>,
    pub lin_vel_w: Option<[f64; 3]>,
}

impl Default for ImuInput {
    fn default() -> Self {
        Self {
            quat_xyzw: [0.0, 0.0, 0.0, 1.0],
            ang_vel_w: [0.0; 3],
            lin_acc_w: None,
            ang_acc_w: None,
            lin_vel_w: None,
        }
    }
}

/// Measured IMU sample in the sensor mounting frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ImuReading {
    pub lin_acc: [f64; 3],
    pub ang_vel: [f64; 3],
    pub mag: Option<[f64; 3]>,
}

/// Sim2Real 6/9-axis IMU sensor with lever-arm kinematics, bias walk, misalignment, and clipping.
#[derive(Clone, Debug)]
pub struct ImuSensor {
    cfg: ImuSensorCfg,
    offset_quat: [f64; 4],
    accel_mat: [f64; 9],
    gyro_mat: [f64; 9],
    state: ImuState,
}

impl ImuSensor {
    pub fn new(cfg: ImuSensorCfg) -> Self {
        let offset_quat = q4_unit(cfg.offset_quat);
        let accel_mat = scale_misalignment(cfg.accel_scale, &cfg.cross_axis_misalignment);
        let gyro_mat = scale_misalignment(cfg.gyro_scale, &cfg.cross_axis_misalignment);
        let mut sensor = Self {
            cfg,
            offset_quat,
            accel_mat,
            gyro_mat,
            state: ImuState::default(),
        };
        sensor.reset(0);
        sensor
    }

    #[inline]
    pub fn cfg(&self) -> &ImuSensorCfg {
        &self.cfg
    }

    #[inline]
    pub fn state(&self) -> &ImuState {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut ImuState {
        &mut self.state
    }

    /// Reset velocity FD history and resample initial static biases for `env_idx`.
    pub fn reset(&mut self, env_idx: usize) {
        let mut next = self.state.clone();
        self.reset_state(&mut next, env_idx);
        self.state = next;
    }

    fn reset_state(&self, st: &mut ImuState, env_idx: usize) {
        st.prev_lin_vel = [0.0; 3];
        st.prev_ang_vel = [0.0; 3];
        st.has_prev = false;
        st.rng_step = st.rng_step.wrapping_add(1);

        let seed = self.cfg.seed
            ^ st.rng_step
                .wrapping_mul(0xd6e8_feb8_6659_fd93)
                .wrapping_add(0x1111);
        let idx = env_idx as u64;
        if self.cfg.accel_bias_init_std.is_finite() && self.cfg.accel_bias_init_std > 0.0 {
            let (z0, z1) = randn_pair(seed, idx * 4);
            let (z2, _) = randn_pair(seed, idx * 4 + 1);
            let s = self.cfg.accel_bias_init_std;
            st.accel_bias = [s * z0, s * z1, s * z2];
        } else {
            st.accel_bias = [0.0; 3];
        }
        if self.cfg.gyro_bias_init_std.is_finite() && self.cfg.gyro_bias_init_std > 0.0 {
            let (z0, z1) = randn_pair(seed, idx * 4 + 2);
            let (z2, _) = randn_pair(seed, idx * 4 + 3);
            let s = self.cfg.gyro_bias_init_std;
            st.gyro_bias = [s * z0, s * z1, s * z2];
        } else {
            st.gyro_bias = [0.0; 3];
        }
    }

    /// Update a single internal state and return the measured IMU reading.
    pub fn update(&mut self, input: &ImuInput, dt: f64, add_noise: bool) -> ImuReading {
        let mut st = self.state.clone();
        let reading = self.update_state(&mut st, 0, input, dt, add_noise);
        self.state = st;
        reading
    }

    /// Stateless-per-call update against an external `ImuState` (safe for Rayon batching).
    pub fn update_state(
        &self,
        st: &mut ImuState,
        env_idx: usize,
        input: &ImuInput,
        dt: f64,
        add_noise: bool,
    ) -> ImuReading {
        let q_body = q4_unit(input.quat_xyzw);
        let q_imu = q4_unit(q4_mul(q_body, self.offset_quat));
        let q_imu_inv = q4_conj(q_imu);

        let w_w = input.ang_vel_w;
        let vel_fd_mode = input.lin_acc_w.is_none() && input.lin_vel_w.is_some();

        let (a_body, alpha_w) = if vel_fd_mode {
            let v_w = input.lin_vel_w.unwrap_or([0.0; 3]);
            let (ab, aw) = if st.has_prev && dt > 0.0 {
                let inv_dt = 1.0 / dt;
                let ab = v3_scale(v3_sub(v_w, st.prev_lin_vel), inv_dt);
                let aw = match input.ang_acc_w {
                    Some(aa) => aa,
                    None => v3_scale(v3_sub(w_w, st.prev_ang_vel), inv_dt),
                };
                (ab, aw)
            } else {
                ([0.0; 3], input.ang_acc_w.unwrap_or([0.0; 3]))
            };
            st.prev_lin_vel = v_w;
            st.prev_ang_vel = w_w;
            st.has_prev = true;
            (ab, aw)
        } else {
            (
                input.lin_acc_w.unwrap_or([0.0; 3]),
                input.ang_acc_w.unwrap_or([0.0; 3]),
            )
        };

        let r_w = q4_rotate(q_body, self.cfg.offset_pos);
        let axr = v3_cross(alpha_w, r_w);
        let wxr = v3_cross(w_w, r_w);
        let wxwxr = v3_cross(w_w, wxr);
        let a_site = v3_add(a_body, v3_add(axr, wxwxr));
        let a_spec_w = v3_sub(a_site, self.cfg.gravity);

        let f_imu = q4_rotate(q_imu_inv, a_spec_w);
        let w_imu = q4_rotate(q_imu_inv, w_w);

        let mut f_scaled = mat9_mul_v3(&self.accel_mat, f_imu);
        let mut w_scaled = mat9_mul_v3(&self.gyro_mat, w_imu);

        let mut mag = self.cfg.mag_field_world.map(|bw| q4_rotate(q_imu_inv, bw));

        st.rng_step = st.rng_step.wrapping_add(1);
        if add_noise {
            let sqrt_dt = if dt.is_finite() && dt > 0.0 {
                dt.sqrt()
            } else {
                0.0
            };
            let seed = self.cfg.seed
                ^ st.rng_step
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(0x7777);
            let idx = env_idx as u64;

            let a_rw = self.cfg.accel_bias_rw * sqrt_dt;
            if a_rw.is_finite() && a_rw > 0.0 {
                let (z0, z1) = randn_pair(seed, idx * 10);
                let (z2, _) = randn_pair(seed, idx * 10 + 1);
                st.accel_bias[0] += a_rw * z0;
                st.accel_bias[1] += a_rw * z1;
                st.accel_bias[2] += a_rw * z2;
            }
            let g_rw = self.cfg.gyro_bias_rw * sqrt_dt;
            if g_rw.is_finite() && g_rw > 0.0 {
                let (z0, z1) = randn_pair(seed, idx * 10 + 2);
                let (z2, _) = randn_pair(seed, idx * 10 + 3);
                st.gyro_bias[0] += g_rw * z0;
                st.gyro_bias[1] += g_rw * z1;
                st.gyro_bias[2] += g_rw * z2;
            }

            let an = self.cfg.accel_noise_std;
            let mut na = [0.0; 3];
            if (an[0].is_finite() && an[0] > 0.0)
                || (an[1].is_finite() && an[1] > 0.0)
                || (an[2].is_finite() && an[2] > 0.0)
            {
                let (z0, z1) = randn_pair(seed, idx * 10 + 4);
                let (z2, _) = randn_pair(seed, idx * 10 + 5);
                na = [
                    if an[0].is_finite() && an[0] > 0.0 { an[0] * z0 } else { 0.0 },
                    if an[1].is_finite() && an[1] > 0.0 { an[1] * z1 } else { 0.0 },
                    if an[2].is_finite() && an[2] > 0.0 { an[2] * z2 } else { 0.0 },
                ];
            }
            let gn = self.cfg.gyro_noise_std;
            let mut ng = [0.0; 3];
            if (gn[0].is_finite() && gn[0] > 0.0)
                || (gn[1].is_finite() && gn[1] > 0.0)
                || (gn[2].is_finite() && gn[2] > 0.0)
            {
                let (z0, z1) = randn_pair(seed, idx * 10 + 6);
                let (z2, _) = randn_pair(seed, idx * 10 + 7);
                ng = [
                    if gn[0].is_finite() && gn[0] > 0.0 { gn[0] * z0 } else { 0.0 },
                    if gn[1].is_finite() && gn[1] > 0.0 { gn[1] * z1 } else { 0.0 },
                    if gn[2].is_finite() && gn[2] > 0.0 { gn[2] * z2 } else { 0.0 },
                ];
            }

            for k in 0..3 {
                f_scaled[k] += self.cfg.accel_bias_const[k] + st.accel_bias[k] + na[k];
                w_scaled[k] += self.cfg.gyro_bias_const[k] + st.gyro_bias[k] + ng[k];
            }

            if let Some(ref mut m) = mag {
                let mn = self.cfg.mag_noise_std;
                if (mn[0].is_finite() && mn[0] > 0.0)
                    || (mn[1].is_finite() && mn[1] > 0.0)
                    || (mn[2].is_finite() && mn[2] > 0.0)
                {
                    let (z0, z1) = randn_pair(seed, idx * 10 + 8);
                    let (z2, _) = randn_pair(seed, idx * 10 + 9);
                    if mn[0].is_finite() && mn[0] > 0.0 { m[0] += mn[0] * z0; }
                    if mn[1].is_finite() && mn[1] > 0.0 { m[1] += mn[1] * z1; }
                    if mn[2].is_finite() && mn[2] > 0.0 { m[2] += mn[2] * z2; }
                }
            }
        }

        if let Some([lo, hi]) = self.cfg.accel_clip {
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                for v in &mut f_scaled {
                    *v = v.clamp(lo, hi);
                }
            }
        }
        if let Some([lo, hi]) = self.cfg.gyro_clip {
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                for v in &mut w_scaled {
                    *v = v.clamp(lo, hi);
                }
            }
        }

        ImuReading {
            lin_acc: f_scaled,
            ang_vel: w_scaled,
            mag,
        }
    }

    /// Reset a batch of `ImuState`s in parallel with Rayon.
    pub fn reset_batch(&self, states: &mut [ImuState]) {
        states
            .par_iter_mut()
            .enumerate()
            .for_each(|(env_idx, st)| self.reset_state(st, env_idx));
    }

    /// Update a batch of IMUs in parallel with Rayon.
    pub fn update_batch(
        &self,
        states: &mut [ImuState],
        inputs: &[ImuInput],
        dt: f64,
        add_noise: bool,
    ) -> Result<Vec<ImuReading>, String> {
        if states.len() != inputs.len() {
            return Err(format!(
                "states len {} != inputs len {}",
                states.len(),
                inputs.len()
            ));
        }
        let readings = states
            .par_iter_mut()
            .zip(inputs.par_iter())
            .enumerate()
            .map(|(env_idx, (st, inp))| self.update_state(st, env_idx, inp, dt, add_noise))
            .collect();
        Ok(readings)
    }
}

// ============================================================================
// 2. 6-Axis Force/Torque Wrench Sensor
// ============================================================================

/// Frame in which an input wrench is expressed before transformation into the sensor frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WrenchFrame {
    Local,
    Body,
    World,
}

/// Packing order of 6-axis wrench vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WrenchOrder {
    ForceTorque,
    TorqueForce,
}

/// Configuration for a 6-axis Force/Torque sensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ForceTorqueSensorCfg {
    pub gravity: [f64; 3],
    pub sensor_mass: f64,
    pub com_local: [f64; 3],
    pub offset_pos: [f64; 3],
    pub offset_quat: [f64; 4],
    pub cutoff_hz: f64,
    pub drift_rate_per_s: [f64; 6],
    pub bias_const: [f64; 6],
    pub force_noise_std: f64,
    pub torque_noise_std: f64,
    pub force_clip: Option<[f64; 2]>,
    pub torque_clip: Option<[f64; 2]>,
    pub wrench_order: WrenchOrder,
    pub seed: u64,
}

impl Default for ForceTorqueSensorCfg {
    fn default() -> Self {
        Self {
            gravity: [0.0, 0.0, -9.81],
            sensor_mass: 0.0,
            com_local: [0.0; 3],
            offset_pos: [0.0; 3],
            offset_quat: [0.0, 0.0, 0.0, 1.0],
            cutoff_hz: 0.0,
            drift_rate_per_s: [0.0; 6],
            bias_const: [0.0; 6],
            force_noise_std: 0.0,
            torque_noise_std: 0.0,
            force_clip: None,
            torque_clip: None,
            wrench_order: WrenchOrder::ForceTorque,
            seed: 0,
        }
    }
}

/// Persistent filter, drift, tare, and PRNG state for one FT sensor instance.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ForceTorqueState {
    pub lpf_state: [f64; 6],
    pub drift_state: [f64; 6],
    pub tare_offset: [f64; 6],
    pub last_pre_tare: [f64; 6],
    pub has_state: bool,
    pub tare_pending: bool,
    pub rng_step: u64,
}

/// Filtered, compensated, and tared 6-axis wrench sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ForceTorqueReading {
    pub wrench: [f64; 6],
    pub force: [f64; 3],
    pub torque: [f64; 3],
}

/// 6-axis Force/Torque sensor with frame transform, gravity compensation, LPF, drift, and tare.
#[derive(Clone, Debug)]
pub struct ForceTorqueSensor {
    cfg: ForceTorqueSensorCfg,
    offset_quat: [f64; 4],
    offset_quat_inv: [f64; 4],
    state: ForceTorqueState,
}

impl ForceTorqueSensor {
    pub fn new(cfg: ForceTorqueSensorCfg) -> Self {
        let offset_quat = q4_unit(cfg.offset_quat);
        let offset_quat_inv = q4_conj(offset_quat);
        Self {
            cfg,
            offset_quat,
            offset_quat_inv,
            state: ForceTorqueState::default(),
        }
    }

    #[inline]
    pub fn cfg(&self) -> &ForceTorqueSensorCfg {
        &self.cfg
    }

    #[inline]
    pub fn state(&self) -> &ForceTorqueState {
        &self.state
    }

    pub fn reset(&mut self) {
        self.state = ForceTorqueState::default();
    }

    /// Capture the last pre-tare wrench as the zero baseline (or defer to next sample).
    pub fn tare(&mut self) {
        if self.state.has_state {
            self.state.tare_offset = self.state.last_pre_tare;
            self.state.tare_pending = false;
        } else {
            self.state.tare_pending = true;
        }
    }

    /// Process a single raw 6-axis wrench into the sensor frame.
    pub fn update(
        &mut self,
        wrench: [f64; 6],
        body_quat_xyzw: [f64; 4],
        dt: f64,
        frame: WrenchFrame,
        add_noise: bool,
    ) -> ForceTorqueReading {
        let mut st = self.state.clone();
        let reading = self.update_state(&mut st, 0, wrench, body_quat_xyzw, dt, frame, add_noise);
        self.state = st;
        reading
    }

    /// Process one wrench against an external `ForceTorqueState` (safe for Rayon batching).
    #[allow(clippy::too_many_arguments)]
    pub fn update_state(
        &self,
        st: &mut ForceTorqueState,
        env_idx: usize,
        wrench: [f64; 6],
        body_quat_xyzw: [f64; 4],
        dt: f64,
        frame: WrenchFrame,
        add_noise: bool,
    ) -> ForceTorqueReading {
        let q_body = q4_unit(body_quat_xyzw);
        let q_sens = q4_unit(q4_mul(q_body, self.offset_quat));
        let q_sens_inv = q4_conj(q_sens);

        let (f_in, t_in) = match self.cfg.wrench_order {
            WrenchOrder::ForceTorque => ([wrench[0], wrench[1], wrench[2]], [wrench[3], wrench[4], wrench[5]]),
            WrenchOrder::TorqueForce => ([wrench[3], wrench[4], wrench[5]], [wrench[0], wrench[1], wrench[2]]),
        };

        let (mut f_loc, mut t_loc) = match frame {
            WrenchFrame::Local => (f_in, t_in),
            WrenchFrame::Body => {
                // Shift moment from body origin to sensor origin before rotating into sensor axes.
                let t_at_sens = v3_sub(t_in, v3_cross(self.cfg.offset_pos, f_in));
                (
                    q4_rotate(self.offset_quat_inv, f_in),
                    q4_rotate(self.offset_quat_inv, t_at_sens),
                )
            }
            WrenchFrame::World => {
                let r_w = q4_rotate(q_body, self.cfg.offset_pos);
                let t_at_sens = v3_sub(t_in, v3_cross(r_w, f_in));
                (
                    q4_rotate(q_sens_inv, f_in),
                    q4_rotate(q_sens_inv, t_at_sens),
                )
            }
        };

        // Gravity compensation for mass mounted downstream of the sensor cell
        if self.cfg.sensor_mass.is_finite() && self.cfg.sensor_mass != 0.0 {
            let g_loc = q4_rotate(q_sens_inv, self.cfg.gravity);
            let mg = v3_scale(g_loc, self.cfg.sensor_mass);
            let rxmg = v3_cross(self.cfg.com_local, mg);
            f_loc = v3_sub(f_loc, mg);
            t_loc = v3_sub(t_loc, rxmg);
        }

        let w_comp = [f_loc[0], f_loc[1], f_loc[2], t_loc[0], t_loc[1], t_loc[2]];
        let dt_pos = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let lpf = if !st.has_state
            || !self.cfg.cutoff_hz.is_finite()
            || self.cfg.cutoff_hz <= 0.0
            || dt_pos <= 0.0
        {
            w_comp
        } else {
            let alpha = (1.0 - (-TAU * self.cfg.cutoff_hz * dt_pos).exp()).clamp(0.0, 1.0);
            let oma = 1.0 - alpha;
            let mut filtered = [0.0; 6];
            for k in 0..6 {
                filtered[k] = oma * st.lpf_state[k] + alpha * w_comp[k];
            }
            filtered
        };
        st.lpf_state = lpf;
        st.has_state = true;

        let mut pre_tare = [0.0; 6];
        for k in 0..6 {
            if dt_pos > 0.0 && self.cfg.drift_rate_per_s[k].is_finite() {
                st.drift_state[k] += self.cfg.drift_rate_per_s[k] * dt_pos;
            }
            pre_tare[k] = lpf[k] + st.drift_state[k] + self.cfg.bias_const[k];
        }
        st.last_pre_tare = pre_tare;
        if st.tare_pending {
            st.tare_offset = pre_tare;
            st.tare_pending = false;
        }

        let mut w_out = [0.0; 6];
        for k in 0..6 {
            w_out[k] = pre_tare[k] - st.tare_offset[k];
        }

        st.rng_step = st.rng_step.wrapping_add(1);
        if add_noise {
            let seed = self.cfg.seed
                ^ st.rng_step
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(0x5555);
            let idx = env_idx as u64;
            if self.cfg.force_noise_std.is_finite() && self.cfg.force_noise_std > 0.0 {
                let (z0, z1) = randn_pair(seed, idx * 4);
                let (z2, _) = randn_pair(seed, idx * 4 + 1);
                let fs = self.cfg.force_noise_std;
                w_out[0] += fs * z0;
                w_out[1] += fs * z1;
                w_out[2] += fs * z2;
            }
            if self.cfg.torque_noise_std.is_finite() && self.cfg.torque_noise_std > 0.0 {
                let (z0, z1) = randn_pair(seed, idx * 4 + 2);
                let (z2, _) = randn_pair(seed, idx * 4 + 3);
                let ts = self.cfg.torque_noise_std;
                w_out[3] += ts * z0;
                w_out[4] += ts * z1;
                w_out[5] += ts * z2;
            }
        }

        if let Some([lo, hi]) = self.cfg.force_clip {
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                for k in 0..3 {
                    w_out[k] = w_out[k].clamp(lo, hi);
                }
            }
        }
        if let Some([lo, hi]) = self.cfg.torque_clip {
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                for k in 3..6 {
                    w_out[k] = w_out[k].clamp(lo, hi);
                }
            }
        }

        let force = [w_out[0], w_out[1], w_out[2]];
        let torque = [w_out[3], w_out[4], w_out[5]];
        let packed = match self.cfg.wrench_order {
            WrenchOrder::ForceTorque => w_out,
            WrenchOrder::TorqueForce => [w_out[3], w_out[4], w_out[5], w_out[0], w_out[1], w_out[2]],
        };
        ForceTorqueReading {
            wrench: packed,
            force,
            torque,
        }
    }
}

// ============================================================================
// 3. MJCF SensorBank (MuJoCo `d.sensordata` Ordering Parity + Rayon Batch)
// ============================================================================

/// Quaternion packing order for `framequat` / `ballquat` outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuatOrder {
    Wxyz,
    Xyzw,
}

/// Supported MJCF sensor descriptor mirroring Python `flexgraph.assets_zoo.importers.SensorSpec`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorSpecRs {
    pub name: String,
    pub kind: String,
    pub dim: usize,
    #[serde(default)]
    pub target_kind: String,
    #[serde(default)]
    pub target_name: String,
    #[serde(default = "default_neg1")]
    pub body_idx: i32,
    #[serde(default = "default_neg1")]
    pub joint_idx: i32,
    #[serde(default)]
    pub local_pos: [f64; 3],
    #[serde(default = "default_quat_id")]
    pub site_quat_xyzw: [f64; 4],
    #[serde(default)]
    pub noise: f64,
    #[serde(default)]
    pub cutoff: f64,
    #[serde(default)]
    pub attrs: BTreeMap<String, String>,
}

fn default_neg1() -> i32 {
    -1
}

fn default_quat_id() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

impl SensorSpecRs {
    pub fn new(name: impl Into<String>, kind: impl Into<String>, dim: usize) -> Self {
        Self {
            name: name.into(),
            kind: kind.into(),
            dim,
            target_kind: String::new(),
            target_name: String::new(),
            body_idx: -1,
            joint_idx: -1,
            local_pos: [0.0; 3],
            site_quat_xyzw: [0.0, 0.0, 0.0, 1.0],
            noise: 0.0,
            cutoff: 0.0,
            attrs: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug)]
struct CompiledMjcfSensor {
    kind: String,
    dim: usize,
    offset: usize,
    graph_body_idx: i32,
    tree_body_idx: i32,
    r_sim_local: [f64; 3],
    site_quat_xyzw: [f64; 4],
    q_idx: i32,
    v_idx: i32,
    j_nq: usize,
    j_nv: usize,
    act_idx: i32,
    touch_idx: i32,
    noise: f64,
}

/// Snapshot of kinematic fields from `ArticulationTreeRs` kept `Send + Sync` inside `MjcfSensorBank`.
#[derive(Clone, Debug)]
struct TreeKinSnapshot {
    n_bodies: usize,
    n_q: usize,
    n_v: usize,
    parent: Vec<i32>,
    joint_type: Vec<u8>,
    q_offset: Vec<usize>,
    v_offset: Vec<usize>,
    x_t_pos: Vec<[f64; 3]>,
    x_t_quat: Vec<[f64; 4]>,
    axis_local: Vec<[f64; 3]>,
    gravity: [f64; 3],
}

/// Single-environment inputs for [`MjcfSensorBank::evaluate_into`].
pub struct MjcfSensorBankInput<'a> {
    pub q: Option<&'a [f64]>,
    pub qd: Option<&'a [f64]>,
    pub qdd: Option<&'a [f64]>,
    pub ctrl: Option<&'a [f64]>,
    pub touch_forces: Option<&'a [f64]>,
    pub body_wrenches_world: Option<&'a [[f64; 6]]>,
    pub sim_time: f64,
    pub apply_noise: bool,
    pub rng_step: u64,
}

struct FkAccState {
    p_w: Vec<[f64; 3]>,
    q_w: Vec<[f64; 4]>,
    r_w: Vec<[[f64; 3]; 3]>,
    v_b: Vec<[f64; 6]>,
    a_b: Vec<[f64; 6]>,
}

/// Unified CPU/Rayon sensor bank producing flat observation vectors in MuJoCo `d.sensordata` order.
#[derive(Clone, Debug)]
pub struct MjcfSensorBank {
    compiled: Vec<CompiledMjcfSensor>,
    sensor_names: Vec<String>,
    sensor_slices: BTreeMap<String, (usize, usize)>,
    total_dim: usize,
    n_touch: usize,
    quat_order: QuatOrder,
    seed: u64,
    kin: TreeKinSnapshot,
}

impl MjcfSensorBank {
    /// Compile a sensor bank from MJCF `SensorSpecRs` entries and an `ArticulationTreeRs`.
    pub fn new(
        sensors: &[SensorSpecRs],
        tree: &ArticulationTreeRs,
        quat_order: QuatOrder,
        seed: u64,
    ) -> Self {
        let mut tb_of_joint_idx: BTreeMap<i32, usize> = BTreeMap::new();
        let mut tb_of_joint_name: BTreeMap<&str, usize> = BTreeMap::new();
        let mut gb_of_body_name: BTreeMap<&str, usize> = BTreeMap::new();
        for tb in 0..tree.n_bodies {
            let jid = tree.joint_idx_of_body[tb];
            if jid >= 0 {
                tb_of_joint_idx.insert(jid, tb);
            }
            if !tree.joint_names[tb].is_empty() {
                tb_of_joint_name.insert(tree.joint_names[tb].as_str(), tb);
            }
            gb_of_body_name.insert(tree.body_names[tb].as_str(), tree.tree_to_graph_body[tb]);
        }
        let mut act_of_name: BTreeMap<&str, i32> = BTreeMap::new();
        for (i, name) in tree.act_names.iter().enumerate() {
            act_of_name.insert(name.as_str(), i as i32);
        }

        let mut compiled = Vec::with_capacity(sensors.len());
        let mut sensor_names = Vec::with_capacity(sensors.len());
        let mut sensor_slices = BTreeMap::new();
        let mut cursor = 0usize;
        let mut touch_cursor = 0i32;

        for sp in sensors {
            let mut gb = sp.body_idx;
            if gb < 0 && (sp.target_kind == "body" || sp.target_kind == "xbody") {
                if let Some(&mapped) = gb_of_body_name.get(sp.target_name.as_str()) {
                    gb = mapped as i32;
                }
            }
            let mut tb = if gb >= 0
                && (gb as usize) < tree.n_bodies
                && (gb as usize) < tree.graph_to_tree_body.len()
            {
                let mapped = tree.graph_to_tree_body[gb as usize];
                if mapped < tree.n_bodies {
                    mapped as i32
                } else {
                    -1
                }
            } else {
                -1
            };

            let r_sim_local = if tb >= 0 {
                let tbu = tb as usize;
                if sp.target_kind == "body" && sp.local_pos == [0.0, 0.0, 0.0] {
                    tree.com[tbu]
                } else {
                    v3_sub(sp.local_pos, tree.anchor_b[tbu])
                }
            } else {
                sp.local_pos
            };

            let j_tb = if sp.joint_idx >= 0 {
                tb_of_joint_idx.get(&sp.joint_idx).copied()
            } else {
                tb_of_joint_name.get(sp.target_name.as_str()).copied()
            };
            let act_idx = if sp.target_kind == "actuator" {
                act_of_name.get(sp.target_name.as_str()).copied().unwrap_or(-1)
            } else {
                -1
            };

            let (q_idx, v_idx, j_nq, j_nv) = if let Some(jtb) = j_tb {
                if gb < 0 && jtb < tree.tree_to_graph_body.len() {
                    tb = jtb as i32;
                    gb = tree.tree_to_graph_body[jtb] as i32;
                }
                (
                    tree.q_offset[jtb] as i32,
                    tree.v_offset[jtb] as i32,
                    tree.n_q_body[jtb],
                    tree.n_v_body[jtb],
                )
            } else if act_idx >= 0
                && (act_idx as usize) < tree.q_idx_of_act.len()
                && (act_idx as usize) < tree.v_idx_of_act.len()
            {
                let qi = tree.q_idx_of_act[act_idx as usize];
                let vi = tree.v_idx_of_act[act_idx as usize];
                (qi, vi, usize::from(qi >= 0), usize::from(vi >= 0))
            } else {
                (-1, -1, 0, 0)
            };

            let touch_idx = if sp.kind == "touch" {
                let id = touch_cursor;
                touch_cursor += 1;
                id
            } else {
                -1
            };

            compiled.push(CompiledMjcfSensor {
                kind: sp.kind.clone(),
                dim: sp.dim,
                offset: cursor,
                graph_body_idx: gb,
                tree_body_idx: tb,
                r_sim_local,
                site_quat_xyzw: q4_unit(sp.site_quat_xyzw),
                q_idx,
                v_idx,
                j_nq,
                j_nv,
                act_idx,
                touch_idx,
                noise: sp.noise,
            });
            sensor_names.push(sp.name.clone());
            sensor_slices.insert(sp.name.clone(), (cursor, cursor + sp.dim));
            cursor += sp.dim;
        }

        let kin = TreeKinSnapshot {
            n_bodies: tree.n_bodies,
            n_q: tree.n_q,
            n_v: tree.n_v,
            parent: tree.parent.clone(),
            joint_type: tree.joint_type.clone(),
            q_offset: tree.q_offset.clone(),
            v_offset: tree.v_offset.clone(),
            x_t_pos: tree.x_t_pos.clone(),
            x_t_quat: tree.x_t_quat.iter().map(|&q| q4_unit(q)).collect(),
            axis_local: tree.axis_local.iter().map(|&a| v3_unit(a)).collect(),
            gravity: tree.gravity,
        };

        Self {
            compiled,
            sensor_names,
            sensor_slices,
            total_dim: cursor,
            n_touch: touch_cursor as usize,
            quat_order,
            seed,
            kin,
        }
    }

    #[inline]
    pub fn total_dim(&self) -> usize {
        self.total_dim
    }

    #[inline]
    pub fn n_touch(&self) -> usize {
        self.n_touch
    }

    #[inline]
    pub fn sensor_names(&self) -> &[String] {
        &self.sensor_names
    }

    #[inline]
    pub fn sensor_slice(&self, name: &str) -> Option<(usize, usize)> {
        self.sensor_slices.get(name).copied()
    }

    fn compute_fk_acc(&self, q: &[f64], qd: Option<&[f64]>, qdd: Option<&[f64]>) -> FkAccState {
        let nb = self.kin.n_bodies;
        let mut p_w = vec![[0.0; 3]; nb];
        let mut q_w = vec![[0.0, 0.0, 0.0, 1.0]; nb];
        let mut r_w = vec![m3_eye(); nb];
        let mut v_b = vec![[0.0; 6]; nb];
        let mut a_b = vec![[0.0; 6]; nb];
        let grav = self.kin.gravity;

        for b in 0..nb {
            let jt = self.kin.joint_type[b];
            let par = self.kin.parent[b];
            let qo = self.kin.q_offset[b];
            let vo = self.kin.v_offset[b];

            if jt == JOINT_FREE_CODE {
                let pb = [q[qo], q[qo + 1], q[qo + 2]];
                let qb = q4_unit([q[qo + 3], q[qo + 4], q[qo + 5], q[qo + 6]]);
                let rb = q4_to_mat3(qb);
                let vb = match qd {
                    Some(v) => [v[vo], v[vo + 1], v[vo + 2], v[vo + 3], v[vo + 4], v[vo + 5]],
                    None => [0.0; 6],
                };
                let g_b = m3_mul_t_v3(rb, grav);
                let mut ab = [0.0, 0.0, 0.0, -g_b[0], -g_b[1], -g_b[2]];
                if let Some(a) = qdd {
                    for k in 0..6 {
                        ab[k] += a[vo + k];
                    }
                }
                p_w[b] = pb;
                q_w[b] = qb;
                r_w[b] = rb;
                v_b[b] = vb;
                a_b[b] = ab;
            } else if par < 0 {
                let pb = self.kin.x_t_pos[b];
                let qb = self.kin.x_t_quat[b];
                let rb = q4_to_mat3(qb);
                let g_b = m3_mul_t_v3(rb, grav);
                p_w[b] = pb;
                q_w[b] = qb;
                r_w[b] = rb;
                v_b[b] = [0.0; 6];
                a_b[b] = [0.0, 0.0, 0.0, -g_b[0], -g_b[1], -g_b[2]];
            } else {
                let p_idx = par as usize;
                let q_t = self.kin.x_t_quat[b];
                let r_t = self.kin.x_t_pos[b];
                let ax = self.kin.axis_local[b];
                let (q_rel, r_p, vj, aj) = match jt {
                    JOINT_FIXED_CODE => (q_t, r_t, [0.0; 6], [0.0; 6]),
                    JOINT_REVOLUTE_CODE => {
                        let half = 0.5 * q[qo];
                        let s = half.sin();
                        let q_j = [ax[0] * s, ax[1] * s, ax[2] * s, half.cos()];
                        let qdv = qd.map_or(0.0, |v| v[vo]);
                        let qddv = qdd.map_or(0.0, |a| a[vo]);
                        (
                            q4_unit(q4_mul(q_t, q_j)),
                            r_t,
                            [ax[0] * qdv, ax[1] * qdv, ax[2] * qdv, 0.0, 0.0, 0.0],
                            [ax[0] * qddv, ax[1] * qddv, ax[2] * qddv, 0.0, 0.0, 0.0],
                        )
                    }
                    JOINT_PRISMATIC_CODE => {
                        let r_p = v3_add(r_t, v3_scale(q4_rotate(q_t, ax), q[qo]));
                        let qdv = qd.map_or(0.0, |v| v[vo]);
                        let qddv = qdd.map_or(0.0, |a| a[vo]);
                        (
                            q_t,
                            r_p,
                            [0.0, 0.0, 0.0, ax[0] * qdv, ax[1] * qdv, ax[2] * qdv],
                            [0.0, 0.0, 0.0, ax[0] * qddv, ax[1] * qddv, ax[2] * qddv],
                        )
                    }
                    JOINT_SPHERICAL_CODE => {
                        let q_j = q4_unit([q[qo], q[qo + 1], q[qo + 2], q[qo + 3]]);
                        let vj = match qd {
                            Some(v) => [v[vo], v[vo + 1], v[vo + 2], 0.0, 0.0, 0.0],
                            None => [0.0; 6],
                        };
                        let aj = match qdd {
                            Some(a) => [a[vo], a[vo + 1], a[vo + 2], 0.0, 0.0, 0.0],
                            None => [0.0; 6],
                        };
                        (q4_unit(q4_mul(q_t, q_j)), r_t, vj, aj)
                    }
                    _ => (q_t, r_t, [0.0; 6], [0.0; 6]),
                };

                let e_b = m3_transpose(q4_to_mat3(q_rel));
                let pb = v3_add(p_w[p_idx], m3_mul_v3(r_w[p_idx], r_p));
                let qb = q4_unit(q4_mul(q_w[p_idx], q_rel));
                let rb = q4_to_mat3(qb);
                let vb = v6_add(plucker_motion(e_b, r_p, v_b[p_idx]), vj);
                let ab = v6_add(
                    v6_add(plucker_motion(e_b, r_p, a_b[p_idx]), aj),
                    spatial_cross_motion(vb, vj),
                );
                p_w[b] = pb;
                q_w[b] = qb;
                r_w[b] = rb;
                v_b[b] = vb;
                a_b[b] = ab;
            }
        }

        FkAccState {
            p_w,
            q_w,
            r_w,
            v_b,
            a_b,
        }
    }

    fn site_state(
        cs: &CompiledMjcfSensor,
        fk: &FkAccState,
    ) -> ([f64; 3], [f64; 4], [[f64; 3]; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let tb = cs.tree_body_idx as usize;
        let pb = fk.p_w[tb];
        let qb = fk.q_w[tb];
        let rb = fk.r_w[tb];
        let vb = fk.v_b[tb];
        let ab = fk.a_b[tb];
        let sq = cs.site_quat_xyzw;
        let r_sq = q4_to_mat3(sq);
        let r_sim = cs.r_sim_local;

        let p_site_w = v3_add(pb, m3_mul_v3(rb, r_sim));
        let q_site = q4_unit(q4_mul(qb, sq));
        let r_site_w = m3_mul_m3(rb, r_sq);

        let w_b = [vb[0], vb[1], vb[2]];
        let v_lin_b = [vb[3], vb[4], vb[5]];
        let alpha_b = [ab[0], ab[1], ab[2]];
        let a_sp_b = [ab[3], ab[4], ab[5]];

        let v_site_b = v3_add(v_lin_b, v3_cross(w_b, r_sim));
        let a_proper_b = v3_add(
            v3_add(a_sp_b, v3_cross(w_b, v_lin_b)),
            v3_add(v3_cross(alpha_b, r_sim), v3_cross(w_b, v3_cross(w_b, r_sim))),
        );
        let v_site_s = m3_mul_t_v3(r_sq, v_site_b);
        let w_site_s = m3_mul_t_v3(r_sq, w_b);
        let a_proper_s = m3_mul_t_v3(r_sq, a_proper_b);

        (p_site_w, q_site, r_site_w, v_site_s, w_site_s, a_proper_s)
    }

    fn evaluate_into_env(
        &self,
        env_idx: usize,
        input: &MjcfSensorBankInput<'_>,
        out: &mut [f64],
    ) -> Result<(), String> {
        if out.len() != self.total_dim {
            return Err(format!(
                "out buffer expected len {}, got {}",
                self.total_dim,
                out.len()
            ));
        }
        if self.total_dim == 0 {
            return Ok(());
        }
        if let Some(q) = input.q {
            if q.len() != self.kin.n_q {
                return Err(format!("q expected len {}, got {}", self.kin.n_q, q.len()));
            }
        }
        if let Some(qd) = input.qd {
            if qd.len() != self.kin.n_v {
                return Err(format!("qd expected len {}, got {}", self.kin.n_v, qd.len()));
            }
        }
        if let Some(qdd) = input.qdd {
            if qdd.len() != self.kin.n_v {
                return Err(format!(
                    "qdd expected len {}, got {}",
                    self.kin.n_v,
                    qdd.len()
                ));
            }
        }

        let fk = input
            .q
            .map(|q| self.compute_fk_acc(q, input.qd, input.qdd));
        let grav = self.kin.gravity;
        let mag_w = [0.0, 0.5, 0.0];
        let noise_seed = self.seed
            ^ input
                .rng_step
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add((env_idx as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));

        for (si, cs) in self.compiled.iter().enumerate() {
            let dst = &mut out[cs.offset..cs.offset + cs.dim];
            dst.fill(0.0);

            match cs.kind.as_str() {
                "accelerometer" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, _, _, _, a_s) = Self::site_state(cs, fk_s);
                            dst[..cs.dim.min(3)].copy_from_slice(&a_s[..cs.dim.min(3)]);
                        }
                    }
                }
                "gyro" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, _, _, w_s, _) = Self::site_state(cs, fk_s);
                            dst[..cs.dim.min(3)].copy_from_slice(&w_s[..cs.dim.min(3)]);
                        }
                    }
                }
                "velocimeter" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, _, v_s, _, _) = Self::site_state(cs, fk_s);
                            dst[..cs.dim.min(3)].copy_from_slice(&v_s[..cs.dim.min(3)]);
                        }
                    }
                }
                "framepos" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (p_s, _, _, _, _, _) = Self::site_state(cs, fk_s);
                            dst[..cs.dim.min(3)].copy_from_slice(&p_s[..cs.dim.min(3)]);
                        }
                    }
                }
                "framequat" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, q_s, _, _, _, _) = Self::site_state(cs, fk_s);
                            let packed = match self.quat_order {
                                QuatOrder::Wxyz => [q_s[3], q_s[0], q_s[1], q_s[2]],
                                QuatOrder::Xyzw => q_s,
                            };
                            dst[..cs.dim.min(4)].copy_from_slice(&packed[..cs.dim.min(4)]);
                        }
                    }
                }
                "framexaxis" | "frameyaxis" | "framezaxis" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, r_s, _, _, _) = Self::site_state(cs, fk_s);
                            let col = match cs.kind.as_str() {
                                "framexaxis" => 0,
                                "frameyaxis" => 1,
                                _ => 2,
                            };
                            let axis = [r_s[0][col], r_s[1][col], r_s[2][col]];
                            dst[..cs.dim.min(3)].copy_from_slice(&axis[..cs.dim.min(3)]);
                        }
                    }
                }
                "framelinvel" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, r_s, v_s, _, _) = Self::site_state(cs, fk_s);
                            let v_w = m3_mul_v3(r_s, v_s);
                            dst[..cs.dim.min(3)].copy_from_slice(&v_w[..cs.dim.min(3)]);
                        }
                    }
                }
                "frameangvel" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, r_s, _, w_s, _) = Self::site_state(cs, fk_s);
                            let w_w = m3_mul_v3(r_s, w_s);
                            dst[..cs.dim.min(3)].copy_from_slice(&w_w[..cs.dim.min(3)]);
                        }
                    }
                }
                "framelinacc" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, r_s, _, _, a_s) = Self::site_state(cs, fk_s);
                            let a_w = v3_add(m3_mul_v3(r_s, a_s), grav);
                            dst[..cs.dim.min(3)].copy_from_slice(&a_w[..cs.dim.min(3)]);
                        }
                    }
                }
                "frameangacc" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let tb = cs.tree_body_idx as usize;
                            let ab = fk_s.a_b[tb];
                            let alpha_w = m3_mul_v3(fk_s.r_w[tb], [ab[0], ab[1], ab[2]]);
                            dst[..cs.dim.min(3)].copy_from_slice(&alpha_w[..cs.dim.min(3)]);
                        }
                    }
                }
                "magnetometer" => {
                    if let Some(ref fk_s) = fk {
                        if cs.tree_body_idx >= 0 {
                            let (_, _, r_s, _, _, _) = Self::site_state(cs, fk_s);
                            let m_s = m3_mul_t_v3(r_s, mag_w);
                            dst[..cs.dim.min(3)].copy_from_slice(&m_s[..cs.dim.min(3)]);
                        }
                    }
                }
                "jointpos" | "actuatorpos" => {
                    if let Some(q) = input.q {
                        if cs.q_idx >= 0 {
                            let qi = cs.q_idx as usize;
                            if qi < q.len() {
                                let len = (q.len() - qi).min(cs.dim);
                                dst[..len].copy_from_slice(&q[qi..qi + len]);
                            }
                        }
                    }
                }
                "jointvel" | "actuatorvel" => {
                    if let Some(qd) = input.qd {
                        if cs.v_idx >= 0 {
                            let vi = cs.v_idx as usize;
                            if vi < qd.len() {
                                let len = (qd.len() - vi).min(cs.dim);
                                dst[..len].copy_from_slice(&qd[vi..vi + len]);
                            }
                        }
                    }
                }
                "ballquat" => {
                    if cs.dim >= 4 {
                        let q_loc = match input.q {
                            Some(q) if cs.q_idx >= 0 && cs.j_nq == 4 => {
                                let qi = cs.q_idx as usize;
                                if qi + 4 <= q.len() {
                                    q4_unit([q[qi], q[qi + 1], q[qi + 2], q[qi + 3]])
                                } else {
                                    [0.0, 0.0, 0.0, 1.0]
                                }
                            }
                            _ => [0.0, 0.0, 0.0, 1.0],
                        };
                        let packed = match self.quat_order {
                            QuatOrder::Wxyz => [q_loc[3], q_loc[0], q_loc[1], q_loc[2]],
                            QuatOrder::Xyzw => q_loc,
                        };
                        dst[..4].copy_from_slice(&packed);
                    }
                }
                "ballangvel" => {
                    if let Some(qd) = input.qd {
                        if cs.v_idx >= 0 && cs.j_nv == 3 && cs.dim >= 3 {
                            let vi = cs.v_idx as usize;
                            if vi + 3 <= qd.len() {
                                dst[..3].copy_from_slice(&qd[vi..vi + 3]);
                            }
                        }
                    }
                }
                "actuatorfrc" => {
                    if let Some(ctrl) = input.ctrl {
                        if cs.act_idx >= 0 && (cs.act_idx as usize) < ctrl.len() && cs.dim >= 1 {
                            dst[0] = ctrl[cs.act_idx as usize];
                        }
                    }
                }
                "touch" => {
                    if cs.dim >= 1 {
                        if let Some(tf) = input.touch_forces {
                            if cs.touch_idx >= 0 && (cs.touch_idx as usize) < tf.len() {
                                dst[0] = tf[cs.touch_idx as usize];
                            }
                        } else if let Some(bw) = input.body_wrenches_world {
                            if cs.graph_body_idx >= 0 && (cs.graph_body_idx as usize) < bw.len() {
                                let w = bw[cs.graph_body_idx as usize];
                                dst[0] = v3_norm([w[0], w[1], w[2]]);
                            }
                        }
                    }
                }
                "force" | "torque" => {
                    if let (Some(ref fk_s), Some(bw)) = (&fk, input.body_wrenches_world) {
                        if cs.tree_body_idx >= 0
                            && cs.graph_body_idx >= 0
                            && (cs.graph_body_idx as usize) < bw.len()
                        {
                            let (_, _, r_s, _, _, _) = Self::site_state(cs, fk_s);
                            let w = bw[cs.graph_body_idx as usize];
                            let vec_w = if cs.kind == "force" {
                                [w[0], w[1], w[2]]
                            } else {
                                [w[3], w[4], w[5]]
                            };
                            let vec_s = m3_mul_t_v3(r_s, vec_w);
                            dst[..cs.dim.min(3)].copy_from_slice(&vec_s[..cs.dim.min(3)]);
                        }
                    }
                }
                "clock" => {
                    if cs.dim >= 1 {
                        dst[0] = input.sim_time;
                    }
                }
                _ => {}
            }

            if input.apply_noise && cs.noise.is_finite() && cs.noise > 0.0 {
                let mut k = 0usize;
                while k < cs.dim {
                    let (z0, z1) = randn_pair(noise_seed, (si as u64) * 16 + (k as u64));
                    dst[k] += cs.noise * z0;
                    if k + 1 < cs.dim {
                        dst[k + 1] += cs.noise * z1;
                    }
                    k += 2;
                }
            }
        }
        Ok(())
    }

    /// Evaluate all sensors in declaration order into `out` (`len == total_dim`).
    pub fn evaluate_into(
        &self,
        input: &MjcfSensorBankInput<'_>,
        out: &mut [f64],
    ) -> Result<(), String> {
        self.evaluate_into_env(0, input, out)
    }

    /// Evaluate all sensors and return a freshly allocated flat observation vector.
    pub fn evaluate(&self, input: &MjcfSensorBankInput<'_>) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; self.total_dim];
        self.evaluate_into(input, &mut out)?;
        Ok(out)
    }

    /// Evaluate a batch of environments in parallel with Rayon into flat `[batch * total_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_batch_into(
        &self,
        batch: usize,
        q_batch: Option<&[f64]>,
        qd_batch: Option<&[f64]>,
        qdd_batch: Option<&[f64]>,
        ctrl_batch: Option<&[f64]>,
        sim_time: f64,
        apply_noise: bool,
        rng_step: u64,
        out: &mut [f64],
    ) -> Result<(), String> {
        let dim = self.total_dim;
        if out.len() != batch * dim {
            return Err(format!(
                "out expected len {}, got {}",
                batch * dim,
                out.len()
            ));
        }
        let nq = self.kin.n_q;
        let nv = self.kin.n_v;
        if let Some(q) = q_batch {
            if q.len() != batch * nq {
                return Err(format!("q_batch expected len {}, got {}", batch * nq, q.len()));
            }
        }
        if let Some(qd) = qd_batch {
            if qd.len() != batch * nv {
                return Err(format!(
                    "qd_batch expected len {}, got {}",
                    batch * nv,
                    qd.len()
                ));
            }
        }
        if let Some(qdd) = qdd_batch {
            if qdd.len() != batch * nv {
                return Err(format!(
                    "qdd_batch expected len {}, got {}",
                    batch * nv,
                    qdd.len()
                ));
            }
        }
        let ctrl_stride = ctrl_batch.map(|c| c.len() / batch.max(1)).unwrap_or(0);
        if let Some(ctrl) = ctrl_batch {
            if batch > 0 && ctrl.len() != batch * ctrl_stride {
                return Err(format!(
                    "ctrl_batch len {} not divisible by batch {batch}",
                    ctrl.len()
                ));
            }
        }
        if dim == 0 || batch == 0 {
            return Ok(());
        }

        out.par_chunks_mut(dim)
            .enumerate()
            .try_for_each(|(env_idx, out_row)| {
                let inp = MjcfSensorBankInput {
                    q: q_batch.map(|s| &s[env_idx * nq..(env_idx + 1) * nq]),
                    qd: qd_batch.map(|s| &s[env_idx * nv..(env_idx + 1) * nv]),
                    qdd: qdd_batch.map(|s| &s[env_idx * nv..(env_idx + 1) * nv]),
                    ctrl: ctrl_batch.map(|s| &s[env_idx * ctrl_stride..(env_idx + 1) * ctrl_stride]),
                    touch_forces: None,
                    body_wrenches_world: None,
                    sim_time,
                    apply_noise,
                    rng_step,
                };
                self.evaluate_into_env(env_idx, &inp, out_row)
            })
    }

    /// Convenience wrapper around [`Self::evaluate_batch_into`] returning `[batch * total_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_batch(
        &self,
        batch: usize,
        q_batch: Option<&[f64]>,
        qd_batch: Option<&[f64]>,
        qdd_batch: Option<&[f64]>,
        ctrl_batch: Option<&[f64]>,
        sim_time: f64,
        apply_noise: bool,
        rng_step: u64,
    ) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0; batch * self.total_dim];
        self.evaluate_batch_into(
            batch,
            q_batch,
            qd_batch,
            qdd_batch,
            ctrl_batch,
            sim_time,
            apply_noise,
            rng_step,
            &mut out,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::featherstone::build_go2_tree_rs;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn test_imu_static_gravity_and_tilted_frame() {
        let cfg = ImuSensorCfg {
            gravity: [0.0, 0.0, -9.81],
            mag_field_world: Some([0.0, 0.5, 0.0]),
            ..Default::default()
        };
        let mut imu = ImuSensor::new(cfg);

        // Level static body: accelerometer reads [0, 0, +9.81]
        let r0 = imu.update(&ImuInput::default(), 0.005, false);
        assert!((r0.lin_acc[0]).abs() < 1e-14);
        assert!((r0.lin_acc[1]).abs() < 1e-14);
        assert!((r0.lin_acc[2] - 9.81).abs() < 1e-14);
        assert_eq!(r0.ang_vel, [0.0; 3]);
        assert!((r0.mag.unwrap()[1] - 0.5).abs() < 1e-14);

        // Body pitched +90 deg about +Y: world +Z becomes body -X
        let half = 0.5 * FRAC_PI_2;
        let q_pitch = [0.0, half.sin(), 0.0, half.cos()];
        let r_tilt = imu.update(
            &ImuInput {
                quat_xyzw: q_pitch,
                ang_vel_w: [0.0, 0.0, 2.0],
                ..Default::default()
            },
            0.005,
            false,
        );
        assert!((r_tilt.lin_acc[0] - (-9.81)).abs() < 1e-12);
        assert!((r_tilt.lin_acc[1]).abs() < 1e-12);
        assert!((r_tilt.lin_acc[2]).abs() < 1e-12);
        // World +Z gyro maps to body -X gyro
        assert!((r_tilt.ang_vel[0] - (-2.0)).abs() < 1e-12);
        assert!(r_tilt.ang_vel[1].abs() < 1e-12);
        assert!(r_tilt.ang_vel[2].abs() < 1e-12);
    }

    #[test]
    fn test_imu_zero_noise_determinism_and_bias_walk_variance() {
        let cfg_clean = ImuSensorCfg {
            offset_pos: [0.2, 0.0, 0.0],
            accel_bias_const: [0.1, -0.2, 0.3],
            ..Default::default()
        };
        let mut s1 = ImuSensor::new(cfg_clean.clone());
        let mut s2 = ImuSensor::new(cfg_clean);
        let inp = ImuInput {
            ang_vel_w: [0.0, 0.0, 3.0],
            ..Default::default()
        };
        // Centripetal accel: w x (w x r) = [-9 * 0.2, 0, 0] = [-1.8, 0, 0]
        let r_ideal = s1.update(&inp, 0.01, false);
        assert!((r_ideal.lin_acc[0] - (-1.8)).abs() < 1e-12);
        assert!((r_ideal.lin_acc[2] - 9.81).abs() < 1e-12);
        // Determinism with constant bias enabled (zero noise std)
        let a = s1.update(&inp, 0.01, true);
        let b = s2.update(&inp, 0.01, true);
        assert_eq!(a, b);
        assert!((a.lin_acc[0] - (-1.7)).abs() < 1e-12);

        // Brownian bias random walk variance after T seconds equals sigma_rw^2 * T
        let sigma_rw = 0.05;
        let dt = 0.01;
        let steps = 100usize;
        let batch = 256usize;
        let cfg_rw = ImuSensorCfg {
            accel_bias_rw: sigma_rw,
            seed: 42,
            ..Default::default()
        };
        let sensor = ImuSensor::new(cfg_rw);
        let mut states = vec![ImuState::default(); batch];
        sensor.reset_batch(&mut states);
        let inputs = vec![ImuInput::default(); batch];
        for _ in 0..steps {
            sensor.update_batch(&mut states, &inputs, dt, true).unwrap();
        }
        let expected_var = sigma_rw * sigma_rw * (steps as f64) * dt;
        let sample_var: f64 = states
            .iter()
            .map(|st| st.accel_bias[0] * st.accel_bias[0])
            .sum::<f64>()
            / (batch as f64);
        assert!(
            sample_var > 0.4 * expected_var && sample_var < 2.2 * expected_var,
            "RW variance out of bounds: got {sample_var}, expected ~{expected_var}"
        );
    }

    #[test]
    fn test_ft_wrench_frame_transform_gravity_comp_and_tare() {
        let cfg = ForceTorqueSensorCfg {
            gravity: [0.0, 0.0, -9.81],
            sensor_mass: 2.0,
            com_local: [0.0, 0.0, -0.1],
            offset_pos: [1.0, 0.0, 0.0],
            cutoff_hz: 0.0,
            ..Default::default()
        };
        let mut ft = ForceTorqueSensor::new(cfg);

        // Force [0, 0, 10] applied at sensor origin (1, 0, 0) produces torque [0, -10, 0] at body origin
        // After moment shift to sensor origin, torque vanishes; gravity comp subtracts m*g = [0, 0, -19.62]
        let out = ft.update(
            [0.0, 0.0, 10.0, 0.0, -10.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            0.005,
            WrenchFrame::Body,
            false,
        );
        assert!((out.force[2] - (10.0 - (-19.62))).abs() < 1e-12);
        assert!(out.torque[0].abs() < 1e-12);
        assert!(out.torque[1].abs() < 1e-12);
        assert!(out.torque[2].abs() < 1e-12);

        // Tare zeros subsequent identical reading
        ft.tare();
        let tared = ft.update(
            [0.0, 0.0, 10.0, 0.0, -10.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            0.005,
            WrenchFrame::Body,
            false,
        );
        for k in 0..6 {
            assert!(tared.wrench[k].abs() < 1e-12);
        }

        // World frame transform with 90 deg yaw about +Z: world +X maps to body -Y
        let cfg_yaw = ForceTorqueSensorCfg {
            sensor_mass: 0.0,
            ..Default::default()
        };
        let mut ft_w = ForceTorqueSensor::new(cfg_yaw);
        let half = 0.5 * FRAC_PI_2;
        let q_yaw = [0.0, 0.0, half.sin(), half.cos()];
        let rw = ft_w.update([5.0, 0.0, 0.0, 0.0, 0.0, 1.0], q_yaw, 0.005, WrenchFrame::World, false);
        assert!(rw.force[0].abs() < 1e-12);
        assert!((rw.force[1] - (-5.0)).abs() < 1e-12);
        assert!((rw.torque[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_mjcf_sensor_bank_go2_parity_and_batch() {
        let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
        let mut s_acc = SensorSpecRs::new("imu_acc", "accelerometer", 3);
        s_acc.target_kind = "body".into();
        s_acc.body_idx = 0;

        let mut s_gyro = SensorSpecRs::new("imu_gyro", "gyro", 3);
        s_gyro.target_kind = "body".into();
        s_gyro.body_idx = 0;

        let mut s_quat = SensorSpecRs::new("base_quat", "framequat", 4);
        s_quat.target_kind = "xbody".into();
        s_quat.body_idx = 0;

        let mut s_jpos = SensorSpecRs::new("fl_hip_pos", "jointpos", 1);
        s_jpos.target_kind = "joint".into();
        s_jpos.target_name = "FL_hip_joint".into();

        let mut s_jvel = SensorSpecRs::new("fl_thigh_vel", "jointvel", 1);
        s_jvel.target_kind = "joint".into();
        s_jvel.target_name = "FL_thigh_joint".into();

        let s_clk = SensorSpecRs::new("sim_clock", "clock", 1);

        let bank = MjcfSensorBank::new(
            &[s_acc, s_gyro, s_quat, s_jpos, s_jvel, s_clk],
            &go2,
            QuatOrder::Wxyz,
            7,
        );
        assert_eq!(bank.total_dim(), 13);
        assert_eq!(bank.sensor_slice("base_quat"), Some((6, 10)));

        let mut qd = vec![0.0; go2.n_v];
        qd[7] = 1.25; // FL_thigh_joint velocity
        let obs = bank
            .evaluate(&MjcfSensorBankInput {
                q: Some(&go2.q_default),
                qd: Some(&qd),
                qdd: None,
                ctrl: None,
                touch_forces: None,
                body_wrenches_world: None,
                sim_time: 0.42,
                apply_noise: false,
                rng_step: 0,
            })
            .unwrap();
        // Static upright torso accelerometer reads [0, 0, +9.81]
        assert!(obs[0].abs() < 1e-12 && obs[1].abs() < 1e-12);
        assert!((obs[2] - 9.81).abs() < 1e-12);
        // Identity quaternion in wxyz order -> [1, 0, 0, 0]
        assert!((obs[6] - 1.0).abs() < 1e-12 && obs[7].abs() < 1e-12);
        // FL_thigh_joint velocity = 1.25
        assert!((obs[11] - 1.25).abs() < 1e-12);
        // Clock = 0.42
        assert!((obs[12] - 0.42).abs() < 1e-12);

        // Batch evaluation matches single evaluation across rows
        let q_batch = [go2.q_default.as_slice(), go2.q_default.as_slice()].concat();
        let qd_batch = [qd.as_slice(), qd.as_slice()].concat();
        let obs_b = bank
            .evaluate_batch(2, Some(&q_batch), Some(&qd_batch), None, None, 0.42, false, 0)
            .unwrap();
        assert_eq!(obs_b.len(), 26);
        for k in 0..13 {
            assert!((obs_b[k] - obs[k]).abs() < 1e-15);
            assert!((obs_b[13 + k] - obs[k]).abs() < 1e-15);
        }
    }

    #[test]
    fn test_edge_cases_prng_dt_lpf_clips_empty_bank_and_spherical_joint() {
        // Box-Muller stays strictly finite across arbitrary seeds and indices.
        for seed in [0_u64, 1, u64::MAX] {
            for idx in [0_u64, 1, 1024, u64::MAX] {
                let (z0, z1) = randn_pair(seed, idx);
                assert!(z0.is_finite() && z1.is_finite());
            }
        }

        // IMU handles dt <= 0, NaN, Inf, and inverted clip bounds without panic or bias corruption.
        let mut imu = ImuSensor::new(ImuSensorCfg {
            accel_bias_rw: 0.5,
            gyro_bias_rw: 0.5,
            accel_clip: Some([10.0, -10.0]),
            gyro_clip: Some([f64::NAN, 1.0]),
            ..Default::default()
        });
        for dt in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            let r = imu.update(&ImuInput::default(), dt, true);
            assert!(r.lin_acc.iter().all(|v| v.is_finite()));
            assert!(r.ang_vel.iter().all(|v| v.is_finite()));
            assert_eq!(imu.state().accel_bias, [0.0; 3]);
            assert_eq!(imu.state().gyro_bias, [0.0; 3]);
        }

        // ForceTorqueSensor handles NaN/Inf cutoff_hz, dt, drift, and inverted clip bounds.
        let mut ft = ForceTorqueSensor::new(ForceTorqueSensorCfg {
            cutoff_hz: f64::NAN,
            drift_rate_per_s: [1.0; 6],
            force_clip: Some([5.0, -5.0]),
            torque_clip: Some([f64::NAN, 5.0]),
            ..Default::default()
        });
        let r_ft = ft.update([1.0, 2.0, 3.0, 0.1, 0.2, 0.3], [0.0, 0.0, 0.0, 1.0], f64::INFINITY, WrenchFrame::Local, false);
        assert!(r_ft.wrench.iter().all(|v| v.is_finite()));
        assert!(ft.state().lpf_state.iter().all(|v| v.is_finite()));
        assert_eq!(ft.state().drift_state, [0.0; 6]);

        let mut ft_hi = ForceTorqueSensor::new(ForceTorqueSensorCfg {
            cutoff_hz: 1e12,
            ..Default::default()
        });
        let _ = ft_hi.update([0.0; 6], [0.0, 0.0, 0.0, 1.0], 0.01, WrenchFrame::Local, false);
        let r_hi = ft_hi.update([4.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 0.01, WrenchFrame::Local, false);
        assert!((r_hi.force[0] - 4.0).abs() < 1e-12);

        // Empty sensor bank evaluates cleanly (single & batch).
        let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
        let empty_bank = MjcfSensorBank::new(&[], &go2, QuatOrder::Xyzw, 0);
        assert_eq!(empty_bank.total_dim(), 0);
        let obs_e = empty_bank
            .evaluate(&MjcfSensorBankInput {
                q: Some(&go2.q_default),
                qd: None,
                qdd: None,
                ctrl: None,
                touch_forces: None,
                body_wrenches_world: None,
                sim_time: 0.0,
                apply_noise: false,
                rng_step: 0,
            })
            .unwrap();
        assert!(obs_e.is_empty());
        let obs_eb = empty_bank
            .evaluate_batch(4, None, None, None, None, 0.0, false, 0)
            .unwrap();
        assert!(obs_eb.is_empty());

        // Spherical joint ballquat, ballangvel, and accelerometer propagation.
        let mut sph_tree = go2;
        sph_tree.joint_type[1] = JOINT_SPHERICAL_CODE;
        sph_tree.n_q_body[1] = 4;
        sph_tree.n_v_body[1] = 3;
        let mut q_off = 0usize;
        let mut v_off = 0usize;
        for b in 0..sph_tree.n_bodies {
            sph_tree.q_offset[b] = q_off;
            sph_tree.v_offset[b] = v_off;
            q_off += sph_tree.n_q_body[b];
            v_off += sph_tree.n_v_body[b];
        }
        sph_tree.n_q = q_off;
        sph_tree.n_v = v_off;
        let mut s_bq = SensorSpecRs::new("bq", "ballquat", 4);
        s_bq.joint_idx = sph_tree.joint_idx_of_body[1];
        let mut s_bw = SensorSpecRs::new("bw", "ballangvel", 3);
        s_bw.joint_idx = sph_tree.joint_idx_of_body[1];
        let mut s_acc = SensorSpecRs::new("acc", "accelerometer", 3);
        s_acc.body_idx = sph_tree.tree_to_graph_body[1] as i32;
        let sph_bank = MjcfSensorBank::new(&[s_bq, s_bw, s_acc], &sph_tree, QuatOrder::Wxyz, 1);

        let mut q_sph = vec![0.0; sph_tree.n_q];
        q_sph[6] = 1.0; // free base identity quat w=1
        let half = 0.5 * FRAC_PI_2;
        let q1 = sph_tree.q_offset[1];
        q_sph[q1..q1 + 4].copy_from_slice(&[0.0, 0.0, half.sin(), half.cos()]);
        let mut qd_sph = vec![0.0; sph_tree.n_v];
        let v1 = sph_tree.v_offset[1];
        qd_sph[v1..v1 + 3].copy_from_slice(&[0.3, -0.4, 0.5]);

        let out_sph = sph_bank
            .evaluate(&MjcfSensorBankInput {
                q: Some(&q_sph),
                qd: Some(&qd_sph),
                qdd: None,
                ctrl: None,
                touch_forces: None,
                body_wrenches_world: None,
                sim_time: 0.0,
                apply_noise: false,
                rng_step: 0,
            })
            .unwrap();
        assert!((out_sph[0] - half.cos()).abs() < 1e-12); // w
        assert!((out_sph[3] - half.sin()).abs() < 1e-12); // z
        assert!((out_sph[4] - 0.3).abs() < 1e-12);
        assert!((out_sph[5] - (-0.4)).abs() < 1e-12);
        assert!((out_sph[6] - 0.5).abs() < 1e-12);
        assert!(out_sph[7..10].iter().all(|v| v.is_finite()));
    }
}
