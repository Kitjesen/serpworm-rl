//! C-ABI (`cdylib`) exports for direct zero-dependency Python `ctypes` or C/C++ integration.
//!
//! # Safety Contract
//! All `extern "C"` entry points require callers to pass valid, aligned, non-overlapping pointers
//! for the specified array/struct sizes, and valid live handles obtained from `sw_runtime_load`.

#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use crate::model::MAX_RISK_DIM;
const FFI_V1_MAX_ACTION_DIM: usize = 16;
const FFI_V1_MAX_EST_DIM: usize = 8;
use crate::runtime::{MlpRuntime, SerpWormRuntime};
use crate::safety::{
    SafetyConfig, SensorReading, TimeoutMode, V2SensorReading, MAX_MLP_ACT_DIM,
};
use crate::v2_controller::V2PolicyController;

fn ffi_guard_i32<F: FnOnce() -> i32>(op: &str, f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => {
            set_last_error(format!("panic trapped across FFI boundary in {op}"));
            -3
        }
    }
}

fn ffi_guard_ptr<T, F: FnOnce() -> *mut T>(op: &str, f: F) -> *mut T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error(format!("panic trapped across FFI boundary in {op}"));
            std::ptr::null_mut()
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(msg: impl Into<String>) {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = msg.into();
    });
}

#[repr(C)]
pub struct SwModelInfoC {
    pub model_type_id: u32,
    pub frame_size: u32,
    pub history_len: u32,
    pub action_size: u32,
    pub est_size: u32,
    pub risk_size: u32,
    pub plan_horizon: u32,
    pub steps_per_action: u32,
    pub vx_scale: f64,
    pub wz_scale: f64,
}

#[repr(C)]
pub struct SwSensorC {
    pub servo_rad: [f64; 10],
    pub yaw_rad: [f64; 4],
    pub gyro_rad_s: [f64; 3],
    pub proj_g: [f64; 3],
    pub timestamp_s: f64,
    pub bus_ok: u8,
}

impl SwSensorC {
    fn to_rust(&self) -> SensorReading {
        SensorReading {
            servo_rad: self.servo_rad,
            yaw_rad: self.yaw_rad,
            gyro_rad_s: self.gyro_rad_s,
            proj_g: self.proj_g,
            timestamp_s: self.timestamp_s,
            bus_ok: self.bus_ok != 0,
        }
    }
}

#[repr(C)]
pub struct SwSafetyConfigC {
    pub yaw_hard_limit_deg: f64,
    pub servo_min_deg: f64,
    pub servo_max_deg: f64,
    pub servo_neutral_deg: f64,
    pub min_upright_cos: f64,
    pub bus_timeout_s: f64,
    pub hard_timeout_s: f64,
    pub timeout_mode: u32,
    pub neutral_ramp_rate_rad_s: f64,
    pub estop_on_joint_limit: u8,
    pub estop_on_tilt: u8,
    pub risk_damping_enabled: u8,
    pub risk_damping_threshold: f64,
    pub risk_damping_min_scale: f64,
}

#[repr(C)]
pub struct SwPolicyStepOutC {
    pub raw_action: [f64; FFI_V1_MAX_ACTION_DIM],
    pub physical_action: [f64; FFI_V1_MAX_ACTION_DIM],
    pub servo_des_rad: [f64; 10],
    pub yaw_des_rad: [f64; 4],
    pub est_raw: [f64; FFI_V1_MAX_EST_DIM],
    pub risk_raw: [f64; MAX_RISK_DIM],
    pub action_len: u32,
    pub est_len: u32,
    pub risk_len: u32,
    pub latency_us: f64,
}

#[repr(C)]
pub struct SwServoTickOutC {
    pub servo_cmd_rad: [f64; 10],
    pub yaw_cmd_rad: [f64; 4],
    pub ok: u8,
    pub estop_active: u8,
    pub mode: u8,
    pub faults: u32,
    pub upright_cos: f64,
    pub max_abs_yaw_deg: f64,
    pub sensor_age_s: f64,
    pub latency_us: f64,
}

#[repr(C)]
pub struct SwBenchStatsC {
    pub iters: u32,
    pub min_us: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
}

/// Copy the last thread-local error message into `out_buf` (NUL-terminated). Returns byte length.
#[no_mangle]
pub unsafe extern "C" fn sw_last_error(out_buf: *mut c_char, buf_len: u32) -> i32 {
    ffi_guard_i32("sw_last_error", || {
        if out_buf.is_null() || buf_len == 0 {
            return 0;
        }
        LAST_ERROR.with(|cell| {
            let msg = cell.borrow();
            let bytes = msg.as_bytes();
            let copy_len = bytes.len().min((buf_len as usize).saturating_sub(1));
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, copy_len);
            *(out_buf as *mut u8).add(copy_len) = 0;
            copy_len as i32
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_load(
    path_utf8: *const c_char,
    apply_frame_flip: u8,
    simulate_bus_delay: u8,
) -> *mut SerpWormRuntime {
    ffi_guard_ptr("sw_runtime_load", || {
        if path_utf8.is_null() {
            set_last_error("null path pointer");
            return std::ptr::null_mut();
        }
        let path_str = match CStr::from_ptr(path_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 path: {e}"));
                return std::ptr::null_mut();
            }
        };
        match SerpWormRuntime::from_swb_file(
            path_str,
            apply_frame_flip != 0,
            simulate_bus_delay != 0,
        ) {
            Ok(rt) => Box::into_raw(Box::new(rt)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_free(handle: *mut SerpWormRuntime) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_info(
    handle: *const SerpWormRuntime,
    out_info: *mut SwModelInfoC,
) -> i32 {
    ffi_guard_i32("sw_runtime_info", || {
        if handle.is_null() || out_info.is_null() {
            set_last_error("null pointer in sw_runtime_info");
            return -1;
        }
        let rt = &*handle;
        *out_info = SwModelInfoC {
            model_type_id: rt.meta.model_type.id(),
            frame_size: rt.meta.frame_size as u32,
            history_len: rt.meta.history_len as u32,
            action_size: rt.meta.action_size as u32,
            est_size: rt.meta.est_size as u32,
            risk_size: rt.meta.risk_size as u32,
            plan_horizon: rt.meta.plan_horizon as u32,
            steps_per_action: rt.steps_per_action as u32,
            vx_scale: rt.vx_scale,
            wz_scale: rt.wz_scale,
        };
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_set_safety(
    handle: *mut SerpWormRuntime,
    cfg: *const SwSafetyConfigC,
) -> i32 {
    ffi_guard_i32("sw_runtime_set_safety", || {
        if handle.is_null() || cfg.is_null() {
            set_last_error("null pointer in sw_runtime_set_safety");
            return -1;
        }
        let rt = &mut *handle;
        let c = &*cfg;
        rt.set_safety_config(SafetyConfig {
            yaw_hard_limit_deg: c.yaw_hard_limit_deg,
            servo_min_deg: c.servo_min_deg,
            servo_max_deg: c.servo_max_deg,
            servo_neutral_deg: c.servo_neutral_deg,
            min_upright_cos: c.min_upright_cos,
            bus_timeout_s: c.bus_timeout_s,
            hard_timeout_s: c.hard_timeout_s,
            timeout_mode: if c.timeout_mode == 0 {
                TimeoutMode::HoldLastSafe
            } else {
                TimeoutMode::SoftNeutralRamp
            },
            neutral_ramp_rate_rad_s: c.neutral_ramp_rate_rad_s,
            estop_on_joint_limit: c.estop_on_joint_limit != 0,
            estop_on_tilt: c.estop_on_tilt != 0,
            risk_damping_enabled: c.risk_damping_enabled != 0,
            risk_damping_threshold: c.risk_damping_threshold,
            risk_damping_min_scale: c.risk_damping_min_scale,
        });
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_infer(
    handle: *mut SerpWormRuntime,
    obs_ptr: *const f32,
    obs_len: u32,
    out_action: *mut f32,
    out_est: *mut f32,
    out_risk: *mut f32,
) -> i32 {
    ffi_guard_i32("sw_runtime_infer", || {
        if handle.is_null() || obs_ptr.is_null() || out_action.is_null() {
            set_last_error("null pointer in sw_runtime_infer");
            return -1;
        }
        let rt = &mut *handle;
        let expected_obs = rt.meta.history_len * rt.meta.frame_size;
        if (obs_len as usize) != expected_obs {
            set_last_error(format!(
                "sw_runtime_infer obs_len ({obs_len}) != expected ({expected_obs})"
            ));
            return -2;
        }
        let obs = slice::from_raw_parts(obs_ptr, obs_len as usize);
        match rt.infer_raw(obs) {
            Ok(res) => {
                std::ptr::copy_nonoverlapping(res.action.as_ptr(), out_action, res.action_len);
                if !out_est.is_null() && res.est_len > 0 {
                    std::ptr::copy_nonoverlapping(res.est.as_ptr(), out_est, res.est_len);
                }
                if !out_risk.is_null() && res.risk_len > 0 {
                    std::ptr::copy_nonoverlapping(res.risk.as_ptr(), out_risk, res.risk_len);
                }
                0
            }
            Err(e) => {
                set_last_error(e);
                -2
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_reset(
    handle: *mut SerpWormRuntime,
    sensor: *const SwSensorC,
    cmd3: *const f64,
    mode_id: i32,
    path_obs4: *const f64,
) -> i32 {
    ffi_guard_i32("sw_runtime_reset", || {
        if handle.is_null() || sensor.is_null() || cmd3.is_null() {
            set_last_error("null pointer in sw_runtime_reset");
            return -1;
        }
        let rt = &mut *handle;
        let s = (*sensor).to_rust();
        let c = slice::from_raw_parts(cmd3, 3);
        let path_opt = if path_obs4.is_null() {
            None
        } else {
            let p = slice::from_raw_parts(path_obs4, 4);
            Some([p[0], p[1], p[2], p[3]])
        };
        rt.reset(&s, [c[0], c[1], c[2]], mode_id, path_opt);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_begin_policy_step(
    handle: *mut SerpWormRuntime,
    has_cmd: u8,
    cmd3: *const f64,
    has_mode: u8,
    mode_id: i32,
    has_path: u8,
    path_obs4: *const f64,
    out_step: *mut SwPolicyStepOutC,
) -> i32 {
    ffi_guard_i32("sw_runtime_begin_policy_step", || {
        if handle.is_null() || out_step.is_null() {
            set_last_error("null pointer in sw_runtime_begin_policy_step");
            return -1;
        }
        let rt = &mut *handle;
        let cmd_opt = if has_cmd != 0 && !cmd3.is_null() {
            let c = slice::from_raw_parts(cmd3, 3);
            Some([c[0], c[1], c[2]])
        } else {
            None
        };
        let mode_opt = if has_mode != 0 { Some(mode_id) } else { None };
        let path_opt = if has_path != 0 && !path_obs4.is_null() {
            let p = slice::from_raw_parts(path_obs4, 4);
            Some([p[0], p[1], p[2], p[3]])
        } else {
            None
        };
        match rt.begin_policy_step(cmd_opt, mode_opt, path_opt) {
            Ok(res) => {
                let mut raw_action = [0.0f64; FFI_V1_MAX_ACTION_DIM];
                let mut physical_action = [0.0f64; FFI_V1_MAX_ACTION_DIM];
                let mut est_raw = [0.0f64; FFI_V1_MAX_EST_DIM];
                let a_n = res.action_len.min(FFI_V1_MAX_ACTION_DIM);
                let e_n = res.est_len.min(FFI_V1_MAX_EST_DIM);
                raw_action[..a_n].copy_from_slice(&res.raw_action[..a_n]);
                physical_action[..a_n].copy_from_slice(&res.physical_action[..a_n]);
                est_raw[..e_n].copy_from_slice(&res.est_raw[..e_n]);
                *out_step = SwPolicyStepOutC {
                    raw_action,
                    physical_action,
                    servo_des_rad: res.servo_des_rad,
                    yaw_des_rad: res.yaw_des_rad,
                    est_raw,
                    risk_raw: res.risk_raw,
                    action_len: res.action_len as u32,
                    est_len: res.est_len as u32,
                    risk_len: res.risk_len as u32,
                    latency_us: res.latency_us,
                };
                0
            }
            Err(e) => {
                set_last_error(e);
                -2
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_compute_servo_command(
    handle: *mut SerpWormRuntime,
    sensor: *const SwSensorC,
    has_dt: u8,
    dt_s: f64,
    has_now: u8,
    now_s: f64,
    out_tick: *mut SwServoTickOutC,
) -> i32 {
    ffi_guard_i32("sw_runtime_compute_servo_command", || {
        if handle.is_null() || sensor.is_null() || out_tick.is_null() {
            set_last_error("null pointer in sw_runtime_compute_servo_command");
            return -1;
        }
        let rt = &mut *handle;
        let s = (*sensor).to_rust();
        let res = rt.compute_servo_command(
            &s,
            if has_dt != 0 { Some(dt_s) } else { None },
            if has_now != 0 { Some(now_s) } else { None },
        );
        *out_tick = SwServoTickOutC {
            servo_cmd_rad: res.servo_cmd_rad,
            yaw_cmd_rad: res.yaw_cmd_rad,
            ok: if res.safety.ok { 1 } else { 0 },
            estop_active: if res.safety.estop_active { 1 } else { 0 },
            mode: res.safety.mode as u8,
            faults: res.safety.faults,
            upright_cos: res.safety.upright_cos,
            max_abs_yaw_deg: res.safety.max_abs_yaw_deg,
            sensor_age_s: res.safety.sensor_age_s,
            latency_us: res.latency_us,
        };
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_ingest_sensor(
    handle: *mut SerpWormRuntime,
    sensor: *const SwSensorC,
    is_reset: u8,
) -> i32 {
    ffi_guard_i32("sw_runtime_ingest_sensor", || {
        if handle.is_null() || sensor.is_null() {
            set_last_error("null pointer in sw_runtime_ingest_sensor");
            return -1;
        }
        let rt = &mut *handle;
        let s = (*sensor).to_rust();
        rt.ingest_sensor(&s, is_reset != 0);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_end_policy_step(
    handle: *mut SerpWormRuntime,
    has_cmd: u8,
    cmd3: *const f64,
    has_mode: u8,
    mode_id: i32,
    has_path: u8,
    path_obs4: *const f64,
) -> i32 {
    ffi_guard_i32("sw_runtime_end_policy_step", || {
        if handle.is_null() {
            set_last_error("null pointer in sw_runtime_end_policy_step");
            return -1;
        }
        let rt = &mut *handle;
        let cmd_opt = if has_cmd != 0 && !cmd3.is_null() {
            let c = slice::from_raw_parts(cmd3, 3);
            Some([c[0], c[1], c[2]])
        } else {
            None
        };
        let mode_opt = if has_mode != 0 { Some(mode_id) } else { None };
        let path_opt = if has_path != 0 && !path_obs4.is_null() {
            let p = slice::from_raw_parts(path_obs4, 4);
            Some([p[0], p[1], p[2], p[3]])
        } else {
            None
        };
        rt.end_policy_step(cmd_opt, mode_opt, path_opt);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_trigger_manual_estop(handle: *mut SerpWormRuntime) -> i32 {
    ffi_guard_i32("sw_runtime_trigger_manual_estop", || {
        if handle.is_null() {
            return -1;
        }
        (*handle).safety.trigger_manual_estop();
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_clear_estop(handle: *mut SerpWormRuntime) -> i32 {
    ffi_guard_i32("sw_runtime_clear_estop", || {
        if handle.is_null() {
            return -1;
        }
        (*handle).safety.clear_estop();
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_get_history(
    handle: *const SerpWormRuntime,
    out_buf: *mut f32,
    max_len: u32,
) -> i32 {
    ffi_guard_i32("sw_runtime_get_history", || {
        if handle.is_null() || out_buf.is_null() {
            return -1;
        }
        let rt = &*handle;
        if (max_len as usize) < rt.history.len() {
            set_last_error("history output buffer too small");
            return -2;
        }
        std::ptr::copy_nonoverlapping(rt.history.as_ptr(), out_buf, rt.history.len());
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_get_targets(
    handle: *const SerpWormRuntime,
    out_servo10: *mut f64,
    out_yaw4: *mut f64,
) -> i32 {
    ffi_guard_i32("sw_runtime_get_targets", || {
        if handle.is_null() || out_servo10.is_null() || out_yaw4.is_null() {
            return -1;
        }
        let rt = &*handle;
        std::ptr::copy_nonoverlapping(rt.servo_targets.as_ptr(), out_servo10, 10);
        std::ptr::copy_nonoverlapping(rt.yaw_targets.as_ptr(), out_yaw4, 4);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_runtime_bench_us(
    handle: *mut SerpWormRuntime,
    iters: u32,
    warmup: u32,
    out_stats: *mut SwBenchStatsC,
) -> i32 {
    ffi_guard_i32("sw_runtime_bench_us", || {
        if handle.is_null() || out_stats.is_null() {
            return -1;
        }
        let rt = &mut *handle;
        let s = rt.bench_inference(iters as usize, warmup as usize);
        *out_stats = SwBenchStatsC {
            iters: s.iters as u32,
            min_us: s.min_us,
            mean_us: s.mean_us,
            p50_us: s.p50_us,
            p95_us: s.p95_us,
            p99_us: s.p99_us,
            max_us: s.max_us,
        };
        0
    })
}

// ---------------------------------------------------------------------------
// Universal MLP Policy Runtime C-ABI (`sw_mlp_*`)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct SwMlpInfoC {
    pub obs_dim: u32,
    pub act_dim: u32,
    pub num_layers: u32,
    pub activation_id: u32,
    pub normalize_obs: u8,
    pub output_tanh: u8,
    pub _pad: [u8; 2],
    pub total_params: u32,
    pub file_bytes: u32,
    pub crc32: u32,
    pub action_clip: f64,
    pub policy_dt_s: f64,
    pub sensor_dt_s: f64,
    pub action_scale: [f64; MAX_MLP_ACT_DIM],
    pub q_default: [f64; MAX_MLP_ACT_DIM],
    pub robot_name: [c_char; 64],
}

#[repr(C)]
pub struct SwMlpStepOutC {
    pub raw_action: [f64; MAX_MLP_ACT_DIM],
    pub clamped_action: [f64; MAX_MLP_ACT_DIM],
    pub q_target: [f64; MAX_MLP_ACT_DIM],
    pub tau_cmd: [f64; MAX_MLP_ACT_DIM],
    pub act_len: u32,
    pub faults: u32,
    pub ok: u8,
    pub estop_active: u8,
    pub mode: u8,
    pub _pad: [u8; 5],
    pub upright_cos: f64,
    pub max_joint_excess_rad: f64,
    pub sensor_age_s: f64,
    pub latency_us: f64,
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_load(path_utf8: *const c_char) -> *mut MlpRuntime {
    ffi_guard_ptr("sw_mlp_load", || {
        if path_utf8.is_null() {
            set_last_error("null path pointer in sw_mlp_load");
            return std::ptr::null_mut();
        }
        let path_str = match CStr::from_ptr(path_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 path: {e}"));
                return std::ptr::null_mut();
            }
        };
        match MlpRuntime::from_swb_file(path_str) {
            Ok(rt) => Box::into_raw(Box::new(rt)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_free(handle: *mut MlpRuntime) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_info(
    handle: *const MlpRuntime,
    out_info: *mut SwMlpInfoC,
) -> i32 {
    ffi_guard_i32("sw_mlp_info", || {
        if handle.is_null() || out_info.is_null() {
            set_last_error("null pointer in sw_mlp_info");
            return -1;
        }
        let rt = &*handle;
        let mut action_scale = [0.0f64; MAX_MLP_ACT_DIM];
        let mut q_default = [0.0f64; MAX_MLP_ACT_DIM];
        let n = rt.meta.act_dim.min(MAX_MLP_ACT_DIM);
        action_scale[..n].copy_from_slice(&rt.meta.action_scale[..n]);
        q_default[..n].copy_from_slice(&rt.meta.q_default[..n]);

        let mut robot_name = [0 as c_char; 64];
        let rb = rt.meta.robot_name.as_bytes();
        let copy_n = rb.len().min(63);
        for i in 0..copy_n {
            robot_name[i] = rb[i] as c_char;
        }

        *out_info = SwMlpInfoC {
            obs_dim: rt.model.obs_dim as u32,
            act_dim: rt.model.act_dim as u32,
            num_layers: rt.model.num_layers() as u32,
            activation_id: rt.model.activation.id(),
            normalize_obs: if rt.model.has_obs_norm() { 1 } else { 0 },
            output_tanh: if rt.model.output_tanh { 1 } else { 0 },
            _pad: [0; 2],
            total_params: rt.total_params as u32,
            file_bytes: rt.file_bytes as u32,
            crc32: rt.crc32,
            action_clip: rt.meta.action_clip,
            policy_dt_s: rt.meta.policy_dt_s,
            sensor_dt_s: rt.meta.sensor_dt_s,
            action_scale,
            q_default,
            robot_name,
        };
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_reset(
    handle: *mut MlpRuntime,
    q_init: *const f64,
    q_len: u32,
    has_ts: u8,
    timestamp_s: f64,
) -> i32 {
    ffi_guard_i32("sw_mlp_reset", || {
        if handle.is_null() {
            set_last_error("null handle in sw_mlp_reset");
            return -1;
        }
        let rt = &mut *handle;
        let q_opt = if !q_init.is_null() && q_len > 0 {
            if (q_len as usize) != rt.model.act_dim {
                set_last_error(format!(
                    "sw_mlp_reset q_len ({q_len}) != act_dim ({})",
                    rt.model.act_dim
                ));
                return -2;
            }
            Some(slice::from_raw_parts(q_init, q_len as usize))
        } else {
            None
        };
        let ts_opt = if has_ts != 0 { Some(timestamp_s) } else { None };
        rt.reset(q_opt, ts_opt);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_infer(
    handle: *mut MlpRuntime,
    obs_ptr: *const f32,
    obs_len: u32,
    out_action: *mut f32,
    out_len: u32,
) -> i32 {
    ffi_guard_i32("sw_mlp_infer", || {
        if handle.is_null() || obs_ptr.is_null() || out_action.is_null() {
            set_last_error("null pointer in sw_mlp_infer");
            return -1;
        }
        let rt = &mut *handle;
        if (obs_len as usize) != rt.model.obs_dim {
            set_last_error(format!(
                "sw_mlp_infer obs_len ({obs_len}) != obs_dim ({})",
                rt.model.obs_dim
            ));
            return -2;
        }
        if (out_len as usize) != rt.model.act_dim {
            set_last_error(format!(
                "sw_mlp_infer out_len ({out_len}) != act_dim ({})",
                rt.model.act_dim
            ));
            return -2;
        }
        let obs = slice::from_raw_parts(obs_ptr, obs_len as usize);
        let out = slice::from_raw_parts_mut(out_action, out_len as usize);
        match rt.infer(obs, out) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(e);
                -2
            }
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sw_mlp_step_guarded(
    handle: *mut MlpRuntime,
    obs_ptr: *const f32,
    obs_len: u32,
    q_meas: *const f64,
    qd_meas: *const f64,
    dof_len: u32,
    proj_g_z: f64,
    timestamp_s: f64,
    has_dt: u8,
    dt_s: f64,
    has_now: u8,
    now_s: f64,
    bus_ok: u8,
    out_step: *mut SwMlpStepOutC,
) -> i32 {
    ffi_guard_i32("sw_mlp_step_guarded", || {
        if handle.is_null()
            || obs_ptr.is_null()
            || q_meas.is_null()
            || qd_meas.is_null()
            || out_step.is_null()
        {
            set_last_error("null pointer in sw_mlp_step_guarded");
            return -1;
        }
        let rt = &mut *handle;
        if (obs_len as usize) != rt.model.obs_dim {
            set_last_error(format!(
                "sw_mlp_step_guarded obs_len ({obs_len}) != obs_dim ({})",
                rt.model.obs_dim
            ));
            return -2;
        }
        if (dof_len as usize) != rt.model.act_dim {
            set_last_error(format!(
                "sw_mlp_step_guarded dof_len ({dof_len}) != act_dim ({})",
                rt.model.act_dim
            ));
            return -2;
        }
        let obs = slice::from_raw_parts(obs_ptr, obs_len as usize);
        let qm = slice::from_raw_parts(q_meas, dof_len as usize);
        let qdm = slice::from_raw_parts(qd_meas, dof_len as usize);
        match rt.step_guarded(
            obs,
            qm,
            qdm,
            proj_g_z,
            timestamp_s,
            if has_dt != 0 { Some(dt_s) } else { None },
            if has_now != 0 { Some(now_s) } else { None },
            bus_ok != 0,
        ) {
            Ok(res) => {
                *out_step = SwMlpStepOutC {
                    raw_action: res.raw_action,
                    clamped_action: res.clamped_action,
                    q_target: res.q_target,
                    tau_cmd: res.tau_cmd,
                    act_len: res.act_len as u32,
                    faults: res.safety.faults,
                    ok: if res.safety.ok { 1 } else { 0 },
                    estop_active: if res.safety.estop_active { 1 } else { 0 },
                    mode: res.safety.mode as u8,
                    _pad: [0; 5],
                    upright_cos: res.safety.upright_cos,
                    max_joint_excess_rad: res.safety.max_joint_excess_rad,
                    sensor_age_s: res.safety.sensor_age_s,
                    latency_us: res.latency_us,
                };
                0
            }
            Err(e) => {
                set_last_error(e);
                -2
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_trigger_manual_estop(handle: *mut MlpRuntime) -> i32 {
    ffi_guard_i32("sw_mlp_trigger_manual_estop", || {
        if handle.is_null() {
            return -1;
        }
        (*handle).safety.trigger_manual_estop();
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_clear_estop(handle: *mut MlpRuntime) -> i32 {
    ffi_guard_i32("sw_mlp_clear_estop", || {
        if handle.is_null() {
            return -1;
        }
        (*handle).safety.clear_estop();
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_bench_us(
    handle: *mut MlpRuntime,
    iters: u32,
    warmup: u32,
    out_stats: *mut SwBenchStatsC,
) -> i32 {
    ffi_guard_i32("sw_mlp_bench_us", || {
        if handle.is_null() || out_stats.is_null() {
            return -1;
        }
        let rt = &mut *handle;
        let s = rt.bench_inference(iters as usize, warmup as usize);
        *out_stats = SwBenchStatsC {
            iters: s.iters as u32,
            min_us: s.min_us,
            mean_us: s.mean_us,
            p50_us: s.p50_us,
            p95_us: s.p95_us,
            p99_us: s.p99_us,
            max_us: s.max_us,
        };
        0
    })
}

#[repr(C)]
pub struct SwBenchStatsV2C {
    pub iters: u32,
    pub min_us: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p99_9_us: f64,
    pub max_us: f64,
}

#[no_mangle]
pub unsafe extern "C" fn sw_mlp_bench_v2_us(
    handle: *mut MlpRuntime,
    iters: u32,
    warmup: u32,
    out_stats: *mut SwBenchStatsV2C,
) -> i32 {
    ffi_guard_i32("sw_mlp_bench_v2_us", || {
        if handle.is_null() || out_stats.is_null() {
            return -1;
        }
        let rt = &mut *handle;
        let s = rt.bench_inference(iters as usize, warmup as usize);
        *out_stats = SwBenchStatsV2C {
            iters: s.iters as u32,
            min_us: s.min_us,
            mean_us: s.mean_us,
            p50_us: s.p50_us,
            p95_us: s.p95_us,
            p99_us: s.p99_us,
            p99_9_us: s.p99_9_us,
            max_us: s.max_us,
        };
        0
    })
}

// ---------------------------------------------------------------------------
// Zero-Dependency Real-Time UDP HIL Bridge C-ABI (`sw_hil_udp_*`)
// ---------------------------------------------------------------------------

use crate::hil_udp::HilUdpServer;

#[repr(C)]
pub struct SwHilUdpStatsC {
    pub packets_rx: u64,
    pub packets_tx: u64,
    pub crc_errors: u64,
    pub malformed_packets: u64,
    pub seq_gaps: u64,
    pub watchdog_faults: u64,
    pub min_proc_us: f64,
    pub mean_proc_us: f64,
    pub p50_proc_us: f64,
    pub p99_proc_us: f64,
    pub max_proc_us: f64,
}

#[no_mangle]
pub unsafe extern "C" fn sw_hil_udp_start(
    swb_path_utf8: *const c_char,
    bind_addr_utf8: *const c_char,
) -> *mut HilUdpServer {
    ffi_guard_ptr("sw_hil_udp_start", || {
        if swb_path_utf8.is_null() || bind_addr_utf8.is_null() {
            set_last_error("null pointer in sw_hil_udp_start");
            return std::ptr::null_mut();
        }
        let path_str = match CStr::from_ptr(swb_path_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 swb_path: {e}"));
                return std::ptr::null_mut();
            }
        };
        let bind_str = match CStr::from_ptr(bind_addr_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 bind_addr: {e}"));
                return std::ptr::null_mut();
            }
        };
        match HilUdpServer::start_from_swb(path_str, bind_str, None) {
            Ok(srv) => Box::into_raw(Box::new(srv)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_hil_udp_port(handle: *const HilUdpServer) -> u16 {
    match catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return 0;
        }
        (*handle).port()
    })) {
        Ok(p) => p,
        Err(_) => {
            set_last_error("panic trapped across FFI boundary in sw_hil_udp_port");
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn sw_hil_udp_stats(
    handle: *const HilUdpServer,
    out_stats: *mut SwHilUdpStatsC,
) -> i32 {
    ffi_guard_i32("sw_hil_udp_stats", || {
        if handle.is_null() || out_stats.is_null() {
            return -1;
        }
        let s = (*handle).stats();
        *out_stats = SwHilUdpStatsC {
            packets_rx: s.packets_rx,
            packets_tx: s.packets_tx,
            crc_errors: s.crc_errors,
            malformed_packets: s.malformed_packets,
            seq_gaps: s.seq_gaps,
            watchdog_faults: s.watchdog_faults,
            min_proc_us: s.min_proc_us,
            mean_proc_us: s.mean_proc_us,
            p50_proc_us: s.p50_proc_us,
            p99_proc_us: s.p99_proc_us,
            max_proc_us: s.max_proc_us,
        };
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_hil_udp_stop(handle: *mut HilUdpServer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            let mut srv = Box::from_raw(handle);
            srv.stop();
        }
    }));
}

// ---------------------------------------------------------------------------
// Native PA12 v2 17-DoF C-ABI (`sw_v2_*`)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct SwV2SensorC {
    pub servo_rad: [f64; 12],
    pub yaw_rad: [f64; 5],
    pub gyro_rad_s: [f64; 3],
    pub proj_g: [f64; 3],
    pub timestamp_s: f64,
    pub bus_ok: u8,
}

impl SwV2SensorC {
    fn to_rust(&self) -> V2SensorReading {
        V2SensorReading {
            servo_rad: self.servo_rad,
            yaw_rad: self.yaw_rad,
            gyro_rad_s: self.gyro_rad_s,
            proj_g: self.proj_g,
            timestamp_s: self.timestamp_s,
            bus_ok: self.bus_ok != 0,
        }
    }
}

#[repr(C)]
pub struct SwV2StepOutC {
    pub servo_cmd_rad: [f64; 12],
    pub yaw_cmd_rad: [f64; 5],
    pub ok: u8,
    pub estop_active: u8,
    pub mode: u8,
    pub _pad: [u8; 5],
    pub faults: u32,
    pub upright_cos: f64,
    pub max_abs_yaw_deg: f64,
    pub sensor_age_s: f64,
    pub soft_start_scale: f64,
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_create(swb_path_utf8: *const c_char) -> *mut V2PolicyController {
    ffi_guard_ptr("sw_v2_create", || {
        if swb_path_utf8.is_null() {
            set_last_error("null swb_path_utf8 pointer in sw_v2_create");
            return std::ptr::null_mut();
        }
        let path_str = match CStr::from_ptr(swb_path_utf8).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("invalid UTF-8 path in sw_v2_create: {e}"));
                return std::ptr::null_mut();
            }
        };
        match V2PolicyController::from_swb_file(path_str) {
            Ok(ctrl) => Box::into_raw(Box::new(ctrl)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_destroy(handle: *mut V2PolicyController) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_reset_hardware(
    handle: *mut V2PolicyController,
    sensor: *const SwV2SensorC,
    soft_start_s: f64,
) -> i32 {
    ffi_guard_i32("sw_v2_reset_hardware", || {
        if handle.is_null() || sensor.is_null() {
            set_last_error("null pointer in sw_v2_reset_hardware");
            return -1;
        }
        let ctrl = &mut *handle;
        let s = (*sensor).to_rust();
        ctrl.reset_from_hardware(&s, soft_start_s);
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_set_command(
    handle: *mut V2PolicyController,
    vx_cmd: f64,
    wz_cmd: f64,
    stop_flag: f64,
) -> i32 {
    ffi_guard_i32("sw_v2_set_command", || {
        if handle.is_null() {
            set_last_error("null handle in sw_v2_set_command");
            return -1;
        }
        match (*handle).try_set_command(vx_cmd, wz_cmd, stop_flag) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(e);
                -2
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_step_hardware(
    handle: *mut V2PolicyController,
    sensor: *const SwV2SensorC,
    dt_s: f64,
    has_now: u8,
    now_s: f64,
    out_step: *mut SwV2StepOutC,
) -> i32 {
    ffi_guard_i32("sw_v2_step_hardware", || {
        if handle.is_null() || sensor.is_null() || out_step.is_null() {
            set_last_error("null pointer in sw_v2_step_hardware");
            return -1;
        }
        let ctrl = &mut *handle;
        if has_now == 0 || !now_s.is_finite() {
            let (sc, yc, st) = ctrl.step_hardware_missing_clock(dt_s);
            *out_step = SwV2StepOutC {
                servo_cmd_rad: sc,
                yaw_cmd_rad: yc,
                ok: 0,
                estop_active: if st.estop_active { 1 } else { 0 },
                mode: st.mode as u8,
                _pad: [0; 5],
                faults: st.faults,
                upright_cos: st.upright_cos,
                max_abs_yaw_deg: st.max_abs_yaw_deg,
                sensor_age_s: st.sensor_age_s,
                soft_start_scale: st.soft_start_scale,
            };
            set_last_error("sw_v2_step_hardware requires a valid finite monotonic clock (has_now != 0)");
            return -2;
        }
        let s = (*sensor).to_rust();
        let (sc, yc, st) = ctrl.step_hardware_tick(&s, dt_s, Some(now_s));
        *out_step = SwV2StepOutC {
            servo_cmd_rad: sc,
            yaw_cmd_rad: yc,
            ok: if st.ok { 1 } else { 0 },
            estop_active: if st.estop_active { 1 } else { 0 },
            mode: st.mode as u8,
            _pad: [0; 5],
            faults: st.faults,
            upright_cos: st.upright_cos,
            max_abs_yaw_deg: st.max_abs_yaw_deg,
            sensor_age_s: st.sensor_age_s,
            soft_start_scale: st.soft_start_scale,
        };
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_trigger_estop(handle: *mut V2PolicyController) -> i32 {
    ffi_guard_i32("sw_v2_trigger_estop", || {
        if handle.is_null() {
            return -1;
        }
        (*handle).trigger_manual_estop();
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_clear_estop(handle: *mut V2PolicyController) -> i32 {
    ffi_guard_i32("sw_v2_clear_estop", || {
        if handle.is_null() {
            return -1;
        }
        (*handle).clear_estop();
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn sw_v2_infer_raw(
    handle: *mut V2PolicyController,
    obs_ptr: *const f32,
    obs_len: u32,
    out_action17: *mut f32,
    out_act_len: u32,
) -> i32 {
    ffi_guard_i32("sw_v2_infer_raw", || {
        if handle.is_null() || obs_ptr.is_null() || out_action17.is_null() {
            set_last_error("null pointer in sw_v2_infer_raw");
            return -1;
        }
        let ctrl = &mut *handle;
        let expected_obs = ctrl.meta.history_len * ctrl.meta.frame_size;
        if (obs_len as usize) != expected_obs {
            set_last_error(format!(
                "sw_v2_infer_raw obs_len ({obs_len}) != expected ({expected_obs})"
            ));
            return -2;
        }
        if (out_act_len as usize) != 17 {
            set_last_error(format!(
                "sw_v2_infer_raw out_act_len ({out_act_len}) != 17"
            ));
            return -2;
        }
        let obs = slice::from_raw_parts(obs_ptr, obs_len as usize);
        match ctrl.infer_raw(obs) {
            Ok((act, _)) => {
                std::ptr::copy_nonoverlapping(act.as_ptr(), out_action17, 17);
                0
            }
            Err(e) => {
                set_last_error(e);
                -2
            }
        }
    })
}

#[cfg(test)]
mod v2_ffi_tests {
    use super::*;
    use crate::safety::safety_fault;
    use crate::swb::SwbArchive;

    #[test]
    fn test_sw_v2_ffi_rejects_missing_clock_and_71d_steering() {
        let raw = crate::hil_udp::tests::make_synthetic_v2_swb_bytes(71, 16);
        let archive = SwbArchive::from_bytes(&raw).expect("synthetic 71D swb");
        let ctrl = V2PolicyController::from_archive(archive).expect("ctrl");
        let handle = Box::into_raw(Box::new(ctrl));
        let sensor = SwV2SensorC {
            servo_rad: [std::f64::consts::FRAC_PI_2; 12],
            yaw_rad: [0.0; 5],
            gyro_rad_s: [0.0; 3],
            proj_g: [0.0, 0.0, -1.0],
            timestamp_s: 1.0,
            bus_ok: 1,
        };
        let mut out = SwV2StepOutC {
            servo_cmd_rad: [0.0; 12],
            yaw_cmd_rad: [0.0; 5],
            ok: 1,
            estop_active: 0,
            mode: 0,
            _pad: [0; 5],
            faults: 0,
            upright_cos: 0.0,
            max_abs_yaw_deg: 0.0,
            sensor_age_s: 0.0,
            soft_start_scale: 0.0,
        };
        unsafe {
            assert_eq!(sw_v2_reset_hardware(handle, &sensor, 0.0), 0);
            let rc_no_clk = sw_v2_step_hardware(handle, &sensor, 0.02, 0, 0.0, &mut out);
            assert_eq!(rc_no_clk, -2);
            assert_eq!(out.ok, 0);
            assert_ne!(out.faults & safety_fault::BUS_TIMEOUT, 0);

            assert_eq!(sw_v2_set_command(handle, 0.15, 0.25, 0.0), -2);
            assert_eq!(sw_v2_set_command(handle, 0.0, 0.0, 1.0), 0);
            assert_eq!((*handle).v_cmd, 0.0);
            assert!((*handle).stop_override);

            let rc_ok = sw_v2_step_hardware(handle, &sensor, 0.02, 1, 1.02, &mut out);
            assert_eq!(rc_ok, 0);
            assert_eq!(out.ok, 1);

            sw_v2_destroy(handle);
        }
    }
}
