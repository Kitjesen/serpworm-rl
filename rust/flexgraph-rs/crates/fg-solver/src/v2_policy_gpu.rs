//! Pure-Rust GPU-resident EstNet+PPO closed-loop controller (`policy_infer_gpu.cu`).
//!
//! Runs observation encoding, EstNet TCN+MLP inference, action integration, and first-order
//! filtered slew clamping directly on the simulation CUDA stream with zero D2H/H2D syncs per tick.

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use serpworm_deploy_rs::{ActionMode, SwbArchive, SwbMetadata};

use crate::kernels::build_policy_infer_gpu_source;
use crate::nvrtc_driver::{CudaDeviceBuf, CudaFunction, CudaModule, NvrtcCudaRuntime};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct EstNetOffsets {
    obs_mean: i32,
    obs_inv_std: i32,
    est_tcn0_w: i32,
    est_tcn0_b: i32,
    est_tcn2_w: i32,
    est_tcn2_b: i32,
    est_fc0_w: i32,
    est_fc0_b: i32,
    est_ln1_w: i32,
    est_ln1_b: i32,
    est_fc3_w: i32,
    est_fc3_b: i32,
    est_ln4_w: i32,
    est_ln4_b: i32,
    est_fc6_w: i32,
    est_fc6_b: i32,
    act_tcn0_w: i32,
    act_tcn0_b: i32,
    act_tcn2_w: i32,
    act_tcn2_b: i32,
    act_fc0_w: i32,
    act_fc0_b: i32,
    act_ln1_w: i32,
    act_ln1_b: i32,
    act_fc3_w: i32,
    act_fc3_b: i32,
    act_ln4_w: i32,
    act_ln4_b: i32,
    act_fc6_w: i32,
    act_fc6_b: i32,
}

fn push_tensor(blob: &mut Vec<f32>, swb: &SwbArchive, name: &str, shape: &[usize]) -> Result<i32, String> {
    let off = blob.len() as i32;
    let t = swb.load_tensor(name, shape)?;
    blob.extend_from_slice(&t);
    Ok(off)
}

#[inline]
fn causal_out_len(t_in: usize, k: usize, s: usize) -> usize {
    (t_in + (k - 1) - k) / s + 1
}

pub struct GpuV2PolicyRunner {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    fn_build_obs: CudaFunction,
    fn_infer: CudaFunction,
    fn_step_act: CudaFunction,

    pub meta: SwbMetadata,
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
    pub is_delta_mode: bool,
    pub delta_step_scale: f64,
    pub servo_tau: f64,
    pub servo_slew_rad_s: f64,
    pub yaw_tau: f64,
    pub yaw_slew_rad_s: f64,
    pub v_cmd: f64,

    est_c1: usize,
    est_c2: usize,
    act_c1: usize,
    act_c2: usize,
    est_h1: usize,
    est_h2: usize,
    act_h1: usize,
    act_h2: usize,
    t1: usize,
    t2: usize,
    offsets: EstNetOffsets,

    // Persistent GPU state
    d_weights: CudaDeviceBuf,
    d_cmd_3: CudaDeviceBuf,
    d_prev_action: CudaDeviceBuf,
    d_servo_des: CudaDeviceBuf,
    d_yaw_des: CudaDeviceBuf,
    d_prev_ten: CudaDeviceBuf,
    d_prev_yaw: CudaDeviceBuf,
    d_dq_ten: CudaDeviceBuf,
    d_dq_yaw: CudaDeviceBuf,
    d_just_reset: CudaDeviceBuf,
    d_frame_scratch: CudaDeviceBuf,
    d_history: CudaDeviceBuf,
    d_dbg_action: CudaDeviceBuf,
    d_dbg_est: CudaDeviceBuf,

    sensor_acc: f64,
    policy_acc: f64,
    active_started: bool,
}

impl GpuV2PolicyRunner {
    pub fn from_swb_file(rt: Arc<NvrtcCudaRuntime>, path: impl AsRef<Path>) -> Result<Self, String> {
        let archive = SwbArchive::from_file(path)?;
        Self::from_archive(rt, archive)
    }

    pub fn from_archive(rt: Arc<NvrtcCudaRuntime>, swb: SwbArchive) -> Result<Self, String> {
        let m = swb.meta.clone();
        if m.frame_size != 71 && m.frame_size != 72 {
            return Err(format!("GpuV2PolicyRunner expects frame_size=71|72, got {}", m.frame_size));
        }
        if m.action_size != 17 {
            return Err(format!("GpuV2PolicyRunner expects action_size=17, got {}", m.action_size));
        }
        if m.history_len > 24 {
            return Err(format!("GpuV2PolicyRunner max history_len=24, got {}", m.history_len));
        }
        if m.est_size > 16 {
            return Err(format!("GpuV2PolicyRunner max est_size=16, got {}", m.est_size));
        }
        let a = &m.arch;
        let f = m.frame_size;
        let h = m.history_len;
        let act = m.action_size;
        let est = m.est_size;

        let est_c1 = a.get_usize_or("est_tcn_c1", 64);
        let est_c2 = a.get_usize_or("est_tcn_c2", 48);
        let act_c1 = a.get_usize_or("actor_tcn_c1", 64);
        let act_c2 = a.get_usize_or("actor_tcn_c2", 48);
        let est_h1 = a.get_usize_or("est_mlp_h1", 192);
        let est_h2 = a.get_usize_or("est_mlp_h2", 128);
        let act_h1 = a.get_usize_or("actor_mlp_h1", 256);
        let act_h2 = a.get_usize_or("actor_mlp_h2", 256);

        let t1 = causal_out_len(h, 3, 2);
        let t2 = causal_out_len(t1, 3, 2);
        let est_enc_dim = est_c2 * t2 + f;
        let act_enc_dim = act_c2 * t2 + f + est;
        if est_c1 > 64 || act_c1 > 64 || est_c2 > 64 || act_c2 > 64 || est_h1 > 512 || est_h2 > 512 || act_h1 > 512 || act_h2 > 512 {
            return Err("EstNet dimensions exceed policy_infer_gpu.cu shared memory bounds".into());
        }

        let mut blob: Vec<f32> = Vec::with_capacity(swb.total_params() + 1024);
        let offsets = EstNetOffsets {
            obs_mean: push_tensor(&mut blob, &swb, "obs_mean", &[f])?,
            obs_inv_std: push_tensor(&mut blob, &swb, "obs_inv_std", &[f])?,
            est_tcn0_w: push_tensor(&mut blob, &swb, "est_tcn.0.weight", &[est_c1, f, 3])?,
            est_tcn0_b: push_tensor(&mut blob, &swb, "est_tcn.0.bias", &[est_c1])?,
            est_tcn2_w: push_tensor(&mut blob, &swb, "est_tcn.2.weight", &[est_c2, est_c1, 3])?,
            est_tcn2_b: push_tensor(&mut blob, &swb, "est_tcn.2.bias", &[est_c2])?,
            est_fc0_w: push_tensor(&mut blob, &swb, "est_mlp.0.weight", &[est_h1, est_enc_dim])?,
            est_fc0_b: push_tensor(&mut blob, &swb, "est_mlp.0.bias", &[est_h1])?,
            est_ln1_w: push_tensor(&mut blob, &swb, "est_mlp.1.weight", &[est_h1])?,
            est_ln1_b: push_tensor(&mut blob, &swb, "est_mlp.1.bias", &[est_h1])?,
            est_fc3_w: push_tensor(&mut blob, &swb, "est_mlp.3.weight", &[est_h2, est_h1])?,
            est_fc3_b: push_tensor(&mut blob, &swb, "est_mlp.3.bias", &[est_h2])?,
            est_ln4_w: push_tensor(&mut blob, &swb, "est_mlp.4.weight", &[est_h2])?,
            est_ln4_b: push_tensor(&mut blob, &swb, "est_mlp.4.bias", &[est_h2])?,
            est_fc6_w: push_tensor(&mut blob, &swb, "est_mlp.6.weight", &[est, est_h2])?,
            est_fc6_b: push_tensor(&mut blob, &swb, "est_mlp.6.bias", &[est])?,
            act_tcn0_w: push_tensor(&mut blob, &swb, "actor_tcn.0.weight", &[act_c1, f, 3])?,
            act_tcn0_b: push_tensor(&mut blob, &swb, "actor_tcn.0.bias", &[act_c1])?,
            act_tcn2_w: push_tensor(&mut blob, &swb, "actor_tcn.2.weight", &[act_c2, act_c1, 3])?,
            act_tcn2_b: push_tensor(&mut blob, &swb, "actor_tcn.2.bias", &[act_c2])?,
            act_fc0_w: push_tensor(&mut blob, &swb, "actor_mlp.0.weight", &[act_h1, act_enc_dim])?,
            act_fc0_b: push_tensor(&mut blob, &swb, "actor_mlp.0.bias", &[act_h1])?,
            act_ln1_w: push_tensor(&mut blob, &swb, "actor_mlp.1.weight", &[act_h1])?,
            act_ln1_b: push_tensor(&mut blob, &swb, "actor_mlp.1.bias", &[act_h1])?,
            act_fc3_w: push_tensor(&mut blob, &swb, "actor_mlp.3.weight", &[act_h2, act_h1])?,
            act_fc3_b: push_tensor(&mut blob, &swb, "actor_mlp.3.bias", &[act_h2])?,
            act_ln4_w: push_tensor(&mut blob, &swb, "actor_mlp.4.weight", &[act_h2])?,
            act_ln4_b: push_tensor(&mut blob, &swb, "actor_mlp.4.bias", &[act_h2])?,
            act_fc6_w: push_tensor(&mut blob, &swb, "actor_mlp.6.weight", &[act, act_h2])?,
            act_fc6_b: push_tensor(&mut blob, &swb, "actor_mlp.6.bias", &[act])?,
        };

        let art = rt.compile_cached(
            build_policy_infer_gpu_source(),
            "fg_policy_infer_gpu_f32",
            None,
            &["--std=c++17"],
            None,
            true,
        )?;
        let module = rt.load_module(&art.binary)?;
        let fn_build_obs = module.get_function("v2_policy_build_obs_kernel")?;
        let fn_infer = module.get_function("v2_policy_infer_estnet_kernel")?;
        let fn_step_act = module.get_function("v2_policy_step_actuator_kernel")?;

        let tracking_mode = f == 72;
        let vx_scale = if tracking_mode { (m.vx_max_mm_s * 1e-3).max(0.05) } else { 0.25 };
        let wz_scale = if tracking_mode { m.wz_max_rad_s.max(0.10) } else { 0.50 };
        let ten_neutral = m.hardware.servo_neutral_deg.to_radians();
        let ten_span = 64.0_f64.to_radians();
        let ten_lo = m.hardware.servo_min_deg.max(4.0).to_radians();
        let ten_hi = m.hardware.servo_max_deg.min(176.0).to_radians();
        let yaw_span = m.hardware.yaw_action_limit_deg.to_radians();
        let sensor_dt_s = if m.sensor_dt_s.is_finite() && m.sensor_dt_s > 0.0 { m.sensor_dt_s } else { 0.02 };
        let policy_dt_s = if m.policy_dt_s.is_finite() && m.policy_dt_s > 0.0 { m.policy_dt_s } else { 0.06 };

        let d_weights = rt.alloc_slice(&blob)?;
        let d_cmd_3 = rt.alloc_slice(&[0.18_f64, 0.0, 0.0])?;
        let d_prev_action = rt.alloc_zeros(17 * 8)?;
        let d_servo_des = rt.alloc_slice(&vec![ten_neutral; 12])?;
        let d_yaw_des = rt.alloc_zeros(5 * 8)?;
        let d_prev_ten = rt.alloc_slice(&vec![ten_neutral; 12])?;
        let d_prev_yaw = rt.alloc_zeros(5 * 8)?;
        let d_dq_ten = rt.alloc_zeros(12 * 8)?;
        let d_dq_yaw = rt.alloc_zeros(5 * 8)?;
        let d_just_reset = rt.alloc_slice(&[1_i32])?;
        let d_frame_scratch = rt.alloc_zeros(f * 4)?;
        let d_history = rt.alloc_zeros(h * f * 4)?;
        let d_dbg_action = rt.alloc_zeros(act * 4)?;
        let d_dbg_est = rt.alloc_zeros(est.max(1) * 4)?;
        rt.synchronize()?;

        Ok(Self {
            _module: module,
            fn_build_obs,
            fn_infer,
            fn_step_act,
            d_weights,
            d_cmd_3,
            d_prev_action,
            d_servo_des,
            d_yaw_des,
            d_prev_ten,
            d_prev_yaw,
            d_dq_ten,
            d_dq_yaw,
            d_just_reset,
            d_frame_scratch,
            d_history,
            d_dbg_action,
            d_dbg_est,
            rt,
            meta: m.clone(),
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
            is_delta_mode: matches!(m.action_mode, ActionMode::Delta),
            delta_step_scale: m.delta_step_scale,
            servo_tau: m.hardware.servo_filter_tau_s.max(1e-4),
            servo_slew_rad_s: m
                .hardware
                .servo_slew_rad_s
                .max(1e-3)
                .min(m.hardware.servo_speed_limit_rad_s.max(1e-3)),
            yaw_tau: m.hardware.yaw_filter_tau_s.max(1e-4),
            yaw_slew_rad_s: m
                .hardware
                .yaw_slew_rad_s
                .max(1e-3)
                .min(m.hardware.yaw_speed_limit_rad_s.max(1e-3)),
            v_cmd: 0.22,
            est_c1,
            est_c2,
            act_c1,
            act_c2,
            est_h1,
            est_h2,
            act_h1,
            act_h2,
            t1,
            t2,
            offsets,
            sensor_acc: 0.0,
            policy_acc: 0.0,
            active_started: false,
        })
    }

    pub fn set_command_async(&self, vx_cmd: f64, wz_cmd: f64, stop_flag: f64, stream: *mut c_void) -> Result<(), String> {
        let arr = [vx_cmd, wz_cmd, stop_flag];
        unsafe {
            self.rt.synchronize_stream(stream)?;
        }
        self.d_cmd_3.copy_from_host(&arr)
    }

    pub fn reset_async(
        &mut self,
        core_x_ptr: u64,
        core_v_ptr: u64,
        core_servo_ptr: u64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let neu12 = [self.ten_neutral; 12];
        let one = [1_i32];
        unsafe {
            self.d_prev_action.zero_async(stream)?;
            self.d_yaw_des.zero_async(stream)?;
            self.d_dq_ten.zero_async(stream)?;
            self.d_dq_yaw.zero_async(stream)?;
            self.rt.synchronize_stream(stream)?;
        }
        self.d_servo_des.copy_from_host(&neu12)?;
        self.d_just_reset.copy_from_host(&one)?;
        self.launch_build_obs(core_x_ptr, core_v_ptr, core_servo_ptr, false, true, false, stream)?;
        self.sensor_acc = 0.0;
        self.policy_acc = 0.0;
        self.active_started = false;
        Ok(())
    }

    pub fn needs_sensor_sync(&self, _dt_tick: f64, sim_time_s: f64, settle_s: f64) -> bool {
        sim_time_s >= settle_s
            && (!self.active_started || self.sensor_acc + _dt_tick >= self.sensor_dt_s - 1e-9)
    }

    fn launch_build_obs(
        &self,
        core_x_ptr: u64,
        core_v_ptr: u64,
        core_servo_ptr: u64,
        update_dq: bool,
        reset_fill_history: bool,
        push_history: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut p_cx = core_x_ptr;
        let mut p_cv = core_v_ptr;
        let mut p_cs = core_servo_ptr;
        let mut p_cmd = self.d_cmd_3.device_ptr();
        let mut vc = self.v_cmd;
        let mut tm: i32 = if self.tracking_mode { 1 } else { 0 };
        let mut f_i = self.meta.frame_size as i32;
        let mut h_i = self.meta.history_len as i32;
        let mut tn = self.ten_neutral;
        let mut ts = self.ten_span;
        let mut ys = self.yaw_span;
        let mut vxs = self.vx_scale;
        let mut wzs = self.wz_scale;
        let mut sdt = self.sensor_dt_s;
        let mut udq: i32 = if update_dq { 1 } else { 0 };
        let mut rfh: i32 = if reset_fill_history { 1 } else { 0 };
        let mut ph: i32 = if push_history { 1 } else { 0 };
        let mut p_sd = self.d_servo_des.device_ptr();
        let mut p_pa = self.d_prev_action.device_ptr();
        let mut p_pt = self.d_prev_ten.device_ptr();
        let mut p_py = self.d_prev_yaw.device_ptr();
        let mut p_dqt = self.d_dq_ten.device_ptr();
        let mut p_dqy = self.d_dq_yaw.device_ptr();
        let mut p_jr = self.d_just_reset.device_ptr();
        let mut p_fr = self.d_frame_scratch.device_ptr();
        let mut p_hist = self.d_history.device_ptr();
        let mut args: [*mut c_void; 26] = [
            (&mut p_cx as *mut u64).cast(),
            (&mut p_cv as *mut u64).cast(),
            (&mut p_cs as *mut u64).cast(),
            (&mut p_cmd as *mut u64).cast(),
            (&mut vc as *mut f64).cast(),
            (&mut tm as *mut i32).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut h_i as *mut i32).cast(),
            (&mut tn as *mut f64).cast(),
            (&mut ts as *mut f64).cast(),
            (&mut ys as *mut f64).cast(),
            (&mut vxs as *mut f64).cast(),
            (&mut wzs as *mut f64).cast(),
            (&mut sdt as *mut f64).cast(),
            (&mut udq as *mut i32).cast(),
            (&mut rfh as *mut i32).cast(),
            (&mut ph as *mut i32).cast(),
            (&mut p_sd as *mut u64).cast(),
            (&mut p_pa as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_py as *mut u64).cast(),
            (&mut p_dqt as *mut u64).cast(),
            (&mut p_dqy as *mut u64).cast(),
            (&mut p_jr as *mut u64).cast(),
            (&mut p_fr as *mut u64).cast(),
            (&mut p_hist as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_build_obs, [1, 1, 1], [1, 1, 1], 0, stream, &mut args)
        }
    }

    fn launch_infer(&self, stream: *mut c_void) -> Result<(), String> {
        let mut p_hist = self.d_history.device_ptr();
        let mut p_w = self.d_weights.device_ptr();
        let mut offs = self.offsets;
        let mut f_i = self.meta.frame_size as i32;
        let mut h_i = self.meta.history_len as i32;
        let mut act_i = self.meta.action_size as i32;
        let mut est_i = self.meta.est_size as i32;
        let mut ec1 = self.est_c1 as i32;
        let mut ec2 = self.est_c2 as i32;
        let mut ac1 = self.act_c1 as i32;
        let mut ac2 = self.act_c2 as i32;
        let mut eh1 = self.est_h1 as i32;
        let mut eh2 = self.est_h2 as i32;
        let mut ah1 = self.act_h1 as i32;
        let mut ah2 = self.act_h2 as i32;
        let mut t1_i = self.t1 as i32;
        let mut t2_i = self.t2 as i32;
        let mut oc = self.meta.obs_clip;
        let mut mb = self.meta.mean_bound;
        let mut dm: i32 = if self.is_delta_mode { 1 } else { 0 };
        let mut dss = self.delta_step_scale;
        let mut tn = self.ten_neutral;
        let mut ts = self.ten_span;
        let mut tlo = self.ten_lo;
        let mut thi = self.ten_hi;
        let mut ys = self.yaw_span;
        let mut p_pa = self.d_prev_action.device_ptr();
        let mut p_sd = self.d_servo_des.device_ptr();
        let mut p_yd = self.d_yaw_des.device_ptr();
        let mut p_da = self.d_dbg_action.device_ptr();
        let mut p_de = self.d_dbg_est.device_ptr();
        let mut args: [*mut c_void; 31] = [
            (&mut p_hist as *mut u64).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut offs as *mut EstNetOffsets).cast(),
            (&mut f_i as *mut i32).cast(),
            (&mut h_i as *mut i32).cast(),
            (&mut act_i as *mut i32).cast(),
            (&mut est_i as *mut i32).cast(),
            (&mut ec1 as *mut i32).cast(),
            (&mut ec2 as *mut i32).cast(),
            (&mut ac1 as *mut i32).cast(),
            (&mut ac2 as *mut i32).cast(),
            (&mut eh1 as *mut i32).cast(),
            (&mut eh2 as *mut i32).cast(),
            (&mut ah1 as *mut i32).cast(),
            (&mut ah2 as *mut i32).cast(),
            (&mut t1_i as *mut i32).cast(),
            (&mut t2_i as *mut i32).cast(),
            (&mut oc as *mut f32).cast(),
            (&mut mb as *mut f32).cast(),
            (&mut dm as *mut i32).cast(),
            (&mut dss as *mut f64).cast(),
            (&mut tn as *mut f64).cast(),
            (&mut ts as *mut f64).cast(),
            (&mut tlo as *mut f64).cast(),
            (&mut thi as *mut f64).cast(),
            (&mut ys as *mut f64).cast(),
            (&mut p_pa as *mut u64).cast(),
            (&mut p_sd as *mut u64).cast(),
            (&mut p_yd as *mut u64).cast(),
            (&mut p_da as *mut u64).cast(),
            (&mut p_de as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_infer, [1, 1, 1], [256, 1, 1], 0, stream, &mut args)
        }
    }

    fn launch_step_actuator(
        &self,
        is_settle: bool,
        dt_tick: f64,
        core_target_ptr: u64,
        core_yaw_ptr: u64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut is_s: i32 = if is_settle { 1 } else { 0 };
        let mut p_sd = self.d_servo_des.device_ptr();
        let mut p_yd = self.d_yaw_des.device_ptr();
        let mut dt = dt_tick;
        let mut stau = self.servo_tau;
        let mut ssl = self.servo_slew_rad_s;
        let mut ytau = self.yaw_tau;
        let mut ysl = self.yaw_slew_rad_s;
        let mut tn = self.ten_neutral;
        let mut tlo = self.ten_lo;
        let mut thi = self.ten_hi;
        let mut ys = self.yaw_span;
        let mut p_ct = core_target_ptr;
        let mut p_cy = core_yaw_ptr;
        let mut args: [*mut c_void; 14] = [
            (&mut is_s as *mut i32).cast(),
            (&mut p_sd as *mut u64).cast(),
            (&mut p_yd as *mut u64).cast(),
            (&mut dt as *mut f64).cast(),
            (&mut stau as *mut f64).cast(),
            (&mut ssl as *mut f64).cast(),
            (&mut ytau as *mut f64).cast(),
            (&mut ysl as *mut f64).cast(),
            (&mut tn as *mut f64).cast(),
            (&mut tlo as *mut f64).cast(),
            (&mut thi as *mut f64).cast(),
            (&mut ys as *mut f64).cast(),
            (&mut p_ct as *mut u64).cast(),
            (&mut p_cy as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_step_act, [1, 1, 1], [17, 1, 1], 0, stream, &mut args)
        }
    }

    /// Run one coupling tick purely on GPU (zero D2H/H2D transfer!).
    pub fn step_tick_gpu(
        &mut self,
        core_x_ptr: u64,
        core_v_ptr: u64,
        core_servo_ptr: u64,
        core_target_ptr: u64,
        core_yaw_ptr: u64,
        dt_tick: f64,
        sim_time_s: f64,
        settle_s: f64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if sim_time_s < settle_s {
            return self.launch_step_actuator(true, dt_tick, core_target_ptr, core_yaw_ptr, stream);
        }

        if !self.active_started {
            self.active_started = true;
            let one = [1_i32];
            unsafe {
                self.rt.synchronize_stream(stream)?;
            }
            self.d_just_reset.copy_from_host(&one)?;
            self.launch_build_obs(core_x_ptr, core_v_ptr, core_servo_ptr, false, true, false, stream)?;
            self.launch_infer(stream)?;
            self.sensor_acc = 0.0;
            self.policy_acc = 0.0;
        }

        self.launch_step_actuator(false, dt_tick, core_target_ptr, core_yaw_ptr, stream)?;
        self.sensor_acc += dt_tick;
        if self.sensor_acc >= self.sensor_dt_s - 1e-9 {
            self.sensor_acc -= self.sensor_dt_s;
            self.policy_acc += self.sensor_dt_s;
            let push_hist = self.policy_acc >= self.policy_dt_s - 1e-9;
            self.launch_build_obs(
                core_x_ptr,
                core_v_ptr,
                core_servo_ptr,
                true,
                false,
                push_hist,
                stream,
            )?;
            if push_hist {
                self.policy_acc -= self.policy_dt_s;
                self.launch_infer(stream)?;
            }
        }
        Ok(())
    }

    /// Direct inference helper for parity unit tests comparing GPU vs CPU `V2PolicyController`.
    pub fn infer_history_raw(&self, obs_seq: &[f32], stream: *mut c_void) -> Result<([f32; 17], Vec<f32>), String> {
        unsafe {
            self.d_history.copy_from_host_async(obs_seq, stream)?;
        }
        self.launch_infer(stream)?;
        unsafe {
            self.rt.synchronize_stream(stream)?;
        }
        let mut act = [0.0_f32; 17];
        let mut est = vec![0.0_f32; self.meta.est_size];
        self.d_dbg_action.copy_to_host(&mut act)?;
        if self.meta.est_size > 0 {
            self.d_dbg_est.copy_to_host(&mut est)?;
        }
        Ok((act, est))
    }
}
