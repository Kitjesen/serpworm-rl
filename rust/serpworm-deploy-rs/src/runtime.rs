//! Complete stateful 10 Hz policy / 50 Hz servo deployment runtime matching
//! `serpworm.deploy.policy_runtime.SerpWormPolicyRuntime` with zero hot-loop allocations.

use std::path::Path;
use std::time::Instant;

use crate::model::{
    InferOutput, InferenceWorkspace, MlpActorModel, MlpWorkspace, PolicyModel, MAX_ACTION_DIM,
    MAX_EST_DIM, MAX_RISK_DIM,
};
use crate::protocol::{BusError, HardwareBus};
use crate::safety::{
    GenericSafetyGuard, GenericSafetyStatus, SafetyConfig, SafetyGuard, SafetyStatus,
    SensorReading, MAX_MLP_ACT_DIM,
};
use crate::swb::{ActionMode, MlpMetadata, ModelType, SwbArchive, SwbMetadata, TendonPairing};

#[derive(Debug, Clone, Copy)]
pub struct PolicyStepOutput {
    pub raw_action: [f64; MAX_ACTION_DIM],
    pub physical_action: [f64; MAX_ACTION_DIM],
    pub action_len: usize,
    pub servo_des_rad: [f64; 10],
    pub yaw_des_rad: [f64; 4],
    pub est_raw: [f64; MAX_EST_DIM],
    pub est_len: usize,
    pub risk_raw: [f64; MAX_RISK_DIM],
    pub risk_len: usize,
    pub latency_us: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct ServoTickOutput {
    pub servo_cmd_rad: [f64; 10],
    pub yaw_cmd_rad: [f64; 4],
    pub safety: SafetyStatus,
    pub latency_us: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct CycleOutput {
    pub policy: PolicyStepOutput,
    pub last_tick: ServoTickOutput,
    pub last_sensor: SensorReading,
}

#[derive(Debug, Clone, Copy)]
pub struct BenchStats {
    pub iters: usize,
    pub min_us: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p99_9_us: f64,
    pub max_us: f64,
}

pub struct SerpWormRuntime {
    pub meta: SwbMetadata,
    pub model: PolicyModel,
    pub workspace: InferenceWorkspace,
    pub safety: SafetyGuard,
    pub apply_frame_flip: bool,
    pub simulate_bus_delay: bool,
    pub total_params: usize,
    pub file_bytes: usize,
    pub crc32: u32,

    pub steps_per_action: usize,
    pub servo_gain: f64,
    pub servo_slew: f64,
    pub yaw_gain: f64,
    pub yaw_slew: f64,
    pub vx_scale: f64,
    pub wz_scale: f64,

    servo_neutral: [f64; 10],
    pub servo_targets: [f64; 10],
    pub yaw_targets: [f64; 4],
    pub servo_des: [f64; 10],
    pub yaw_des: [f64; 4],
    pub prev_action: [f64; MAX_ACTION_DIM],
    pending_phys_action: [f64; MAX_ACTION_DIM],
    last_raw_action: [f64; MAX_ACTION_DIM],

    prev_angles: [f64; 14],
    pub dq: [f64; 14],
    delayed_raw: [f64; 20],
    last_packet: [f64; 20],
    pub history: Vec<f32>, // [history_len * frame_size]
    frame_scratch: Vec<f32>,

    pub cmd: [f64; 3],
    pub path_obs: [f64; 4],
    pub mode_id: i32,
    initialized: bool,
}

impl SerpWormRuntime {
    pub fn from_swb_file(
        path: impl AsRef<Path>,
        apply_frame_flip: bool,
        simulate_bus_delay: bool,
    ) -> Result<Self, String> {
        let archive = SwbArchive::from_file(path)?;
        Self::from_archive(archive, apply_frame_flip, simulate_bus_delay)
    }

    pub fn from_archive(
        archive: SwbArchive,
        apply_frame_flip: bool,
        simulate_bus_delay: bool,
    ) -> Result<Self, String> {
        if archive.meta.action_size == 17
            || archive.meta.tendon_pairing == TendonPairing::Independent12d
        {
            return Err(
                "17-DOF PA12 v2 SWB archives must use V2PolicyController rather than 14-DOF SerpWormRuntime"
                    .to_string(),
            );
        }
        let total_params = archive.total_params();
        let file_bytes = archive.file_bytes;
        let crc32 = archive.crc32;
        let model = PolicyModel::from_swb(&archive)?;
        let workspace = model.new_workspace();
        let meta = archive.meta;

        let sensor_dt = meta.sensor_dt_s;
        let policy_dt = meta.policy_dt_s;
        let steps_per_action = ((policy_dt / sensor_dt).round() as usize).max(1);
        let servo_gain = 1.0 - (-sensor_dt / meta.hardware.servo_filter_tau_s.max(1e-4)).exp();
        let servo_slew = meta.hardware.servo_slew_rad_s * sensor_dt;
        let yaw_gain = 1.0 - (-sensor_dt / meta.hardware.yaw_filter_tau_s.max(1e-4)).exp();
        let yaw_slew = meta.hardware.yaw_slew_rad_s * sensor_dt;
        let vx_scale = meta.vx_scale_floor.max(meta.vx_max_mm_s * 1e-3);
        let wz_scale = 0.10f64.max(meta.wz_max_rad_s);
        let servo_neutral = [meta.hardware.servo_neutral_rad(); 10];
        let safety = SafetyGuard::new(meta.safety);

        let hist_len = meta.history_len * meta.frame_size;
        let frame_size = meta.frame_size;

        Ok(Self {
            meta,
            model,
            workspace,
            safety,
            apply_frame_flip,
            simulate_bus_delay,
            total_params,
            file_bytes,
            crc32,
            steps_per_action,
            servo_gain,
            servo_slew,
            yaw_gain,
            yaw_slew,
            vx_scale,
            wz_scale,
            servo_neutral,
            servo_targets: servo_neutral,
            yaw_targets: [0.0; 4],
            servo_des: servo_neutral,
            yaw_des: [0.0; 4],
            prev_action: [0.0; MAX_ACTION_DIM],
            pending_phys_action: [0.0; MAX_ACTION_DIM],
            last_raw_action: [0.0; MAX_ACTION_DIM],
            prev_angles: [0.0; 14],
            dq: [0.0; 14],
            delayed_raw: [0.0; 20],
            last_packet: [0.0; 20],
            history: vec![0.0f32; hist_len],
            frame_scratch: vec![0.0f32; frame_size],
            cmd: [0.0; 3],
            path_obs: [0.0; 4],
            mode_id: 2,
            initialized: false,
        })
    }

    pub fn set_safety_config(&mut self, cfg: SafetyConfig) {
        self.safety = SafetyGuard::new(cfg);
        self.safety
            .reset(Some(&self.servo_targets), Some(&self.yaw_targets), None);
    }

    #[inline]
    pub fn infer_raw(&mut self, obs_seq: &[f32]) -> Result<InferOutput, String> {
        let expected = self.meta.history_len * self.meta.frame_size;
        if obs_seq.len() != expected {
            return Err(format!(
                "obs_seq length {} != expected {} ({}x{})",
                obs_seq.len(),
                expected,
                self.meta.history_len,
                self.meta.frame_size
            ));
        }
        Ok(self.model.infer(obs_seq, &mut self.workspace))
    }

    #[inline]
    fn pack_raw_sensor(&self, sensor: &SensorReading) -> [f64; 20] {
        let mut raw = [0.0f64; 20];
        raw[0..10].copy_from_slice(&sensor.servo_rad);
        raw[10..14].copy_from_slice(&sensor.yaw_rad);
        if self.apply_frame_flip {
            for i in 0..3 {
                raw[14 + i] = sensor.gyro_rad_s[i] * self.meta.frame_flip[i];
                raw[17 + i] = sensor.proj_g[i] * self.meta.frame_flip[i];
            }
        } else {
            raw[14..17].copy_from_slice(&sensor.gyro_rad_s);
            raw[17..20].copy_from_slice(&sensor.proj_g);
        }
        raw
    }

    pub fn ingest_sensor(&mut self, sensor: &SensorReading, is_reset: bool) -> [f64; 20] {
        let raw = self.pack_raw_sensor(sensor);
        let packet = if is_reset {
            self.delayed_raw = raw;
            self.prev_angles.copy_from_slice(&raw[..14]);
            self.dq = [0.0; 14];
            raw
        } else {
            let pkt = if self.simulate_bus_delay {
                let prev = self.delayed_raw;
                self.delayed_raw = raw;
                prev
            } else {
                self.delayed_raw = raw;
                raw
            };
            let inv_dt = 1.0 / self.meta.sensor_dt_s;
            let alpha = self.meta.dq_ema_alpha;
            for i in 0..14 {
                let dq_inst = (pkt[i] - self.prev_angles[i]) * inv_dt;
                self.dq[i] += alpha * (dq_inst - self.dq[i]);
            }
            self.prev_angles.copy_from_slice(&pkt[..14]);
            pkt
        };
        self.last_packet = packet;
        packet
    }

    #[inline]
    fn sanitize_f32(v: f64) -> f32 {
        let f = v as f32;
        if f.is_finite() { f } else { 0.0 }
    }

    fn build_frame_into(&mut self, pkt: &[f64; 20]) {
        let mut pos = 0usize;
        for i in 0..14 {
            self.frame_scratch[pos] = Self::sanitize_f32(pkt[i] / self.meta.angle_scale[i]);
            pos += 1;
        }
        for i in 0..14 {
            self.frame_scratch[pos] = Self::sanitize_f32((self.dq[i] / 3.0).clamp(-3.0, 3.0));
            pos += 1;
        }
        if self.meta.include_q_err {
            for i in 0..10 {
                let err = ((self.servo_targets[i] - pkt[i]) / self.meta.angle_scale[i]).clamp(-2.0, 2.0);
                self.frame_scratch[pos] = Self::sanitize_f32(err);
                pos += 1;
            }
            for i in 0..4 {
                let err = ((self.yaw_targets[i] - pkt[10 + i]) / self.meta.angle_scale[10 + i]).clamp(-2.0, 2.0);
                self.frame_scratch[pos] = Self::sanitize_f32(err);
                pos += 1;
            }
        }
        for i in 14..20 {
            self.frame_scratch[pos] = Self::sanitize_f32(pkt[i]);
            pos += 1;
        }
        for i in 0..self.meta.action_size {
            self.frame_scratch[pos] = Self::sanitize_f32(self.prev_action[i]);
            pos += 1;
        }
        if self.meta.model_type == ModelType::UnifiedTemporal {
            let mid = self.mode_id.clamp(0, 2) as usize;
            for i in 0..3 {
                self.frame_scratch[pos] = if i == mid { 1.0 } else { 0.0 };
                pos += 1;
            }
        }
        self.frame_scratch[pos] = Self::sanitize_f32(self.cmd[0] / self.vx_scale);
        self.frame_scratch[pos + 1] = Self::sanitize_f32(self.cmd[1] / self.wz_scale);
        self.frame_scratch[pos + 2] = Self::sanitize_f32(self.cmd[2]);
        pos += 3;
        if self.meta.include_path_obs {
            for i in 0..4 {
                self.frame_scratch[pos] = Self::sanitize_f32(self.path_obs[i]);
                pos += 1;
            }
        }
        debug_assert_eq!(pos, self.meta.frame_size);
    }

    pub fn reset(
        &mut self,
        initial_sensor: &SensorReading,
        cmd: [f64; 3],
        mode_id: i32,
        path_obs: Option<[f64; 4]>,
    ) {
        self.servo_targets = self.servo_neutral;
        self.yaw_targets = [0.0; 4];
        self.servo_des = self.servo_neutral;
        self.yaw_des = [0.0; 4];
        self.prev_action = [0.0; MAX_ACTION_DIM];
        self.pending_phys_action = [0.0; MAX_ACTION_DIM];
        self.last_raw_action = [0.0; MAX_ACTION_DIM];
        self.cmd = cmd;
        self.path_obs = path_obs.unwrap_or([0.0; 4]);
        self.mode_id = mode_id;
        self.safety.reset(
            Some(&self.servo_targets),
            Some(&self.yaw_targets),
            Some(initial_sensor.timestamp_s),
        );

        let pkt = self.ingest_sensor(initial_sensor, true);
        self.build_frame_into(&pkt);
        let f = self.meta.frame_size;
        for t in 0..self.meta.history_len {
            self.history[t * f..(t + 1) * f].copy_from_slice(&self.frame_scratch[..f]);
        }
        self.initialized = true;
    }

    fn sync_latest_frame_command(&mut self) {
        let f = self.meta.frame_size;
        let last_base = (self.meta.history_len - 1) * f;
        let cmd_dim = self.meta.cmd_dim;
        let cmd_start = last_base + (f - cmd_dim);
        self.history[cmd_start] = Self::sanitize_f32(self.cmd[0] / self.vx_scale);
        self.history[cmd_start + 1] = Self::sanitize_f32(self.cmd[1] / self.wz_scale);
        self.history[cmd_start + 2] = Self::sanitize_f32(self.cmd[2]);
        if self.meta.include_path_obs {
            let p_start = last_base + (f - 4);
            for i in 0..4 {
                self.history[p_start + i] = Self::sanitize_f32(self.path_obs[i]);
            }
        }
        if self.meta.model_type == ModelType::UnifiedTemporal {
            let mid = self.mode_id.clamp(0, 2) as usize;
            let m_start = last_base + (f - cmd_dim - 3);
            for i in 0..3 {
                self.history[m_start + i] = if i == mid { 1.0 } else { 0.0 };
            }
        }
    }

    fn map_action(&self, raw_action: &[f64; MAX_ACTION_DIM]) -> ([f64; 10], [f64; 4], [f64; MAX_ACTION_DIM]) {
        let act_n = self.meta.action_size;
        let mut u = [0.0f64; MAX_ACTION_DIM];
        for i in 0..act_n {
            let a = raw_action[i].clamp(-1.0, 1.0);
            u[i] = match self.meta.action_mode {
                ActionMode::Delta => (self.prev_action[i] + a * self.meta.delta_step_scale).clamp(-1.0, 1.0),
                ActionMode::Absolute => a,
            };
        }

        let pos_span = self.meta.hardware.servo_max_rad() - self.meta.hardware.servo_neutral_rad();
        let neg_span = self.meta.hardware.servo_neutral_rad() - self.meta.hardware.servo_min_rad();
        let mut c = [0.0f64; 10];
        let mut y_eff = [0.0f64; 4];
        let mut phys_act = [0.0f64; MAX_ACTION_DIM];

        if self.meta.model_type == ModelType::UnifiedTemporal {
            let mid = self.mode_id;
            let t_sz = match self.meta.tendon_pairing {
                TendonPairing::Paired5d => 5,
                TendonPairing::Independent10d => 10,
                TendonPairing::Independent12d => 12,
            };
            for i in 0..t_sz {
                let tv = if mid == 0 { 0.0 } else { u[i] };
                phys_act[i] = tv;
                if t_sz == 5 {
                    c[2 * i] = tv;
                    c[2 * i + 1] = tv;
                } else {
                    c[i] = tv;
                }
            }
            for i in 0..4 {
                let yv = if mid == 1 { 0.0 } else { u[t_sz + i] };
                y_eff[i] = yv;
                phys_act[t_sz + i] = yv;
            }
        } else {
            c.copy_from_slice(&u[..10]);
            phys_act[..10].copy_from_slice(&u[..10]);
            y_eff.copy_from_slice(&u[10..14]);
            phys_act[10..14].copy_from_slice(&u[10..14]);
        }

        let s_min = self.meta.hardware.servo_min_rad();
        let s_max = self.meta.hardware.servo_max_rad();
        let y_lim = self.meta.hardware.yaw_action_limit_rad();
        let mut servo_des = [0.0f64; 10];
        let mut yaw_des = [0.0f64; 4];
        for i in 0..10 {
            let val = self.servo_neutral[i] + c[i].max(0.0) * pos_span + c[i].min(0.0) * neg_span;
            servo_des[i] = val.clamp(s_min, s_max);
        }
        for i in 0..4 {
            yaw_des[i] = y_eff[i] * y_lim;
        }
        (servo_des, yaw_des, phys_act)
    }

    /// Execute 10 Hz policy inference and latch desired targets (zero heap allocation).
    pub fn begin_policy_step(
        &mut self,
        cmd: Option<[f64; 3]>,
        mode_id: Option<i32>,
        path_obs: Option<[f64; 4]>,
    ) -> Result<PolicyStepOutput, String> {
        if !self.initialized {
            return Err("SerpWormRuntime::reset() must be called before stepping".to_string());
        }
        let mut updated = false;
        if let Some(c) = cmd {
            self.cmd = c;
            updated = true;
        }
        if let Some(p) = path_obs {
            self.path_obs = p;
            updated = true;
        }
        if let Some(m) = mode_id {
            self.mode_id = m;
            updated = true;
        }
        if updated {
            self.sync_latest_frame_command();
        }

        let t0 = Instant::now();
        let inf = self.model.infer(&self.history, &mut self.workspace);
        let latency_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut raw_act = [0.0f64; MAX_ACTION_DIM];
        for i in 0..inf.action_len {
            raw_act[i] = inf.action[i] as f64;
        }
        let mut est_raw = [0.0f64; MAX_EST_DIM];
        for i in 0..inf.est_len {
            est_raw[i] = inf.est[i] as f64;
        }
        let mut risk_raw = [0.0f64; MAX_RISK_DIM];
        for i in 0..inf.risk_len {
            risk_raw[i] = inf.risk[i] as f64;
        }

        let risk_opt = if inf.risk_len >= 3 {
            Some(&risk_raw[..inf.risk_len])
        } else {
            None
        };
        let risk_scale = self.safety.compute_risk_scale(risk_opt);
        if risk_scale < 1.0 {
            for item in raw_act.iter_mut().take(inf.action_len) {
                *item *= risk_scale;
            }
        }

        let (servo_des, yaw_des, phys_act) = self.map_action(&raw_act);
        self.servo_des = servo_des;
        self.yaw_des = yaw_des;
        self.pending_phys_action = phys_act;
        self.last_raw_action = raw_act;

        Ok(PolicyStepOutput {
            raw_action: raw_act,
            physical_action: phys_act,
            action_len: inf.action_len,
            servo_des_rad: servo_des,
            yaw_des_rad: yaw_des,
            est_raw,
            est_len: inf.est_len,
            risk_raw,
            risk_len: inf.risk_len,
            latency_us,
        })
    }

    /// Advance 50 Hz first-order filter + slew cap and run `SafetyGuard` (zero heap allocation).
    pub fn compute_servo_command(
        &mut self,
        sensor: &SensorReading,
        dt_s: Option<f64>,
        now_s: Option<f64>,
    ) -> ServoTickOutput {
        let t0 = Instant::now();
        let dt = dt_s.unwrap_or(self.meta.sensor_dt_s);
        let (s_gain, s_slew, y_gain, y_slew) = if (dt - self.meta.sensor_dt_s).abs() <= 1e-9 {
            (self.servo_gain, self.servo_slew, self.yaw_gain, self.yaw_slew)
        } else {
            (
                1.0 - (-dt / self.meta.hardware.servo_filter_tau_s.max(1e-4)).exp(),
                self.meta.hardware.servo_slew_rad_s * dt,
                1.0 - (-dt / self.meta.hardware.yaw_filter_tau_s.max(1e-4)).exp(),
                self.meta.hardware.yaw_slew_rad_s * dt,
            )
        };

        let mut cand_servo = [0.0f64; 10];
        let mut cand_yaw = [0.0f64; 4];
        for i in 0..10 {
            let delta = (s_gain * (self.servo_des[i] - self.servo_targets[i])).clamp(-s_slew, s_slew);
            cand_servo[i] = self.servo_targets[i] + delta;
        }
        for i in 0..4 {
            let delta = (y_gain * (self.yaw_des[i] - self.yaw_targets[i])).clamp(-y_slew, y_slew);
            cand_yaw[i] = self.yaw_targets[i] + delta;
        }

        let mut proj_g_flu = sensor.proj_g;
        if self.apply_frame_flip {
            for i in 0..3 {
                proj_g_flu[i] *= self.meta.frame_flip[i];
            }
        }
        let (safe_servo, safe_yaw, status) = self.safety.filter_targets(
            &cand_servo,
            &cand_yaw,
            sensor,
            dt,
            now_s,
            Some(&proj_g_flu),
        );
        self.servo_targets = safe_servo;
        self.yaw_targets = safe_yaw;
        let latency_us = t0.elapsed().as_secs_f64() * 1e6;

        ServoTickOutput {
            servo_cmd_rad: safe_servo,
            yaw_cmd_rad: safe_yaw,
            safety: status,
            latency_us,
        }
    }

    /// Commit `prev_action` and shift rolling causal history window (zero heap allocation).
    pub fn end_policy_step(
        &mut self,
        cmd: Option<[f64; 3]>,
        mode_id: Option<i32>,
        path_obs: Option<[f64; 4]>,
    ) {
        if let Some(c) = cmd {
            self.cmd = c;
        }
        if let Some(p) = path_obs {
            self.path_obs = p;
        }
        if let Some(m) = mode_id {
            self.mode_id = m;
        }
        self.prev_action = self.pending_phys_action;
        let pkt = self.last_packet;
        self.build_frame_into(&pkt);
        let f = self.meta.frame_size;
        let h = self.meta.history_len;
        if h > 1 {
            self.history.copy_within(f..h * f, 0);
        }
        self.history[(h - 1) * f..h * f].copy_from_slice(&self.frame_scratch[..f]);
    }

    /// Run one complete 10 Hz policy step + `steps_per_action` 50 Hz servo ticks on a `HardwareBus`.
    pub fn run_policy_cycle<B: HardwareBus>(
        &mut self,
        bus: &mut B,
        cmd: [f64; 3],
        mode_id: Option<i32>,
        path_obs: Option<[f64; 4]>,
        last_sensor: Option<SensorReading>,
    ) -> Result<CycleOutput, BusError> {
        let mut sensor_cur = match last_sensor {
            Some(s) => s,
            None => bus.read_sensors()?,
        };
        if !self.initialized {
            self.reset(&sensor_cur, cmd, mode_id.unwrap_or(self.mode_id), path_obs);
        }
        let policy = self
            .begin_policy_step(Some(cmd), mode_id, path_obs)
            .map_err(BusError::Protocol)?;
        let mut last_tick = None;
        for _ in 0..self.steps_per_action {
            let tick = self.compute_servo_command(&sensor_cur, None, None);
            if tick.safety.estop_active {
                bus.emergency_stop()?;
            } else {
                bus.write_targets(&tick.servo_cmd_rad, &tick.yaw_cmd_rad)?;
            }
            sensor_cur = bus.read_sensors()?;
            self.ingest_sensor(&sensor_cur, false);
            last_tick = Some(tick);
        }
        self.end_policy_step(Some(self.cmd), Some(self.mode_id), Some(self.path_obs));
        Ok(CycleOutput {
            policy,
            last_tick: last_tick.unwrap(),
            last_sensor: sensor_cur,
        })
    }

    /// Measure single-threaded zero-allocation inference latency in microseconds.
    pub fn bench_inference(&mut self, iters: usize, warmup: usize) -> BenchStats {
        let n_elems = self.meta.history_len * self.meta.frame_size;
        let mut obs = vec![0.0f32; n_elems];
        for (i, v) in obs.iter_mut().enumerate() {
            *v = ((i as f32 * 0.137).sin()) * 0.5;
        }
        let mut sink = 0.0f32;
        for _ in 0..warmup {
            let out = self.model.infer(&obs, &mut self.workspace);
            sink += out.action[0];
        }
        let count = iters.max(1);
        let mut samples_us = Vec::with_capacity(count);
        for k in 0..count {
            obs[k % n_elems] = ((k as f32) * 0.011).cos() * 0.25;
            let t0 = Instant::now();
            let out = self.model.infer(&obs, &mut self.workspace);
            let dt_us = t0.elapsed().as_secs_f64() * 1e6;
            sink += out.action[0];
            samples_us.push(dt_us);
        }
        std::hint::black_box(sink);
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = samples_us.iter().sum();
        let pct = |p: f64| -> f64 {
            let idx = ((samples_us.len() - 1) as f64 * p).round() as usize;
            samples_us[idx.min(samples_us.len() - 1)]
        };
        BenchStats {
            iters: count,
            min_us: samples_us[0],
            mean_us: sum / (count as f64),
            p50_us: pct(0.50),
            p95_us: pct(0.95),
            p99_us: pct(0.99),
            p99_9_us: pct(0.999),
            max_us: samples_us[samples_us.len() - 1],
        }
    }
}

// ---------------------------------------------------------------------------
// Universal N-DoF MLP Policy Runtime (FastGpuPPO / Go2 / G1 / Franka / etc.)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct MlpStepOutput {
    pub raw_action: [f64; MAX_MLP_ACT_DIM],
    pub clamped_action: [f64; MAX_MLP_ACT_DIM],
    pub q_target: [f64; MAX_MLP_ACT_DIM],
    pub tau_cmd: [f64; MAX_MLP_ACT_DIM],
    pub act_len: usize,
    pub safety: GenericSafetyStatus,
    pub latency_us: f64,
}

pub struct MlpRuntime {
    pub meta: MlpMetadata,
    pub model: MlpActorModel,
    pub workspace: MlpWorkspace,
    pub safety: GenericSafetyGuard,
    pub total_params: usize,
    pub file_bytes: usize,
    pub crc32: u32,
    action_scratch: [f32; MAX_MLP_ACT_DIM],
    q_des_scratch: [f64; MAX_MLP_ACT_DIM],
}

impl MlpRuntime {
    pub fn from_swb_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let archive = SwbArchive::from_file(path)?;
        Self::from_archive(archive)
    }

    pub fn from_archive(archive: SwbArchive) -> Result<Self, String> {
        let total_params = archive.total_params();
        let file_bytes = archive.file_bytes;
        let crc32 = archive.crc32;
        let model = MlpActorModel::from_swb(&archive)?;
        let workspace = model.new_workspace();
        let meta = archive
            .meta
            .mlp
            .ok_or_else(|| "SWB archive missing MlpMetadata".to_string())?;
        let safety = GenericSafetyGuard::new(meta.safety.clone());
        Ok(Self {
            meta,
            model,
            workspace,
            safety,
            total_params,
            file_bytes,
            crc32,
            action_scratch: [0.0f32; MAX_MLP_ACT_DIM],
            q_des_scratch: [0.0f64; MAX_MLP_ACT_DIM],
        })
    }

    pub fn reset(&mut self, q_init: Option<&[f64]>, timestamp_s: Option<f64>) {
        self.safety.reset(q_init, timestamp_s);
    }

    /// Zero-allocation stateless FP32 MLP inference.
    #[inline]
    pub fn infer(&mut self, obs: &[f32], out_action: &mut [f32]) -> Result<(), String> {
        if obs.len() != self.model.obs_dim {
            return Err(format!(
                "obs length {} != expected obs_dim {}",
                obs.len(),
                self.model.obs_dim
            ));
        }
        if out_action.len() < self.model.act_dim {
            return Err(format!(
                "out_action length {} < expected act_dim {}",
                out_action.len(),
                self.model.act_dim
            ));
        }
        self.model
            .infer(obs, &mut self.workspace, &mut out_action[..self.model.act_dim]);
        Ok(())
    }

    /// Execute one zero-allocation guarded control step:
    /// `MlpActorModel::infer` -> optional clip -> `q_default + action_scale * act` ->
    /// `GenericSafetyGuard` watchdog + speed-derated PD torque clamp.
    #[allow(clippy::too_many_arguments)]
    pub fn step_guarded(
        &mut self,
        obs: &[f32],
        q_meas: &[f64],
        qd_meas: &[f64],
        proj_g_z: f64,
        timestamp_s: f64,
        dt_s: Option<f64>,
        now_s: Option<f64>,
        bus_ok: bool,
    ) -> Result<MlpStepOutput, String> {
        let n = self.model.act_dim;
        if obs.len() != self.model.obs_dim {
            return Err(format!(
                "obs length {} != expected obs_dim {}",
                obs.len(),
                self.model.obs_dim
            ));
        }
        if q_meas.len() != n {
            return Err(format!("q_meas length {} != expected act_dim {n}", q_meas.len()));
        }
        if qd_meas.len() != n {
            return Err(format!("qd_meas length {} != expected act_dim {n}", qd_meas.len()));
        }

        let t0 = Instant::now();
        let obs_finite = obs.iter().all(|v| v.is_finite());
        if obs_finite {
            self.model
                .infer(obs, &mut self.workspace, &mut self.action_scratch[..n]);
        } else {
            self.action_scratch[..n].fill(0.0);
        }

        let mut raw_action = [0.0f64; MAX_MLP_ACT_DIM];
        let mut clamped_action = [0.0f64; MAX_MLP_ACT_DIM];
        let clip = self.meta.action_clip;
        for i in 0..n {
            let a = self.action_scratch[i] as f64;
            raw_action[i] = a;
            let ac = if clip > 0.0 && a.is_finite() {
                a.clamp(-clip, clip)
            } else {
                a
            };
            clamped_action[i] = ac;
            self.q_des_scratch[i] = self.meta.q_default[i] + self.meta.action_scale[i] * ac;
        }

        let dt = dt_s.unwrap_or(self.meta.policy_dt_s);
        let mut q_target = [0.0f64; MAX_MLP_ACT_DIM];
        let mut tau_cmd = [0.0f64; MAX_MLP_ACT_DIM];
        let status = self.safety.filter_and_compute_pd(
            &self.q_des_scratch[..n],
            q_meas,
            qd_meas,
            proj_g_z,
            timestamp_s,
            dt,
            now_s,
            bus_ok,
            !obs_finite,
            &mut q_target[..n],
            &mut tau_cmd[..n],
        );
        let latency_us = t0.elapsed().as_secs_f64() * 1e6;

        Ok(MlpStepOutput {
            raw_action,
            clamped_action,
            q_target,
            tau_cmd,
            act_len: n,
            safety: status,
            latency_us,
        })
    }

    /// Measure single-threaded zero-allocation MLP inference latency in microseconds.
    pub fn bench_inference(&mut self, iters: usize, warmup: usize) -> BenchStats {
        let obs_dim = self.model.obs_dim;
        let act_dim = self.model.act_dim;
        let mut obs = vec![0.0f32; obs_dim];
        for (i, v) in obs.iter_mut().enumerate() {
            *v = ((i as f32 * 0.137).sin()) * 0.5;
        }
        let mut out = [0.0f32; MAX_MLP_ACT_DIM];
        let mut sink = 0.0f32;
        for _ in 0..warmup {
            self.model.infer(&obs, &mut self.workspace, &mut out[..act_dim]);
            sink += out[0];
        }
        let count = iters.max(1);
        let mut samples_us = Vec::with_capacity(count);
        for k in 0..count {
            obs[k % obs_dim] = ((k as f32) * 0.011).cos() * 0.25;
            let t0 = Instant::now();
            self.model.infer(&obs, &mut self.workspace, &mut out[..act_dim]);
            let dt_us = t0.elapsed().as_secs_f64() * 1e6;
            sink += out[0];
            samples_us.push(dt_us);
        }
        std::hint::black_box(sink);
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = samples_us.iter().sum();
        let pct = |p: f64| -> f64 {
            let idx = ((samples_us.len() - 1) as f64 * p).round() as usize;
            samples_us[idx.min(samples_us.len() - 1)]
        };
        BenchStats {
            iters: count,
            min_us: samples_us[0],
            mean_us: sum / (count as f64),
            p50_us: pct(0.50),
            p95_us: pct(0.95),
            p99_us: pct(0.99),
            p99_9_us: pct(0.999),
            max_us: samples_us[samples_us.len() - 1],
        }
    }
}
