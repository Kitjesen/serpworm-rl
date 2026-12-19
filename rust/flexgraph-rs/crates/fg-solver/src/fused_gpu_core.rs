//! Native pure-Rust GPU driver for `fused_physics.cu` (`external_kernel_v3` + `segment_solve_kernel_v3`).
//!
//! Compiles `fused_physics_nvrtc.cu` via NVRTC with `--std=c++17` (strict IEEE-754 FP64,
//! NEVER `--use_fast_math`) and executes batched Lie-group beam + wheel/tendon/yaw substeps
//! with zero Python runtime dependency and optional CUDA Graph capture/replay.

use std::ffi::c_void;
use std::sync::Arc;

use fg_robots::{
    SerpWormV2Topology, V2_ELEMENTS_PER_STRIP, V2_NUM_PLATES, V2_NUM_SEGMENTS, V2_NUM_STRIPS,
    V2_TOTAL_NODES,
};

use crate::kernels::build_fused_physics_source;
use crate::nvrtc_driver::{CudaDeviceBuf, CudaFunction, CudaModule, CudaStream, CudaGraphExec, NvrtcCudaRuntime};

/// Default `make_off_pipe()` 12-float descriptor matching `serpworm.physics.gpu_core`.
pub const OFF_PIPE_CFG: [f64; 12] = [
    0.0, 0.0, 1_000_000.0, 1_000_000.0, -1_000_000.0, 0.5, 0.0, 1.0, 0.75, 0.118, 0.0, 0.008,
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct GraphCacheKey {
    steps: usize,
    gravity_z_bits: u64,
    ground_contact: bool,
}

/// Native pure-Rust GPU driver for the 6-segment PA12 v2 robot (`SerpWormV2Topology`).
pub struct RustFusedGpuCore {
    pub rt: Arc<NvrtcCudaRuntime>,
    pub topo: SerpWormV2Topology,
    pub batch: usize,
    pub ground_contact: bool,
    pub gravity_z: f64,
    pub weight_n: f64,
    pub beam_mass_kg: f64,

    _module: CudaModule,
    fn_ext: CudaFunction,
    fn_seg_e16: CudaFunction,
    fn_seg_e8: CudaFunction,
    fn_seg_e0: CudaFunction,
    cap_stream: CudaStream,
    cached_graph: Option<(GraphCacheKey, CudaGraphExec)>,

    // Mutable batched state buffers (FP64 / u8)
    d_x: CudaDeviceBuf,                    // [B, D, 7]
    d_v: CudaDeviceBuf,                    // [B, D, 6]
    d_servo: CudaDeviceBuf,                // [B, P]
    d_target: CudaDeviceBuf,               // [B, P]
    d_yaw_tgt: CudaDeviceBuf,              // [B, count-1]
    d_spin: CudaDeviceBuf,                 // [B, P, 2]
    d_angle: CudaDeviceBuf,                // [B, P, 2]
    d_memory: CudaDeviceBuf,               // [B, P, 2, 3]
    d_tension: CudaDeviceBuf,              // [B, count, 4]
    d_support: CudaDeviceBuf,              // [B, P, 2]
    d_last_slip: CudaDeviceBuf,            // [B, P, 2, 2]
    d_last_yaw_torque: CudaDeviceBuf,      // [B, count-1]
    d_last_yaw_cap: CudaDeviceBuf,         // [B, count-1]
    d_plate_ext: CudaDeviceBuf,            // [B, P, 6]
    d_ratchet_play: CudaDeviceBuf,         // [B, P, 2]
    d_soil_sinkage: CudaDeviceBuf,         // [B, P, 2]
    d_plate_k_contact: CudaDeviceBuf,      // [B, P, 21]
    d_last_wall_force: CudaDeviceBuf,      // [B, P]
    d_last_strip_wall_force: CudaDeviceBuf,// [B, S]
    d_last_strip_min_z: CudaDeviceBuf,     // [B, S]
    d_strip_buf: CudaDeviceBuf,            // [max(1, E-2), 78, B*S]
    d_failed: CudaDeviceBuf,               // [1] aligned uint32_t atomic failure flag

    // Static / parameter buffers
    d_rest_x: CudaDeviceBuf,               // [B, D, 7]
    d_wheel_mu: CudaDeviceBuf,             // [B]
    d_mass_scale: CudaDeviceBuf,           // [B]
    d_yaw_kp: CudaDeviceBuf,               // [B]
    d_yaw_kd: CudaDeviceBuf,               // [B]
    d_yaw_torque_limit: CudaDeviceBuf,     // [B]
    d_yaw_speed_limit: CudaDeviceBuf,      // [B]
    d_servo_torque_limit: CudaDeviceBuf,   // [B]
    d_servo_speed_limit: CudaDeviceBuf,    // [B]
    d_strip_nodes: CudaDeviceBuf,          // [S, E+1] i32
    d_lengths: CudaDeviceBuf,              // [S, E]
    d_transforms: CudaDeviceBuf,           // [S, E, 2, 7]
    d_rest_local: CudaDeviceBuf,           // [S, E, 12]
    d_k_pack: CudaDeviceBuf,               // [S, E, 16]
    d_m_pack: CudaDeviceBuf,               // [S, E, 16]
    d_a_pack: CudaDeviceBuf,               // [S, E, 16]
    d_mounts: CudaDeviceBuf,               // [P, 2, 3]
    d_anchors: CudaDeviceBuf,              // [4, 3]
    d_guides: CudaDeviceBuf,               // [4, 3]
    d_conn_arm: CudaDeviceBuf,             // [3]
    d_plate_inertia: CudaDeviceBuf,        // [P, 3] per-plate diagonal inertia (parallel-axis applied)
    d_has_wheel: CudaDeviceBuf,            // [P] i32 active wheel/caster mask
    d_strip_arc_lengths: CudaDeviceBuf,    // [S] f64 true discretized strip arc lengths
    d_plate_com_offsets: CudaDeviceBuf,    // [P, 3] f64 body-frame CoM offsets (scaled by overhang_scale)
    d_env_terrain: CudaDeviceBuf,          // [B, 5]
    d_wall_cfg: CudaDeviceBuf,             // [B, 5]
    d_env_dynamics: CudaDeviceBuf,         // [B, 8]
    d_plate_masses: CudaDeviceBuf,         // [B, P]
    d_rayleigh_beta: CudaDeviceBuf,        // [B]
    d_ground_geom: CudaDeviceBuf,          // [B, 5]
    d_pipe_cfg: CudaDeviceBuf,             // [B, 12]
    d_plate_terrain: CudaDeviceBuf,        // [B, P, 9]
    d_use_plate_terrain: CudaDeviceBuf,    // [B] u8
    d_obs_field: CudaDeviceBuf,            // [B, 16]
}

impl RustFusedGpuCore {
    /// Instantiate a PA12 v2 fused CUDA physics solver on GPU.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        topo: SerpWormV2Topology,
        batch: usize,
        ground_contact: bool,
    ) -> Result<Self, String> {
        if batch == 0 {
            return Err("batch must be >= 1".into());
        }
        let b = batch;
        let p = V2_NUM_PLATES;
        let c = V2_NUM_SEGMENTS;
        let s = V2_NUM_STRIPS;
        let e = V2_ELEMENTS_PER_STRIP;
        let d = V2_TOTAL_NODES;

        let art = rt.compile_cached(
            build_fused_physics_source(),
            "serpworm_fused_v3_nvrtc",
            None,
            &["--std=c++17"],
            None,
            true,
        )?;
        let module = rt.load_module(&art.binary)?;
        let fn_ext = module.get_function("external_kernel_v3")?;
        let fn_seg_e16 = module.get_function("segment_solve_kernel_v3_e16")?;
        let fn_seg_e8 = module.get_function("segment_solve_kernel_v3_e8")?;
        let fn_seg_e0 = module.get_function("segment_solve_kernel_v3_e0")?;
        let cap_stream = rt.create_stream()?;

        let hw = &topo.hw;
        let gravity_z = hw.gravity_z;

        // Compute exact robot weight matching `GPUCore.mass_action(gravity)`:
        // Sum plate_masses + element translational z-mass 2 * (M_22 + M_28) across all S*E elements.
        let plate_mass_sum: f64 = hw.plate_masses.iter().sum();
        let beam_mass_sum: f64 = topo
            .m_pack
            .iter()
            .map(|mp| 2.0 * (mp[2] + mp[10]))
            .sum();
        let weight_n = (plate_mass_sum + beam_mass_sum) * gravity_z.abs();

        // Flatten host topology arrays
        let mut rest_flat = Vec::with_capacity(b * d * 7);
        for _ in 0..b {
            for node in &topo.rest_x {
                rest_flat.extend_from_slice(node);
            }
        }
        let d_rest_x = rt.alloc_slice(&rest_flat)?;
        let d_x = rt.alloc_slice(&rest_flat)?;
        let d_v = rt.alloc_zeros(b * d * 6 * std::mem::size_of::<f64>())?;
        let neutral_rad = hw.servo_neutral_deg.to_radians();
        let d_servo = rt.alloc_slice(&vec![neutral_rad; b * p])?;
        let d_target = rt.alloc_slice(&vec![neutral_rad; b * p])?;
        let d_yaw_tgt = rt.alloc_zeros(b * (c - 1) * std::mem::size_of::<f64>())?;
        let d_spin = rt.alloc_zeros(b * p * 2 * std::mem::size_of::<f64>())?;
        let d_angle = rt.alloc_zeros(b * p * 2 * std::mem::size_of::<f64>())?;
        let d_memory = rt.alloc_zeros(b * p * 2 * 3 * std::mem::size_of::<f64>())?;
        let d_tension = rt.alloc_zeros(b * c * 4 * std::mem::size_of::<f64>())?;
        let d_support = rt.alloc_zeros(b * p * 2 * std::mem::size_of::<f64>())?;
        let d_last_slip = rt.alloc_zeros(b * p * 2 * 2 * std::mem::size_of::<f64>())?;
        let d_last_yaw_torque = rt.alloc_zeros(b * (c - 1) * std::mem::size_of::<f64>())?;
        let d_last_yaw_cap = rt.alloc_slice(&vec![hw.yaw_torque_limit; b * (c - 1)])?;
        let d_plate_ext = rt.alloc_zeros(b * p * 6 * std::mem::size_of::<f64>())?;
        let d_ratchet_play = rt.alloc_zeros(b * p * 2 * std::mem::size_of::<f64>())?;
        let d_soil_sinkage = rt.alloc_zeros(b * p * 2 * std::mem::size_of::<f64>())?;
        let d_plate_k_contact = rt.alloc_zeros(b * p * 21 * std::mem::size_of::<f64>())?;
        let d_last_wall_force = rt.alloc_zeros(b * p * std::mem::size_of::<f64>())?;
        let d_last_strip_wall_force = rt.alloc_zeros(b * s * std::mem::size_of::<f64>())?;
        let d_last_strip_min_z = rt.alloc_slice(&vec![0.10_f64; b * s])?;
        let strip_buf_len = e.saturating_sub(2).max(1) * 78 * b * s;
        let d_strip_buf = rt.alloc_zeros(strip_buf_len * std::mem::size_of::<f64>())?;
        let d_failed = rt.alloc_zeros(std::mem::size_of::<u32>())?;

        let d_wheel_mu = rt.alloc_slice(&vec![hw.wheel_mu; b])?;
        let d_mass_scale = rt.alloc_slice(&vec![1.0_f64; b])?;
        let d_yaw_kp = rt.alloc_slice(&vec![hw.yaw_kp; b])?;
        let d_yaw_kd = rt.alloc_slice(&vec![hw.yaw_kd; b])?;
        let d_yaw_torque_limit = rt.alloc_slice(&vec![hw.yaw_torque_limit; b])?;
        let d_yaw_speed_limit = rt.alloc_slice(&vec![hw.yaw_speed_limit; b])?;
        let d_servo_torque_limit = rt.alloc_slice(&vec![hw.servo_torque_limit; b])?;
        let d_servo_speed_limit = rt.alloc_slice(&vec![hw.servo_speed_limit; b])?;

        let mut strip_nodes_flat = Vec::with_capacity(s * (e + 1));
        for row in &topo.strip_nodes {
            strip_nodes_flat.extend_from_slice(row);
        }
        let d_strip_nodes = rt.alloc_slice(&strip_nodes_flat)?;
        let d_lengths = rt.alloc_slice(&topo.lengths)?;

        let mut tf_flat = Vec::with_capacity(topo.transforms.len() * 7);
        for tf in &topo.transforms {
            tf_flat.extend_from_slice(tf);
        }
        let d_transforms = rt.alloc_slice(&tf_flat)?;

        let mut rl_flat = Vec::with_capacity(topo.rest_local.len() * 12);
        for rl in &topo.rest_local {
            rl_flat.extend_from_slice(rl);
        }
        let d_rest_local = rt.alloc_slice(&rl_flat)?;

        let mut k_flat = Vec::with_capacity(topo.k_pack.len() * 16);
        let mut m_flat = Vec::with_capacity(topo.m_pack.len() * 16);
        let mut a_flat = Vec::with_capacity(topo.a_pack.len() * 16);
        for idx in 0..topo.k_pack.len() {
            k_flat.extend_from_slice(&topo.k_pack[idx]);
            m_flat.extend_from_slice(&topo.m_pack[idx]);
            a_flat.extend_from_slice(&topo.a_pack[idx]);
        }
        let d_k_pack = rt.alloc_slice(&k_flat)?;
        let d_m_pack = rt.alloc_slice(&m_flat)?;
        let d_a_pack = rt.alloc_slice(&a_flat)?;

        let mut mounts_flat = Vec::with_capacity(p * 2 * 3);
        for mp in &topo.mounts {
            mounts_flat.extend_from_slice(&mp[0]);
            mounts_flat.extend_from_slice(&mp[1]);
        }
        let d_mounts = rt.alloc_slice(&mounts_flat)?;

        let mut anchors_flat = Vec::with_capacity(12);
        let mut guides_flat = Vec::with_capacity(12);
        for i in 0..4 {
            anchors_flat.extend_from_slice(&topo.anchors[i]);
            guides_flat.extend_from_slice(&topo.guides[i]);
        }
        let d_anchors = rt.alloc_slice(&anchors_flat)?;
        let d_guides = rt.alloc_slice(&guides_flat)?;
        let d_conn_arm = rt.alloc_slice(&topo.connector_arm)?;
        let mut plate_inertia_flat = Vec::with_capacity(p * 3);
        for row in &topo.plate_inertias {
            plate_inertia_flat.extend_from_slice(row);
        }
        let d_plate_inertia = rt.alloc_slice(&plate_inertia_flat)?;
        let d_has_wheel = rt.alloc_slice(&topo.has_wheel)?;
        let d_strip_arc_lengths = rt.alloc_slice(&topo.strip_arc_lengths)?;
        let mut plate_com_flat = Vec::with_capacity(p * 3);
        for row in &topo.plate_com_offsets {
            plate_com_flat.extend_from_slice(row);
        }
        let d_plate_com_offsets = rt.alloc_slice(&plate_com_flat)?;

        let env_t_1 = [
            hw.wheel_rolling,
            hw.ground_hc_k,
            hw.ground_soil_unload_ratio,
            hw.ground_rut_lat_k,
            hw.wheel_mu_lat_ratio,
        ];
        let mut env_t_flat = Vec::with_capacity(b * 5);
        for _ in 0..b {
            env_t_flat.extend_from_slice(&env_t_1);
        }
        let d_env_terrain = rt.alloc_slice(&env_t_flat)?;

        let wall_1 = [0.0, 1e6, 1e6, -1e6, 0.0];
        let mut wall_flat = Vec::with_capacity(b * 5);
        for _ in 0..b {
            wall_flat.extend_from_slice(&wall_1);
        }
        let d_wall_cfg = rt.alloc_slice(&wall_flat)?;

        let dyn_1 = [
            hw.ratchet_backlash,
            hw.wheel_static_mu_ratio,
            hw.wheel_patch_radius,
            hw.tendon_capstan_mu_theta,
            hw.slack_m,
            hw.yaw_static_friction,
            hw.servo_deadband,
            hw.wheel_clutch_drag_nm,
        ];
        let mut dyn_flat = Vec::with_capacity(b * 8);
        for _ in 0..b {
            dyn_flat.extend_from_slice(&dyn_1);
        }
        let d_env_dynamics = rt.alloc_slice(&dyn_flat)?;

        let mut pm_flat = Vec::with_capacity(b * p);
        for _ in 0..b {
            pm_flat.extend_from_slice(&hw.plate_masses);
        }
        let d_plate_masses = rt.alloc_slice(&pm_flat)?;
        let d_rayleigh_beta = rt.alloc_slice(&vec![hw.rayleigh_beta; b])?;
        let d_ground_geom = rt.alloc_zeros(b * 5 * std::mem::size_of::<f64>())?;

        let mut pipe_flat = Vec::with_capacity(b * 12);
        for _ in 0..b {
            pipe_flat.extend_from_slice(&OFF_PIPE_CFG);
        }
        let d_pipe_cfg = rt.alloc_slice(&pipe_flat)?;
        let d_plate_terrain = rt.alloc_zeros(b * p * 9 * std::mem::size_of::<f64>())?;
        let d_use_plate_terrain = rt.alloc_zeros(b)?;
        let d_obs_field = rt.alloc_zeros(b * 16 * std::mem::size_of::<f64>())?;

        Ok(Self {
            rt,
            topo,
            batch: b,
            ground_contact,
            gravity_z,
            weight_n,
            beam_mass_kg: beam_mass_sum,
            _module: module,
            fn_ext,
            fn_seg_e16,
            fn_seg_e8,
            fn_seg_e0,
            cap_stream,
            cached_graph: None,
            d_x,
            d_v,
            d_servo,
            d_target,
            d_yaw_tgt,
            d_spin,
            d_angle,
            d_memory,
            d_tension,
            d_support,
            d_last_slip,
            d_last_yaw_torque,
            d_last_yaw_cap,
            d_plate_ext,
            d_ratchet_play,
            d_soil_sinkage,
            d_plate_k_contact,
            d_last_wall_force,
            d_last_strip_wall_force,
            d_last_strip_min_z,
            d_strip_buf,
            d_failed,
            d_rest_x,
            d_wheel_mu,
            d_mass_scale,
            d_yaw_kp,
            d_yaw_kd,
            d_yaw_torque_limit,
            d_yaw_speed_limit,
            d_servo_torque_limit,
            d_servo_speed_limit,
            d_strip_nodes,
            d_lengths,
            d_transforms,
            d_rest_local,
            d_k_pack,
            d_m_pack,
            d_a_pack,
            d_mounts,
            d_anchors,
            d_guides,
            d_conn_arm,
            d_plate_inertia,
            d_has_wheel,
            d_strip_arc_lengths,
            d_plate_com_offsets,
            d_env_terrain,
            d_wall_cfg,
            d_env_dynamics,
            d_plate_masses,
            d_rayleigh_beta,
            d_ground_geom,
            d_pipe_cfg,
            d_plate_terrain,
            d_use_plate_terrain,
            d_obs_field,
        })
    }

    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
    }

    pub fn set_gravity_z(&mut self, gz: f64) {
        self.gravity_z = gz;
    }

    pub fn set_ground_contact(&mut self, gc: bool) {
        self.ground_contact = gc;
    }

    /// Reset all dynamic state back to `rest_x` and zero velocities/tendons/contact history.
    pub fn reset_zero_state(&mut self, stream: *mut c_void) -> Result<(), String> {
        unsafe {
            self.d_x.copy_from_device_async(&self.d_rest_x, self.d_rest_x.size_bytes(), stream)?;
            self.d_v.zero_async(stream)?;
            self.d_yaw_tgt.zero_async(stream)?;
            self.d_spin.zero_async(stream)?;
            self.d_angle.zero_async(stream)?;
            self.d_memory.zero_async(stream)?;
            self.d_tension.zero_async(stream)?;
            self.d_support.zero_async(stream)?;
            self.d_last_slip.zero_async(stream)?;
            self.d_last_yaw_torque.zero_async(stream)?;
            self.d_plate_ext.zero_async(stream)?;
            self.d_ratchet_play.zero_async(stream)?;
            self.d_soil_sinkage.zero_async(stream)?;
            self.d_plate_k_contact.zero_async(stream)?;
            self.d_last_wall_force.zero_async(stream)?;
            self.d_last_strip_wall_force.zero_async(stream)?;
            self.d_failed.zero_async(stream)?;
        }
        let n_cap = self.batch * (V2_NUM_SEGMENTS - 1);
        let cap_vals = vec![self.topo.hw.yaw_torque_limit; n_cap];
        unsafe {
            self.d_last_yaw_cap.copy_from_host_async(&cap_vals, stream)?;
        }
        let n_minz = self.batch * V2_NUM_STRIPS;
        let minz_vals = vec![0.10_f64; n_minz];
        let neutral_vals = vec![self.topo.hw.servo_neutral_deg.to_radians(); self.batch * V2_NUM_PLATES];
        unsafe {
            self.d_servo.copy_from_host_async(&neutral_vals, stream)?;
            self.d_target.copy_from_host_async(&neutral_vals, stream)?;
            self.d_last_strip_min_z.copy_from_host_async(&minz_vals, stream)?;
            self.rt.synchronize_stream(stream)?;
        }
        Ok(())
    }

    /// Clear velocities, wheel spins, contact play/memory after pre-settle.
    /// Synchronizes and checks `d_failed` FIRST so a pre-settle numerical failure is NEVER erased.
    pub fn clear_post_presettle_state(&self, stream: *mut c_void) -> Result<(), String> {
        unsafe {
            self.rt.synchronize_stream(stream)?;
        }
        if self.is_failed()? {
            return Err("clear_post_presettle_state: pre-settle solver reported failure; aborting without clearing failure flag".into());
        }
        unsafe {
            self.d_v.zero_async(stream)?;
            self.d_spin.zero_async(stream)?;
            self.d_angle.zero_async(stream)?;
            self.d_memory.zero_async(stream)?;
            self.d_ratchet_play.zero_async(stream)?;
            self.d_soil_sinkage.zero_async(stream)?;
        }
        Ok(())
    }

    /// Fill `servo` and `target` buffers uniformly with `rad` (used before 90 deg pre-settle).
    pub fn fill_servo_and_target(&self, rad: f64, stream: *mut c_void) -> Result<(), String> {
        let vals = vec![rad; self.batch * V2_NUM_PLATES];
        unsafe {
            self.d_servo.copy_from_host_async(&vals, stream)?;
            self.d_target.copy_from_host_async(&vals, stream)?;
            self.rt.synchronize_stream(stream)?;
        }
        Ok(())
    }

    /// Upload 12 servo target angles and 5 yaw target angles.
    /// When `batch > 1` and a single-env slice (`len == 12` / `len == 5`) is passed, tiles it across
    /// all environments safely (synchronizes `stream` before synchronous host upload so temporary
    /// tiled memory never aliases an in-flight async copy).
    pub unsafe fn upload_targets_async(
        &self,
        target_12: &[f64],
        yaw_5: &[f64],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let need_sync_tile = (target_12.len() == V2_NUM_PLATES && self.batch > 1)
            || (yaw_5.len() == V2_NUM_SEGMENTS - 1 && self.batch > 1);
        if need_sync_tile {
            self.rt.synchronize_stream(stream)?;
        }
        if target_12.len() == V2_NUM_PLATES && self.batch == 1 {
            self.d_target.copy_from_host_async(target_12, stream)?;
        } else if target_12.len() == V2_NUM_PLATES && self.batch > 1 {
            let mut tiled = Vec::with_capacity(self.batch * V2_NUM_PLATES);
            for _ in 0..self.batch {
                tiled.extend_from_slice(target_12);
            }
            self.d_target.copy_from_host(&tiled)?;
        } else if target_12.len() == self.batch * V2_NUM_PLATES {
            self.d_target.copy_from_host_async(target_12, stream)?;
        } else {
            return Err(format!(
                "upload_targets_async: invalid target_12 length {} (expected {} or {})",
                target_12.len(),
                V2_NUM_PLATES,
                self.batch * V2_NUM_PLATES
            ));
        }
        if yaw_5.len() == V2_NUM_SEGMENTS - 1 && self.batch == 1 {
            self.d_yaw_tgt.copy_from_host_async(yaw_5, stream)?;
        } else if yaw_5.len() == V2_NUM_SEGMENTS - 1 && self.batch > 1 {
            let mut tiled = Vec::with_capacity(self.batch * (V2_NUM_SEGMENTS - 1));
            for _ in 0..self.batch {
                tiled.extend_from_slice(yaw_5);
            }
            self.d_yaw_tgt.copy_from_host(&tiled)?;
        } else if yaw_5.len() == self.batch * (V2_NUM_SEGMENTS - 1) {
            self.d_yaw_tgt.copy_from_host_async(yaw_5, stream)?;
        } else {
            return Err(format!(
                "upload_targets_async: invalid yaw_5 length {} (expected {} or {})",
                yaw_5.len(),
                V2_NUM_SEGMENTS - 1,
                self.batch * (V2_NUM_SEGMENTS - 1)
            ));
        }
        Ok(())
    }

    /// Enqueue one fused physics step (`external_kernel_v3` + `segment_solve_kernel_v3_*`) onto `stream`.
    unsafe fn launch_one_step(&self, stream: *mut c_void) -> Result<(), String> {
        let hw = &self.topo.hw;
        let mut b_i = self.batch as i32;
        let mut cnt_i = V2_NUM_SEGMENTS as i32;
        let mut s_i = V2_NUM_STRIPS as i32;
        let mut e_i = V2_ELEMENTS_PER_STRIP as i32;
        let mut d_i = V2_TOTAL_NODES as i32;
        let mut h_f = hw.dt;
        let mut gc_i: i32 = if self.ground_contact { 1 } else { 0 };
        let mut stop_gap = hw.stop_gap;
        let mut crank_i: i32 = if hw.crank_mode { 1 } else { 0 };
        let mut horn_r = hw.horn_r;
        let mut guide_d = hw.guide_d;
        let mut slack_m = hw.slack_m;
        let mut k_ten = hw.k_ten;
        let mut c_ten = hw.c_ten;

        let mut px = self.d_x.device_ptr();
        let mut pv = self.d_v.device_ptr();
        let mut pservo = self.d_servo.device_ptr();
        let mut ptarget = self.d_target.device_ptr();
        let mut pyaw_tgt = self.d_yaw_tgt.device_ptr();
        let mut pspin = self.d_spin.device_ptr();
        let mut pangle = self.d_angle.device_ptr();
        let mut pmemory = self.d_memory.device_ptr();
        let mut ptension = self.d_tension.device_ptr();
        let mut psupport = self.d_support.device_ptr();
        let mut plast_slip = self.d_last_slip.device_ptr();
        let mut plast_yt = self.d_last_yaw_torque.device_ptr();
        let mut plast_yc = self.d_last_yaw_cap.device_ptr();
        let mut pplate_ext = self.d_plate_ext.device_ptr();

        let mut pwheel_mu = self.d_wheel_mu.device_ptr();
        let mut pyaw_kp = self.d_yaw_kp.device_ptr();
        let mut pyaw_kd = self.d_yaw_kd.device_ptr();
        let mut pyaw_tlim = self.d_yaw_torque_limit.device_ptr();
        let mut pyaw_slim = self.d_yaw_speed_limit.device_ptr();
        let mut psv_tlim = self.d_servo_torque_limit.device_ptr();
        let mut psv_slim = self.d_servo_speed_limit.device_ptr();

        let mut pmounts = self.d_mounts.device_ptr();
        let mut panchors = self.d_anchors.device_ptr();
        let mut pguides = self.d_guides.device_ptr();
        let mut pconn_arm = self.d_conn_arm.device_ptr();

        let mut cm_id: i32 = hw.contact_model_id;
        let mut imp_i: i32 = if hw.implicit_contact { 1 } else { 0 };
        let mut g_kn = hw.ground_kn;
        let mut g_cn = hw.ground_cn;
        let mut g_hck = hw.ground_hc_k;
        let mut g_hca = hw.ground_hc_alpha;
        let mut g_se = hw.ground_soil_exp;
        let mut g_sur = hw.ground_soil_unload_ratio;
        let mut g_rrm = hw.ground_rut_relax_m;
        let mut g_rlk = hw.ground_rut_lat_k;
        let mut w_mlr = hw.wheel_mu_lat_ratio;
        let mut w_roll = hw.wheel_rolling;
        let mut w_pr = hw.wheel_patch_radius;
        let mut w_pm = hw.wheel_pivot_mu;
        let mut r_bl = hw.ratchet_backlash;

        let mut prplay = self.d_ratchet_play.device_ptr();
        let mut psink = self.d_soil_sinkage.device_ptr();
        let mut pkcon = self.d_plate_k_contact.device_ptr();
        let mut penvt = self.d_env_terrain.device_ptr();
        let mut pwall = self.d_wall_cfg.device_ptr();
        let mut plwf = self.d_last_wall_force.device_ptr();
        let mut penvd = self.d_env_dynamics.device_ptr();
        let mut pgg = self.d_ground_geom.device_ptr();
        let mut ppipe = self.d_pipe_cfg.device_ptr();
        let mut w_mass = hw.wheel_mass_kg;
        let mut pplt = self.d_plate_terrain.device_ptr();
        let mut pupt = self.d_use_plate_terrain.device_ptr();
        let mut pobs = self.d_obs_field.device_ptr();
        let mut trb = hw.tendon_rest_base;
        let mut wrad = hw.wheel_radius;
        let mut sv_min_rad = hw.servo_min_deg.to_radians();
        let mut sv_max_rad = hw.servo_max_deg.to_radians();
        let mut yw_hard_rad = hw.yaw_hard_limit_deg.to_radians();
        let mut caster_rad = self.topo.manifest.front_caster_radius_m;
        let mut p_hw = self.d_has_wheel.device_ptr();
        let mut sv_neu_rad = hw.servo_neutral_deg.to_radians();

        let mut ext_args: [*mut c_void; 73] = [
            (&mut b_i as *mut i32).cast(),
            (&mut cnt_i as *mut i32).cast(),
            (&mut d_i as *mut i32).cast(),
            (&mut h_f as *mut f64).cast(),
            (&mut gc_i as *mut i32).cast(),
            (&mut stop_gap as *mut f64).cast(),
            (&mut crank_i as *mut i32).cast(),
            (&mut horn_r as *mut f64).cast(),
            (&mut guide_d as *mut f64).cast(),
            (&mut slack_m as *mut f64).cast(),
            (&mut k_ten as *mut f64).cast(),
            (&mut c_ten as *mut f64).cast(),
            (&mut px as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pservo as *mut u64).cast(),
            (&mut ptarget as *mut u64).cast(),
            (&mut pyaw_tgt as *mut u64).cast(),
            (&mut pspin as *mut u64).cast(),
            (&mut pangle as *mut u64).cast(),
            (&mut pmemory as *mut u64).cast(),
            (&mut ptension as *mut u64).cast(),
            (&mut psupport as *mut u64).cast(),
            (&mut plast_slip as *mut u64).cast(),
            (&mut plast_yt as *mut u64).cast(),
            (&mut plast_yc as *mut u64).cast(),
            (&mut pplate_ext as *mut u64).cast(),
            (&mut pwheel_mu as *mut u64).cast(),
            (&mut pyaw_kp as *mut u64).cast(),
            (&mut pyaw_kd as *mut u64).cast(),
            (&mut pyaw_tlim as *mut u64).cast(),
            (&mut pyaw_slim as *mut u64).cast(),
            (&mut psv_tlim as *mut u64).cast(),
            (&mut psv_slim as *mut u64).cast(),
            (&mut pmounts as *mut u64).cast(),
            (&mut panchors as *mut u64).cast(),
            (&mut pguides as *mut u64).cast(),
            (&mut pconn_arm as *mut u64).cast(),
            (&mut cm_id as *mut i32).cast(),
            (&mut imp_i as *mut i32).cast(),
            (&mut g_kn as *mut f64).cast(),
            (&mut g_cn as *mut f64).cast(),
            (&mut g_hck as *mut f64).cast(),
            (&mut g_hca as *mut f64).cast(),
            (&mut g_se as *mut f64).cast(),
            (&mut g_sur as *mut f64).cast(),
            (&mut g_rrm as *mut f64).cast(),
            (&mut g_rlk as *mut f64).cast(),
            (&mut w_mlr as *mut f64).cast(),
            (&mut w_roll as *mut f64).cast(),
            (&mut w_pr as *mut f64).cast(),
            (&mut w_pm as *mut f64).cast(),
            (&mut r_bl as *mut f64).cast(),
            (&mut prplay as *mut u64).cast(),
            (&mut psink as *mut u64).cast(),
            (&mut pkcon as *mut u64).cast(),
            (&mut penvt as *mut u64).cast(),
            (&mut pwall as *mut u64).cast(),
            (&mut plwf as *mut u64).cast(),
            (&mut penvd as *mut u64).cast(),
            (&mut pgg as *mut u64).cast(),
            (&mut ppipe as *mut u64).cast(),
            (&mut w_mass as *mut f64).cast(),
            (&mut pplt as *mut u64).cast(),
            (&mut pupt as *mut u64).cast(),
            (&mut pobs as *mut u64).cast(),
            (&mut trb as *mut f64).cast(),
            (&mut wrad as *mut f64).cast(),
            (&mut sv_min_rad as *mut f64).cast(),
            (&mut sv_max_rad as *mut f64).cast(),
            (&mut yw_hard_rad as *mut f64).cast(),
            (&mut caster_rad as *mut f64).cast(),
            (&mut p_hw as *mut u64).cast(),
            (&mut sv_neu_rad as *mut f64).cast(),
        ];

        const ENVS_PER_EXT_BLK: u32 = 8;
        const SEG_THREADS: u32 = 64;
        let p_u32 = V2_NUM_PLATES as u32;
        let ext_blocks = (self.batch as u32).div_ceil(ENVS_PER_EXT_BLK);
        let seg_blocks = ((self.batch * V2_NUM_STRIPS) as u32).div_ceil(SEG_THREADS);

        self.rt.launch_kernel(
            self.fn_ext,
            [ext_blocks, 1, 1],
            [p_u32, ENVS_PER_EXT_BLK, 1],
            0,
            stream,
            &mut ext_args,
        )?;

        let mut pms = self.d_mass_scale.device_ptr();
        let mut psn = self.d_strip_nodes.device_ptr();
        let mut plen = self.d_lengths.device_ptr();
        let mut ptf = self.d_transforms.device_ptr();
        let mut prl = self.d_rest_local.device_ptr();
        let mut pk = self.d_k_pack.device_ptr();
        let mut pm = self.d_m_pack.device_ptr();
        let mut pa = self.d_a_pack.device_ptr();
        let mut ppi = self.d_plate_inertia.device_ptr();
        let mut psbuf = self.d_strip_buf.device_ptr();
        let mut pfail = self.d_failed.device_ptr();
        let mut r_alpha = hw.rayleigh_alpha;
        let mut ppm = self.d_plate_masses.device_ptr();
        let mut prb = self.d_rayleigh_beta.device_ptr();
        let mut snc_i: i32 = if hw.strip_node_contact { 1 } else { 0 };
        let mut plswf = self.d_last_strip_wall_force.device_ptr();
        let mut plsmz = self.d_last_strip_min_z.device_ptr();
        let mut gz_f = self.gravity_z;
        let mut per_plate_inertia: i32 = 1;
        let mut p_arc = self.d_strip_arc_lengths.device_ptr();
        let mut p_com = self.d_plate_com_offsets.device_ptr();

        let mut seg_args: [*mut c_void; 36] = [
            (&mut b_i as *mut i32).cast(),
            (&mut cnt_i as *mut i32).cast(),
            (&mut s_i as *mut i32).cast(),
            (&mut e_i as *mut i32).cast(),
            (&mut d_i as *mut i32).cast(),
            (&mut h_f as *mut f64).cast(),
            (&mut imp_i as *mut i32).cast(),
            (&mut px as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pplate_ext as *mut u64).cast(),
            (&mut pkcon as *mut u64).cast(),
            (&mut pms as *mut u64).cast(),
            (&mut psn as *mut u64).cast(),
            (&mut plen as *mut u64).cast(),
            (&mut ptf as *mut u64).cast(),
            (&mut prl as *mut u64).cast(),
            (&mut pk as *mut u64).cast(),
            (&mut pm as *mut u64).cast(),
            (&mut pa as *mut u64).cast(),
            (&mut ppi as *mut u64).cast(),
            (&mut psbuf as *mut u64).cast(),
            (&mut pfail as *mut u64).cast(),
            (&mut r_alpha as *mut f64).cast(),
            (&mut ppm as *mut u64).cast(),
            (&mut prb as *mut u64).cast(),
            (&mut gc_i as *mut i32).cast(),
            (&mut snc_i as *mut i32).cast(),
            (&mut pgg as *mut u64).cast(),
            (&mut ppipe as *mut u64).cast(),
            (&mut plswf as *mut u64).cast(),
            (&mut plsmz as *mut u64).cast(),
            (&mut gz_f as *mut f64).cast(),
            (&mut pobs as *mut u64).cast(),
            (&mut per_plate_inertia as *mut i32).cast(),
            (&mut p_arc as *mut u64).cast(),
            (&mut p_com as *mut u64).cast(),
        ];

        let seg_fn = match V2_ELEMENTS_PER_STRIP {
            16 => self.fn_seg_e16,
            8 => self.fn_seg_e8,
            _ => self.fn_seg_e0,
        };
        self.rt.launch_kernel(
            seg_fn,
            [seg_blocks, 1, 1],
            [SEG_THREADS, 1, 1],
            0,
            stream,
            &mut seg_args,
        )?;
        Ok(())
    }

    /// Execute `steps` substeps directly on `stream` without CUDA Graph capture (e.g., pre-settle).
    pub unsafe fn step_uncaptured_on_stream(&self, steps: usize, stream: *mut c_void) -> Result<(), String> {
        for _ in 0..steps {
            self.launch_one_step(stream)?;
        }
        Ok(())
    }

    /// Execute `steps` substeps via lazily captured CUDA Graph on `stream`.
    pub unsafe fn step_captured_on_stream(&mut self, steps: usize, stream: *mut c_void) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let key = GraphCacheKey {
            steps,
            gravity_z_bits: self.gravity_z.to_bits(),
            ground_contact: self.ground_contact,
        };
        let needs_recapture = match &self.cached_graph {
            Some((k, _)) => *k != key,
            None => true,
        };
        if needs_recapture {
            let graph = self.rt.capture_graph(&self.cap_stream, || {
                for _ in 0..steps {
                    self.launch_one_step(self.cap_stream.raw())?;
                }
                Ok(())
            })?;
            self.cached_graph = Some((key, graph));
        }
        let (_, exec) = self.cached_graph.as_ref().unwrap();
        self.rt.launch_graph(exec, stream)
    }

    /// Synchronize `stream` and download env 0's 12 plate poses, 12 plate vels, and 12 servo angles (~1.3 KB).
    pub fn download_env0_plates_and_servo(
        &self,
        stream: *mut c_void,
    ) -> Result<([[f64; 7]; 12], [[f64; 6]; 12], [f64; 12]), String> {
        unsafe {
            self.rt.synchronize_stream(stream)?;
        }
        let mut plate_x_flat = [0.0_f64; 12 * 7];
        let mut plate_v_flat = [0.0_f64; 12 * 6];
        let mut servo = [0.0_f64; 12];
        // Note: cuMemcpyDtoH_v2 copies prefix starting at base pointer of env 0.
        self.d_x.copy_to_host(&mut plate_x_flat)?;
        self.d_v.copy_to_host(&mut plate_v_flat)?;
        self.d_servo.copy_to_host(&mut servo)?;
        let mut px = [[0.0_f64; 7]; 12];
        let mut pv = [[0.0_f64; 6]; 12];
        for i in 0..12 {
            px[i].copy_from_slice(&plate_x_flat[i * 7..(i + 1) * 7]);
            pv[i].copy_from_slice(&plate_v_flat[i * 6..(i + 1) * 6]);
        }
        Ok((px, pv, servo))
    }

    /// Download a prefix slice of `[B * D * 7]` node poses synchronously (e.g., first 12 plates).
    pub fn d_x_prefix_read(&self, dst: &mut [f64]) -> Result<(), String> {
        self.d_x.copy_to_host(dst)
    }

    /// Download `[B * (count - 1)]` yaw target angles synchronously.
    pub fn download_yaw_tgt(&self, dst: &mut [f64]) -> Result<(), String> {
        self.d_yaw_tgt.copy_to_host(dst)
    }

    /// Download all `[B * D * 7]` node poses synchronously.
    pub fn download_full_x(&self) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0_f64; self.batch * V2_TOTAL_NODES * 7];
        self.d_x.copy_to_host(&mut out)?;
        Ok(out)
    }

    /// Upload all `[B * D * 7]` node poses synchronously.
    pub fn upload_full_x(&self, data: &[f64]) -> Result<(), String> {
        self.d_x.copy_from_host(data)
    }

    /// Download all `[B * D * 6]` node velocities synchronously.
    pub fn download_full_v(&self) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0_f64; self.batch * V2_TOTAL_NODES * 6];
        self.d_v.copy_to_host(&mut out)?;
        Ok(out)
    }

    /// Download all `[B * 6 * 4]` tendon tensions synchronously.
    pub fn download_tension(&self) -> Result<Vec<f64>, String> {
        let mut out = vec![0.0_f64; self.batch * V2_NUM_SEGMENTS * 4];
        self.d_tension.copy_to_host(&mut out)?;
        Ok(out)
    }

    /// Download failed flag (`true` if solver blew up). Uses aligned `u32` matching CUDA `atomicExch`.
    pub fn is_failed(&self) -> Result<bool, String> {
        let mut flag = [0u32; 1];
        self.d_failed.copy_to_host(&mut flag)?;
        Ok(flag[0] != 0)
    }

    /// Compute live per-environment robot weights `(plate_masses * mass_scale + beam_mass_kg) * |gravity_z|`.
    pub fn live_weight_n_all(&self) -> Result<Vec<f64>, String> {
        let mut pm = vec![0.0_f64; self.batch * V2_NUM_PLATES];
        let mut ms = vec![0.0_f64; self.batch];
        self.d_plate_masses.copy_to_host(&mut pm)?;
        self.d_mass_scale.copy_to_host(&mut ms)?;
        let g_abs = self.gravity_z.abs();
        let mut out = Vec::with_capacity(self.batch);
        for b in 0..self.batch {
            let psum: f64 = pm[b * V2_NUM_PLATES..(b + 1) * V2_NUM_PLATES].iter().sum();
            out.push((psum * ms[b] + self.beam_mass_kg) * g_abs);
        }
        Ok(out)
    }

    /// Compute live env-0 robot weight `|gravity_z| * (sum(plate_masses * mass_scale) + beam_mass_kg)`.
    pub fn live_weight_n(&self) -> Result<f64, String> {
        let mut pm = [0.0_f64; V2_NUM_PLATES];
        let mut ms = [0.0_f64; 1];
        self.d_plate_masses.copy_to_host(&mut pm)?;
        self.d_mass_scale.copy_to_host(&mut ms)?;
        let psum: f64 = pm.iter().sum();
        Ok((psum * ms[0] + self.beam_mass_kg) * self.gravity_z.abs())
    }

    /// Update per-env mass scale buffer `[B]` (used by live-weight CoT tests and DR).
    pub fn set_mass_scale(&self, scales: &[f64]) -> Result<(), String> {
        if scales.len() == 1 && self.batch > 1 {
            self.d_mass_scale.copy_from_host(&vec![scales[0]; self.batch])
        } else if scales.len() == self.batch {
            self.d_mass_scale.copy_from_host(scales)
        } else {
            Err(format!(
                "set_mass_scale: invalid length {} (expected 1 or {})",
                scales.len(),
                self.batch
            ))
        }
    }

    /// Test/diagnostic helper to set the aligned `u32` failure flag directly on GPU.
    #[cfg(test)]
    fn force_failed_flag_for_test(&self, val: u32) -> Result<(), String> {
        self.d_failed.copy_from_host(&[val])
    }

    // Device pointer accessors for GPU coupling kernels & FFI
    #[inline] pub fn x_ptr(&self) -> u64 { self.d_x.device_ptr() }
    #[inline] pub fn v_ptr(&self) -> u64 { self.d_v.device_ptr() }
    #[inline] pub fn servo_ptr(&self) -> u64 { self.d_servo.device_ptr() }
    #[inline] pub fn target_ptr(&self) -> u64 { self.d_target.device_ptr() }
    #[inline] pub fn yaw_tgt_ptr(&self) -> u64 { self.d_yaw_tgt.device_ptr() }
    #[inline] pub fn tension_ptr(&self) -> u64 { self.d_tension.device_ptr() }
    #[inline] pub fn last_yaw_torque_ptr(&self) -> u64 { self.d_last_yaw_torque.device_ptr() }
    #[inline] pub fn plate_masses_ptr(&self) -> u64 { self.d_plate_masses.device_ptr() }
    #[inline] pub fn mass_scale_ptr(&self) -> u64 { self.d_mass_scale.device_ptr() }
    /// Scale uploaded per-plate CoM offsets `[P, 3]` (used by `overhang_gravity_scale`).
    pub fn set_plate_com_offsets_scale(&self, scale: f64) -> Result<(), String> {
        let mut flat = Vec::with_capacity(V2_NUM_PLATES * 3);
        for row in &self.topo.plate_com_offsets {
            flat.push(row[0] * scale);
            flat.push(row[1] * scale);
            flat.push(row[2] * scale);
        }
        self.d_plate_com_offsets.copy_from_host(&flat)
    }

    #[inline] pub fn plate_inertia_ptr(&self) -> u64 { self.d_plate_inertia.device_ptr() }
    #[inline] pub fn plate_com_offsets_ptr(&self) -> u64 { self.d_plate_com_offsets.device_ptr() }
    #[inline] pub fn has_wheel_ptr(&self) -> u64 { self.d_has_wheel.device_ptr() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_fused_gpu_core_v2_weight_and_20step_smoke() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(_) => return,
        };
        let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let assets_dir = manifest_root
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("assets")
            .join("cad")
            .join("meshes")
            .join("integrated_head_v2");
        let topo = SerpWormV2Topology::load_or_default(Some(&assets_dir), 0.0005)
            .expect("load PA12 v2 topology");

        let mut core = RustFusedGpuCore::new(Arc::clone(&rt), topo, 1, false)
            .expect("init RustFusedGpuCore");
        assert!(
            (core.weight_n - 36.76163096695673).abs() < 1e-6,
            "weight_n mismatch: {}",
            core.weight_n
        );

        let stream = rt.create_stream().expect("stream");
        let mut target = [90.0_f64.to_radians(); 12];
        for s in 0..6 {
            let v = (90.0 + 30.0 * (s as f64 * 0.5).sin()).to_radians();
            target[2 * s] = v;
            target[2 * s + 1] = v;
        }
        let yaw = [0.15_f64, -0.1, 0.05, 0.1, -0.15];
        unsafe {
            core.upload_targets_async(&target, &yaw, stream.raw()).unwrap();
            core.step_captured_on_stream(20, stream.raw()).unwrap();
            rt.synchronize_stream(stream.raw()).unwrap();
        }
        assert!(!core.is_failed().unwrap());
        let x = core.download_full_x().unwrap();
        let v = core.download_full_v().unwrap();
        assert!(x.iter().all(|f| f.is_finite()));
        assert!(v.iter().all(|f| f.is_finite()));
    }

    #[test]
    fn test_fused_gpu_core_presettle_failure_and_batch_broadcast_live_weight() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(_) => return,
        };
        let topo = SerpWormV2Topology::load_or_default(None, 0.0005)
            .expect("load PA12 v2 topology");
        let core = RustFusedGpuCore::new(Arc::clone(&rt), topo.clone(), 3, false)
            .expect("init batched RustFusedGpuCore");
        let stream = rt.create_stream().expect("stream");

        // Pre-settle failure flag MUST be preserved (never silently erased)
        core.force_failed_flag_for_test(1).expect("set failed flag");
        assert!(core.is_failed().expect("read failed"));
        assert!(core.clear_post_presettle_state(stream.raw()).is_err());
        assert!(core.is_failed().expect("failed flag must stay set after abort"));

        // Batch target broadcast for batch=3 with single-env [12] / [5] slices
        let tgt = [90.0_f64.to_radians(); V2_NUM_PLATES];
        let yw = [0.1_f64, -0.05, 0.0, 0.05, -0.1];
        unsafe {
            core.upload_targets_async(&tgt, &yw, stream.raw())
                .expect("broadcast targets across batch=3");
            rt.synchronize_stream(stream.raw()).expect("sync");
        }
        let mut read_tgt = vec![0.0_f64; 3 * V2_NUM_PLATES];
        core.d_target.copy_to_host(&mut read_tgt).expect("read tgt");
        for b in 0..3 {
            assert_eq!(&read_tgt[b * V2_NUM_PLATES..(b + 1) * V2_NUM_PLATES], &tgt);
        }

        // Live weight responds to mass_scale changes per env
        core.set_mass_scale(&[1.0, 1.5, 0.5]).expect("set mass_scale");
        let ws = core.live_weight_n_all().expect("live weights");
        let m_plates: f64 = topo.hw.plate_masses.iter().sum();
        for (b, &s) in [1.0_f64, 1.5, 0.5].iter().enumerate() {
            let expected = (m_plates * s + core.beam_mass_kg) * core.gravity_z.abs();
            assert!((ws[b] - expected).abs() < 1e-9, "env {b}: got {}, exp {expected}", ws[b]);
        }
        assert!((core.live_weight_n().expect("env0 weight") - ws[0]).abs() < 1e-12);
    }
}
