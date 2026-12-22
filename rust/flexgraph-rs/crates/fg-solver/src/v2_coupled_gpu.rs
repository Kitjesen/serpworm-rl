//! Native zero-Python GPU coupled engine for the 6-segment PA12 v2 robot across 5 terrains:
//! - Dry Sand (MLS-MPM Drucker-Prager)
//! - Cohesive Soil (MLS-MPM Drucker-Prager with Mohr-Coulomb cohesion)
//! - Soft Mud (MLS-MPM soft wet soil + viscous damping)
//! - Granular Gravel (DEM Hertz-Mindlin spatial hash)
//! - Elastic Turf Grass (Cosserat root-mat + cantilever blades)
//!
//! Coordinates `RustFusedGpuCore`, `v2_coupling.cu`, `Rust{Mpm,Dem,Grass}GpuEngine`,
//! and `serpworm_deploy_rs::V2PolicyController` on a single non-blocking CUDA stream.

use std::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fg_robots::{
    SerpWormV2Topology, V2_NUM_PLATES, V2_NUM_SEGMENTS, V2_NUM_STRIPS, V2_NUM_STRIP_CAPSULES,
    V2_NUM_WHEELS, V2_TOTAL_NODES,
};
use serde::{Deserialize, Serialize};
use serpworm_deploy_rs::{
    compute_actual_yaws_12, make_circle_path, make_figure8_path, make_scurve_path,
    make_straight_path, make_uturn_path, make_z_path, robot_pose_2d_12_ex, PathTracker,
    PathTrackerConfig,
};

use crate::fused_gpu_core::RustFusedGpuCore;
use crate::kernels::{
    build_dem_source, build_grass_source, build_mpm_source, build_v2_coupling_source,
    build_walled_bed_sdf,
};
use crate::nvrtc_driver::{
    CudaDeviceBuf, CudaFunction, CudaModule, CudaStream, NvrtcCudaRuntime,
};
use crate::terrain_gpu::{
    FgDemGpuStepParams, FgGrassGpuStepParams, FgMpmGpuStepParams, RustDemGpuEngine,
    RustGrassGpuEngine, RustMpmGpuEngine,
};
use crate::v2_policy_gpu::GpuV2PolicyRunner;
use crate::v2_renderer::{V2CudaRenderer, V2RenderConfig, V2RenderFrameInput};
use crate::v2_telemetry_gpu::TerrainTelemetryGpu;

/// Terrain family supported by [`RustV2CoupledEngine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum V2TerrainKind {
    Sand,
    Soil,
    Mud,
    Gravel,
    Grass,
}

impl V2TerrainKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sand => "sand",
            Self::Soil => "soil",
            Self::Mud => "mud",
            Self::Gravel => "gravel",
            Self::Grass => "grass",
        }
    }

    pub fn from_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sand" => Ok(Self::Sand),
            "soil" | "cohesive_soil" => Ok(Self::Soil),
            "mud" => Ok(Self::Mud),
            "gravel" => Ok(Self::Gravel),
            "grass" => Ok(Self::Grass),
            other => Err(format!(
                "unknown PA12 v2 terrain '{other}' (expected sand|soil|mud|gravel|grass)"
            )),
        }
    }
}

/// Controller source for [`RustV2CoupledEngine`].
#[derive(Clone, Debug)]
pub enum V2PolicySource {
    OpenLoop,
    SwbFile(PathBuf),
}

/// Configuration for any of the 5 PA12 v2 terrain simulations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2TerrainConfig {
    pub terrain_kind: V2TerrainKind,
    pub batch: usize,
    pub rom_dt: f64,
    pub coupling_dt: f64,
    pub substeps: i32,
    pub bed_x_range: (f64, f64),
    pub bed_y_range: (f64, f64),
    pub wheel_half_extents: [f32; 3],
    pub aniso_mu: [f32; 3],
    pub strip_capsule_radius_m: f32,
    pub strip_mu: f64,
    pub rope_amp_deg: f64,
    pub yaw_amp_deg: f64,
    pub heading_kp_y: f64,
    pub heading_kp_psi: f64,
    pub period_s: f64,
    pub rope_phase_deg: f64,
    pub settle_s: f64,
    pub ramp_s: f64,
    #[serde(default)]
    pub overhang_gravity_scale: f64,

    // MPM fields
    pub z_bottom: f64,
    pub z_top: f64,
    pub dx: f64,
    pub density: f64,
    pub youngs_modulus: f64,
    pub poisson_ratio: f64,
    pub friction_angle_deg: f64,
    pub cohesion_pa: f64,
    pub cohesion: f64,
    pub grid_damp: f64,
    pub sdf_mu: f64,
    pub body_mu: f64,
    pub body_k: f64,
    pub body_c: f64,
    pub mesh_hf_nx: usize,
    pub mesh_hf_ny: usize,
    pub settle_mpm_ticks: usize,

    // DEM fields
    pub bed_z_bottom: f64,
    pub n_layers: usize,
    pub xy_spacing_m: f64,
    pub z_spacing_m: f64,
    pub radius_range_m: (f64, f64),
    pub restitution: f64,
    pub mu_pp: f64,
    pub mu_roll: f64,
    pub mu_wall: f64,
    pub linear_damp: f64,
    pub angular_damp: f64,
    pub settle_dem_ticks: usize,
    pub seed: u64,

    // Grass fields
    pub num_blades: usize,
    pub num_segments: usize,
    pub blade_length_range_m: (f64, f64),
    pub blade_width_range_m: (f64, f64),
    pub blade_ei_range_nm2: (f64, f64),
    pub soil_grid_dims: (usize, usize),
    pub soil_z0: f64,
    pub bw_k: f64,
    pub bw_n: f64,
    pub soil_damp: f64,
    pub blade_radius: f64,
    pub mu_stem: f64,
}

impl V2TerrainConfig {
    /// Exact preset matching `flexgraph.engine.integrated_head_v2`.
    pub fn preset(kind: V2TerrainKind) -> Self {
        let mut cfg = Self {
            terrain_kind: kind,
            batch: 1,
            rom_dt: 0.0005,
            coupling_dt: 0.002,
            substeps: 12,
            bed_x_range: (-2.55, 0.30),
            bed_y_range: (-0.42, 0.42),
            // Real CAD wheel cylinder (radius 11.5 mm, hub+tire half-width 9.5 mm) — zero upper wall plow.
            // Twin front CY-15A omni casters override box_half to exact [0.0079375; 3] spheres below.
            wheel_half_extents: [0.0115, 0.0095, 0.0115],
            // Mechanical needle-clutch + tire bearing rolling drag (3D MPM/DEM/root-mat already
            // generates physical sinkage/bulldozing resistance via contact normal; no double-count).
            aniso_mu: [0.032, 0.88, 0.924],
            // Reduced from 4 mm (8 mm dia) to 1.5 mm (matches MPM r_p_strip=0.12*dx=1.5 mm) to cut phantom
            // thickness >2x while preventing inter-particle tunneling.
            strip_capsule_radius_m: 0.0015,
            strip_mu: 0.025,
            rope_amp_deg: 54.0,
            yaw_amp_deg: 14.0,
            heading_kp_y: 1.6,
            heading_kp_psi: 1.0,
            period_s: 0.6,
            rope_phase_deg: 60.0,
            settle_s: 0.14,
            ramp_s: 0.28,
            overhang_gravity_scale: 1.0,
            z_bottom: -0.068,
            z_top: 0.002,
            dx: 0.0125,
            density: 1650.0,
            youngs_modulus: 850_000.0,
            poisson_ratio: 0.28,
            friction_angle_deg: 35.0,
            cohesion_pa: 0.0,
            cohesion: 0.0002,
            grid_damp: 6.5,
            sdf_mu: 0.90,
            body_mu: 0.60,
            body_k: 760.0,
            body_c: 4.5,
            mesh_hf_nx: 560,
            mesh_hf_ny: 180,
            settle_mpm_ticks: 36,
            bed_z_bottom: -0.0180,
            n_layers: 2,
            xy_spacing_m: 0.0126,
            z_spacing_m: 0.0092,
            radius_range_m: (0.0044, 0.0058),
            restitution: 0.22,
            mu_pp: 0.95,
            // Spherical DEM gravel rolling resistance (0.95 models angular crushed-stone interlock;
            // matches Python V2GravelCfg.mu_roll).
            mu_roll: 0.95,
            mu_wall: 0.98,
            linear_damp: 2.0,
            angular_damp: 5.0,
            settle_dem_ticks: 260,
            seed: 2039,
            num_blades: 10200,
            num_segments: 4,
            blade_length_range_m: (0.056, 0.092),
            blade_width_range_m: (0.0035, 0.0050),
            blade_ei_range_nm2: (3e-6, 6e-6),
            soil_grid_dims: (340, 114),
            soil_z0: 0.0,
            bw_k: 1_600_000.0,
            bw_n: 0.85,
            soil_damp: 32_000.0,
            blade_radius: 0.0032,
            mu_stem: 0.44,
        };
        match kind {
            V2TerrainKind::Sand => {}
            V2TerrainKind::Soil => {
                cfg.substeps = 10;
                cfg.z_bottom = -0.068;
                cfg.dx = 0.0125;
                cfg.density = 1820.0;
                cfg.youngs_modulus = 130_000.0;
                cfg.poisson_ratio = 0.34;
                cfg.friction_angle_deg = 22.0;
                cfg.cohesion_pa = 600.0;
                cfg.cohesion = cohesion_pa_to_hencky(600.0, 130_000.0, 0.34, 22.0);
                cfg.grid_damp = 6.5;
                cfg.sdf_mu = 0.95;
                cfg.body_k = 480.0;
                cfg.body_c = 3.8;
                cfg.wheel_half_extents = [0.0115, 0.0095, 0.0115];
                cfg.aniso_mu = [0.042, 0.92, 1.058];
                cfg.strip_mu = 0.03;
                cfg.settle_mpm_ticks = 42;
            }
            V2TerrainKind::Mud => {
                cfg.substeps = 14;
                cfg.z_bottom = -0.068;
                cfg.dx = 0.0125;
                cfg.density = 1720.0;
                cfg.youngs_modulus = 160_000.0;
                cfg.poisson_ratio = 0.40;
                cfg.friction_angle_deg = 18.0;
                cfg.cohesion_pa = 950.0;
                cfg.cohesion = cohesion_pa_to_hencky(950.0, 160_000.0, 0.40, 18.0);
                cfg.grid_damp = 9.5;
                cfg.sdf_mu = 0.85;
                cfg.body_k = 620.0;
                cfg.body_c = 4.5;
                cfg.wheel_half_extents = [0.0115, 0.0095, 0.0115];
                cfg.aniso_mu = [0.055, 0.58, 0.609];
                cfg.strip_mu = 0.055;
                cfg.settle_mpm_ticks = 44;
            }
            V2TerrainKind::Gravel => {
                cfg.substeps = 18;
                cfg.density = 2600.0;
                cfg.youngs_modulus = 2_400_000.0;
                cfg.poisson_ratio = 0.25;
                cfg.body_mu = 0.65;
                cfg.body_k = 3600.0;
                cfg.body_c = 28.0;
                cfg.strip_mu = 0.03;
                cfg.wheel_half_extents = [0.0115, 0.0095, 0.0115];
                cfg.aniso_mu = [0.038, 0.80, 0.880];
                cfg.yaw_amp_deg = 12.0;
            }
            V2TerrainKind::Grass => {
                cfg.substeps = 8;
                cfg.bed_x_range = (-2.75, 0.30);
                cfg.strip_mu = 0.04;
                cfg.wheel_half_extents = [0.0115, 0.0095, 0.0115];
                cfg.aniso_mu = [0.028, 0.95, 1.045];
                cfg.yaw_amp_deg = 15.0;
                cfg.seed = 2026;
            }
        }
        cfg
    }
}

#[inline]
pub fn cohesion_pa_to_hencky(
    cohesion_pa: f64,
    youngs_modulus: f64,
    poisson_ratio: f64,
    friction_angle_deg: f64,
) -> f64 {
    let c_pa = cohesion_pa.max(0.0);
    if c_pa <= 0.0 {
        return 0.0;
    }
    let bulk_k = (youngs_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio))).max(1e-6);
    let tan_phi = friction_angle_deg.to_radians().tan().max(1e-3);
    c_pa / (bulk_k * tan_phi)
}

/// High-level command / path tracking source for [`RustV2CoupledEngine`].
#[derive(Clone, Debug, Default)]
pub enum V2CommandSource {
    #[default]
    Default,
    ConstantCmd {
        vx_cmd: f64,
        wz_cmd: f64,
        stop_flag: f64,
    },
    PathFollow {
        path_name: String,
        amplitude_m: f64,
        length_m: f64,
        radius_m: f64,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct V2PathTrackingSummary {
    pub path_name: String,
    pub path_cte_mean_cm: f64,
    pub path_cte_max_cm: f64,
    pub path_heading_err_deg: f64,
    pub path_progress_pct: f64,
    pub path_arrived: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct V2ClampStats {
    pub n_force_clamped: f64,
    pub n_torque_clamped: f64,
    pub n_dv_clamped: f64,
    pub n_dw_clamped: f64,
    pub raw_force_l2: f64,
    pub applied_force_l2: f64,
    pub raw_impulse_l2: f64,
    pub applied_impulse_l2: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2TerrainSummary {
    pub robot_model: String,
    pub terrain_type: String,
    pub ground_contact: bool,
    pub num_segments: usize,
    pub num_plates: usize,
    pub duration_s: f64,
    pub robot_weight_n: f64,
    pub mean_total_fz_n: f64,
    pub fz_std_n: f64,
    pub fz_rel_err: f64,
    pub forward_distance_m: f64,
    pub mean_up_z: f64,
    pub mean_y_mm: f64,
    pub min_head_clearance_mm: f64,
    pub min_tail_clearance_mm: f64,
    pub clamp_stats: V2ClampStats,
    pub finite: bool,
    pub control_mode: String,
    pub work_tendon_j: f64,
    pub work_yaw_j: f64,
    pub work_total_j: f64,
    pub mean_power_w: f64,
    pub cot: f64,
    pub cot_tendon: f64,
    pub cot_yaw: f64,
    pub servo_span_deg: f64,
    pub max_cmd_yaw_deg: f64,
    pub max_actual_yaw_deg: f64,
    pub yaw_rms_deg: f64,
    pub wall_time_s: f64,
    pub zero_python: bool,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_particles: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohesion_pa: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohesion_hencky: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rut_depth_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_stones: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_stones_moved_gt_5mm: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_stone_rot_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_blades: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wheel_track_bend_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wake_elastic_recovery_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_tracking: Option<V2PathTrackingSummary>,
}

// ============================================================================
// Deterministic PRNG & Terrain Generators
// ============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    #[inline]
    fn normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        (r * th.cos(), r * th.sin())
    }
}

fn linspace_f64(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / ((n - 1) as f64);
    (0..n).map(|i| start + (i as f64) * step).collect()
}

fn make_sculpted_sand_bed(
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_bottom: f64,
    z_top: f64,
    dx: f64,
    jitter: f64,
    seed: u64,
) -> Vec<f32> {
    let sp = 0.5 * dx;
    let nx_p = ((x_range.1 - x_range.0) / sp).round().max(1.0) as usize;
    let ny_p = 2 * (((y_range.1 - y_range.0) / (2.0 * sp)).round().max(1.0) as usize);
    let xs = linspace_f64(x_range.0 + 0.5 * sp, x_range.1 - 0.5 * sp, nx_p);
    let ys = linspace_f64(y_range.0 + 0.5 * sp, y_range.1 - 0.5 * sp, ny_p);

    let mut zs = Vec::new();
    let z_ceil = z_top + 0.5 * sp;
    let mut z_cur = z_bottom + 0.5 * sp;
    while z_cur < z_ceil - 1e-12 {
        if z_cur <= z_top + 1e-12 {
            zs.push(z_cur);
        }
        z_cur += sp;
    }
    let nz_p = zs.len();

    let mut rng = SplitMix64::new(seed);
    let amp = jitter * sp;
    let mut noise = vec![[0.0_f64; 3]; nx_p * ny_p * nz_p];
    for val in &mut noise {
        val[0] = rng.uniform(-amp, amp);
        val[1] = rng.uniform(-amp, amp);
        val[2] = rng.uniform(-amp, amp);
    }

    // Mirror-symmetrize across y = 0 just like `terramechanics._make_sculpted_sand_bed`
    let hy_n = ny_p / 2;
    for ix in 0..nx_p {
        for iy in 0..hy_n {
            let iy_m = ny_p - 1 - iy;
            for iz in 0..nz_p {
                let src = noise[(ix * ny_p + iy) * nz_p + iz];
                let dst = &mut noise[(ix * ny_p + iy_m) * nz_p + iz];
                dst[0] = src[0];
                dst[1] = -src[1];
                dst[2] = src[2];
            }
        }
    }

    let x_lo = x_range.0 + 0.25 * sp;
    let x_hi = x_range.1 - 0.25 * sp;
    let y_lo = y_range.0 + 0.25 * sp;
    let y_hi = y_range.1 - 0.25 * sp;
    let z_lo = z_bottom + 0.25 * sp;

    let mut out = Vec::with_capacity(nx_p * ny_p * nz_p * 3);
    for (ix, &xv) in xs.iter().enumerate() {
        for (iy, &yv) in ys.iter().enumerate() {
            for (iz, &zv) in zs.iter().enumerate() {
                let n = noise[(ix * ny_p + iy) * nz_p + iz];
                out.push((xv + n[0]).clamp(x_lo, x_hi) as f32);
                out.push((yv + n[1]).clamp(y_lo, y_hi) as f32);
                out.push((zv + n[2]).max(z_lo) as f32);
            }
        }
    }
    out
}

fn make_v2_gravel_bed(c: &V2TerrainConfig) -> (Vec<f32>, Vec<f32>) {
    let mut rng = SplitMix64::new(c.seed);
    let (r_lo, r_hi) = c.radius_range_m;
    let x0 = c.bed_x_range.0 + 0.014;
    let x1 = c.bed_x_range.1 - 0.014;
    let y0 = c.bed_y_range.0 + 0.014;
    let y1 = c.bed_y_range.1 - 0.014;
    let sx = c.xy_spacing_m;
    let sy = c.xy_spacing_m;
    let sz = c.z_spacing_m;

    let mut pts = Vec::<f32>::new();
    for k in 0..c.n_layers {
        let ox = if k % 2 == 1 { 0.5 * sx } else { 0.0 };
        let oy = if k % 2 == 1 { 0.5 * sy } else { 0.0 };
        let mut xs = Vec::new();
        let mut xc = x0 + ox;
        while xc <= x1 - ox + 1e-6 {
            xs.push(xc);
            xc += sx;
        }
        let mut ys = Vec::new();
        let mut yc = y0 + oy;
        while yc <= y1 - oy + 1e-6 {
            ys.push(yc);
            yc += sy;
        }
        for &px in &xs {
            for &py in &ys {
                let jx = rng.uniform(-0.18 * sx, 0.18 * sx);
                let jy = rng.uniform(-0.18 * sy, 0.18 * sy);
                let jz = rng.uniform(-0.12 * sz, 0.12 * sz);
                let zk = c.bed_z_bottom + r_hi + 0.002 + (k as f64) * sz + jz;
                pts.push((px + jx).clamp(x0, x1) as f32);
                pts.push((py + jy).clamp(y0, y1) as f32);
                pts.push(zk as f32);
            }
        }
    }
    let n = pts.len() / 3;
    let mut radii = Vec::with_capacity(n);
    for _ in 0..n {
        radii.push(rng.uniform(r_lo, r_hi) as f32);
    }
    (pts, radii)
}

struct GrassMeadowInit {
    n_blades: usize,
    m_seg: usize,
    root_xy: Vec<f32>,  // [N, 2]
    blade_len: Vec<f32>,// [N]
    blade_ei: Vec<f32>, // [N]
    dpsi_nat: Vec<f32>, // [N, M, 2]
}

fn make_grass_meadow_layout(c: &V2TerrainConfig) -> GrassMeadowInit {
    let mut rng = SplitMix64::new(c.seed);
    let x0 = c.bed_x_range.0 + 0.008;
    let x1 = c.bed_x_range.1 - 0.008;
    let y0 = c.bed_y_range.0 + 0.008;
    let y1 = c.bed_y_range.1 - 0.008;
    let n = c.num_blades.max(1);
    let m = c.num_segments.clamp(1, 12);

    let clump_fraction = 0.65_f64;
    let n_clumped = (clump_fraction * (n as f64)).round() as usize;
    let n_tussocks = (n_clumped / 5).max(1);
    let mut tussocks = Vec::with_capacity(n_tussocks);
    for _ in 0..n_tussocks {
        tussocks.push((rng.uniform(x0 + 0.014, x1 - 0.014), rng.uniform(y0 + 0.014, y1 - 0.014)));
    }
    let mut raw_xy = Vec::with_capacity(n);
    for _ in 0..n_clumped {
        let idx = (rng.next_u64() as usize) % n_tussocks;
        let ang = rng.uniform(0.0, 2.0 * std::f64::consts::PI);
        let rad = rng.uniform(0.002, 0.016);
        let cx = (tussocks[idx].0 + rad * ang.cos()).clamp(x0 + 0.006, x1 - 0.006);
        let cy = (tussocks[idx].1 + rad * ang.sin()).clamp(y0 + 0.006, y1 - 0.006);
        raw_xy.push([cx, cy]);
    }
    for _ in n_clumped..n {
        raw_xy.push([rng.uniform(x0 + 0.006, x1 - 0.006), rng.uniform(y0 + 0.006, y1 - 0.006)]);
    }

    // Spatial 2D snake-tile sort matching `make_grass_meadow_layout`
    let ts = 0.08_f64;
    let mut max_iy = 0isize;
    let mut ix_iy = Vec::with_capacity(n);
    for &[rx, ry] in &raw_xy {
        let ix = ((rx - x0) / ts).floor() as isize;
        let iy = ((ry - y0) / ts).floor() as isize;
        if iy > max_iy {
            max_iy = iy;
        }
        ix_iy.push((ix, iy));
    }
    let ny_t = (max_iy + 1).max(1);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| {
        let (ix, iy) = ix_iy[i];
        let snake_y = if ix.rem_euclid(2) == 0 { iy } else { (ny_t - 1) - iy };
        ix * ny_t + snake_y
    });

    let mut root_xy = Vec::with_capacity(n * 2);
    for &i in &order {
        root_xy.push(raw_xy[i][0] as f32);
        root_xy.push(raw_xy[i][1] as f32);
    }

    let mut blade_len = Vec::with_capacity(n);
    let mut blade_ei = Vec::with_capacity(n);
    let mut blade_yaw = Vec::with_capacity(n);
    for _ in 0..n {
        blade_len.push(rng.uniform(c.blade_length_range_m.0, c.blade_length_range_m.1) as f32);
        let _w = rng.uniform(c.blade_width_range_m.0, c.blade_width_range_m.1);
        blade_ei.push(rng.uniform(c.blade_ei_range_nm2.0, c.blade_ei_range_nm2.1) as f32);
        blade_yaw.push(rng.uniform(0.0, 2.0 * std::f64::consts::PI));
    }

    let mut w_seg = Vec::with_capacity(m);
    for k in 0..m {
        let v = if m == 1 { 1.0 } else { 0.55 + (0.90 * (k as f64)) / ((m - 1) as f64) };
        w_seg.push(v);
    }
    let w_sum: f64 = w_seg.iter().sum();
    for v in &mut w_seg {
        *v /= w_sum;
    }

    let mut dpsi_nat = vec![0.0_f32; n * m * 2];
    for i in 0..n {
        let lean_dir = blade_yaw[i] + rng.uniform(-0.75, 0.75);
        let total_bend = rng.uniform(5.0, 15.0).to_radians();
        let cd = lean_dir.cos();
        let sd = lean_dir.sin();
        for k in 0..m {
            let mag = total_bend * w_seg[k];
            let base = (i * m + k) * 2;
            dpsi_nat[base] = (mag * cd) as f32;
            dpsi_nat[base + 1] = (mag * sd) as f32;
        }
    }

    GrassMeadowInit {
        n_blades: n,
        m_seg: m,
        root_xy,
        blade_len,
        blade_ei,
        dpsi_nat,
    }
}

fn next_pow2(n: usize) -> usize {
    let mut v = 1usize;
    while v < n {
        v <<= 1;
    }
    v
}

// ============================================================================
// GPU Coupling Buffers & Terrain Engine Wrappers
// ============================================================================

struct V2CouplingKernels {
    _module: CudaModule,
    fn_build_wheels_boxes: CudaFunction,
    fn_build_strip_caps: CudaFunction,
    fn_build_grass_caps: CudaFunction,
    fn_transfer_apply: CudaFunction,
    fn_accum_work: CudaFunction,
    fn_gait_heading: CudaFunction,
    fn_translate: CudaFunction,
}

impl V2CouplingKernels {
    fn compile(rt: &NvrtcCudaRuntime) -> Result<Self, String> {
        let art = rt.compile_cached(
            build_v2_coupling_source(),
            "fg_v2_coupling_rs",
            None,
            &[],
            None,
            true,
        )?;
        let module = rt.load_module(&art.binary)?;
        Ok(Self {
            fn_build_wheels_boxes: module.get_function("v2_build_wheels_and_boxes_kernel")?,
            fn_build_strip_caps: module.get_function("v2_build_strip_capsules_kernel")?,
            fn_build_grass_caps: module.get_function("v2_build_grass_hull_capsules_kernel")?,
            fn_transfer_apply: module.get_function("v2_transfer_and_apply_wrench_kernel")?,
            fn_accum_work: module.get_function("v2_accumulate_work_kernel")?,
            fn_gait_heading: module.get_function("v2_gait_heading_kernel")?,
            fn_translate: module.get_function("v2_translate_nodes_kernel")?,
            _module: module,
        })
    }
}

struct V2RigGpuBuffers {
    // Static descriptors on GPU
    d_wheel_mid_nids: CudaDeviceBuf,
    d_delta_w_loc: CudaDeviceBuf,
    d_box_local_off: CudaDeviceBuf,
    d_front_box_off: CudaDeviceBuf,
    d_box_owner: CudaDeviceBuf,
    d_box_half: CudaDeviceBuf,
    d_box_aniso: CudaDeviceBuf,
    d_strip_knot_ids: CudaDeviceBuf,
    d_clamp_off_a: CudaDeviceBuf,
    d_clamp_off_b: CudaDeviceBuf,
    d_sc_r: CudaDeviceBuf,
    d_sc_oa: CudaDeviceBuf,
    d_sc_ob: CudaDeviceBuf,
    d_sc_u0: CudaDeviceBuf,
    d_sc_u1: CudaDeviceBuf,
    d_body_r_zero: CudaDeviceBuf,
    d_body_r_grass: CudaDeviceBuf,
    d_body_m: CudaDeviceBuf,
    d_grass_cap_owner: CudaDeviceBuf,
    d_grass_cap_a_loc: CudaDeviceBuf,
    d_grass_cap_b_loc: CudaDeviceBuf,
    d_grass_cap_r: CudaDeviceBuf,
    d_caster_pts_loc: CudaDeviceBuf,
    d_head_pts_loc: CudaDeviceBuf,
    d_tail_pts_loc: CudaDeviceBuf,
    d_mid_hull_bot_loc: CudaDeviceBuf,

    // Dynamic per-tick buffers on GPU
    d_wheel_poses_12: CudaDeviceBuf,
    d_body_x_24: CudaDeviceBuf,
    d_body_v_24: CudaDeviceBuf,
    d_box_p_14: CudaDeviceBuf,
    d_box_q_14: CudaDeviceBuf,
    d_box_aabb: CudaDeviceBuf,
    d_sc_a: CudaDeviceBuf,
    d_sc_b: CudaDeviceBuf,
    d_strip_aabb: CudaDeviceBuf,
    d_grass_cap_a_world: CudaDeviceBuf,
    d_grass_cap_b_world: CudaDeviceBuf,
    d_wrench_24: CudaDeviceBuf,

    // Work / telemetry accumulators
    d_clamp_stats_8: CudaDeviceBuf,
    d_fz_trace: CudaDeviceBuf,
    max_fz_steps: usize,
    d_prev_sv: CudaDeviceBuf,
    d_prev_yw: CudaDeviceBuf,
    d_work_accum_4: CudaDeviceBuf,
}

impl V2RigGpuBuffers {
    fn new(
        rt: &NvrtcCudaRuntime,
        topo: &SerpWormV2Topology,
        cfg: &V2TerrainConfig,
        max_fz_steps: usize,
    ) -> Result<Self, String> {
        let b = cfg.batch;
        let wheel_mid_i32: Vec<i32> = topo.wheel_mid_nids.iter().map(|&v| v as i32).collect();
        let d_wheel_mid_nids = rt.alloc_slice(&wheel_mid_i32)?;

        let mut dw_flat = Vec::with_capacity(V2_NUM_WHEELS * 3);
        for w in &topo.delta_w_loc {
            dw_flat.extend_from_slice(w);
        }
        let d_delta_w_loc = rt.alloc_slice(&dw_flat)?;

        let wheel_r = topo.hw.wheel_radius as f32;
        let hz = cfg.wheel_half_extents[2];
        let box_z_off = hz - wheel_r;
        let mut box_local_off = Vec::with_capacity(12 * 3);
        for _ in 0..12 {
            box_local_off.extend_from_slice(&[0.0_f32, 0.0_f32, box_z_off]);
        }
        let d_box_local_off = rt.alloc_slice(&box_local_off)?;

        let fc = &topo.manifest.front_casters_rel_p11_m;
        let caster_r_eff = (topo.manifest.front_caster_radius_m as f32).max(0.0125);
        let fc_z = topo.manifest.front_caster_bot_z_rel_plate_m as f32 + caster_r_eff;
        let front_box_off: [f32; 6] = [
            fc[0][0] as f32,
            fc[0][1] as f32,
            fc_z,
            fc[1][0] as f32,
            fc[1][1] as f32,
            fc_z,
        ];
        let d_front_box_off = rt.alloc_slice(&front_box_off)?;

        let mut box_owner = Vec::with_capacity(14);
        for i in 12..24 {
            box_owner.push(i as i32);
        }
        box_owner.push(11);
        box_owner.push(11);
        let d_box_owner = rt.alloc_slice(&box_owner)?;

        // Boxes 0..11: real 11.5 mm radius wheel cylinders (+22 mm vertical fork wall inside kernels);
        // boxes 12..13: CY-15A steel flange housing + ball footprint (bottom locked to -0.078545 m).
        let mut box_half = Vec::with_capacity(14 * 3);
        for _ in 0..12 {
            box_half.extend_from_slice(&cfg.wheel_half_extents);
        }
        for _ in 0..2 {
            box_half.extend_from_slice(&[caster_r_eff, caster_r_eff, caster_r_eff]);
        }
        let d_box_half = rt.alloc_slice(&box_half)?;

        let mut box_aniso = Vec::with_capacity(b * 14 * 3);
        for _ in 0..b {
            for _ in 0..12 {
                box_aniso.extend_from_slice(&cfg.aniso_mu);
            }
            for _ in 0..2 {
                box_aniso.extend_from_slice(&[0.015_f32, 0.015, 0.015]);
            }
        }
        let d_box_aniso = rt.alloc_slice(&box_aniso)?;

        let mut knot_flat = Vec::with_capacity(V2_NUM_STRIPS * 5);
        for row in &topo.strip_nodes {
            knot_flat.extend_from_slice(&[row[0], row[2], row[4], row[6], row[8]]);
        }
        let d_strip_knot_ids = rt.alloc_slice(&knot_flat)?;

        let mut oa_flat = Vec::with_capacity(V2_NUM_STRIPS * 3);
        let mut ob_flat = Vec::with_capacity(V2_NUM_STRIPS * 3);
        for v in &topo.clamp_off_a {
            oa_flat.extend_from_slice(&[v[0] as f32, v[1] as f32, v[2] as f32]);
        }
        for v in &topo.clamp_off_b {
            ob_flat.extend_from_slice(&[v[0] as f32, v[1] as f32, v[2] as f32]);
        }
        let d_clamp_off_a = rt.alloc_slice(&oa_flat)?;
        let d_clamp_off_b = rt.alloc_slice(&ob_flat)?;

        let d_sc_r = rt.alloc_slice(&vec![cfg.strip_capsule_radius_m; V2_NUM_STRIP_CAPSULES])?;
        let sc_oa_i32: Vec<i32> = topo.sc_oa.iter().map(|&v| v).collect();
        let sc_ob_i32: Vec<i32> = topo.sc_ob.iter().map(|&v| v).collect();
        let d_sc_oa = rt.alloc_slice(&sc_oa_i32)?;
        let d_sc_ob = rt.alloc_slice(&sc_ob_i32)?;
        let sc_u0_f32: Vec<f32> = topo.sc_u0.iter().map(|&v| v as f32).collect();
        let sc_u1_f32: Vec<f32> = topo.sc_u1.iter().map(|&v| v as f32).collect();
        let d_sc_u0 = rt.alloc_slice(&sc_u0_f32)?;
        let d_sc_u1 = rt.alloc_slice(&sc_u1_f32)?;

        let d_body_r_zero = rt.alloc_zeros(b * 24 * std::mem::size_of::<f32>())?;
        let mut gr_rad = vec![0.0_f32; b * 24];
        for env in 0..b {
            for p in 0..12 {
                gr_rad[env * 24 + p] = 0.048_f32;
            }
        }
        let d_body_r_grass = rt.alloc_slice(&gr_rad)?;

        let mut body_m = Vec::with_capacity(b * 24);
        for _ in 0..b {
            for &pm in &topo.hw.plate_masses {
                body_m.push(pm as f32);
            }
            for _ in 0..12 {
                // Virtual coupling mass (0.22 kg vs physical wheel_mass_kg=0.0179 kg) stabilizes explicit
                // MPM/DEM/Grass impulse exchange at dt_c=2 ms; matches Python integrated_head_v2.py.
                body_m.push(0.22_f32);
            }
        }
        let d_body_m = rt.alloc_slice(&body_m)?;

        let gc_owners = [topo.grass_cap_owner[0], topo.grass_cap_owner[1]];
        let d_grass_cap_owner = rt.alloc_slice(&gc_owners)?;
        let gc_a: Vec<f32> = topo
            .grass_cap_a_loc
            .iter()
            .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .collect();
        let gc_b: Vec<f32> = topo
            .grass_cap_b_loc
            .iter()
            .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .collect();
        let gc_r: Vec<f32> = topo.grass_cap_r.iter().map(|&v| v as f32).collect();
        let d_grass_cap_a_loc = rt.alloc_slice(&gc_a)?;
        let d_grass_cap_b_loc = rt.alloc_slice(&gc_b)?;
        let d_grass_cap_r = rt.alloc_slice(&gc_r)?;

        let caster_flat: Vec<f64> = topo.caster_pts_loc.iter().flat_map(|v| *v).collect();
        let head_flat: Vec<f64> = topo.head_pts_loc.iter().flat_map(|v| *v).collect();
        let tail_flat: Vec<f64> = topo.tail_pts_loc.iter().flat_map(|v| *v).collect();
        let d_caster_pts_loc = rt.alloc_slice(&caster_flat)?;
        let d_head_pts_loc = rt.alloc_slice(&head_flat)?;
        let d_tail_pts_loc = rt.alloc_slice(&tail_flat)?;
        let d_mid_hull_bot_loc = rt.alloc_slice(&topo.mid_hull_bot_loc)?;

        Ok(Self {
            d_wheel_mid_nids,
            d_delta_w_loc,
            d_box_local_off,
            d_front_box_off,
            d_box_owner,
            d_box_half,
            d_box_aniso,
            d_strip_knot_ids,
            d_clamp_off_a,
            d_clamp_off_b,
            d_sc_r,
            d_sc_oa,
            d_sc_ob,
            d_sc_u0,
            d_sc_u1,
            d_body_r_zero,
            d_body_r_grass,
            d_body_m,
            d_grass_cap_owner,
            d_grass_cap_a_loc,
            d_grass_cap_b_loc,
            d_grass_cap_r,
            d_caster_pts_loc,
            d_head_pts_loc,
            d_tail_pts_loc,
            d_mid_hull_bot_loc,
            d_wheel_poses_12: rt.alloc_zeros(b * 12 * 7 * std::mem::size_of::<f32>())?,
            d_body_x_24: rt.alloc_zeros(b * 24 * 3 * std::mem::size_of::<f32>())?,
            d_body_v_24: rt.alloc_zeros(b * 24 * 6 * std::mem::size_of::<f32>())?,
            d_box_p_14: rt.alloc_zeros(b * 14 * 3 * std::mem::size_of::<f32>())?,
            d_box_q_14: rt.alloc_zeros(b * 14 * 4 * std::mem::size_of::<f32>())?,
            d_box_aabb: rt.alloc_zeros(b * 6 * std::mem::size_of::<f32>())?,
            d_sc_a: rt.alloc_zeros(b * V2_NUM_STRIP_CAPSULES * 3 * std::mem::size_of::<f32>())?,
            d_sc_b: rt.alloc_zeros(b * V2_NUM_STRIP_CAPSULES * 3 * std::mem::size_of::<f32>())?,
            d_strip_aabb: rt.alloc_zeros(b * 6 * std::mem::size_of::<f32>())?,
            d_grass_cap_a_world: rt.alloc_zeros(b * 2 * 3 * std::mem::size_of::<f32>())?,
            d_grass_cap_b_world: rt.alloc_zeros(b * 2 * 3 * std::mem::size_of::<f32>())?,
            d_wrench_24: rt.alloc_zeros(b * 24 * 6 * std::mem::size_of::<f32>())?,
            d_clamp_stats_8: rt.alloc_zeros(8 * std::mem::size_of::<f64>())?,
            d_fz_trace: rt.alloc_zeros(max_fz_steps.max(1) * std::mem::size_of::<f64>())?,
            max_fz_steps: max_fz_steps.max(1),
            d_prev_sv: rt.alloc_zeros(V2_NUM_PLATES * std::mem::size_of::<f64>())?,
            d_prev_yw: rt.alloc_zeros((V2_NUM_SEGMENTS - 1) * std::mem::size_of::<f64>())?,
            d_work_accum_4: rt.alloc_zeros(4 * std::mem::size_of::<f64>())?,
        })
    }

    fn box_pad(&self, cfg: &V2TerrainConfig) -> f32 {
        let sum_h = cfg.wheel_half_extents[0] + cfg.wheel_half_extents[1] + cfg.wheel_half_extents[2];
        match cfg.terrain_kind {
            V2TerrainKind::Sand | V2TerrainKind::Soil | V2TerrainKind::Mud => {
                sum_h + 0.024 + 0.35 * (cfg.dx as f32)
            }
            V2TerrainKind::Grass => sum_h + (cfg.blade_radius as f32) + 0.02,
            V2TerrainKind::Gravel => 0.0,
        }
    }

    fn strip_pad(&self, cfg: &V2TerrainConfig, dem_r_max: f32) -> f32 {
        let r = cfg.strip_capsule_radius_m;
        match cfg.terrain_kind {
            V2TerrainKind::Sand | V2TerrainKind::Soil | V2TerrainKind::Mud => {
                r + 0.30 * (cfg.dx as f32)
            }
            V2TerrainKind::Grass => r + (cfg.blade_radius as f32) + 0.02,
            V2TerrainKind::Gravel => r + 1.5 * dem_r_max,
        }
    }
}

// ============================================================================
// Terrain State Backends (MPM, DEM, Grass)
// ============================================================================

struct MpmTerrainState {
    engine: RustMpmGpuEngine,
    n_particles: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    ox: f64,
    oy: f64,
    oz: f64,
    dx: f64,
    inv_dx: f64,
    p_mass: f64,
    p_vol0: f64,
    mu: f64,
    lam: f64,
    alpha_dp: f64,
    cohesion: f64,
    d_init_x: CudaDeviceBuf,
    d_x: CudaDeviceBuf,
    d_v: CudaDeviceBuf,
    d_c: CudaDeviceBuf,
    d_f: CudaDeviceBuf,
    d_vc: CudaDeviceBuf,
    d_grid_m_a: CudaDeviceBuf,
    d_grid_v_a: CudaDeviceBuf,
    d_grid_m_b: CudaDeviceBuf,
    d_grid_v_b: CudaDeviceBuf,
    d_grid_mv_a: CudaDeviceBuf,
    d_grid_mv_b: CudaDeviceBuf,
    d_active_cells_a: CudaDeviceBuf,
    d_active_cells_b: CudaDeviceBuf,
    d_active_count_a: CudaDeviceBuf,
    d_active_count_b: CudaDeviceBuf,
    d_diag_counters: CudaDeviceBuf,
    d_sdf_buf: CudaDeviceBuf,
}

impl MpmTerrainState {
    fn new(rt: &NvrtcCudaRuntime, cfg: &V2TerrainConfig, name: &str) -> Result<Self, String> {
        let b = cfg.batch;
        let dx = cfg.dx;
        let (x0, x1) = cfg.bed_x_range;
        let (y0, y1) = cfg.bed_y_range;
        let pad = 3usize;
        let ox = x0 - (pad as f64) * dx;
        let half_ny = ((y0.abs().max(y1.abs())) / dx).ceil() as usize + pad + 1;
        let ny = 2 * half_ny + 1;
        let oy = -(half_ny as f64) * dx;
        let oz = cfg.z_bottom - (pad as f64) * dx;
        let nx = ((x1 - x0) / dx).ceil() as usize + 2 * pad + 2;
        let nz = ((cfg.z_top - cfg.z_bottom + 0.14) / dx).ceil() as usize + 2 * pad + 2;
        let g = nx * ny * nz;

        let pts = make_sculpted_sand_bed(
            cfg.bed_x_range,
            cfg.bed_y_range,
            cfg.z_bottom + 0.001,
            cfg.z_top,
            dx,
            0.42,
            11,
        );
        let n_particles = pts.len() / 3;
        let mut init_batched = Vec::with_capacity(b * pts.len());
        for _ in 0..b {
            init_batched.extend_from_slice(&pts);
        }

        let (sdf_code, sdf_params_f64) =
            build_walled_bed_sdf(cfg.bed_x_range, cfg.bed_y_range, cfg.z_bottom, cfg.z_top);
        let sdf_f32: Vec<f32> = sdf_params_f64.iter().map(|&v| v as f32).collect();
        let src = build_mpm_source(&sdf_code, false);
        let engine = RustMpmGpuEngine::new(&src, name, false, rt.info().device_ordinal, &[])?;

        let p_vol0 = dx.powi(3) / 8.0;
        let p_mass = cfg.density * p_vol0;
        let e = cfg.youngs_modulus;
        let nu = cfg.poisson_ratio;
        let mu = e / (2.0 * (1.0 + nu));
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let sin_phi = cfg.friction_angle_deg.to_radians().sin();
        let alpha_dp = (2.0_f64 / 3.0).sqrt() * (2.0 * sin_phi) / (3.0 - sin_phi);
        let coh = cfg.cohesion.max(cohesion_pa_to_hencky(
            cfg.cohesion_pa,
            e,
            nu,
            cfg.friction_angle_deg,
        ));

        let d_init_x = rt.alloc_slice(&init_batched)?;
        let d_x = rt.alloc_slice(&init_batched)?;
        let mut eye_f = vec![0.0_f32; b * n_particles * 9];
        for i in 0..(b * n_particles) {
            eye_f[i * 9 + 0] = 1.0;
            eye_f[i * 9 + 4] = 1.0;
            eye_f[i * 9 + 8] = 1.0;
        }

        Ok(Self {
            engine,
            n_particles,
            nx,
            ny,
            nz,
            ox,
            oy,
            oz,
            dx,
            inv_dx: 1.0 / dx,
            p_mass,
            p_vol0,
            mu,
            lam,
            alpha_dp,
            cohesion: coh,
            d_init_x,
            d_x,
            d_v: rt.alloc_zeros(b * n_particles * 3 * 4)?,
            d_c: rt.alloc_zeros(b * n_particles * 9 * 4)?,
            d_f: rt.alloc_slice(&eye_f)?,
            d_vc: rt.alloc_zeros(b * n_particles * 4)?,
            d_grid_m_a: rt.alloc_zeros(b * g * 4)?,
            d_grid_v_a: rt.alloc_zeros(b * g * 3 * 4)?,
            d_grid_m_b: rt.alloc_zeros(b * g * 4)?,
            d_grid_v_b: rt.alloc_zeros(b * g * 3 * 4)?,
            d_grid_mv_a: rt.alloc_zeros(b * g * 4 * 4)?,
            d_grid_mv_b: rt.alloc_zeros(b * g * 4 * 4)?,
            d_active_cells_a: rt.alloc_zeros(b * g * 4)?,
            d_active_cells_b: rt.alloc_zeros(b * g * 4)?,
            d_active_count_a: rt.alloc_zeros(b * 4)?,
            d_active_count_b: rt.alloc_zeros(b * 4)?,
            d_diag_counters: rt.alloc_zeros(8 * 4)?,
            d_sdf_buf: rt.alloc_slice(&sdf_f32)?,
        })
    }

    fn reset(&self, rt: &NvrtcCudaRuntime, stream: *mut c_void) -> Result<(), String> {
        let bn = self.d_x.size_bytes() / (self.n_particles * 3 * 4);
        let mut eye_f = vec![0.0_f32; bn * self.n_particles * 9];
        for i in 0..(bn * self.n_particles) {
            eye_f[i * 9 + 0] = 1.0;
            eye_f[i * 9 + 4] = 1.0;
            eye_f[i * 9 + 8] = 1.0;
        }
        unsafe {
            self.d_x.copy_from_device_async(&self.d_init_x, self.d_init_x.size_bytes(), stream)?;
            self.d_v.zero_async(stream)?;
            self.d_c.zero_async(stream)?;
            self.d_f.copy_from_host_async(&eye_f, stream)?;
            self.d_vc.zero_async(stream)?;
            self.d_grid_m_a.zero_async(stream)?;
            self.d_grid_v_a.zero_async(stream)?;
            self.d_grid_m_b.zero_async(stream)?;
            self.d_grid_v_b.zero_async(stream)?;
            self.d_grid_mv_a.zero_async(stream)?;
            self.d_grid_mv_b.zero_async(stream)?;
            self.d_active_count_a.zero_async(stream)?;
            self.d_active_count_b.zero_async(stream)?;
            self.d_diag_counters.zero_async(stream)?;
            rt.synchronize_stream(stream)?;
        }
        Ok(())
    }

    fn step(
        &mut self,
        cfg: &V2TerrainConfig,
        dt_tick: f64,
        n_steps: usize,
        rig: Option<&V2RigGpuBuffers>,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let n_sub = cfg.substeps.max(1);
        let dt_sub = dt_tick / (n_sub as f64);
        let params = FgMpmGpuStepParams {
            batch: cfg.batch as i32,
            n_particles: self.n_particles as i32,
            nx: self.nx as i32,
            ny: self.ny as i32,
            nz: self.nz as i32,
            n_sub,
            enable_domain_walls: 1,
            use_g2p2g: 1,
            n_b: if rig.is_some() { 24 } else { 0 },
            n_c: 0,
            n_box: if rig.is_some() { 14 } else { 0 },
            has_aniso: if rig.is_some() { 1 } else { 0 },
            n_sc: if rig.is_some() { V2_NUM_STRIP_CAPSULES as i32 } else { 0 },
            use_sparse: 1,
            ox: self.ox,
            oy: self.oy,
            oz: self.oz,
            dx: self.dx,
            inv_dx: self.inv_dx,
            dt_sub,
            dt_wrench: dt_tick * (n_steps as f64),
            p_mass: self.p_mass,
            p_vol0: self.p_vol0,
            mu: self.mu,
            lam: self.lam,
            alpha_dp: self.alpha_dp,
            cohesion: self.cohesion,
            gx: 0.0,
            gy: 0.0,
            gz: -9.81,
            grid_damp: cfg.grid_damp,
            sdf_mu: cfg.sdf_mu,
            sdf_margin: 0.0,
            body_mu: cfg.body_mu,
            body_restitution: 0.0,
            body_k: cfg.body_k,
            body_c: cfg.body_c,
            strip_mu: cfg.strip_mu,
            x: self.d_x.device_ptr(),
            v: self.d_v.device_ptr(),
            c_mat: self.d_c.device_ptr(),
            f_mat: self.d_f.device_ptr(),
            vc: self.d_vc.device_ptr(),
            grid_m_a: self.d_grid_m_a.device_ptr(),
            grid_v_a: self.d_grid_v_a.device_ptr(),
            grid_m_b: self.d_grid_m_b.device_ptr(),
            grid_v_b: self.d_grid_v_b.device_ptr(),
            grid_mv_a: self.d_grid_mv_a.device_ptr(),
            grid_mv_b: self.d_grid_mv_b.device_ptr(),
            active_cells_a: self.d_active_cells_a.device_ptr(),
            active_cells_b: self.d_active_cells_b.device_ptr(),
            active_count_a: self.d_active_count_a.device_ptr(),
            active_count_b: self.d_active_count_b.device_ptr(),
            diag_counters: self.d_diag_counters.device_ptr(),
            sdf_buf: self.d_sdf_buf.device_ptr(),
            body_x: rig.map_or(0, |r| r.d_body_x_24.device_ptr()),
            body_v: rig.map_or(0, |r| r.d_body_v_24.device_ptr()),
            body_r: rig.map_or(0, |r| r.d_body_r_zero.device_ptr()),
            body_m: rig.map_or(0, |r| r.d_body_m.device_ptr()),
            cap_a: 0,
            cap_b: 0,
            cap_r: 0,
            cap_owner: 0,
            box_p: rig.map_or(0, |r| r.d_box_p_14.device_ptr()),
            box_q: rig.map_or(0, |r| r.d_box_q_14.device_ptr()),
            box_h: rig.map_or(0, |r| r.d_box_half.device_ptr()),
            box_owner: rig.map_or(0, |r| r.d_box_owner.device_ptr()),
            box_aniso_mu: rig.map_or(0, |r| r.d_box_aniso.device_ptr()),
            box_aabb: rig.map_or(0, |r| r.d_box_aabb.device_ptr()),
            sc_a: rig.map_or(0, |r| r.d_sc_a.device_ptr()),
            sc_b: rig.map_or(0, |r| r.d_sc_b.device_ptr()),
            sc_r: rig.map_or(0, |r| r.d_sc_r.device_ptr()),
            sc_oa: rig.map_or(0, |r| r.d_sc_oa.device_ptr()),
            sc_ob: rig.map_or(0, |r| r.d_sc_ob.device_ptr()),
            sc_u0: rig.map_or(0, |r| r.d_sc_u0.device_ptr()),
            sc_u1: rig.map_or(0, |r| r.d_sc_u1.device_ptr()),
            strip_aabb: rig.map_or(0, |r| r.d_strip_aabb.device_ptr()),
            body_wrench: rig.map_or(0, |r| r.d_wrench_24.device_ptr()),
        };
        unsafe { self.engine.step_many(&params, n_steps, stream) }
    }
}

struct DemTerrainState {
    engine: RustDemGpuEngine,
    n_particles: usize,
    m_buckets: usize,
    inv_cell_size: f64,
    r_max: f32,
    e_star: f64,
    g_star: f64,
    beta_e: f64,
    e_star_wall: f64,
    radii_host: Vec<f32>,
    init_stone_pos: Vec<f32>,
    init_stone_q: Vec<f32>,
    d_init_pos: CudaDeviceBuf,
    d_init_q: CudaDeviceBuf,
    d_radii: CudaDeviceBuf,
    d_mass: CudaDeviceBuf,
    d_x: CudaDeviceBuf,
    d_sleep_ref: CudaDeviceBuf,
    d_v: CudaDeviceBuf,
    d_omega: CudaDeviceBuf,
    d_q: CudaDeviceBuf,
    d_f: CudaDeviceBuf,
    d_tau: CudaDeviceBuf,
    d_cell_head: CudaDeviceBuf,
    d_cell_next: CudaDeviceBuf,
    d_cell_coord: CudaDeviceBuf,
    d_awake: CudaDeviceBuf,
    d_wake_next: CudaDeviceBuf,
    d_calm_steps: CudaDeviceBuf,
    d_sdf_buf: CudaDeviceBuf,
}

impl DemTerrainState {
    fn new(rt: &NvrtcCudaRuntime, cfg: &V2TerrainConfig) -> Result<Self, String> {
        let b = cfg.batch;
        let (pts, radii) = make_v2_gravel_bed(cfg);
        let n = radii.len();
        let r_max = radii.iter().copied().fold(0.01_f32, f32::max);

        let mut mass = Vec::with_capacity(n);
        for &r in &radii {
            let rf = r as f64;
            let m = ((4.0 / 3.0) * std::f64::consts::PI * rf * rf * rf * cfg.density).max(1e-9);
            mass.push(m as f32);
        }

        let mut init_pos_b = Vec::with_capacity(b * n * 3);
        for _ in 0..b {
            init_pos_b.extend_from_slice(&pts);
        }

        let mut rng_q = SplitMix64::new(cfg.seed);
        let mut q1 = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let (a, bq) = rng_q.normal_pair();
            let (c, d) = rng_q.normal_pair();
            let norm = (a * a + bq * bq + c * c + d * d).sqrt().max(1e-9);
            q1.push((a / norm) as f32);
            q1.push((bq / norm) as f32);
            q1.push((c / norm) as f32);
            q1.push((d / norm) as f32);
        }
        let mut q_b = Vec::with_capacity(b * n * 4);
        for _ in 0..b {
            q_b.extend_from_slice(&q1);
        }

        let (sdf_code, sdf_params_f64) =
            build_walled_bed_sdf(cfg.bed_x_range, cfg.bed_y_range, cfg.bed_z_bottom, 0.04);
        let sdf_f32: Vec<f32> = sdf_params_f64.iter().map(|&v| v as f32).collect();
        let src = build_dem_source(&sdf_code, false);
        let engine = RustDemGpuEngine::new(&src, "fg_dem_v2_f32", false, rt.info().device_ordinal, &[])?;

        let e = cfg.youngs_modulus;
        let nu = cfg.poisson_ratio;
        let e_rest = cfg.restitution.clamp(1e-4, 0.9999);
        let ln_e = e_rest.ln();
        let e_star = e / (2.0 * (1.0 - nu * nu));
        let g_star = e / (4.0 * (2.0 - nu) * (1.0 + nu));
        let beta_e = ln_e / (ln_e * ln_e + std::f64::consts::PI * std::f64::consts::PI).sqrt();
        let e_star_wall = e / (1.0 - nu * nu);
        let cell_size = (2.05 * (r_max as f64)).max(1e-5);
        let inv_cell_size = 1.0 / cell_size;
        let m_buckets = next_pow2((4 * n.max(1)).max(1024)).min(262_144);

        Ok(Self {
            engine,
            n_particles: n,
            m_buckets,
            inv_cell_size,
            r_max,
            e_star,
            g_star,
            beta_e,
            e_star_wall,
            radii_host: radii.clone(),
            init_stone_pos: init_pos_b.clone(),
            init_stone_q: q_b.clone(),
            d_init_pos: rt.alloc_slice(&init_pos_b)?,
            d_init_q: rt.alloc_slice(&q_b)?,
            d_radii: rt.alloc_slice(&radii)?,
            d_mass: rt.alloc_slice(&mass)?,
            d_x: rt.alloc_slice(&init_pos_b)?,
            d_sleep_ref: rt.alloc_slice(&init_pos_b)?,
            d_v: rt.alloc_zeros(b * n * 3 * 4)?,
            d_omega: rt.alloc_zeros(b * n * 3 * 4)?,
            d_q: rt.alloc_slice(&q_b)?,
            d_f: rt.alloc_zeros(b * n * 3 * 4)?,
            d_tau: rt.alloc_zeros(b * n * 3 * 4)?,
            d_cell_head: rt.alloc_zeros(b * m_buckets * 4)?,
            d_cell_next: rt.alloc_zeros(b * n.max(1) * 4)?,
            d_cell_coord: rt.alloc_zeros(b * n.max(1) * 3 * 4)?,
            d_awake: rt.alloc_slice(&vec![1u8; b * n.max(1)])?,
            d_wake_next: rt.alloc_zeros(b * n.max(1))?,
            d_calm_steps: rt.alloc_zeros(b * n.max(1) * 4)?,
            d_sdf_buf: rt.alloc_slice(&sdf_f32)?,
        })
    }

    fn reset(&self, rt: &NvrtcCudaRuntime, stream: *mut c_void) -> Result<(), String> {
        let bn = self.d_awake.size_bytes();
        unsafe {
            self.d_x.copy_from_device_async(&self.d_init_pos, self.d_init_pos.size_bytes(), stream)?;
            self.d_sleep_ref.copy_from_device_async(&self.d_init_pos, self.d_init_pos.size_bytes(), stream)?;
            self.d_q.copy_from_device_async(&self.d_init_q, self.d_init_q.size_bytes(), stream)?;
            self.d_v.zero_async(stream)?;
            self.d_omega.zero_async(stream)?;
            self.d_f.zero_async(stream)?;
            self.d_tau.zero_async(stream)?;
            rt.memset_d8_async(self.d_awake.device_ptr(), 1, bn, stream)?;
            self.d_wake_next.zero_async(stream)?;
            self.d_calm_steps.zero_async(stream)?;
            rt.synchronize_stream(stream)?;
        }
        Ok(())
    }

    fn zero_vels(&self, rt: &NvrtcCudaRuntime, stream: *mut c_void) -> Result<(), String> {
        unsafe {
            self.d_v.zero_async(stream)?;
            self.d_omega.zero_async(stream)?;
            rt.synchronize_stream(stream)?;
        }
        Ok(())
    }

    fn step(
        &mut self,
        cfg: &V2TerrainConfig,
        dt_tick: f64,
        n_steps: usize,
        rig: Option<&V2RigGpuBuffers>,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let n_sub = cfg.substeps.max(1);
        let dt_sub = dt_tick / (n_sub as f64);
        let params = FgDemGpuStepParams {
            batch: cfg.batch as i32,
            n_particles: self.n_particles as i32,
            m_buckets: self.m_buckets as i32,
            n_sub,
            hash_interval: 1,
            enable_sleep: 0,
            sleep_calm_ticks: 24,
            n_b: if rig.is_some() { 24 } else { 0 },
            n_c: 0,
            n_box: if rig.is_some() { 14 } else { 0 },
            has_aniso: if rig.is_some() { 1 } else { 0 },
            n_sc: if rig.is_some() { V2_NUM_STRIP_CAPSULES as i32 } else { 0 },
            dt_sub,
            dt_wrench: dt_tick * (n_steps as f64),
            inv_cell_size: self.inv_cell_size,
            gx: 0.0,
            gy: 0.0,
            gz: -9.81,
            e_star: self.e_star,
            g_star: self.g_star,
            beta_e: self.beta_e,
            mu_pp: cfg.mu_pp,
            mu_roll: cfg.mu_roll,
            e_star_wall: self.e_star_wall,
            mu_wall: cfg.mu_wall,
            sleep_wake_v: 0.095,
            linear_damp: cfg.linear_damp,
            angular_damp: cfg.angular_damp,
            max_speed: 25.0,
            sleep_v: 0.0,
            sleep_w: 0.0,
            sleep_a: 0.0,
            body_mu: cfg.body_mu,
            body_restitution: 0.0,
            body_k: cfg.body_k,
            body_c: cfg.body_c,
            strip_mu: cfg.strip_mu,
            radii: self.d_radii.device_ptr(),
            mass: self.d_mass.device_ptr(),
            x: self.d_x.device_ptr(),
            sleep_ref_x: self.d_sleep_ref.device_ptr(),
            v: self.d_v.device_ptr(),
            omega: self.d_omega.device_ptr(),
            q: self.d_q.device_ptr(),
            f_buf: self.d_f.device_ptr(),
            tau_buf: self.d_tau.device_ptr(),
            cell_head: self.d_cell_head.device_ptr(),
            cell_next: self.d_cell_next.device_ptr(),
            cell_coord: self.d_cell_coord.device_ptr(),
            awake: self.d_awake.device_ptr(),
            wake_next: self.d_wake_next.device_ptr(),
            calm_steps: self.d_calm_steps.device_ptr(),
            sdf_buf: self.d_sdf_buf.device_ptr(),
            body_x: rig.map_or(0, |r| r.d_body_x_24.device_ptr()),
            body_v: rig.map_or(0, |r| r.d_body_v_24.device_ptr()),
            body_r: rig.map_or(0, |r| r.d_body_r_zero.device_ptr()),
            body_m: rig.map_or(0, |r| r.d_body_m.device_ptr()),
            cap_a: 0,
            cap_b: 0,
            cap_r: 0,
            cap_owner: 0,
            box_p: rig.map_or(0, |r| r.d_box_p_14.device_ptr()),
            box_q: rig.map_or(0, |r| r.d_box_q_14.device_ptr()),
            box_h: rig.map_or(0, |r| r.d_box_half.device_ptr()),
            box_owner: rig.map_or(0, |r| r.d_box_owner.device_ptr()),
            box_aniso_mu: rig.map_or(0, |r| r.d_box_aniso.device_ptr()),
            sc_a: rig.map_or(0, |r| r.d_sc_a.device_ptr()),
            sc_b: rig.map_or(0, |r| r.d_sc_b.device_ptr()),
            sc_r: rig.map_or(0, |r| r.d_sc_r.device_ptr()),
            sc_oa: rig.map_or(0, |r| r.d_sc_oa.device_ptr()),
            sc_ob: rig.map_or(0, |r| r.d_sc_ob.device_ptr()),
            sc_u0: rig.map_or(0, |r| r.d_sc_u0.device_ptr()),
            sc_u1: rig.map_or(0, |r| r.d_sc_u1.device_ptr()),
            strip_aabb: rig.map_or(0, |r| r.d_strip_aabb.device_ptr()),
            body_wrench: rig.map_or(0, |r| r.d_wrench_24.device_ptr()),
        };
        unsafe { self.engine.step_many(&params, n_steps, stream) }
    }
}

struct GrassTerrainState {
    engine: RustGrassGpuEngine,
    n_blades: usize,
    m_seg: usize,
    nx_s: usize,
    ny_s: usize,
    ox_s: f64,
    oy_s: f64,
    dx_s: f64,
    dy_s: f64,
    inv_dx_s: f64,
    inv_dy_s: f64,
    root_xy_host: Vec<f32>,
    dpsi_nat_host: Vec<f32>,
    d_root_xy: CudaDeviceBuf,
    d_blade_len: CudaDeviceBuf,
    d_blade_ei: CudaDeviceBuf,
    d_dpsi_nat: CudaDeviceBuf,
    d_soil_z: CudaDeviceBuf,
    d_soil_vz: CudaDeviceBuf,
    d_soil_pl: CudaDeviceBuf,
    d_dpsi: CudaDeviceBuf,
    d_dpsi_dot: CudaDeviceBuf,
    d_dpsi_pl: CudaDeviceBuf,
}

impl GrassTerrainState {
    fn new(rt: &NvrtcCudaRuntime, cfg: &V2TerrainConfig) -> Result<Self, String> {
        let b = cfg.batch;
        let meadow = make_grass_meadow_layout(cfg);
        let nx_s = cfg.soil_grid_dims.0.max(2);
        let ny_s = cfg.soil_grid_dims.1.max(2);
        let ox_s = cfg.bed_x_range.0;
        let oy_s = cfg.bed_y_range.0;
        let dx_s = (cfg.bed_x_range.1 - cfg.bed_x_range.0) / (nx_s as f64);
        let dy_s = (cfg.bed_y_range.1 - cfg.bed_y_range.0) / (ny_s as f64);

        let src = build_grass_source(meadow.m_seg, false);
        let engine = RustGrassGpuEngine::new(
            &src,
            &format!("fg_grass_v2_m{}_f32", meadow.m_seg),
            false,
            rt.info().device_ordinal,
            &[],
        )?;

        let mut dpsi_b = Vec::with_capacity(b * meadow.dpsi_nat.len());
        for _ in 0..b {
            dpsi_b.extend_from_slice(&meadow.dpsi_nat);
        }

        let n_cells = b * nx_s * ny_s;
        let n_seg_elems = b * meadow.n_blades * meadow.m_seg * 2;
        Ok(Self {
            engine,
            n_blades: meadow.n_blades,
            m_seg: meadow.m_seg,
            nx_s,
            ny_s,
            ox_s,
            oy_s,
            dx_s,
            dy_s,
            inv_dx_s: 1.0 / dx_s.max(1e-9),
            inv_dy_s: 1.0 / dy_s.max(1e-9),
            root_xy_host: meadow.root_xy.clone(),
            dpsi_nat_host: meadow.dpsi_nat.clone(),
            d_root_xy: rt.alloc_slice(&meadow.root_xy)?,
            d_blade_len: rt.alloc_slice(&meadow.blade_len)?,
            d_blade_ei: rt.alloc_slice(&meadow.blade_ei)?,
            d_dpsi_nat: rt.alloc_slice(&meadow.dpsi_nat)?,
            d_soil_z: rt.alloc_slice(&vec![cfg.soil_z0 as f32; n_cells])?,
            d_soil_vz: rt.alloc_zeros(n_cells * 4)?,
            d_soil_pl: rt.alloc_zeros(n_cells * 4)?,
            d_dpsi: rt.alloc_slice(&dpsi_b)?,
            d_dpsi_dot: rt.alloc_zeros(n_seg_elems * 4)?,
            d_dpsi_pl: rt.alloc_zeros(n_seg_elems * 4)?,
        })
    }

    fn reset(&self, rt: &NvrtcCudaRuntime, cfg: &V2TerrainConfig, stream: *mut c_void) -> Result<(), String> {
        let sz = vec![cfg.soil_z0 as f32; cfg.batch * self.nx_s * self.ny_s];
        let mut dpsi_b = Vec::with_capacity(cfg.batch * self.dpsi_nat_host.len());
        for _ in 0..cfg.batch {
            dpsi_b.extend_from_slice(&self.dpsi_nat_host);
        }
        unsafe {
            self.d_soil_z.copy_from_host_async(&sz, stream)?;
            self.d_soil_vz.zero_async(stream)?;
            self.d_soil_pl.zero_async(stream)?;
            self.d_dpsi.copy_from_host_async(&dpsi_b, stream)?;
            self.d_dpsi_dot.zero_async(stream)?;
            self.d_dpsi_pl.zero_async(stream)?;
            rt.synchronize_stream(stream)?;
        }
        Ok(())
    }

    fn step(
        &mut self,
        cfg: &V2TerrainConfig,
        dt_tick: f64,
        n_steps: usize,
        rig: &V2RigGpuBuffers,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let n_sub = cfg.substeps.max(1);
        let dt_sub = dt_tick / (n_sub as f64);
        let params = FgGrassGpuStepParams {
            batch: cfg.batch as i32,
            n_blades: self.n_blades as i32,
            nx_s: self.nx_s as i32,
            ny_s: self.ny_s as i32,
            n_sub,
            include_rootmat: 1,
            has_ext_tip: 0,
            soil_flat: 0,
            _pad_g: 0,
            n_b: 24,
            n_c: 2,
            n_box: 14,
            has_aniso: 1,
            n_sc: V2_NUM_STRIP_CAPSULES as i32,
            dt_sub,
            dt_wrench: dt_tick * (n_steps as f64),
            ox_s: self.ox_s,
            oy_s: self.oy_s,
            dx_s: self.dx_s,
            dy_s: self.dy_s,
            inv_dx_s: self.inv_dx_s,
            inv_dy_s: self.inv_dy_s,
            soil_z0: cfg.soil_z0,
            bw_k: cfg.bw_k,
            bw_n: cfg.bw_n,
            soil_damp: cfg.soil_damp,
            soil_col_mass_per_m2: 32.0,
            mat_k_restore: 1.8e4,
            mat_damp: 1.6e3,
            plastic_yield_m: 0.0012,
            plastic_ratio: 0.35,
            max_sink_m: 0.022,
            soil_mu: 0.85,
            strip_mu: cfg.strip_mu,
            blade_radius: cfg.blade_radius,
            // Matches grass_gpu.py default (0.35 g tufted blade cluster mass; single blade ~0.08 g).
            blade_mass_kg: 0.00035,
            hinge_damp_ratio: 1.15,
            k_contact: 42.0,
            c_contact: 0.45,
            mu_stem: cfg.mu_stem,
            plastic_yield_rad: 0.55,
            plastic_gain: 6.0,
            plastic_max_frac: 0.22,
            max_tilt_rad: 1.48,
            ext_tip_force: 0,
            root_xy: self.d_root_xy.device_ptr(),
            blade_len: self.d_blade_len.device_ptr(),
            blade_ei: self.d_blade_ei.device_ptr(),
            dpsi_nat: self.d_dpsi_nat.device_ptr(),
            soil_z: self.d_soil_z.device_ptr(),
            soil_vz: self.d_soil_vz.device_ptr(),
            soil_pl: self.d_soil_pl.device_ptr(),
            dpsi: self.d_dpsi.device_ptr(),
            dpsi_dot: self.d_dpsi_dot.device_ptr(),
            dpsi_pl: self.d_dpsi_pl.device_ptr(),
            body_x: rig.d_body_x_24.device_ptr(),
            body_v: rig.d_body_v_24.device_ptr(),
            body_r: rig.d_body_r_grass.device_ptr(),
            cap_a: rig.d_grass_cap_a_world.device_ptr(),
            cap_b: rig.d_grass_cap_b_world.device_ptr(),
            cap_r: rig.d_grass_cap_r.device_ptr(),
            cap_owner: rig.d_grass_cap_owner.device_ptr(),
            box_p: rig.d_box_p_14.device_ptr(),
            box_q: rig.d_box_q_14.device_ptr(),
            box_h: rig.d_box_half.device_ptr(),
            box_owner: rig.d_box_owner.device_ptr(),
            box_aniso_mu: rig.d_box_aniso.device_ptr(),
            box_aabb: rig.d_box_aabb.device_ptr(),
            sc_a: rig.d_sc_a.device_ptr(),
            sc_b: rig.d_sc_b.device_ptr(),
            sc_r: rig.d_sc_r.device_ptr(),
            sc_oa: rig.d_sc_oa.device_ptr(),
            sc_ob: rig.d_sc_ob.device_ptr(),
            sc_u0: rig.d_sc_u0.device_ptr(),
            sc_u1: rig.d_sc_u1.device_ptr(),
            strip_aabb: rig.d_strip_aabb.device_ptr(),
            body_wrench: rig.d_wrench_24.device_ptr(),
        };
        unsafe { self.engine.step_many(&params, n_steps, stream) }
    }
}

enum TerrainBackend {
    Mpm(MpmTerrainState),
    Dem(DemTerrainState),
    Grass(GrassTerrainState),
}

// ============================================================================
// Clean Surface Heightfield & Clearance Audit Helpers
// ============================================================================

fn quantile_sorted_f32(vals: &mut [f32], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let pos = q.clamp(0.0, 1.0) * ((vals.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    (vals[lo] as f64) * (1.0 - frac) + (vals[hi] as f64) * frac
}

#[cfg(test)]
fn median9(arr: &mut [f32; 9]) -> f32 {
    arr.sort_by(|a, b| a.total_cmp(b));
    arr[4]
}

#[cfg(test)]
fn compute_clean_sand_hf(
    pts: &[f32],
    vels: &[f32],
    nx: usize,
    ny: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_floor: f64,
    z_max_surface: f64,
    mpm_dx: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let sentinel = -1.0e6_f32;
    let (x0, x1) = x_range;
    let (y0, y1) = y_range;
    let dx_h = (x1 - x0) / (nx as f64);
    let dy_h = (y1 - y0) / (ny as f64);
    let n = pts.len() / 3;

    // 1. Coarse splash filter
    let nx_c = (((x1 - x0) / mpm_dx.max(1e-4)).round() as usize).clamp(4, nx);
    let ny_c = (((y1 - y0) / mpm_dx.max(1e-4)).round() as usize).clamp(4, ny);
    let mut hfc = vec![sentinel; nx_c * ny_c];
    for i in 0..n {
        let px = pts[i * 3] as f64;
        let py = pts[i * 3 + 1] as f64;
        let pz = pts[i * 3 + 2] as f64;
        let vz = vels[i * 3 + 2] as f64;
        if px >= x0 && px < x1 && py >= y0 && py < y1 && pz <= z_max_surface && vz <= 0.35 {
            let ix = (((px - x0) / (x1 - x0).max(1e-9) * (nx_c as f64)).floor() as isize)
                .clamp(0, (nx_c - 1) as isize) as usize;
            let iy = (((py - y0) / (y1 - y0).max(1e-9) * (ny_c as f64)).floor() as isize)
                .clamp(0, (ny_c - 1) as isize) as usize;
            let slot = &mut hfc[ix * ny_c + iy];
            if (pz as f32) > *slot {
                *slot = pz as f32;
            }
        }
    }
    let mut hfc_cap = vec![f32::INFINITY; nx_c * ny_c];
    for ix in 0..nx_c {
        for iy in 0..ny_c {
            let mut valid_vals = [0.0_f32; 9];
            let mut cnt = 0usize;
            for ox in -1isize..=1 {
                let rx = (ix as isize + ox).clamp(0, (nx_c - 1) as isize) as usize;
                for oy in -1isize..=1 {
                    let ry = (iy as isize + oy).clamp(0, (ny_c - 1) as isize) as usize;
                    let v = hfc[rx * ny_c + ry];
                    if v > sentinel + 0.5 {
                        valid_vals[cnt] = v;
                        cnt += 1;
                    }
                }
            }
            if cnt >= 2 {
                valid_vals[..cnt].sort_by(|a, b| a.total_cmp(b));
                let med = if cnt % 2 == 1 {
                    valid_vals[cnt / 2]
                } else {
                    0.5 * (valid_vals[cnt / 2 - 1] + valid_vals[cnt / 2])
                };
                hfc_cap[ix * ny_c + iy] = med + 0.0045;
            }
        }
    }

    // 2. Symmetric 5x5 dome splat on fine grid
    let mut hf = vec![sentinel; nx * ny];
    let r_grain = (0.68 * mpm_dx).max(1.15 * dx_h.max(dy_h));
    let r2_max = r_grain * r_grain;
    for i in 0..n {
        let px = pts[i * 3] as f64;
        let py = pts[i * 3 + 1] as f64;
        let pz = pts[i * 3 + 2] as f64;
        let vz = vels[i * 3 + 2] as f64;
        if !(px >= x0 && px < x1 && py >= y0 && py < y1 && pz <= z_max_surface && vz <= 0.35) {
            continue;
        }
        let ixc = (((px - x0) / (x1 - x0).max(1e-9) * (nx_c as f64)).floor() as isize)
            .clamp(0, (nx_c - 1) as isize) as usize;
        let iyc = (((py - y0) / (y1 - y0).max(1e-9) * (ny_c as f64)).floor() as isize)
            .clamp(0, (ny_c - 1) as isize) as usize;
        if (pz as f32) > hfc_cap[ixc * ny_c + iyc] {
            continue;
        }
        let fx = (px - x0) / (x1 - x0).max(1e-9) * (nx as f64) - 0.5;
        let fy = (py - y0) / (y1 - y0).max(1e-9) * (ny as f64) - 0.5;
        let ic = fx.round() as isize;
        let jc = fy.round() as isize;
        for ox in -2isize..=2 {
            let ix = ic + ox;
            if ix < 0 || ix >= nx as isize {
                continue;
            }
            let ddx = (fx - (ix as f64)) * dx_h;
            for oy in -2isize..=2 {
                let iy = jc + oy;
                if iy < 0 || iy >= ny as isize {
                    continue;
                }
                let ddy = (fy - (iy as f64)) * dy_h;
                let d2 = ddx * ddx + ddy * ddy;
                if d2 <= r2_max {
                    let zd = (pz - 0.32 * d2.sqrt()) as f32;
                    let idx = (ix as usize) * ny + (iy as usize);
                    if zd > hf[idx] {
                        hf[idx] = zd;
                    }
                }
            }
        }
    }

    // 3. Replicate fill empty cells up to 5 passes
    let w_k3 = [
        0.0625_f32, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625,
    ];
    let mut m_work = vec![0.0_f32; nx * ny];
    let mut v_work = vec![0.0_f32; nx * ny];
    for idx in 0..(nx * ny) {
        if hf[idx] > sentinel + 0.5 {
            m_work[idx] = 1.0;
            v_work[idx] = hf[idx];
        }
    }
    let mut m_next = m_work.clone();
    let mut v_next = v_work.clone();
    for _ in 0..5 {
        if m_work.iter().all(|&m| m > 0.5) {
            break;
        }
        for ix in 0..nx {
            for iy in 0..ny {
                let idx = ix * ny + iy;
                if m_work[idx] >= 0.5 {
                    continue;
                }
                let mut num = 0.0_f32;
                let mut den = 0.0_f32;
                let mut k = 0;
                for ox in -1isize..=1 {
                    let rx = (ix as isize + ox).clamp(0, (nx - 1) as isize) as usize;
                    for oy in -1isize..=1 {
                        let ry = (iy as isize + oy).clamp(0, (ny - 1) as isize) as usize;
                        let ridx = rx * ny + ry;
                        let w = w_k3[k];
                        num += w * v_work[ridx];
                        den += w * m_work[ridx];
                        k += 1;
                    }
                }
                if den > 1e-6 {
                    v_next[idx] = num / den;
                    m_next[idx] = 1.0;
                }
            }
        }
        m_work.copy_from_slice(&m_next);
        v_work.copy_from_slice(&v_next);
    }

    let mut vals = vec![z_floor as f32; nx * ny];
    for idx in 0..(nx * ny) {
        if m_work[idx] > 0.5 {
            vals[idx] = v_work[idx];
        }
    }

    // 4. 3x3 median spike clamp (smooth_passes=1)
    let mut vals_out = vals.clone();
    let mut pat = [0.0_f32; 9];
    for ix in 0..nx {
        for iy in 0..ny {
            let mut k = 0;
            for ox in -1isize..=1 {
                let rx = (ix as isize + ox).clamp(0, (nx - 1) as isize) as usize;
                for oy in -1isize..=1 {
                    let ry = (iy as isize + oy).clamp(0, (ny - 1) as isize) as usize;
                    pat[k] = vals[rx * ny + ry];
                    k += 1;
                }
            }
            let med = median9(&mut pat);
            let v = vals[ix * ny + iy].min(med + 0.0035).max(med - 0.0090);
            vals_out[ix * ny + iy] = v;
        }
    }

    let hx: Vec<f32> = linspace_f64(x0 + 0.5 * dx_h, x1 - 0.5 * dx_h, nx)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let hy: Vec<f32> = linspace_f64(y0 + 0.5 * dy_h, y1 - 0.5 * dy_h, ny)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    (vals_out, hx, hy)
}

// ============================================================================
// RustV2CoupledEngine
// ============================================================================

/// Pure-Rust coupled multi-physics GPU runner for PA12 v2 across all 5 terrains.
pub struct RustV2CoupledEngine {
    pub cfg: V2TerrainConfig,
    pub core: RustFusedGpuCore,
    pub stream: CudaStream,
    assets_dir: Option<PathBuf>,
    coupling: V2CouplingKernels,
    rig: V2RigGpuBuffers,
    telemetry: TerrainTelemetryGpu,
    backend: TerrainBackend,
    gpu_policy: Option<GpuV2PolicyRunner>,
    command_source: V2CommandSource,
    path_tracker: Option<PathTracker>,
    init_plate_x: [[f64; 7]; 12],
    path_cte_sum_m: f64,
    path_cte_max_m: f64,
    path_herr_sum_rad: f64,
    path_samples: usize,
    path_progress_pct: f64,
    path_arrived: bool,
    path_reanchored: bool,

    pub core_steps: usize,
    pub dt_tick: f64,
    pub sim_time_s: f64,
    pub init_mean_x: f64,
    pub init_tail_x: f64,
    pub z_surf0: f64,
    pub z_surf_med: f64,
    pub top_z0_dem: f64,
    last_mpm_finite: bool,

    pub active_steps_recorded: usize,
    pub min_head_clearance_mm: f64,
    pub min_tail_clearance_mm: f64,

    // Frame snapshots at control/video fps for servo/yaw actuation metrics & optional trajectory export
    servo_min: f64,
    servo_max: f64,
    max_cmd_yaw_deg: f64,
    max_actual_yaw_deg: f64,
    yaw_sq_sum_deg2: f64,
    yaw_samples: usize,
    traj_frames_x: Vec<f32>,
}

impl RustV2CoupledEngine {
    /// Construct and reset the complete coupled GPU engine for the requested terrain.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        assets_dir: Option<&Path>,
        cfg: V2TerrainConfig,
        policy_src: &V2PolicySource,
        max_duration_s: f64,
    ) -> Result<Self, String> {
        let mut topo = SerpWormV2Topology::load_or_default(assets_dir, cfg.rom_dt)
            .map_err(|e| e.to_string())?;
        // Apply exact `_init_v2_rig` inter_gap connector arm & overrides cleanly (already done in SerpWormV2Topology)
        topo.hw.dt = cfg.rom_dt;
        let core_steps = ((cfg.coupling_dt / cfg.rom_dt).round() as usize).max(1);
        let dt_tick = (core_steps as f64) * cfg.rom_dt;
        let max_steps = ((max_duration_s / dt_tick).ceil() as usize) + 64;

        let core = RustFusedGpuCore::new(Arc::clone(&rt), topo.clone(), cfg.batch, false)?;
        core.set_plate_com_offsets_scale(cfg.overhang_gravity_scale)?;
        let stream = rt.create_stream()?;
        let coupling = V2CouplingKernels::compile(&rt)?;
        let rig = V2RigGpuBuffers::new(&rt, &topo, &cfg, max_steps)?;

        let inset = 0.005;
        let (hf_nx, hf_ny) = match cfg.terrain_kind {
            V2TerrainKind::Grass => (cfg.soil_grid_dims.0, cfg.soil_grid_dims.1),
            _ => (cfg.mesh_hf_nx, cfg.mesh_hf_ny),
        };
        let telemetry = TerrainTelemetryGpu::new(
            Arc::clone(&rt),
            hf_nx,
            hf_ny,
            (cfg.bed_x_range.0 + inset, cfg.bed_x_range.1 - inset),
            (cfg.bed_y_range.0 + inset, cfg.bed_y_range.1 - inset),
            cfg.dx,
        )?;

        let backend = match cfg.terrain_kind {
            V2TerrainKind::Sand | V2TerrainKind::Soil | V2TerrainKind::Mud => {
                let name = format!("fg_mpm_v2_{}_f32", cfg.terrain_kind.as_str());
                TerrainBackend::Mpm(MpmTerrainState::new(&rt, &cfg, &name)?)
            }
            V2TerrainKind::Gravel => TerrainBackend::Dem(DemTerrainState::new(&rt, &cfg)?),
            V2TerrainKind::Grass => TerrainBackend::Grass(GrassTerrainState::new(&rt, &cfg)?),
        };

        let gpu_policy = match policy_src {
            V2PolicySource::OpenLoop => None,
            V2PolicySource::SwbFile(p) => Some(GpuV2PolicyRunner::from_swb_file(Arc::clone(&rt), p)?),
        };

        let mut engine = Self {
            cfg,
            core,
            stream,
            assets_dir: assets_dir.map(Path::to_path_buf),
            coupling,
            rig,
            telemetry,
            backend,
            gpu_policy,
            command_source: V2CommandSource::Default,
            path_tracker: None,
            init_plate_x: [[0.0; 7]; 12],
            path_cte_sum_m: 0.0,
            path_cte_max_m: 0.0,
            path_herr_sum_rad: 0.0,
            path_samples: 0,
            path_progress_pct: 0.0,
            path_arrived: false,
            path_reanchored: false,
            core_steps,
            dt_tick,
            sim_time_s: 0.0,
            init_mean_x: 0.0,
            init_tail_x: 0.0,
            z_surf0: 0.0,
            z_surf_med: 0.0,
            top_z0_dem: 0.0,
            last_mpm_finite: true,
            active_steps_recorded: 0,
            min_head_clearance_mm: f64::INFINITY,
            min_tail_clearance_mm: f64::INFINITY,
            servo_min: f64::INFINITY,
            servo_max: f64::NEG_INFINITY,
            max_cmd_yaw_deg: 0.0,
            max_actual_yaw_deg: 0.0,
            yaw_sq_sum_deg2: 0.0,
            yaw_samples: 0,
            traj_frames_x: Vec::new(),
        };
        engine.reset()?;
        Ok(engine)
    }

    fn launch_translate_nodes(&self, dx: f64, dy: f64, dz: f64) -> Result<(), String> {
        let mut b = self.cfg.batch as i32;
        let mut d = V2_TOTAL_NODES as i32;
        let mut dx_v = dx;
        let mut dy_v = dy;
        let mut dz_v = dz;
        let mut px = self.core.x_ptr();
        let mut args: [*mut c_void; 6] = [
            (&mut b as *mut i32).cast(),
            (&mut d as *mut i32).cast(),
            (&mut dx_v as *mut f64).cast(),
            (&mut dy_v as *mut f64).cast(),
            (&mut dz_v as *mut f64).cast(),
            (&mut px as *mut u64).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_translate,
                [1, 1, 1],
                [256, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    fn launch_build_wheels_boxes(&self, compute_aabb: bool) -> Result<(), String> {
        let mut b = self.cfg.batch as i32;
        let mut d = V2_TOTAL_NODES as i32;
        let mut p_mid = self.rig.d_wheel_mid_nids.device_ptr();
        let mut p_dw = self.rig.d_delta_w_loc.device_ptr();
        let mut p_bo = self.rig.d_box_local_off.device_ptr();
        let mut p_fbo = self.rig.d_front_box_off.device_ptr();
        let mut pad_b = self.rig.box_pad(&self.cfg);
        let mut comp_ab: i32 = if compute_aabb { 1 } else { 0 };
        let mut p_px = self.core.x_ptr();
        let mut p_pv = self.core.v_ptr();
        let mut p_wp = self.rig.d_wheel_poses_12.device_ptr();
        let mut p_bx = self.rig.d_body_x_24.device_ptr();
        let mut p_bv = self.rig.d_body_v_24.device_ptr();
        let mut p_bp = self.rig.d_box_p_14.device_ptr();
        let mut p_bq = self.rig.d_box_q_14.device_ptr();
        let mut p_ba = self.rig.d_box_aabb.device_ptr();
        let mut args: [*mut c_void; 16] = [
            (&mut b as *mut i32).cast(),
            (&mut d as *mut i32).cast(),
            (&mut p_px as *mut u64).cast(),
            (&mut p_pv as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
            (&mut p_dw as *mut u64).cast(),
            (&mut p_bo as *mut u64).cast(),
            (&mut p_fbo as *mut u64).cast(),
            (&mut pad_b as *mut f32).cast(),
            (&mut comp_ab as *mut i32).cast(),
            (&mut p_wp as *mut u64).cast(),
            (&mut p_bx as *mut u64).cast(),
            (&mut p_bv as *mut u64).cast(),
            (&mut p_bp as *mut u64).cast(),
            (&mut p_bq as *mut u64).cast(),
            (&mut p_ba as *mut u64).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_build_wheels_boxes,
                [self.cfg.batch as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    fn launch_build_strip_capsules(&self, dem_r_max: f32) -> Result<(), String> {
        let mut b = self.cfg.batch as i32;
        let mut d = V2_TOTAL_NODES as i32;
        let mut px = self.core.x_ptr();
        let mut p_kn = self.rig.d_strip_knot_ids.device_ptr();
        let mut p_oa = self.rig.d_clamp_off_a.device_ptr();
        let mut p_ob = self.rig.d_clamp_off_b.device_ptr();
        let mut pad_s = self.rig.strip_pad(&self.cfg, dem_r_max);
        let mut p_sca = self.rig.d_sc_a.device_ptr();
        let mut p_scb = self.rig.d_sc_b.device_ptr();
        let mut p_stab = self.rig.d_strip_aabb.device_ptr();
        let mut args: [*mut c_void; 10] = [
            (&mut b as *mut i32).cast(),
            (&mut d as *mut i32).cast(),
            (&mut px as *mut u64).cast(),
            (&mut p_kn as *mut u64).cast(),
            (&mut p_oa as *mut u64).cast(),
            (&mut p_ob as *mut u64).cast(),
            (&mut pad_s as *mut f32).cast(),
            (&mut p_sca as *mut u64).cast(),
            (&mut p_scb as *mut u64).cast(),
            (&mut p_stab as *mut u64).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_build_strip_caps,
                [self.cfg.batch as u32, 1, 1],
                [V2_NUM_STRIP_CAPSULES as u32, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    fn launch_build_grass_hull_capsules(&self) -> Result<(), String> {
        let mut b = self.cfg.batch as i32;
        let mut d = V2_TOTAL_NODES as i32;
        let mut px = self.core.x_ptr();
        let mut p_own = self.rig.d_grass_cap_owner.device_ptr();
        let mut p_al = self.rig.d_grass_cap_a_loc.device_ptr();
        let mut p_bl = self.rig.d_grass_cap_b_loc.device_ptr();
        let mut p_aw = self.rig.d_grass_cap_a_world.device_ptr();
        let mut p_bw = self.rig.d_grass_cap_b_world.device_ptr();
        let mut args: [*mut c_void; 8] = [
            (&mut b as *mut i32).cast(),
            (&mut d as *mut i32).cast(),
            (&mut px as *mut u64).cast(),
            (&mut p_own as *mut u64).cast(),
            (&mut p_al as *mut u64).cast(),
            (&mut p_bl as *mut u64).cast(),
            (&mut p_aw as *mut u64).cast(),
            (&mut p_bw as *mut u64).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_build_grass_caps,
                [self.cfg.batch as u32, 1, 1],
                [2, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    fn launch_transfer_and_apply_wrench(&self, active: bool, step_idx: i32) -> Result<(), String> {
        let mut b = self.cfg.batch as i32;
        let mut d = V2_TOTAL_NODES as i32;
        let mut dt_c = self.dt_tick;
        let mut fc = 120.0_f64;
        let mut tc = 12.0_f64;
        let mut mdl = 1.0_f64;
        // Raise from 12.0 rad/s (capped mid-plate pitch at 1.296 N*m vs torque_clip=12.0 N*m at dt_c=2ms)
        // to 120.0 rad/s (> worst mid-plate dw = 12.0 * 0.002 / 2.16e-4 = 111.11 rad/s).
        let mut mda = 120.0_f64;
        let mut ovh_scale = self.cfg.overhang_gravity_scale;
        let mut px = self.core.x_ptr();
        let mut pv = self.core.v_ptr();
        let mut pm = self.core.plate_masses_ptr();
        let mut pms = self.core.mass_scale_ptr();
        let mut ppi = self.core.plate_inertia_ptr();
        let mut pw24 = self.rig.d_wrench_24.device_ptr();
        let mut pwp = self.rig.d_wheel_poses_12.device_ptr();
        let mut act: i32 = if active { 1 } else { 0 };
        let mut s_idx = step_idx;
        let mut max_fz = self.rig.max_fz_steps as i32;
        let mut pcs = self.rig.d_clamp_stats_8.device_ptr();
        let mut pfz = self.rig.d_fz_trace.device_ptr();
        let mut bed_floor_z = match &self.backend {
            TerrainBackend::Mpm(_) => self.cfg.z_bottom,
            TerrainBackend::Dem(_) => self.cfg.bed_z_bottom,
            TerrainBackend::Grass(_) => self.cfg.soil_z0 - 0.035,
        };
        let mut wheel_r_m = self.core.topo.hw.wheel_radius;
        let mut p_cas = self.rig.d_caster_pts_loc.device_ptr();
        let mut p_hd = self.rig.d_head_pts_loc.device_ptr();
        let mut p_tl = self.rig.d_tail_pts_loc.device_ptr();
        let mut p_mh = self.rig.d_mid_hull_bot_loc.device_ptr();
        let mut gz_v = self.core.gravity_z;
        let mut per_plate_inertia: i32 = 1;
        let mut p_com = if self.cfg.overhang_gravity_scale != 0.0 {
            self.core.plate_com_offsets_ptr()
        } else {
            0
        };

        let mut args: [*mut c_void; 29] = [
            (&mut b as *mut i32).cast(),
            (&mut d as *mut i32).cast(),
            (&mut dt_c as *mut f64).cast(),
            (&mut fc as *mut f64).cast(),
            (&mut tc as *mut f64).cast(),
            (&mut mdl as *mut f64).cast(),
            (&mut mda as *mut f64).cast(),
            (&mut ovh_scale as *mut f64).cast(),
            (&mut px as *mut u64).cast(),
            (&mut pv as *mut u64).cast(),
            (&mut pm as *mut u64).cast(),
            (&mut pms as *mut u64).cast(),
            (&mut ppi as *mut u64).cast(),
            (&mut pw24 as *mut u64).cast(),
            (&mut pwp as *mut u64).cast(),
            (&mut act as *mut i32).cast(),
            (&mut s_idx as *mut i32).cast(),
            (&mut max_fz as *mut i32).cast(),
            (&mut pcs as *mut u64).cast(),
            (&mut pfz as *mut u64).cast(),
            (&mut bed_floor_z as *mut f64).cast(),
            (&mut wheel_r_m as *mut f64).cast(),
            (&mut p_cas as *mut u64).cast(),
            (&mut p_hd as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut p_mh as *mut u64).cast(),
            (&mut gz_v as *mut f64).cast(),
            (&mut per_plate_inertia as *mut i32).cast(),
            (&mut p_com as *mut u64).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_transfer_apply,
                [self.cfg.batch as u32, 1, 1],
                [V2_NUM_PLATES as u32, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    fn launch_accum_work(&self, reset_only: bool, active: bool) -> Result<(), String> {
        let mut d = V2_TOTAL_NODES as i32;
        let mut ro: i32 = if reset_only { 1 } else { 0 };
        let mut act: i32 = if active { 1 } else { 0 };
        let mut px = self.core.x_ptr();
        let mut psv = self.core.servo_ptr();
        let mut pten = self.core.tension_ptr();
        let mut pyt = self.core.last_yaw_torque_ptr();
        let mut p_psv = self.rig.d_prev_sv.device_ptr();
        let mut p_pyw = self.rig.d_prev_yw.device_ptr();
        let mut p_acc = self.rig.d_work_accum_4.device_ptr();
        let mut horn_r = self.core.topo.hw.horn_r;
        let mut guide_d = self.core.topo.hw.guide_d;
        let mut crank_i: i32 = if self.core.topo.hw.crank_mode { 1 } else { 0 };
        let mut args: [*mut c_void; 13] = [
            (&mut d as *mut i32).cast(),
            (&mut ro as *mut i32).cast(),
            (&mut act as *mut i32).cast(),
            (&mut px as *mut u64).cast(),
            (&mut psv as *mut u64).cast(),
            (&mut pten as *mut u64).cast(),
            (&mut pyt as *mut u64).cast(),
            (&mut p_psv as *mut u64).cast(),
            (&mut p_pyw as *mut u64).cast(),
            (&mut p_acc as *mut u64).cast(),
            (&mut horn_r as *mut f64).cast(),
            (&mut guide_d as *mut f64).cast(),
            (&mut crank_i as *mut i32).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_accum_work,
                [1, 1, 1],
                [V2_NUM_PLATES as u32, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    fn launch_open_loop_gait(&self) -> Result<(), String> {
        let c = &self.cfg;
        let hw = &self.core.topo.hw;
        let mut b = c.batch as i32;
        let mut t = self.sim_time_s;
        let mut settle = c.settle_s;
        let mut ramp = c.ramp_s;
        let mut ra = c.rope_amp_deg;
        let mut ya = c.yaw_amp_deg;
        let mut per = c.period_s;
        let mut rp = c.rope_phase_deg;
        let mut kpy = c.heading_kp_y;
        let mut kpp = c.heading_kp_psi;
        let mut slo = hw.servo_min_deg;
        let mut shi = hw.servo_max_deg;
        let mut sneu = hw.servo_neutral_deg;
        let mut p_wp = self.rig.d_wheel_poses_12.device_ptr();
        let mut p_tgt = self.core.target_ptr();
        let mut p_yw = self.core.yaw_tgt_ptr();
        let mut args: [*mut c_void; 16] = [
            (&mut b as *mut i32).cast(),
            (&mut t as *mut f64).cast(),
            (&mut settle as *mut f64).cast(),
            (&mut ramp as *mut f64).cast(),
            (&mut ra as *mut f64).cast(),
            (&mut ya as *mut f64).cast(),
            (&mut per as *mut f64).cast(),
            (&mut rp as *mut f64).cast(),
            (&mut kpy as *mut f64).cast(),
            (&mut kpp as *mut f64).cast(),
            (&mut slo as *mut f64).cast(),
            (&mut shi as *mut f64).cast(),
            (&mut sneu as *mut f64).cast(),
            (&mut p_wp as *mut u64).cast(),
            (&mut p_tgt as *mut u64).cast(),
            (&mut p_yw as *mut u64).cast(),
        ];
        unsafe {
            self.core.rt.launch_kernel(
                self.coupling.fn_gait_heading,
                [c.batch as u32, 1, 1],
                [V2_NUM_PLATES as u32, 1, 1],
                0,
                self.stream.raw(),
                &mut args,
            )
        }
    }

    /// Perform exact Python-matched initialization, terrain bed settle, zero-g 90° pre-settle (for RL policy),
    /// and ground elevation alignment.
    pub fn reset(&mut self) -> Result<(), String> {
        let stream_raw = self.stream.raw();
        self.core.reset_zero_state(stream_raw)?;

        let dx_align = 0.08 - self.core.topo.rest_x[0][0];
        self.launch_translate_nodes(dx_align, 0.0, 0.0)?;
        unsafe {
            self.core.rt.synchronize_stream(stream_raw)?;
        }

        // 1. Settle terrain bed and determine ground surface height z_surf0
        let z_surf0 = match &mut self.backend {
            TerrainBackend::Mpm(mpm) => {
                mpm.reset(&self.core.rt, stream_raw)?;
                if self.cfg.settle_mpm_ticks > 0 {
                    mpm.step(&self.cfg, self.dt_tick, self.cfg.settle_mpm_ticks, None, stream_raw)?;
                }
                unsafe {
                    self.core.rt.synchronize_stream(stream_raw)?;
                }
                let mut x_host = vec![0.0_f32; mpm.n_particles * 3];
                mpm.d_x.copy_to_host(&mut x_host)?;
                let mut plate_x_flat = [0.0_f64; 12 * 7];
                self.core.d_x_prefix_read(&mut plate_x_flat)?;
                let mut x_min = f64::INFINITY;
                let mut x_max = f64::NEG_INFINITY;
                for p in 0..12 {
                    let px = plate_x_flat[p * 7];
                    x_min = x_min.min(px);
                    x_max = x_max.max(px);
                }
                let x_lo = x_min - 0.18;
                let x_hi = x_max + 0.12;
                let mut foot_z = Vec::new();
                for i in 0..mpm.n_particles {
                    let px = x_host[i * 3] as f64;
                    let py = x_host[i * 3 + 1] as f64;
                    if px >= x_lo && px <= x_hi && py.abs() <= 0.12 {
                        foot_z.push(x_host[i * 3 + 2]);
                    }
                }
                quantile_sorted_f32(&mut foot_z, 0.985)
            }
            TerrainBackend::Dem(dem) => {
                dem.reset(&self.core.rt, stream_raw)?;
                if self.cfg.settle_dem_ticks > 0 {
                    dem.step(&self.cfg, self.dt_tick, self.cfg.settle_dem_ticks, None, stream_raw)?;
                }
                dem.zero_vels(&self.core.rt, stream_raw)?;
                unsafe {
                    self.core.rt.synchronize_stream(stream_raw)?;
                }
                let mut pos_settled = vec![0.0_f32; dem.d_x.size_bytes() / 4];
                let mut q_settled = vec![0.0_f32; dem.d_q.size_bytes() / 4];
                dem.d_x.copy_to_host(&mut pos_settled)?;
                dem.d_q.copy_to_host(&mut q_settled)?;
                dem.init_stone_pos = pos_settled.clone();
                dem.init_stone_q = q_settled;
                unsafe {
                    dem.d_init_pos.copy_from_device_async(&dem.d_x, dem.d_x.size_bytes(), stream_raw)?;
                    dem.d_init_q.copy_from_device_async(&dem.d_q, dem.d_q.size_bytes(), stream_raw)?;
                    self.core.rt.synchronize_stream(stream_raw)?;
                }

                let mut plate_x_flat = [0.0_f64; 12 * 7];
                self.core.d_x_prefix_read(&mut plate_x_flat)?;
                let mut x_min = f64::INFINITY;
                let mut x_max = f64::NEG_INFINITY;
                for p in 0..12 {
                    let px = plate_x_flat[p * 7];
                    x_min = x_min.min(px);
                    x_max = x_max.max(px);
                }
                let x_lo = x_min - 0.18;
                let x_hi = x_max + 0.12;
                let mut foot_top = Vec::new();
                for i in 0..dem.n_particles {
                    let px = pos_settled[i * 3] as f64;
                    let py = pos_settled[i * 3 + 1] as f64;
                    if px >= x_lo && px <= x_hi && py.abs() <= 0.12 {
                        foot_top.push(pos_settled[i * 3 + 2] + dem.radii_host[i]);
                    }
                }
                let zq = quantile_sorted_f32(&mut foot_top, 0.96);
                self.top_z0_dem = zq;
                zq
            }
            TerrainBackend::Grass(grass) => {
                grass.reset(&self.core.rt, &self.cfg, stream_raw)?;
                self.cfg.soil_z0
            }
        };
        self.z_surf0 = z_surf0;

        // 2. Policy 90° zero-gravity pre-settle OR open-loop rest height
        let cur_bot_z = if self.gpu_policy.is_some() {
            let neutral = self.core.topo.hw.servo_neutral_deg.to_radians();
            self.core.fill_servo_and_target(neutral, stream_raw)?;
            let g_bak = self.core.gravity_z;
            self.core.set_gravity_z(0.0);
            let n_iter = ((40.0 / (self.core_steps as f64)).round() as usize).max(1);
            unsafe {
                for _ in 0..n_iter {
                    self.core.step_captured_on_stream(self.core_steps, stream_raw)?;
                }
            }
            self.core.set_gravity_z(g_bak);
            unsafe {
                self.core.rt.synchronize_stream(stream_raw)?;
            }
            if self.core.is_failed()? {
                return Err("V2 pre-settle failed: solver reported numerical failure".into());
            }
            self.core.clear_post_presettle_state(stream_raw)?;
            self.launch_build_wheels_boxes(false)?;
            unsafe {
                self.core.rt.synchronize_stream(stream_raw)?;
            }
            let mut wp = [0.0_f32; 12 * 7];
            self.rig.d_wheel_poses_12.copy_to_host(&mut wp)?;
            let mut min_wz = f64::INFINITY;
            for i in 0..12 {
                min_wz = min_wz.min(wp[i * 7 + 2] as f64);
            }
            min_wz - self.core.topo.hw.wheel_radius
        } else {
            // Initialize open-loop servos/targets at calibrated neutral (90 deg -> 0 N preload).
            let neutral = self.core.topo.hw.servo_neutral_deg.to_radians();
            self.core.fill_servo_and_target(neutral, stream_raw)?;
            self.core.topo.rest_wheel_bot_z
        };

        let target_offset = match self.cfg.terrain_kind {
            V2TerrainKind::Sand | V2TerrainKind::Soil | V2TerrainKind::Mud => 0.0005,
            V2TerrainKind::Gravel | V2TerrainKind::Grass => 0.001,
        };
        let dz = z_surf0 + target_offset - cur_bot_z;
        self.launch_translate_nodes(0.0, 0.0, dz)?;
        unsafe {
            self.rig.d_wrench_24.zero_async(stream_raw)?;
            self.rig.d_clamp_stats_8.zero_async(stream_raw)?;
            self.rig.d_fz_trace.zero_async(stream_raw)?;
        }
        self.launch_build_wheels_boxes(false)?;
        self.launch_accum_work(true, false)?;
        unsafe {
            self.core.rt.synchronize_stream(stream_raw)?;
        }

        // Snapshot initial COM X & GPU-resident MPM surface heightfield
        self.last_mpm_finite = true;
        let (px, _pv, _servo) = self.core.download_env0_plates_and_servo(stream_raw)?;
        self.init_mean_x = px.iter().map(|r| r[0]).sum::<f64>() / 12.0;
        self.init_tail_x = px[0][0];
        if let TerrainBackend::Mpm(mpm) = &self.backend {
            let inset = 0.005;
            self.telemetry.build_mpm_heightfield(
                mpm.d_x.device_ptr(),
                mpm.d_v.device_ptr(),
                mpm.n_particles,
                (self.cfg.bed_x_range.0 + inset, self.cfg.bed_x_range.1 - inset),
                (self.cfg.bed_y_range.0 + inset, self.cfg.bed_y_range.1 - inset),
                self.cfg.z_bottom,
                self.cfg.z_top + 0.014,
                self.cfg.dx,
                true,
                stream_raw,
            )?;
            let mut hf0_host = vec![0.0_f32; self.telemetry.nx * self.telemetry.ny];
            unsafe {
                self.core.rt.synchronize_stream(stream_raw)?;
            }
            self.telemetry.d_hf_init.copy_to_host(&mut hf0_host)?;
            self.z_surf_med = quantile_sorted_f32(&mut hf0_host, 0.50);
            self.last_mpm_finite = self.telemetry.read_finite_flag(stream_raw)?;
        } else {
            self.z_surf_med = z_surf0;
        }

        if let Some(ctrl) = &mut self.gpu_policy {
            ctrl.reset_async(
                self.core.x_ptr(),
                self.core.v_ptr(),
                self.core.servo_ptr(),
                stream_raw,
            )?;
        }
        self.init_plate_x = px;
        self.apply_command_source()?;

        self.sim_time_s = 0.0;
        self.active_steps_recorded = 0;
        self.min_head_clearance_mm = f64::INFINITY;
        self.min_tail_clearance_mm = f64::INFINITY;
        self.servo_min = f64::INFINITY;
        self.servo_max = f64::NEG_INFINITY;
        self.max_cmd_yaw_deg = 0.0;
        self.max_actual_yaw_deg = 0.0;
        self.yaw_sq_sum_deg2 = 0.0;
        self.yaw_samples = 0;
        self.traj_frames_x.clear();
        Ok(())
    }

    /// Configure a constant velocity/yaw command or closed-loop `PathTracker` on the policy controller.
    pub fn set_command_source(&mut self, src: V2CommandSource) -> Result<(), String> {
        self.command_source = src;
        self.apply_command_source()
    }

    fn build_path_tracker_for_pose(
        src: &V2CommandSource,
        plate_x: &[[f64; 7]; 12],
    ) -> Result<Option<PathTracker>, String> {
        let V2CommandSource::PathFollow {
            path_name,
            amplitude_m,
            length_m,
            radius_m,
        } = src
        else {
            return Ok(None);
        };
        let mut tcfg = PathTrackerConfig::v2_default();
        let (pos0, _) =
            robot_pose_2d_12_ex(plate_x, tcfg.head_weight, tcfg.front_heading_weight);
        let path = match path_name.trim().to_ascii_lowercase().as_str() {
            "straight" => make_straight_path(*length_m, pos0[0], pos0[1], 0.01)?,
            "scurve" | "s_curve" => {
                make_scurve_path(*length_m, *amplitude_m, 1.0, pos0[0], pos0[1], 0.01)?
            }
            "uturn" | "u_turn" => {
                make_uturn_path(0.55, *radius_m, 1.0, pos0[0], pos0[1], 0.01)?
            }
            "circle" => {
                tcfg.stop_at_goal = false;
                make_circle_path(*radius_m, -1.0, pos0[0], pos0[1], 0.01)?
            }
            "figure8" | "figure_8" => {
                tcfg.stop_at_goal = false;
                make_figure8_path(*radius_m, pos0[0], pos0[1], 0.01)?
            }
            "z_path" | "zpath" => {
                make_z_path(0.55, 0.55, 0.65, 1.0, 0.22, pos0[0], pos0[1], 0.01)?
            }
            other => {
                return Err(format!(
                    "unknown path '{other}' (expected scurve|straight|uturn|circle|figure8|z_path)"
                ));
            }
        };
        let mut tr = PathTracker::new(path, tcfg);
        let _ = tr.step_from_plates_12_dt(plate_x, 0.02);
        tr.reset();
        Ok(Some(tr))
    }

    fn apply_command_source(&mut self) -> Result<(), String> {
        self.path_tracker = None;
        self.path_cte_sum_m = 0.0;
        self.path_cte_max_m = 0.0;
        self.path_herr_sum_rad = 0.0;
        self.path_samples = 0;
        self.path_progress_pct = 0.0;
        self.path_arrived = false;
        self.path_reanchored = false;
        let stream_raw = self.stream.raw();
        match &self.command_source {
            V2CommandSource::Default => {}
            V2CommandSource::ConstantCmd {
                vx_cmd,
                wz_cmd,
                stop_flag,
            } => {
                if let Some(ctrl) = &self.gpu_policy {
                    ctrl.set_command_async(*vx_cmd, *wz_cmd, *stop_flag, stream_raw)?;
                }
            }
            V2CommandSource::PathFollow { .. } => {
                let Some(mut tr) = Self::build_path_tracker_for_pose(&self.command_source, &self.init_plate_x)? else {
                    return Ok(());
                };
                let step_dt = self.gpu_policy.as_ref().map_or(0.02, |c| c.sensor_dt_s);
                let (cmd0, _) = tr.step_from_plates_12_dt(&self.init_plate_x, step_dt);
                tr.reset();
                if let Some(ctrl) = &self.gpu_policy {
                    ctrl.set_command_async(cmd0[0], cmd0[1], cmd0[2], stream_raw)?;
                }
                self.path_tracker = Some(tr);
            }
        }
        Ok(())
    }

    fn update_policy_for_tick(&mut self) -> Result<(), String> {
        let stream_raw = self.stream.raw();
        let is_path_follow = matches!(self.command_source, V2CommandSource::PathFollow { .. });
        if let Some(ctrl) = &mut self.gpu_policy {
            if is_path_follow && ctrl.needs_sensor_sync(self.dt_tick, self.sim_time_s, self.cfg.settle_s) {
                unsafe {
                    self.core.rt.synchronize_stream(stream_raw)?;
                }
                let mut plate_x_flat = [0.0_f64; 12 * 7];
                self.core.d_x_prefix_read(&mut plate_x_flat)?;
                let mut px = [[0.0_f64; 7]; 12];
                for p in 0..12 {
                    px[p].copy_from_slice(&plate_x_flat[p * 7..(p + 1) * 7]);
                }
                if self.sim_time_s >= self.cfg.settle_s && !self.path_reanchored {
                    if self.path_tracker.is_some() {
                        if let Some(reanchored) =
                            Self::build_path_tracker_for_pose(&self.command_source, &px)?
                        {
                            self.path_tracker = Some(reanchored);
                        }
                    }
                    self.path_reanchored = true;
                }
                let step_dt = ctrl.sensor_dt_s;
                if let Some(tr) = &mut self.path_tracker {
                    let (cmd, diag) = tr.step_from_plates_12_dt(&px, step_dt);
                    ctrl.set_command_async(cmd[0], cmd[1], cmd[2], stream_raw)?;
                    self.path_cte_sum_m += diag.cte_m.abs();
                    self.path_cte_max_m = self.path_cte_max_m.max(diag.cte_m.abs());
                    self.path_herr_sum_rad += diag.heading_err_rad.abs();
                    self.path_samples += 1;
                    self.path_progress_pct = diag.progress_pct;
                    self.path_arrived = diag.arrived;
                }
            }
            ctrl.step_tick_gpu(
                self.core.x_ptr(),
                self.core.v_ptr(),
                self.core.servo_ptr(),
                self.core.target_ptr(),
                self.core.yaw_tgt_ptr(),
                self.dt_tick,
                self.sim_time_s,
                self.cfg.settle_s,
                stream_raw,
            )?;
        } else {
            self.launch_open_loop_gait()?;
        }
        Ok(())
    }

    /// Advance `ticks` coupling steps (`dt_tick = coupling_dt`) on GPU.
    pub fn step_ticks(&mut self, ticks: usize) -> Result<(), String> {
        let stream_raw = self.stream.raw();
        for _ in 0..ticks {
            let dem_r_max = match &self.backend {
                TerrainBackend::Dem(d) => d.r_max,
                _ => 0.0,
            };
            let need_box_aabb = !matches!(self.backend, TerrainBackend::Dem(_));
            self.launch_build_wheels_boxes(need_box_aabb)?;
            self.update_policy_for_tick()?;
            self.launch_build_strip_capsules(dem_r_max)?;
            if matches!(self.backend, TerrainBackend::Grass(_)) {
                self.launch_build_grass_hull_capsules()?;
            }

            match &mut self.backend {
                TerrainBackend::Mpm(mpm) => mpm.step(&self.cfg, self.dt_tick, 1, Some(&self.rig), stream_raw)?,
                TerrainBackend::Dem(dem) => dem.step(&self.cfg, self.dt_tick, 1, Some(&self.rig), stream_raw)?,
                TerrainBackend::Grass(grass) => grass.step(&self.cfg, self.dt_tick, 1, &self.rig, stream_raw)?,
            }

            let next_t = self.sim_time_s + self.dt_tick;
            let active = next_t >= self.cfg.settle_s;
            let fz_idx = if active {
                let idx = self.active_steps_recorded as i32;
                self.active_steps_recorded += 1;
                idx
            } else {
                -1
            };

            self.launch_transfer_and_apply_wrench(active, fz_idx)?;
            unsafe {
                self.core.step_captured_on_stream(self.core_steps, stream_raw)?;
            }
            self.sim_time_s = next_t;
            self.launch_accum_work(false, active)?;
        }
        Ok(())
    }

    /// Sample actuation metrics and (when `sample_clearance` is set) head/tail terrain clearances at control/video frame rate.
    pub fn sample_frame_telemetry(&mut self, sample_clearance: bool, record_traj: bool) -> Result<(), String> {
        let stream_raw = self.stream.raw();
        let (px, _pv, servo) = self.core.download_env0_plates_and_servo(stream_raw)?;

        for &sv in &servo {
            self.servo_min = self.servo_min.min(sv);
            self.servo_max = self.servo_max.max(sv);
        }
        let mut yw = [0.0_f64; 5];
        self.core.download_yaw_tgt(&mut yw)?;
        for &y in &yw {
            self.max_cmd_yaw_deg = self.max_cmd_yaw_deg.max(y.abs().to_degrees());
        }
        let actual_yw = compute_actual_yaws_12(&px);
        for &ay in &actual_yw {
            let deg = ay.to_degrees();
            self.max_actual_yaw_deg = self.max_actual_yaw_deg.max(deg.abs());
            self.yaw_sq_sum_deg2 += deg * deg;
            self.yaw_samples += 1;
        }

        if sample_clearance {
            let (h_clr, t_clr) = match &self.backend {
                TerrainBackend::Mpm(mpm) => {
                    let inset = 0.005;
                    self.telemetry.build_mpm_heightfield(
                        mpm.d_x.device_ptr(),
                        mpm.d_v.device_ptr(),
                        mpm.n_particles,
                        (self.cfg.bed_x_range.0 + inset, self.cfg.bed_x_range.1 - inset),
                        (self.cfg.bed_y_range.0 + inset, self.cfg.bed_y_range.1 - inset),
                        self.cfg.z_bottom,
                        self.cfg.z_top + 0.014,
                        self.cfg.dx,
                        false,
                        stream_raw,
                    )?;
                    self.last_mpm_finite = self.telemetry.read_finite_flag(stream_raw)?;
                    self.telemetry.probe_hf_clearances(
                        self.core.x_ptr(),
                        self.rig.d_head_pts_loc.device_ptr(),
                        self.rig.d_tail_pts_loc.device_ptr(),
                        self.telemetry.d_hf_med.device_ptr(),
                        self.telemetry.nx,
                        self.telemetry.ny,
                        (self.telemetry.hx0, self.telemetry.hx1),
                        (self.telemetry.hy0, self.telemetry.hy1),
                        stream_raw,
                    )?
                }
                TerrainBackend::Dem(dem) => self.telemetry.probe_dem_clearances(
                    dem.n_particles,
                    dem.d_x.device_ptr(),
                    dem.d_radii.device_ptr(),
                    self.core.x_ptr(),
                    self.rig.d_head_pts_loc.device_ptr(),
                    self.rig.d_tail_pts_loc.device_ptr(),
                    self.top_z0_dem - 0.02,
                    stream_raw,
                )?,
                TerrainBackend::Grass(grass) => self.telemetry.probe_hf_clearances(
                    self.core.x_ptr(),
                    self.rig.d_head_pts_loc.device_ptr(),
                    self.rig.d_tail_pts_loc.device_ptr(),
                    grass.d_soil_z.device_ptr(),
                    grass.nx_s,
                    grass.ny_s,
                    (self.cfg.bed_x_range.0 as f32, self.cfg.bed_x_range.1 as f32),
                    (self.cfg.bed_y_range.0 as f32, self.cfg.bed_y_range.1 as f32),
                    stream_raw,
                )?,
            };

            self.min_head_clearance_mm = self.min_head_clearance_mm.min(h_clr);
            self.min_tail_clearance_mm = self.min_tail_clearance_mm.min(t_clr);
        }

        if record_traj {
            let full_x = self.core.download_full_x()?;
            self.traj_frames_x.extend(full_x.iter().map(|&v| v as f32));
        }
        Ok(())
    }

    fn resolve_assets_dir(&self) -> Result<PathBuf, String> {
        if let Some(p) = &self.assets_dir {
            if p.join("manifest.json").is_file() {
                return Ok(p.clone());
            }
        }
        for cand in [
            "assets/cad/meshes/integrated_head_v2",
            "serpworm-rl/assets/cad/meshes/integrated_head_v2",
            "../assets/cad/meshes/integrated_head_v2",
            "../../assets/cad/meshes/integrated_head_v2",
            "../../../assets/cad/meshes/integrated_head_v2",
        ] {
            let p = PathBuf::from(cand);
            if p.join("manifest.json").is_file() {
                return Ok(p);
            }
        }
        Err("could not locate assets/cad/meshes/integrated_head_v2/manifest.json for CUDA renderer".into())
    }

    /// Run a complete episode of `duration_s` at `fps` cadence and return telemetry summary.
    pub fn run_episode(
        &mut self,
        duration_s: f64,
        fps: f64,
        record_traj: bool,
    ) -> Result<V2TerrainSummary, String> {
        self.run_episode_with_render(duration_s, fps, record_traj, None)
    }

    /// Run a complete episode with optional zero-Python pure-CUDA MP4 & PNG keyframe rendering.
    pub fn run_episode_with_render(
        &mut self,
        duration_s: f64,
        fps: f64,
        record_traj: bool,
        render_cfg: Option<V2RenderConfig>,
    ) -> Result<V2TerrainSummary, String> {
        let t0 = Instant::now();
        let n_frames = ((duration_s * fps).round() as usize).max(2);
        let ticks_per_frame = (((1.0 / fps) / self.dt_tick).round() as usize).max(1);

        let mut renderer = if let Some(rc) = render_cfg {
            let assets_path = self.resolve_assets_dir()?;
            Some(V2CudaRenderer::new(
                Arc::clone(&self.core.rt),
                &assets_path,
                &self.core.topo.strip_nodes,
                rc,
                fps,
            )?)
        } else {
            None
        };

        let mut path_xy: Vec<[f32; 2]> = self
            .path_tracker
            .as_ref()
            .map(|tr| {
                let wps = &tr.path.waypoints;
                let stride = (wps.len() / 160).max(1);
                wps.iter()
                    .step_by(stride)
                    .map(|p| [p[0] as f32, p[1] as f32])
                    .collect()
            })
            .unwrap_or_default();
        let mut path_xy_reanchored = self.path_reanchored;
        let mut trail_xy: Vec<[f32; 2]> = Vec::with_capacity(n_frames);
        let mut prev_mean_x = self.init_mean_x;
        let stream_raw = self.stream.raw();
        let terrain_id = match self.cfg.terrain_kind {
            V2TerrainKind::Sand => 0,
            V2TerrainKind::Soil => 1,
            V2TerrainKind::Mud => 2,
            V2TerrainKind::Gravel => 3,
            V2TerrainKind::Grass => 4,
        };

        for fi in 0..n_frames {
            if fi > 0 {
                self.step_ticks(ticks_per_frame)?;
                if self.path_reanchored && !path_xy_reanchored {
                    path_xy_reanchored = true;
                    path_xy = self
                        .path_tracker
                        .as_ref()
                        .map(|tr| {
                            let wps = &tr.path.waypoints;
                            let stride = (wps.len() / 160).max(1);
                            wps.iter()
                                .step_by(stride)
                                .map(|p| [p[0] as f32, p[1] as f32])
                                .collect()
                        })
                        .unwrap_or_default();
                }
            }
            let do_clr = (fi % 15 == 0) || (fi == n_frames - 1);
            self.sample_frame_telemetry(do_clr, record_traj)?;

            if let Some(ren) = &mut renderer {
                // Ensure MPM heightfield matches live GPU particles every rendered frame.
                if let TerrainBackend::Mpm(mpm) = &self.backend {
                    if !do_clr {
                        let inset = 0.005;
                        self.telemetry.build_mpm_heightfield(
                            mpm.d_x.device_ptr(),
                            mpm.d_v.device_ptr(),
                            mpm.n_particles,
                            (self.cfg.bed_x_range.0 + inset, self.cfg.bed_x_range.1 - inset),
                            (self.cfg.bed_y_range.0 + inset, self.cfg.bed_y_range.1 - inset),
                            self.cfg.z_bottom,
                            self.cfg.z_top + 0.014,
                            self.cfg.dx,
                            false,
                            stream_raw,
                        )?;
                    }
                }

                let mut plate_flat = [0.0_f64; 12 * 7];
                self.core.d_x_prefix_read(&mut plate_flat)?;
                let mut plate_centers = [[0.0_f64; 3]; 12];
                let mut mean_x = 0.0_f64;
                let mut mean_y = 0.0_f64;
                for p in 0..12 {
                    plate_centers[p] = [plate_flat[p * 7], plate_flat[p * 7 + 1], plate_flat[p * 7 + 2]];
                    mean_x += plate_centers[p][0];
                    mean_y += plate_centers[p][1];
                }
                mean_x /= 12.0;
                mean_y /= 12.0;
                if fi % 2 == 0 || fi + 1 == n_frames {
                    if trail_xy.len() < 160 {
                        trail_xy.push([mean_x as f32, mean_y as f32]);
                    }
                }
                let dist_m = self.init_mean_x - mean_x;
                let spd_cm_s = if fi > 0 {
                    (prev_mean_x - mean_x) * fps * 100.0
                } else {
                    0.0
                };
                prev_mean_x = mean_x;

                let (z_rest, hf_cur, hf_init, hf_nx, hf_ny, hx0, hx1, hy0, hy1, n_stones, sx_p, sq_p, sr_p, n_blades, gm, rxy_p, bl_p, dp_p, sz_p) =
                    match &self.backend {
                        TerrainBackend::Mpm(_) => (
                            self.z_surf_med as f32,
                            self.telemetry.d_hf.device_ptr(),
                            self.telemetry.d_hf_init.device_ptr(),
                            self.telemetry.nx as i32,
                            self.telemetry.ny as i32,
                            self.telemetry.hx0,
                            self.telemetry.hx1,
                            self.telemetry.hy0,
                            self.telemetry.hy1,
                            0i32, 0u64, 0u64, 0u64,
                            0i32, 0i32, 0u64, 0u64, 0u64, 0u64,
                        ),
                        TerrainBackend::Dem(dem) => (
                            (self.top_z0_dem - 0.006) as f32,
                            0u64, 0u64, 0i32, 0i32,
                            self.cfg.bed_x_range.0 as f32,
                            self.cfg.bed_x_range.1 as f32,
                            self.cfg.bed_y_range.0 as f32,
                            self.cfg.bed_y_range.1 as f32,
                            dem.n_particles as i32,
                            dem.d_x.device_ptr(),
                            dem.d_q.device_ptr(),
                            dem.d_radii.device_ptr(),
                            0i32, 0i32, 0u64, 0u64, 0u64, 0u64,
                        ),
                        TerrainBackend::Grass(grass) => (
                            self.cfg.soil_z0 as f32,
                            grass.d_soil_z.device_ptr(),
                            0u64,
                            grass.nx_s as i32,
                            grass.ny_s as i32,
                            self.cfg.bed_x_range.0 as f32,
                            self.cfg.bed_x_range.1 as f32,
                            self.cfg.bed_y_range.0 as f32,
                            self.cfg.bed_y_range.1 as f32,
                            0i32, 0u64, 0u64, 0u64,
                            grass.n_blades as i32,
                            grass.m_seg as i32,
                            grass.d_root_xy.device_ptr(),
                            grass.d_blade_len.device_ptr(),
                            grass.d_dpsi.device_ptr(),
                            grass.d_soil_z.device_ptr(),
                        ),
                    };

                let trail_slice: &[[f32; 2]] = if path_xy.len() >= 2 { &trail_xy } else { &[] };
                let inp = V2RenderFrameInput {
                    terrain_kind: terrain_id,
                    z_rest,
                    sim_time_s: self.sim_time_s,
                    dist_m,
                    speed_cm_s: spd_cm_s,
                    core_x_ptr: self.core.x_ptr(),
                    wheel_poses_ptr: self.rig.d_wheel_poses_12.device_ptr(),
                    plate_centers_xy: &plate_centers,
                    hf_cur_ptr: hf_cur,
                    hf_init_ptr: hf_init,
                    hf_nx,
                    hf_ny,
                    hx0,
                    hx1,
                    hy0,
                    hy1,
                    n_stones,
                    stone_x_ptr: sx_p,
                    stone_q_ptr: sq_p,
                    stone_r_ptr: sr_p,
                    n_blades,
                    grass_m_seg: gm,
                    grass_root_xy_ptr: rxy_p,
                    grass_blade_len_ptr: bl_p,
                    grass_dpsi_ptr: dp_p,
                    grass_soil_z_ptr: sz_p,
                    path_xy: &path_xy,
                    trail_xy: trail_slice,
                };
                ren.render_frame(&inp, fi, n_frames, stream_raw)?;
            }
        }
        unsafe {
            self.core.rt.synchronize_stream(stream_raw)?;
        }
        if let Some(ren) = renderer {
            let n_ren = ren.frames_rendered.max(1);
            let avg_ms = ren.total_render_ms / (n_ren as f64);
            let enc = ren.finish()?.unwrap_or("none");
            eprintln!(
                "[Rust Render] {:6} | frames={} | avg={:.1} ms/frame | enc={}",
                self.cfg.terrain_kind.as_str(),
                n_ren,
                avg_ms,
                enc
            );
        }
        let wall_time_s = t0.elapsed().as_secs_f64();
        self.summary(wall_time_s)
    }

    /// Export recorded trajectory frames (`[F, 348, 7]` f32) into a compact pure binary `.fgtraj` file.
    pub fn export_fgtraj(&self, path: &Path) -> Result<(), String> {
        let n_frames = self.traj_frames_x.len() / (V2_TOTAL_NODES * 7);
        let mut f = File::create(path).map_err(|e| format!("create fgtraj: {e}"))?;
        f.write_all(b"FGTRAJ1\0").map_err(|e| e.to_string())?;
        f.write_all(&(n_frames as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&(V2_TOTAL_NODES as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.traj_frames_x.as_ptr().cast::<u8>(),
                self.traj_frames_x.len() * std::mem::size_of::<f32>(),
            )
        };
        f.write_all(bytes).map_err(|e| e.to_string())
    }

    /// Compute full parity-matched episode summary.
    pub fn summary(&mut self, wall_time_s: f64) -> Result<V2TerrainSummary, String> {
        if self.min_head_clearance_mm.is_infinite() {
            self.sample_frame_telemetry(true, false)?;
        }

        unsafe {
            self.core.rt.synchronize_stream(self.stream.raw())?;
        }
        let mut clamp_arr = [0.0_f64; 8];
        self.rig.d_clamp_stats_8.copy_to_host(&mut clamp_arr)?;
        let clamp_stats = V2ClampStats {
            n_force_clamped: clamp_arr[0],
            n_torque_clamped: clamp_arr[1],
            n_dv_clamped: clamp_arr[2],
            n_dw_clamped: clamp_arr[3],
            raw_force_l2: clamp_arr[4],
            applied_force_l2: clamp_arr[5],
            raw_impulse_l2: clamp_arr[6],
            applied_impulse_l2: clamp_arr[7],
        };

        let mut work_arr = [0.0_f64; 4];
        self.rig.d_work_accum_4.copy_to_host(&mut work_arr)?;
        let work_ten = work_arr[0];
        let work_yaw = work_arr[1];
        let work_tot = work_ten + work_yaw;
        let mean_up_z = if work_arr[3] > 0.0 {
            work_arr[2] / work_arr[3]
        } else {
            1.0
        };

        let n_fz = self.active_steps_recorded.min(self.rig.max_fz_steps);
        let mut fz_vec = vec![0.0_f64; n_fz];
        if n_fz > 0 {
            self.rig.d_fz_trace.copy_to_host(&mut fz_vec)?;
        }
        let mean_fz = if n_fz > 0 {
            fz_vec.iter().sum::<f64>() / (n_fz as f64)
        } else {
            0.0
        };
        let fz_std = if n_fz > 0 {
            let var = fz_vec
                .iter()
                .map(|&v| {
                    let d = v - mean_fz;
                    d * d
                })
                .sum::<f64>()
                / (n_fz as f64);
            var.sqrt()
        } else {
            0.0
        };

        let (px, _, _) = self.core.download_env0_plates_and_servo(self.stream.raw())?;
        let mean_x_end: f64 = px.iter().map(|r| r[0]).sum::<f64>() / 12.0;
        let mean_y_end_mm: f64 = px.iter().map(|r| r[1]).sum::<f64>() / 12.0 * 1000.0;
        let dist_m = self.init_mean_x - mean_x_end;

        let weight_n = self.core.live_weight_n()?;
        let active_s = (self.active_steps_recorded as f64) * self.dt_tick;
        let denom = (weight_n * dist_m.max(0.05)).max(1e-4);

        let full_x = self.core.download_full_x()?;
        let core_finite = full_x.iter().all(|v| v.is_finite()) && !self.core.is_failed()?;

        let mut summary = V2TerrainSummary {
            robot_model: "integrated_head_v2".into(),
            terrain_type: self.cfg.terrain_kind.as_str().into(),
            ground_contact: self.core.ground_contact,
            num_segments: V2_NUM_SEGMENTS,
            num_plates: V2_NUM_PLATES,
            duration_s: self.sim_time_s,
            robot_weight_n: weight_n,
            mean_total_fz_n: mean_fz,
            fz_std_n: fz_std,
            fz_rel_err: (mean_fz - weight_n).abs() / weight_n.max(1e-6),
            forward_distance_m: dist_m,
            mean_up_z,
            mean_y_mm: mean_y_end_mm,
            min_head_clearance_mm: self.min_head_clearance_mm,
            min_tail_clearance_mm: self.min_tail_clearance_mm,
            clamp_stats,
            finite: core_finite,
            control_mode: if self.gpu_policy.is_some() {
                "rl_min_cot".into()
            } else {
                "open_loop".into()
            },
            work_tendon_j: work_ten,
            work_yaw_j: work_yaw,
            work_total_j: work_tot,
            mean_power_w: work_tot / active_s.max(1e-4),
            cot: work_tot / denom,
            cot_tendon: work_ten / denom,
            cot_yaw: work_yaw / denom,
            servo_span_deg: if self.servo_max > self.servo_min {
                (self.servo_max - self.servo_min).to_degrees()
            } else {
                0.0
            },
            max_cmd_yaw_deg: self.max_cmd_yaw_deg,
            max_actual_yaw_deg: self.max_actual_yaw_deg,
            yaw_rms_deg: if self.yaw_samples > 0 {
                (self.yaw_sq_sum_deg2 / (self.yaw_samples as f64)).sqrt()
            } else {
                0.0
            },
            wall_time_s,
            zero_python: true,
            n_particles: None,
            cohesion_pa: None,
            cohesion_hencky: None,
            rut_depth_mm: None,
            n_stones: None,
            n_stones_moved_gt_5mm: None,
            mean_stone_rot_deg: None,
            n_blades: None,
            wheel_track_bend_deg: None,
            wake_elastic_recovery_pct: None,
            path_tracking: self.path_tracker.as_ref().map(|tr| {
                let denom_s = (self.path_samples.max(1)) as f64;
                V2PathTrackingSummary {
                    path_name: tr.path.name.clone(),
                    path_cte_mean_cm: (self.path_cte_sum_m / denom_s) * 100.0,
                    path_cte_max_cm: self.path_cte_max_m * 100.0,
                    path_heading_err_deg: (self.path_herr_sum_rad / denom_s).to_degrees(),
                    path_progress_pct: self.path_progress_pct,
                    path_arrived: self.path_arrived,
                }
            }),
        };

        let stream_raw = self.stream.raw();
        match &self.backend {
            TerrainBackend::Mpm(mpm) => {
                summary.finite = summary.finite && self.last_mpm_finite;
                let rut_mm = self.telemetry.compute_mpm_rut_depth_mm(
                    self.init_tail_x,
                    self.core.x_ptr(),
                    stream_raw,
                )?;
                summary.n_particles = Some(mpm.n_particles);
                summary.cohesion_pa = Some(self.cfg.cohesion_pa);
                summary.cohesion_hencky = Some(mpm.cohesion);
                summary.rut_depth_mm = Some(rut_mm);
            }
            TerrainBackend::Dem(dem) => {
                let (moved_5mm, mean_rot_deg, dem_finite) = self.telemetry.compute_dem_motion_stats(
                    dem.n_particles,
                    dem.d_x.device_ptr(),
                    dem.d_v.device_ptr(),
                    dem.d_q.device_ptr(),
                    dem.d_init_pos.device_ptr(),
                    dem.d_init_q.device_ptr(),
                    stream_raw,
                )?;
                summary.finite = summary.finite && dem_finite;
                summary.n_stones = Some(dem.n_particles);
                summary.n_stones_moved_gt_5mm = Some(moved_5mm);
                summary.mean_stone_rot_deg = Some(mean_rot_deg);
            }
            TerrainBackend::Grass(grass) => {
                let mut dpsi = vec![0.0_f32; grass.n_blades * grass.m_seg * 2];
                grass.d_dpsi.copy_to_host(&mut dpsi)?;
                let grass_finite = dpsi.iter().all(|v| v.is_finite());
                summary.finite = summary.finite && grass_finite;

                let x_robot_min = px.iter().map(|r| r[0]).fold(f64::INFINITY, f64::min) - 0.04;
                let x_robot_max = px.iter().map(|r| r[0]).fold(f64::NEG_INFINITY, f64::max) + 0.04;
                let x_start_tail = self.init_tail_x;

                let mut sum_und = 0.0_f64;
                let mut n_und = 0usize;
                let mut sum_w_und = 0.0_f64;
                let mut n_w_und = 0usize;
                let mut sum_tilt_und = 0.0_f64;
                let mut sum_w_wake = 0.0_f64;
                let mut n_w_wake = 0usize;

                for i in 0..grass.n_blades {
                    let rx = grass.root_xy_host[i * 2] as f64;
                    let ry = grass.root_xy_host[i * 2 + 1] as f64;
                    let mut cum_x = 0.0_f64;
                    let mut cum_y = 0.0_f64;
                    let mut dz_sum = 0.0_f64;
                    for k in 0..grass.m_seg {
                        let base = (i * grass.m_seg + k) * 2;
                        cum_x += dpsi[base] as f64;
                        cum_y += dpsi[base + 1] as f64;
                        let phi = (cum_x * cum_x + cum_y * cum_y).sqrt();
                        dz_sum += phi.cos();
                    }
                    let hr = (dz_sum / (grass.m_seg as f64)).clamp(0.0, 1.0);
                    let tilt_deg = hr.clamp(-1.0, 1.0).acos().to_degrees();

                    let ary = ry.abs();
                    if ary >= 0.14 {
                        sum_und += hr;
                        n_und += 1;
                    }
                    let in_lane = ary >= 0.012 && ary <= 0.046;
                    if in_lane && rx >= x_robot_min && rx <= x_robot_max {
                        sum_w_und += hr;
                        sum_tilt_und += tilt_deg;
                        n_w_und += 1;
                    }
                    if in_lane && rx > x_robot_max + 0.03 && rx <= x_start_tail {
                        sum_w_wake += hr;
                        n_w_wake += 1;
                    }
                }
                let h_und = if n_und > 0 { sum_und / (n_und as f64) } else { 0.98 };
                let h_w_und = if n_w_und > 0 { sum_w_und / (n_w_und as f64) } else { 0.5 };
                let h_w_wake = if n_w_wake > 0 { sum_w_wake / (n_w_wake as f64) } else { h_und };
                let wheel_bend = if n_w_und > 0 { sum_tilt_und / (n_w_und as f64) } else { 0.0 };
                let rec = 100.0 * (h_w_wake - h_w_und).max(0.0) / (h_und - h_w_und).max(1e-4);

                summary.n_blades = Some(grass.n_blades);
                summary.wheel_track_bend_deg = Some(wheel_bend);
                summary.wake_elastic_recovery_pct = Some(rec.min(100.0));
            }
        }

        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v2_terrain_presets_and_prng_determinism() {
        let s = V2TerrainConfig::preset(V2TerrainKind::Sand);
        assert_eq!(s.substeps, 12);
        assert!((s.wheel_half_extents[0] - 0.0115).abs() < 1e-6);
        assert!((s.wheel_half_extents[2] - 0.0115).abs() < 1e-6);
        assert!((s.strip_capsule_radius_m - 0.0015).abs() < 1e-6);
        assert!(s.aniso_mu[0] > 0.02 && s.aniso_mu[0] < 0.10 && s.aniso_mu[2] >= 0.88);
        for k in [
            V2TerrainKind::Sand,
            V2TerrainKind::Soil,
            V2TerrainKind::Mud,
            V2TerrainKind::Gravel,
            V2TerrainKind::Grass,
        ] {
            let p = V2TerrainConfig::preset(k);
            assert!((p.wheel_half_extents[0] - 0.0115).abs() < 1e-6);
            assert!((p.wheel_half_extents[2] - 0.0115).abs() < 1e-6);
            assert!(p.aniso_mu[2] >= p.aniso_mu[1], "mu_lat < mu_rev on {k:?}");
            assert!(p.aniso_mu[0] >= 0.02 && p.aniso_mu[0] < 0.10, "aniso_mu[0] out of mechanical rolling range on {k:?}: {}", p.aniso_mu[0]);
        }
        let g_cfg = V2TerrainConfig::preset(V2TerrainKind::Gravel);
        assert_eq!(g_cfg.n_layers, 2);
        let pts = make_sculpted_sand_bed(s.bed_x_range, s.bed_y_range, s.z_bottom + 0.001, s.z_top, s.dx, 0.42, 11);
        assert!(pts.len() / 3 > 10000);
        let (gp, gr) = make_v2_gravel_bed(&g_cfg);
        assert_eq!(gp.len() / 3, gr.len());
        let grs = V2TerrainConfig::preset(V2TerrainKind::Grass);
        let m = make_grass_meadow_layout(&grs);
        assert_eq!(m.n_blades, 10200);
    }

    #[test]
    fn test_terrain_telemetry_gpu_vs_cpu_parity() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(_) => return,
        };
        let nx = 64usize;
        let ny = 24usize;
        let xr = (-0.8_f64, 0.2_f64);
        let yr = (-0.2_f64, 0.2_f64);
        let dx = 0.0125_f64;
        let pts = make_sculpted_sand_bed(xr, yr, -0.04, 0.002, dx, 0.30, 77);
        let n_p = pts.len() / 3;
        let vels = vec![0.0_f32; pts.len()];

        let (cpu_hf, _, _) = compute_clean_sand_hf(&pts, &vels, nx, ny, xr, yr, -0.068, 0.016, dx);

        let tel = TerrainTelemetryGpu::new(Arc::clone(&rt), nx, ny, xr, yr, dx)
            .expect("init TerrainTelemetryGpu");
        let d_x = rt.alloc_slice(&pts).expect("alloc x");
        let d_v = rt.alloc_slice(&vels).expect("alloc v");
        let stream = rt.create_stream().expect("stream");
        tel.build_mpm_heightfield(
            d_x.device_ptr(),
            d_v.device_ptr(),
            n_p,
            xr,
            yr,
            -0.068,
            0.016,
            dx,
            true,
            stream.raw(),
        )
        .expect("build gpu hf");
        assert!(tel.read_finite_flag(stream.raw()).expect("finite flag"));
        let mut gpu_hf = vec![0.0_f32; nx * ny];
        tel.d_hf.copy_to_host(&mut gpu_hf).expect("read gpu hf");
        let max_err_mm = cpu_hf
            .iter()
            .zip(gpu_hf.iter())
            .map(|(a, b)| (a - b).abs() * 1000.0)
            .fold(0.0_f32, f32::max);
        assert!(
            max_err_mm < 0.5,
            "GPU vs CPU heightfield max_err_mm={max_err_mm:.4} >= 0.5 mm"
        );
    }

    #[test]
    fn test_gpu_policy_runner_vs_cpu_parity() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(_) => return,
        };
        let swb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../runs/v2_rl_multiterrain_track_v3_full_dr/best_v2_track_full_dr.swb");
        assert!(
            swb_path.is_file(),
            "missing v3 SWB for parity test: {}",
            swb_path.display()
        );
        let mut gpu = GpuV2PolicyRunner::from_swb_file(Arc::clone(&rt), &swb_path)
            .expect("init GpuV2PolicyRunner");
        let mut cpu = serpworm_deploy_rs::V2PolicyController::from_swb_file(&swb_path)
            .expect("init cpu V2PolicyController");
        let h = gpu.meta.history_len;
        let f = gpu.meta.frame_size;
        let mut obs_seq = vec![0.0_f32; h * f];
        for (i, v) in obs_seq.iter_mut().enumerate() {
            *v = ((i as f32) * 0.173).sin() * 0.35;
        }
        let stream = rt.create_stream().expect("stream");
        let (gpu_act, gpu_est) = gpu
            .infer_history_raw(&obs_seq, stream.raw())
            .expect("gpu infer");
        let out = cpu.infer_raw_history(&obs_seq).expect("cpu infer");
        let max_act_diff = gpu_act
            .iter()
            .zip(out.action[..out.action_len].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_est_diff = gpu_est
            .iter()
            .zip(out.est[..out.est_len].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_act_diff < 1e-4 && max_est_diff < 1e-4,
            "GPU vs CPU policy mismatch: max_act_diff={max_act_diff:.3e}, max_est_diff={max_est_diff:.3e}"
        );

        // Multi-tick observation/target parity (zero drift between GPU kernel and CPU V2PolicyController)
        let mut plate_x = [[0.0_f64; 7]; 12];
        let mut plate_v = [[0.0_f64; 6]; 12];
        let mut servo = [gpu.ten_neutral; 12];
        for p in 0..12 {
            plate_x[p][0] = -(p as f64) * 0.08;
            plate_x[p][6] = 1.0;
            plate_v[p][5] = 0.05 * ((p as f64) * 0.4).sin();
            servo[p] = gpu.ten_neutral + 0.08 * ((p as f64) * 0.7).cos();
        }
        let mut x_flat = vec![0.0_f64; 12 * 7];
        let mut v_flat = vec![0.0_f64; 12 * 6];
        for p in 0..12 {
            x_flat[p * 7..(p + 1) * 7].copy_from_slice(&plate_x[p]);
            v_flat[p * 6..(p + 1) * 6].copy_from_slice(&plate_v[p]);
        }
        let d_x = rt.alloc_slice(&x_flat).expect("alloc x");
        let d_v = rt.alloc_slice(&v_flat).expect("alloc v");
        let d_sv = rt.alloc_slice(&servo).expect("alloc sv");
        let mut cpu_tgt = [gpu.ten_neutral; 12];
        let mut cpu_yaw = [0.0_f64; 5];
        let d_tgt = rt.alloc_slice(&cpu_tgt).expect("alloc tgt");
        let d_yaw = rt.alloc_slice(&cpu_yaw).expect("alloc yaw");
        gpu.reset_async(d_x.device_ptr(), d_v.device_ptr(), d_sv.device_ptr(), stream.raw())
            .expect("gpu reset");
        cpu.reset(&plate_x, &plate_v, &servo);
        gpu.set_command_async(0.18, 0.05, 0.0, stream.raw()).expect("gpu cmd");
        cpu.set_command(0.18, 0.05, 0.0);
        gpu.servo_slew_rad_s = cpu.effective_servo_slew_rad_s();
        gpu.yaw_slew_rad_s = cpu.effective_yaw_slew_rad_s();
        for tick in 0..80 {
            let t_s = 0.20 + (tick as f64) * 0.002;
            gpu.step_tick_gpu(
                d_x.device_ptr(), d_v.device_ptr(), d_sv.device_ptr(),
                d_tgt.device_ptr(), d_yaw.device_ptr(),
                0.002, t_s, 0.14, stream.raw(),
            )
            .expect("gpu tick");
            cpu.step_tick(
                &plate_x, &plate_v, &servo,
                &mut cpu_tgt, &mut cpu_yaw,
                0.002, t_s, 0.14,
            );
        }
        unsafe { rt.synchronize_stream(stream.raw()).expect("sync"); }
        let mut gpu_tgt = [0.0_f64; 12];
        let mut gpu_yaw = [0.0_f64; 5];
        d_tgt.copy_to_host(&mut gpu_tgt).expect("read gpu tgt");
        d_yaw.copy_to_host(&mut gpu_yaw).expect("read gpu yaw");
        let max_tgt_diff = gpu_tgt.iter().zip(cpu_tgt.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        let max_yaw_diff = gpu_yaw.iter().zip(cpu_yaw.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(
            max_tgt_diff < 1e-4 && max_yaw_diff < 1e-4,
            "multi-tick GPU vs CPU target mismatch: max_tgt_diff={max_tgt_diff:.3e}, max_yaw_diff={max_yaw_diff:.3e}"
        );
    }
}
