//! `fg-ffi`: Zero-dependency pure-Rust C-ABI (`cdylib`) bridge for `flexgraph-rs`.
//!
//! Exposes two opaque handle families for zero-friction Python `ctypes` / C / C++ integration:
//! 1. **Single-environment handle** (`FgWorldHandle` / `FgSimHandle`):
//!    - `fg_world_create_from_json`, `fg_world_create_from_yaml`, `fg_world_create_from_urdf_flex`,
//!      `fg_world_create_archetype`
//!    - `fg_world_reset`, `fg_world_set_targets`, `fg_world_set_tendon_targets`, `fg_world_set_joint_targets`
//!    - `fg_world_step`, `fg_world_get_state`, `fg_world_get_info`, `fg_world_get_energy_momentum`
//!    - Zero-copy FP64 buffer pointers: `fg_world_poses_ptr`, `fg_world_vels_ptr`,
//!      `fg_world_tensions_ptr`, `fg_world_contact_normals_ptr`
//!    - `fg_world_export_graph_json`, `fg_world_free`
//! 2. **Vectorized Rayon multi-environment RL handle** (`FgBatchHandle`):
//!    - `fg_batch_create_from_json`, `fg_batch_create_from_json_with_config`, `fg_batch_create_archetype`
//!    - `fg_batch_dims`, `fg_batch_size`, `fg_batch_total_nodes`
//!    - `fg_batch_reset_mask`, `fg_batch_step_into`, `fg_batch_get_all_nodes_into`
//!    - `fg_batch_destroy`

#![allow(clippy::needless_range_loop)]
#![allow(clippy::missing_safety_doc)]

mod rust_core_abi;
pub use rust_core_abi::*;
mod terrain_gpu_abi;
pub use terrain_gpu_abi::*;
mod v2_gpu_abi;
pub use v2_gpu_abi::*;
mod wave_abi;
pub use wave_abi::*;
mod wave_gpu_abi;
pub use wave_gpu_abi::*;
mod core_v4_abi;
pub use core_v4_abi::*;
mod newton_v5_abi;
pub use newton_v5_abi::*;

use fg_contact::{ArpcSiteState, LcpSolverConfig, LcpSolverMethod};
use fg_ir::schema::GraphRomSpec;
use fg_ir::{ContactMode, DiffParamKind, DiffParamSpec, JointType, RigidFlexGraph, SchurRoute};
use fg_math::{Quat, Se3, Vec3, Vec6};
use fg_robots::{
    build_archetype_by_name, build_archetype_default_world, build_endoscope_spline_tube_sdf,
    load_graph_from_json_str, load_graph_from_mjcf_str, load_graph_from_ros_urdf_str,
    load_graph_from_urdf_flex_str, load_graph_from_yaml_str, EndoscopeConfig,
};
use fg_sdf::{
    corrugated_pipe_mesh, rubble_terrain_mesh, BoxSdf, CapsuleSdf, CrossSection, CylinderSdf,
    DifferenceSdf, FunnelConfig, HeightFieldSdf, IntersectionSdf, MaterialLibrary,
    NormalContactModel, PlaneSdf, RadiusProfile, SdfField, SdfQuery, SmoothUnionSdf, SphereSdf,
    SplineKind, SplineTubeSdf, SurfaceMaterial, TubeWallMode, UnionSdf, WorldSdf,
    MAT_ACRYLIC_WALL, MAT_BEKKER_SOFT_SOIL, MAT_CARPET, MAT_GRAVEL, MAT_HARD_FLOOR,
};
use fg_solver::rom::{GenericRomWorld, RomTelemetryDims};
use fg_solver::rom_adjoint::{
    compute_generic_rom_adjoint, generic_rom_online_sysid, get_generic_rom_diff_param,
    set_generic_rom_diff_param,
};
use fg_solver::{
    compute_rom_trajectory_adjoint, compute_trajectory_adjoint, get_diff_param_value,
    get_rom_diff_param, rom_online_sysid, set_diff_param_value, set_rom_diff_param,
    ContactBackend, FlexGraphWorld, IntegratorKind, PoseTrackingLoss, RomBatchPool,
    RomDiffParamKind, RomDiffParamSpec, RomSerpWormConfig, RomSerpWormWorld, RomStepDiag,
    RomSysIdConfig, SolverConfig, SparseBackend, SteelStripRom, StepDiagnostics,
};
use rayon::prelude::*;
use serde::Deserialize;
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::mem::{align_of, size_of};
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

// Compile-time soundness assertions guaranteeing `Se3` == `[f64; 7]` and `Vec6` == `[f64; 6]`
// with zero padding so zero-copy `*const f64` NumPy views are strictly sound.
const _: () = {
    assert!(size_of::<Se3>() == 7 * size_of::<f64>());
    assert!(align_of::<Se3>() == align_of::<f64>());
    assert!(size_of::<Vec6>() == 6 * size_of::<f64>());
    assert!(align_of::<Vec6>() == align_of::<f64>());
};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let clean: String = msg
        .into()
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("error").unwrap());
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new("").unwrap();
    });
}

/// Return a thread-local null-terminated UTF-8 string describing the most recent FFI error
/// (empty string if the last call succeeded). Pointer remains valid until the next FFI call
/// on the same thread.
#[no_mangle]
pub extern "C" fn fg_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// C-ABI compatibility version exported by `fg-ffi` (`>= 2` includes unified ROM, SDF specs, and checked telemetry).
pub const FG_FFI_ABI_VERSION: u32 = 2;

/// Query the native `fg-ffi` C-ABI protocol version.
#[no_mangle]
pub extern "C" fn fg_ffi_abi_version() -> u32 {
    FG_FFI_ABI_VERSION
}

fn ffi_catch(name: &str, f: impl FnOnce() -> Result<(), String>) -> c_int {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -2
        }
        Err(_) => {
            set_last_error(format!("panic inside {name}"));
            -4
        }
    }
}

fn ffi_catch_ptr<T>(name: &str, f: impl FnOnce() -> Result<*mut T, String>) -> *mut T {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_last_error(msg);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error(format!("panic inside {name}"));
            ptr::null_mut()
        }
    }
}

fn checked_mul_slice_len(dims: &[usize], what: &str) -> Result<usize, String> {
    let mut acc = 1usize;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| format!("integer overflow computing slice length for {what}"))?;
    }
    Ok(acc)
}

fn ensure_finite_scalar(val: f64, name: &str) -> Result<f64, String> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(format!("non-finite scalar parameter '{name}': {val}"))
    }
}

fn ensure_aligned_f64_ptr(ptr: *const f64, len: usize, name: &str) -> Result<(), String> {
    if len == 0 || ptr.is_null() {
        return Ok(());
    }
    if !ptr.is_aligned() {
        return Err(format!(
            "unaligned pointer '{name}' (expected {}-byte alignment)",
            align_of::<f64>()
        ));
    }
    Ok(())
}

fn check_f64_byte_len(len: usize, name: &str) -> Result<(), String> {
    let byte_len = len
        .checked_mul(size_of::<f64>())
        .ok_or_else(|| format!("integer overflow computing byte length for {name}"))?;
    if byte_len > isize::MAX as usize {
        return Err(format!(
            "byte length ({byte_len}) for {name} exceeds isize::MAX"
        ));
    }
    Ok(())
}

unsafe fn checked_f64_slice<'a>(
    ptr: *const f64,
    len: usize,
    name: &str,
) -> Result<&'a [f64], String> {
    if len == 0 {
        return Ok(&[]);
    }
    check_f64_byte_len(len, name)?;
    if ptr.is_null() {
        return Err(format!("null pointer '{name}' with nonzero length {len}"));
    }
    ensure_aligned_f64_ptr(ptr, len, name)?;
    let slice = std::slice::from_raw_parts(ptr, len);
    if slice.iter().any(|x| !x.is_finite()) {
        return Err(format!("non-finite value encountered in '{name}'"));
    }
    Ok(slice)
}

unsafe fn checked_f64_mut_slice<'a>(
    ptr: *mut f64,
    len: usize,
    name: &str,
) -> Result<&'a mut [f64], String> {
    if len == 0 {
        return Ok(&mut []);
    }
    check_f64_byte_len(len, name)?;
    if ptr.is_null() {
        return Err(format!("null output pointer '{name}' with nonzero length {len}"));
    }
    ensure_aligned_f64_ptr(ptr as *const f64, len, name)?;
    Ok(std::slice::from_raw_parts_mut(ptr, len))
}

/// Free a C string allocated by `fg_world_export_graph_json`.
#[no_mangle]
pub unsafe extern "C" fn fg_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

/// C-ABI world metadata & topology summary returned by `fg_world_get_info`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgWorldInfo {
    pub num_bodies: usize,
    pub num_free_bodies: usize,
    pub num_beam_nodes: usize,
    pub total_nodes: usize,
    pub num_beams: usize,
    pub num_tendons: usize,
    pub num_tendon_actuators: usize,
    pub num_joint_actuators: usize,
    pub num_total_actuators: usize,
    pub num_contact_sites: usize,
    /// `0 = BlockDiagonalPairs`, `1 = TreeChain`, `2 = SparseGeneral`.
    pub schur_route: i32,
    pub cyclomatic_number: usize,
    pub step_count: u64,
    pub sim_time: f64,
    pub failed: u8,
}

/// C-ABI step diagnostics returned by `fg_world_step`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgStepDiag {
    pub step_index: u64,
    pub sim_time: f64,
    pub newton_iters: usize,
    pub residual_inf: f64,
    pub residual_l2: f64,
    pub line_search_alpha: f64,
    pub ccd_toi: f64,
    pub active_site_contacts: usize,
    pub active_beam_contacts: usize,
    pub active_self_contacts: usize,
    pub lcp_iters: usize,
    pub lcp_residual: f64,
    pub max_quat_norm_err: f64,
    pub failed: u8,
}

impl From<StepDiagnostics> for FgStepDiag {
    fn from(d: StepDiagnostics) -> Self {
        Self {
            step_index: d.step_index,
            sim_time: d.sim_time,
            newton_iters: d.newton_iters,
            residual_inf: d.residual_inf,
            residual_l2: d.residual_l2,
            line_search_alpha: d.line_search_alpha,
            ccd_toi: d.ccd_toi,
            active_site_contacts: d.active_site_contacts,
            active_beam_contacts: d.active_beam_contacts,
            active_self_contacts: d.active_self_contacts,
            lcp_iters: d.lcp_iters,
            lcp_residual: d.lcp_residual,
            max_quat_norm_err: d.max_quat_norm_err,
            failed: u8::from(d.failed),
        }
    }
}

/// C-ABI mechanical energy and spatial momentum budget report.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgEnergyMomentum {
    pub kinetic_energy: f64,
    pub elastic_energy: f64,
    pub actuation_potential_energy: f64,
    pub gravity_potential_energy: f64,
    pub total_energy: f64,
    pub linear_momentum: [f64; 3],
    pub angular_momentum: [f64; 3],
}

/// Optional surface material override or preset entry for `FfiSdfWorldSpec`.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default)]
struct FfiMaterialSpec {
    id: Option<usize>,
    preset: Option<String>,
    mu: Option<f64>,
    mu_scale: Option<f64>,
    static_mu_ratio: Option<f64>,
    mu_lat_ratio: Option<f64>,
    rolling_resistance: Option<f64>,
    rut_lat_k: Option<f64>,
    patch_radius: Option<f64>,
    pivot_mu: Option<f64>,
    wall_stiffness: Option<f64>,
    wall_damping: Option<f64>,
    wall_v_reg: Option<f64>,
    kn: Option<f64>,
    cn: Option<f64>,
    hc_k: Option<f64>,
    hc_alpha: Option<f64>,
    soil_exp: Option<f64>,
    unload_ratio: Option<f64>,
    rut_relax_m: Option<f64>,
}

/// Composable 3D SDF primitive / CSG descriptor JSON matching `fg-sdf` & `flexgraph.sdf_world`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum FfiSdfPrimitiveSpec {
    Plane {
        #[serde(default)]
        origin: [f64; 3],
        #[serde(default = "default_up_vec")]
        normal: [f64; 3],
        z0: Option<f64>,
        #[serde(default)]
        mat_id: usize,
    },
    HeightField {
        #[serde(default)]
        slope_x: f64,
        #[serde(default)]
        slope_y: f64,
        #[serde(default)]
        wave_amp: f64,
        #[serde(default)]
        wave_kx: f64,
        #[serde(default)]
        wave_ky: f64,
        #[serde(default)]
        z_offset: f64,
        #[serde(default)]
        mat_id: usize,
    },
    SplineTube {
        control_points: Vec<[f64; 3]>,
        #[serde(default)]
        radii: Vec<f64>,
        radius: Option<f64>,
        funnel_len: Option<f64>,
        funnel_flare: Option<f64>,
        exit_funnel_len: Option<f64>,
        exit_funnel_flare: Option<f64>,
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
        #[serde(default = "default_true_ffi")]
        interior: bool,
        samples: Option<usize>,
        half_width: Option<f64>,
        half_height: Option<f64>,
        corner_radius: Option<f64>,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
        #[serde(default)]
        interior: bool,
    },
    Box {
        #[serde(default)]
        center: [f64; 3],
        #[serde(default = "default_unit_quat")]
        rot: [f64; 4],
        half_extents: [f64; 3],
        #[serde(default)]
        rounding: f64,
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
    },
    Capsule {
        point_a: [f64; 3],
        point_b: [f64; 3],
        radius: f64,
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
    },
    Cylinder {
        #[serde(default)]
        center: [f64; 3],
        #[serde(default = "default_up_vec")]
        axis: [f64; 3],
        #[serde(default)]
        rot: Option<[f64; 4]>,
        radius: f64,
        half_height: Option<f64>,
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
        #[serde(default)]
        interior: bool,
    },
    CorrugatedPipeMesh {
        length: f64,
        r_mean: f64,
        corrugation_amp: f64,
        n_waves: f64,
        #[serde(default = "default_pipe_origin")]
        origin: [f64; 3],
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
    },
    SerpwormPipe {
        cfg: [f64; 12],
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
    },
    SerpwormWall {
        cfg: [f64; 5],
        #[serde(default = "default_plate_offset")]
        plate_radius: f64,
        #[serde(default = "default_wall_mat")]
        mat_id: usize,
    },
    Union {
        children: Vec<FfiSdfPrimitiveSpec>,
    },
    SmoothUnion {
        a: Box<FfiSdfPrimitiveSpec>,
        b: Box<FfiSdfPrimitiveSpec>,
        k: f64,
    },
    Difference {
        base: Box<FfiSdfPrimitiveSpec>,
        cut: Box<FfiSdfPrimitiveSpec>,
    },
    Intersection {
        a: Box<FfiSdfPrimitiveSpec>,
        b: Box<FfiSdfPrimitiveSpec>,
    },
}

fn default_up_vec() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_unit_quat() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}
fn default_wall_mat() -> usize {
    MAT_ACRYLIC_WALL
}
fn default_true_ffi() -> bool {
    true
}
fn default_pipe_origin() -> [f64; 3] {
    [0.15, 0.0, 0.08]
}
fn default_plate_offset() -> f64 {
    0.055
}

#[derive(Debug, Default, Clone, Deserialize)]
#[serde(default)]
struct FfiSdfWorldSpec {
    materials: Vec<FfiMaterialSpec>,
    primitives: Vec<FfiSdfPrimitiveSpec>,
}

/// Analytical 8-type SerpWorm pipe SDF mirroring `serpworm.physics.pipe_geometry` (`pipe_cfg[12]`).
struct SerpWormPipeSdf {
    cfg: [f64; 12],
    mat_id: usize,
}

impl SerpWormPipeSdf {
    fn far_empty(&self, pos: Vec3) -> SdfQuery {
        SdfQuery {
            phi: 1.0e3,
            normal: Vec3::EZ,
            arc_s: -pos.x(),
            tangent: Vec3::new(-1.0, 0.0, 0.0),
            mat_id: self.mat_id,
        }
    }
}

impl SdfField for SerpWormPipeSdf {
    #[allow(clippy::too_many_lines)]
    fn query(&self, pos: Vec3) -> SdfQuery {
        const FUNNEL_LEN: f64 = 0.08;
        const FUNNEL_FLARE: f64 = 0.055;

        let ptype = self.cfg[0];
        let k_w = self.cfg[10];
        if ptype <= 0.5 || k_w <= 0.0 {
            return self.far_empty(pos);
        }

        let px = pos.x();
        let py = pos.y();
        let pz = pos.z();
        let y0 = self.cfg[1];
        let r_in = self.cfg[2];
        let x_en = self.cfg[3];
        let x_b = self.cfg[4];
        let r_b = self.cfg[5].max(1e-3);
        let ang = self.cfg[6];
        let sgn = if self.cfg[7] >= 0.0 { 1.0 } else { -1.0 };
        let l_ex = self.cfg[8];
        let z_c = self.cfg[9];
        let r_fil = self.cfg[11].max(1e-4);

        let r_flare = if px <= x_en + FUNNEL_LEN && px > x_en {
            let u_fun = ((x_en + FUNNEL_LEN - px) / FUNNEL_LEN).clamp(0.0, 1.0);
            FUNNEL_FLARE * (1.0 - u_fun)
        } else {
            0.0
        };

        let pt_i = ptype.round() as i32;
        if matches!(pt_i, 1 | 2 | 3 | 5 | 8) {
            let mut active = false;
            let mut qx = 0.0;
            let mut qy = 0.0;
            let mut r_loc = r_in + r_flare;

            match pt_i {
                1 => {
                    if px <= x_en + FUNNEL_LEN && px >= x_b {
                        active = true;
                        qx = px;
                        qy = y0;
                    }
                }
                2 => {
                    let cy2 = y0 + sgn * r_b;
                    let ax_a = px.clamp(x_b, x_en + FUNNEL_LEN);
                    let ay_a = y0;
                    let d2_a = (px - ax_a).powi(2) + (py - ay_a).powi(2);

                    let alpha = (-(px - x_b))
                        .atan2(-sgn * (py - cy2))
                        .clamp(0.0, 0.5 * std::f64::consts::PI);
                    let ax_b = x_b - r_b * alpha.sin();
                    let ay_b = cy2 - sgn * r_b * alpha.cos();
                    let d2_b = (px - ax_b).powi(2) + (py - ay_b).powi(2);

                    let ax_c = x_b - r_b;
                    let sy_c = (sgn * (py - cy2)).clamp(0.0, l_ex);
                    let ay_c = cy2 + sgn * sy_c;
                    let d2_c = (px - ax_c).powi(2) + (py - ay_c).powi(2);

                    let (mut bx, mut by, mut bd2) = (ax_a, ay_a, d2_a);
                    if d2_b < bd2 {
                        bx = ax_b;
                        by = ay_b;
                        bd2 = d2_b;
                    }
                    if d2_c < bd2 {
                        bx = ax_c;
                        by = ay_c;
                    }
                    let past_in = px > x_en + FUNNEL_LEN && d2_a <= d2_b && d2_a <= d2_c;
                    let past_out = sgn * (py - cy2) > l_ex && d2_c <= d2_a && d2_c <= d2_b;
                    if !past_in && !past_out {
                        active = true;
                        qx = bx;
                        qy = by;
                    }
                }
                3 => {
                    let phi = ang.clamp(0.1, 0.5 * std::f64::consts::PI);
                    let dx_a = r_b * phi.sin();
                    let dy_a = r_b * (1.0 - phi.cos());
                    let sx1 = px.clamp(x_b, x_en + FUNNEL_LEN);
                    let sy1 = y0;
                    let d1 = (px - sx1).powi(2) + (py - sy1).powi(2);

                    let c1y = y0 + sgn * r_b;
                    let a1 = (-(px - x_b)).atan2(-sgn * (py - c1y)).clamp(0.0, phi);
                    let sx2 = x_b - r_b * a1.sin();
                    let sy2 = c1y - sgn * r_b * a1.cos();
                    let d2 = (px - sx2).powi(2) + (py - sy2).powi(2);

                    let c2x = x_b - 2.0 * dx_a;
                    let c2y = y0 + sgn * (2.0 * dy_a - r_b);
                    let a2 = (px - c2x).atan2(sgn * (py - c2y)).clamp(0.0, phi);
                    let sx3 = c2x + r_b * a2.sin();
                    let sy3 = c2y + sgn * r_b * a2.cos();
                    let d3 = (px - sx3).powi(2) + (py - sy3).powi(2);

                    let y_ex = y0 + sgn * 2.0 * dy_a;
                    let sx4 = px.clamp(c2x - l_ex, c2x);
                    let sy4 = y_ex;
                    let d4 = (px - sx4).powi(2) + (py - sy4).powi(2);

                    let (mut bx, mut by, mut bd) = (sx1, sy1, d1);
                    if d2 < bd {
                        bx = sx2;
                        by = sy2;
                        bd = d2;
                    }
                    if d3 < bd {
                        bx = sx3;
                        by = sy3;
                        bd = d3;
                    }
                    if d4 < bd {
                        bx = sx4;
                        by = sy4;
                    }
                    let past_in = px > x_en + FUNNEL_LEN && d1 <= d2 && d1 <= d3 && d1 <= d4;
                    let past_out = px < c2x - l_ex && d4 <= d1 && d4 <= d2 && d4 <= d3;
                    if !past_in && !past_out {
                        active = true;
                        qx = bx;
                        qy = by;
                    }
                }
                5 => {
                    let cy5 = y0 + sgn * r_b;
                    let y_ret = y0 + 2.0 * sgn * r_b;
                    let ax_a = px.clamp(x_b, x_en + FUNNEL_LEN);
                    let ay_a = y0;
                    let d2_a = (px - ax_a).powi(2) + (py - ay_a).powi(2);

                    let ux5 = px - x_b;
                    let uy5 = sgn * (py - cy5);
                    let alpha5 = (-ux5).max(0.0).atan2(-uy5);
                    let ax_b = x_b - r_b * alpha5.sin();
                    let ay_b = cy5 - sgn * r_b * alpha5.cos();
                    let d2_b = (px - ax_b).powi(2) + (py - ay_b).powi(2);

                    let ax_c = px.clamp(x_b, x_b + l_ex);
                    let ay_c = y_ret;
                    let d2_c = (px - ax_c).powi(2) + (py - ay_c).powi(2);

                    let (mut bx, mut by, mut bd) = (ax_a, ay_a, d2_a);
                    if d2_b < bd {
                        bx = ax_b;
                        by = ay_b;
                        bd = d2_b;
                    }
                    if d2_c < bd {
                        bx = ax_c;
                        by = ay_c;
                    }
                    let past_in = px > x_en + FUNNEL_LEN && d2_a <= d2_b && d2_a <= d2_c;
                    let past_out = px > x_b + l_ex && d2_c <= d2_a && d2_c <= d2_b;
                    if !past_in && !past_out {
                        active = true;
                        qx = bx;
                        qy = by;
                        let rf5 = if sgn * (py - y0) < r_b { r_flare } else { 0.0 };
                        r_loc = r_in + rf5;
                    }
                }
                8 => {
                    let phi = ang.clamp(0.1, 1.35);
                    let dx_a = r_b * phi.sin();
                    let dy_a = r_b * (1.0 - phi.cos());
                    let sx1 = px.clamp(x_b, x_en + FUNNEL_LEN);
                    let sy1 = y0;
                    let d1 = (px - sx1).powi(2) + (py - sy1).powi(2);

                    let c1y = y0 + sgn * r_b;
                    let a1 = (-(px - x_b)).atan2(-sgn * (py - c1y)).clamp(0.0, phi);
                    let sx2 = x_b - r_b * a1.sin();
                    let sy2 = c1y - sgn * r_b * a1.cos();
                    let d2 = (px - sx2).powi(2) + (py - sy2).powi(2);

                    let c2x = x_b - 2.0 * dx_a;
                    let c2y = y0 + sgn * (2.0 * dy_a - r_b);
                    let a2 = (px - c2x).atan2(sgn * (py - c2y)).clamp(-phi, phi);
                    let sx3 = c2x + r_b * a2.sin();
                    let sy3 = c2y + sgn * r_b * a2.cos();
                    let d3 = (px - sx3).powi(2) + (py - sy3).powi(2);

                    let c3x = x_b - 4.0 * dx_a;
                    let c3y = y0 + sgn * r_b;
                    let a3 = (-(px - c3x)).atan2(-sgn * (py - c3y)).clamp(-phi, 0.0);
                    let sx4 = c3x - r_b * a3.sin();
                    let sy4 = c3y - sgn * r_b * a3.cos();
                    let d4 = (px - sx4).powi(2) + (py - sy4).powi(2);

                    let sx5 = px.clamp(c3x - l_ex, c3x);
                    let sy5 = y0;
                    let d5 = (px - sx5).powi(2) + (py - sy5).powi(2);

                    let (mut bx, mut by, mut bd) = (sx1, sy1, d1);
                    for &(cx, cy, cd) in &[(sx2, sy2, d2), (sx3, sy3, d3), (sx4, sy4, d4), (sx5, sy5, d5)] {
                        if cd < bd {
                            bx = cx;
                            by = cy;
                            bd = cd;
                        }
                    }
                    let past_in = px > x_en + FUNNEL_LEN && d1 <= d2 && d1 <= d3 && d1 <= d4 && d1 <= d5;
                    let past_out = px < c3x - l_ex && d5 <= d1 && d5 <= d2 && d5 <= d3 && d5 <= d4;
                    if !past_in && !past_out {
                        active = true;
                        qx = bx;
                        qy = by;
                    }
                }
                _ => {}
            }

            if !active {
                return self.far_empty(pos);
            }
            let dx = px - qx;
            let dy = py - qy;
            let dz = pz - z_c;
            let dr = (dx * dx + dy * dy + dz * dz).sqrt();
            let normal = if dr > 1e-12 {
                Vec3::new(-dx / dr, -dy / dr, -dz / dr)
            } else {
                Vec3::EZ
            };
            return SdfQuery {
                phi: r_loc - dr,
                normal,
                arc_s: -(px - x_en),
                tangent: Vec3::new(-1.0, 0.0, 0.0),
                mat_id: self.mat_id,
            };
        }

        if pt_i == 6 {
            let l_tap = r_b.max(0.10);
            let r_out = r_fil.max(0.080);
            let x_end6 = x_b - l_tap - l_ex;
            if px > x_en + FUNNEL_LEN || px < x_end6 {
                return self.far_empty(pos);
            }
            let u_tap = ((x_b - px) / l_tap).clamp(0.0, 1.0);
            let in_tap = px < x_b && px > x_b - l_tap;
            let r_tap = r_in + 0.5 * (r_out - r_in) * (1.0 - (std::f64::consts::PI * u_tap).cos());
            let r_loc = if px >= x_b {
                r_in + r_flare
            } else if in_tap {
                r_tap
            } else {
                r_out
            };
            let dr_dx = if in_tap {
                -0.5 * (r_out - r_in) * (std::f64::consts::PI / l_tap)
                    * (std::f64::consts::PI * u_tap).sin()
            } else {
                0.0
            };
            let dy6 = py - y0;
            let dz6 = pz - z_c;
            let rho6 = dy6.hypot(dz6);
            let inv_rho6 = if rho6 > 1e-12 { 1.0 / rho6 } else { 0.0 };
            let inv_sl = 1.0 / (1.0 + dr_dx * dr_dx).sqrt();
            let normal = if rho6 > 1e-12 {
                Vec3::new(dr_dx * inv_sl, -(dy6 * inv_rho6) * inv_sl, -(dz6 * inv_rho6) * inv_sl)
            } else {
                Vec3::EZ
            };
            return SdfQuery {
                phi: (r_loc - rho6) * inv_sl,
                normal,
                arc_s: -(px - x_en),
                tangent: Vec3::new(-1.0, 0.0, 0.0),
                mat_id: self.mat_id,
            };
        }

        if pt_i == 4 || pt_i == 7 {
            let lx = px - x_b;
            let ly = sgn * (py - y0);
            let lx_en = x_en - x_b;
            let hw = r_in + r_flare;
            let cx_f = r_in + r_fil;
            let cy_f = r_in + r_fil;
            let mut best: Option<(f64, Vec3)> = None;
            let mut consider = |phi_w: f64, n_w: Vec3| {
                if best.is_none_or(|(bp, _)| phi_w < bp) {
                    best = Some((phi_w, n_w));
                }
            };

            if pt_i == 4 {
                if lx <= lx_en + FUNNEL_LEN && ly <= l_ex && lx >= -r_in - 0.15 && ly >= -r_in - 0.15 {
                    consider(lx + r_in, Vec3::new(1.0, 0.0, 0.0));
                    consider(ly + hw, Vec3::new(0.0, sgn, 0.0));
                    if lx > cx_f {
                        consider(hw - ly, Vec3::new(0.0, -sgn, 0.0));
                    } else if ly > cy_f {
                        consider(r_in - lx, Vec3::new(-1.0, 0.0, 0.0));
                    } else if lx > r_in - r_fil - 0.08 && ly > r_in - r_fil - 0.08 {
                        let dfx = lx - cx_f;
                        let dfy = ly - cy_f;
                        let df = dfx.hypot(dfy);
                        if df > 1e-12 {
                            consider(df - r_fil, Vec3::new(dfx / df, sgn * dfy / df, 0.0));
                        }
                    }
                    consider(z_c - pz, Vec3::new(0.0, 0.0, -1.0));
                }
            } else {
                let l_mid = r_b.max(0.50);
                let ly_half = 0.5 * l_mid;
                if ly <= ly_half && lx <= lx_en + FUNNEL_LEN && lx >= -r_in - 0.15 && ly >= -r_in - 0.15 {
                    consider(lx + r_in, Vec3::new(1.0, 0.0, 0.0));
                    consider(ly + hw, Vec3::new(0.0, sgn, 0.0));
                    if lx > cx_f {
                        consider(hw - ly, Vec3::new(0.0, -sgn, 0.0));
                    } else if ly > cy_f {
                        consider(r_in - lx, Vec3::new(-1.0, 0.0, 0.0));
                    } else if lx > r_in - r_fil - 0.08 && ly > r_in - r_fil - 0.08 {
                        let dfx = lx - cx_f;
                        let dfy = ly - cy_f;
                        let df = dfx.hypot(dfy);
                        if df > 1e-12 {
                            consider(df - r_fil, Vec3::new(dfx / df, sgn * dfy / df, 0.0));
                        }
                    }
                    consider(z_c - pz, Vec3::new(0.0, 0.0, -1.0));
                } else if ly > ly_half {
                    let ux = -lx;
                    let uy = l_mid - ly;
                    if ux <= l_ex && ux >= -r_in - 0.15 && uy >= -r_in - 0.15 {
                        consider(uy + r_in, Vec3::new(0.0, -sgn, 0.0));
                        consider(ux + r_in, Vec3::new(-1.0, 0.0, 0.0));
                        if uy > cy_f {
                            consider(r_in - ux, Vec3::new(1.0, 0.0, 0.0));
                        } else if ux > cx_f {
                            consider(r_in - uy, Vec3::new(0.0, sgn, 0.0));
                        } else if ux > r_in - r_fil - 0.08 && uy > r_in - r_fil - 0.08 {
                            let dfu = ux - cx_f;
                            let dfv = uy - cy_f;
                            let df = dfu.hypot(dfv);
                            if df > 1e-12 {
                                consider(df - r_fil, Vec3::new(-dfu / df, -sgn * dfv / df, 0.0));
                            }
                        }
                        consider(z_c - pz, Vec3::new(0.0, 0.0, -1.0));
                    }
                }
            }

            if let Some((phi, normal)) = best {
                return SdfQuery {
                    phi,
                    normal,
                    arc_s: -(px - x_en),
                    tangent: Vec3::new(-1.0, 0.0, 0.0),
                    mat_id: self.mat_id,
                };
            }
        }

        self.far_empty(pos)
    }
}

/// Legacy parallel acrylic wall corridor SDF matching `wall_cfg = [y_center, y_allow, x_entry, x_exit, k_wall]`.
struct SerpWormWallSdf {
    cfg: [f64; 5],
    plate_radius: f64,
    mat_id: usize,
}

impl SdfField for SerpWormWallSdf {
    fn query(&self, pos: Vec3) -> SdfQuery {
        let [y_c, y_al, x_en, x_ex, k_w] = self.cfg;
        if k_w <= 0.0 || y_al >= 10.0 {
            return SdfQuery {
                phi: 1.0e3,
                normal: Vec3::EZ,
                arc_s: -pos.x(),
                tangent: Vec3::new(-1.0, 0.0, 0.0),
                mat_id: self.mat_id,
            };
        }
        let px = pos.x();
        let py = pos.y();
        if px > x_en + 0.08 || px < x_ex {
            return SdfQuery {
                phi: 1.0e3,
                normal: Vec3::EZ,
                arc_s: -px,
                tangent: Vec3::new(-1.0, 0.0, 0.0),
                mat_id: self.mat_id,
            };
        }
        let y_lim = if px > x_en {
            let u_fun = ((x_en + 0.08 - px) / 0.08).clamp(0.0, 1.0);
            y_al + 0.055 * (1.0 - u_fun)
        } else {
            y_al
        };
        let lat_s = py - y_c;
        let sgn = if lat_s >= 0.0 { 1.0 } else { -1.0 };
        SdfQuery {
            phi: (y_lim - lat_s.abs()) + self.plate_radius,
            normal: Vec3::new(0.0, -sgn, 0.0),
            arc_s: -px,
            tangent: Vec3::new(-1.0, 0.0, 0.0),
            mat_id: self.mat_id,
        }
    }
}

fn apply_material_spec(lib: &mut MaterialLibrary, spec: &FfiMaterialSpec) -> Result<(), String> {
    let base = match spec.preset.as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("hard_floor") => Some(SurfaceMaterial::hard_floor()),
        Some("acrylic_wall") => Some(SurfaceMaterial::acrylic_wall()),
        Some("bekker_soft_soil") | Some("soft_soil") => Some(SurfaceMaterial::bekker_soft_soil()),
        Some("carpet") => Some(SurfaceMaterial::carpet()),
        Some("gravel") => Some(SurfaceMaterial::gravel()),
        Some("kelvin_floor") => Some(SurfaceMaterial::kelvin_floor()),
        Some(other) => return Err(format!("unknown material preset '{other}'")),
        None => None,
    };
    let target_id = spec.id.or_else(|| base.as_ref().map(|b| b.id)).unwrap_or(0);
    if target_id >= lib.len() {
        if let Some(mut m) = base {
            m.id = lib.len();
            lib.register(m);
        } else {
            let mut m = SurfaceMaterial::hard_floor();
            m.id = lib.len();
            lib.register(m);
        }
    } else if let Some(b) = base {
        if let Some(slot) = lib.get_mut(target_id) {
            let id_keep = slot.id;
            *slot = b;
            slot.id = id_keep;
        }
    }
    let Some(mat) = lib.get_mut(target_id) else {
        return Err(format!("material id {target_id} out of range"));
    };
    if let Some(v) = spec.mu {
        mat.mu = ensure_finite_scalar(v, "material.mu")?.max(0.0);
    } else if let Some(ms) = spec.mu_scale {
        let scale = ensure_finite_scalar(ms, "material.mu_scale")?.max(0.0);
        let base_mu = if spec.preset.is_some() { mat.mu } else { 0.80 };
        mat.mu = base_mu * scale;
    }
    if let Some(v) = spec.static_mu_ratio {
        mat.static_mu_ratio = ensure_finite_scalar(v, "material.static_mu_ratio")?.max(1.0);
    }
    if let Some(v) = spec.mu_lat_ratio {
        mat.mu_lat_ratio = ensure_finite_scalar(v, "material.mu_lat_ratio")?.max(0.0);
    }
    if let Some(v) = spec.rolling_resistance {
        mat.rolling_resistance = ensure_finite_scalar(v, "material.rolling_resistance")?.max(0.0);
    }
    if let Some(v) = spec.rut_lat_k {
        mat.rut_lat_k = ensure_finite_scalar(v, "material.rut_lat_k")?.max(0.0);
    }
    if let Some(v) = spec.patch_radius {
        mat.patch_radius = ensure_finite_scalar(v, "material.patch_radius")?.max(0.0);
    }
    if let Some(v) = spec.pivot_mu {
        mat.pivot_mu = ensure_finite_scalar(v, "material.pivot_mu")?.max(0.0);
    }
    if let Some(v) = spec.wall_stiffness {
        mat.wall_stiffness = ensure_finite_scalar(v, "material.wall_stiffness")?.max(0.0);
    }
    if let Some(v) = spec.wall_damping {
        mat.wall_damping = ensure_finite_scalar(v, "material.wall_damping")?.max(0.0);
    }
    if let Some(v) = spec.wall_v_reg {
        mat.wall_v_reg = ensure_finite_scalar(v, "material.wall_v_reg")?.max(1e-6);
    }
    if spec.kn.is_some() || spec.cn.is_some() {
        let (old_kn, old_cn) = match mat.normal_model {
            NormalContactModel::KelvinVoigt { kn, cn } => (kn, cn),
            _ => (5000.0, 8.0),
        };
        let kn = ensure_finite_scalar(spec.kn.unwrap_or(old_kn), "material.kn")?.max(0.0);
        let cn = ensure_finite_scalar(spec.cn.unwrap_or(old_cn), "material.cn")?.max(0.0);
        mat.normal_model = NormalContactModel::KelvinVoigt { kn, cn };
    } else if spec.hc_k.is_some()
        || spec.hc_alpha.is_some()
        || spec.soil_exp.is_some()
        || spec.unload_ratio.is_some()
        || spec.rut_relax_m.is_some()
    {
        let (ok, oa, oe, ou, orx) = match mat.normal_model {
            NormalContactModel::HuntCrossleyBekker {
                hc_k,
                hc_alpha,
                soil_exp,
                unload_ratio,
                rut_relax_m,
            } => (hc_k, hc_alpha, soil_exp, unload_ratio, rut_relax_m),
            _ => (1.6e5, 3.5, 1.5, 1.0, 0.025),
        };
        mat.normal_model = NormalContactModel::HuntCrossleyBekker {
            hc_k: ensure_finite_scalar(spec.hc_k.unwrap_or(ok), "material.hc_k")?.max(0.0),
            hc_alpha: ensure_finite_scalar(spec.hc_alpha.unwrap_or(oa), "material.hc_alpha")?.max(0.0),
            soil_exp: ensure_finite_scalar(spec.soil_exp.unwrap_or(oe), "material.soil_exp")?.max(0.1),
            unload_ratio: ensure_finite_scalar(spec.unload_ratio.unwrap_or(ou), "material.unload_ratio")?.max(1.0),
            rut_relax_m: ensure_finite_scalar(spec.rut_relax_m.unwrap_or(orx), "material.rut_relax_m")?.max(1e-5),
        };
    }
    Ok(())
}

fn build_sdf_primitive(spec: &FfiSdfPrimitiveSpec) -> Result<Arc<dyn SdfField>, String> {
    match spec {
        FfiSdfPrimitiveSpec::Plane {
            origin,
            normal,
            z0,
            mat_id,
        } => {
            if let Some(zv) = z0 {
                Ok(Arc::new(PlaneSdf::flat_ground(
                    ensure_finite_scalar(*zv, "plane.z0")?,
                    *mat_id,
                )))
            } else {
                Ok(Arc::new(PlaneSdf::new(
                    Vec3::from(*origin),
                    Vec3::from(*normal),
                    *mat_id,
                )))
            }
        }
        FfiSdfPrimitiveSpec::HeightField {
            slope_x,
            slope_y,
            wave_amp,
            wave_kx,
            wave_ky,
            z_offset,
            mat_id,
        } => Ok(Arc::new(HeightFieldSdf::analytic(
            ensure_finite_scalar(*slope_x, "heightfield.slope_x")?,
            ensure_finite_scalar(*slope_y, "heightfield.slope_y")?,
            ensure_finite_scalar(*wave_amp, "heightfield.wave_amp")?,
            ensure_finite_scalar(*wave_kx, "heightfield.wave_kx")?,
            ensure_finite_scalar(*wave_ky, "heightfield.wave_ky")?,
            ensure_finite_scalar(*z_offset, "heightfield.z_offset")?,
            *mat_id,
        ))),
        FfiSdfPrimitiveSpec::SplineTube {
            control_points,
            radii,
            radius,
            funnel_len,
            funnel_flare,
            exit_funnel_len,
            exit_funnel_flare,
            mat_id,
            interior,
            samples,
            half_width,
            half_height,
            corner_radius,
        } => {
            if control_points.len() < 2 {
                return Err("SplineTube requires >= 2 control_points".into());
            }
            let pts: Vec<Vec3> = control_points.iter().map(|&p| Vec3::from(p)).collect();
            let rad_prof = if radii.len() == pts.len() {
                let mut arcs = Vec::with_capacity(pts.len());
                let mut acc = 0.0;
                arcs.push((0.0, radii[0]));
                for k in 1..pts.len() {
                    acc += (pts[k] - pts[k - 1]).norm();
                    arcs.push((acc, radii[k]));
                }
                RadiusProfile::PiecewiseSamples(arcs)
            } else if !radii.is_empty() {
                RadiusProfile::Constant(radii[0])
            } else {
                RadiusProfile::Constant(radius.unwrap_or(0.05))
            };
            let cross = match (half_width, half_height) {
                (Some(hw), Some(hh)) => CrossSection::RoundedRect {
                    half_width: hw.max(1e-4),
                    half_height: hh.max(1e-4),
                    corner_radius: corner_radius.unwrap_or(0.008).max(0.0),
                },
                _ => CrossSection::Circular,
            };
            let wall_mode = if *interior {
                TubeWallMode::InteriorCavity
            } else {
                TubeWallMode::SolidExterior
            };
            let funnel = FunnelConfig {
                entry_len: funnel_len.unwrap_or(0.0).max(0.0),
                entry_flare: funnel_flare.unwrap_or(0.0).max(0.0),
                exit_len: exit_funnel_len.unwrap_or(0.0).max(0.0),
                exit_flare: exit_funnel_flare.unwrap_or(0.0).max(0.0),
            };
            Ok(Arc::new(SplineTubeSdf::new(
                pts,
                SplineKind::CatmullRom { tension: 0.5 },
                rad_prof,
                cross,
                wall_mode,
                funnel,
                *mat_id,
                samples.unwrap_or(64).max(8),
            )))
        }
        FfiSdfPrimitiveSpec::Sphere {
            center,
            radius,
            mat_id,
            interior,
        } => Ok(Arc::new(if *interior {
            SphereSdf::cavity(Vec3::from(*center), *radius, *mat_id)
        } else {
            SphereSdf::new(Vec3::from(*center), *radius, *mat_id)
        })),
        FfiSdfPrimitiveSpec::Box {
            center,
            rot,
            half_extents,
            rounding,
            mat_id,
        } => {
            let pose = Se3::new(Vec3::from(*center), Quat(*rot).normalized());
            Ok(Arc::new(BoxSdf::new(
                pose,
                Vec3::from(*half_extents),
                *rounding,
                *mat_id,
            )))
        }
        FfiSdfPrimitiveSpec::Capsule {
            point_a,
            point_b,
            radius,
            mat_id,
        } => Ok(Arc::new(CapsuleSdf::new(
            Vec3::from(*point_a),
            Vec3::from(*point_b),
            *radius,
            *mat_id,
        ))),
        FfiSdfPrimitiveSpec::Cylinder {
            center,
            axis,
            rot,
            radius,
            half_height,
            mat_id,
            interior,
        } => {
            let q = match rot {
                Some(qr) => Quat(*qr).normalized(),
                None => {
                    let ax = Vec3::from(*axis).normalized_or(Vec3::EZ);
                    Quat::from_two_unit_vectors(Vec3::EZ, ax)
                }
            };
            Ok(Arc::new(CylinderSdf::new(
                Se3::new(Vec3::from(*center), q),
                *radius,
                *half_height,
                *mat_id,
                *interior,
            )))
        }
        FfiSdfPrimitiveSpec::CorrugatedPipeMesh {
            length,
            r_mean,
            corrugation_amp,
            n_waves,
            origin,
            mat_id,
        } => {
            let pipe = corrugated_pipe_mesh(
                *length,
                *r_mean,
                *corrugation_amp,
                *n_waves,
                36,
                20,
                Vec3::from(*origin),
                *mat_id,
            )
            .map_err(|e| format!("failed to build corrugated_pipe_mesh: {e}"))?;
            Ok(Arc::new(pipe))
        }
        FfiSdfPrimitiveSpec::SerpwormPipe { cfg, mat_id } => {
            Ok(Arc::new(SerpWormPipeSdf { cfg: *cfg, mat_id: *mat_id }))
        }
        FfiSdfPrimitiveSpec::SerpwormWall {
            cfg,
            plate_radius,
            mat_id,
        } => Ok(Arc::new(SerpWormWallSdf {
            cfg: *cfg,
            plate_radius: *plate_radius,
            mat_id: *mat_id,
        })),
        FfiSdfPrimitiveSpec::Union { children } => {
            let built = children
                .iter()
                .map(build_sdf_primitive)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Arc::new(UnionSdf::new(built)))
        }
        FfiSdfPrimitiveSpec::SmoothUnion { a, b, k } => Ok(Arc::new(SmoothUnionSdf::new(
            build_sdf_primitive(a)?,
            build_sdf_primitive(b)?,
            ensure_finite_scalar(*k, "smooth_union.k")?.max(0.0),
        ))),
        FfiSdfPrimitiveSpec::Difference { base, cut } => Ok(Arc::new(DifferenceSdf::new(
            build_sdf_primitive(base)?,
            build_sdf_primitive(cut)?,
        ))),
        FfiSdfPrimitiveSpec::Intersection { a, b } => Ok(Arc::new(IntersectionSdf::new(
            build_sdf_primitive(a)?,
            build_sdf_primitive(b)?,
        ))),
    }
}

fn build_world_sdf_from_spec(spec: &FfiSdfWorldSpec) -> Result<WorldSdf, String> {
    let mut lib = MaterialLibrary::standard();
    for m in &spec.materials {
        apply_material_spec(&mut lib, m)?;
    }
    let mut world = WorldSdf::new(lib);
    for p in &spec.primitives {
        world.add_bounded(build_sdf_primitive(p)?);
    }
    world.rebuild_bvh();
    Ok(world)
}

/// Optional JSON configuration envelope accepted by `fg_world_create_*` and `fg_batch_create_*`.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct FfiConfigJson {
    /// Preset: `"default"` | `"serpworm_kelvin_parity"` | `"serpworm_arpc_parity"` |
    /// `"nonlinear_newmark"` | `"delassus_socp"`.
    solver_preset: Option<String>,
    /// Optional explicit full `SolverConfig` override.
    solver_config: Option<SolverConfig>,
    /// Optional granular overrides applied on top of `solver_preset`.
    integrator: Option<IntegratorKind>,
    contact: Option<ContactBackend>,
    /// Optional v2 LCP solver selector (`"block_pgs"` | `"alart_curnier_newton"` | `"clarabel_socp"`).
    lcp_solver: Option<String>,
    /// Optional v2 sparse direct solver backend (`"auto"` | `"custom_block_csc"` | `"faer"`).
    sparse_backend: Option<String>,
    /// Optional v2 Tight Inclusion conservative CCD flag (`Wang et al. TOG 2021`).
    use_tight_inclusion_ccd: Option<bool>,
    use_strain_jacobian: Option<bool>,
    use_geometric_stiffness: Option<bool>,
    project_corot_hessian_spd: Option<bool>,
    /// Optional high-frequency spectral radius for `"generalized_alpha"` preset (default 0.6).
    rho_inf: Option<f64>,
    world_fixed_inertia: Option<bool>,
    enable_self_contact: Option<bool>,
    self_contact_stiffness: Option<f64>,
    enable_body_collision: Option<bool>,
    body_collision_k: Option<f64>,
    body_collision_c: Option<f64>,
    body_collision_mu: Option<f64>,
    newton_max_iters: Option<usize>,
    newton_tol: Option<f64>,
    /// World SDF preset: `"flat_ground"` | `"kelvin_floor"` | `"bekker_soft_soil"` | `"carpet"` |
    /// `"gravel"` | `"empty"` | `"endoscope_tube"` | `"archetype_default"` | `"heightfield"` |
    /// `"rubble_terrain"`.
    world_sdf: Option<String>,
    /// Optional `[slope_x, slope_y, wave_amp, wave_kx, wave_ky]` when `world_sdf == "heightfield"`.
    ground_geom: Option<[f64; 5]>,
    /// Material profile ID for `"heightfield"` / `"flat_ground"` (default 0 = hard floor).
    ground_mat_id: Option<usize>,
    /// Composable SDF primitive + material library descriptor overriding `world_sdf`.
    world_sdf_spec: Option<FfiSdfWorldSpec>,
}

fn build_solver_and_sdf(
    config_json: Option<&str>,
    archetype_hint: Option<&str>,
) -> Result<(SolverConfig, WorldSdf), String> {
    let parsed: FfiConfigJson = match config_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("invalid config_json: {e}"))?
        }
        _ => FfiConfigJson::default(),
    };

    let mut solver_cfg = if let Some(explicit) = parsed.solver_config {
        explicit
    } else {
        match parsed
            .solver_preset
            .as_deref()
            .unwrap_or("default")
            .to_ascii_lowercase()
            .as_str()
        {
            "default" => SolverConfig::default(),
            "serpworm_kelvin_parity" | "kelvin_parity" => SolverConfig::serpworm_kelvin_parity(),
            "serpworm_arpc_parity" | "arpc_parity" => SolverConfig::serpworm_arpc_parity(),
            "nonlinear_newmark" | "newmark" => SolverConfig::nonlinear_newmark(),
            "nonlinear_generalized_alpha" | "generalized_alpha" | "gen_alpha" => {
                let rho = ensure_finite_scalar(parsed.rho_inf.unwrap_or(0.6), "rho_inf")?;
                SolverConfig::nonlinear_generalized_alpha(rho)
            }
            "delassus_socp" | "clarabel_socp" | "socp" => SolverConfig::delassus_socp(),
            other => return Err(format!("unknown solver_preset '{other}'")),
        }
    };

    if let Some(integ) = parsed.integrator {
        solver_cfg.integrator = integ;
    }
    if let Some(con) = parsed.contact {
        solver_cfg.contact = con;
    }
    if let Some(lcp_name) = parsed.lcp_solver.as_deref() {
        let method = match lcp_name.to_ascii_lowercase().as_str() {
            "block_pgs" | "pgs" => LcpSolverMethod::BlockPgs,
            "alart_curnier_newton" | "newton" | "ac_newton" => LcpSolverMethod::AlartCurnierNewton,
            "clarabel_socp" | "clarabel" | "socp" => LcpSolverMethod::ClarabelSocp,
            other => return Err(format!("unknown lcp_solver '{other}'")),
        };
        match &mut solver_cfg.contact {
            ContactBackend::DelassusLcp { lcp, .. } => {
                lcp.method = method;
            }
            other => {
                *other = ContactBackend::DelassusLcp {
                    lcp: LcpSolverConfig {
                        method,
                        ..LcpSolverConfig::default()
                    },
                    dedup_radius: 0.002,
                    baumgarte_beta: 0.2,
                };
            }
        }
    }
    if let Some(sb_name) = parsed.sparse_backend.as_deref() {
        solver_cfg.sparse_backend = match sb_name.to_ascii_lowercase().as_str() {
            "auto" => SparseBackend::Auto,
            "custom" | "custom_block_csc" | "block_csc" => SparseBackend::CustomBlockCsc,
            "faer" | "faer_supernodal" | "supernodal" => SparseBackend::FaerSupernodal,
            other => return Err(format!("unknown sparse_backend '{other}'")),
        };
    }
    if let Some(ti) = parsed.use_tight_inclusion_ccd {
        solver_cfg.use_tight_inclusion_ccd = ti;
        if ti {
            solver_cfg.enable_ccd_clamping = true;
        }
    }
    if let Some(sj) = parsed.use_strain_jacobian {
        solver_cfg.use_strain_jacobian = sj;
    }
    if let Some(gs) = parsed.use_geometric_stiffness {
        solver_cfg.use_geometric_stiffness = gs;
    }
    if let Some(ps) = parsed.project_corot_hessian_spd {
        solver_cfg.project_corot_hessian_spd = ps;
    }
    if let Some(wfi) = parsed.world_fixed_inertia {
        solver_cfg.world_fixed_inertia = wfi;
    }
    if let Some(sc) = parsed.enable_self_contact {
        solver_cfg.enable_self_contact = sc;
    }
    if let Some(scs) = parsed.self_contact_stiffness {
        solver_cfg.self_contact_barrier.stiffness =
            ensure_finite_scalar(scs, "self_contact_stiffness")?.max(0.0);
    }
    if let Some(bc) = parsed.enable_body_collision {
        solver_cfg.enable_body_collision = bc;
    }
    if let Some(bk) = parsed.body_collision_k {
        solver_cfg.body_collision_k = ensure_finite_scalar(bk, "body_collision_k")?.max(0.0);
    }
    if let Some(bc_d) = parsed.body_collision_c {
        solver_cfg.body_collision_c = ensure_finite_scalar(bc_d, "body_collision_c")?.max(0.0);
    }
    if let Some(bmu) = parsed.body_collision_mu {
        solver_cfg.body_collision_mu = ensure_finite_scalar(bmu, "body_collision_mu")?.max(0.0);
    }
    if let Some(mi) = parsed.newton_max_iters {
        solver_cfg.newton_max_iters = mi;
    }
    if let Some(tol) = parsed.newton_tol {
        solver_cfg.newton_tol = ensure_finite_scalar(tol, "newton_tol")?.max(1e-16);
    }

    if let Some(spec) = parsed.world_sdf_spec.as_ref() {
        let sdf = build_world_sdf_from_spec(spec)?;
        return Ok((solver_cfg, sdf));
    }

    let sdf_kind = match parsed.world_sdf.as_deref() {
        Some(s) => s.to_ascii_lowercase(),
        None if parsed.ground_geom.is_some() => "heightfield".to_string(),
        None if parsed.ground_mat_id.is_some() => "flat_ground".to_string(),
        None if archetype_hint.is_some() => "archetype_default".to_string(),
        None => "flat_ground".to_string(),
    };

    let sdf = match sdf_kind.as_str() {
        "archetype_default" => match archetype_hint {
            Some(name) => build_archetype_default_world(name)
                .unwrap_or_else(|_| WorldSdf::flat_ground()),
            None => WorldSdf::flat_ground(),
        },
        "flat_ground" | "hard_floor" => {
            let mat = parsed.ground_mat_id.unwrap_or(MAT_HARD_FLOOR);
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            w.add_unbounded(Arc::new(PlaneSdf::flat_ground(0.0, mat)));
            w
        }
        "kelvin_floor" => {
            let mut lib = MaterialLibrary::standard();
            if let Some(m0) = lib.get_mut(MAT_HARD_FLOOR) {
                *m0 = SurfaceMaterial::kelvin_floor();
            }
            let mut w = WorldSdf::new(lib);
            w.add_unbounded(Arc::new(PlaneSdf::flat_ground(0.0, MAT_HARD_FLOOR)));
            w
        }
        "bekker_soft_soil" | "soft_soil" => {
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            w.add_unbounded(Arc::new(PlaneSdf::flat_ground(0.0, MAT_BEKKER_SOFT_SOIL)));
            w
        }
        "carpet" => {
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            w.add_unbounded(Arc::new(PlaneSdf::flat_ground(0.0, MAT_CARPET)));
            w
        }
        "gravel" => {
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            w.add_unbounded(Arc::new(PlaneSdf::flat_ground(0.0, MAT_GRAVEL)));
            w
        }
        "empty" | "none" => WorldSdf::new(MaterialLibrary::standard()),
        "endoscope_tube" | "spline_tube" => {
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            let tube = build_endoscope_spline_tube_sdf(&EndoscopeConfig::default());
            w.add_unbounded(Arc::new(tube));
            w
        }
        "heightfield" => {
            let g = parsed.ground_geom.unwrap_or([0.0; 5]);
            for v in g {
                ensure_finite_scalar(v, "ground_geom")?;
            }
            let mat = parsed.ground_mat_id.unwrap_or(MAT_HARD_FLOOR);
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            w.add_unbounded(Arc::new(HeightFieldSdf::analytic(
                g[0], g[1], g[2], g[3], g[4], 0.0, mat,
            )));
            w
        }
        "rubble_terrain" => {
            let mat = parsed.ground_mat_id.unwrap_or(MAT_GRAVEL);
            let rubble = rubble_terrain_mesh([-2.0, -2.0], [4.0, 4.0], 20, 20, 0.025, 42, mat)
                .map_err(|e| format!("failed to build rubble_terrain_mesh: {e}"))?;
            let mut w = WorldSdf::new(MaterialLibrary::standard());
            w.add_unbounded(Arc::new(rubble));
            w
        }
        other => return Err(format!("unknown world_sdf '{other}'")),
    };

    Ok((solver_cfg, sdf))
}

unsafe fn read_c_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("null pointer passed for '{name}'"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|e| format!("invalid UTF-8 in '{name}': {e}"))
}

unsafe fn read_opt_c_str<'a>(ptr: *const c_char) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|e| format!("invalid UTF-8 in optional string: {e}"))
}

fn route_to_i32(route: SchurRoute) -> i32 {
    match route {
        SchurRoute::BlockDiagonalPairs => 0,
        SchurRoute::TreeChain => 1,
        SchurRoute::SparseGeneral => 2,
    }
}

// ============================================================================
// 1. Single-Environment Handle (`FgWorldHandle` / `FgSimHandle`)
// ============================================================================

/// Opaque single-environment simulation handle owned by Rust across the C-ABI.
pub struct FgWorldHandle {
    world: FlexGraphWorld,
    /// Contiguous cache of per-tendon tensions (N) for zero-copy `fg_world_tensions_ptr`.
    tension_cache: Vec<f64>,
    act_map: BatchActuatorMap,
}

/// Alias matching sibling RL design docs (`FgSimHandle` == `FgWorldHandle`).
pub type FgSimHandle = FgWorldHandle;

impl FgWorldHandle {
    fn from_world(world: FlexGraphWorld) -> Self {
        let act_map = BatchActuatorMap::from_world(&world);
        let mut h = Self {
            tension_cache: vec![0.0; world.graph.tendons.len()],
            world,
            act_map,
        };
        h.sync_caches();
        h
    }

    fn sync_caches(&mut self) {
        self.tension_cache.resize(self.world.state.actuation.tendons.len(), 0.0);
        for (dst, src) in self
            .tension_cache
            .iter_mut()
            .zip(self.world.state.actuation.tendons.iter())
        {
            *dst = src.tension;
        }
    }
}

fn create_world_handle(
    graph: RigidFlexGraph,
    config_json: Option<&str>,
    archetype_hint: Option<&str>,
) -> Result<*mut FgWorldHandle, String> {
    let (solver_cfg, sdf) = build_solver_and_sdf(config_json, archetype_hint)?;
    let world = FlexGraphWorld::new(graph, sdf, solver_cfg).map_err(|e| e.to_string())?;
    Ok(Box::into_raw(Box::new(FgWorldHandle::from_world(world))))
}

/// Create a `FlexGraphWorld` from a JSON string (raw `RigidFlexGraph` or archetype envelope)
/// and optional `config_json` (may be NULL). Returns NULL on error; check `fg_last_error()`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_from_json(
    graph_json: *const c_char,
    config_json: *const c_char,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let g_str = read_c_str(graph_json, "graph_json")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = load_graph_from_json_str(g_str).map_err(|e| e.to_string())?;
        create_world_handle(graph, c_str, None)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_from_json");
            ptr::null_mut()
        }
    }
}

/// Create a `FlexGraphWorld` from a YAML string and optional `config_json` (may be NULL).
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_from_yaml(
    graph_yaml: *const c_char,
    config_json: *const c_char,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let y_str = read_c_str(graph_yaml, "graph_yaml")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = load_graph_from_yaml_str(y_str).map_err(|e| e.to_string())?;
        create_world_handle(graph, c_str, None)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_from_yaml");
            ptr::null_mut()
        }
    }
}

/// Create a `FlexGraphWorld` from a URDF-Flex XML string and optional `config_json` (may be NULL).
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_from_urdf_flex(
    urdf_xml: *const c_char,
    config_json: *const c_char,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let u_str = read_c_str(urdf_xml, "urdf_xml")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = load_graph_from_urdf_flex_str(u_str).map_err(|e| e.to_string())?;
        create_world_handle(graph, c_str, None)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_from_urdf_flex");
            ptr::null_mut()
        }
    }
}

/// Create a `FlexGraphWorld` for one of the 7 built-in archetypes (`serpworm_1/3/5/7`,
/// `bristle_worm`, `tendon_endoscope_3d`, `flexspine_centipede`, `tensegrity_6bar`,
/// `soft_octopus_arm_der`, `rigid_flex_grid_4x4`, `rigid_flex_grid_6x6`).
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_archetype(
    archetype_name: *const c_char,
    config_json: *const c_char,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let name = read_c_str(archetype_name, "archetype_name")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = build_archetype_by_name(name).map_err(|e| e.to_string())?;
        create_world_handle(graph, c_str, Some(name))
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_archetype");
            ptr::null_mut()
        }
    }
}

/// Create a `FlexGraphWorld` from a standard ROS URDF XML string (via `urdf-rs`) and optional
/// `config_json` (may be NULL). Returns NULL on error; check `fg_last_error()`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_from_ros_urdf(
    urdf_xml: *const c_char,
    config_json: *const c_char,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let u_str = read_c_str(urdf_xml, "urdf_xml")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = load_graph_from_ros_urdf_str(u_str).map_err(|e| e.to_string())?;
        create_world_handle(graph, c_str, None)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_from_ros_urdf");
            ptr::null_mut()
        }
    }
}

/// Create a `FlexGraphWorld` from a MuJoCo MJCF XML string (`<mujoco>`) and optional
/// `config_json` (may be NULL). Returns NULL on error; check `fg_last_error()`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_from_mjcf(
    mjcf_xml: *const c_char,
    config_json: *const c_char,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let m_str = read_c_str(mjcf_xml, "mjcf_xml")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = load_graph_from_mjcf_str(m_str).map_err(|e| e.to_string())?;
        create_world_handle(graph, c_str, None)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_from_mjcf");
            ptr::null_mut()
        }
    }
}

/// Create a `FlexGraphWorld` from `graph_json` mounted inside a `parry3d-f64` BVH-accelerated
/// corrugated triangle-mesh pipe cavity (`corrugated_pipe_mesh`) registered for both SDF queries
/// and Tight Inclusion Point-Triangle CCD.
#[no_mangle]
pub unsafe extern "C" fn fg_world_create_with_corrugated_pipe_mesh(
    graph_json: *const c_char,
    config_json: *const c_char,
    length: f64,
    r_mean: f64,
    corrugation_amp: f64,
    n_waves: f64,
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
) -> *mut FgWorldHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgWorldHandle, String> {
        let g_str = read_c_str(graph_json, "graph_json")?;
        let c_str = read_opt_c_str(config_json)?;
        let graph = load_graph_from_json_str(g_str).map_err(|e| e.to_string())?;
        let (solver_cfg, _) = build_solver_and_sdf(c_str, None)?;
        let pipe = corrugated_pipe_mesh(
            length,
            r_mean,
            corrugation_amp,
            n_waves,
            36,
            20,
            Vec3::new(origin_x, origin_y, origin_z),
            MAT_ACRYLIC_WALL,
        )
        .map_err(|e| format!("failed to build corrugated_pipe_mesh: {e}"))?;
        let mut world = FlexGraphWorld::new(
            graph,
            WorldSdf::new(MaterialLibrary::standard()),
            solver_cfg,
        )
        .map_err(|e| e.to_string())?;
        world.register_static_trimesh(Arc::new(pipe));
        Ok(Box::into_raw(Box::new(FgWorldHandle::from_world(world))))
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_world_create_with_corrugated_pipe_mesh");
            ptr::null_mut()
        }
    }
}

/// Compute exact IFT reverse-mode trajectory gradients (`dL/du`, `dL/dtheta`) using Rust's cached
/// per-step factored bipartite operators (`fg_solver::compute_trajectory_adjoint`).
///
/// - `controls`: row-major `[n_steps, n_act]` actuator commands (may be NULL if `n_steps*n_act == 0`).
/// - `target_poses`: row-major `[n_steps + 1, n_tracked_bodies, 7]` target SE(3) poses `[px,py,pz,qx,qy,qz,qw]`.
/// - `diff_params_json`: optional JSON array of `DiffParamSpec` (if NULL/empty, uses `world.graph.diff_params`).
/// - `out_loss`: optional output pointer for scalar trajectory loss.
/// - `out_grad_controls`: optional output buffer `[n_steps * n_act]` for `dL/du`.
/// - `out_grad_params`: optional output buffer `[out_grad_params_len]` for `dL/dtheta` (`>= n_params`).
///
/// Preserves `world.state` on exit. Returns `0` on success.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_world_adjoint_grad(
    handle: *mut FgWorldHandle,
    controls: *const f64,
    n_steps: usize,
    n_act: usize,
    dt: f64,
    target_poses: *const f64,
    n_tracked_bodies: usize,
    weight_pos: f64,
    weight_rot: f64,
    weight_ctrl: f64,
    diff_params_json: *const c_char,
    out_loss: *mut f64,
    out_grad_controls: *mut f64,
    out_grad_params: *mut f64,
    out_grad_params_len: usize,
) -> c_int {
    clear_last_error();
    let Some(h) = handle.as_mut() else {
        set_last_error("null handle in fg_world_adjoint_grad");
        return -1;
    };

    ffi_catch("fg_world_adjoint_grad", || {
        let ctrl_len = checked_mul_slice_len(&[n_steps, n_act], "controls")?;
        let mut ctrl_vecs = Vec::with_capacity(n_steps);
        if ctrl_len > 0 {
            let flat = checked_f64_slice(controls, ctrl_len, "controls")?;
            for k in 0..n_steps {
                ctrl_vecs.push(flat[k * n_act..(k + 1) * n_act].to_vec());
            }
        } else {
            for _ in 0..n_steps {
                ctrl_vecs.push(Vec::new());
            }
        }

        ensure_finite_scalar(dt, "dt")?;
        ensure_finite_scalar(weight_pos, "weight_pos")?;
        ensure_finite_scalar(weight_rot, "weight_rot")?;
        ensure_finite_scalar(weight_ctrl, "weight_ctrl")?;

        let n_p1 = n_steps
            .checked_add(1)
            .ok_or_else(|| "integer overflow on n_steps + 1".to_string())?;
        let mut targets_se3 = Vec::with_capacity(n_p1);
        if n_tracked_bodies > 0 {
            let tgt_len = checked_mul_slice_len(&[n_p1, n_tracked_bodies, 7], "target_poses")?;
            let flat = checked_f64_slice(target_poses, tgt_len, "target_poses")?;
            for k in 0..=n_steps {
                let mut row = Vec::with_capacity(n_tracked_bodies);
                for b in 0..n_tracked_bodies {
                    let off = (k * n_tracked_bodies + b) * 7;
                    row.push(Se3::new(
                        Vec3::new(flat[off], flat[off + 1], flat[off + 2]),
                        Quat::new(flat[off + 3], flat[off + 4], flat[off + 5], flat[off + 6])
                            .normalized(),
                    ));
                }
                targets_se3.push(row);
            }
        } else {
            for _ in 0..=n_steps {
                targets_se3.push(Vec::new());
            }
        }

        let diff_params: Vec<DiffParamSpec> = match read_opt_c_str(diff_params_json)? {
            Some(s) if !s.trim().is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("invalid diff_params_json: {e}"))?
            }
            _ => h.world.graph.diff_params.clone(),
        };

        if !out_grad_params.is_null() && out_grad_params_len < diff_params.len() {
            return Err(format!(
                "out_grad_params buffer too small: got {out_grad_params_len}, need {}",
                diff_params.len()
            ));
        }

        let mut loss = PoseTrackingLoss::new(targets_se3, weight_pos, weight_rot);
        loss.weight_ctrl = weight_ctrl;

        let adj = compute_trajectory_adjoint(&mut h.world, &ctrl_vecs, dt, &diff_params, &loss)
            .map_err(|e| e.to_string())?;

        if let Some(ol) = out_loss.as_mut() {
            *ol = adj.loss;
        }
        if !out_grad_controls.is_null() && ctrl_len > 0 {
            let dst = checked_f64_mut_slice(out_grad_controls, ctrl_len, "out_grad_controls")?;
            for k in 0..n_steps {
                let row = &adj.grad_controls[k];
                for a in 0..n_act {
                    dst[k * n_act + a] = row.get(a).copied().unwrap_or(0.0);
                }
            }
        }
        if !out_grad_params.is_null() && !adj.grad_params.is_empty() {
            let dst = checked_f64_mut_slice(
                out_grad_params,
                adj.grad_params.len(),
                "out_grad_params",
            )?;
            dst.copy_from_slice(&adj.grad_params);
        }
        h.sync_caches();
        Ok(())
    })
}

/// Read the current physical scalar value of a JSON-serialized `DiffParamSpec` from `handle`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_get_diff_param(
    handle: *const FgWorldHandle,
    param_json: *const c_char,
    out_value: *mut f64,
) -> c_int {
    clear_last_error();
    let (Some(h), Some(out)) = (handle.as_ref(), out_value.as_mut()) else {
        set_last_error("null pointer in fg_world_get_diff_param");
        return -1;
    };
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<f64, String> {
        let p_str = read_c_str(param_json, "param_json")?;
        let spec: DiffParamSpec =
            serde_json::from_str(p_str).map_err(|e| format!("invalid param_json: {e}"))?;
        Ok(get_diff_param_value(&h.world, &spec))
    }));
    match res {
        Ok(Ok(val)) => {
            *out = val;
            0
        }
        Ok(Err(e)) => {
            set_last_error(e);
            -2
        }
        Err(_) => {
            set_last_error("panic inside fg_world_get_diff_param");
            -4
        }
    }
}

/// Set the physical scalar value of a JSON-serialized `DiffParamSpec` on `handle`
/// (rebuilding cached beam matrices automatically when required).
#[no_mangle]
pub unsafe extern "C" fn fg_world_set_diff_param(
    handle: *mut FgWorldHandle,
    param_json: *const c_char,
    value: f64,
    clamp_bounds: u8,
) -> c_int {
    clear_last_error();
    let Some(h) = handle.as_mut() else {
        set_last_error("null handle in fg_world_set_diff_param");
        return -1;
    };
    ffi_catch("fg_world_set_diff_param", || {
        ensure_finite_scalar(value, "value")?;
        let p_str = read_c_str(param_json, "param_json")?;
        let spec: DiffParamSpec =
            serde_json::from_str(p_str).map_err(|e| format!("invalid param_json: {e}"))?;
        set_diff_param_value(&mut h.world, &spec, value, clamp_bounds != 0);
        Ok(())
    })
}

/// Reset world state to its initial rest configuration. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_world_reset(handle: *mut FgWorldHandle) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_reset");
        return -1;
    };
    ffi_catch("fg_world_reset", || {
        h.world.reset();
        h.sync_caches();
        Ok(())
    })
}

/// Set unified actuator targets `[tendon_targets..., joint_targets...]`. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_world_set_targets(
    handle: *mut FgWorldHandle,
    targets: *const f64,
    len: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_set_targets");
        return -1;
    };
    ffi_catch("fg_world_set_targets", || {
        let slice = checked_f64_slice(targets, len, "targets")?;
        if !slice.is_empty() {
            h.world.set_all_targets(slice);
        }
        Ok(())
    })
}

/// Set tendon actuator targets only. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_world_set_tendon_targets(
    handle: *mut FgWorldHandle,
    targets: *const f64,
    len: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_set_tendon_targets");
        return -1;
    };
    ffi_catch("fg_world_set_tendon_targets", || {
        let slice = checked_f64_slice(targets, len, "targets")?;
        if !slice.is_empty() {
            h.world.set_tendon_targets(slice);
        }
        Ok(())
    })
}

/// Set articulated joint actuator targets only. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_world_set_joint_targets(
    handle: *mut FgWorldHandle,
    targets: *const f64,
    len: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_set_joint_targets");
        return -1;
    };
    ffi_catch("fg_world_set_joint_targets", || {
        let slice = checked_f64_slice(targets, len, "targets")?;
        if !slice.is_empty() {
            h.world.set_joint_targets(slice);
        }
        Ok(())
    })
}

/// Advance the world by `n_steps` consecutive time steps of size `dt` (s).
/// `out_diag` may be NULL. Returns `0` on success, nonzero error code otherwise.
#[no_mangle]
pub unsafe extern "C" fn fg_world_step(
    handle: *mut FgWorldHandle,
    n_steps: usize,
    dt: f64,
    out_diag: *mut FgStepDiag,
) -> c_int {
    clear_last_error();
    let Some(h) = handle.as_mut() else {
        set_last_error("null handle in fg_world_step");
        return -1;
    };
    let res = catch_unwind(AssertUnwindSafe(|| h.world.step_n(n_steps, dt)));
    match res {
        Ok(Ok(diag)) => {
            h.sync_caches();
            if let Some(out) = out_diag.as_mut() {
                *out = FgStepDiag::from(diag);
            }
            0
        }
        Ok(Err(e)) => {
            h.sync_caches();
            set_last_error(e.to_string());
            -3
        }
        Err(_) => {
            set_last_error("panic inside fg_world_step");
            -4
        }
    }
}

/// Copy global node poses (`7 * total_nodes`) and/or velocities (`6 * total_nodes`) into caller
/// buffers. Either `poses_out` or `vels_out` may be NULL to skip copying that array.
/// Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_world_get_state(
    handle: *const FgWorldHandle,
    poses_out: *mut f64,
    poses_len: usize,
    vels_out: *mut f64,
    vels_len: usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_world_get_state");
        return -1;
    };
    ffi_catch("fg_world_get_state", || {
        let n = h.world.total_nodes();
        if !poses_out.is_null() {
            let req = checked_mul_slice_len(&[n, 7], "poses_out")?;
            if poses_len < req {
                return Err(format!("poses_out buffer too small: got {poses_len}, need {req}"));
            }
            let src = h.world.state.poses.as_ptr() as *const f64;
            ptr::copy_nonoverlapping(src, poses_out, req);
        }
        if !vels_out.is_null() {
            let req = checked_mul_slice_len(&[n, 6], "vels_out")?;
            if vels_len < req {
                return Err(format!("vels_out buffer too small: got {vels_len}, need {req}"));
            }
            let src = h.world.state.vels.as_ptr() as *const f64;
            ptr::copy_nonoverlapping(src, vels_out, req);
        }
        Ok(())
    })
}

/// Set unified actuator targets `[act_0, act_1, ...]` indexed by canonical global `actuator_id` order.
#[no_mangle]
pub unsafe extern "C" fn fg_world_set_targets_by_actuator_id(
    handle: *mut FgWorldHandle,
    targets: *const f64,
    len: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_set_targets_by_actuator_id");
        return -1;
    };
    ffi_catch("fg_world_set_targets_by_actuator_id", || {
        let slice = checked_f64_slice(targets, len, "targets")?;
        h.act_map.apply_global_actions(slice, &mut h.world);
        Ok(())
    })
}

/// Copy per-actuator telemetry `[N_act, 3]` (`[pos_or_angle, vel_or_rate, tension_or_torque]`) in
/// canonical `actuator_id` order from a single `FgWorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_get_act_state_into(
    handle: *const FgWorldHandle,
    out_act_state: *mut f64,
    out_len: usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_world_get_act_state_into");
        return -1;
    };
    ffi_catch("fg_world_get_act_state_into", || {
        let n_act = h.act_map.slot_entries.len();
        let req = checked_mul_slice_len(&[n_act, 3], "out_act_state")?;
        if req == 0 {
            return Ok(());
        }
        if out_len < req {
            return Err(format!("out_act_state buffer too small: got {out_len}, need {req}"));
        }
        let dst = checked_f64_mut_slice(out_act_state, req, "out_act_state")?;
        h.act_map.fill_global_act_state(&h.world, dst);
        Ok(())
    })
}

/// Copy 7D EstNet contact summary `[vx, vy, wz, wall_conf, wall_side, drag, slip]` from a single `FgWorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_get_contact_summary_into(
    handle: *const FgWorldHandle,
    out_summary: *mut f64,
    out_len: usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_world_get_contact_summary_into");
        return -1;
    };
    ffi_catch("fg_world_get_contact_summary_into", || {
        if out_len < 7 {
            return Err(format!("out_summary buffer too small: got {out_len}, need 7"));
        }
        let dst = checked_f64_mut_slice(out_summary, 7, "out_summary")?;
        let summary = compute_contact_summary(&h.world, &h.act_map);
        dst.copy_from_slice(&summary);
        Ok(())
    })
}

/// Update per-world domain randomization multipliers on mass, friction, rolling resistance,
/// and optional needle-clutch drag torque (`has_clutch_drag != 0`). Negative `mass_scale`/`mu_scale`/`rolling_scale`
/// leaves that parameter unchanged.
#[no_mangle]
pub unsafe extern "C" fn fg_world_set_env_params(
    handle: *mut FgWorldHandle,
    mass_scale: f64,
    mu_scale: f64,
    rolling_scale: f64,
    clutch_drag_nm: f64,
    has_clutch_drag: u8,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_set_env_params");
        return -1;
    };
    ffi_catch("fg_world_set_env_params", || {
        let ms = if mass_scale.is_finite() && mass_scale > 0.0 {
            Some(mass_scale)
        } else {
            None
        };
        let mu = if mu_scale.is_finite() && mu_scale >= 0.0 {
            Some(mu_scale)
        } else {
            None
        };
        let rl = if rolling_scale.is_finite() && rolling_scale >= 0.0 {
            Some(rolling_scale)
        } else {
            None
        };
        let cd = if has_clutch_drag != 0 && clutch_drag_nm.is_finite() && clutch_drag_nm >= 0.0 {
            Some(clutch_drag_nm)
        } else {
            None
        };
        h.world.apply_domain_rand(ms, mu, rl, cd);
        Ok(())
    })
}

/// Update full 9-parameter per-world domain randomization multipliers/deltas from immutable
/// construction baselines. Negative `mass_scale`/`mu_scale`/`rolling_scale`/`beam_stiffness_scale`/
/// `tendon_stiffness_scale`/`joint_kp_scale`/`joint_kd_scale` leaves that parameter unchanged.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_world_set_env_params_v2(
    handle: *mut FgWorldHandle,
    mass_scale: f64,
    mu_scale: f64,
    rolling_scale: f64,
    clutch_drag_nm: f64,
    has_clutch_drag: u8,
    beam_stiffness_scale: f64,
    tendon_stiffness_scale: f64,
    tendon_slack_delta: f64,
    has_tendon_slack_delta: u8,
    joint_kp_scale: f64,
    joint_kd_scale: f64,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_world_set_env_params_v2");
        return -1;
    };
    ffi_catch("fg_world_set_env_params_v2", || {
        let pos_gt = |v: f64| if v.is_finite() && v > 0.0 { Some(v) } else { None };
        let non_neg = |v: f64| if v.is_finite() && v >= 0.0 { Some(v) } else { None };
        let cd = if has_clutch_drag != 0 {
            non_neg(clutch_drag_nm)
        } else {
            None
        };
        let sd = if has_tendon_slack_delta != 0 && tendon_slack_delta.is_finite() {
            Some(tendon_slack_delta)
        } else {
            None
        };
        h.world.apply_domain_rand_v2(
            pos_gt(mass_scale),
            non_neg(mu_scale),
            non_neg(rolling_scale),
            cd,
            pos_gt(beam_stiffness_scale),
            non_neg(tendon_stiffness_scale),
            sd,
            non_neg(joint_kp_scale),
            non_neg(joint_kd_scale),
        );
        Ok(())
    })
}

/// Zero-copy read-only pointer to contiguous FP64 node poses `[total_nodes, 7]`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_poses_ptr(handle: *const FgWorldHandle) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.world.state.poses.as_ptr() as *const f64,
        None => ptr::null(),
    }
}

/// Zero-copy read-only pointer to contiguous FP64 node velocities `[total_nodes, 6]`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_vels_ptr(handle: *const FgWorldHandle) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.world.state.vels.as_ptr() as *const f64,
        None => ptr::null(),
    }
}

/// Zero-copy read-only pointer to contiguous FP64 per-tendon tensions `[num_tendons]`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_tensions_ptr(handle: *const FgWorldHandle) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.tension_cache.as_ptr(),
        None => ptr::null(),
    }
}

/// Zero-copy read-only pointer to contiguous FP64 per-site contact normal forces `[num_contact_sites]`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_contact_normals_ptr(
    handle: *const FgWorldHandle,
) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.world.state.contact_normal_forces.as_ptr(),
        None => ptr::null(),
    }
}

/// Query topology metadata, actuator dimensions, Schur route, and simulation time.
#[no_mangle]
pub unsafe extern "C" fn fg_world_get_info(
    handle: *const FgWorldHandle,
    out_info: *mut FgWorldInfo,
) -> c_int {
    let (Some(h), Some(out)) = (handle.as_ref(), out_info.as_mut()) else {
        clear_last_error();
        set_last_error("null pointer in fg_world_get_info");
        return -1;
    };
    ffi_catch("fg_world_get_info", || {
        let w = &h.world;
        *out = FgWorldInfo {
            num_bodies: w.analysis.num_bodies,
            num_free_bodies: w.analysis.num_free_bodies,
            num_beam_nodes: w.analysis.indexing.num_beam_nodes,
            total_nodes: w.analysis.indexing.total_nodes,
            num_beams: w.graph.beams.len(),
            num_tendons: w.graph.tendons.len(),
            num_tendon_actuators: w.num_tendon_actuators(),
            num_joint_actuators: w.num_joint_actuators(),
            num_total_actuators: w.num_total_actuators(),
            num_contact_sites: w.graph.contact_sites.len(),
            schur_route: route_to_i32(w.analysis.route),
            cyclomatic_number: w.analysis.cyclomatic_number,
            step_count: w.state.step_count,
            sim_time: w.state.time,
            failed: u8::from(w.state.failed),
        };
        Ok(())
    })
}

/// Compute mechanical energy and spatial momentum budget for conservation checks.
#[no_mangle]
pub unsafe extern "C" fn fg_world_get_energy_momentum(
    handle: *const FgWorldHandle,
    out_em: *mut FgEnergyMomentum,
) -> c_int {
    let (Some(h), Some(out)) = (handle.as_ref(), out_em.as_mut()) else {
        clear_last_error();
        set_last_error("null pointer in fg_world_get_energy_momentum");
        return -1;
    };
    ffi_catch("fg_world_get_energy_momentum", || {
        let rep = h.world.energy_and_momentum();
        *out = FgEnergyMomentum {
            kinetic_energy: rep.kinetic_energy,
            elastic_energy: rep.elastic_energy,
            actuation_potential_energy: rep.actuation_potential_energy,
            gravity_potential_energy: rep.gravity_potential_energy,
            total_energy: rep.total_energy,
            linear_momentum: rep.linear_momentum.0,
            angular_momentum: rep.angular_momentum.0,
        };
        Ok(())
    })
}

/// Export the active `RigidFlexGraph` as a newly allocated JSON C string.
/// Caller must release the returned pointer via `fg_string_free`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_export_graph_json(handle: *const FgWorldHandle) -> *mut c_char {
    ffi_catch_ptr("fg_world_export_graph_json", || {
        let h = handle
            .as_ref()
            .ok_or_else(|| "null handle in fg_world_export_graph_json".to_string())?;
        let s = h.world.graph.to_json_string().map_err(|e| e.to_string())?;
        let cs = CString::new(s).map_err(|e| format!("interior NUL in graph JSON: {e}"))?;
        Ok(cs.into_raw())
    })
}

/// Destroy a single-world handle previously returned by `fg_world_create_*`.
#[no_mangle]
pub unsafe extern "C" fn fg_world_free(handle: *mut FgWorldHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 2. Vectorized Rayon RL Batch Handle (`FgBatchHandle`)
// ============================================================================

#[derive(Clone, Debug)]
enum ActuatorSlot {
    Tendon { aid: usize, members: Vec<usize> },
    Joint { aid: usize, j_idx: usize },
}

/// Precomputed per-actuator metadata for fast lock-free telemetry extraction in `fg_batch_step_into`.
#[derive(Clone, Debug)]
struct BatchActuatorMap {
    /// Unified actuator entries sorted canonically by `(actuator_id, kind_rank)`.
    slot_entries: Vec<ActuatorSlot>,
    /// IMU body index matching `flexgraph.env.FlexGraphEnv` (`0` unless body 0 is fixed).
    imu_body_idx: usize,
    /// Total mass of non-fixed rigid bodies (kg) for normal-force weight normalization.
    total_free_mass_kg: f64,
    /// Per-contact-site lateral side sign (`+1` left y>0, `-1` right y<0, `0` center).
    site_side_signs: Vec<f64>,
}

impl BatchActuatorMap {
    fn from_world(w: &FlexGraphWorld) -> Self {
        let mut t_ids: Vec<usize> = w.graph.tendons.iter().map(|t| t.actuator_id).collect();
        t_ids.sort_unstable();
        t_ids.dedup();
        let tendon_groups: Vec<(usize, Vec<usize>)> = t_ids
            .into_iter()
            .map(|aid| {
                let members: Vec<usize> = w
                    .graph
                    .tendons
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.actuator_id == aid)
                    .map(|(idx, _)| idx)
                    .collect();
                (aid, members)
            })
            .collect();

        let mut j_pairs: Vec<(usize, usize)> = w
            .graph
            .joints
            .iter()
            .enumerate()
            .filter_map(|(idx, j)| j.actuator_id.map(|aid| (aid, idx)))
            .collect();
        j_pairs.sort_by_key(|&(aid, _)| aid);
        j_pairs.dedup_by_key(|p| p.0);

        let mut combined: Vec<(usize, u8, ActuatorSlot)> =
            Vec::with_capacity(tendon_groups.len() + j_pairs.len());
        for (aid, members) in &tendon_groups {
            combined.push((
                *aid,
                0,
                ActuatorSlot::Tendon {
                    aid: *aid,
                    members: members.clone(),
                },
            ));
        }
        for &(aid, j_idx) in &j_pairs {
            combined.push((aid, 1, ActuatorSlot::Joint { aid, j_idx }));
        }
        combined.sort_by_key(|(aid, kind_rank, _)| (*aid, *kind_rank));
        let slot_entries = combined.into_iter().map(|(_, _, s)| s).collect();

        let imu_body_idx = if w.graph.bodies.len() <= 1 {
            0
        } else if w.graph.bodies[0].is_fixed {
            1
        } else {
            0
        };
        let total_free_mass_kg = w
            .graph
            .bodies
            .iter()
            .filter(|b| !b.is_fixed)
            .map(|b| b.mass)
            .sum::<f64>()
            .max(1e-3);
        let site_side_signs = w
            .graph
            .contact_sites
            .iter()
            .map(|s| {
                let y = s.local_pos.y();
                if y > 1e-4 {
                    1.0
                } else if y < -1e-4 {
                    -1.0
                } else {
                    0.0
                }
            })
            .collect();

        Self {
            slot_entries,
            imu_body_idx,
            total_free_mass_kg,
            site_side_signs,
        }
    }

    fn apply_global_actions(&self, actions: &[f64], w: &mut FlexGraphWorld) {
        for (slot, entry) in self.slot_entries.iter().enumerate() {
            if slot >= actions.len() {
                break;
            }
            match entry {
                ActuatorSlot::Tendon { aid, .. } => {
                    if let Some(dst) = w.state.actuation.tendon_servo_target.get_mut(*aid) {
                        *dst = actions[slot];
                    }
                }
                ActuatorSlot::Joint { aid, .. } => {
                    if let Some(dst) = w.state.actuation.joint_targets.get_mut(*aid) {
                        *dst = actions[slot];
                    }
                }
            }
        }
    }

    fn fill_global_act_state(&self, w: &FlexGraphWorld, dst: &mut [f64]) {
        for (slot, entry) in self.slot_entries.iter().enumerate() {
            match entry {
                ActuatorSlot::Tendon { aid, members } => {
                    let pos = w
                        .state
                        .actuation
                        .tendon_servo_pos
                        .get(*aid)
                        .copied()
                        .unwrap_or(0.0);
                    let vel = w
                        .state
                        .actuation
                        .tendon_servo_vel
                        .get(*aid)
                        .copied()
                        .unwrap_or(0.0);
                    let ten: f64 = members
                        .iter()
                        .map(|&tid| w.state.actuation.tendons[tid].tension)
                        .sum();
                    dst[slot * 3] = pos;
                    dst[slot * 3 + 1] = vel;
                    dst[slot * 3 + 2] = ten;
                }
                ActuatorSlot::Joint { j_idx, .. } => {
                    let js = measure_joint_state(w, *j_idx);
                    dst[slot * 3] = js[0];
                    dst[slot * 3 + 1] = js[1];
                    dst[slot * 3 + 2] = js[2];
                }
            }
        }
    }
}

/// Compute `(pos_or_angle, vel_or_rate, torque_or_force)` for one actuated joint.
fn measure_joint_state(w: &FlexGraphWorld, j_idx: usize) -> [f64; 3] {
    let j = &w.graph.joints[j_idx];
    let pa = w.state.poses[j.body_a];
    let pb = w.state.poses[j.body_b];
    let va = w.state.vels[j.body_a];
    let vb = w.state.vels[j.body_b];
    let torque = w
        .state
        .actuation
        .last_joint_torque
        .get(j_idx)
        .copied()
        .unwrap_or(0.0);

    match j.joint_type {
        JointType::Revolute { axis_local_a, .. } => {
            let axis_l = axis_local_a.normalized_or(Vec3::EZ);
            let axis_w = pa.rot.rotate(axis_l);
            let q_rel = pa.rot.conj().mul(pb.rot).canonical();
            let phi_rel = q_rel.log();
            let angle = phi_rel.dot(axis_l);
            let rate = (vb.ang() - va.ang()).dot(axis_w);
            [angle, rate, torque]
        }
        JointType::Prismatic {
            axis_local_a,
            anchor_a,
            anchor_b,
            ..
        } => {
            let axis_l = axis_local_a.normalized_or(Vec3::EX);
            let axis_w = pa.rot.rotate(axis_l);
            let ra = pa.rot.rotate(anchor_a);
            let rb = pb.rot.rotate(anchor_b);
            let disp = ((pb.pos + rb) - (pa.pos + ra)).dot(axis_w);
            let v_rel = (vb.lin() + vb.ang().cross(rb)) - (va.lin() + va.ang().cross(ra));
            let rate = v_rel.dot(axis_w);
            [disp, rate, torque]
        }
        _ => [0.0, 0.0, torque],
    }
}

/// Extract 7D EstNet contact/proprioceptive summary:
/// `[body_vx, body_vy, body_wz, wall_conf, wall_side, drag, slip]`.
fn compute_contact_summary(w: &FlexGraphWorld, map: &BatchActuatorMap) -> [f64; 7] {
    let sanitize = |x: f64, lo: f64, hi: f64| {
        if x.is_finite() {
            x.clamp(lo, hi)
        } else {
            0.0
        }
    };

    let (vx, vy, wz) = if map.imu_body_idx < w.state.poses.len() {
        let q = w.state.poses[map.imu_body_idx].rot;
        let v = w.state.vels[map.imu_body_idx];
        let vb = q.inv_rotate(v.lin());
        let wb = q.inv_rotate(v.ang());
        (
            sanitize(vb.x(), -3.0, 3.0),
            sanitize(vb.y(), -3.0, 3.0),
            sanitize(wb.z(), -6.0, 6.0),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let weight_n = map.total_free_mass_kg * 9.81;
    let n_sites = w.state.contact_normal_forces.len();
    let (wall_conf, wall_side, slip) = if n_sites > 0 {
        let mut n_sum = 0.0_f64;
        let mut side_net = 0.0_f64;
        let mut slip_sum = 0.0_f64;
        let mut active_cnt = 0usize;
        for i in 0..n_sites {
            let fn_i = w.state.contact_normal_forces[i];
            let fn_pos = if fn_i.is_finite() { fn_i.max(0.0) } else { 0.0 };
            n_sum += fn_pos;
            side_net += fn_pos * map.site_side_signs[i];
            if fn_pos > 1e-9 {
                let s = w.state.contact_slips[i];
                let mag = s[0].hypot(s[1]);
                if mag.is_finite() {
                    slip_sum += mag;
                }
                active_cnt += 1;
            }
        }
        let wc = (n_sum / weight_n.max(1e-3)).tanh();
        let ws = (side_net / n_sum.max(1e-3)).clamp(-1.0, 1.0);
        let sl = if active_cnt > 0 {
            sanitize(slip_sum / (active_cnt as f64), 0.0, 10.0)
        } else {
            0.0
        };
        (sanitize(wc, 0.0, 1.0), sanitize(ws, -1.0, 1.0), sl)
    } else {
        (0.0, 0.0, 0.0)
    };

    let n_ten = w.state.actuation.tendons.len();
    let ten_load = if n_ten > 0 {
        w.state
            .actuation
            .tendons
            .iter()
            .map(|t| t.tension.abs())
            .sum::<f64>()
            / ((n_ten as f64) * 40.0)
    } else {
        0.0
    };
    let n_jnt = w.state.actuation.last_joint_torque.len();
    let jnt_load = if n_jnt > 0 {
        w.state
            .actuation
            .last_joint_torque
            .iter()
            .map(|t| t.abs())
            .sum::<f64>()
            / ((n_jnt as f64) * 2.5)
    } else {
        0.0
    };
    let drag = sanitize((ten_load + jnt_load).tanh(), 0.0, 1.0);

    [vx, vy, wz, wall_conf, wall_side, drag, slip]
}

/// Vectorized Rayon-parallel multi-environment simulation handle for RL training & benchmarking.
pub struct FgBatchHandle {
    worlds: Vec<FlexGraphWorld>,
    dt: f64,
    n_bodies: usize,
    n_act: usize,
    n_beams: usize,
    total_nodes: usize,
    act_map: BatchActuatorMap,
    pool: Option<rayon::ThreadPool>,
}

impl FgBatchHandle {
    fn execute_in_pool<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => f(),
        }
    }
}

fn create_batch_handle(
    graph: RigidFlexGraph,
    config_json: Option<&str>,
    archetype_hint: Option<&str>,
    batch_size: usize,
    dt: f64,
    num_threads: usize,
) -> Result<*mut FgBatchHandle, String> {
    if batch_size == 0 {
        return Err("batch_size must be >= 1".into());
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(format!("invalid dt={dt} (must be finite and > 0)"));
    }
    let pool = if num_threads > 0 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .map_err(|e| format!("failed to build rayon ThreadPool({num_threads}): {e}"))?,
        )
    } else {
        None
    };

    let mut worlds = Vec::with_capacity(batch_size);
    for _ in 0..batch_size {
        let (solver_cfg, sdf) = build_solver_and_sdf(config_json, archetype_hint)?;
        let w = FlexGraphWorld::new(graph.clone(), sdf, solver_cfg).map_err(|e| e.to_string())?;
        worlds.push(w);
    }

    let first = &worlds[0];
    let n_bodies = first.analysis.num_bodies;
    let n_act = first.num_total_actuators();
    let n_beams = first.graph.beams.len();
    let total_nodes = first.total_nodes();
    let act_map = BatchActuatorMap::from_world(first);

    Ok(Box::into_raw(Box::new(FgBatchHandle {
        worlds,
        dt,
        n_bodies,
        n_act,
        n_beams,
        total_nodes,
        act_map,
        pool,
    })))
}

/// Create a Rayon-parallel batch of `batch_size` worlds from a JSON string (`RigidFlexGraph` or
/// archetype envelope). `num_threads == 0` uses the global Rayon thread pool.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_create_from_json(
    json_ptr: *const c_char,
    batch_size: usize,
    dt: f64,
    num_threads: usize,
) -> *mut FgBatchHandle {
    fg_batch_create_from_json_with_config(json_ptr, ptr::null(), batch_size, dt, num_threads)
}

/// Create a Rayon-parallel batch of `batch_size` worlds from a JSON string + optional `config_json`.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_create_from_json_with_config(
    json_ptr: *const c_char,
    config_json_ptr: *const c_char,
    batch_size: usize,
    dt: f64,
    num_threads: usize,
) -> *mut FgBatchHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgBatchHandle, String> {
        let g_str = read_c_str(json_ptr, "json_ptr")?;
        let c_str = read_opt_c_str(config_json_ptr)?;
        let graph = load_graph_from_json_str(g_str).map_err(|e| e.to_string())?;
        create_batch_handle(graph, c_str, None, batch_size, dt, num_threads)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_batch_create_from_json_with_config");
            ptr::null_mut()
        }
    }
}

/// Create a Rayon-parallel batch of `batch_size` worlds for one of the 5 built-in archetypes.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_create_archetype(
    archetype_name: *const c_char,
    config_json_ptr: *const c_char,
    batch_size: usize,
    dt: f64,
    num_threads: usize,
) -> *mut FgBatchHandle {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut FgBatchHandle, String> {
        let name = read_c_str(archetype_name, "archetype_name")?;
        let c_str = read_opt_c_str(config_json_ptr)?;
        let graph = build_archetype_by_name(name).map_err(|e| e.to_string())?;
        create_batch_handle(graph, c_str, Some(name), batch_size, dt, num_threads)
    }));
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            ptr::null_mut()
        }
        Err(_) => {
            set_last_error("panic inside fg_batch_create_archetype");
            ptr::null_mut()
        }
    }
}

/// Query `(n_bodies, n_act, n_beams)` of a batch handle. Any output pointer may be NULL.
/// Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_dims(
    handle: *const FgBatchHandle,
    out_n_bodies: *mut usize,
    out_n_act: *mut usize,
    out_n_beams: *mut usize,
) -> c_int {
    clear_last_error();
    let Some(h) = handle.as_ref() else {
        set_last_error("null handle in fg_batch_dims");
        return -1;
    };
    if let Some(p) = out_n_bodies.as_mut() {
        *p = h.n_bodies;
    }
    if let Some(p) = out_n_act.as_mut() {
        *p = h.n_act;
    }
    if let Some(p) = out_n_beams.as_mut() {
        *p = h.n_beams;
    }
    0
}

/// Return batch size `B` (0 if handle is NULL).
#[no_mangle]
pub unsafe extern "C" fn fg_batch_size(handle: *const FgBatchHandle) -> usize {
    handle.as_ref().map_or(0, |h| h.worlds.len())
}

/// Return total node count (`n_bodies + n_beam_nodes`) per env (0 if handle is NULL).
#[no_mangle]
pub unsafe extern "C" fn fg_batch_total_nodes(handle: *const FgBatchHandle) -> usize {
    handle.as_ref().map_or(0, |h| h.total_nodes)
}

/// Selectively reset environments where `mask_u8_ptr[i] != 0` in parallel via Rayon.
/// If `mask_u8_ptr` is NULL, resets all `B` environments. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_reset_mask(
    handle: *mut FgBatchHandle,
    mask_u8_ptr: *const u8,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_batch_reset_mask");
        return -1;
    };
    ffi_catch("fg_batch_reset_mask", || {
        let b = h.worlds.len();
        let mask_opt: Option<&[u8]> = if mask_u8_ptr.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(mask_u8_ptr, b))
        };
        let worlds = &mut h.worlds;
        match &h.pool {
            Some(pool) => pool.install(|| {
                worlds.par_iter_mut().enumerate().for_each(|(i, w)| {
                    if mask_opt.is_none_or(|m| m[i] != 0) {
                        w.reset();
                    }
                });
            }),
            None => {
                worlds.par_iter_mut().enumerate().for_each(|(i, w)| {
                    if mask_opt.is_none_or(|m| m[i] != 0) {
                        w.reset();
                    }
                });
            }
        }
        Ok(())
    })
}

/// Step all `B` environments for `substeps` in parallel via Rayon and write outputs directly into
/// caller-owned contiguous row-major FP64/u8 buffers (any output pointer may be NULL to skip):
///
/// - `actions_ptr`: `[B, N_act]` f64 in canonical `actuator_id` order (NULL keeps current targets)
/// - `out_poses`: `[B, N_b, 7]` f64 (`[px, py, pz, qx, qy, qz, qw]` of rigid bodies `0..N_b`)
/// - `out_vels`: `[B, N_b, 6]` f64 (`[vx, vy, vz, wx, wy, wz]` of rigid bodies `0..N_b`)
/// - `out_act_state`: `[B, N_act, 3]` f64 (`[pos_or_len, vel, tension_or_torque]`) in canonical `actuator_id` order
/// - `out_contact_summary`: `[B, 7]` f64 (`[body_vx, body_vy, body_wz, wall_conf, wall_side, drag, slip]`)
/// - `out_failed_u8`: `[B]` u8 (`1` if failed, `0` otherwise)
///
/// Returns `0` on success (even if individual envs set `out_failed_u8[i] = 1`), negative on API error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_batch_step_into(
    handle: *mut FgBatchHandle,
    substeps: usize,
    actions_ptr: *const f64,
    out_poses: *mut f64,
    out_vels: *mut f64,
    out_act_state: *mut f64,
    out_contact_summary: *mut f64,
    out_failed_u8: *mut u8,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_batch_step_into");
        return -1;
    };

    ffi_catch("fg_batch_step_into", || {
        let b = h.worlds.len();
        let n_b = h.n_bodies;
        let n_act = h.n_act;
        let dt = ensure_finite_scalar(h.dt, "batch.dt")?;
        if !actions_ptr.is_null() && n_act > 0 {
            let total_act = checked_mul_slice_len(&[b, n_act], "actions_ptr")?;
            let _ = checked_f64_slice(actions_ptr, total_act, "actions_ptr")?;
        }
        if !out_poses.is_null() && n_b > 0 {
            let n = checked_mul_slice_len(&[b, n_b, 7], "out_poses")?;
            check_f64_byte_len(n, "out_poses")?;
            ensure_aligned_f64_ptr(out_poses as *const f64, n, "out_poses")?;
        }
        if !out_vels.is_null() && n_b > 0 {
            let n = checked_mul_slice_len(&[b, n_b, 6], "out_vels")?;
            check_f64_byte_len(n, "out_vels")?;
            ensure_aligned_f64_ptr(out_vels as *const f64, n, "out_vels")?;
        }
        if !out_act_state.is_null() && n_act > 0 {
            let n = checked_mul_slice_len(&[b, n_act, 3], "out_act_state")?;
            check_f64_byte_len(n, "out_act_state")?;
            ensure_aligned_f64_ptr(out_act_state as *const f64, n, "out_act_state")?;
        }
        if !out_contact_summary.is_null() {
            let n = checked_mul_slice_len(&[b, 7], "out_contact_summary")?;
            check_f64_byte_len(n, "out_contact_summary")?;
            ensure_aligned_f64_ptr(out_contact_summary as *const f64, n, "out_contact_summary")?;
        }

        let actions_addr = actions_ptr as usize;
        let poses_addr = out_poses as usize;
        let vels_addr = out_vels as usize;
        let act_addr = out_act_state as usize;
        let summary_addr = out_contact_summary as usize;
        let failed_addr = out_failed_u8 as usize;

        let act_map = &h.act_map;
        let worlds = &mut h.worlds;
        let mut run = || {
            worlds.par_iter_mut().enumerate().for_each(|(i, w)| {
                if actions_addr != 0 && n_act > 0 {
                    let act_slice = std::slice::from_raw_parts(
                        (actions_addr as *const f64).add(i * n_act),
                        n_act,
                    );
                    act_map.apply_global_actions(act_slice, w);
                }

                let step_failed = if substeps > 0 {
                    match w.step_n_in_batch(substeps, dt) {
                        Ok(d) => d.failed || w.state.failed,
                        Err(_) => {
                            w.state.failed = true;
                            true
                        }
                    }
                } else {
                    w.state.failed
                };

                if poses_addr != 0 && n_b > 0 {
                    let dst = (poses_addr as *mut f64).add(i * n_b * 7);
                    let src = w.state.poses.as_ptr() as *const f64;
                    ptr::copy_nonoverlapping(src, dst, n_b * 7);
                }

                if vels_addr != 0 && n_b > 0 {
                    let dst = (vels_addr as *mut f64).add(i * n_b * 6);
                    let src = w.state.vels.as_ptr() as *const f64;
                    ptr::copy_nonoverlapping(src, dst, n_b * 6);
                }

                if act_addr != 0 && n_act > 0 {
                    let dst = std::slice::from_raw_parts_mut(
                        (act_addr as *mut f64).add(i * n_act * 3),
                        n_act * 3,
                    );
                    act_map.fill_global_act_state(w, dst);
                }

                if summary_addr != 0 {
                    let dst = std::slice::from_raw_parts_mut(
                        (summary_addr as *mut f64).add(i * 7),
                        7,
                    );
                    let summary = compute_contact_summary(w, act_map);
                    dst.copy_from_slice(&summary);
                }

                if failed_addr != 0 {
                    *(failed_addr as *mut u8).add(i) = u8::from(step_failed);
                }
            });
        };

        match &h.pool {
            Some(pool) => pool.install(run),
            None => run(),
        }
        Ok(())
    })
}

/// Copy per-site normal forces `[B, num_contact_sites]` from a `FgBatchHandle`.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_get_site_normals_into(
    handle: *const FgBatchHandle,
    out_normals: *mut f64,
    out_len: usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_batch_get_site_normals_into");
        return -1;
    };
    ffi_catch("fg_batch_get_site_normals_into", || {
        let b = h.worlds.len();
        let n_sites = h.worlds[0].state.contact_normal_forces.len();
        let req = checked_mul_slice_len(&[b, n_sites], "out_normals")?;
        if req == 0 {
            return Ok(());
        }
        if out_len < req {
            return Err(format!("out_normals buffer too small: got {out_len}, need {req}"));
        }
        let dst_all = checked_f64_mut_slice(out_normals, req, "out_normals")?;
        for (i, w) in h.worlds.iter().enumerate() {
            let dst = &mut dst_all[i * n_sites..(i + 1) * n_sites];
            dst.copy_from_slice(&w.state.contact_normal_forces);
        }
        Ok(())
    })
}

/// Copy ALL nodes (rigid bodies + beam interior nodes) for all `B` environments into
/// `out_poses [B, total_nodes, 7]` and/or `out_vels [B, total_nodes, 6]`. Either may be NULL.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_get_all_nodes_into(
    handle: *const FgBatchHandle,
    out_poses: *mut f64,
    out_vels: *mut f64,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_batch_get_all_nodes_into");
        return -1;
    };
    ffi_catch("fg_batch_get_all_nodes_into", || {
        let b = h.worlds.len();
        let n = h.total_nodes;
        if !out_poses.is_null() && n > 0 {
            let _ = checked_mul_slice_len(&[b, n, 7], "out_poses")?;
        }
        if !out_vels.is_null() && n > 0 {
            let _ = checked_mul_slice_len(&[b, n, 6], "out_vels")?;
        }
        let poses_addr = out_poses as usize;
        let vels_addr = out_vels as usize;

        h.execute_in_pool(|| {
            h.worlds.par_iter().enumerate().for_each(|(i, w)| {
                if poses_addr != 0 && n > 0 {
                    let dst = (poses_addr as *mut f64).add(i * n * 7);
                    let src = w.state.poses.as_ptr() as *const f64;
                    ptr::copy_nonoverlapping(src, dst, n * 7);
                }
                if vels_addr != 0 && n > 0 {
                    let dst = (vels_addr as *mut f64).add(i * n * 6);
                    let src = w.state.vels.as_ptr() as *const f64;
                    ptr::copy_nonoverlapping(src, dst, n * 6);
                }
            });
        });
        Ok(())
    })
}

/// Update per-environment domain randomization multipliers on a `FgBatchHandle`.
/// Any optional slice pointer (`mask_u8_ptr`, `mass_scale_ptr`, `mu_scale_ptr`, `rolling_scale_ptr`,
/// `clutch_drag_ptr`) may be NULL; non-null buffers must have length `batch_size`.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_set_env_params(
    handle: *mut FgBatchHandle,
    mask_u8_ptr: *const u8,
    mass_scale_ptr: *const f64,
    mu_scale_ptr: *const f64,
    rolling_scale_ptr: *const f64,
    clutch_drag_ptr: *const f64,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_batch_set_env_params");
        return -1;
    };
    ffi_catch("fg_batch_set_env_params", || {
        let b = h.worlds.len();
        let mask: Vec<bool> = if mask_u8_ptr.is_null() {
            vec![true; b]
        } else {
            std::slice::from_raw_parts(mask_u8_ptr, b)
                .iter()
                .map(|&v| v != 0)
                .collect()
        };
        let ms_s = if mass_scale_ptr.is_null() {
            None
        } else {
            Some(checked_f64_slice(mass_scale_ptr, b, "mass_scale_ptr")?)
        };
        let mu_s = if mu_scale_ptr.is_null() {
            None
        } else {
            Some(checked_f64_slice(mu_scale_ptr, b, "mu_scale_ptr")?)
        };
        let rl_s = if rolling_scale_ptr.is_null() {
            None
        } else {
            Some(checked_f64_slice(rolling_scale_ptr, b, "rolling_scale_ptr")?)
        };
        let cd_s = if clutch_drag_ptr.is_null() {
            None
        } else {
            Some(checked_f64_slice(clutch_drag_ptr, b, "clutch_drag_ptr")?)
        };
        for (i, w) in h.worlds.iter_mut().enumerate() {
            if !mask[i] {
                continue;
            }
            w.apply_domain_rand(
                ms_s.map(|v| v[i]),
                mu_s.map(|v| v[i]),
                rl_s.map(|v| v[i]),
                cd_s.map(|v| v[i]),
            );
        }
        Ok(())
    })
}

/// Update full 9-parameter domain randomization across masked environments of a [`FgBatchHandle`].
/// Any NULL parameter pointer leaves that parameter unchanged. Returns `0` on success.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_batch_set_env_params_v2(
    handle: *mut FgBatchHandle,
    mask_u8_ptr: *const u8,
    mass_scale_ptr: *const f64,
    mu_scale_ptr: *const f64,
    rolling_scale_ptr: *const f64,
    clutch_drag_ptr: *const f64,
    beam_stiffness_ptr: *const f64,
    tendon_stiffness_ptr: *const f64,
    tendon_slack_delta_ptr: *const f64,
    joint_kp_ptr: *const f64,
    joint_kd_ptr: *const f64,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_batch_set_env_params_v2");
        return -1;
    };
    ffi_catch("fg_batch_set_env_params_v2", || {
        let b = h.worlds.len();
        let mask: Vec<bool> = if mask_u8_ptr.is_null() {
            vec![true; b]
        } else {
            std::slice::from_raw_parts(mask_u8_ptr, b)
                .iter()
                .map(|&v| v != 0)
                .collect()
        };
        let opt_slice = |ptr: *const f64, name: &str| -> Result<Option<&[f64]>, String> {
            if ptr.is_null() {
                Ok(None)
            } else {
                Ok(Some(checked_f64_slice(ptr, b, name)?))
            }
        };
        let ms_s = opt_slice(mass_scale_ptr, "mass_scale_ptr")?;
        let mu_s = opt_slice(mu_scale_ptr, "mu_scale_ptr")?;
        let rl_s = opt_slice(rolling_scale_ptr, "rolling_scale_ptr")?;
        let cd_s = opt_slice(clutch_drag_ptr, "clutch_drag_ptr")?;
        let bs_s = opt_slice(beam_stiffness_ptr, "beam_stiffness_ptr")?;
        let ts_s = opt_slice(tendon_stiffness_ptr, "tendon_stiffness_ptr")?;
        let sd_s = opt_slice(tendon_slack_delta_ptr, "tendon_slack_delta_ptr")?;
        let kp_s = opt_slice(joint_kp_ptr, "joint_kp_ptr")?;
        let kd_s = opt_slice(joint_kd_ptr, "joint_kd_ptr")?;
        for (i, w) in h.worlds.iter_mut().enumerate() {
            if !mask[i] {
                continue;
            }
            w.apply_domain_rand_v2(
                ms_s.map(|v| v[i]),
                mu_s.map(|v| v[i]),
                rl_s.map(|v| v[i]),
                cd_s.map(|v| v[i]),
                bs_s.map(|v| v[i]),
                ts_s.map(|v| v[i]),
                sd_s.map(|v| v[i]),
                kp_s.map(|v| v[i]),
                kd_s.map(|v| v[i]),
            );
        }
        Ok(())
    })
}

/// Destroy a batch handle previously returned by `fg_batch_create_*`.
#[no_mangle]
pub unsafe extern "C" fn fg_batch_destroy(handle: *mut FgBatchHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 3. Pure-Rust 6-DOF ROM Handles (`FgRomWorldHandle`, `FgRomBatchHandle`)
// ============================================================================

/// C-ABI step diagnostics returned by `fg_rom_world_step`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgRomStepDiag {
    pub step_index: u64,
    pub sim_time: f64,
    pub rebuilt_tangent: u8,
    pub active_wheel_contacts: usize,
    pub active_bow_contacts: usize,
    pub max_quat_norm_err: f64,
    pub failed: u8,
}

impl From<RomStepDiag> for FgRomStepDiag {
    fn from(d: RomStepDiag) -> Self {
        Self {
            step_index: d.step_index,
            sim_time: d.sim_time,
            rebuilt_tangent: u8::from(d.rebuilt_tangent),
            active_wheel_contacts: d.active_wheel_contacts,
            active_bow_contacts: d.active_bow_contacts,
            max_quat_norm_err: d.max_quat_norm_err,
            failed: u8::from(d.failed),
        }
    }
}

/// C-ABI telemetry dimension metadata returned by `fg_rom_world_telemetry_dims` and
/// `fg_rom_batch_telemetry_dims`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgRomTelemetryDims {
    pub n_plates: usize,
    pub n_segments: usize,
    pub n_tendon_servos: usize,
    pub n_tendons: usize,
    pub n_sites: usize,
    pub n_joint_actuators: usize,
    pub n_total_actuators: usize,
}

impl From<RomTelemetryDims> for FgRomTelemetryDims {
    fn from(d: RomTelemetryDims) -> Self {
        Self {
            n_plates: d.n_plates,
            n_segments: d.n_segments,
            n_tendon_servos: d.n_tendon_servos,
            n_tendons: d.n_tendons,
            n_sites: d.n_sites,
            n_joint_actuators: d.n_joint_actuators,
            n_total_actuators: d.n_total_actuators,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct FfiRomConfigJson {
    implicit_contact: Option<bool>,
    strip_bow_contact: Option<bool>,
    plate_shell_contact: Option<bool>,
    tangent_interval: Option<usize>,
    include_nonlinear_hessian: Option<bool>,
    world_fixed_inertia: Option<bool>,
    enable_body_collision: Option<bool>,
    body_collision_k: Option<f64>,
    body_collision_c: Option<f64>,
    body_collision_mu: Option<f64>,
    use_generic_rom: Option<bool>,
    world_sdf: Option<String>,
    ground_geom: Option<[f64; 5]>,
    ground_mat_id: Option<usize>,
    world_sdf_spec: Option<FfiSdfWorldSpec>,
}

enum RomWorldKind {
    SerpWorm(Box<RomSerpWormWorld>),
    Generic(Box<GenericRomWorld>),
}

impl RomWorldKind {
    fn dims(&self) -> FgRomTelemetryDims {
        match self {
            RomWorldKind::SerpWorm(w) => w.telemetry_dims().into(),
            RomWorldKind::Generic(w) => FgRomTelemetryDims {
                n_plates: w.num_bodies(),
                n_segments: w.last_edge_wall_force.len(),
                n_tendon_servos: w.tendon_actuator_ids.len(),
                n_tendons: w.actuation.tendons.len(),
                n_sites: w.contact_states.len(),
                n_joint_actuators: w.joint_actuator_ids.len(),
                n_total_actuators: w.num_total_actuators(),
            },
        }
    }

    fn poses(&self) -> &[Se3] {
        match self {
            RomWorldKind::SerpWorm(w) => &w.poses,
            RomWorldKind::Generic(w) => &w.poses,
        }
    }

    fn vels(&self) -> &[Vec6] {
        match self {
            RomWorldKind::SerpWorm(w) => &w.vels,
            RomWorldKind::Generic(w) => &w.vels,
        }
    }

    fn contact_normal_forces(&self) -> &[f64] {
        match self {
            RomWorldKind::SerpWorm(w) => &w.contact_normal_forces,
            RomWorldKind::Generic(w) => &w.contact_normal_forces,
        }
    }

    fn reset(&mut self) {
        match self {
            RomWorldKind::SerpWorm(w) => w.reset(),
            RomWorldKind::Generic(w) => w.reset(),
        }
    }

    fn set_all_targets(&mut self, targets: &[f64]) {
        match self {
            RomWorldKind::SerpWorm(w) => w.set_all_targets(targets),
            RomWorldKind::Generic(w) => w.set_all_targets(targets),
        }
    }

    fn step_n(&mut self, steps: usize, dt: f64) -> Result<RomStepDiag, fg_solver::SolverError> {
        match self {
            RomWorldKind::SerpWorm(w) => w.step_n(steps, dt),
            RomWorldKind::Generic(w) => w.step_n(steps, dt),
        }
    }

    fn export_rom_json(&self) -> Result<String, String> {
        match self {
            RomWorldKind::SerpWorm(w) => w.rom.to_json_string().map_err(|e| e.to_string()),
            RomWorldKind::Generic(w) => {
                let protos: Vec<&_> = w.prototypes.iter().map(Arc::as_ref).collect();
                serde_json::to_string(&serde_json::json!({"generic_prototypes": protos}))
                    .map_err(|e| e.to_string())
            }
        }
    }
}

/// Opaque single-environment pure-Rust FP64 ROM handle (`RomSerpWormWorld` or `GenericRomWorld`).
pub struct FgRomWorldHandle {
    world: RomWorldKind,
}

enum RomBatchKind {
    SerpWorm(RomBatchPool),
    Generic {
        envs: Vec<GenericRomWorld>,
        pool: Option<rayon::ThreadPool>,
    },
}

/// Opaque Rayon-parallel batch pool of pure-Rust FP64 ROM worlds.
pub struct FgRomBatchHandle {
    kind: RomBatchKind,
}

impl FgRomBatchHandle {
    fn batch_size(&self) -> usize {
        match &self.kind {
            RomBatchKind::SerpWorm(p) => p.batch_size(),
            RomBatchKind::Generic { envs, .. } => envs.len(),
        }
    }

    fn dims(&self) -> FgRomTelemetryDims {
        match &self.kind {
            RomBatchKind::SerpWorm(p) => p.envs[0].telemetry_dims().into(),
            RomBatchKind::Generic { envs, .. } => {
                let w = &envs[0];
                FgRomTelemetryDims {
                    n_plates: w.num_bodies(),
                    n_segments: w.last_edge_wall_force.len(),
                    n_tendon_servos: w.tendon_actuator_ids.len(),
                    n_tendons: w.actuation.tendons.len(),
                    n_sites: w.contact_states.len(),
                    n_joint_actuators: w.joint_actuator_ids.len(),
                    n_total_actuators: w.num_total_actuators(),
                }
            }
        }
    }
}

fn is_serpworm_fastpath_graph(graph: &RigidFlexGraph) -> bool {
    let nb = graph.bodies.len();
    if nb < 2 || !nb.is_multiple_of(2) || graph.bodies.iter().any(|b| b.is_fixed) {
        return false;
    }
    let n_seg = nb / 2;
    if graph.beams.len() != 8 * n_seg {
        return false;
    }
    (0..n_seg).all(|s| {
        (0..8).all(|k| {
            let b = &graph.beams[8 * s + k];
            b.body_a == 2 * s
                && b.body_b == Some(2 * s + 1)
                && matches!(b.section, fg_math::BeamSection::Rectangular { .. })
        })
    })
}

fn build_rom_cfg_and_sdf(
    cfg_str: Option<&str>,
    archetype_hint: Option<&str>,
) -> Result<(RomSerpWormConfig, WorldSdf, bool), String> {
    let parsed: FfiRomConfigJson = match cfg_str {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("invalid rom config_json: {e}"))?
        }
        _ => FfiRomConfigJson::default(),
    };
    let mut rom_cfg = RomSerpWormConfig::default();
    if let Some(v) = parsed.implicit_contact {
        rom_cfg.implicit_contact = v;
    }
    if let Some(v) = parsed.strip_bow_contact {
        rom_cfg.strip_bow_contact = v;
    }
    if let Some(v) = parsed.plate_shell_contact {
        rom_cfg.plate_shell_contact = v;
    }
    if let Some(v) = parsed.tangent_interval {
        rom_cfg.tangent_interval = v.max(1);
    }
    if let Some(v) = parsed.include_nonlinear_hessian {
        rom_cfg.include_nonlinear_hessian = v;
    }
    if let Some(v) = parsed.world_fixed_inertia {
        rom_cfg.world_fixed_inertia = v;
    }
    if let Some(v) = parsed.enable_body_collision {
        rom_cfg.enable_body_collision = v;
    }
    if let Some(v) = parsed.body_collision_k {
        rom_cfg.body_collision_k = ensure_finite_scalar(v, "body_collision_k")?.max(0.0);
    }
    if let Some(v) = parsed.body_collision_c {
        rom_cfg.body_collision_c = ensure_finite_scalar(v, "body_collision_c")?.max(0.0);
    }
    if let Some(v) = parsed.body_collision_mu {
        rom_cfg.body_collision_mu = ensure_finite_scalar(v, "body_collision_mu")?.max(0.0);
    }

    let sdf = if parsed.world_sdf_spec.is_some()
        || parsed.world_sdf.is_some()
        || parsed.ground_geom.is_some()
        || parsed.ground_mat_id.is_some()
    {
        let (_, s) = build_solver_and_sdf(cfg_str, archetype_hint)?;
        s
    } else if let Some(name) = archetype_hint {
        build_archetype_default_world(name).unwrap_or_else(|_| WorldSdf::flat_ground())
    } else {
        WorldSdf::flat_ground()
    };

    Ok((rom_cfg, sdf, parsed.use_generic_rom.unwrap_or(false)))
}

fn create_rom_world_inner(
    graph: RigidFlexGraph,
    hints: Option<GraphRomSpec>,
    rom_str: Option<&str>,
    cfg_str: Option<&str>,
    archetype_hint: Option<&str>,
    fit_samples: usize,
) -> Result<*mut FgRomWorldHandle, String> {
    let (rom_cfg, sdf, force_generic) = build_rom_cfg_and_sdf(cfg_str, archetype_hint)?;
    let ns = if fit_samples == 0 { 64 } else { fit_samples };

    let kind = if let Some(rs) = rom_str.filter(|s| !s.trim().is_empty()) {
        let rom = Arc::new(
            SteelStripRom::from_json_str(rs).map_err(|e| format!("invalid rom_json: {e}"))?,
        );
        let world = RomSerpWormWorld::new(graph, rom, sdf, rom_cfg).map_err(|e| e.to_string())?;
        RomWorldKind::SerpWorm(Box::new(world))
    } else if !force_generic && hints.is_none() && is_serpworm_fastpath_graph(&graph) {
        let rom = Arc::new(
            SteelStripRom::fit_from_serpworm_graph(&graph, ns).map_err(|e| e.to_string())?,
        );
        let world = RomSerpWormWorld::new(graph, rom, sdf, rom_cfg).map_err(|e| e.to_string())?;
        RomWorldKind::SerpWorm(Box::new(world))
    } else {
        let world = GenericRomWorld::from_graph(graph, hints.as_ref(), sdf, rom_cfg, ns)
            .map_err(|e| e.to_string())?;
        RomWorldKind::Generic(Box::new(world))
    };

    Ok(Box::into_raw(Box::new(FgRomWorldHandle { world: kind })))
}

/// Create a calibrated pure-Rust 6-DOF ROM world for any archetype (`serpworm_*`,
/// `bristle_worm`, `tendon_endoscope_3d`, `flexspine_centipede`, `tensegrity_6bar`,
/// `soft_octopus_arm_der`, `rigid_flex_grid_4x4`).
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_create_archetype(
    archetype_name: *const c_char,
    rom_json: *const c_char,
    config_json: *const c_char,
    fit_samples: usize,
) -> *mut FgRomWorldHandle {
    ffi_catch_ptr("fg_rom_world_create_archetype", || {
        let name = read_c_str(archetype_name, "archetype_name")?;
        let rom_str = read_opt_c_str(rom_json)?;
        let cfg_str = read_opt_c_str(config_json)?;
        let graph = build_archetype_by_name(name).map_err(|e| e.to_string())?;
        create_rom_world_inner(graph, None, rom_str, cfg_str, Some(name), fit_samples)
    })
}

/// Create a calibrated pure-Rust 6-DOF ROM world from a serialized `RigidFlexGraph`,
/// `RigidFlexGraphWithRomHints`, or `{"archetype": ...}` JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_create_from_json(
    graph_json: *const c_char,
    rom_json: *const c_char,
    config_json: *const c_char,
    fit_samples: usize,
) -> *mut FgRomWorldHandle {
    ffi_catch_ptr("fg_rom_world_create_from_json", || {
        let g_str = read_c_str(graph_json, "graph_json")?;
        let rom_str = read_opt_c_str(rom_json)?;
        let cfg_str = read_opt_c_str(config_json)?;
        let (graph, hints) = match RigidFlexGraph::from_json_with_rom_hints(g_str) {
            Ok((g, h)) => (g, h),
            Err(_) => {
                let g = load_graph_from_json_str(g_str).map_err(|e| e.to_string())?;
                (g, None)
            }
        };
        create_rom_world_inner(graph, hints, rom_str, cfg_str, None, fit_samples)
    })
}

/// Export calibrated ROM coefficients as a newly allocated JSON C string (free with `fg_string_free`).
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_export_rom_json(
    handle: *const FgRomWorldHandle,
) -> *mut c_char {
    ffi_catch_ptr("fg_rom_world_export_rom_json", || {
        let h = handle
            .as_ref()
            .ok_or_else(|| "null handle in fg_rom_world_export_rom_json".to_string())?;
        let json = h.world.export_rom_json()?;
        let cs = CString::new(json).map_err(|e| format!("interior NUL in rom JSON: {e}"))?;
        Ok(cs.into_raw())
    })
}

/// Query full ROM telemetry dimension struct (`FgRomTelemetryDims`) for a single ROM world.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_telemetry_dims(
    handle: *const FgRomWorldHandle,
    out_dims: *mut FgRomTelemetryDims,
) -> c_int {
    let (Some(h), Some(out)) = (handle.as_ref(), out_dims.as_mut()) else {
        clear_last_error();
        set_last_error("null pointer in fg_rom_world_telemetry_dims");
        return -1;
    };
    ffi_catch("fg_rom_world_telemetry_dims", || {
        *out = h.world.dims();
        Ok(())
    })
}

/// Query `(n_plates, n_actuators, n_contact_sites)` for a ROM world handle.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_dims(
    handle: *const FgRomWorldHandle,
    out_plates: *mut usize,
    out_actuators: *mut usize,
    out_sites: *mut usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_world_dims");
        return -1;
    };
    ffi_catch("fg_rom_world_dims", || {
        let d = h.world.dims();
        if !out_plates.is_null() {
            *out_plates = d.n_plates;
        }
        if !out_actuators.is_null() {
            *out_actuators = d.n_total_actuators;
        }
        if !out_sites.is_null() {
            *out_sites = d.n_sites;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_reset(handle: *mut FgRomWorldHandle) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_world_reset");
        return -1;
    };
    ffi_catch("fg_rom_world_reset", || {
        h.world.reset();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_set_targets(
    handle: *mut FgRomWorldHandle,
    targets_ptr: *const f64,
    len: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_world_set_targets");
        return -1;
    };
    ffi_catch("fg_rom_world_set_targets", || {
        let slice = checked_f64_slice(targets_ptr, len, "targets")?;
        h.world.set_all_targets(slice);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_step(
    handle: *mut FgRomWorldHandle,
    steps: usize,
    dt: f64,
    out_diag: *mut FgRomStepDiag,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_world_step");
        return -1;
    };
    ffi_catch("fg_rom_world_step", || {
        ensure_finite_scalar(dt, "dt")?;
        let diag = h.world.step_n(steps, dt).map_err(|e| e.to_string())?;
        if !out_diag.is_null() {
            *out_diag = diag.into();
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_poses_ptr(handle: *const FgRomWorldHandle) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.world.poses().as_ptr() as *const f64,
        None => ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_vels_ptr(handle: *const FgRomWorldHandle) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.world.vels().as_ptr() as *const f64,
        None => ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_contact_normals_ptr(
    handle: *const FgRomWorldHandle,
) -> *const f64 {
    match handle.as_ref() {
        Some(h) => h.world.contact_normal_forces().as_ptr(),
        None => ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_free(handle: *mut FgRomWorldHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Clone a calibrated [`FgRomWorldHandle`] into a Rayon-parallel [`FgRomBatchHandle`] of size `batch_size`.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_batch_create_from_world(
    template: *const FgRomWorldHandle,
    batch_size: usize,
    num_threads: usize,
) -> *mut FgRomBatchHandle {
    ffi_catch_ptr("fg_rom_batch_create_from_world", || {
        let t = template
            .as_ref()
            .ok_or_else(|| "null template in fg_rom_batch_create_from_world".to_string())?;
        if batch_size == 0 {
            return Err("batch_size must be >= 1".to_string());
        }
        let kind = match &t.world {
            RomWorldKind::SerpWorm(w) => {
                let pool = RomBatchPool::new(w, batch_size, num_threads)
                    .map_err(|e| e.to_string())?;
                RomBatchKind::SerpWorm(pool)
            }
            RomWorldKind::Generic(w) => {
                let pool = if num_threads > 0 {
                    Some(
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(num_threads)
                            .build()
                            .map_err(|e| format!("failed to build Rayon pool: {e}"))?,
                    )
                } else {
                    None
                };
                let envs = (0..batch_size).map(|_| w.as_ref().clone()).collect();
                RomBatchKind::Generic { envs, pool }
            }
        };
        Ok(Box::into_raw(Box::new(FgRomBatchHandle { kind })))
    })
}

/// Query full ROM telemetry dimensions (`FgRomTelemetryDims`) for a batched ROM handle.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_batch_telemetry_dims(
    handle: *const FgRomBatchHandle,
    out_dims: *mut FgRomTelemetryDims,
) -> c_int {
    let (Some(h), Some(out)) = (handle.as_ref(), out_dims.as_mut()) else {
        clear_last_error();
        set_last_error("null pointer in fg_rom_batch_telemetry_dims");
        return -1;
    };
    ffi_catch("fg_rom_batch_telemetry_dims", || {
        *out = h.dims();
        Ok(())
    })
}

/// Return `1` if `handle` uses `GenericRomWorld`, `0` if `RomSerpWormWorld`, `-1` if null.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_batch_is_generic(handle: *const FgRomBatchHandle) -> c_int {
    match handle.as_ref() {
        Some(h) => match &h.kind {
            RomBatchKind::Generic { .. } => 1,
            RomBatchKind::SerpWorm(_) => 0,
        },
        None => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_batch_reset_mask(
    handle: *mut FgRomBatchHandle,
    mask_ptr: *const u8,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_reset_mask");
        return -1;
    };
    ffi_catch("fg_rom_batch_reset_mask", || {
        let b = h.batch_size();
        let mask: Vec<bool> = if mask_ptr.is_null() {
            vec![true; b]
        } else {
            std::slice::from_raw_parts(mask_ptr, b)
                .iter()
                .map(|&v| v != 0)
                .collect()
        };
        match &mut h.kind {
            RomBatchKind::SerpWorm(pool) => pool.reset_mask(&mask),
            RomBatchKind::Generic { envs, pool } => {
                let mut run = || {
                    envs.par_iter_mut()
                        .zip(mask.par_iter())
                        .for_each(|(env, &do_reset)| {
                            if do_reset {
                                env.reset();
                            }
                        });
                };
                match pool {
                    Some(p) => p.install(run),
                    None => run(),
                }
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_batch_step_into(
    handle: *mut FgRomBatchHandle,
    substeps: usize,
    dt: f64,
    actions_ptr: *const f64,
    out_poses: *mut f64,
    out_vels: *mut f64,
    out_failed: *mut u8,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_step_into");
        return -1;
    };
    ffi_catch("fg_rom_batch_step_into", || {
        ensure_finite_scalar(dt, "dt")?;
        let b = h.batch_size();
        let dims = h.dims();
        let n_act = dims.n_total_actuators;
        let np = dims.n_plates;
        let act_len = checked_mul_slice_len(&[b, n_act], "actions_ptr")?;
        let actions = if actions_ptr.is_null() {
            None
        } else {
            Some(checked_f64_slice(actions_ptr, act_len, "actions_ptr")?)
        };
        if !out_poses.is_null() && np > 0 {
            let _ = checked_mul_slice_len(&[b, np, 7], "out_poses")?;
        }
        if !out_vels.is_null() && np > 0 {
            let _ = checked_mul_slice_len(&[b, np, 6], "out_vels")?;
        }

        match &mut h.kind {
            RomBatchKind::SerpWorm(pool) => {
                pool.step_batch_n(substeps, dt, actions)
                    .map_err(|e| e.to_string())?;
                for (i, env) in pool.envs.iter().enumerate() {
                    if !out_poses.is_null() && np > 0 {
                        ptr::copy_nonoverlapping(
                            env.poses.as_ptr() as *const f64,
                            out_poses.add(i * np * 7),
                            np * 7,
                        );
                    }
                    if !out_vels.is_null() && np > 0 {
                        ptr::copy_nonoverlapping(
                            env.vels.as_ptr() as *const f64,
                            out_vels.add(i * np * 6),
                            np * 6,
                        );
                    }
                    if !out_failed.is_null() {
                        *out_failed.add(i) = u8::from(env.failed);
                    }
                }
            }
            RomBatchKind::Generic { envs, pool } => {
                let mut step_fn = || -> Result<(), fg_solver::SolverError> {
                    envs.par_iter_mut().enumerate().try_for_each(|(idx, env)| {
                        if let Some(act) = actions {
                            let start = idx * n_act;
                            env.set_all_targets(&act[start..start + n_act]);
                        }
                        env.step_n(substeps, dt).map(|_| ())
                    })
                };
                match pool {
                    Some(p) => p.install(step_fn),
                    None => step_fn(),
                }
                .map_err(|e| e.to_string())?;
                for (i, env) in envs.iter().enumerate() {
                    if !out_poses.is_null() && np > 0 {
                        ptr::copy_nonoverlapping(
                            env.poses.as_ptr() as *const f64,
                            out_poses.add(i * np * 7),
                            np * 7,
                        );
                    }
                    if !out_vels.is_null() && np > 0 {
                        ptr::copy_nonoverlapping(
                            env.vels.as_ptr() as *const f64,
                            out_vels.add(i * np * 6),
                            np * 6,
                        );
                    }
                    if !out_failed.is_null() {
                        *out_failed.add(i) = u8::from(env.failed);
                    }
                }
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_rom_batch_free(handle: *mut FgRomBatchHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Set poses, velocities, and optional servo/joint targets across masked (or broadcast) batch ROM worlds.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_batch_set_state(
    handle: *mut FgRomBatchHandle,
    mask_ptr: *const u8,
    broadcast_single: u8,
    poses_ptr: *const f64,
    poses_len: usize,
    vels_ptr: *const f64,
    vels_len: usize,
    servo_pos_ptr: *const f64,
    servo_pos_len: usize,
    servo_target_ptr: *const f64,
    servo_target_len: usize,
    joint_target_ptr: *const f64,
    joint_target_len: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_set_state");
        return -1;
    };
    ffi_catch("fg_rom_batch_set_state", || {
        let b = h.batch_size();
        let d = h.dims();
        let src_rows = if broadcast_single != 0 { 1usize } else { b };
        let req_poses = checked_mul_slice_len(&[src_rows, d.n_plates, 7], "poses_ptr")?;
        let req_vels = checked_mul_slice_len(&[src_rows, d.n_plates, 6], "vels_ptr")?;
        let req_sv = checked_mul_slice_len(&[src_rows, d.n_tendon_servos], "servo_ptr")?;
        let req_jt = checked_mul_slice_len(&[src_rows, d.n_joint_actuators], "joint_target_ptr")?;

        let mask: Vec<bool> = if mask_ptr.is_null() {
            vec![true; b]
        } else {
            std::slice::from_raw_parts(mask_ptr, b)
                .iter()
                .map(|&v| v != 0)
                .collect()
        };

        let poses_opt = if !poses_ptr.is_null() && req_poses > 0 {
            if poses_len < req_poses {
                return Err(format!("poses_ptr too small: got {poses_len}, need {req_poses}"));
            }
            Some(checked_f64_slice(poses_ptr, req_poses, "poses_ptr")?)
        } else {
            None
        };
        let vels_opt = if !vels_ptr.is_null() && req_vels > 0 {
            if vels_len < req_vels {
                return Err(format!("vels_ptr too small: got {vels_len}, need {req_vels}"));
            }
            Some(checked_f64_slice(vels_ptr, req_vels, "vels_ptr")?)
        } else {
            None
        };
        let sv_pos_opt = if !servo_pos_ptr.is_null() && req_sv > 0 {
            if servo_pos_len < req_sv {
                return Err(format!(
                    "servo_pos_ptr too small: got {servo_pos_len}, need {req_sv}"
                ));
            }
            Some(checked_f64_slice(servo_pos_ptr, req_sv, "servo_pos_ptr")?)
        } else {
            None
        };
        let sv_tgt_opt = if !servo_target_ptr.is_null() && req_sv > 0 {
            if servo_target_len < req_sv {
                return Err(format!(
                    "servo_target_ptr too small: got {servo_target_len}, need {req_sv}"
                ));
            }
            Some(checked_f64_slice(
                servo_target_ptr,
                req_sv,
                "servo_target_ptr",
            )?)
        } else {
            None
        };
        let jt_opt = if !joint_target_ptr.is_null() && req_jt > 0 {
            if joint_target_len < req_jt {
                return Err(format!(
                    "joint_target_ptr too small: got {joint_target_len}, need {req_jt}"
                ));
            }
            Some(checked_f64_slice(
                joint_target_ptr,
                req_jt,
                "joint_target_ptr",
            )?)
        } else {
            None
        };

        let parse_row_se3 = |src: &[f64], row: usize| -> Vec<Se3> {
            let base = row * d.n_plates * 7;
            (0..d.n_plates)
                .map(|p| {
                    let o = base + p * 7;
                    Se3::new(
                        Vec3::new(src[o], src[o + 1], src[o + 2]),
                        Quat::new(src[o + 3], src[o + 4], src[o + 5], src[o + 6]).normalized(),
                    )
                })
                .collect()
        };
        let parse_row_v6 = |src: &[f64], row: usize| -> Vec<Vec6> {
            let base = row * d.n_plates * 6;
            (0..d.n_plates)
                .map(|p| {
                    let o = base + p * 6;
                    Vec6::from_parts(
                        Vec3::new(src[o], src[o + 1], src[o + 2]),
                        Vec3::new(src[o + 3], src[o + 4], src[o + 5]),
                    )
                })
                .collect()
        };

        match &mut h.kind {
            RomBatchKind::SerpWorm(pool) => {
                for (i, env) in pool.envs.iter_mut().enumerate() {
                    if !mask[i] {
                        continue;
                    }
                    let r = if broadcast_single != 0 { 0 } else { i };
                    let p_buf = poses_opt
                        .map(|s| parse_row_se3(s, r))
                        .unwrap_or_else(|| env.poses.clone());
                    let v_buf = vels_opt
                        .map(|s| parse_row_v6(s, r))
                        .unwrap_or_else(|| env.vels.clone());
                    env.set_state(&p_buf, &v_buf).map_err(|e| e.to_string())?;
                    if let Some(sv) = sv_pos_opt {
                        let s0 = r * d.n_tendon_servos;
                        for (k, &aid) in env.tendon_actuator_ids.iter().enumerate() {
                            if let Some(slot) = env.actuation.tendon_servo_pos.get_mut(aid) {
                                *slot = sv[s0 + k];
                            }
                        }
                    }
                    if let Some(st) = sv_tgt_opt {
                        let s0 = r * d.n_tendon_servos;
                        env.set_tendon_targets(&st[s0..s0 + d.n_tendon_servos]);
                    }
                    if let Some(jt) = jt_opt {
                        let s0 = r * d.n_joint_actuators;
                        env.set_joint_targets(&jt[s0..s0 + d.n_joint_actuators]);
                    }
                }
            }
            RomBatchKind::Generic { envs, .. } => {
                for (i, env) in envs.iter_mut().enumerate() {
                    if !mask[i] {
                        continue;
                    }
                    let r = if broadcast_single != 0 { 0 } else { i };
                    let p_buf = poses_opt
                        .map(|s| parse_row_se3(s, r))
                        .unwrap_or_else(|| env.poses.clone());
                    let v_buf = vels_opt
                        .map(|s| parse_row_v6(s, r))
                        .unwrap_or_else(|| env.vels.clone());
                    env.set_state(&p_buf, &v_buf).map_err(|e| e.to_string())?;
                    if let Some(sv) = sv_pos_opt {
                        let s0 = r * d.n_tendon_servos;
                        for (k, &aid) in env.tendon_actuator_ids.iter().take(d.n_tendon_servos).enumerate() {
                            if let Some(slot) = env.actuation.tendon_servo_pos.get_mut(aid) {
                                *slot = sv[s0 + k];
                            }
                        }
                    }
                    if let Some(st) = sv_tgt_opt {
                        let s0 = r * d.n_tendon_servos;
                        for (k, &aid) in env.tendon_actuator_ids.iter().take(d.n_tendon_servos).enumerate() {
                            if let Some(slot) = env.actuation.tendon_servo_target.get_mut(aid) {
                                *slot = st[s0 + k];
                            }
                        }
                    }
                    if let Some(jt) = jt_opt {
                        let s0 = r * d.n_joint_actuators;
                        for (k, &aid) in env.joint_actuator_ids.iter().enumerate() {
                            if let Some(slot) = env.actuation.joint_targets.get_mut(aid) {
                                *slot = jt[s0 + k];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// Update per-environment domain randomization, terrain, ground heightfield, pipe/wall SDF,
/// actuator gains/limits, and plate masses on masked environments cleanly.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_batch_set_env_params(
    handle: *mut FgRomBatchHandle,
    mask_ptr: *const u8,
    wheel_mu_ptr: *const f64,
    mass_scale_ptr: *const f64,
    plate_masses_ptr: *const f64,
    rayleigh_beta_ptr: *const f64,
    env_terrain_ptr: *const f64,
    env_dynamics_ptr: *const f64,
    ground_geom_ptr: *const f64,
    pipe_cfg_ptr: *const f64,
    wall_cfg_ptr: *const f64,
    yaw_params_ptr: *const f64,
    servo_params_ptr: *const f64,
    use_kelvin_floor: u8,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_set_env_params");
        return -1;
    };
    ffi_catch("fg_rom_batch_set_env_params", || {
        let b = h.batch_size();
        let d = h.dims();
        let np = d.n_plates;

        let mask: Vec<bool> = if mask_ptr.is_null() {
            vec![true; b]
        } else {
            std::slice::from_raw_parts(mask_ptr, b)
                .iter()
                .map(|&v| v != 0)
                .collect()
        };

        let opt_slice = |ptr: *const f64, cols: usize, name: &str| -> Result<Option<&[f64]>, String> {
            if ptr.is_null() {
                return Ok(None);
            }
            let len = checked_mul_slice_len(&[b, cols], name)?;
            Ok(Some(checked_f64_slice(ptr, len, name)?))
        };

        let wmu = opt_slice(wheel_mu_ptr, 1, "wheel_mu")?;
        let ms_s = opt_slice(mass_scale_ptr, 1, "mass_scale")?;
        let pm_s = opt_slice(plate_masses_ptr, np, "plate_masses")?;
        let rb_s = opt_slice(rayleigh_beta_ptr, 1, "rayleigh_beta")?;
        let terr_s = opt_slice(env_terrain_ptr, 5, "env_terrain")?;
        let dyn_s = opt_slice(env_dynamics_ptr, 8, "env_dynamics")?;
        let gg_s = opt_slice(ground_geom_ptr, 5, "ground_geom")?;
        let pipe_s = opt_slice(pipe_cfg_ptr, 12, "pipe_cfg")?;
        let wall_s = opt_slice(wall_cfg_ptr, 5, "wall_cfg")?;
        let yawp_s = opt_slice(yaw_params_ptr, 4, "yaw_params")?;
        let svp_s = opt_slice(servo_params_ptr, 2, "servo_params")?;

        match &mut h.kind {
            RomBatchKind::Generic { envs, .. } => {
                for (i, env) in envs.iter_mut().enumerate() {
                    if !mask[i] {
                        continue;
                    }
                    if let Some(rb) = rb_s {
                        env.rayleigh_beta = rb[i].max(0.0);
                    }
                    env.apply_domain_rand(
                        ms_s.map(|v| v[i]),
                        wmu.map(|v| v[i]),
                        terr_s.map(|et| et[i * 5]),
                        dyn_s.map(|ed| ed[i * 8 + 7]),
                    );
                }
                return Ok(());
            }
            RomBatchKind::SerpWorm(pool) => {
                for (i, env) in pool.envs.iter_mut().enumerate() {
                    if !mask[i] {
                        continue;
                    }
                    if let Some(et) = terr_s {
                        let t_row = &et[i * 5..(i + 1) * 5];
                        for s in &mut env.graph.contact_sites {
                            if let ContactMode::RatchetWheel {
                                rolling_resistance,
                                mu_lat_ratio,
                                ..
                            } = &mut s.mode
                            {
                                *rolling_resistance = t_row[0].max(0.0);
                                *mu_lat_ratio = t_row[4].max(0.0);
                            }
                        }
                    }
                    if let Some(ed) = dyn_s {
                        let d_row = &ed[i * 8..(i + 1) * 8];
                        for s in &mut env.graph.contact_sites {
                            if let ContactMode::RatchetWheel {
                                backlash_rad,
                                static_mu_ratio,
                                clutch_drag_nm,
                                ..
                            } = &mut s.mode
                            {
                                *backlash_rad = d_row[0].max(0.0);
                                *static_mu_ratio = d_row[1].max(1.0);
                                *clutch_drag_nm = d_row[7].max(0.0);
                            }
                            s.patch_radius = d_row[2].max(0.0);
                        }
                        for ten in &mut env.graph.tendons {
                            ten.capstan_mu_theta = d_row[3].max(0.0);
                            ten.stick_slip_enabled = ten.capstan_mu_theta > 0.0;
                            ten.slack = d_row[4].max(0.0);
                            ten.servo_deadband = d_row[6].max(0.0);
                        }
                        for jt in &mut env.graph.joints {
                            if jt.actuator_id.is_some() {
                                jt.static_friction = d_row[5].max(0.0);
                            }
                        }
                    }
                    if let Some(yp) = yawp_s {
                        let y_row = &yp[i * 4..(i + 1) * 4];
                        for jt in &mut env.graph.joints {
                            if jt.actuator_id.is_some() {
                                jt.kp = y_row[0].max(0.0);
                                jt.kd = y_row[1].max(0.0);
                                jt.torque_limit = y_row[2].max(0.0);
                                jt.speed_limit = y_row[3];
                            }
                        }
                    }
                    if let Some(sp) = svp_s {
                        let s_row = &sp[i * 2..(i + 1) * 2];
                        for ten in &mut env.graph.tendons {
                            ten.servo_torque_limit = s_row[0].max(0.0);
                            ten.servo_speed_limit = s_row[1].max(0.0);
                        }
                    }

                    let new_sdf =
                        if terr_s.is_some() || gg_s.is_some() || pipe_s.is_some() || wall_s.is_some() {
                            let mut lib = env.sdf.materials.clone();
                            if let Some(et) = terr_s {
                                let t_row = &et[i * 5..(i + 1) * 5];
                                if let Some(mat) = lib.get_mut(MAT_HARD_FLOOR) {
                                    mat.rolling_resistance = t_row[0].max(0.0);
                                    mat.rut_lat_k = t_row[3].max(0.0);
                                    mat.mu_lat_ratio = t_row[4].max(0.0);
                                    if use_kelvin_floor != 0
                                        && t_row[2] <= 1.0 + 1e-6
                                        && t_row[3] <= 1e-6
                                    {
                                        mat.normal_model =
                                            NormalContactModel::KelvinVoigt { kn: 5000.0, cn: 8.0 };
                                    } else {
                                        mat.normal_model = NormalContactModel::HuntCrossleyBekker {
                                            hc_k: t_row[1].max(0.0),
                                            hc_alpha: 3.5,
                                            soil_exp: 1.5,
                                            unload_ratio: t_row[2].max(1.0),
                                            rut_relax_m: 0.025,
                                        };
                                    }
                                }
                            }
                            let mut world = WorldSdf::new(lib);
                            let g_row = gg_s
                                .map(|g| {
                                    [
                                        g[i * 5],
                                        g[i * 5 + 1],
                                        g[i * 5 + 2],
                                        g[i * 5 + 3],
                                        g[i * 5 + 4],
                                    ]
                                })
                                .unwrap_or([0.0; 5]);
                            world.add_unbounded(Arc::new(HeightFieldSdf::analytic(
                                g_row[0],
                                g_row[1],
                                g_row[2],
                                g_row[3],
                                g_row[4],
                                0.0,
                                MAT_HARD_FLOOR,
                            )));

                            let has_pipe = pipe_s
                                .map(|ps| {
                                    let r = &ps[i * 12..(i + 1) * 12];
                                    r[0] > 0.5 && r[10] > 0.0
                                })
                                .unwrap_or(false);
                            if has_pipe {
                                let r = &pipe_s.unwrap()[i * 12..(i + 1) * 12];
                                let mut p_arr = [0.0_f64; 12];
                                p_arr.copy_from_slice(r);
                                if let Some(wmat) = world.materials.get_mut(MAT_ACRYLIC_WALL) {
                                    wmat.wall_stiffness = p_arr[10].max(0.0);
                                }
                                world.add_unbounded(Arc::new(SerpWormPipeSdf {
                                    cfg: p_arr,
                                    mat_id: MAT_ACRYLIC_WALL,
                                }));
                                env.config.plate_shell_contact = true;
                                for b_spec in &mut env.graph.bodies {
                                    b_spec.collision_radius = 0.074;
                                }
                            } else if let Some(ws) = wall_s {
                                let w_row = &ws[i * 5..(i + 1) * 5];
                                if w_row[4] > 0.0 && w_row[1] < 10.0 {
                                    let mut w_arr = [0.0_f64; 5];
                                    w_arr.copy_from_slice(w_row);
                                    if let Some(wmat) = world.materials.get_mut(MAT_ACRYLIC_WALL) {
                                        wmat.wall_stiffness = w_arr[4].max(0.0);
                                    }
                                    world.add_unbounded(Arc::new(SerpWormWallSdf {
                                        cfg: w_arr,
                                        plate_radius: 0.055,
                                        mat_id: MAT_ACRYLIC_WALL,
                                    }));
                                    env.config.plate_shell_contact = true;
                                    for b_spec in &mut env.graph.bodies {
                                        b_spec.collision_radius = 0.055;
                                    }
                                } else {
                                    env.config.plate_shell_contact = false;
                                    for b_spec in &mut env.graph.bodies {
                                        b_spec.collision_radius = 0.055;
                                    }
                                }
                            }
                            Some(world)
                        } else {
                            None
                        };

                    let wmu_i = wmu.map(|v| v[i]);
                    let ms_i = ms_s.map(|v| v[i]);
                    let pm_i = pm_s.map(|v| &v[i * np..(i + 1) * np]);
                    let rb_i = rb_s.map(|v| v[i]);
                    env.set_env_params(wmu_i, ms_i, pm_i, rb_i, new_sdf)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    })
}

/// Update full 9-parameter domain randomization across masked environments of a [`FgRomBatchHandle`]
/// (both `SerpWorm` and `Generic` ROM backends). Any NULL pointer leaves that parameter unchanged.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_batch_set_env_params_v2(
    handle: *mut FgRomBatchHandle,
    mask_ptr: *const u8,
    mass_scale_ptr: *const f64,
    mu_scale_ptr: *const f64,
    rolling_scale_ptr: *const f64,
    clutch_drag_ptr: *const f64,
    beam_stiffness_ptr: *const f64,
    tendon_stiffness_ptr: *const f64,
    tendon_slack_delta_ptr: *const f64,
    joint_kp_ptr: *const f64,
    joint_kd_ptr: *const f64,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_set_env_params_v2");
        return -1;
    };
    ffi_catch("fg_rom_batch_set_env_params_v2", || {
        let b = h.batch_size();
        let mask: Vec<bool> = if mask_ptr.is_null() {
            vec![true; b]
        } else {
            std::slice::from_raw_parts(mask_ptr, b)
                .iter()
                .map(|&v| v != 0)
                .collect()
        };
        let opt_slice = |ptr: *const f64, name: &str| -> Result<Option<&[f64]>, String> {
            if ptr.is_null() {
                Ok(None)
            } else {
                Ok(Some(checked_f64_slice(ptr, b, name)?))
            }
        };
        let ms_s = opt_slice(mass_scale_ptr, "mass_scale_ptr")?;
        let mu_s = opt_slice(mu_scale_ptr, "mu_scale_ptr")?;
        let rl_s = opt_slice(rolling_scale_ptr, "rolling_scale_ptr")?;
        let cd_s = opt_slice(clutch_drag_ptr, "clutch_drag_ptr")?;
        let bs_s = opt_slice(beam_stiffness_ptr, "beam_stiffness_ptr")?;
        let ts_s = opt_slice(tendon_stiffness_ptr, "tendon_stiffness_ptr")?;
        let sd_s = opt_slice(tendon_slack_delta_ptr, "tendon_slack_delta_ptr")?;
        let kp_s = opt_slice(joint_kp_ptr, "joint_kp_ptr")?;
        let kd_s = opt_slice(joint_kd_ptr, "joint_kd_ptr")?;
        match &mut h.kind {
            RomBatchKind::SerpWorm(pool) => {
                for (i, env) in pool.envs.iter_mut().enumerate() {
                    if !mask[i] {
                        continue;
                    }
                    env.apply_domain_rand_v2(
                        ms_s.map(|v| v[i]),
                        mu_s.map(|v| v[i]),
                        rl_s.map(|v| v[i]),
                        cd_s.map(|v| v[i]),
                        bs_s.map(|v| v[i]),
                        ts_s.map(|v| v[i]),
                        sd_s.map(|v| v[i]),
                        kp_s.map(|v| v[i]),
                        kd_s.map(|v| v[i]),
                    );
                }
            }
            RomBatchKind::Generic { envs, .. } => {
                for (i, env) in envs.iter_mut().enumerate() {
                    if !mask[i] {
                        continue;
                    }
                    env.apply_domain_rand_v2(
                        ms_s.map(|v| v[i]),
                        mu_s.map(|v| v[i]),
                        rl_s.map(|v| v[i]),
                        cd_s.map(|v| v[i]),
                        bs_s.map(|v| v[i]),
                        ts_s.map(|v| v[i]),
                        sd_s.map(|v| v[i]),
                        kp_s.map(|v| v[i]),
                        kd_s.map(|v| v[i]),
                    );
                }
            }
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_rom_telemetry_impl(
    h: &FgRomBatchHandle,
    out_servo: *mut f64,
    cap_servo: Option<usize>,
    out_tension: *mut f64,
    cap_tension: Option<usize>,
    out_support: *mut f64,
    cap_support: Option<usize>,
    out_spin: *mut f64,
    cap_spin: Option<usize>,
    out_slip: *mut f64,
    cap_slip: Option<usize>,
    out_yaw_torque: *mut f64,
    cap_yaw: Option<usize>,
    out_strip_wall: *mut f64,
    cap_sw: Option<usize>,
    out_strip_minz: *mut f64,
    cap_smz: Option<usize>,
) -> Result<(), String> {
    let b = h.batch_size();
    let d = h.dims();
    let check_cap = |cap: Option<usize>, need: usize, what: &str| -> Result<(), String> {
        if let Some(c) = cap {
            if c < need {
                return Err(format!("{what} capacity {c} < required {need}"));
            }
        }
        Ok(())
    };
    if !out_servo.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_tendon_servos], "out_servo")?;
        check_cap(cap_servo, need, "out_servo")?;
        ensure_aligned_f64_ptr(out_servo as *const f64, need, "out_servo")?;
    }
    if !out_tension.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_tendons], "out_tension")?;
        check_cap(cap_tension, need, "out_tension")?;
        ensure_aligned_f64_ptr(out_tension as *const f64, need, "out_tension")?;
    }
    if !out_support.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_sites], "out_support")?;
        check_cap(cap_support, need, "out_support")?;
        ensure_aligned_f64_ptr(out_support as *const f64, need, "out_support")?;
    }
    if !out_spin.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_sites], "out_spin")?;
        check_cap(cap_spin, need, "out_spin")?;
        ensure_aligned_f64_ptr(out_spin as *const f64, need, "out_spin")?;
    }
    if !out_slip.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_sites, 2], "out_slip")?;
        check_cap(cap_slip, need, "out_slip")?;
        ensure_aligned_f64_ptr(out_slip as *const f64, need, "out_slip")?;
    }
    if !out_yaw_torque.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_joint_actuators], "out_yaw_torque")?;
        check_cap(cap_yaw, need, "out_yaw_torque")?;
        ensure_aligned_f64_ptr(out_yaw_torque as *const f64, need, "out_yaw_torque")?;
    }
    if !out_strip_wall.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_segments], "out_strip_wall")?;
        check_cap(cap_sw, need, "out_strip_wall")?;
        ensure_aligned_f64_ptr(out_strip_wall as *const f64, need, "out_strip_wall")?;
    }
    if !out_strip_minz.is_null() {
        let need = checked_mul_slice_len(&[b, d.n_segments], "out_strip_minz")?;
        check_cap(cap_smz, need, "out_strip_minz")?;
        ensure_aligned_f64_ptr(out_strip_minz as *const f64, need, "out_strip_minz")?;
    }

    let copy_env = |i: usize,
                    act: &fg_solver::ActuationState,
                    ten_ids: &[usize],
                    j_joint_indices: &[usize],
                    cnorm: &[f64],
                    cstates: &[ArpcSiteState],
                    cslips: &[[f64; 2]],
                    sw: &[f64],
                    smz: &[f64]| {
        if !out_servo.is_null() && !ten_ids.is_empty() && d.n_tendon_servos > 0 {
            let n = ten_ids.len().min(d.n_tendon_servos);
            let dst = std::slice::from_raw_parts_mut(out_servo.add(i * d.n_tendon_servos), n);
            for (k, &aid) in ten_ids.iter().take(n).enumerate() {
                dst[k] = act.tendon_servo_pos.get(aid).copied().unwrap_or(0.0);
            }
        }
        if !out_tension.is_null() && !act.tendons.is_empty() {
            let n = act.tendons.len();
            let dst = std::slice::from_raw_parts_mut(out_tension.add(i * n), n);
            for (k, t) in act.tendons.iter().enumerate() {
                dst[k] = t.tension;
            }
        }
        if !out_support.is_null() && !cnorm.is_empty() {
            let n = cnorm.len();
            ptr::copy_nonoverlapping(cnorm.as_ptr(), out_support.add(i * n), n);
        }
        if !out_spin.is_null() && !cstates.is_empty() {
            let n = cstates.len();
            let dst = std::slice::from_raw_parts_mut(out_spin.add(i * n), n);
            for (k, cs) in cstates.iter().enumerate() {
                dst[k] = cs.spin;
            }
        }
        if !out_slip.is_null() && !cslips.is_empty() {
            let n = cslips.len();
            let dst = std::slice::from_raw_parts_mut(out_slip.add(i * n * 2), n * 2);
            for (k, sl) in cslips.iter().enumerate() {
                dst[2 * k] = sl[0];
                dst[2 * k + 1] = sl[1];
            }
        }
        if !out_yaw_torque.is_null() && !j_joint_indices.is_empty() {
            let n = j_joint_indices.len();
            let dst = std::slice::from_raw_parts_mut(out_yaw_torque.add(i * n), n);
            for (k, &ji) in j_joint_indices.iter().enumerate() {
                dst[k] = act.last_joint_torque.get(ji).copied().unwrap_or(0.0);
            }
        }
        if !out_strip_wall.is_null() && !sw.is_empty() {
            let n = sw.len();
            ptr::copy_nonoverlapping(sw.as_ptr(), out_strip_wall.add(i * n), n);
        }
        if !out_strip_minz.is_null() && !smz.is_empty() {
            let n = smz.len();
            ptr::copy_nonoverlapping(smz.as_ptr(), out_strip_minz.add(i * n), n);
        }
    };

    match &h.kind {
        RomBatchKind::SerpWorm(pool) => {
            for (i, env) in pool.envs.iter().enumerate() {
                copy_env(
                    i,
                    &env.actuation,
                    &env.tendon_actuator_ids,
                    env.joint_actuator_joint_indices(),
                    &env.contact_normal_forces,
                    &env.contact_states,
                    &env.contact_slips,
                    &env.last_strip_wall_force,
                    &env.last_strip_min_z,
                );
            }
        }
        RomBatchKind::Generic { envs, .. } => {
            for (i, env) in envs.iter().enumerate() {
                copy_env(
                    i,
                    &env.actuation,
                    &env.tendon_actuator_ids,
                    &env.joint_actuator_joint_indices,
                    &env.contact_normal_forces,
                    &env.contact_states,
                    &env.contact_slips,
                    &env.last_edge_wall_force,
                    &env.last_edge_min_z,
                );
            }
        }
    }
    Ok(())
}

/// Copy extended RL telemetry (`servo`, `tension`, `support`, `spin`, `slip`, `yaw_torque`,
/// `strip_wall`, `strip_minz`) from a `FgRomBatchHandle`. Any output pointer may be NULL.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_batch_get_telemetry_into(
    handle: *const FgRomBatchHandle,
    out_servo: *mut f64,
    out_tension: *mut f64,
    out_support: *mut f64,
    out_spin: *mut f64,
    out_slip: *mut f64,
    out_yaw_torque: *mut f64,
    out_strip_wall: *mut f64,
    out_strip_minz: *mut f64,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_get_telemetry_into");
        return -1;
    };
    ffi_catch("fg_rom_batch_get_telemetry_into", || {
        copy_rom_telemetry_impl(
            h,
            out_servo,
            None,
            out_tension,
            None,
            out_support,
            None,
            out_spin,
            None,
            out_slip,
            None,
            out_yaw_torque,
            None,
            out_strip_wall,
            None,
            out_strip_minz,
            None,
        )
    })
}

/// Capacity-checked variant of `fg_rom_batch_get_telemetry_into`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_batch_get_telemetry_checked_into(
    handle: *const FgRomBatchHandle,
    out_servo: *mut f64,
    cap_servo: usize,
    out_tension: *mut f64,
    cap_tension: usize,
    out_support: *mut f64,
    cap_support: usize,
    out_spin: *mut f64,
    cap_spin: usize,
    out_slip: *mut f64,
    cap_slip: usize,
    out_yaw_torque: *mut f64,
    cap_yaw_torque: usize,
    out_strip_wall: *mut f64,
    cap_strip_wall: usize,
    out_strip_minz: *mut f64,
    cap_strip_minz: usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_get_telemetry_checked_into");
        return -1;
    };
    ffi_catch("fg_rom_batch_get_telemetry_checked_into", || {
        copy_rom_telemetry_impl(
            h,
            out_servo,
            Some(cap_servo),
            out_tension,
            Some(cap_tension),
            out_support,
            Some(cap_support),
            out_spin,
            Some(cap_spin),
            out_slip,
            Some(cap_slip),
            out_yaw_torque,
            Some(cap_yaw_torque),
            out_strip_wall,
            Some(cap_strip_wall),
            out_strip_minz,
            Some(cap_strip_minz),
        )
    })
}

/// Copy additional ROM batch telemetry required for domain-randomized RL & SerpWorm deployment:
/// `yaw_angles [B, n_joint]`, `ratchet_play [B, n_sites]`, `wheel_angle [B, n_sites]`,
/// `soil_sinkage [B, n_sites]`, `memory_world [B, n_sites, 3]`, `plate_wall_force [B, n_plates]`,
/// `strip_ground_force [B, n_segments]`, `yaw_torque_cap [B, n_joint]`. Any pointer may be NULL.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_batch_get_extra_telemetry_into(
    handle: *const FgRomBatchHandle,
    out_yaw_angles: *mut f64,
    cap_yaw_angles: usize,
    out_ratchet_play: *mut f64,
    cap_ratchet_play: usize,
    out_wheel_angle: *mut f64,
    cap_wheel_angle: usize,
    out_soil_sinkage: *mut f64,
    cap_soil_sinkage: usize,
    out_memory: *mut f64,
    cap_memory: usize,
    out_plate_wall_force: *mut f64,
    cap_plate_wall_force: usize,
    out_strip_ground_force: *mut f64,
    cap_strip_ground_force: usize,
    out_yaw_torque_cap: *mut f64,
    cap_yaw_torque_cap: usize,
) -> c_int {
    let Some(h) = handle.as_ref() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_batch_get_extra_telemetry_into");
        return -1;
    };
    ffi_catch("fg_rom_batch_get_extra_telemetry_into", || {
        let b = h.batch_size();
        let d = h.dims();

        let check_out = |ptr: *mut f64, cap: usize, req: usize, name: &str| -> Result<(), String> {
            if !ptr.is_null() {
                if cap < req {
                    return Err(format!("{name} capacity {cap} < required {req}"));
                }
                ensure_aligned_f64_ptr(ptr as *const f64, req, name)?;
            }
            Ok(())
        };
        check_out(
            out_yaw_angles,
            cap_yaw_angles,
            checked_mul_slice_len(&[b, d.n_joint_actuators], "out_yaw_angles")?,
            "out_yaw_angles",
        )?;
        check_out(
            out_ratchet_play,
            cap_ratchet_play,
            checked_mul_slice_len(&[b, d.n_sites], "out_ratchet_play")?,
            "out_ratchet_play",
        )?;
        check_out(
            out_wheel_angle,
            cap_wheel_angle,
            checked_mul_slice_len(&[b, d.n_sites], "out_wheel_angle")?,
            "out_wheel_angle",
        )?;
        check_out(
            out_soil_sinkage,
            cap_soil_sinkage,
            checked_mul_slice_len(&[b, d.n_sites], "out_soil_sinkage")?,
            "out_soil_sinkage",
        )?;
        check_out(
            out_memory,
            cap_memory,
            checked_mul_slice_len(&[b, d.n_sites, 3], "out_memory")?,
            "out_memory",
        )?;
        check_out(
            out_plate_wall_force,
            cap_plate_wall_force,
            checked_mul_slice_len(&[b, d.n_plates], "out_plate_wall_force")?,
            "out_plate_wall_force",
        )?;
        check_out(
            out_strip_ground_force,
            cap_strip_ground_force,
            checked_mul_slice_len(&[b, d.n_segments], "out_strip_ground_force")?,
            "out_strip_ground_force",
        )?;
        check_out(
            out_yaw_torque_cap,
            cap_yaw_torque_cap,
            checked_mul_slice_len(&[b, d.n_joint_actuators], "out_yaw_torque_cap")?,
            "out_yaw_torque_cap",
        )?;

        let copy_one = |i: usize,
                        graph: &RigidFlexGraph,
                        poses: &[Se3],
                        cstates: &[ArpcSiteState],
                        j_indices: &[usize],
                        pwf: Option<&[f64]>,
                        sgf: &[f64]| {
            if !out_yaw_angles.is_null() && !j_indices.is_empty() {
                let nj = j_indices.len();
                let dst = std::slice::from_raw_parts_mut(out_yaw_angles.add(i * nj), nj);
                for (k, &ji) in j_indices.iter().enumerate() {
                    let jt = &graph.joints[ji];
                    let pa = poses[jt.body_a];
                    let pb = poses[jt.body_b];
                    dst[k] = match jt.joint_type {
                        JointType::Revolute { axis_local_a, .. } => {
                            let ax = axis_local_a.normalized_or(Vec3::EZ);
                            if ax.z().abs() > 0.99 {
                                let rel = pa.rot.to_mat3().transpose().mul_mat(pb.rot.to_mat3());
                                rel.0[1][0].atan2(rel.0[0][0])
                            } else {
                                pa.rot.conj().mul(pb.rot).canonical().log().dot(ax)
                            }
                        }
                        JointType::Prismatic {
                            axis_local_a,
                            anchor_a,
                            anchor_b,
                            ..
                        } => {
                            let ax_w = pa.rot.rotate(axis_local_a.normalized_or(Vec3::EX));
                            let pa_w = pa.transform_point(anchor_a);
                            let pb_w = pb.transform_point(anchor_b);
                            (pb_w - pa_w).dot(ax_w)
                        }
                        _ => 0.0,
                    };
                }
            }
            if !out_yaw_torque_cap.is_null() && !j_indices.is_empty() {
                let nj = j_indices.len();
                let dst = std::slice::from_raw_parts_mut(out_yaw_torque_cap.add(i * nj), nj);
                for (k, &ji) in j_indices.iter().enumerate() {
                    dst[k] = graph.joints[ji].torque_limit;
                }
            }
            if !out_ratchet_play.is_null() && !cstates.is_empty() {
                let ns = cstates.len();
                let dst = std::slice::from_raw_parts_mut(out_ratchet_play.add(i * ns), ns);
                for (k, cs) in cstates.iter().enumerate() {
                    dst[k] = cs.ratchet_play;
                }
            }
            if !out_wheel_angle.is_null() && !cstates.is_empty() {
                let ns = cstates.len();
                let dst = std::slice::from_raw_parts_mut(out_wheel_angle.add(i * ns), ns);
                for (k, cs) in cstates.iter().enumerate() {
                    dst[k] = cs.wheel_angle;
                }
            }
            if !out_soil_sinkage.is_null() && !cstates.is_empty() {
                let ns = cstates.len();
                let dst = std::slice::from_raw_parts_mut(out_soil_sinkage.add(i * ns), ns);
                for (k, cs) in cstates.iter().enumerate() {
                    dst[k] = cs.soil_sinkage;
                }
            }
            if !out_memory.is_null() && !cstates.is_empty() {
                let ns = cstates.len();
                let dst = std::slice::from_raw_parts_mut(out_memory.add(i * ns * 3), ns * 3);
                for (k, cs) in cstates.iter().enumerate() {
                    dst[3 * k] = cs.memory_world.x();
                    dst[3 * k + 1] = cs.memory_world.y();
                    dst[3 * k + 2] = cs.memory_world.z();
                }
            }
            if !out_plate_wall_force.is_null() && d.n_plates > 0 {
                let dst =
                    std::slice::from_raw_parts_mut(out_plate_wall_force.add(i * d.n_plates), d.n_plates);
                if let Some(src) = pwf {
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(0.0);
                }
            }
            if !out_strip_ground_force.is_null() && !sgf.is_empty() {
                let n = sgf.len();
                ptr::copy_nonoverlapping(sgf.as_ptr(), out_strip_ground_force.add(i * n), n);
            }
        };

        match &h.kind {
            RomBatchKind::SerpWorm(pool) => {
                for (i, env) in pool.envs.iter().enumerate() {
                    copy_one(
                        i,
                        &env.graph,
                        &env.poses,
                        &env.contact_states,
                        env.joint_actuator_joint_indices(),
                        Some(env.plate_wall_force()),
                        &env.last_strip_ground_force,
                    );
                }
            }
            RomBatchKind::Generic { envs, .. } => {
                for (i, env) in envs.iter().enumerate() {
                    copy_one(
                        i,
                        &env.graph,
                        &env.poses,
                        &env.contact_states,
                        &env.joint_actuator_joint_indices,
                        None,
                        &env.last_edge_ground_force,
                    );
                }
            }
        }
        Ok(())
    })
}

fn parse_rom_param_kind(s: &str) -> Result<RomDiffParamKind, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "wheel_mu" | "mu" | "contact_mu_fwd" => Ok(RomDiffParamKind::WheelMu),
        "wheel_rolling" | "rolling" | "rolling_resistance" => Ok(RomDiffParamKind::WheelRolling),
        "wheel_clutch_drag_nm" | "clutch_drag" | "clutch_drag_nm" => {
            Ok(RomDiffParamKind::WheelClutchDragNm)
        }
        "strip_stiffness_scale" | "strip_k" => Ok(RomDiffParamKind::StripStiffnessScale),
        "tendon_stiffness" | "tendon_k" => Ok(RomDiffParamKind::TendonStiffness),
        "mass_scale" | "mass" => Ok(RomDiffParamKind::MassScale),
        other => Err(format!("unknown ROM diff param kind '{other}'")),
    }
}

fn parse_generic_diff_param_kind(s: &str) -> Result<DiffParamKind, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "beam_youngs_modulus" | "strip_stiffness_scale" | "strip_k" => {
            Ok(DiffParamKind::BeamYoungsModulus)
        }
        "beam_damping_beta" => Ok(DiffParamKind::BeamDampingBeta),
        "contact_mu_fwd" | "wheel_mu" | "mu" => Ok(DiffParamKind::ContactMuFwd),
        "contact_mu_rev" => Ok(DiffParamKind::ContactMuRev),
        "contact_stiffness" => Ok(DiffParamKind::ContactStiffness),
        "tendon_stiffness" | "tendon_k" => Ok(DiffParamKind::TendonStiffness),
        "body_mass" | "mass_scale" | "mass" => Ok(DiffParamKind::BodyMass),
        "clutch_drag_nm" | "wheel_clutch_drag_nm" | "clutch_drag" => {
            Ok(DiffParamKind::ClutchDragNm)
        }
        "rolling_resistance" | "wheel_rolling" | "rolling" => Ok(DiffParamKind::RollingResistance),
        "joint_kp" => Ok(DiffParamKind::JointKp),
        "joint_kd" => Ok(DiffParamKind::JointKd),
        "rayleigh_alpha" => Ok(DiffParamKind::RayleighAlpha),
        "rayleigh_beta" => Ok(DiffParamKind::RayleighBeta),
        "wall_stiffness" => Ok(DiffParamKind::WallStiffness),
        other => Err(format!("unknown generic ROM diff param kind '{other}'")),
    }
}

#[derive(Deserialize)]
struct FfiRomOrGenericParamJson {
    name: String,
    kind: String,
    #[serde(default)]
    target_ids: Vec<usize>,
    bounds: Option<[f64; 2]>,
    min_val: Option<f64>,
    max_val: Option<f64>,
    #[serde(default = "default_one_f64")]
    scale: f64,
}

fn default_one_f64() -> f64 {
    1.0
}

fn parse_serpworm_param_specs(json_str: &str) -> Result<Vec<RomDiffParamSpec>, String> {
    if let Ok(specs) = serde_json::from_str::<Vec<RomDiffParamSpec>>(json_str) {
        return Ok(specs);
    }
    let raw: Vec<FfiRomOrGenericParamJson> =
        serde_json::from_str(json_str).map_err(|e| format!("invalid params_json: {e}"))?;
    raw.into_iter()
        .map(|item| {
            let kind = parse_rom_param_kind(&item.kind)?;
            let (min_val, max_val) = match (item.bounds, item.min_val, item.max_val) {
                (Some([a, b]), _, _) => (a, b),
                (None, Some(a), Some(b)) => (a, b),
                _ => (1e-5, 1e6),
            };
            Ok(RomDiffParamSpec {
                name: item.name,
                kind,
                scale: item.scale,
                min_val,
                max_val,
            })
        })
        .collect()
}

fn parse_generic_param_specs(json_str: &str) -> Result<Vec<DiffParamSpec>, String> {
    if let Ok(specs) = serde_json::from_str::<Vec<DiffParamSpec>>(json_str) {
        return Ok(specs);
    }
    let raw: Vec<FfiRomOrGenericParamJson> =
        serde_json::from_str(json_str).map_err(|e| format!("invalid params_json: {e}"))?;
    raw.into_iter()
        .map(|item| {
            let kind = parse_generic_diff_param_kind(&item.kind)?;
            let bounds = item.bounds.or(match (item.min_val, item.max_val) {
                (Some(a), Some(b)) => Some([a, b]),
                _ => None,
            });
            Ok(DiffParamSpec {
                name: item.name,
                kind,
                target_ids: item.target_ids,
                bounds,
                scale: item.scale,
            })
        })
        .collect()
}

fn parse_single_generic_param_spec(kind_or_json: &str) -> Result<DiffParamSpec, String> {
    if kind_or_json.trim_start().starts_with('{') {
        if let Ok(spec) = serde_json::from_str::<DiffParamSpec>(kind_or_json) {
            return Ok(spec);
        }
    }
    let kind = parse_generic_diff_param_kind(kind_or_json)?;
    Ok(DiffParamSpec::shared(kind_or_json.trim(), kind))
}

/// Read a scalar physical parameter from a `FgRomWorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_get_param(
    handle: *const FgRomWorldHandle,
    kind_str: *const c_char,
    out_val: *mut f64,
) -> c_int {
    let (Some(h), Some(out)) = (handle.as_ref(), out_val.as_mut()) else {
        clear_last_error();
        set_last_error("null pointer in fg_rom_world_get_param");
        return -1;
    };
    ffi_catch("fg_rom_world_get_param", || {
        let ks = read_c_str(kind_str, "kind_str")?;
        *out = match &h.world {
            RomWorldKind::SerpWorm(w) => get_rom_diff_param(w, parse_rom_param_kind(ks)?),
            RomWorldKind::Generic(w) => {
                let spec = parse_single_generic_param_spec(ks)?;
                get_generic_rom_diff_param(w, &spec)
            }
        };
        Ok(())
    })
}

/// Set a scalar physical parameter on a `FgRomWorldHandle`.
#[no_mangle]
pub unsafe extern "C" fn fg_rom_world_set_param(
    handle: *mut FgRomWorldHandle,
    kind_str: *const c_char,
    val: f64,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_world_set_param");
        return -1;
    };
    ffi_catch("fg_rom_world_set_param", || {
        ensure_finite_scalar(val, "val")?;
        let ks = read_c_str(kind_str, "kind_str")?;
        match &mut h.world {
            RomWorldKind::SerpWorm(w) => set_rom_diff_param(w, parse_rom_param_kind(ks)?, val),
            RomWorldKind::Generic(w) => {
                let spec = parse_single_generic_param_spec(ks)?;
                set_generic_rom_diff_param(w, &spec, val, false);
            }
        }
        Ok(())
    })
}

/// Compute exact IFT reverse-mode trajectory gradients `(dL/du, dL/dtheta)` on a `FgRomWorldHandle`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_world_adjoint_grad(
    handle: *mut FgRomWorldHandle,
    controls_ptr: *const f64,
    n_steps: usize,
    n_act: usize,
    dt: f64,
    target_poses_ptr: *const f64,
    n_tracked: usize,
    weight_pos: f64,
    weight_rot: f64,
    weight_ctrl: f64,
    params_json: *const c_char,
    out_loss: *mut f64,
    out_grad_u: *mut f64,
    out_grad_params: *mut f64,
    n_params: usize,
) -> c_int {
    let Some(h) = handle.as_mut() else {
        clear_last_error();
        set_last_error("null handle in fg_rom_world_adjoint_grad");
        return -1;
    };
    ffi_catch("fg_rom_world_adjoint_grad", || {
        ensure_finite_scalar(dt, "dt")?;
        ensure_finite_scalar(weight_pos, "weight_pos")?;
        ensure_finite_scalar(weight_rot, "weight_rot")?;
        ensure_finite_scalar(weight_ctrl, "weight_ctrl")?;

        let ctrl_len = checked_mul_slice_len(&[n_steps, n_act], "controls")?;
        let ctrl_flat = checked_f64_slice(controls_ptr, ctrl_len, "controls_ptr")?;
        let mut controls = Vec::with_capacity(n_steps);
        for k in 0..n_steps {
            controls.push(ctrl_flat[k * n_act..(k + 1) * n_act].to_vec());
        }

        let n_p1 = n_steps
            .checked_add(1)
            .ok_or_else(|| "integer overflow on n_steps + 1".to_string())?;
        let tgt_len = checked_mul_slice_len(&[n_p1, n_tracked, 7], "target_poses")?;
        let tgt_flat = checked_f64_slice(target_poses_ptr, tgt_len, "target_poses_ptr")?;
        let mut target_poses = Vec::with_capacity(n_p1);
        for k in 0..=n_steps {
            let mut row = Vec::with_capacity(n_tracked);
            for b in 0..n_tracked {
                let off = (k * n_tracked + b) * 7;
                row.push(Se3::new(
                    Vec3::new(tgt_flat[off], tgt_flat[off + 1], tgt_flat[off + 2]),
                    Quat::new(
                        tgt_flat[off + 3],
                        tgt_flat[off + 4],
                        tgt_flat[off + 5],
                        tgt_flat[off + 6],
                    )
                    .normalized(),
                ));
            }
            target_poses.push(row);
        }

        let loss_fn = PoseTrackingLoss {
            target_poses,
            target_vels: None,
            tracked_nodes: Vec::new(),
            weight_pos,
            weight_rot,
            weight_vel: 0.0,
            weight_ctrl,
        };

        let p_opt = read_opt_c_str(params_json)?;
        let adj = match &mut h.world {
            RomWorldKind::SerpWorm(w) => {
                let p_specs: Vec<RomDiffParamSpec> = match p_opt {
                    Some(s) if !s.trim().is_empty() => parse_serpworm_param_specs(s)?,
                    _ => Vec::new(),
                };
                if !out_grad_params.is_null() && n_params < p_specs.len() {
                    return Err(format!(
                        "out_grad_params buffer too small: got {n_params}, need {}",
                        p_specs.len()
                    ));
                }
                compute_rom_trajectory_adjoint(w, &controls, dt, &loss_fn, &p_specs)
                    .map_err(|e| e.to_string())?
            }
            RomWorldKind::Generic(w) => {
                let p_specs: Vec<DiffParamSpec> = match p_opt {
                    Some(s) if !s.trim().is_empty() => parse_generic_param_specs(s)?,
                    _ => w.graph.diff_params.clone(),
                };
                if !out_grad_params.is_null() && n_params < p_specs.len() {
                    return Err(format!(
                        "out_grad_params buffer too small: got {n_params}, need {}",
                        p_specs.len()
                    ));
                }
                compute_generic_rom_adjoint(w, &controls, dt, &loss_fn, &p_specs)
                    .map_err(|e| e.to_string())?
            }
        };

        if !out_loss.is_null() {
            *out_loss = adj.loss;
        }
        if !out_grad_u.is_null() && ctrl_len > 0 {
            let dst = checked_f64_mut_slice(out_grad_u, ctrl_len, "out_grad_u")?;
            for k in 0..n_steps {
                for a in 0..n_act {
                    dst[k * n_act + a] = adj.grad_controls[k].get(a).copied().unwrap_or(0.0);
                }
            }
        }
        if !out_grad_params.is_null() && !adj.grad_params.is_empty() {
            if n_params < adj.grad_params.len() {
                return Err(format!(
                    "out_grad_params buffer too small: got {n_params}, need {}",
                    adj.grad_params.len()
                ));
            }
            let dst = checked_f64_mut_slice(out_grad_params, adj.grad_params.len(), "out_grad_params")?;
            dst.copy_from_slice(&adj.grad_params);
        }
        Ok(())
    })
}

/// Run millisecond Online System Identification on `FgRomWorldHandle`, returning a JSON summary
/// C string (free with `fg_string_free`) and updating the world's recovered physical parameters.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_rom_world_online_sysid(
    handle: *mut FgRomWorldHandle,
    controls_ptr: *const f64,
    n_steps: usize,
    n_act: usize,
    dt: f64,
    obs_poses_ptr: *const f64,
    n_tracked: usize,
    weight_pos: f64,
    weight_rot: f64,
    params_json: *const c_char,
    max_iters: usize,
    lr: f64,
) -> *mut c_char {
    ffi_catch_ptr("fg_rom_world_online_sysid", || {
        let h = handle
            .as_mut()
            .ok_or_else(|| "null handle in fg_rom_world_online_sysid".to_string())?;
        ensure_finite_scalar(dt, "dt")?;
        ensure_finite_scalar(weight_pos, "weight_pos")?;
        ensure_finite_scalar(weight_rot, "weight_rot")?;
        ensure_finite_scalar(lr, "lr")?;

        let ctrl_len = checked_mul_slice_len(&[n_steps, n_act], "controls")?;
        let ctrl_flat = checked_f64_slice(controls_ptr, ctrl_len, "controls_ptr")?;
        let mut controls = Vec::with_capacity(n_steps);
        for k in 0..n_steps {
            controls.push(ctrl_flat[k * n_act..(k + 1) * n_act].to_vec());
        }

        if obs_poses_ptr.is_null() || n_tracked == 0 {
            return Err("obs_poses_ptr must be non-null with n_tracked > 0".into());
        }
        let n_p1 = n_steps
            .checked_add(1)
            .ok_or_else(|| "integer overflow on n_steps + 1".to_string())?;
        let obs_len = checked_mul_slice_len(&[n_p1, n_tracked, 7], "obs_poses")?;
        let obs_flat = checked_f64_slice(obs_poses_ptr, obs_len, "obs_poses_ptr")?;
        let mut obs_poses = Vec::with_capacity(n_p1);
        for k in 0..=n_steps {
            let mut row = Vec::with_capacity(n_tracked);
            for b in 0..n_tracked {
                let off = (k * n_tracked + b) * 7;
                row.push(Se3::new(
                    Vec3::new(obs_flat[off], obs_flat[off + 1], obs_flat[off + 2]),
                    Quat::new(
                        obs_flat[off + 3],
                        obs_flat[off + 4],
                        obs_flat[off + 5],
                        obs_flat[off + 6],
                    )
                    .normalized(),
                ));
            }
            obs_poses.push(row);
        }

        let p_str = read_c_str(params_json, "params_json")?;
        let loss_fn = PoseTrackingLoss::new(obs_poses, weight_pos, weight_rot);
        let sys_cfg = RomSysIdConfig {
            max_iters: max_iters.max(1),
            lr: if lr > 0.0 { lr } else { 0.08 },
            ..RomSysIdConfig::default()
        };

        let out = match &mut h.world {
            RomWorldKind::SerpWorm(w) => {
                let p_specs = parse_serpworm_param_specs(p_str)?;
                rom_online_sysid(w, &controls, dt, &loss_fn, &p_specs, &sys_cfg)
                    .map_err(|e| e.to_string())?
            }
            RomWorldKind::Generic(w) => {
                let p_specs = parse_generic_param_specs(p_str)?;
                generic_rom_online_sysid(w, &controls, dt, &loss_fn, &p_specs, &sys_cfg)
                    .map_err(|e| e.to_string())?
            }
        };
        let json = serde_json::to_string(&out).map_err(|e| e.to_string())?;
        let cs = CString::new(json).map_err(|e| format!("interior NUL in sysid JSON: {e}"))?;
        Ok(cs.into_raw())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_single_world_lifecycle_zero_copy_and_all_5_archetypes() {
        let archetypes = [
            ("serpworm_1", 0, 0.0005),
            ("bristle_worm", 0, 0.001),
            ("tendon_endoscope_3d", 1, 0.001),
            ("flexspine_centipede", 1, 0.001),
            ("tensegrity_6bar", 2, 0.001),
        ];

        for (name, expected_route, dt) in archetypes {
            let c_name = CString::new(name).unwrap();
            let h = unsafe { fg_world_create_archetype(c_name.as_ptr(), ptr::null()) };
            assert!(
                !h.is_null(),
                "failed to create {name}: {:?}",
                unsafe { CStr::from_ptr(fg_last_error()) }
            );

            let mut info = FgWorldInfo::default();
            assert_eq!(unsafe { fg_world_get_info(h, &mut info) }, 0);
            assert_eq!(info.schur_route, expected_route, "route mismatch on {name}");
            assert!(info.total_nodes >= info.num_bodies);

            let targets = vec![0.05; info.num_total_actuators];
            assert_eq!(
                unsafe { fg_world_set_targets(h, targets.as_ptr(), targets.len()) },
                0
            );

            let mut diag = FgStepDiag::default();
            assert_eq!(unsafe { fg_world_step(h, 5, dt, &mut diag) }, 0);
            assert_eq!(diag.failed, 0, "step failed on {name}");
            assert_eq!(diag.step_index, 5);
            assert!(diag.max_quat_norm_err < 1e-13);

            // Verify zero-copy pointer matches copy-out fg_world_get_state bit-for-bit
            let mut poses_copy = vec![0.0; info.total_nodes * 7];
            let mut vels_copy = vec![0.0; info.total_nodes * 6];
            assert_eq!(
                unsafe {
                    fg_world_get_state(
                        h,
                        poses_copy.as_mut_ptr(),
                        poses_copy.len(),
                        vels_copy.as_mut_ptr(),
                        vels_copy.len(),
                    )
                },
                0
            );
            let poses_view =
                unsafe { std::slice::from_raw_parts(fg_world_poses_ptr(h), info.total_nodes * 7) };
            let vels_view =
                unsafe { std::slice::from_raw_parts(fg_world_vels_ptr(h), info.total_nodes * 6) };
            assert_eq!(poses_view, poses_copy.as_slice());
            assert_eq!(vels_view, vels_copy.as_slice());
            assert!(poses_view.iter().all(|v| v.is_finite()));
            assert!(vels_view.iter().all(|v| v.is_finite()));

            // Verify energy/momentum and JSON round-trip export -> recreate
            let mut em = FgEnergyMomentum::default();
            assert_eq!(unsafe { fg_world_get_energy_momentum(h, &mut em) }, 0);
            assert!(em.total_energy.is_finite());

            let exported = unsafe { fg_world_export_graph_json(h) };
            assert!(!exported.is_null());
            let h2 = unsafe { fg_world_create_from_json(exported, ptr::null()) };
            assert!(!h2.is_null());
            unsafe {
                fg_string_free(exported);
                fg_world_free(h2);
                fg_world_free(h);
            }
        }
    }

    #[test]
    fn test_ffi_batch_vectorized_rl_api_and_selective_reset() {
        let env_json = CString::new(r#"{"archetype": "tensegrity6bar"}"#).unwrap();
        let batch_size = 4usize;
        let bh = unsafe { fg_batch_create_from_json(env_json.as_ptr(), batch_size, 0.001, 2) };
        assert!(!bh.is_null());

        let (mut nb, mut na, mut nbeams) = (0usize, 0usize, 0usize);
        assert_eq!(
            unsafe { fg_batch_dims(bh, &mut nb, &mut na, &mut nbeams) },
            0
        );
        assert_eq!(nb, 6);
        assert_eq!(na, 24);
        assert_eq!(nbeams, 24);
        assert_eq!(unsafe { fg_batch_size(bh) }, batch_size);

        let mut actions = vec![0.0_f64; batch_size * na];
        for b in 0..batch_size {
            actions[b * na] = 0.005 * ((b + 1) as f64);
        }
        let mut poses = vec![0.0_f64; batch_size * nb * 7];
        let mut vels = vec![0.0_f64; batch_size * nb * 6];
        let mut act_state = vec![0.0_f64; batch_size * na * 3];
        let mut summary = vec![0.0_f64; batch_size * 7];
        let mut failed = vec![1_u8; batch_size];

        assert_eq!(
            unsafe {
                fg_batch_step_into(
                    bh,
                    5,
                    actions.as_ptr(),
                    poses.as_mut_ptr(),
                    vels.as_mut_ptr(),
                    act_state.as_mut_ptr(),
                    summary.as_mut_ptr(),
                    failed.as_mut_ptr(),
                )
            },
            0
        );
        assert!(failed.iter().all(|&f| f == 0));
        assert!(poses.iter().all(|v| v.is_finite()));
        assert!(vels.iter().all(|v| v.is_finite()));
        assert!(act_state.iter().all(|v| v.is_finite()));
        assert!(summary.iter().all(|v| v.is_finite()));

        // Selectively reset env 1 and env 3 only; env 0 and env 2 keep non-zero velocities
        let mask = [0_u8, 1_u8, 0_u8, 1_u8];
        assert_eq!(unsafe { fg_batch_reset_mask(bh, mask.as_ptr()) }, 0);
        // Query zero-step snapshot
        assert_eq!(
            unsafe {
                fg_batch_step_into(
                    bh,
                    0,
                    ptr::null(),
                    poses.as_mut_ptr(),
                    vels.as_mut_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    failed.as_mut_ptr(),
                )
            },
            0
        );
        let env0_vel_norm: f64 = vels[0..nb * 6].iter().map(|v| v * v).sum();
        let env1_vel_norm: f64 = vels[nb * 6..2 * nb * 6].iter().map(|v| v * v).sum();
        let env2_vel_norm: f64 = vels[2 * nb * 6..3 * nb * 6].iter().map(|v| v * v).sum();
        let env3_vel_norm: f64 = vels[3 * nb * 6..4 * nb * 6].iter().map(|v| v * v).sum();
        assert!(env0_vel_norm > 1e-8);
        assert_eq!(env1_vel_norm, 0.0);
        assert!(env2_vel_norm > 1e-8);
        assert_eq!(env3_vel_norm, 0.0);

        unsafe { fg_batch_destroy(bh) };
    }

    #[test]
    fn test_ffi_null_and_error_handling() {
        let null_h = unsafe { fg_world_create_from_json(ptr::null(), ptr::null()) };
        assert!(null_h.is_null());
        let err = unsafe { CStr::from_ptr(fg_last_error()).to_str().unwrap() };
        assert!(!err.is_empty());
        assert_ne!(unsafe { fg_world_step(ptr::null_mut(), 1, 0.001, ptr::null_mut()) }, 0);
    }

    #[test]
    fn test_ffi_v2_ros_urdf_mjcf_corrugated_pipe_and_adjoint() {
        // 1. Standard ROS URDF + Clarabel SOCP config
        let ros_urdf = CString::new(
            r#"<?xml version="1.0"?>
            <robot name="ffi_ros_arm">
              <link name="world"/>
              <link name="link1">
                <inertial><mass value="0.4"/><inertia ixx="1e-3" ixy="0" ixz="0" iyy="1e-3" iyz="0" izz="1e-3"/></inertial>
                <collision><geometry><sphere radius="0.03"/></geometry></collision>
              </link>
              <joint name="j1" type="revolute">
                <parent link="world"/><child link="link1"/>
                <origin xyz="0 0 0.25" rpy="0 0 0"/><axis xyz="0 1 0"/>
                <limit lower="-1.5" upper="1.5" effort="5.0" velocity="4.0"/>
              </joint>
            </robot>"#,
        )
        .unwrap();
        let socp_cfg = CString::new(r#"{"lcp_solver":"clarabel_socp"}"#).unwrap();
        let h_urdf = unsafe { fg_world_create_from_ros_urdf(ros_urdf.as_ptr(), socp_cfg.as_ptr()) };
        assert!(!h_urdf.is_null());
        let mut diag = FgStepDiag::default();
        assert_eq!(unsafe { fg_world_step(h_urdf, 4, 0.001, &mut diag) }, 0);
        assert_eq!(diag.failed, 0);
        unsafe { fg_world_free(h_urdf) };

        // 2. MuJoCo MJCF
        let mjcf = CString::new(
            r#"<mujoco model="ffi_mjcf_ball">
              <option timestep="0.001" gravity="0 0 -9.81"/>
              <worldbody>
                <body name="ball" pos="0 0 0.15">
                  <freejoint name="root"/>
                  <geom name="g0" type="sphere" size="0.04" solref="0.02 1.0"/>
                </body>
              </worldbody>
            </mujoco>"#,
        )
        .unwrap();
        let h_mjcf = unsafe { fg_world_create_from_mjcf(mjcf.as_ptr(), ptr::null()) };
        assert!(!h_mjcf.is_null());
        assert_eq!(unsafe { fg_world_step(h_mjcf, 5, 0.001, &mut diag) }, 0);
        assert_eq!(diag.failed, 0);
        unsafe { fg_world_free(h_mjcf) };

        // 3. Corrugated triangle-mesh pipe cavity + Tight Inclusion CCD
        let g_pipe = build_archetype_by_name("bristle_worm").unwrap();
        let g_pipe_json = CString::new(g_pipe.to_json_string().unwrap()).unwrap();
        let ti_cfg = CString::new(r#"{"use_tight_inclusion_ccd":true}"#).unwrap();
        let h_pipe = unsafe {
            fg_world_create_with_corrugated_pipe_mesh(
                g_pipe_json.as_ptr(),
                ti_cfg.as_ptr(),
                1.2,
                0.15,
                0.006,
                6.0,
                0.2,
                0.0,
                0.08,
            )
        };
        assert!(!h_pipe.is_null());
        assert_eq!(unsafe { fg_world_step(h_pipe, 3, 0.001, &mut diag) }, 0);
        assert_eq!(diag.failed, 0);
        unsafe { fg_world_free(h_pipe) };

        // 4. RigidFlexGrid-4x4 with faer sparse backend
        let grid_name = CString::new("rigid_flex_grid_4x4").unwrap();
        let faer_cfg = CString::new(r#"{"sparse_backend":"faer"}"#).unwrap();
        let h_grid = unsafe { fg_world_create_archetype(grid_name.as_ptr(), faer_cfg.as_ptr()) };
        assert!(!h_grid.is_null());
        let mut info = FgWorldInfo::default();
        assert_eq!(unsafe { fg_world_get_info(h_grid, &mut info) }, 0);
        assert_eq!(info.schur_route, 2);
        assert_eq!(info.cyclomatic_number, 9);
        assert_eq!(unsafe { fg_world_step(h_grid, 3, 0.001, &mut diag) }, 0);
        assert_eq!(diag.failed, 0);
        unsafe { fg_world_free(h_grid) };

        // 5. IFT Reverse-Mode Adjoint gradient via C-ABI vs finite difference
        let sw_name = CString::new("serpworm_1").unwrap();
        let free_cfg = CString::new(
            r#"{"solver_preset":"serpworm_kelvin_parity","contact":{"backend":"none"},"world_sdf":"empty"}"#,
        )
        .unwrap();
        let h_adj = unsafe { fg_world_create_archetype(sw_name.as_ptr(), free_cfg.as_ptr()) };
        assert!(!h_adj.is_null());
        assert_eq!(unsafe { fg_world_get_info(h_adj, &mut info) }, 0);
        let n_steps = 4usize;
        let n_act = info.num_total_actuators;
        let nb = info.num_bodies;
        let controls = vec![0.25_f64; n_steps * n_act];
        let mut targets = vec![0.0_f64; (n_steps + 1) * nb * 7];
        for k in 0..=n_steps {
            for b in 0..nb {
                let off = (k * nb + b) * 7;
                targets[off] = 0.05 * (b as f64) + 0.02;
                targets[off + 2] = 0.05;
                targets[off + 6] = 1.0;
            }
        }
        let dp_json = CString::new(
            r#"[{"name":"E","kind":"beam_youngs_modulus","target_ids":[],"scale":1e11}]"#,
        )
        .unwrap();
        let mut loss = 0.0_f64;
        let mut grad_u = vec![0.0_f64; n_steps * n_act];
        let mut grad_p = vec![0.0_f64; 1];
        assert_eq!(
            unsafe {
                fg_world_adjoint_grad(
                    h_adj,
                    controls.as_ptr(),
                    n_steps,
                    n_act,
                    0.001,
                    targets.as_ptr(),
                    nb,
                    50.0,
                    1.0,
                    0.01,
                    dp_json.as_ptr(),
                    &mut loss,
                    grad_u.as_mut_ptr(),
                    grad_p.as_mut_ptr(),
                    grad_p.len(),
                )
            },
            0
        );
        assert!(loss > 0.0 && loss.is_finite());
        assert!(grad_u.iter().all(|v| v.is_finite()));
        assert!(grad_p[0].is_finite());

        // FD check on control[0]
        let eps = 1e-6;
        let mut ctrl_p = controls.clone();
        let mut ctrl_m = controls;
        ctrl_p[0] += eps;
        ctrl_m[0] -= eps;
        let (mut lp, mut lm) = (0.0_f64, 0.0_f64);
        let empty_dp = CString::new("[]").unwrap();
        assert_eq!(
            unsafe {
                fg_world_adjoint_grad(
                    h_adj,
                    ctrl_p.as_ptr(),
                    n_steps,
                    n_act,
                    0.001,
                    targets.as_ptr(),
                    nb,
                    50.0,
                    1.0,
                    0.01,
                    empty_dp.as_ptr(),
                    &mut lp,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                fg_world_adjoint_grad(
                    h_adj,
                    ctrl_m.as_ptr(),
                    n_steps,
                    n_act,
                    0.001,
                    targets.as_ptr(),
                    nb,
                    50.0,
                    1.0,
                    0.01,
                    empty_dp.as_ptr(),
                    &mut lm,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            },
            0
        );
        let fd = (lp - lm) / (2.0 * eps);
        let rel = (grad_u[0] - fd).abs() / fd.abs().max(1e-8);
        assert!(rel < 1e-4, "FFI adjoint dL/du[0] mismatch: adj={}, fd={}, rel={rel}", grad_u[0], fd);
        unsafe { fg_world_free(h_adj) };
    }

    #[test]
    fn test_ffi_pure_rust_rom_world_and_rayon_batch() {
        let name = CString::new("serpworm_v9_needle").unwrap();
        let cfg = CString::new(r#"{"tangent_interval":4,"strip_bow_contact":true}"#).unwrap();
        let h = unsafe { fg_rom_world_create_archetype(name.as_ptr(), ptr::null(), cfg.as_ptr(), 48) };
        assert!(
            !h.is_null(),
            "failed to create ROM world: {:?}",
            unsafe { CStr::from_ptr(fg_last_error()) }
        );

        let (mut np, mut na, mut ns) = (0usize, 0usize, 0usize);
        assert_eq!(unsafe { fg_rom_world_dims(h, &mut np, &mut na, &mut ns) }, 0);
        assert_eq!(np, 10);
        assert_eq!(na, 14);
        assert_eq!(ns, 20);

        // Export ROM JSON and verify cached creation
        let rom_c = unsafe { fg_rom_world_export_rom_json(h) };
        assert!(!rom_c.is_null());
        let h2 = unsafe { fg_rom_world_create_archetype(name.as_ptr(), rom_c, cfg.as_ptr(), 0) };
        assert!(!h2.is_null());
        unsafe { fg_string_free(rom_c) };

        let targets = vec![0.8_f64; na];
        assert_eq!(unsafe { fg_rom_world_set_targets(h2, targets.as_ptr(), targets.len()) }, 0);
        let mut diag = FgRomStepDiag::default();
        assert_eq!(unsafe { fg_rom_world_step(h2, 20, 0.001, &mut diag) }, 0);
        assert_eq!(diag.failed, 0);
        assert_eq!(diag.step_index, 20);
        let poses_ptr = unsafe { fg_rom_world_poses_ptr(h2) };
        assert!(!poses_ptr.is_null());
        let poses = unsafe { std::slice::from_raw_parts(poses_ptr, np * 7) };
        assert!(poses.iter().all(|v| v.is_finite()));

        // Rayon batch from ROM handle
        let batch_h = unsafe { fg_rom_batch_create_from_world(h, 4, 2) };
        assert!(!batch_h.is_null());
        let acts = vec![0.6_f64; 4 * na];
        let mut b_poses = vec![0.0_f64; 4 * np * 7];
        let mut b_vels = vec![0.0_f64; 4 * np * 6];
        let mut b_failed = vec![1u8; 4];
        assert_eq!(
            unsafe {
                fg_rom_batch_step_into(
                    batch_h,
                    15,
                    0.001,
                    acts.as_ptr(),
                    b_poses.as_mut_ptr(),
                    b_vels.as_mut_ptr(),
                    b_failed.as_mut_ptr(),
                )
            },
            0
        );
        assert!(b_failed.iter().all(|&f| f == 0));
        assert!(b_poses.iter().all(|v| v.is_finite()));

        unsafe {
            fg_rom_batch_free(batch_h);
            fg_rom_world_free(h2);
            fg_rom_world_free(h);
        }
    }

    #[test]
    fn test_ffi_wave2b_abi_version_and_safety_guards() {
        assert_eq!(fg_ffi_abi_version(), 2);

        let name = CString::new("serpworm_v9_needle").unwrap();
        let h = unsafe { fg_rom_world_create_archetype(name.as_ptr(), ptr::null(), ptr::null(), 16) };
        assert!(!h.is_null());

        let bad_nan = [f64::NAN; 14];
        assert_eq!(unsafe { fg_rom_world_set_targets(ptr::null_mut(), bad_nan.as_ptr(), bad_nan.len()) }, -1);
        assert_eq!(unsafe { fg_rom_world_set_targets(h, bad_nan.as_ptr(), bad_nan.len()) }, -2);
        let p_kind = CString::new("wheel_mu").unwrap();
        assert_eq!(unsafe { fg_rom_world_set_param(h, p_kind.as_ptr(), f64::INFINITY) }, -2);

        // Undersized out_grad_params buffer must be rejected rather than out-of-bounds indexed
        let ctrls = vec![0.1_f64; 3 * 14];
        let tgts = vec![0.0_f64; 4 * 10 * 7];
        let two_params = CString::new(r#"[{"name":"mu","kind":"wheel_mu"},{"name":"drag","kind":"clutch_drag_nm"}]"#).unwrap();
        let mut loss = 0.0;
        let mut grad_u = vec![0.0_f64; 3 * 14];
        let mut grad_p_small = [0.0_f64; 1];
        assert_eq!(
            unsafe {
                fg_rom_world_adjoint_grad(
                    h,
                    ctrls.as_ptr(),
                    3,
                    14,
                    0.001,
                    tgts.as_ptr(),
                    10,
                    1.0,
                    0.0,
                    0.0,
                    two_params.as_ptr(),
                    &mut loss,
                    grad_u.as_mut_ptr(),
                    grad_p_small.as_mut_ptr(),
                    1,
                )
            },
            -2
        );
        unsafe { fg_rom_world_free(h) };
    }

    #[test]
    fn test_ffi_rom_yaw_torque_extra_telemetry_and_dr() {
        let name = CString::new("serpworm_v9_needle").unwrap();
        let h = unsafe { fg_rom_world_create_archetype(name.as_ptr(), ptr::null(), ptr::null(), 32) };
        assert!(!h.is_null());
        let bh = unsafe { fg_rom_batch_create_from_world(h, 2, 1) };
        assert!(!bh.is_null());

        let mut dims = FgRomTelemetryDims::default();
        assert_eq!(unsafe { fg_rom_batch_telemetry_dims(bh, &mut dims) }, 0);
        assert_eq!(dims.n_plates, 10);
        assert_eq!(dims.n_tendon_servos, 10);
        assert_eq!(dims.n_joint_actuators, 4);
        assert_eq!(dims.n_total_actuators, 14);

        let mut acts = vec![0.5_f64; 2 * 14];
        for b in 0..2 {
            for j in 0..4 {
                acts[b * 14 + 10 + j] = if b == 0 { 0.35 } else { -0.35 };
            }
        }
        let mut b_poses = vec![0.0_f64; 2 * 10 * 7];
        let mut b_vels = vec![0.0_f64; 2 * 10 * 6];
        let mut b_fail = vec![1u8; 2];
        assert_eq!(
            unsafe {
                fg_rom_batch_step_into(
                    bh,
                    10,
                    0.001,
                    acts.as_ptr(),
                    b_poses.as_mut_ptr(),
                    b_vels.as_mut_ptr(),
                    b_fail.as_mut_ptr(),
                )
            },
            0
        );
        assert_eq!(b_fail, vec![0, 0]);

        let mut servo = vec![0.0_f64; 2 * dims.n_tendon_servos];
        let mut tension = vec![0.0_f64; 2 * dims.n_tendons];
        let mut support = vec![0.0_f64; 2 * dims.n_sites];
        let mut spin = vec![0.0_f64; 2 * dims.n_sites];
        let mut slip = vec![0.0_f64; 2 * dims.n_sites * 2];
        let mut yaw_torque = vec![0.0_f64; 2 * dims.n_joint_actuators];
        let mut sw = vec![0.0_f64; 2 * dims.n_segments];
        let mut smz = vec![0.0_f64; 2 * dims.n_segments];
        assert_eq!(
            unsafe {
                fg_rom_batch_get_telemetry_checked_into(
                    bh,
                    servo.as_mut_ptr(),
                    servo.len(),
                    tension.as_mut_ptr(),
                    tension.len(),
                    support.as_mut_ptr(),
                    support.len(),
                    spin.as_mut_ptr(),
                    spin.len(),
                    slip.as_mut_ptr(),
                    slip.len(),
                    yaw_torque.as_mut_ptr(),
                    yaw_torque.len(),
                    sw.as_mut_ptr(),
                    sw.len(),
                    smz.as_mut_ptr(),
                    smz.len(),
                )
            },
            0
        );
        assert!(
            yaw_torque.iter().any(|v| v.abs() > 1e-4),
            "expected non-zero yaw_torque after yaw command, got {yaw_torque:?}"
        );

        let mut yaw_angles = vec![0.0_f64; 2 * 4];
        let mut r_play = vec![0.0_f64; 2 * 20];
        let mut w_ang = vec![0.0_f64; 2 * 20];
        let mut sink = vec![0.0_f64; 2 * 20];
        let mut mem = vec![0.0_f64; 2 * 20 * 3];
        let mut pwf = vec![0.0_f64; 2 * 10];
        let mut sgf = vec![0.0_f64; 2 * 5];
        let mut ytc = vec![0.0_f64; 2 * 4];
        assert_eq!(
            unsafe {
                fg_rom_batch_get_extra_telemetry_into(
                    bh,
                    yaw_angles.as_mut_ptr(),
                    yaw_angles.len(),
                    r_play.as_mut_ptr(),
                    r_play.len(),
                    w_ang.as_mut_ptr(),
                    w_ang.len(),
                    sink.as_mut_ptr(),
                    sink.len(),
                    mem.as_mut_ptr(),
                    mem.len(),
                    pwf.as_mut_ptr(),
                    pwf.len(),
                    sgf.as_mut_ptr(),
                    sgf.len(),
                    ytc.as_mut_ptr(),
                    ytc.len(),
                )
            },
            0
        );
        assert!(ytc.iter().all(|&c| c > 0.1));

        let wmu = [0.45_f64, 1.15];
        let ms = [0.9_f64, 1.1];
        assert_eq!(
            unsafe {
                fg_rom_batch_set_env_params(
                    bh,
                    ptr::null(),
                    wmu.as_ptr(),
                    ms.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            },
            0
        );
        unsafe {
            fg_rom_batch_free(bh);
            fg_rom_world_free(h);
        }
    }

    #[test]
    fn test_ffi_generic_rom_json_and_interleaved_actuators() {
        // Generic archetype via fg_rom_world_create_from_json
        let g = build_archetype_by_name("tensegrity_6bar").unwrap();
        let g_json = CString::new(serde_json::to_string(&g).unwrap()).unwrap();
        let cfg = CString::new(
            r#"{
                "world_sdf_spec": {
                    "materials": [],
                    "primitives": [
                        {"kind": "height_field", "z_offset": 0.0, "mat_id": 4},
                        {"kind": "sphere", "center": [1.5, 0.0, 0.1], "radius": 0.05, "mat_id": 1}
                    ]
                }
            }"#,
        )
        .unwrap();
        let rom_h = unsafe { fg_rom_world_create_from_json(g_json.as_ptr(), ptr::null(), cfg.as_ptr(), 16) };
        assert!(!rom_h.is_null(), "generic ROM JSON init failed: {:?}", unsafe {
            CStr::from_ptr(fg_last_error())
        });
        let mut rdims = FgRomTelemetryDims::default();
        assert_eq!(unsafe { fg_rom_world_telemetry_dims(rom_h, &mut rdims) }, 0);
        assert_eq!(rdims.n_plates, g.bodies.len());
        let mut rdiag = FgRomStepDiag::default();
        assert_eq!(unsafe { fg_rom_world_step(rom_h, 5, 0.001, &mut rdiag) }, 0);
        assert_eq!(rdiag.failed, 0);
        unsafe { fg_rom_world_free(rom_h) };

        // Interleaved global actuator IDs: joint actuator_id=0 before tendon actuator_id=1
        let interleaved_json = CString::new(
            r#"{
                "name": "interleaved_2body",
                "gravity": [0.0, 0.0, -9.81],
                "bodies": [
                    {"id": 0, "name": "b0", "is_fixed": true, "mass": 1.0, "inertia": [[0.01,0,0],[0,0.01,0],[0,0,0.01]], "rest_pose": {"pos": [0,0,0.1], "rot": [0,0,0,1]}, "collision_radius": 0.02},
                    {"id": 1, "name": "b1", "is_fixed": false, "mass": 0.5, "inertia": [[0.01,0,0],[0,0.01,0],[0,0,0.01]], "rest_pose": {"pos": [0.1,0,0.1], "rot": [0,0,0,1]}, "collision_radius": 0.02}
                ],
                "beams": [],
                "tendons": [
                    {
                        "id": 0, "name": "ten_1", "actuator_id": 1,
                        "waypoints": [{"body_id": 0, "local_pos": [0,0.01,0]}, {"body_id": 1, "local_pos": [0,0.01,0]}],
                        "drive_mode": {"mode": "linear"}, "stiffness": 500.0, "damping": 1.0,
                        "servo_torque_limit": 5.0, "servo_speed_limit": 5.0
                    }
                ],
                "joints": [
                    {
                        "id": 0, "name": "jnt_0", "body_a": 0, "body_b": 1,
                        "joint_type": {"kind": "revolute", "axis_local_a": [0,0,1], "anchor_a": [0.05,0,0], "anchor_b": [-0.05,0,0], "pos_stiffness": 5000.0, "pos_damping": 10.0, "align_stiffness": 100.0, "align_damping": 1.0},
                        "actuator_id": 0, "kp": 10.0, "kd": 0.5, "torque_limit": 2.0, "speed_limit": 5.0
                    }
                ],
                "contact_sites": [
                    {
                        "id": 0, "name": "site_0",
                        "attachment": {"attach_type": "rigid_body", "body_id": 1},
                        "local_pos": [0,0,-0.02], "radius": 0.02,
                        "mode": {"mode": "isotropic_pad", "mu": 0.8, "pivot_mu": 0.2, "static_mu_ratio": 1.0, "sdf_only": false}
                    }
                ],
                "symmetry": {"kind": "trivial", "elements": []}
            }"#,
        )
        .unwrap();

        let wh = unsafe { fg_world_create_from_json(interleaved_json.as_ptr(), ptr::null()) };
        assert!(!wh.is_null());
        let acts = [0.25_f64, 0.01_f64];
        assert_eq!(unsafe { fg_world_set_targets_by_actuator_id(wh, acts.as_ptr(), 2) }, 0);
        let mut sdiag = FgStepDiag::default();
        assert_eq!(unsafe { fg_world_step(wh, 5, 0.001, &mut sdiag) }, 0);
        let mut act3 = vec![0.0_f64; 6];
        assert_eq!(unsafe { fg_world_get_act_state_into(wh, act3.as_mut_ptr(), 6) }, 0);
        let mut summary = [0.0_f64; 7];
        assert_eq!(unsafe { fg_world_get_contact_summary_into(wh, summary.as_mut_ptr(), 7) }, 0);
        unsafe { fg_world_free(wh) };

        let bh = unsafe { fg_batch_create_from_json(interleaved_json.as_ptr(), 2, 0.001, 1) };
        assert!(!bh.is_null());
        let b_acts = [0.25_f64, 0.01, -0.25, 0.02];
        let mut b_poses = vec![0.0_f64; 2 * 2 * 7];
        let mut b_vels = vec![0.0_f64; 2 * 2 * 6];
        let mut b_act3 = vec![0.0_f64; 2 * 2 * 3];
        let mut b_sum = vec![0.0_f64; 2 * 7];
        let mut b_fail = vec![1u8; 2];
        assert_eq!(
            unsafe {
                fg_batch_step_into(
                    bh,
                    5,
                    b_acts.as_ptr(),
                    b_poses.as_mut_ptr(),
                    b_vels.as_mut_ptr(),
                    b_act3.as_mut_ptr(),
                    b_sum.as_mut_ptr(),
                    b_fail.as_mut_ptr(),
                )
            },
            0
        );
        assert_eq!(b_fail, vec![0, 0]);
        let mut normals = vec![0.0_f64; 2];
        assert_eq!(unsafe { fg_batch_get_site_normals_into(bh, normals.as_mut_ptr(), 2) }, 0);
        unsafe { fg_batch_destroy(bh) };
    }

    #[test]
    fn test_ffi_v2_domain_rand_and_rom_offset_tendon_servos() {
        // 1. fg_rom_batch_is_generic distinguishes SerpWorm (0) vs Generic (1) vs null (-1)
        assert_eq!(unsafe { fg_rom_batch_is_generic(ptr::null()) }, -1);

        let sw_name = CString::new("serpworm_5").unwrap();
        let sw_rw = unsafe { fg_rom_world_create_archetype(sw_name.as_ptr(), ptr::null(), ptr::null(), 16) };
        assert!(!sw_rw.is_null());
        let sw_rb = unsafe { fg_rom_batch_create_from_world(sw_rw, 2, 1) };
        assert!(!sw_rb.is_null());
        assert_eq!(unsafe { fg_rom_batch_is_generic(sw_rb) }, 0);
        unsafe {
            fg_rom_batch_free(sw_rb);
            fg_rom_world_free(sw_rw);
        }

        // 2. tendon_soft_gripper_dynamic: joint actuator_id=0, tendon actuator_ids=[1, 2, 3]
        // Verify n_tendon_servos == 3 (not 4!) and batch telemetry / set_state do not misalign rows.
        let gr_name = CString::new("tendon_soft_gripper_dynamic").unwrap();
        let gr_rw = unsafe { fg_rom_world_create_archetype(gr_name.as_ptr(), ptr::null(), ptr::null(), 16) };
        assert!(!gr_rw.is_null());
        let gr_rb = unsafe { fg_rom_batch_create_from_world(gr_rw, 2, 1) };
        assert!(!gr_rb.is_null());
        assert_eq!(unsafe { fg_rom_batch_is_generic(gr_rb) }, 1);

        let mut dims = FgRomTelemetryDims::default();
        assert_eq!(unsafe { fg_rom_batch_telemetry_dims(gr_rb, &mut dims) }, 0);
        assert_eq!(dims.n_tendon_servos, 3);
        assert_eq!(dims.n_joint_actuators, 1);
        assert_eq!(dims.n_total_actuators, 4);

        let sv_pos = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030];
        let sv_tgt = [0.010, 0.015, 0.020, 0.025, 0.030, 0.035];
        let jt_tgt = [0.02, -0.02];
        assert_eq!(
            unsafe {
                fg_rom_batch_set_state(
                    gr_rb,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    sv_pos.as_ptr(),
                    sv_pos.len(),
                    sv_tgt.as_ptr(),
                    sv_tgt.len(),
                    jt_tgt.as_ptr(),
                    jt_tgt.len(),
                )
            },
            0
        );

        let mut servo_out = vec![f64::NAN; 2 * dims.n_tendon_servos];
        let mut tension_out = vec![f64::NAN; 2 * dims.n_tendons];
        assert_eq!(
            unsafe {
                fg_rom_batch_get_telemetry_checked_into(
                    gr_rb,
                    servo_out.as_mut_ptr(),
                    servo_out.len(),
                    tension_out.as_mut_ptr(),
                    tension_out.len(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                )
            },
            0
        );
        for (idx, (&got, &expected)) in servo_out.iter().zip(sv_pos.iter()).enumerate() {
            assert!(
                (got - expected).abs() < 1e-12,
                "row-aligned servo[{idx}] mismatch: got {got}, expected {expected}"
            );
        }

        // 3. Test 9-param DR across ROM batch, full batch, and single world
        let ms = [1.1, 0.9];
        let bs = [1.5, 0.7];
        let ts = [2.0, 0.5];
        let sd = [-0.005, 0.005];
        let kp = [1.4, 0.8];
        let kd = [1.2, 0.9];
        assert_eq!(
            unsafe {
                fg_rom_batch_set_env_params_v2(
                    gr_rb,
                    ptr::null(),
                    ms.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    bs.as_ptr(),
                    ts.as_ptr(),
                    sd.as_ptr(),
                    kp.as_ptr(),
                    kd.as_ptr(),
                )
            },
            0
        );

        let q_json = CString::new(r#"{"archetype": "quadruped_flex_spine"}"#).unwrap();
        let bh = unsafe { fg_batch_create_from_json(q_json.as_ptr(), 2, 0.001, 1) };
        assert!(!bh.is_null());
        assert_eq!(
            unsafe {
                fg_batch_set_env_params_v2(
                    bh,
                    ptr::null(),
                    ms.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    bs.as_ptr(),
                    ts.as_ptr(),
                    sd.as_ptr(),
                    kp.as_ptr(),
                    kd.as_ptr(),
                )
            },
            0
        );

        let wh = unsafe { fg_world_create_from_json(q_json.as_ptr(), ptr::null()) };
        assert!(!wh.is_null());
        assert_eq!(
            unsafe {
                fg_world_set_env_params_v2(
                    wh, 1.2, 0.9, 1.0, 0.0, 0, 1.5, 1.0, 0.0, 0, 1.4, 0.8,
                )
            },
            0
        );

        unsafe {
            fg_world_free(wh);
            fg_batch_destroy(bh);
            fg_rom_batch_free(gr_rb);
            fg_rom_world_free(gr_rw);
        }
    }
}
