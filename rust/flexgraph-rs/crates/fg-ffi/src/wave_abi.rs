//! C-ABI exports for migrated Wave 1–16 Rust modules:
//! - `fg_mjcf_parse_extensions_json` (Wave 1/2/3/6/10 MJCF `<hfield>/<keyframe>/<contact>/<muscle>/<sensor>`)
//! - `fg_muscle_curves`, `fg_muscle_dynamics_eval`, `fg_muscle_step_batch` (Wave 6 MuJoCo 4.1 Hill-type muscle)
//! - `fg_mpm_cuda_source_utf8`, `fg_mpm_eval_stress_batch` (Wave 7 multi-material MLS-MPM)
//! - `fg_ccd_sphere_plane_toi`, `fg_ccd_sphere_sphere_toi`, `fg_ccd_solve_batch_json` (Wave 8 CCD/TOI)
//! - `fg_grid_hf_{create_json,sample_batch,free}` (Wave 1/2 discrete heightfield SDF)
//! - `fg_control_{rnea,body_jacobian,diff_ik_batch,osc_torque}_json` (Wave 9 RNEA/CRBA/IK/OSC)
//! - `fg_imu_eval_batch_json`, `fg_ft_eval_batch_json`, `fg_sensor_bank_eval_json` (Wave 10 sensors)
//! - `fg_terramech_{presets_json,create,step_contacts,step_batched,reset_envs,get_heights,sample,fit_from_mpm_json,free}`
//!   (Wave 16 Deformable Terramechanics)
//! - `fg_vbd_{create_box,step,get_positions,metrics,free}` (Wave 4 VBD tetrahedral FEM)
//! - `fg_dfsph_{create_json,step,get_positions,count,free}` (Wave 5 DFSPH fluid)
//! - `fg_cosserat_{create_straight,step,get_state,free}` (Wave 11 Cosserat elastic rod)
//! - `fg_gpu_{ccd,terramech,vbd,cosserat}_{create,free}` + `fg_wave_gpu_compile_probe`
//!   (Waves 8/13A/16 zero-Python Rust NVRTC + CUDA Graph engines)

use super::{
    checked_f64_mut_slice, checked_f64_slice, checked_mul_slice_len, ensure_finite_scalar,
    ffi_catch, ffi_catch_ptr,
};
use fg_contact::{
    solve_ccd_batch, swept_sphere_plane, swept_sphere_sphere, CcdToiQuery,
};
use fg_math::{Mat3, Vec3};
use fg_robots::parse_mjcf_extensions;
use fg_sdf::{GridHeightFieldSdf, HeightFieldInterp, SdfField};
use fg_solver::{
    alpha_dp_from_friction_deg, cohesion_pa_to_hencky, compile_articulation_topology,
    compute_body_fk, compute_body_jacobian, compute_mass_matrix, compute_osc_torque,
    compute_osc_torque_from_state, compute_rnea, cuda_mpm_stress_return_source,
    eval_mpm_stress_return, fit_terramech_from_mpm_curves, lame_from_e_nu, make_straight_rod,
    muscle_dynamics, muscle_fl, muscle_fp, muscle_fv, solve_diff_ik_batch, terramech_preset,
    ArticulationTreeRs, CosseratRodConfig, CosseratRodSolverRs, CosseratRodState,
    DeformableTerrainConfig, DeformableTerrainRs, DfsphConfig, DfsphFluidSolverRs,
    DfsphParticleState, DiffIkConfig, DiffIkTarget, ForceTorqueReading, ForceTorqueSensor,
    ForceTorqueSensorCfg, ForceTorqueState, GraphTopologyInput, ImuInput, ImuReading, ImuSensor,
    ImuSensorCfg, ImuState, MjcfSensorBank, MjcfSensorBankInput, MpmMaterialCfg, MpmMaterialKind,
    MuscleActuatorCfg, MuscleActuatorModel, OscConfig, QuatOrder, RigidBuoyantBody, RustCcdGpu,
    RustCosseratRodGpu, RustDeformableTerrainGpu, RustVbdTetGpu, SensorSpecRs,
    TerramechContactBody, TerramechFitInput, TerramechMaterialCfg, VbdTetConfig, VbdTetMesh,
    VbdTetSolverRs, WrenchFrame, TERRAMECH_PRESETS,
};
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::PathBuf;
use std::ptr;

unsafe fn req_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{name} pointer is null"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|e| format!("{name} invalid UTF-8: {e}"))
}

unsafe fn opt_cstr<'a>(ptr: *const c_char) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|e| format!("invalid UTF-8 string argument: {e}"))
}

fn parse_search_dirs(raw: Option<&str>) -> Result<Vec<PathBuf>, String> {
    match raw {
        Some(s) if !s.trim().is_empty() => {
            let items: Vec<String> = serde_json::from_str(s)
                .map_err(|e| format!("invalid extra_search_dirs_json: {e}"))?;
            Ok(items.into_iter().map(PathBuf::from).collect())
        }
        _ => Ok(Vec::new()),
    }
}

fn cstring_into_raw(s: String) -> Result<*mut c_char, String> {
    CString::new(s)
        .map(CString::into_raw)
        .map_err(|e| format!("NUL byte in output string: {e}"))
}

// ============================================================================
// MJCF Extensions (Waves 1/2/3/6/10)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_mjcf_parse_extensions_json(xml_utf8: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_mjcf_parse_extensions_json", || {
        let xml = req_cstr(xml_utf8, "xml_utf8")?;
        let ext = parse_mjcf_extensions(xml).map_err(|e| e.to_string())?;
        let json = serde_json::to_string(&ext).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

// ============================================================================
// Hill-Type Muscle Curves (Wave 6)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_muscle_curves(
    norm_len: f64,
    norm_vel: f64,
    lmin: f64,
    lmax: f64,
    fvmax: f64,
    fpmax: f64,
    out_fl_fv_fp: *mut f64,
) -> c_int {
    ffi_catch("fg_muscle_curves", || {
        let out = checked_f64_mut_slice(out_fl_fv_fp, 3, "out_fl_fv_fp")?;
        out[0] = muscle_fl(norm_len, lmin, lmax);
        out[1] = muscle_fv(norm_vel, fvmax);
        out[2] = muscle_fp(norm_len, lmax, fpmax);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_muscle_dynamics_eval(
    ctrl: f64,
    act: f64,
    tau_act: f64,
    tau_deact: f64,
    tau_smooth: f64,
    out_dact: *mut f64,
) -> c_int {
    ffi_catch("fg_muscle_dynamics_eval", || {
        let out = checked_f64_mut_slice(out_dact, 1, "out_dact")?;
        out[0] = muscle_dynamics(ctrl, act, tau_act, tau_deact, tau_smooth);
        Ok(())
    })
}

// ============================================================================
// MPM Multi-Material CUDA Source Emitter (Wave 7)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_mpm_cuda_source_utf8() -> *mut c_char {
    ffi_catch_ptr("fg_mpm_cuda_source_utf8", || {
        cstring_into_raw(cuda_mpm_stress_return_source().to_string())
    })
}

// ============================================================================
// Swept CCD / TOI (Wave 8)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_ccd_sphere_plane_toi(
    a0: *const f64,
    a1: *const f64,
    radius: f64,
    plane_normal: *const f64,
    plane_offset: f64,
    out_hit_toi_pt_n: *mut f64,
) -> c_int {
    ffi_catch("fg_ccd_sphere_plane_toi", || {
        let p0 = checked_f64_slice(a0, 3, "a0")?;
        let p1 = checked_f64_slice(a1, 3, "a1")?;
        let n = checked_f64_slice(plane_normal, 3, "plane_normal")?;
        let out = checked_f64_mut_slice(out_hit_toi_pt_n, 8, "out_hit_toi_pt_n")?;
        let r = swept_sphere_plane(
            Vec3::new(p0[0], p0[1], p0[2]),
            Vec3::new(p1[0], p1[1], p1[2]),
            radius,
            Vec3::new(n[0], n[1], n[2]),
            plane_offset,
        );
        out[0] = if r.hit { 1.0 } else { 0.0 };
        out[1] = r.toi;
        out[2] = r.point.x();
        out[3] = r.point.y();
        out[4] = r.point.z();
        out[5] = r.normal.x();
        out[6] = r.normal.y();
        out[7] = r.normal.z();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_ccd_sphere_sphere_toi(
    a0: *const f64,
    a1: *const f64,
    ra: f64,
    b0: *const f64,
    b1: *const f64,
    rb: f64,
    out_hit_toi_pt_n: *mut f64,
) -> c_int {
    ffi_catch("fg_ccd_sphere_sphere_toi", || {
        let pa0 = checked_f64_slice(a0, 3, "a0")?;
        let pa1 = checked_f64_slice(a1, 3, "a1")?;
        let pb0 = checked_f64_slice(b0, 3, "b0")?;
        let pb1 = checked_f64_slice(b1, 3, "b1")?;
        let out = checked_f64_mut_slice(out_hit_toi_pt_n, 8, "out_hit_toi_pt_n")?;
        let r = swept_sphere_sphere(
            Vec3::new(pa0[0], pa0[1], pa0[2]),
            Vec3::new(pa1[0], pa1[1], pa1[2]),
            ra,
            Vec3::new(pb0[0], pb0[1], pb0[2]),
            Vec3::new(pb1[0], pb1[1], pb1[2]),
            rb,
        );
        out[0] = if r.hit { 1.0 } else { 0.0 };
        out[1] = r.toi;
        out[2] = r.point.x();
        out[3] = r.point.y();
        out[4] = r.point.z();
        out[5] = r.normal.x();
        out[6] = r.normal.y();
        out[7] = r.normal.z();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_ccd_solve_batch_json(queries_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_ccd_solve_batch_json", || {
        let raw = req_cstr(queries_json, "queries_json")?;
        let queries: Vec<CcdToiQuery> =
            serde_json::from_str(raw).map_err(|e| format!("invalid queries_json: {e}"))?;
        let results = solve_ccd_batch(&queries);
        let json = serde_json::to_string(&results).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

// ============================================================================
// Deformable Terramechanics Heightfield (Wave 16)
// ============================================================================

pub struct FgTerramechHandle {
    terrain: DeformableTerrainRs,
}

#[no_mangle]
pub unsafe extern "C" fn fg_terramech_presets_json() -> *mut c_char {
    ffi_catch_ptr("fg_terramech_presets_json", || {
        let presets: Vec<(&str, _)> = TERRAMECH_PRESETS
            .iter()
            .map(|(name, cfg)| (*name, *cfg))
            .collect();
        let json = serde_json::to_string(&presets).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_terramech_create(
    cfg_json: *const c_char,
    base_h_ptr: *const f64,
    base_h_len: usize,
) -> *mut FgTerramechHandle {
    ffi_catch_ptr("fg_terramech_create", || {
        let cfg: DeformableTerrainConfig = match opt_cstr(cfg_json)? {
            Some(s) if !s.trim().is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("invalid cfg_json: {e}"))?
            }
            _ => DeformableTerrainConfig::default(),
        };
        let base_h = if base_h_len > 0 && !base_h_ptr.is_null() {
            Some(checked_f64_slice(base_h_ptr, base_h_len, "base_h")?)
        } else {
            None
        };
        let terrain = DeformableTerrainRs::new(cfg, base_h)?;
        Ok(Box::into_raw(Box::new(FgTerramechHandle { terrain })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_terramech_step_contacts(
    handle: *mut FgTerramechHandle,
    bodies_pos_vel_rw: *const f64,
    n_bodies: usize,
    dt: f64,
    update_soil: u32,
    avalanche_iters: usize,
    out_force_normal_pen_sink: *mut f64,
) -> c_int {
    ffi_catch("fg_terramech_step_contacts", || {
        if handle.is_null() {
            return Err("fg_terramech_step_contacts: null handle".into());
        }
        // Packed 8 f64 per body: [px, py, pz, vx, vy, vz, patch_radius, patch_width]
        let packed = checked_f64_slice(bodies_pos_vel_rw, n_bodies * 8, "bodies_pos_vel_rw")?;
        let out = checked_f64_mut_slice(
            out_force_normal_pen_sink,
            n_bodies * 9,
            "out_force_normal_pen_sink",
        )?;
        let mut bodies = Vec::with_capacity(n_bodies);
        for i in 0..n_bodies {
            let b = &packed[i * 8..(i + 1) * 8];
            bodies.push(TerramechContactBody::new(
                Vec3::new(b[0], b[1], b[2]),
                Vec3::new(b[3], b[4], b[5]),
                b[6],
                b[7],
            ));
        }
        let res = (*handle)
            .terrain
            .step_contacts(&bodies, dt, update_soil != 0, avalanche_iters);
        for i in 0..n_bodies {
            let c = res.contact(0, i);
            let o = &mut out[i * 9..(i + 1) * 9];
            o[0] = c.force_w.x();
            o[1] = c.force_w.y();
            o[2] = c.force_w.z();
            o[3] = c.normal_w.x();
            o[4] = c.normal_w.y();
            o[5] = c.normal_w.z();
            o[6] = c.penetration;
            o[7] = c.sinkage;
            o[8] = c.normal_force;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_terramech_sample(
    handle: *const FgTerramechHandle,
    env_idx: usize,
    px: f64,
    py: f64,
    out_h_normal: *mut f64,
) -> c_int {
    ffi_catch("fg_terramech_sample", || {
        if handle.is_null() {
            return Err("fg_terramech_sample: null handle".into());
        }
        let out = checked_f64_mut_slice(out_h_normal, 4, "out_h_normal")?;
        let (h, n) = (*handle).terrain.sample_height_and_normal(env_idx, px, py);
        out[0] = h;
        out[1] = n.x();
        out[2] = n.y();
        out[3] = n.z();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_terramech_free(handle: *mut FgTerramechHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// Zero-Python Rust NVRTC + CUDA Graph Wave Engines (Waves 8/13A/16)
// ============================================================================

pub struct FgGpuCcdHandle {
    _engine: RustCcdGpu,
}

pub struct FgGpuTerramechHandle {
    engine: RustDeformableTerrainGpu,
}

pub struct FgGpuVbdHandle {
    engine: RustVbdTetGpu,
}

pub struct FgGpuCosseratHandle {
    engine: RustCosseratRodGpu,
}

#[no_mangle]
pub unsafe extern "C" fn fg_wave_gpu_compile_probe(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> c_int {
    ffi_catch("fg_wave_gpu_compile_probe", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let fp64 = is_fp64 != 0;
        let _ccd = RustCcdGpu::new(fp64, device_ordinal, &dirs)?;
        let _ter = RustDeformableTerrainGpu::new(fp64, device_ordinal, &dirs)?;
        let _vbd = RustVbdTetGpu::new(fp64, device_ordinal, &dirs)?;
        let _rod = RustCosseratRodGpu::new(fp64, device_ordinal, &dirs)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_ccd_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgGpuCcdHandle {
    ffi_catch_ptr("fg_gpu_ccd_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustCcdGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgGpuCcdHandle { _engine: engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_ccd_free(handle: *mut FgGpuCcdHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_terramech_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgGpuTerramechHandle {
    ffi_catch_ptr("fg_gpu_terramech_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustDeformableTerrainGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgGpuTerramechHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_terramech_invalidate_graph(
    handle: *mut FgGpuTerramechHandle,
) -> c_int {
    ffi_catch("fg_gpu_terramech_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_gpu_terramech_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_terramech_free(handle: *mut FgGpuTerramechHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_vbd_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgGpuVbdHandle {
    ffi_catch_ptr("fg_gpu_vbd_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustVbdTetGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgGpuVbdHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_vbd_invalidate_graph(handle: *mut FgGpuVbdHandle) -> c_int {
    ffi_catch("fg_gpu_vbd_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_gpu_vbd_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_vbd_free(handle: *mut FgGpuVbdHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_cosserat_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgGpuCosseratHandle {
    ffi_catch_ptr("fg_gpu_cosserat_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustCosseratRodGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgGpuCosseratHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_cosserat_invalidate_graph(
    handle: *mut FgGpuCosseratHandle,
) -> c_int {
    ffi_catch("fg_gpu_cosserat_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_gpu_cosserat_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_cosserat_free(handle: *mut FgGpuCosseratHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// Keep unused pointer helper imported cleanly only if needed later.
#[allow(dead_code)]
fn _ptr_is_null<T>(p: *const T) -> bool {
    p == ptr::null()
}

// ============================================================================
// Shared Validation & Parsing Helpers for Wave 1–16 CPU C-ABI
// ============================================================================

fn default_true_wave() -> bool {
    true
}

fn default_one_f64() -> f64 {
    1.0
}

fn default_one_usize() -> usize {
    1
}

fn ensure_slice_finite(vals: &[f64], name: &str) -> Result<(), String> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(format!("non-finite value encountered in '{name}'"));
    }
    Ok(())
}

fn ensure_arr2_finite(v: [f64; 2], name: &str) -> Result<(), String> {
    ensure_slice_finite(&v, name)
}

fn ensure_arr3_finite(v: [f64; 3], name: &str) -> Result<(), String> {
    ensure_slice_finite(&v, name)
}

fn ensure_arr4_finite(v: [f64; 4], name: &str) -> Result<(), String> {
    ensure_slice_finite(&v, name)
}

unsafe fn checked_u8_slice<'a>(
    ptr: *const u8,
    len: usize,
    name: &str,
) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(format!("null pointer '{name}' with nonzero length {len}"));
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

#[inline]
fn mat3_from_row_major9(s: &[f64]) -> Mat3 {
    Mat3([
        [s[0], s[1], s[2]],
        [s[3], s[4], s[5]],
        [s[6], s[7], s[8]],
    ])
}

#[inline]
fn mat3_to_row_major9(m: Mat3, dst: &mut [f64]) {
    dst[0] = m.0[0][0];
    dst[1] = m.0[0][1];
    dst[2] = m.0[0][2];
    dst[3] = m.0[1][0];
    dst[4] = m.0[1][1];
    dst[5] = m.0[1][2];
    dst[6] = m.0[2][0];
    dst[7] = m.0[2][1];
    dst[8] = m.0[2][2];
}

fn parse_tree_or_graph_json_wave(raw: &str) -> Result<ArticulationTreeRs, String> {
    if let Ok(tree) = serde_json::from_str::<ArticulationTreeRs>(raw) {
        return Ok(tree);
    }
    let graph_in: GraphTopologyInput = serde_json::from_str(raw)
        .map_err(|e| format!("invalid ArticulationTreeRs or GraphTopologyInput JSON: {e}"))?;
    compile_articulation_topology(&graph_in)
}

fn parse_mpm_kind_flex(raw: &str) -> Result<MpmMaterialKind, String> {
    let key: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|&c| c != '_' && c != '-' && c != ' ')
        .collect();
    match key.as_str() {
        "druckerprager" => Ok(MpmMaterialKind::DruckerPrager),
        "snow" => Ok(MpmMaterialKind::Snow),
        "vonmises" => Ok(MpmMaterialKind::VonMises),
        "fluid" => Ok(MpmMaterialKind::Fluid),
        "corotated" => Ok(MpmMaterialKind::Corotated),
        _ => Err(format!("unknown MpmMaterialKind '{raw}'")),
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct MpmCfgFlexInput {
    kind: Option<String>,
    youngs_modulus: f64,
    poisson_ratio: f64,
    mu: Option<f64>,
    lam: Option<f64>,
    friction_angle_deg: f64,
    alpha_dp: Option<f64>,
    cohesion_c: Option<f64>,
    cohesion_pa: Option<f64>,
    snow_theta_c: f64,
    snow_theta_s: f64,
    snow_hardening: f64,
    yield_stress_pa: f64,
    fluid_bulk: f64,
    fluid_gamma: f64,
    fluid_visc: f64,
}

impl Default for MpmCfgFlexInput {
    fn default() -> Self {
        let d = MpmMaterialCfg::default();
        Self {
            kind: None,
            youngs_modulus: d.youngs_modulus,
            poisson_ratio: d.poisson_ratio,
            mu: None,
            lam: None,
            friction_angle_deg: d.friction_angle_deg,
            alpha_dp: None,
            cohesion_c: None,
            cohesion_pa: None,
            snow_theta_c: d.snow_theta_c,
            snow_theta_s: d.snow_theta_s,
            snow_hardening: d.snow_hardening,
            yield_stress_pa: d.yield_stress_pa,
            fluid_bulk: d.fluid_bulk,
            fluid_gamma: d.fluid_gamma,
            fluid_visc: d.fluid_visc,
        }
    }
}

fn parse_mpm_material_cfg(raw: Option<&str>) -> Result<MpmMaterialCfg, String> {
    let s = match raw {
        Some(v) if !v.trim().is_empty() => v,
        _ => return Ok(MpmMaterialCfg::default()),
    };
    if let Ok(cfg) = serde_json::from_str::<MpmMaterialCfg>(s) {
        cfg.validate()?;
        return Ok(cfg);
    }
    let inp: MpmCfgFlexInput =
        serde_json::from_str(s).map_err(|e| format!("invalid MpmMaterialCfg JSON: {e}"))?;
    let kind = match inp.kind.as_deref() {
        Some(k) => parse_mpm_kind_flex(k)?,
        None => MpmMaterialKind::DruckerPrager,
    };
    let (mu_def, lam_def) = lame_from_e_nu(inp.youngs_modulus, inp.poisson_ratio);
    let cohesion_c = match (inp.cohesion_c, inp.cohesion_pa) {
        (Some(c), _) => c,
        (None, Some(c_pa)) => cohesion_pa_to_hencky(
            c_pa,
            inp.youngs_modulus,
            inp.poisson_ratio,
            inp.friction_angle_deg,
        ),
        (None, None) => 0.0,
    };
    let cfg = MpmMaterialCfg {
        kind,
        youngs_modulus: inp.youngs_modulus,
        poisson_ratio: inp.poisson_ratio,
        mu: inp.mu.unwrap_or(mu_def),
        lam: inp.lam.unwrap_or(lam_def),
        friction_angle_deg: inp.friction_angle_deg,
        alpha_dp: inp
            .alpha_dp
            .unwrap_or_else(|| alpha_dp_from_friction_deg(inp.friction_angle_deg)),
        cohesion_c,
        snow_theta_c: inp.snow_theta_c,
        snow_theta_s: inp.snow_theta_s,
        snow_hardening: inp.snow_hardening,
        yield_stress_pa: inp.yield_stress_pa,
        fluid_bulk: inp.fluid_bulk,
        fluid_gamma: inp.fluid_gamma,
        fluid_visc: inp.fluid_visc,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn validate_muscle_cfg(cfg: &MuscleActuatorCfg) -> Result<(), String> {
    let fields = [
        cfg.range_min,
        cfg.range_max,
        cfg.force,
        cfg.scale,
        cfg.lmin,
        cfg.lmax,
        cfg.vmax,
        cfg.fpmax,
        cfg.fvmax,
        cfg.tau_act,
        cfg.tau_deact,
        cfg.tau_smooth,
        cfg.gear,
        cfg.lengthrange[0],
        cfg.lengthrange[1],
        cfg.acc0,
    ];
    ensure_slice_finite(&fields, "MuscleActuatorCfg")
}

fn parse_muscle_cfgs_json(raw: Option<&str>, n: usize) -> Result<Vec<MuscleActuatorCfg>, String> {
    match raw {
        None => {
            let def = MuscleActuatorCfg::default();
            Ok(vec![def; n])
        }
        Some(s) if s.trim().is_empty() => {
            let def = MuscleActuatorCfg::default();
            Ok(vec![def; n])
        }
        Some(s) => {
            let trimmed = s.trim_start();
            if trimmed.starts_with('[') {
                let cfgs: Vec<MuscleActuatorCfg> = serde_json::from_str(s)
                    .map_err(|e| format!("invalid MuscleActuatorCfg array JSON: {e}"))?;
                if cfgs.len() != n {
                    return Err(format!(
                        "MuscleActuatorCfg array length {} != n ({n})",
                        cfgs.len()
                    ));
                }
                for c in &cfgs {
                    validate_muscle_cfg(c)?;
                }
                Ok(cfgs)
            } else {
                let cfg: MuscleActuatorCfg = serde_json::from_str(s)
                    .map_err(|e| format!("invalid MuscleActuatorCfg JSON: {e}"))?;
                validate_muscle_cfg(&cfg)?;
                Ok(vec![cfg; n])
            }
        }
    }
}

fn validate_grid_bounds(
    nx: usize,
    ny: usize,
    x_range: [f64; 2],
    y_range: [f64; 2],
) -> Result<usize, String> {
    if nx < 2 || ny < 2 {
        return Err(format!(
            "GridHeightFieldSdf requires nx >= 2 && ny >= 2 (got {nx}x{ny})"
        ));
    }
    ensure_arr2_finite(x_range, "x_range")?;
    ensure_arr2_finite(y_range, "y_range")?;
    if x_range[1] <= x_range[0] || y_range[1] <= y_range[0] {
        return Err(format!(
            "invalid heightfield bounds x={x_range:?}, y={y_range:?}"
        ));
    }
    checked_mul_slice_len(&[nx, ny], "heightfield grid")
}

// ============================================================================
// 1. GridHeightFieldSdf Handle (Wave 1/2)
// ============================================================================

/// Opaque handle owning a discrete bilinear/bicubic [`GridHeightFieldSdf`].
pub struct FgGridHfHandle {
    sdf: GridHeightFieldSdf,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum GridHfCreateReq {
    Stairs {
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        step_width: f64,
        step_height: f64,
        #[serde(default)]
        flat_start_x: f64,
        #[serde(default = "default_true_wave")]
        ascending: bool,
        #[serde(default)]
        mat_id: usize,
    },
    Perlin {
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        amplitude: f64,
        octaves: usize,
        freq: f64,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        interp: HeightFieldInterp,
        #[serde(default)]
        mat_id: usize,
    },
    SteppingStones {
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        stone_size: f64,
        gap_width: f64,
        pit_depth: f64,
        #[serde(default)]
        height_jitter: f64,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        mat_id: usize,
    },
    Grid {
        heights: Vec<f64>,
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        #[serde(default)]
        z_offset: f64,
        #[serde(default)]
        interp: HeightFieldInterp,
        #[serde(default)]
        mat_id: usize,
        #[serde(default)]
        mat_ids: Option<Vec<usize>>,
    },
    MjcfHfield {
        heights_norm: Vec<f64>,
        nrow: usize,
        ncol: usize,
        size: [f64; 4],
        #[serde(default)]
        pos: [f64; 3],
        #[serde(default = "default_true_wave")]
        flip_rows: bool,
        #[serde(default)]
        interp: HeightFieldInterp,
        #[serde(default)]
        mat_id: usize,
    },
}

/// Construct a [`GridHeightFieldSdf`] handle from a serde-tagged JSON request
/// (`"stairs"`, `"perlin"`, `"stepping_stones"`, `"grid"`, or `"mjcf_hfield"`).
#[no_mangle]
pub unsafe extern "C" fn fg_grid_hf_create_json(spec_json: *const c_char) -> *mut FgGridHfHandle {
    ffi_catch_ptr("fg_grid_hf_create_json", || {
        let raw = req_cstr(spec_json, "spec_json")?;
        let req: GridHfCreateReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid GridHfCreateReq JSON: {e}"))?;
        let sdf = match req {
            GridHfCreateReq::Stairs {
                nx,
                ny,
                x_range,
                y_range,
                step_width,
                step_height,
                flat_start_x,
                ascending,
                mat_id,
            } => {
                validate_grid_bounds(nx, ny, x_range, y_range)?;
                ensure_finite_scalar(step_width, "step_width")?;
                ensure_finite_scalar(step_height, "step_height")?;
                ensure_finite_scalar(flat_start_x, "flat_start_x")?;
                GridHeightFieldSdf::procedural_stairs(
                    nx,
                    ny,
                    x_range,
                    y_range,
                    step_width,
                    step_height,
                    flat_start_x,
                    ascending,
                    mat_id,
                )
            }
            GridHfCreateReq::Perlin {
                nx,
                ny,
                x_range,
                y_range,
                amplitude,
                octaves,
                freq,
                seed,
                interp,
                mat_id,
            } => {
                validate_grid_bounds(nx, ny, x_range, y_range)?;
                ensure_finite_scalar(amplitude, "amplitude")?;
                ensure_finite_scalar(freq, "freq")?;
                if octaves > 64 {
                    return Err(format!("octaves must be <= 64, got {octaves}"));
                }
                GridHeightFieldSdf::procedural_perlin_terrain(
                    nx, ny, x_range, y_range, amplitude, octaves, freq, seed, interp, mat_id,
                )
            }
            GridHfCreateReq::SteppingStones {
                nx,
                ny,
                x_range,
                y_range,
                stone_size,
                gap_width,
                pit_depth,
                height_jitter,
                seed,
                mat_id,
            } => {
                validate_grid_bounds(nx, ny, x_range, y_range)?;
                ensure_finite_scalar(stone_size, "stone_size")?;
                ensure_finite_scalar(gap_width, "gap_width")?;
                ensure_finite_scalar(pit_depth, "pit_depth")?;
                ensure_finite_scalar(height_jitter, "height_jitter")?;
                GridHeightFieldSdf::procedural_stepping_stones(
                    nx,
                    ny,
                    x_range,
                    y_range,
                    stone_size,
                    gap_width,
                    pit_depth,
                    height_jitter,
                    seed,
                    mat_id,
                )
            }
            GridHfCreateReq::Grid {
                heights,
                nx,
                ny,
                x_range,
                y_range,
                z_offset,
                interp,
                mat_id,
                mat_ids,
            } => {
                let expected = validate_grid_bounds(nx, ny, x_range, y_range)?;
                ensure_finite_scalar(z_offset, "z_offset")?;
                if heights.len() != expected {
                    return Err(format!(
                        "heights length {} != nx * ny ({expected})",
                        heights.len()
                    ));
                }
                ensure_slice_finite(&heights, "heights")?;
                if let Some(ref m) = mat_ids {
                    if m.len() != expected {
                        return Err(format!(
                            "mat_ids length {} != nx * ny ({expected})",
                            m.len()
                        ));
                    }
                }
                GridHeightFieldSdf::from_grid(
                    heights, nx, ny, x_range, y_range, z_offset, interp, mat_id, mat_ids,
                )
            }
            GridHfCreateReq::MjcfHfield {
                heights_norm,
                nrow,
                ncol,
                size,
                pos,
                flip_rows,
                interp,
                mat_id,
            } => {
                if nrow < 2 || ncol < 2 {
                    return Err(format!(
                        "mjcf_hfield requires nrow >= 2 && ncol >= 2 (got {nrow}x{ncol})"
                    ));
                }
                let need = checked_mul_slice_len(&[nrow, ncol], "mjcf_hfield grid")?;
                if heights_norm.len() < need {
                    return Err(format!(
                        "heights_norm length {} < nrow * ncol ({need})",
                        heights_norm.len()
                    ));
                }
                ensure_arr4_finite(size, "size")?;
                ensure_arr3_finite(pos, "pos")?;
                ensure_slice_finite(&heights_norm[..need], "heights_norm")?;
                if size[0] <= 0.0 || size[1] <= 0.0 {
                    return Err(format!(
                        "mjcf_hfield half-extents size[0..2] must be > 0 (got {}, {})",
                        size[0], size[1]
                    ));
                }
                GridHeightFieldSdf::from_mjcf_hfield(
                    &heights_norm,
                    nrow,
                    ncol,
                    size,
                    Vec3::new(pos[0], pos[1], pos[2]),
                    flip_rows,
                    interp,
                    mat_id,
                )
            }
        };
        Ok(Box::into_raw(Box::new(FgGridHfHandle { sdf })))
    })
}

/// Batch-sample a [`GridHeightFieldSdf`] at `xy_ptr [n * 2]`.
///
/// - `out_phi_n_ptr` (nullable): `[n * 4]` packed `[phi(x,y,0), nx, ny, nz]`.
/// - `out_h_n_ptr` (nullable): `[n * 4]` packed `[height(x,y), nx, ny, nz]`.
#[no_mangle]
pub unsafe extern "C" fn fg_grid_hf_sample_batch(
    handle: *const FgGridHfHandle,
    xy_ptr: *const f64,
    n: usize,
    out_phi_n_ptr: *mut f64,
    out_h_n_ptr: *mut f64,
) -> c_int {
    ffi_catch("fg_grid_hf_sample_batch", || {
        if handle.is_null() {
            return Err("fg_grid_hf_sample_batch: null handle".into());
        }
        if n == 0 {
            return Ok(());
        }
        if out_phi_n_ptr.is_null() && out_h_n_ptr.is_null() {
            return Err(
                "fg_grid_hf_sample_batch: at least one output pointer must be non-null".into(),
            );
        }
        let xy_len = checked_mul_slice_len(&[n, 2], "xy")?;
        let out_len = checked_mul_slice_len(&[n, 4], "out_phi_n/out_h_n")?;
        let xy = checked_f64_slice(xy_ptr, xy_len, "xy")?;
        let mut phi_out = if out_phi_n_ptr.is_null() {
            None
        } else {
            Some(checked_f64_mut_slice(
                out_phi_n_ptr,
                out_len,
                "out_phi_n_ptr",
            )?)
        };
        let mut h_out = if out_h_n_ptr.is_null() {
            None
        } else {
            Some(checked_f64_mut_slice(
                out_h_n_ptr,
                out_len,
                "out_h_n_ptr",
            )?)
        };
        let sdf = &(*handle).sdf;
        for i in 0..n {
            let x = xy[2 * i];
            let y = xy[2 * i + 1];
            if let Some(ref mut dst) = phi_out {
                let q = sdf.query(Vec3::new(x, y, 0.0));
                let o = &mut dst[4 * i..4 * i + 4];
                o[0] = q.phi;
                o[1] = q.normal.x();
                o[2] = q.normal.y();
                o[3] = q.normal.z();
            }
            if let Some(ref mut dst) = h_out {
                let (h, norm) = sdf.sample_height_and_normal(x, y);
                let o = &mut dst[4 * i..4 * i + 4];
                o[0] = h;
                o[1] = norm.x();
                o[2] = norm.y();
                o[3] = norm.z();
            }
        }
        Ok(())
    })
}

/// Destroy a [`FgGridHfHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_grid_hf_free(handle: *mut FgGridHfHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 2. MuscleActuatorModel Batch (Wave 6)
// ============================================================================

/// Step a batch of `n` Hill-type muscle actuators by `dt` using [`MuscleActuatorModel`].
///
/// - `cfg_json` (nullable): defaults to `MuscleActuatorCfg::default()`; accepts either a single
///   `MuscleActuatorCfg` object (broadcast to `n`) or a JSON array of length `n`.
/// - `act_inout_ptr`: updated in-place with next activation in `[0, 1]`.
/// - `out_force_ptr`: receives raw muscle force `gain * act_next + bias` (`tau_out = gear * force`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_muscle_step_batch(
    cfg_json: *const c_char,
    n: usize,
    dt: f64,
    length_ptr: *const f64,
    velocity_ptr: *const f64,
    ctrl_ptr: *const f64,
    act_inout_ptr: *mut f64,
    out_force_ptr: *mut f64,
) -> c_int {
    ffi_catch("fg_muscle_step_batch", || {
        ensure_finite_scalar(dt, "dt")?;
        if n == 0 {
            let _ = parse_muscle_cfgs_json(opt_cstr(cfg_json)?, 0)?;
            return Ok(());
        }
        let cfgs = parse_muscle_cfgs_json(opt_cstr(cfg_json)?, n)?;
        let length = checked_f64_slice(length_ptr, n, "length")?;
        let velocity = checked_f64_slice(velocity_ptr, n, "velocity")?;
        let ctrl = checked_f64_slice(ctrl_ptr, n, "ctrl")?;
        let act_inout = checked_f64_mut_slice(act_inout_ptr, n, "act_inout")?;
        ensure_slice_finite(act_inout, "act_inout")?;
        let out_force = checked_f64_mut_slice(out_force_ptr, n, "out_force")?;

        let mut model = MuscleActuatorModel::new(cfgs, 1)?;
        model.act_mut().copy_from_slice(act_inout);
        let outputs = model.step_batch_full(length, velocity, ctrl, dt)?;
        for i in 0..n {
            act_inout[i] = outputs[i].act;
            out_force[i] = outputs[i].force;
        }
        Ok(())
    })
}

// ============================================================================
// 3. MpmMaterial Stress Return Batch (Wave 7)
// ============================================================================

/// Evaluate Wave 7 multi-material MLS-MPM stress return mapping for `n` particles.
///
/// - `cfg_json` (nullable): `MpmMaterialCfg` JSON (supports PascalCase or snake_case `kind`,
///   optional derived `mu`/`lam`/`alpha_dp`, and optional `cohesion_pa` conversion).
/// - `f9_ptr`: required `[n * 9]` row-major deformation gradient `F`.
/// - `c9_ptr` (nullable): `[n * 9]` row-major velocity gradient `C`; defaults to zero.
/// - `jp_inout_ptr` (nullable): `[n]` constitutive log-volume state `MpmMaterialState.vc`
///   (Drucker-Prager excess plastic log-volume, default `0.0`; Snow `log(J_p)`, default `0.0`
///   where `J_p = exp(vc)`).
/// - `out_tau9_ptr`, `out_cauchy9_ptr`, `out_f9_new_ptr` (each nullable): `[n * 9]` row-major outputs.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_mpm_eval_stress_batch(
    cfg_json: *const c_char,
    n: usize,
    f9_ptr: *const f64,
    c9_ptr: *const f64,
    jp_inout_ptr: *mut f64,
    out_tau9_ptr: *mut f64,
    out_cauchy9_ptr: *mut f64,
    out_f9_new_ptr: *mut f64,
) -> c_int {
    ffi_catch("fg_mpm_eval_stress_batch", || {
        let cfg = parse_mpm_material_cfg(opt_cstr(cfg_json)?)?;
        if n == 0 {
            return Ok(());
        }
        let n9 = checked_mul_slice_len(&[n, 9], "mpm tensors")?;
        let f9 = checked_f64_slice(f9_ptr, n9, "f9")?;
        let c9 = if c9_ptr.is_null() {
            None
        } else {
            Some(checked_f64_slice(c9_ptr, n9, "c9")?)
        };
        let mut jp_inout = if jp_inout_ptr.is_null() {
            None
        } else {
            let s = checked_f64_mut_slice(jp_inout_ptr, n, "jp_inout")?;
            ensure_slice_finite(s, "jp_inout")?;
            Some(s)
        };
        let mut out_tau9 = if out_tau9_ptr.is_null() {
            None
        } else {
            Some(checked_f64_mut_slice(out_tau9_ptr, n9, "out_tau9")?)
        };
        let mut out_cauchy9 = if out_cauchy9_ptr.is_null() {
            None
        } else {
            Some(checked_f64_mut_slice(out_cauchy9_ptr, n9, "out_cauchy9")?)
        };
        let mut out_f9_new = if out_f9_new_ptr.is_null() {
            None
        } else {
            Some(checked_f64_mut_slice(out_f9_new_ptr, n9, "out_f9_new")?)
        };

        for i in 0..n {
            let off = i * 9;
            let f_tr = mat3_from_row_major9(&f9[off..off + 9]);
            let c_grad = match c9 {
                Some(s) => mat3_from_row_major9(&s[off..off + 9]),
                None => Mat3::ZERO,
            };
            let vc_in = jp_inout.as_ref().map_or(0.0, |s| s[i]);
            let res = eval_mpm_stress_return(&cfg, f_tr, c_grad, vc_in);
            if let Some(ref mut s) = jp_inout {
                s[i] = res.vc_new;
            }
            if let Some(ref mut dst) = out_tau9 {
                mat3_to_row_major9(res.tau, &mut dst[off..off + 9]);
            }
            if let Some(ref mut dst) = out_cauchy9 {
                mat3_to_row_major9(res.cauchy, &mut dst[off..off + 9]);
            }
            if let Some(ref mut dst) = out_f9_new {
                mat3_to_row_major9(res.f_new, &mut dst[off..off + 9]);
            }
        }
        Ok(())
    })
}

// ============================================================================
// 4. Control: RNEA, CRBA, Body Jacobian, Diff-IK Batch & OSC (Wave 9)
// ============================================================================

#[derive(Deserialize)]
struct ControlRneaReq {
    q: Vec<f64>,
    #[serde(default)]
    qd: Option<Vec<f64>>,
    #[serde(default)]
    qdd: Option<Vec<f64>>,
    #[serde(default = "default_one_f64")]
    mass_scale: f64,
    #[serde(default)]
    include_mass_matrix: bool,
}

#[derive(Serialize)]
struct ControlRneaResp {
    tau: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mass_matrix: Option<Vec<f64>>,
    n_v: usize,
}

/// Evaluate exact RNEA inverse dynamics `tau = M(q) qdd + C(q, qd)` (and optional CRBA `M(q)`).
#[no_mangle]
pub unsafe extern "C" fn fg_control_rnea_json(
    tree_json: *const c_char,
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_control_rnea_json", || {
        let tree = parse_tree_or_graph_json_wave(req_cstr(tree_json, "tree_json")?)?;
        let req: ControlRneaReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid ControlRneaReq JSON: {e}"))?;
        ensure_slice_finite(&req.q, "q")?;
        if let Some(ref qd) = req.qd {
            ensure_slice_finite(qd, "qd")?;
        }
        if let Some(ref qdd) = req.qdd {
            ensure_slice_finite(qdd, "qdd")?;
        }
        ensure_finite_scalar(req.mass_scale, "mass_scale")?;
        let tau = compute_rnea(
            &tree,
            &req.q,
            req.qd.as_deref(),
            req.qdd.as_deref(),
            req.mass_scale,
        )?;
        let mass_matrix = if req.include_mass_matrix {
            Some(compute_mass_matrix(&tree, &req.q, req.mass_scale)?)
        } else {
            None
        };
        let resp = ControlRneaResp {
            tau,
            mass_matrix,
            n_v: tree.n_v,
        };
        let json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

#[derive(Deserialize)]
struct ControlBodyJacReq {
    q: Vec<f64>,
    body_idx: usize,
    #[serde(default)]
    local_offset: [f64; 3],
    #[serde(default)]
    is_graph_body: bool,
}

#[derive(Serialize)]
struct ControlBodyJacResp {
    pos: [f64; 3],
    quat_xyzw: [f64; 4],
    jacobian: Vec<f64>,
    rows: usize,
    cols: usize,
}

/// Evaluate body FK pose `(pos, quat_xyzw)` and analytical `6 x n_v` geometric Jacobian.
#[no_mangle]
pub unsafe extern "C" fn fg_control_body_jacobian_json(
    tree_json: *const c_char,
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_control_body_jacobian_json", || {
        let tree = parse_tree_or_graph_json_wave(req_cstr(tree_json, "tree_json")?)?;
        let req: ControlBodyJacReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid ControlBodyJacReq JSON: {e}"))?;
        ensure_slice_finite(&req.q, "q")?;
        ensure_arr3_finite(req.local_offset, "local_offset")?;
        let (pos, quat_xyzw) =
            compute_body_fk(&tree, &req.q, req.body_idx, req.local_offset, req.is_graph_body)?;
        let jacobian = compute_body_jacobian(
            &tree,
            &req.q,
            req.body_idx,
            req.local_offset,
            req.is_graph_body,
        )?;
        let resp = ControlBodyJacResp {
            pos,
            quat_xyzw,
            jacobian,
            rows: 6,
            cols: tree.n_v,
        };
        let json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

#[derive(Deserialize)]
struct ControlDiffIkBatchReq {
    q_batch: Vec<f64>,
    body_idx: usize,
    targets: Vec<DiffIkTarget>,
    #[serde(default)]
    config: DiffIkConfig,
    #[serde(default)]
    q_nominal_batch: Option<Vec<f64>>,
    #[serde(default)]
    joint_mask: Option<Vec<f64>>,
}

/// Evaluate Rayon-batched differential inverse kinematics returning `Vec<DiffIkResult>` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_control_diff_ik_batch_json(
    tree_json: *const c_char,
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_control_diff_ik_batch_json", || {
        let tree = parse_tree_or_graph_json_wave(req_cstr(tree_json, "tree_json")?)?;
        let req: ControlDiffIkBatchReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid ControlDiffIkBatchReq JSON: {e}"))?;
        ensure_slice_finite(&req.q_batch, "q_batch")?;
        for t in &req.targets {
            ensure_arr3_finite(t.pos, "target.pos")?;
            ensure_arr4_finite(t.quat_xyzw, "target.quat_xyzw")?;
        }
        if let Some(ref nom) = req.q_nominal_batch {
            ensure_slice_finite(nom, "q_nominal_batch")?;
        }
        if let Some(ref mask) = req.joint_mask {
            ensure_slice_finite(mask, "joint_mask")?;
        }
        let results = solve_diff_ik_batch(
            &tree,
            &req.q_batch,
            req.body_idx,
            &req.targets,
            &req.config,
            req.q_nominal_batch.as_deref(),
            req.joint_mask.as_deref(),
        )?;
        let json = serde_json::to_string(&results).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ControlOscReq {
    FromMatrices {
        m_mat: Vec<f64>,
        c_bias: Vec<f64>,
        j_task: Vec<f64>,
        task_dim: usize,
        nv: usize,
        a_task_des: Vec<f64>,
        #[serde(default)]
        tau_null: Option<Vec<f64>>,
        #[serde(default)]
        j_dot_qd: Option<Vec<f64>>,
        #[serde(default)]
        config: OscConfig,
    },
    FromState {
        q: Vec<f64>,
        qd: Vec<f64>,
        body_idx: usize,
        #[serde(default)]
        local_offset: [f64; 3],
        #[serde(default)]
        is_graph_body: bool,
        target: DiffIkTarget,
        #[serde(default)]
        q_nominal: Option<Vec<f64>>,
        #[serde(default)]
        j_dot_qd: Option<Vec<f64>>,
        #[serde(default)]
        config: OscConfig,
    },
}

/// Evaluate Operational Space Control torques and dynamically consistent operators (`OscOutput` JSON).
///
/// Supports either state mode (`tree_json` required, `req_json` carries `q`, `qd`, `body_idx`, `target`)
/// or matrix mode (`tree_json` nullable, `req_json` carries `m_mat`, `c_bias`, `j_task`, `task_dim`, `nv`, `a_task_des`).
#[no_mangle]
pub unsafe extern "C" fn fg_control_osc_torque_json(
    tree_json: *const c_char,
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_control_osc_torque_json", || {
        let req: ControlOscReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid ControlOscReq JSON: {e}"))?;
        let out = match req {
            ControlOscReq::FromMatrices {
                m_mat,
                c_bias,
                j_task,
                task_dim,
                nv,
                a_task_des,
                tau_null,
                j_dot_qd,
                config,
            } => {
                ensure_slice_finite(&m_mat, "m_mat")?;
                ensure_slice_finite(&c_bias, "c_bias")?;
                ensure_slice_finite(&j_task, "j_task")?;
                ensure_slice_finite(&a_task_des, "a_task_des")?;
                if let Some(ref tn) = tau_null {
                    ensure_slice_finite(tn, "tau_null")?;
                }
                if let Some(ref jdq) = j_dot_qd {
                    ensure_slice_finite(jdq, "j_dot_qd")?;
                }
                compute_osc_torque(
                    &m_mat,
                    &c_bias,
                    &j_task,
                    task_dim,
                    nv,
                    &a_task_des,
                    tau_null.as_deref(),
                    j_dot_qd.as_deref(),
                    &config,
                )?
            }
            ControlOscReq::FromState {
                q,
                qd,
                body_idx,
                local_offset,
                is_graph_body,
                target,
                q_nominal,
                j_dot_qd,
                config,
            } => {
                let tree = parse_tree_or_graph_json_wave(req_cstr(tree_json, "tree_json")?)?;
                ensure_slice_finite(&q, "q")?;
                ensure_slice_finite(&qd, "qd")?;
                ensure_arr3_finite(local_offset, "local_offset")?;
                ensure_arr3_finite(target.pos, "target.pos")?;
                ensure_arr4_finite(target.quat_xyzw, "target.quat_xyzw")?;
                if let Some(ref nom) = q_nominal {
                    ensure_slice_finite(nom, "q_nominal")?;
                }
                if let Some(ref jdq) = j_dot_qd {
                    ensure_slice_finite(jdq, "j_dot_qd")?;
                }
                compute_osc_torque_from_state(
                    &tree,
                    &q,
                    &qd,
                    body_idx,
                    local_offset,
                    is_graph_body,
                    &target,
                    q_nominal.as_deref(),
                    j_dot_qd.as_deref(),
                    &config,
                )?
            }
        };
        let json = serde_json::to_string(&out).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

// ============================================================================
// 5. Sensors: IMU, Force/Torque, and MjcfSensorBank (Wave 10)
// ============================================================================

#[derive(Deserialize)]
struct ImuEvalBatchReq {
    #[serde(default)]
    cfg: ImuSensorCfg,
    #[serde(default)]
    states: Option<Vec<ImuState>>,
    inputs: Vec<ImuInput>,
    dt: f64,
    #[serde(default)]
    add_noise: bool,
    #[serde(default)]
    reset_first: bool,
}

#[derive(Serialize)]
struct ImuEvalBatchResp {
    readings: Vec<ImuReading>,
    states: Vec<ImuState>,
}

/// Evaluate a Rayon-parallel batch of Sim2Real 6/9-axis IMUs returning `{readings, states}` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_imu_eval_batch_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_imu_eval_batch_json", || {
        let req: ImuEvalBatchReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid ImuEvalBatchReq JSON: {e}"))?;
        ensure_finite_scalar(req.dt, "dt")?;
        if req.dt < 0.0 {
            return Err(format!("dt must be >= 0, got {}", req.dt));
        }
        for inp in &req.inputs {
            ensure_arr4_finite(inp.quat_xyzw, "input.quat_xyzw")?;
            ensure_arr3_finite(inp.ang_vel_w, "input.ang_vel_w")?;
            if let Some(a) = inp.lin_acc_w {
                ensure_arr3_finite(a, "input.lin_acc_w")?;
            }
            if let Some(a) = inp.ang_acc_w {
                ensure_arr3_finite(a, "input.ang_acc_w")?;
            }
            if let Some(v) = inp.lin_vel_w {
                ensure_arr3_finite(v, "input.lin_vel_w")?;
            }
        }
        let sensor = ImuSensor::new(req.cfg);
        let init_needed = req.states.is_none() || req.reset_first;
        let mut states = req
            .states
            .unwrap_or_else(|| vec![ImuState::default(); req.inputs.len()]);
        if states.len() != req.inputs.len() {
            return Err(format!(
                "states len {} != inputs len {}",
                states.len(),
                req.inputs.len()
            ));
        }
        if init_needed {
            sensor.reset_batch(&mut states);
        }
        let readings = sensor.update_batch(&mut states, &req.inputs, req.dt, req.add_noise)?;
        let resp = ImuEvalBatchResp { readings, states };
        let json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

fn default_wrench_frame_body() -> WrenchFrame {
    WrenchFrame::Body
}

#[derive(Deserialize)]
struct FtEvalBatchReq {
    #[serde(default)]
    cfg: ForceTorqueSensorCfg,
    #[serde(default)]
    states: Option<Vec<ForceTorqueState>>,
    wrenches: Vec<[f64; 6]>,
    body_quats_xyzw: Vec<[f64; 4]>,
    dt: f64,
    #[serde(default = "default_wrench_frame_body")]
    frame: WrenchFrame,
    #[serde(default)]
    add_noise: bool,
    #[serde(default)]
    tare: bool,
}

#[derive(Serialize)]
struct FtEvalBatchResp {
    readings: Vec<ForceTorqueReading>,
    states: Vec<ForceTorqueState>,
}

/// Evaluate a batch of 6-axis Force/Torque sensors returning `{readings, states}` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_ft_eval_batch_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_ft_eval_batch_json", || {
        let req: FtEvalBatchReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid FtEvalBatchReq JSON: {e}"))?;
        ensure_finite_scalar(req.dt, "dt")?;
        if req.dt < 0.0 {
            return Err(format!("dt must be >= 0, got {}", req.dt));
        }
        let n = req.wrenches.len();
        if req.body_quats_xyzw.len() != n {
            return Err(format!(
                "body_quats_xyzw len {} != wrenches len {n}",
                req.body_quats_xyzw.len()
            ));
        }
        for w in &req.wrenches {
            ensure_slice_finite(w, "wrenches")?;
        }
        for &q in &req.body_quats_xyzw {
            ensure_arr4_finite(q, "body_quats_xyzw")?;
        }
        let mut states = req
            .states
            .unwrap_or_else(|| vec![ForceTorqueState::default(); n]);
        if states.len() != n {
            return Err(format!("states len {} != wrenches len {n}", states.len()));
        }
        let sensor = ForceTorqueSensor::new(req.cfg);
        let mut readings = Vec::with_capacity(n);
        for i in 0..n {
            if req.tare {
                if states[i].has_state {
                    states[i].tare_offset = states[i].last_pre_tare;
                    states[i].tare_pending = false;
                } else {
                    states[i].tare_pending = true;
                }
            }
            readings.push(sensor.update_state(
                &mut states[i],
                i,
                req.wrenches[i],
                req.body_quats_xyzw[i],
                req.dt,
                req.frame,
                req.add_noise,
            ));
        }
        let resp = FtEvalBatchResp { readings, states };
        let json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

fn default_quat_order_xyzw() -> QuatOrder {
    QuatOrder::Xyzw
}

#[derive(Deserialize)]
struct SensorBankEvalReq {
    sensors: Vec<SensorSpecRs>,
    #[serde(default = "default_quat_order_xyzw")]
    quat_order: QuatOrder,
    #[serde(default)]
    seed: u64,
    #[serde(default = "default_one_usize")]
    batch: usize,
    #[serde(default)]
    q_batch: Option<Vec<f64>>,
    #[serde(default)]
    qd_batch: Option<Vec<f64>>,
    #[serde(default)]
    qdd_batch: Option<Vec<f64>>,
    #[serde(default)]
    ctrl_batch: Option<Vec<f64>>,
    #[serde(default)]
    touch_forces: Option<Vec<f64>>,
    #[serde(default)]
    body_wrenches_world: Option<Vec<[f64; 6]>>,
    #[serde(default)]
    sim_time: f64,
    #[serde(default)]
    apply_noise: bool,
    #[serde(default)]
    rng_step: u64,
}

#[derive(Serialize)]
struct SensorBankEvalResp {
    batch: usize,
    total_dim: usize,
    n_touch: usize,
    sensor_names: Vec<String>,
    data: Vec<f64>,
}

/// Compile and evaluate an [`MjcfSensorBank`] over one or `batch` environments in declaration order.
#[no_mangle]
pub unsafe extern "C" fn fg_sensor_bank_eval_json(
    tree_json: *const c_char,
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_sensor_bank_eval_json", || {
        let tree = parse_tree_or_graph_json_wave(req_cstr(tree_json, "tree_json")?)?;
        let req: SensorBankEvalReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid SensorBankEvalReq JSON: {e}"))?;
        ensure_finite_scalar(req.sim_time, "sim_time")?;
        if let Some(ref s) = req.q_batch {
            ensure_slice_finite(s, "q_batch")?;
        }
        if let Some(ref s) = req.qd_batch {
            ensure_slice_finite(s, "qd_batch")?;
        }
        if let Some(ref s) = req.qdd_batch {
            ensure_slice_finite(s, "qdd_batch")?;
        }
        if let Some(ref s) = req.ctrl_batch {
            ensure_slice_finite(s, "ctrl_batch")?;
        }
        if let Some(ref s) = req.touch_forces {
            ensure_slice_finite(s, "touch_forces")?;
        }
        if let Some(ref bw) = req.body_wrenches_world {
            for w in bw {
                ensure_slice_finite(w, "body_wrenches_world")?;
            }
        }
        let bank = MjcfSensorBank::new(&req.sensors, &tree, req.quat_order, req.seed);
        let data = if req.touch_forces.is_some() || req.body_wrenches_world.is_some() {
            if req.batch != 1 {
                return Err(format!(
                    "touch_forces/body_wrenches_world currently require batch == 1, got {}",
                    req.batch
                ));
            }
            bank.evaluate(&MjcfSensorBankInput {
                q: req.q_batch.as_deref(),
                qd: req.qd_batch.as_deref(),
                qdd: req.qdd_batch.as_deref(),
                ctrl: req.ctrl_batch.as_deref(),
                touch_forces: req.touch_forces.as_deref(),
                body_wrenches_world: req.body_wrenches_world.as_deref(),
                sim_time: req.sim_time,
                apply_noise: req.apply_noise,
                rng_step: req.rng_step,
            })?
        } else {
            bank.evaluate_batch(
                req.batch,
                req.q_batch.as_deref(),
                req.qd_batch.as_deref(),
                req.qdd_batch.as_deref(),
                req.ctrl_batch.as_deref(),
                req.sim_time,
                req.apply_noise,
                req.rng_step,
            )?
        };
        let resp = SensorBankEvalResp {
            batch: req.batch,
            total_dim: bank.total_dim(),
            n_touch: bank.n_touch(),
            sensor_names: bank.sensor_names().to_vec(),
            data,
        };
        let json = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

// ============================================================================
// 6. Terramechanics Extensions (Wave 16)
// ============================================================================

/// Step all `n_envs` environments in parallel with distinct per-env contacts.
///
/// - Input `bodies_packed_ptr`: `[n_envs * contacts_per_env * 8]` f64 packed as
///   `[px, py, pz, vx, vy, vz, patch_radius, patch_width]`.
/// - Output `out_packed_ptr`: `[n_envs * contacts_per_env * 12]` f64 packed as
///   `[fx, fy, fz, nx, ny, nz, penetration, sinkage, normal_force, shear_stress_pa, slip_j, in_contact]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_terramech_step_batched(
    handle: *mut FgTerramechHandle,
    bodies_packed_ptr: *const f64,
    n_envs: usize,
    contacts_per_env: usize,
    dt: f64,
    update_terrain: u32,
    avalanche_iters: usize,
    out_packed_ptr: *mut f64,
) -> c_int {
    ffi_catch("fg_terramech_step_batched", || {
        if handle.is_null() {
            return Err("fg_terramech_step_batched: null handle".into());
        }
        ensure_finite_scalar(dt, "dt")?;
        if dt < 0.0 {
            return Err(format!("dt must be >= 0, got {dt}"));
        }
        let terrain = &mut (*handle).terrain;
        if n_envs != terrain.batch() {
            return Err(format!(
                "n_envs {n_envs} != terrain batch {}",
                terrain.batch()
            ));
        }
        let in_len = checked_mul_slice_len(&[n_envs, contacts_per_env, 8], "bodies_packed")?;
        let out_len = checked_mul_slice_len(&[n_envs, contacts_per_env, 12], "out_packed")?;
        let packed = checked_f64_slice(bodies_packed_ptr, in_len, "bodies_packed")?;
        let out = checked_f64_mut_slice(out_packed_ptr, out_len, "out_packed")?;

        let mut bodies_per_env = Vec::with_capacity(n_envs);
        for e in 0..n_envs {
            let mut env_bodies = Vec::with_capacity(contacts_per_env);
            for m in 0..contacts_per_env {
                let off = (e * contacts_per_env + m) * 8;
                let b = &packed[off..off + 8];
                env_bodies.push(TerramechContactBody::new(
                    Vec3::new(b[0], b[1], b[2]),
                    Vec3::new(b[3], b[4], b[5]),
                    b[6],
                    b[7],
                ));
            }
            bodies_per_env.push(env_bodies);
        }

        let res = terrain.step_contacts_batched(
            &bodies_per_env,
            dt,
            update_terrain != 0,
            avalanche_iters,
        );
        for e in 0..n_envs {
            for m in 0..contacts_per_env {
                let c = res.contact(e, m);
                let off = (e * contacts_per_env + m) * 12;
                let o = &mut out[off..off + 12];
                o[0] = c.force_w.x();
                o[1] = c.force_w.y();
                o[2] = c.force_w.z();
                o[3] = c.normal_w.x();
                o[4] = c.normal_w.y();
                o[5] = c.normal_w.z();
                o[6] = c.penetration;
                o[7] = c.sinkage;
                o[8] = c.normal_force;
                o[9] = c.shear_stress_pa;
                o[10] = c.slip_j;
                o[11] = if c.in_contact { 1.0 } else { 0.0 };
            }
        }
        Ok(())
    })
}

/// Reset rut, rim, and shear-displacement state for all envs (`mask_ptr == null`) or where `mask[e] != 0`.
#[no_mangle]
pub unsafe extern "C" fn fg_terramech_reset_envs(
    handle: *mut FgTerramechHandle,
    mask_ptr: *const u8,
    mask_len: usize,
) -> c_int {
    ffi_catch("fg_terramech_reset_envs", || {
        if handle.is_null() {
            return Err("fg_terramech_reset_envs: null handle".into());
        }
        let terrain = &mut (*handle).terrain;
        if mask_ptr.is_null() && mask_len == 0 {
            terrain.reset(None);
            return Ok(());
        }
        let raw = checked_u8_slice(mask_ptr, mask_len, "mask")?;
        if raw.len() != terrain.batch() {
            return Err(format!(
                "mask len {} != terrain batch {}",
                raw.len(),
                terrain.batch()
            ));
        }
        let flags: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
        terrain.reset(Some(&flags));
        Ok(())
    })
}

/// Copy effective (`base + rut + rim`), rut (`<= 0`), and/or rim (`>= 0`) height grids for `env_idx`.
/// Each output pointer has length `nx * ny` and may be null.
#[no_mangle]
pub unsafe extern "C" fn fg_terramech_get_heights(
    handle: *const FgTerramechHandle,
    env_idx: usize,
    out_eff_ptr: *mut f64,
    out_rut_ptr: *mut f64,
    out_rim_ptr: *mut f64,
) -> c_int {
    ffi_catch("fg_terramech_get_heights", || {
        if handle.is_null() {
            return Err("fg_terramech_get_heights: null handle".into());
        }
        let terrain = &(*handle).terrain;
        if env_idx >= terrain.batch() {
            return Err(format!(
                "env_idx {env_idx} out of range [0, {})",
                terrain.batch()
            ));
        }
        let cfg = terrain.config();
        let n_cells = checked_mul_slice_len(&[cfg.nx, cfg.ny], "terrain heights")?;
        if !out_eff_ptr.is_null() {
            let eff = terrain.effective_height(env_idx);
            checked_f64_mut_slice(out_eff_ptr, n_cells, "out_eff_ptr")?.copy_from_slice(&eff);
        }
        if !out_rut_ptr.is_null() {
            checked_f64_mut_slice(out_rut_ptr, n_cells, "out_rut_ptr")?
                .copy_from_slice(terrain.rut_grid(env_idx));
        }
        if !out_rim_ptr.is_null() {
            checked_f64_mut_slice(out_rim_ptr, n_cells, "out_rim_ptr")?
                .copy_from_slice(terrain.rim_grid(env_idx));
        }
        Ok(())
    })
}

#[derive(Deserialize)]
struct SinkageCurveJson {
    plate_width_m: f64,
    sinkage_m: Vec<f64>,
    pressure_pa: Vec<f64>,
}

#[derive(Deserialize)]
struct TerramechFitReq {
    #[serde(default)]
    sinkage_curves: Vec<SinkageCurveJson>,
    #[serde(default)]
    shear_disp_m: Option<Vec<f64>>,
    #[serde(default)]
    shear_stress_pa: Option<Vec<f64>>,
    #[serde(default)]
    normal_stress_pa: Option<Vec<f64>>,
    #[serde(default)]
    repose_deg: Option<f64>,
    #[serde(default)]
    drawbar_active_ratio: Option<f64>,
    #[serde(default)]
    base_cfg: Option<TerramechMaterialCfg>,
    #[serde(default)]
    base_preset: Option<String>,
}

/// Calibrate a [`TerramechMaterialCfg`] from MPM / experimental pressure-sinkage and shear curves.
#[no_mangle]
pub unsafe extern "C" fn fg_terramech_fit_from_mpm_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_terramech_fit_from_mpm_json", || {
        let req: TerramechFitReq = serde_json::from_str(req_cstr(req_json, "req_json")?)
            .map_err(|e| format!("invalid TerramechFitReq JSON: {e}"))?;
        let base_cfg = match (req.base_cfg, req.base_preset.as_deref()) {
            (Some(c), _) => c,
            (None, Some(name)) => terramech_preset(name)
                .ok_or_else(|| format!("unknown base_preset '{name}'"))?,
            (None, None) => TerramechMaterialCfg::default(),
        };
        if !base_cfg.is_finite_and_valid() {
            return Err("base_cfg contains non-finite or invalid parameters".into());
        }
        let mut sink_refs: Vec<(f64, &[f64], &[f64])> =
            Vec::with_capacity(req.sinkage_curves.len());
        for c in &req.sinkage_curves {
            ensure_finite_scalar(c.plate_width_m, "plate_width_m")?;
            ensure_slice_finite(&c.sinkage_m, "sinkage_m")?;
            ensure_slice_finite(&c.pressure_pa, "pressure_pa")?;
            sink_refs.push((c.plate_width_m, &c.sinkage_m, &c.pressure_pa));
        }
        if let Some(ref s) = req.shear_disp_m {
            ensure_slice_finite(s, "shear_disp_m")?;
        }
        if let Some(ref s) = req.shear_stress_pa {
            ensure_slice_finite(s, "shear_stress_pa")?;
        }
        if let Some(ref s) = req.normal_stress_pa {
            ensure_slice_finite(s, "normal_stress_pa")?;
        }
        let fit_in = TerramechFitInput {
            sinkage_curves: &sink_refs,
            shear_disp_m: req.shear_disp_m.as_deref(),
            shear_stress_pa: req.shear_stress_pa.as_deref(),
            normal_stress_pa: req.normal_stress_pa.as_deref(),
            repose_deg: req.repose_deg,
            drawbar_active_ratio: req.drawbar_active_ratio,
        };
        let fitted = fit_terramech_from_mpm_curves(&fit_in, &base_cfg)?;
        let json = serde_json::to_string(&fitted).map_err(|e| e.to_string())?;
        cstring_into_raw(json)
    })
}

// ============================================================================
// 7. VBD Tetrahedral FEM Handle (Wave 4)
// ============================================================================

/// Opaque handle owning a CPU FP64 [`VbdTetSolverRs`].
pub struct FgVbdHandle {
    solver: VbdTetSolverRs,
}

/// Create a conformal 5-tet box [`VbdTetSolverRs`] handle.
#[no_mangle]
pub unsafe extern "C" fn fg_vbd_create_box(
    nx: usize,
    ny: usize,
    nz: usize,
    size3_ptr: *const f64,
    origin3_ptr: *const f64,
    cfg_json: *const c_char,
) -> *mut FgVbdHandle {
    ffi_catch_ptr("fg_vbd_create_box", || {
        let size = checked_f64_slice(size3_ptr, 3, "size3")?;
        if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
            return Err(format!("box size must be strictly positive, got {size:?}"));
        }
        let origin = if origin3_ptr.is_null() {
            Vec3::ZERO
        } else {
            let o = checked_f64_slice(origin3_ptr, 3, "origin3")?;
            Vec3::new(o[0], o[1], o[2])
        };
        let cfg: VbdTetConfig = match opt_cstr(cfg_json)? {
            Some(s) if !s.trim().is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("invalid VbdTetConfig JSON: {e}"))?
            }
            _ => VbdTetConfig::default(),
        };
        let mesh = VbdTetMesh::make_tet_box(
            nx,
            ny,
            nz,
            [size[0], size[1], size[2]],
            origin,
            cfg.density,
        )?;
        let solver = VbdTetSolverRs::new(mesh, cfg)?;
        Ok(Box::into_raw(Box::new(FgVbdHandle { solver })))
    })
}

/// Step a [`FgVbdHandle`] (`dt <= 0` uses `config.dt`, `substeps == 0` uses `config.substeps`).
/// `ext_forces_ptr` (nullable) has length `n_verts * 3`.
#[no_mangle]
pub unsafe extern "C" fn fg_vbd_step(
    handle: *mut FgVbdHandle,
    dt: f64,
    substeps: usize,
    ext_forces_ptr: *const f64,
) -> c_int {
    ffi_catch("fg_vbd_step", || {
        if handle.is_null() {
            return Err("fg_vbd_step: null handle".into());
        }
        ensure_finite_scalar(dt, "dt")?;
        if dt < 0.0 {
            return Err(format!("dt must be >= 0, got {dt}"));
        }
        let solver = &mut (*handle).solver;
        let ext_forces: Option<Vec<Vec3>> = if ext_forces_ptr.is_null() {
            None
        } else {
            let nv = solver.mesh.num_verts();
            let len = checked_mul_slice_len(&[nv, 3], "ext_forces")?;
            let flat = checked_f64_slice(ext_forces_ptr, len, "ext_forces")?;
            Some(
                (0..nv)
                    .map(|i| Vec3::new(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]))
                    .collect(),
            )
        };
        let dt_opt = if dt > 0.0 { Some(dt) } else { None };
        let sub_opt = if substeps > 0 { Some(substeps) } else { None };
        solver.step(dt_opt, ext_forces.as_deref(), sub_opt)
    })
}

/// Copy packed vertex positions `[n_verts * 3]` from a [`FgVbdHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_vbd_get_positions(
    handle: *const FgVbdHandle,
    out_xyz_ptr: *mut f64,
    n_verts: usize,
) -> c_int {
    ffi_catch("fg_vbd_get_positions", || {
        if handle.is_null() {
            return Err("fg_vbd_get_positions: null handle".into());
        }
        let solver = &(*handle).solver;
        let nv = solver.mesh.num_verts();
        if n_verts != nv {
            return Err(format!("n_verts {n_verts} != mesh vertex count {nv}"));
        }
        let len = checked_mul_slice_len(&[nv, 3], "out_xyz")?;
        let out = checked_f64_mut_slice(out_xyz_ptr, len, "out_xyz")?;
        for (i, p) in solver.x.iter().enumerate() {
            out[3 * i] = p.x();
            out[3 * i + 1] = p.y();
            out[3 * i + 2] = p.z();
        }
        Ok(())
    })
}

/// Write `[min_z, min_det_f]` diagnostics from a [`FgVbdHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_vbd_metrics(
    handle: *const FgVbdHandle,
    out_min_z_min_det_f: *mut f64,
) -> c_int {
    ffi_catch("fg_vbd_metrics", || {
        if handle.is_null() {
            return Err("fg_vbd_metrics: null handle".into());
        }
        let out = checked_f64_mut_slice(out_min_z_min_det_f, 2, "out_min_z_min_det_f")?;
        let solver = &(*handle).solver;
        out[0] = solver.min_z();
        out[1] = solver.min_det_f();
        Ok(())
    })
}

/// Destroy a [`FgVbdHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_vbd_free(handle: *mut FgVbdHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 8. DFSPH Incompressible Fluid Handle (Wave 5)
// ============================================================================

/// Opaque handle owning a CPU FP64 [`DfsphFluidSolverRs`], particles, and buoyant rigid bodies.
pub struct FgDfsphHandle {
    solver: DfsphFluidSolverRs,
    state: DfsphParticleState,
    bodies: Vec<RigidBuoyantBody>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum DfsphBodySpec {
    Sphere {
        center: [f64; 3],
        radius: f64,
        density: f64,
        #[serde(default)]
        spacing: Option<f64>,
    },
    Box {
        center: [f64; 3],
        half_extents: [f64; 3],
        density: f64,
        #[serde(default)]
        spacing: Option<f64>,
        #[serde(default)]
        shell_layers: Option<usize>,
    },
    Raw {
        body: RigidBuoyantBody,
    },
}

#[derive(Deserialize)]
struct DfsphCreateReq {
    #[serde(default)]
    config: DfsphConfig,
    #[serde(default)]
    init_pos: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    block_x: Option<[f64; 2]>,
    #[serde(default)]
    block_y: Option<[f64; 2]>,
    #[serde(default)]
    block_z: Option<[f64; 2]>,
    #[serde(default)]
    bodies: Vec<DfsphBodySpec>,
}

/// Create a [`FgDfsphHandle`] from JSON specifying `config`, `init_pos` or `block_{x,y,z}`,
/// and optional coupled buoyant rigid `bodies`.
#[no_mangle]
pub unsafe extern "C" fn fg_dfsph_create_json(spec_json: *const c_char) -> *mut FgDfsphHandle {
    ffi_catch_ptr("fg_dfsph_create_json", || {
        let req: DfsphCreateReq = serde_json::from_str(req_cstr(spec_json, "spec_json")?)
            .map_err(|e| format!("invalid DfsphCreateReq JSON: {e}"))?;
        let state = if let Some(pts_raw) = req.init_pos {
            let mut pts = Vec::with_capacity(pts_raw.len());
            for p in pts_raw {
                ensure_arr3_finite(p, "init_pos")?;
                pts.push(Vec3::new(p[0], p[1], p[2]));
            }
            DfsphParticleState::new(pts, req.config.rest_density)
        } else if let (Some(bx), Some(by), Some(bz)) = (req.block_x, req.block_y, req.block_z) {
            ensure_arr2_finite(bx, "block_x")?;
            ensure_arr2_finite(by, "block_y")?;
            ensure_arr2_finite(bz, "block_z")?;
            if bx[1] <= bx[0] || by[1] <= by[0] || bz[1] <= bz[0] {
                return Err(format!(
                    "invalid fluid block bounds x={bx:?}, y={by:?}, z={bz:?}"
                ));
            }
            DfsphParticleState::make_fluid_block(
                bx,
                by,
                bz,
                req.config.spacing,
                req.config.rest_density,
            )?
        } else {
            return Err("DfsphCreateReq requires init_pos or block_x/block_y/block_z".into());
        };

        let def_spacing = req.config.spacing;
        let solver = DfsphFluidSolverRs::new(req.config)?;
        let mut bodies = Vec::with_capacity(req.bodies.len());
        for spec in req.bodies {
            match spec {
                DfsphBodySpec::Sphere {
                    center,
                    radius,
                    density,
                    spacing,
                } => {
                    ensure_arr3_finite(center, "body.center")?;
                    ensure_finite_scalar(radius, "body.radius")?;
                    ensure_finite_scalar(density, "body.density")?;
                    let sp = spacing.unwrap_or(def_spacing);
                    ensure_finite_scalar(sp, "body.spacing")?;
                    bodies.push(RigidBuoyantBody::sphere(
                        Vec3::new(center[0], center[1], center[2]),
                        radius,
                        density,
                        sp,
                    ));
                }
                DfsphBodySpec::Box {
                    center,
                    half_extents,
                    density,
                    spacing,
                    shell_layers,
                } => {
                    ensure_arr3_finite(center, "body.center")?;
                    ensure_arr3_finite(half_extents, "body.half_extents")?;
                    ensure_finite_scalar(density, "body.density")?;
                    let sp = spacing.unwrap_or(def_spacing);
                    ensure_finite_scalar(sp, "body.spacing")?;
                    bodies.push(RigidBuoyantBody::box_body(
                        Vec3::new(center[0], center[1], center[2]),
                        half_extents,
                        density,
                        sp,
                        shell_layers,
                    ));
                }
                DfsphBodySpec::Raw { body } => bodies.push(body),
            }
        }
        Ok(Box::into_raw(Box::new(FgDfsphHandle {
            solver,
            state,
            bodies,
        })))
    })
}

/// Step a [`FgDfsphHandle`] (`dt <= 0` uses `config.dt`, `substeps == 0` uses `config.substeps`).
#[no_mangle]
pub unsafe extern "C" fn fg_dfsph_step(
    handle: *mut FgDfsphHandle,
    dt: f64,
    substeps: usize,
    integrate_bodies: u32,
) -> c_int {
    ffi_catch("fg_dfsph_step", || {
        if handle.is_null() {
            return Err("fg_dfsph_step: null handle".into());
        }
        ensure_finite_scalar(dt, "dt")?;
        if dt < 0.0 {
            return Err(format!("dt must be >= 0, got {dt}"));
        }
        let dt_opt = if dt > 0.0 { Some(dt) } else { None };
        let sub_opt = if substeps > 0 { Some(substeps) } else { None };
        let h = &mut *handle;
        h.solver.step(
            &mut h.state,
            &mut h.bodies,
            dt_opt,
            sub_opt,
            integrate_bodies != 0,
        )
    })
}

/// Copy packed particle positions `[n_particles * 3]` from a [`FgDfsphHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_dfsph_get_positions(
    handle: *const FgDfsphHandle,
    out_xyz_ptr: *mut f64,
    n_particles: usize,
) -> c_int {
    ffi_catch("fg_dfsph_get_positions", || {
        if handle.is_null() {
            return Err("fg_dfsph_get_positions: null handle".into());
        }
        let st = &(*handle).state;
        if n_particles != st.len() {
            return Err(format!(
                "n_particles {n_particles} != fluid count {}",
                st.len()
            ));
        }
        let len = checked_mul_slice_len(&[n_particles, 3], "out_xyz")?;
        let out = checked_f64_mut_slice(out_xyz_ptr, len, "out_xyz")?;
        for (i, p) in st.pos.iter().enumerate() {
            out[3 * i] = p.x();
            out[3 * i + 1] = p.y();
            out[3 * i + 2] = p.z();
        }
        Ok(())
    })
}

/// Return the number of fluid particles in a [`FgDfsphHandle`] (`0` if handle is null).
#[no_mangle]
pub unsafe extern "C" fn fg_dfsph_count(handle: *const FgDfsphHandle) -> usize {
    if handle.is_null() {
        0
    } else {
        (*handle).state.len()
    }
}

/// Destroy a [`FgDfsphHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_dfsph_free(handle: *mut FgDfsphHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 9. Cosserat Elastic Rod Handle (Wave 11)
// ============================================================================

/// Opaque handle owning a CPU FP64 [`CosseratRodSolverRs`] and its [`CosseratRodState`].
pub struct FgCosseratHandle {
    solver: CosseratRodSolverRs,
    state: CosseratRodState,
}

/// Create a straight Cosserat elastic rod handle (`pin_root != 0` clamps node 0 and element 0).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_cosserat_create_straight(
    n_nodes: usize,
    length: f64,
    axis3_ptr: *const f64,
    origin3_ptr: *const f64,
    twist_rad: f64,
    pin_root: u32,
    cfg_json: *const c_char,
) -> *mut FgCosseratHandle {
    ffi_catch_ptr("fg_cosserat_create_straight", || {
        ensure_finite_scalar(length, "length")?;
        ensure_finite_scalar(twist_rad, "twist_rad")?;
        let axis = if axis3_ptr.is_null() {
            Vec3::EX
        } else {
            let a = checked_f64_slice(axis3_ptr, 3, "axis3")?;
            Vec3::new(a[0], a[1], a[2])
        };
        let origin = if origin3_ptr.is_null() {
            Vec3::ZERO
        } else {
            let o = checked_f64_slice(origin3_ptr, 3, "origin3")?;
            Vec3::new(o[0], o[1], o[2])
        };
        let cfg: CosseratRodConfig = match opt_cstr(cfg_json)? {
            Some(s) if !s.trim().is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("invalid CosseratRodConfig JSON: {e}"))?
            }
            _ => CosseratRodConfig::default(),
        };
        let (pos, quat, rlen) = make_straight_rod(n_nodes, length, axis, origin, twist_rad)?;
        let solver = CosseratRodSolverRs::new(pos, Some(quat), Some(rlen), cfg)?;
        let mut state = solver.initial_state();
        if pin_root != 0 {
            let mut nm = vec![false; solver.n_nodes];
            nm[0] = true;
            let mut em = vec![false; solver.n_elems];
            em[0] = true;
            state.set_pins(Some(&nm), None, Some(&em), None)?;
        }
        Ok(Box::into_raw(Box::new(FgCosseratHandle { solver, state })))
    })
}

/// Step a [`FgCosseratHandle`] (`dt <= 0` uses `config.dt`, `substeps == 0` uses `config.substeps`).
/// `ext_forces_ptr` (nullable): `[n_nodes * 3]`. `ext_torques_ptr` (nullable): `[n_elems * 3]`.
#[no_mangle]
pub unsafe extern "C" fn fg_cosserat_step(
    handle: *mut FgCosseratHandle,
    dt: f64,
    substeps: usize,
    ext_forces_ptr: *const f64,
    ext_torques_ptr: *const f64,
) -> c_int {
    ffi_catch("fg_cosserat_step", || {
        if handle.is_null() {
            return Err("fg_cosserat_step: null handle".into());
        }
        ensure_finite_scalar(dt, "dt")?;
        if dt < 0.0 {
            return Err(format!("dt must be >= 0, got {dt}"));
        }
        let h = &mut *handle;
        let ext_f: Option<Vec<Vec3>> = if ext_forces_ptr.is_null() {
            None
        } else {
            let len = checked_mul_slice_len(&[h.solver.n_nodes, 3], "ext_forces")?;
            let flat = checked_f64_slice(ext_forces_ptr, len, "ext_forces")?;
            Some(
                (0..h.solver.n_nodes)
                    .map(|i| Vec3::new(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]))
                    .collect(),
            )
        };
        let ext_t: Option<Vec<Vec3>> = if ext_torques_ptr.is_null() {
            None
        } else {
            let len = checked_mul_slice_len(&[h.solver.n_elems, 3], "ext_torques")?;
            let flat = checked_f64_slice(ext_torques_ptr, len, "ext_torques")?;
            Some(
                (0..h.solver.n_elems)
                    .map(|i| Vec3::new(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]))
                    .collect(),
            )
        };
        let dt_opt = if dt > 0.0 { Some(dt) } else { None };
        let sub_opt = if substeps > 0 { Some(substeps) } else { None };
        h.solver.step(
            &mut h.state,
            dt_opt,
            ext_f.as_deref(),
            ext_t.as_deref(),
            sub_opt,
        )
    })
}

/// Copy node positions (`pos_out_ptr [n_nodes * 3]`, nullable) and/or element material frame
/// quaternions `[x, y, z, w]` (`quat_out_ptr [n_elems * 4]`, nullable) from a [`FgCosseratHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_cosserat_get_state(
    handle: *const FgCosseratHandle,
    pos_out_ptr: *mut f64,
    n_nodes: usize,
    quat_out_ptr: *mut f64,
    n_elems: usize,
) -> c_int {
    ffi_catch("fg_cosserat_get_state", || {
        if handle.is_null() {
            return Err("fg_cosserat_get_state: null handle".into());
        }
        let h = &*handle;
        if !pos_out_ptr.is_null() {
            if n_nodes != h.solver.n_nodes {
                return Err(format!(
                    "n_nodes {n_nodes} != rod node count {}",
                    h.solver.n_nodes
                ));
            }
            let len = checked_mul_slice_len(&[n_nodes, 3], "pos_out")?;
            let dst = checked_f64_mut_slice(pos_out_ptr, len, "pos_out")?;
            for (i, p) in h.state.x.iter().enumerate() {
                dst[3 * i] = p.x();
                dst[3 * i + 1] = p.y();
                dst[3 * i + 2] = p.z();
            }
        }
        if !quat_out_ptr.is_null() {
            if n_elems != h.solver.n_elems {
                return Err(format!(
                    "n_elems {n_elems} != rod element count {}",
                    h.solver.n_elems
                ));
            }
            let len = checked_mul_slice_len(&[n_elems, 4], "quat_out")?;
            let dst = checked_f64_mut_slice(quat_out_ptr, len, "quat_out")?;
            for (i, q) in h.state.u.iter().enumerate() {
                dst[4 * i] = q.0[0];
                dst[4 * i + 1] = q.0[1];
                dst[4 * i + 2] = q.0[2];
                dst[4 * i + 3] = q.0[3];
            }
        }
        Ok(())
    })
}

/// Destroy a [`FgCosseratHandle`].
#[no_mangle]
pub unsafe extern "C" fn fg_cosserat_free(handle: *mut FgCosseratHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fg_last_error, fg_string_free};
    use fg_solver::build_go2_tree_rs;
    use fg_solver::control::{DiffIkResult, IkCommandType, IkMethod, OscOutput};
    use serde_json::json;

    unsafe fn take_cstring(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null(), "unexpected null CString: {}", last_err());
        let s = CStr::from_ptr(ptr).to_str().unwrap().to_string();
        fg_string_free(ptr);
        s
    }

    unsafe fn last_err() -> String {
        let p = fg_last_error();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    #[test]
    fn test_grid_hf_abi_all_kinds_and_normals_vs_fd() {
        unsafe {
            // Stairs
            let stairs_json = CString::new(
                json!({
                    "kind": "stairs",
                    "nx": 61,
                    "ny": 5,
                    "x_range": [0.0, 3.0],
                    "y_range": [-0.5, 0.5],
                    "step_width": 0.5,
                    "step_height": 0.08,
                    "flat_start_x": 1.0,
                    "ascending": true,
                    "mat_id": 0
                })
                .to_string(),
            )
            .unwrap();
            let h_stairs = fg_grid_hf_create_json(stairs_json.as_ptr());
            assert!(!h_stairs.is_null(), "{}", last_err());
            let xy = [0.4, 0.0, 1.6, 0.0, 2.2, 0.0];
            let mut hn = [0.0; 12];
            let mut pn = [0.0; 12];
            assert_eq!(
                fg_grid_hf_sample_batch(h_stairs, xy.as_ptr(), 3, pn.as_mut_ptr(), hn.as_mut_ptr()),
                0
            );
            assert!(hn[0].abs() < 1e-12);
            assert!((hn[4] - 0.08).abs() < 1e-12);
            assert!((hn[8] - 0.16).abs() < 1e-12);
            assert!((pn[4] + 0.08 * hn[7]).abs() < 1e-12);
            fg_grid_hf_free(h_stairs);

            // Perlin bicubic normal vs central FD
            let perlin_json = CString::new(
                json!({
                    "kind": "perlin",
                    "nx": 21,
                    "ny": 21,
                    "x_range": [-2.0, 2.0],
                    "y_range": [-2.0, 2.0],
                    "amplitude": 0.08,
                    "octaves": 3,
                    "freq": 0.7,
                    "seed": 17,
                    "interp": "bicubic",
                    "mat_id": 1
                })
                .to_string(),
            )
            .unwrap();
            let h_perlin = fg_grid_hf_create_json(perlin_json.as_ptr());
            assert!(!h_perlin.is_null(), "{}", last_err());
            let eps = 1e-6;
            let px = 0.23;
            let py = -0.41;
            let probe = [px, py, px + eps, py, px - eps, py, px, py + eps, px, py - eps];
            let mut out = [0.0; 20];
            assert_eq!(
                fg_grid_hf_sample_batch(h_perlin, probe.as_ptr(), 5, ptr::null_mut(), out.as_mut_ptr()),
                0
            );
            let hx = (out[4] - out[8]) / (2.0 * eps);
            let hy = (out[12] - out[16]) / (2.0 * eps);
            let n_fd = Vec3::new(-hx, -hy, 1.0).normalized();
            let n_ana = Vec3::new(out[1], out[2], out[3]);
            assert!((n_ana - n_fd).norm() < 1e-6, "n_ana={n_ana:?}, n_fd={n_fd:?}");
            fg_grid_hf_free(h_perlin);

            // Stepping stones, grid, and mjcf_hfield
            let stones_json = CString::new(
                json!({
                    "kind": "stepping_stones",
                    "nx": 16,
                    "ny": 16,
                    "x_range": [-1.0, 1.0],
                    "y_range": [-1.0, 1.0],
                    "stone_size": 0.3,
                    "gap_width": 0.15,
                    "pit_depth": 0.2,
                    "height_jitter": 0.03,
                    "seed": 5
                })
                .to_string(),
            )
            .unwrap();
            let h_stones = fg_grid_hf_create_json(stones_json.as_ptr());
            assert!(!h_stones.is_null(), "{}", last_err());
            fg_grid_hf_free(h_stones);

            let grid_json = CString::new(
                json!({
                    "kind": "grid",
                    "heights": [0.0, 0.1, 0.2, 0.3],
                    "nx": 2,
                    "ny": 2,
                    "x_range": [0.0, 1.0],
                    "y_range": [0.0, 1.0],
                    "z_offset": 0.05,
                    "interp": "bilinear"
                })
                .to_string(),
            )
            .unwrap();
            let h_grid = fg_grid_hf_create_json(grid_json.as_ptr());
            assert!(!h_grid.is_null(), "{}", last_err());
            let mut hg = [0.0; 4];
            assert_eq!(
                fg_grid_hf_sample_batch(h_grid, [0.0, 0.0].as_ptr(), 1, ptr::null_mut(), hg.as_mut_ptr()),
                0
            );
            assert!((hg[0] - 0.05).abs() < 1e-12);
            fg_grid_hf_free(h_grid);

            let mjcf_json = CString::new(
                json!({
                    "kind": "mjcf_hfield",
                    "heights_norm": [1.0, 1.0, 0.0, 0.0],
                    "nrow": 2,
                    "ncol": 2,
                    "size": [1.0, 1.0, 0.5, 0.1],
                    "pos": [0.0, 0.0, 0.2],
                    "flip_rows": true
                })
                .to_string(),
            )
            .unwrap();
            let h_mjcf = fg_grid_hf_create_json(mjcf_json.as_ptr());
            assert!(!h_mjcf.is_null(), "{}", last_err());
            let mut hm = [0.0; 8];
            assert_eq!(
                fg_grid_hf_sample_batch(
                    h_mjcf,
                    [0.0, 1.0, 0.0, -1.0].as_ptr(),
                    2,
                    ptr::null_mut(),
                    hm.as_mut_ptr(),
                ),
                0
            );
            assert!((hm[0] - 0.7).abs() < 1e-12);
            assert!((hm[4] - 0.2).abs() < 1e-12);
            fg_grid_hf_free(h_mjcf);
        }
    }

    #[test]
    fn test_muscle_step_batch_abi_and_gear_parity() {
        unsafe {
            let mut cfg = MuscleActuatorCfg::default();
            cfg.gear = 2.5;
            cfg.scale = 300.0;
            let cfg_c = CString::new(serde_json::to_string(&cfg).unwrap()).unwrap();
            let length = [0.0, 0.5];
            let velocity = [0.0, -0.2];
            let ctrl = [1.0, 0.4];
            let mut act = [0.1, 0.6];
            let mut out_force = [0.0; 2];
            let dt = 0.01;

            let mut ref_model = MuscleActuatorModel::uniform(cfg.clone(), 2, 1).unwrap();
            ref_model.act_mut().copy_from_slice(&act);
            let ref_out = ref_model
                .step_batch_full(&length, &velocity, &ctrl, dt)
                .unwrap();

            assert_eq!(
                fg_muscle_step_batch(
                    cfg_c.as_ptr(),
                    2,
                    dt,
                    length.as_ptr(),
                    velocity.as_ptr(),
                    ctrl.as_ptr(),
                    act.as_mut_ptr(),
                    out_force.as_mut_ptr(),
                ),
                0,
                "{}",
                last_err()
            );
            for i in 0..2 {
                assert!((act[i] - ref_out[i].act).abs() < 1e-15);
                assert!((out_force[i] - ref_out[i].force).abs() < 1e-13);
                assert!((out_force[i] * cfg.gear - ref_out[i].tau_out).abs() < 1e-12);
            }

            // Heterogeneous array config
            let mut cfg2 = cfg.clone();
            cfg2.scale = 100.0;
            let arr_c = CString::new(serde_json::to_string(&vec![cfg, cfg2]).unwrap()).unwrap();
            let mut act2 = [0.0, 0.0];
            let mut f2 = [0.0; 2];
            assert_eq!(
                fg_muscle_step_batch(
                    arr_c.as_ptr(),
                    2,
                    dt,
                    length.as_ptr(),
                    velocity.as_ptr(),
                    ctrl.as_ptr(),
                    act2.as_mut_ptr(),
                    f2.as_mut_ptr(),
                ),
                0
            );
            assert!(f2[0] < 0.0 && f2[1] < 0.0);
        }
    }

    #[test]
    fn test_mpm_eval_stress_batch_all_materials_and_nullables() {
        unsafe {
            let f_eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            // 1. Drucker-Prager: F=I -> zero stress; tensile F=1.2*I -> apex return vc_new > 0, zero stress
            let dp_cfg = CString::new(
                json!({
                    "kind": "drucker_prager",
                    "youngs_modulus": 2.5e5,
                    "poisson_ratio": 0.30,
                    "friction_angle_deg": 34.0,
                    "cohesion_pa": 0.0
                })
                .to_string(),
            )
            .unwrap();
            let f_tens = [1.2, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.2];
            let f_pair = [f_eye, f_tens].concat();
            let mut vc = [0.0, 0.0];
            let mut tau9 = [0.0; 18];
            let mut cauchy9 = [0.0; 18];
            let mut f_new9 = [0.0; 18];
            assert_eq!(
                fg_mpm_eval_stress_batch(
                    dp_cfg.as_ptr(),
                    2,
                    f_pair.as_ptr(),
                    ptr::null(),
                    vc.as_mut_ptr(),
                    tau9.as_mut_ptr(),
                    cauchy9.as_mut_ptr(),
                    f_new9.as_mut_ptr(),
                ),
                0,
                "{}",
                last_err()
            );
            for k in 0..18 {
                assert!(tau9[k].abs() < 1e-9);
                assert!(cauchy9[k].abs() < 1e-9);
            }
            assert!(vc[1] > 0.0);

            // 2. Fluid under compression yields negative diagonal Cauchy stress (positive pressure)
            let fl_cfg = CString::new(
                json!({
                    "kind": "fluid",
                    "fluid_bulk": 20000.0,
                    "fluid_gamma": 7.0,
                    "fluid_visc": 0.05
                })
                .to_string(),
            )
            .unwrap();
            let f_comp = [0.95, 0.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.95];
            let mut c_out = [0.0; 9];
            assert_eq!(
                fg_mpm_eval_stress_batch(
                    fl_cfg.as_ptr(),
                    1,
                    f_comp.as_ptr(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    c_out.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                0
            );
            assert!(c_out[0] < -1000.0 && c_out[4] < -1000.0 && c_out[8] < -1000.0);

            // 3. Snow, VonMises (PascalCase), and Corotated at identity F=I yield zero stress
            for kind_name in ["snow", "VonMises", "corotated"] {
                let cfg_c = CString::new(json!({ "kind": kind_name }).to_string()).unwrap();
                let mut t9 = [1.0; 9];
                assert_eq!(
                    fg_mpm_eval_stress_batch(
                        cfg_c.as_ptr(),
                        1,
                        f_eye.as_ptr(),
                        ptr::null(),
                        ptr::null_mut(),
                        t9.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ),
                    0,
                    "kind={kind_name}: {}",
                    last_err()
                );
                assert!(t9.iter().all(|&v| v.abs() < 1e-9));
            }
        }
    }

    #[test]
    fn test_control_abi_rnea_jac_diff_ik_osc() {
        unsafe {
            let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
            let nv = go2.n_v;
            let tree_c = CString::new(serde_json::to_string(&go2).unwrap()).unwrap();
            let q = go2.q_default.clone();
            let qd: Vec<f64> = (0..nv).map(|i| 0.15 * ((i as f64) * 0.9).sin()).collect();
            let qdd: Vec<f64> = (0..nv).map(|i| -0.25 * ((i as f64) * 1.2).cos()).collect();

            // RNEA + CRBA identity: tau == M(q) qdd + C(q, qd)
            let req_full = CString::new(
                json!({ "q": q, "qd": qd, "qdd": qdd, "mass_scale": 1.0, "include_mass_matrix": true })
                    .to_string(),
            )
            .unwrap();
            let req_bias = CString::new(
                json!({ "q": q, "qd": qd, "mass_scale": 1.0 }).to_string(),
            )
            .unwrap();
            let full_val: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_control_rnea_json(
                    tree_c.as_ptr(),
                    req_full.as_ptr(),
                )))
                .unwrap();
            let bias_val: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_control_rnea_json(
                    tree_c.as_ptr(),
                    req_bias.as_ptr(),
                )))
                .unwrap();
            let tau: Vec<f64> = serde_json::from_value(full_val["tau"].clone()).unwrap();
            let c_bias: Vec<f64> = serde_json::from_value(bias_val["tau"].clone()).unwrap();
            let m_mat: Vec<f64> = serde_json::from_value(full_val["mass_matrix"].clone()).unwrap();
            for r in 0..nv {
                let mut mqdd = 0.0;
                for c in 0..nv {
                    mqdd += m_mat[r * nv + c] * qdd[c];
                }
                assert!((tau[r] - (mqdd + c_bias[r])).abs() < 1e-11);
            }

            // Body Jacobian parity
            let off = [0.0, 0.0, -0.213];
            let jac_req = CString::new(
                json!({ "q": q, "body_idx": 3, "local_offset": off, "is_graph_body": false })
                    .to_string(),
            )
            .unwrap();
            let jac_val: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_control_body_jacobian_json(
                    tree_c.as_ptr(),
                    jac_req.as_ptr(),
                )))
                .unwrap();
            let p_foot: [f64; 3] = serde_json::from_value(jac_val["pos"].clone()).unwrap();
            let q_foot: [f64; 4] = serde_json::from_value(jac_val["quat_xyzw"].clone()).unwrap();
            let jac: Vec<f64> = serde_json::from_value(jac_val["jacobian"].clone()).unwrap();
            assert_eq!(jac.len(), 6 * nv);

            // Diff-IK batch step moves closer to target
            let tgt1 = [p_foot[0] + 0.03, p_foot[1], p_foot[2] + 0.02];
            let tgt2 = [p_foot[0] - 0.02, p_foot[1] + 0.01, p_foot[2] - 0.01];
            let ik_cfg = DiffIkConfig {
                command_type: IkCommandType::Position,
                ik_method: IkMethod::Dls,
                lambda_val: 0.05,
                local_offset: off,
                ..Default::default()
            };
            let ik_req = CString::new(
                json!({
                    "q_batch": ([q.as_slice(), q.as_slice()].concat()),
                    "body_idx": 3,
                    "targets": [
                        DiffIkTarget::position(tgt1),
                        DiffIkTarget::position(tgt2)
                    ],
                    "config": ik_cfg
                })
                .to_string(),
            )
            .unwrap();
            let ik_res: Vec<DiffIkResult> =
                serde_json::from_str(&take_cstring(fg_control_diff_ik_batch_json(
                    tree_c.as_ptr(),
                    ik_req.as_ptr(),
                )))
                .unwrap();
            assert_eq!(ik_res.len(), 2);
            let (p_after, _) = compute_body_fk(&go2, &ik_res[0].q_des, 3, off, false).unwrap();
            let err_after = Vec3::new(p_after[0] - tgt1[0], p_after[1] - tgt1[1], p_after[2] - tgt1[2]).norm();
            assert!(err_after < ik_res[0].pos_err_norm);

            // OSC state mode + matrix mode
            let osc_state_req = CString::new(
                json!({
                    "q": q,
                    "qd": qd,
                    "body_idx": 3,
                    "local_offset": off,
                    "target": DiffIkTarget::pose(tgt1, q_foot),
                    "config": OscConfig::default()
                })
                .to_string(),
            )
            .unwrap();
            let osc_s: OscOutput = serde_json::from_str(&take_cstring(
                fg_control_osc_torque_json(tree_c.as_ptr(), osc_state_req.as_ptr()),
            ))
            .unwrap();
            assert_eq!(osc_s.tau.len(), nv);
            assert!(osc_s.tau.iter().all(|v| v.is_finite()));

            let j_pos = jac[..3 * nv].to_vec();
            let osc_mat_req = CString::new(
                json!({
                    "m_mat": m_mat,
                    "c_bias": c_bias,
                    "j_task": j_pos,
                    "task_dim": 3,
                    "nv": nv,
                    "a_task_des": [1.0, 0.0, -0.5],
                    "config": OscConfig {
                        command_type: IkCommandType::Position,
                        ..Default::default()
                    }
                })
                .to_string(),
            )
            .unwrap();
            let osc_m: OscOutput = serde_json::from_str(&take_cstring(
                fg_control_osc_torque_json(ptr::null(), osc_mat_req.as_ptr()),
            ))
            .unwrap();
            assert_eq!(osc_m.task_dim, 3);
            assert_eq!(osc_m.tau.len(), nv);
            assert!(osc_m.tau.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn test_sensors_abi_imu_ft_and_bank() {
        unsafe {
            // IMU static level reading -> [0, 0, +9.81]
            let imu_req = CString::new(
                json!({
                    "inputs": [ImuInput::default(), ImuInput::default()],
                    "dt": 0.005,
                    "add_noise": false
                })
                .to_string(),
            )
            .unwrap();
            let imu_val: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_imu_eval_batch_json(imu_req.as_ptr())))
                    .unwrap();
            let acc0: [f64; 3] =
                serde_json::from_value(imu_val["readings"][0]["lin_acc"].clone()).unwrap();
            assert!(acc0[0].abs() < 1e-12 && acc0[1].abs() < 1e-12);
            assert!((acc0[2] - 9.81).abs() < 1e-12);

            // Force/Torque gravity comp + tare
            let ft_cfg = ForceTorqueSensorCfg {
                sensor_mass: 2.0,
                com_local: [0.0, 0.0, -0.1],
                offset_pos: [1.0, 0.0, 0.0],
                ..Default::default()
            };
            let ft_req1 = CString::new(
                json!({
                    "cfg": ft_cfg,
                    "wrenches": [[0.0, 0.0, 10.0, 0.0, -10.0, 0.0]],
                    "body_quats_xyzw": [[0.0, 0.0, 0.0, 1.0]],
                    "dt": 0.005,
                    "frame": "Body",
                    "tare": false
                })
                .to_string(),
            )
            .unwrap();
            let ft1: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_ft_eval_batch_json(ft_req1.as_ptr())))
                    .unwrap();
            let fz = ft1["readings"][0]["force"][2].as_f64().unwrap();
            assert!((fz - 29.62).abs() < 1e-12);

            let ft_req2 = CString::new(
                json!({
                    "cfg": ft_cfg,
                    "states": ft1["states"],
                    "wrenches": [[0.0, 0.0, 10.0, 0.0, -10.0, 0.0]],
                    "body_quats_xyzw": [[0.0, 0.0, 0.0, 1.0]],
                    "dt": 0.005,
                    "frame": "Body",
                    "tare": true
                })
                .to_string(),
            )
            .unwrap();
            let ft2: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_ft_eval_batch_json(ft_req2.as_ptr())))
                    .unwrap();
            let w2: [f64; 6] =
                serde_json::from_value(ft2["readings"][0]["wrench"].clone()).unwrap();
            assert!(w2.iter().all(|&v| v.abs() < 1e-12));

            // MjcfSensorBank on Go2 (batch = 2)
            let go2 = build_go2_tree_rs(25.0, 0.5, 0.8);
            let tree_c = CString::new(serde_json::to_string(&go2).unwrap()).unwrap();
            let mut s_acc = SensorSpecRs::new("imu_acc", "accelerometer", 3);
            s_acc.target_kind = "body".into();
            s_acc.body_idx = 0;
            let s_clk = SensorSpecRs::new("sim_clk", "clock", 1);
            let bank_req = CString::new(
                json!({
                    "sensors": [s_acc, s_clk],
                    "quat_order": "Wxyz",
                    "batch": 2,
                    "q_batch": ([go2.q_default.as_slice(), go2.q_default.as_slice()].concat()),
                    "sim_time": 0.75
                })
                .to_string(),
            )
            .unwrap();
            let bank_val: serde_json::Value =
                serde_json::from_str(&take_cstring(fg_sensor_bank_eval_json(
                    tree_c.as_ptr(),
                    bank_req.as_ptr(),
                )))
                .unwrap();
            assert_eq!(bank_val["total_dim"].as_u64().unwrap(), 4);
            let data: Vec<f64> = serde_json::from_value(bank_val["data"].clone()).unwrap();
            assert_eq!(data.len(), 8);
            assert!((data[2] - 9.81).abs() < 1e-12 && (data[3] - 0.75).abs() < 1e-12);
            assert!((data[6] - 9.81).abs() < 1e-12 && (data[7] - 0.75).abs() < 1e-12);
        }
    }

    #[test]
    fn test_terramech_extensions_batched_reset_heights_fit() {
        unsafe {
            let mut cfg = DeformableTerrainConfig::default();
            cfg.nx = 21;
            cfg.ny = 21;
            cfg.batch = 2;
            let cfg_c = CString::new(serde_json::to_string(&cfg).unwrap()).unwrap();
            let h = fg_terramech_create(cfg_c.as_ptr(), ptr::null(), 0);
            assert!(!h.is_null(), "{}", last_err());

            // Env 0 penetrates ground (pz=0.01, r=0.05 -> dz=0.04); Env 1 hovers above ground (pz=0.5)
            let bodies = [
                0.0, 0.0, 0.01, 0.1, 0.0, -0.05, 0.05, 0.05,
                0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 0.05, 0.05,
            ];
            let mut out = [0.0; 24];
            assert_eq!(
                fg_terramech_step_batched(
                    h,
                    bodies.as_ptr(),
                    2,
                    1,
                    0.01,
                    1,
                    2,
                    out.as_mut_ptr(),
                ),
                0,
                "{}",
                last_err()
            );
            assert!(out[2] > 0.0 && out[11] == 1.0); // Env 0 in contact with upward force
            assert!(out[14] == 0.0 && out[23] == 0.0); // Env 1 airborne

            let n_cells = cfg.nx * cfg.ny;
            let mut eff0 = vec![0.0; n_cells];
            let mut rut0 = vec![0.0; n_cells];
            let mut rim0 = vec![0.0; n_cells];
            assert_eq!(
                fg_terramech_get_heights(
                    h,
                    0,
                    eff0.as_mut_ptr(),
                    rut0.as_mut_ptr(),
                    rim0.as_mut_ptr(),
                ),
                0
            );
            let min_rut = rut0.iter().copied().fold(0.0_f64, f64::min);
            let max_rim = rim0.iter().copied().fold(0.0_f64, f64::max);
            assert!(min_rut < -1e-4 && max_rim > 1e-4);
            let vol_sum: f64 = rut0.iter().zip(rim0.iter()).map(|(&a, &b)| a + b).sum();
            assert!(vol_sum.abs() < 1e-10);
            for i in 0..n_cells {
                assert!((eff0[i] - (rut0[i] + rim0[i])).abs() < 1e-14);
            }

            // Reset env 0 only
            let mask = [1u8, 0u8];
            assert_eq!(fg_terramech_reset_envs(h, mask.as_ptr(), 2), 0);
            assert_eq!(
                fg_terramech_get_heights(h, 0, ptr::null_mut(), rut0.as_mut_ptr(), ptr::null_mut()),
                0
            );
            assert!(rut0.iter().all(|&v| v == 0.0));
            fg_terramech_free(h);

            // Fit calibration JSON round-trip
            let z_s = [0.01, 0.02, 0.04, 0.06, 0.08];
            let p_b1: Vec<f64> = z_s
                .iter()
                .map(|&z: &f64| (1200.0 / 0.05 + 8.0e5) * z.powf(0.95))
                .collect();
            let p_b2: Vec<f64> = z_s
                .iter()
                .map(|&z: &f64| (1200.0 / 0.12 + 8.0e5) * z.powf(0.95))
                .collect();
            let j_s = [0.005, 0.01, 0.02, 0.04, 0.08, 0.01, 0.03, 0.06];
            let sig_s = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 5000.0, 5000.0, 5000.0];
            let tan_phi = 30.0_f64.to_radians().tan();
            let tau_s: Vec<f64> = j_s
                .iter()
                .zip(sig_s.iter())
                .map(|(&j, &sg): (&f64, &f64)| (2000.0 + sg * tan_phi) * (1.0 - (-j / 0.02).exp()))
                .collect();
            let fit_req = CString::new(
                json!({
                    "sinkage_curves": [
                        { "plate_width_m": 0.05, "sinkage_m": z_s, "pressure_pa": p_b1 },
                        { "plate_width_m": 0.12, "sinkage_m": z_s, "pressure_pa": p_b2 }
                    ],
                    "shear_disp_m": j_s,
                    "shear_stress_pa": tau_s,
                    "normal_stress_pa": sig_s,
                    "base_preset": "dry_sand"
                })
                .to_string(),
            )
            .unwrap();
            let fitted: TerramechMaterialCfg = serde_json::from_str(&take_cstring(
                fg_terramech_fit_from_mpm_json(fit_req.as_ptr()),
            ))
            .unwrap();
            assert!((fitted.n_exp - 0.95).abs() < 1e-3);
            assert!((fitted.cohesion_pa - 2000.0).abs() < 5.0);
            assert!((fitted.phi_deg - 30.0).abs() < 0.1);
            assert!((fitted.k_shear_m - 0.02).abs() < 1e-4);
        }
    }

    #[test]
    fn test_vbd_tet_abi_drop_and_metrics() {
        unsafe {
            let size = [0.1, 0.1, 0.1];
            let origin = [-0.05, -0.05, 0.05];
            let h = fg_vbd_create_box(2, 2, 2, size.as_ptr(), origin.as_ptr(), ptr::null());
            assert!(!h.is_null(), "{}", last_err());
            for _ in 0..20 {
                assert_eq!(fg_vbd_step(h, 0.0, 0, ptr::null()), 0, "{}", last_err());
            }
            let n_verts = 27usize;
            let mut pos = vec![0.0; n_verts * 3];
            assert_eq!(fg_vbd_get_positions(h, pos.as_mut_ptr(), n_verts), 0);
            assert!(pos.iter().all(|v| v.is_finite()));
            let mut metrics = [0.0; 2];
            assert_eq!(fg_vbd_metrics(h, metrics.as_mut_ptr()), 0);
            assert!(metrics[0] >= -0.01);
            assert!(metrics[1] > 0.3);
            fg_vbd_free(h);
        }
    }

    #[test]
    fn test_dfsph_abi_hydrostatic_and_buoyant_body() {
        unsafe {
            let spec = CString::new(
                json!({
                    "block_x": [0.0, 0.2],
                    "block_y": [0.0, 0.2],
                    "block_z": [0.0, 0.15],
                    "bodies": [{
                        "kind": "sphere",
                        "center": [0.1, 0.1, 0.18],
                        "radius": 0.04,
                        "density": 500.0
                    }]
                })
                .to_string(),
            )
            .unwrap();
            let h = fg_dfsph_create_json(spec.as_ptr());
            assert!(!h.is_null(), "{}", last_err());
            let count = fg_dfsph_count(h);
            assert!(count > 0);
            for _ in 0..5 {
                assert_eq!(fg_dfsph_step(h, 0.002, 1, 1), 0, "{}", last_err());
            }
            let mut pos = vec![0.0; count * 3];
            assert_eq!(fg_dfsph_get_positions(h, pos.as_mut_ptr(), count), 0);
            assert!(pos.iter().all(|v| v.is_finite()));
            for i in 0..count {
                assert!(pos[3 * i + 2] >= 0.0);
            }
            fg_dfsph_free(h);
        }
    }

    #[test]
    fn test_cosserat_abi_cantilever_and_state() {
        unsafe {
            let axis = [1.0, 0.0, 0.0];
            let origin = [0.0, 0.0, 0.5];
            let h = fg_cosserat_create_straight(
                9,
                0.4,
                axis.as_ptr(),
                origin.as_ptr(),
                0.0,
                1,
                ptr::null(),
            );
            assert!(!h.is_null(), "{}", last_err());
            for _ in 0..10 {
                assert_eq!(
                    fg_cosserat_step(h, 0.002, 0, ptr::null(), ptr::null()),
                    0,
                    "{}",
                    last_err()
                );
            }
            let mut pos = vec![0.0; 9 * 3];
            let mut quat = vec![0.0; 8 * 4];
            assert_eq!(
                fg_cosserat_get_state(h, pos.as_mut_ptr(), 9, quat.as_mut_ptr(), 8),
                0
            );
            assert!(pos[0].abs() < 1e-12 && (pos[2] - 0.5).abs() < 1e-12);
            assert!(pos[8 * 3 + 2] < 0.5);
            for i in 0..8 {
                let q = &quat[i * 4..i * 4 + 4];
                let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                assert!((norm - 1.0).abs() < 1e-12);
            }
            fg_cosserat_free(h);
        }
    }

    #[test]
    fn test_wave_abi_null_pointers_and_error_paths() {
        unsafe {
            assert!(fg_grid_hf_create_json(ptr::null()).is_null());
            assert!(!last_err().is_empty());
            assert_ne!(
                fg_grid_hf_sample_batch(ptr::null(), ptr::null(), 1, ptr::null_mut(), ptr::null_mut()),
                0
            );
            assert_ne!(
                fg_muscle_step_batch(
                    ptr::null(),
                    1,
                    f64::NAN,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_ne!(
                fg_mpm_eval_stress_batch(
                    ptr::null(),
                    1,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert!(fg_control_rnea_json(ptr::null(), ptr::null()).is_null());
            assert!(fg_control_body_jacobian_json(ptr::null(), ptr::null()).is_null());
            assert!(fg_control_diff_ik_batch_json(ptr::null(), ptr::null()).is_null());
            assert!(fg_control_osc_torque_json(ptr::null(), ptr::null()).is_null());
            assert!(fg_imu_eval_batch_json(ptr::null()).is_null());
            assert!(fg_ft_eval_batch_json(ptr::null()).is_null());
            assert!(fg_sensor_bank_eval_json(ptr::null(), ptr::null()).is_null());
            assert_ne!(
                fg_terramech_step_batched(ptr::null_mut(), ptr::null(), 1, 1, 0.01, 0, 0, ptr::null_mut()),
                0
            );
            assert_ne!(fg_terramech_reset_envs(ptr::null_mut(), ptr::null(), 0), 0);
            assert_ne!(
                fg_terramech_get_heights(ptr::null(), 0, ptr::null_mut(), ptr::null_mut(), ptr::null_mut()),
                0
            );
            assert!(fg_terramech_fit_from_mpm_json(ptr::null()).is_null());
            assert!(fg_vbd_create_box(0, 1, 1, ptr::null(), ptr::null(), ptr::null()).is_null());
            assert_ne!(fg_vbd_step(ptr::null_mut(), 0.01, 1, ptr::null()), 0);
            assert_ne!(fg_vbd_get_positions(ptr::null(), ptr::null_mut(), 0), 0);
            assert_ne!(fg_vbd_metrics(ptr::null(), ptr::null_mut()), 0);
            assert!(fg_dfsph_create_json(ptr::null()).is_null());
            assert_eq!(fg_dfsph_count(ptr::null()), 0);
            assert_ne!(fg_dfsph_step(ptr::null_mut(), 0.01, 1, 0), 0);
            assert_ne!(fg_dfsph_get_positions(ptr::null(), ptr::null_mut(), 0), 0);
            assert!(
                fg_cosserat_create_straight(1, 0.5, ptr::null(), ptr::null(), 0.0, 0, ptr::null())
                    .is_null()
            );
            assert_ne!(
                fg_cosserat_step(ptr::null_mut(), 0.01, 1, ptr::null(), ptr::null()),
                0
            );
            assert_ne!(
                fg_cosserat_get_state(ptr::null(), ptr::null_mut(), 0, ptr::null_mut(), 0),
                0
            );

            // Freeing null handles must be sound no-ops
            fg_grid_hf_free(ptr::null_mut());
            fg_vbd_free(ptr::null_mut());
            fg_dfsph_free(ptr::null_mut());
            fg_cosserat_free(ptr::null_mut());
        }
    }
}
