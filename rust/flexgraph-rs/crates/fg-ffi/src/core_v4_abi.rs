//! C-ABI exports for Sprint-3 Rust-First Core Modules:
//! - Collision filter + analytical narrowphase manifolds (`fg_narrowphase_detect_batch_json`)
//! - Mesh convex/box decomposition (`fg_mesh_decompose_json`)
//! - glTF 2.0 / GLB & OpenUSD ASCII `.usda` loaders (`fg_gltf_to_graph_json`, `fg_usda_to_graph_json`,
//!   `fg_gltf_load_file_to_graph_json`, `fg_usda_load_file_to_graph_json`)
//! - Electro-mechanical BLDC actuator (`fg_electromech_step_batch_json`)
//! - Torque SysID (`fg_sysid_identify_json`)
//! - Canonical L0 `SceneModelRs` / `SimStateRs` validation & allocation
//!   (`fg_scene_model_validate_json`, `fg_sim_state_alloc_json`, `fg_sim_state_validate_bytes`)
//! - Zero-JSON packed BVH raycasting, LiDAR heightmap batching, and Visuo-Tactile pad eval
//!   (`FgTriMeshBvhHandle`, `fg_bvh_{create,raycast_batch,free}`,
//!   `fg_lidar_sample_{bvh,analytic}_batch`, `fg_visuotactile_eval_bvh_json`)

use super::{
    checked_f64_mut_slice, checked_f64_slice, checked_mul_slice_len, ensure_finite_scalar,
    ffi_catch, ffi_catch_ptr, set_last_error,
};
use fg_contact::{
    decompose::try_decompose_mesh_into_convex_parts, detect_manifolds_batch, CollisionFilter,
    MeshDecompConfig, NpQueryPair,
};
use fg_math::{Quat, Vec3};
use fg_robots::{
    gltf_to_rigid_flex_graph, load_gltf_file, load_usda_file, parse_gltf_json_str, parse_usda_str,
    usda_to_rigid_flex_graph, GltfGraphOptions, UsdaGraphOptions,
};
use fg_solver::{
    identify_torque_dynamics,
    raycast_sensors::{try_eval_visuotactile_pad_mesh, validate_visuotactile_budget},
    sample_lidar_heightmap_batch, ArticulationTreeRs, ElectroMechActuatorCfg, ElectroMechModel,
    ElectroMechState, LidarHeightmapCfg, RayHit, SceneModelRs, SimStateRs, TactileMotion,
    TorqueSysIdConfig, TorqueTrajectorySample, TriMeshBvh, VisuotactileCfg,
};
use rayon::prelude::*;
use serde::Deserialize;
use std::ffi::{c_char, c_int, CStr, CString};

unsafe fn req_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{name} pointer is null"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|e| format!("{name} invalid UTF-8: {e}"))
}

unsafe fn opt_cstr<'a>(ptr: *const c_char, name: &str) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|e| format!("{name} invalid UTF-8: {e}"))
}

fn checked_f64_byte_len(elem_len: usize, name: &str) -> Result<(), String> {
    let byte_len = elem_len
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| format!("integer overflow computing byte length for {name}"))?;
    if byte_len > isize::MAX as usize {
        return Err(format!(
            "byte length ({byte_len}) for {name} exceeds isize::MAX"
        ));
    }
    Ok(())
}

unsafe fn checked_u32_slice<'a>(
    ptr: *const u32,
    len: usize,
    name: &str,
) -> Result<&'a [u32], String> {
    if len == 0 {
        return Ok(&[]);
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| format!("integer overflow computing byte length for {name}"))?;
    if byte_len > isize::MAX as usize {
        return Err(format!(
            "byte length ({byte_len}) for {name} exceeds isize::MAX"
        ));
    }
    if ptr.is_null() {
        return Err(format!("null pointer '{name}' with nonzero length {len}"));
    }
    if !ptr.is_aligned() {
        return Err(format!(
            "unaligned pointer '{name}' (expected {}-byte alignment)",
            std::mem::align_of::<u32>()
        ));
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

fn validate_vec3_finite(v: [f64; 3], name: &str) -> Result<Vec3, String> {
    for (i, &c) in v.iter().enumerate() {
        ensure_finite_scalar(c, &format!("{name}[{i}]"))?;
    }
    Ok(Vec3::new(v[0], v[1], v[2]))
}

fn validate_quat_xyzw(q: [f64; 4], name: &str) -> Result<Quat, String> {
    for (i, &c) in q.iter().enumerate() {
        ensure_finite_scalar(c, &format!("{name}[{i}]"))?;
    }
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1e-18 {
        return Err(format!("{name} must be finite and non-zero (norm_sq={n2})"));
    }
    Ok(Quat::new(q[0], q[1], q[2], q[3]).normalized())
}

fn cstring_raw(s: String) -> Result<*mut c_char, String> {
    CString::new(s)
        .map(CString::into_raw)
        .map_err(|e| format!("NUL byte in serialized output: {e}"))
}

// ============================================================================
// Narrowphase + Collision Filter + Mesh Decomposition
// ============================================================================

#[derive(Deserialize)]
struct NarrowphaseBatchReq {
    pairs: Vec<NpQueryPair>,
    #[serde(default)]
    filter: Option<CollisionFilter>,
    #[serde(default)]
    default_margin: f64,
}

#[no_mangle]
pub unsafe extern "C" fn fg_narrowphase_detect_batch_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_narrowphase_detect_batch_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NarrowphaseBatchReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NarrowphaseBatchReq: {e}"))?;
        let flt = req.filter.unwrap_or_default();
        let results = detect_manifolds_batch(&req.pairs, Some(&flt), req.default_margin);
        let out = serde_json::to_string(&results).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

#[derive(Deserialize)]
struct MeshDecompReq {
    vertices: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
    #[serde(default)]
    config: Option<MeshDecompConfig>,
}

#[no_mangle]
pub unsafe extern "C" fn fg_mesh_decompose_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_mesh_decompose_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: MeshDecompReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid MeshDecompReq: {e}"))?;
        let verts: Vec<Vec3> = req
            .vertices
            .into_iter()
            .map(|p| Vec3::new(p[0], p[1], p[2]))
            .collect();
        let cfg = req.config.unwrap_or_default();
        let parts = try_decompose_mesh_into_convex_parts(&verts, &req.faces, &cfg)?;
        let out = serde_json::to_string(&parts).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

// ============================================================================
// glTF 2.0 / OpenUSD ASCII Importers -> RigidFlexGraph JSON
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_gltf_to_graph_json(gltf_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_gltf_to_graph_json", || {
        let raw = req_cstr(gltf_json, "gltf_json")?;
        let asset = parse_gltf_json_str(raw).map_err(|e| e.to_string())?;
        let graph =
            gltf_to_rigid_flex_graph(&asset, &GltfGraphOptions::default()).map_err(|e| e.to_string())?;
        let out = serde_json::to_string(&graph).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_usda_to_graph_json(usda_utf8: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_usda_to_graph_json", || {
        let raw = req_cstr(usda_utf8, "usda_utf8")?;
        let asset = parse_usda_str(raw).map_err(|e| e.to_string())?;
        let graph =
            usda_to_rigid_flex_graph(&asset, &UsdaGraphOptions::default()).map_err(|e| e.to_string())?;
        let out = serde_json::to_string(&graph).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

// ============================================================================
// Electro-Mechanical BLDC Actuator
// ============================================================================

#[derive(Deserialize)]
struct ElectroMechBatchReq {
    #[serde(default)]
    cfg: Option<ElectroMechActuatorCfg>,
    states: Vec<ElectroMechState>,
    tau_des: Vec<f64>,
    q_joint: Vec<f64>,
    qd_joint: Vec<f64>,
    dt: f64,
}

#[no_mangle]
pub unsafe extern "C" fn fg_electromech_step_batch_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_electromech_step_batch_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: ElectroMechBatchReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid ElectroMechBatchReq: {e}"))?;
        let model = ElectroMechModel::new(req.cfg.unwrap_or_default());
        let mut states = req.states;
        let n = states.len();
        if req.tau_des.len() != n {
            return Err(format!(
                "tau_des length {} != states length {n}",
                req.tau_des.len()
            ));
        }
        if req.q_joint.len() != n {
            return Err(format!(
                "q_joint length {} != states length {n}",
                req.q_joint.len()
            ));
        }
        if req.qd_joint.len() != n {
            return Err(format!(
                "qd_joint length {} != states length {n}",
                req.qd_joint.len()
            ));
        }
        // Pure torque-control semantics: hold PD target at current (q_joint, qd_joint)
        // so P/D terms cancel and `tau_des` enters strictly via `tau_ff`.
        let outs = model.try_step_batch(
            &mut states,
            &req.q_joint,
            &req.qd_joint,
            &req.q_joint,
            Some(&req.qd_joint),
            Some(&req.tau_des),
            req.dt,
        )?;
        let resp = serde_json::json!({
            "states": states,
            "outputs": outs,
        });
        cstring_raw(serde_json::to_string(&resp).map_err(|e| e.to_string())?)
    })
}

// ============================================================================
// Torque SysID Optimizer
// ============================================================================

#[derive(Deserialize)]
struct SysIdReq {
    tree: ArticulationTreeRs,
    samples: Vec<TorqueTrajectorySample>,
    #[serde(default)]
    config: Option<TorqueSysIdConfig>,
}

#[no_mangle]
pub unsafe extern "C" fn fg_sysid_identify_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_sysid_identify_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: SysIdReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid SysIdReq: {e}"))?;
        let cfg = req.config.unwrap_or_default();
        let res = identify_torque_dynamics(&req.tree, &req.samples, &cfg)?;
        let out = serde_json::to_string(&res).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

// ============================================================================
// Canonical L0 SceneModelRs / SimStateRs
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_scene_model_validate_json(model_json: *const c_char) -> c_int {
    ffi_catch("fg_scene_model_validate_json", || {
        let raw = req_cstr(model_json, "model_json")?;
        let model: SceneModelRs =
            serde_json::from_str(raw).map_err(|e| format!("invalid SceneModelRs JSON: {e}"))?;
        model.validate()
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_sim_state_alloc_json(model_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_sim_state_alloc_json", || {
        let raw = req_cstr(model_json, "model_json")?;
        let model: SceneModelRs =
            serde_json::from_str(raw).map_err(|e| format!("invalid SceneModelRs JSON: {e}"))?;
        model.validate()?;
        let state = SimStateRs::allocate_for_model(&model);
        let out = serde_json::to_string(&state).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

/// Deserialize a lossless little-endian `FGST` binary checkpoint via [`SimStateRs::from_bytes`]
/// and validate dimensions, finiteness, activation bounds, and quaternion unit norms against
/// the supplied `SceneModelRs` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_sim_state_validate_bytes(
    model_json: *const c_char,
    bytes_ptr: *const u8,
    bytes_len: usize,
) -> c_int {
    ffi_catch("fg_sim_state_validate_bytes", || {
        let raw = req_cstr(model_json, "model_json")?;
        let model: SceneModelRs =
            serde_json::from_str(raw).map_err(|e| format!("invalid SceneModelRs JSON: {e}"))?;
        model.validate()?;
        if bytes_len > isize::MAX as usize {
            return Err(format!("bytes_len ({bytes_len}) exceeds isize::MAX"));
        }
        if bytes_ptr.is_null() {
            return Err("bytes_ptr pointer is null".into());
        }
        let bytes = std::slice::from_raw_parts(bytes_ptr, bytes_len);
        let state = SimStateRs::from_bytes(bytes)?;
        state.validate_for_model(&model)
    })
}

// ============================================================================
// Direct File-Path glTF / GLB & OpenUSD ASCII (.usda) Loaders
// ============================================================================

/// Load a `.gltf` or binary `.glb` file directly from disk and return its validated
/// `RigidFlexGraph` serialized as JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_gltf_load_file_to_graph_json(path_utf8: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_gltf_load_file_to_graph_json", || {
        let raw_path = req_cstr(path_utf8, "path_utf8")?;
        if raw_path.trim().is_empty() {
            return Err("path_utf8 must not be empty".into());
        }
        let asset = load_gltf_file(raw_path).map_err(|e| e.to_string())?;
        let graph = gltf_to_rigid_flex_graph(&asset, &GltfGraphOptions::default())
            .map_err(|e| e.to_string())?;
        let out = serde_json::to_string(&graph).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

/// Load an OpenUSD ASCII (`.usda`) file directly from disk (rejecting binary `.usdc`/`.usdz`)
/// and return its validated `RigidFlexGraph` serialized as JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_usda_load_file_to_graph_json(path_utf8: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_usda_load_file_to_graph_json", || {
        let raw_path = req_cstr(path_utf8, "path_utf8")?;
        if raw_path.trim().is_empty() {
            return Err("path_utf8 must not be empty".into());
        }
        let asset = load_usda_file(raw_path).map_err(|e| e.to_string())?;
        let graph = usda_to_rigid_flex_graph(&asset, &UsdaGraphOptions::default())
            .map_err(|e| e.to_string())?;
        let out = serde_json::to_string(&graph).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

// ============================================================================
// Zero-JSON Packed SAH BVH Raycasting, LiDAR Heightmap & Visuo-Tactile Pad
// ============================================================================

/// Opaque C-ABI handle owning a binned-SAH triangle-mesh [`TriMeshBvh`].
pub struct FgTriMeshBvhHandle {
    bvh: TriMeshBvh,
}

/// Build a binned-SAH [`TriMeshBvh`] from tightly packed FP64 vertex coordinates
/// (`[n_verts * 3]`) and `u32` triangle indices (`[n_tris * 3]`).
#[no_mangle]
pub unsafe extern "C" fn fg_bvh_create(
    verts_xyz_ptr: *const f64,
    n_verts: usize,
    tris_u32_ptr: *const u32,
    n_tris: usize,
) -> *mut FgTriMeshBvhHandle {
    ffi_catch_ptr("fg_bvh_create", || {
        let verts_len = checked_mul_slice_len(&[n_verts, 3], "verts_xyz")?;
        checked_f64_byte_len(verts_len, "verts_xyz")?;
        let tris_len = checked_mul_slice_len(&[n_tris, 3], "tris_u32")?;
        if n_tris > i32::MAX as usize {
            return Err(format!("n_tris ({n_tris}) exceeds i32::MAX"));
        }
        if n_tris > 0 && n_verts < 3 {
            return Err(format!(
                "non-empty mesh ({n_tris} tris) requires at least 3 vertices, got {n_verts}"
            ));
        }

        let verts_raw = checked_f64_slice(verts_xyz_ptr, verts_len, "verts_xyz_ptr")?;
        let tris_raw = checked_u32_slice(tris_u32_ptr, tris_len, "tris_u32_ptr")?;

        let mut vertices = Vec::with_capacity(n_verts);
        for chunk in verts_raw.chunks_exact(3) {
            vertices.push(Vec3::new(chunk[0], chunk[1], chunk[2]));
        }

        let mut faces = Vec::with_capacity(n_tris);
        for (fi, chunk) in tris_raw.chunks_exact(3).enumerate() {
            let i0 = usize::try_from(chunk[0])
                .map_err(|_| format!("triangle {fi} index[0] overflows usize"))?;
            let i1 = usize::try_from(chunk[1])
                .map_err(|_| format!("triangle {fi} index[1] overflows usize"))?;
            let i2 = usize::try_from(chunk[2])
                .map_err(|_| format!("triangle {fi} index[2] overflows usize"))?;
            if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
                return Err(format!(
                    "triangle {fi} index out of bounds [{i0}, {i1}, {i2}] for {n_verts} vertices"
                ));
            }
            faces.push([i0, i1, i2]);
        }

        let bvh = TriMeshBvh::build(&vertices, &faces);
        Ok(Box::into_raw(Box::new(FgTriMeshBvhHandle { bvh })))
    })
}

/// Trace `n_rays` rays in parallel through `handle` with zero JSON overhead.
///
/// Each output record in `out_hits9_ptr` (`[n_rays * 9]`) is packed as:
/// `[hit(0.0/1.0), dist, px, py, pz, nx, ny, nz, tri_idx]`.
#[no_mangle]
pub unsafe extern "C" fn fg_bvh_raycast_batch(
    handle: *const FgTriMeshBvhHandle,
    origins_xyz_ptr: *const f64,
    dirs_xyz_ptr: *const f64,
    n_rays: usize,
    max_dist: f64,
    out_hits9_ptr: *mut f64,
) -> c_int {
    ffi_catch("fg_bvh_raycast_batch", || {
        if handle.is_null() {
            return Err("fg_bvh_raycast_batch: handle pointer is null".into());
        }
        ensure_finite_scalar(max_dist, "max_dist")?;
        if max_dist < 0.0 {
            return Err(format!("max_dist must be >= 0, got {max_dist}"));
        }
        let vec3_len = checked_mul_slice_len(&[n_rays, 3], "origins_xyz/dirs_xyz")?;
        checked_f64_byte_len(vec3_len, "origins_xyz/dirs_xyz")?;
        let out_len = checked_mul_slice_len(&[n_rays, 9], "out_hits9")?;
        checked_f64_byte_len(out_len, "out_hits9")?;
        if n_rays == 0 {
            return Ok(());
        }

        let origins_raw = checked_f64_slice(origins_xyz_ptr, vec3_len, "origins_xyz_ptr")?;
        let dirs_raw = checked_f64_slice(dirs_xyz_ptr, vec3_len, "dirs_xyz_ptr")?;
        let out = checked_f64_mut_slice(out_hits9_ptr, out_len, "out_hits9_ptr")?;
        let bvh = &(*handle).bvh;

        out.par_chunks_exact_mut(9)
            .enumerate()
            .for_each(|(i, dst)| {
                let ob = i * 3;
                let origin = Vec3::new(origins_raw[ob], origins_raw[ob + 1], origins_raw[ob + 2]);
                let dir = Vec3::new(dirs_raw[ob], dirs_raw[ob + 1], dirs_raw[ob + 2]);
                let h: RayHit = bvh.raycast_single(origin, dir, 0.0, max_dist);
                dst[0] = if h.hit { 1.0 } else { 0.0 };
                dst[1] = h.dist;
                dst[2] = h.point.x();
                dst[3] = h.point.y();
                dst[4] = h.point.z();
                dst[5] = h.normal.x();
                dst[6] = h.normal.y();
                dst[7] = h.normal.z();
                dst[8] = h.tri_idx as f64;
            });
        Ok(())
    })
}

/// Free a [`FgTriMeshBvhHandle`] previously allocated by [`fg_bvh_create`] (null- and alignment-safe).
#[no_mangle]
pub unsafe extern "C" fn fg_bvh_free(handle: *mut FgTriMeshBvhHandle) {
    if handle.is_null() {
        return;
    }
    if !handle.is_aligned() {
        set_last_error(format!(
            "fg_bvh_free: refusing misaligned handle pointer (expected {}-byte alignment)",
            std::mem::align_of::<FgTriMeshBvhHandle>()
        ));
        return;
    }
    drop(Box::from_raw(handle));
}

fn validate_lidar_cfg(cfg: &LidarHeightmapCfg) -> Result<usize, String> {
    let hw = cfg
        .rows
        .checked_mul(cfg.cols)
        .ok_or_else(|| "overflow computing lidar rows * cols".to_string())?;
    for (name, val) in [
        ("x_range[0]", cfg.x_range[0]),
        ("x_range[1]", cfg.x_range[1]),
        ("y_half", cfg.y_half),
        ("wheel_bot_z_rel_plate_m", cfg.wheel_bot_z_rel_plate_m),
        ("range_noise_std", cfg.range_noise_std),
        ("dropout_prob_far", cfg.dropout_prob_far),
        ("ray_start_z", cfg.ray_start_z),
        ("max_dist", cfg.max_dist),
        ("h_min", cfg.h_min),
        ("h_max", cfg.h_max),
    ] {
        ensure_finite_scalar(val, name)?;
    }
    if cfg.y_half < 0.0 {
        return Err(format!("lidar y_half must be >= 0, got {}", cfg.y_half));
    }
    if cfg.range_noise_std < 0.0 {
        return Err(format!(
            "lidar range_noise_std must be >= 0, got {}",
            cfg.range_noise_std
        ));
    }
    if !(0.0..=1.0).contains(&cfg.dropout_prob_far) {
        return Err(format!(
            "lidar dropout_prob_far must be in [0, 1], got {}",
            cfg.dropout_prob_far
        ));
    }
    if cfg.max_dist < 0.0 {
        return Err(format!("lidar max_dist must be >= 0, got {}", cfg.max_dist));
    }
    if cfg.h_min > cfg.h_max {
        return Err(format!(
            "lidar h_min ({}) must be <= h_max ({})",
            cfg.h_min, cfg.h_max
        ));
    }
    Ok(hw)
}

unsafe fn parse_opt_lidar_cfg(cfg_json: *const c_char) -> Result<(LidarHeightmapCfg, usize), String> {
    let cfg: LidarHeightmapCfg = match opt_cstr(cfg_json, "cfg_json")? {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("invalid LidarHeightmapCfg JSON: {e}"))?
        }
        _ => LidarHeightmapCfg::default(),
    };
    let hw = validate_lidar_cfg(&cfg)?;
    Ok((cfg, hw))
}

#[inline]
fn lidar_head_yaw_axes(head_quat: Quat, forward_is_neg_x: bool) -> ((f64, f64), (f64, f64)) {
    let q = head_quat.normalized();
    let [qx, qy, qz, qw] = q.0;
    let sign = if forward_is_neg_x { -1.0 } else { 1.0 };
    let fx_raw = sign * (1.0 - 2.0 * (qy * qy + qz * qz));
    let fy_raw = sign * (2.0 * (qx * qy + qw * qz));
    let fnrm = (fx_raw * fx_raw + fy_raw * fy_raw).sqrt();
    let (fx, fy) = if fnrm > 1e-6 {
        (fx_raw / fnrm, fy_raw / fnrm)
    } else {
        (sign, 0.0)
    };
    ((fx, fy), (-fy, fx))
}

/// Sample head-yaw-aligned forward local LiDAR heightmaps in parallel against a loaded
/// [`FgTriMeshBvhHandle`] with packed FP64 poses (`[n_envs * 7]`: `[px, py, pz, qx, qy, qz, qw]`)
/// and packed row-major output heights (`[n_envs * rows * cols]`).
///
/// `out_capacity` is the caller-allocated element capacity of `out_heights_ptr` (in `f64` elements).
#[no_mangle]
pub unsafe extern "C" fn fg_lidar_sample_bvh_batch(
    handle: *const FgTriMeshBvhHandle,
    poses_xyz_xyzw_ptr: *const f64,
    n_envs: usize,
    cfg_json: *const c_char,
    out_heights_ptr: *mut f64,
    out_capacity: usize,
) -> c_int {
    ffi_catch("fg_lidar_sample_bvh_batch", || {
        if handle.is_null() {
            return Err("fg_lidar_sample_bvh_batch: handle pointer is null".into());
        }
        let (cfg, hw) = parse_opt_lidar_cfg(cfg_json)?;
        let poses_len = checked_mul_slice_len(&[n_envs, 7], "poses_xyz_xyzw")?;
        checked_f64_byte_len(poses_len, "poses_xyz_xyzw")?;
        let out_len = checked_mul_slice_len(&[n_envs, hw], "out_heights")?;
        checked_f64_byte_len(out_len, "out_heights")?;
        if out_len > out_capacity {
            return Err(format!(
                "out_capacity ({out_capacity}) < required output length ({out_len})"
            ));
        }
        if n_envs == 0 || hw == 0 {
            return Ok(());
        }

        let poses_raw = checked_f64_slice(poses_xyz_xyzw_ptr, poses_len, "poses_xyz_xyzw_ptr")?;
        let out = checked_f64_mut_slice(out_heights_ptr, out_len, "out_heights_ptr")?;

        let mut poses = Vec::with_capacity(n_envs);
        for (bi, p) in poses_raw.chunks_exact(7).enumerate() {
            let pos = Vec3::new(p[0], p[1], p[2]);
            let q = validate_quat_xyzw([p[3], p[4], p[5], p[6]], &format!("poses[{bi}].quat"))?;
            poses.push((pos, q));
        }

        let bvh = &(*handle).bvh;
        let h = cfg.rows;
        let w = cfg.cols;
        let [x_min, x_max] = cfg.x_range;
        let down = Vec3::new(0.0, 0.0, -1.0);

        out.par_chunks_exact_mut(hw)
            .enumerate()
            .for_each(|(bi, dst)| {
                let (head_pos, head_quat) = poses[bi];
                let ((fx, fy), (lx, ly)) = lidar_head_yaw_axes(head_quat, cfg.forward_is_neg_x);
                let ref_z = head_pos.z() + cfg.wheel_bot_z_rel_plate_m;
                for hi in 0..h {
                    let u_norm = if h > 1 {
                        hi as f64 / (h - 1) as f64
                    } else {
                        0.0
                    };
                    let u = x_min + (x_max - x_min) * u_norm;
                    let row_off = hi * w;
                    for wi in 0..w {
                        let v_norm = if w > 1 {
                            wi as f64 / (w - 1) as f64
                        } else {
                            0.5
                        };
                        let v = -cfg.y_half + 2.0 * cfg.y_half * v_norm;
                        let wx = head_pos.x() + u * fx + v * lx;
                        let wy = head_pos.y() + u * fy + v * ly;
                        let ray_o = Vec3::new(wx, wy, head_pos.z() + cfg.ray_start_z);
                        let hit = bvh.raycast_single(ray_o, down, 0.0, cfg.max_dist);
                        let h_rel = if hit.hit { hit.point.z() - ref_z } else { 0.0 };
                        dst[row_off + wi] = h_rel.clamp(cfg.h_min, cfg.h_max);
                    }
                }
            });
        Ok(())
    })
}

/// Sample head-yaw-aligned analytic local LiDAR heightmaps in parallel via
/// [`sample_lidar_heightmap_batch`] using packed FP64 arrays (zero JSON per step).
///
/// `pitch_roll_bias2_ptr` may be null. `cfg_json` may be null or empty for defaults.
/// `out_capacity` is the caller-allocated element capacity of `out_heights_ptr` (in `f64` elements).
#[no_mangle]
pub unsafe extern "C" fn fg_lidar_sample_analytic_batch(
    poses_xyz_xyzw_ptr: *const f64,
    ground_geoms5_ptr: *const f64,
    obs_fields16_ptr: *const f64,
    pitch_roll_bias2_ptr: *const f64,
    n_envs: usize,
    cfg_json: *const c_char,
    noise: u32,
    rng_seed: u64,
    out_heights_ptr: *mut f64,
    out_capacity: usize,
) -> c_int {
    ffi_catch("fg_lidar_sample_analytic_batch", || {
        let (cfg, hw) = parse_opt_lidar_cfg(cfg_json)?;
        let poses_len = checked_mul_slice_len(&[n_envs, 7], "poses_xyz_xyzw")?;
        let geoms_len = checked_mul_slice_len(&[n_envs, 5], "ground_geoms5")?;
        let obs_len = checked_mul_slice_len(&[n_envs, 16], "obs_fields16")?;
        let bias_len = checked_mul_slice_len(&[n_envs, 2], "pitch_roll_bias2")?;
        let out_len = checked_mul_slice_len(&[n_envs, hw], "out_heights")?;
        checked_f64_byte_len(poses_len, "poses_xyz_xyzw")?;
        checked_f64_byte_len(geoms_len, "ground_geoms5")?;
        checked_f64_byte_len(obs_len, "obs_fields16")?;
        checked_f64_byte_len(bias_len, "pitch_roll_bias2")?;
        checked_f64_byte_len(out_len, "out_heights")?;
        if out_len > out_capacity {
            return Err(format!(
                "out_capacity ({out_capacity}) < required output length ({out_len})"
            ));
        }
        if n_envs == 0 || hw == 0 {
            return Ok(());
        }

        let poses_raw = checked_f64_slice(poses_xyz_xyzw_ptr, poses_len, "poses_xyz_xyzw_ptr")?;
        let geoms_raw = checked_f64_slice(ground_geoms5_ptr, geoms_len, "ground_geoms5_ptr")?;
        let obs_raw = checked_f64_slice(obs_fields16_ptr, obs_len, "obs_fields16_ptr")?;
        let biases: Option<Vec<[f64; 2]>> = if pitch_roll_bias2_ptr.is_null() {
            None
        } else {
            let b_raw =
                checked_f64_slice(pitch_roll_bias2_ptr, bias_len, "pitch_roll_bias2_ptr")?;
            Some(b_raw.chunks_exact(2).map(|s| [s[0], s[1]]).collect())
        };
        let out = checked_f64_mut_slice(out_heights_ptr, out_len, "out_heights_ptr")?;

        let mut poses = Vec::with_capacity(n_envs);
        for (bi, p) in poses_raw.chunks_exact(7).enumerate() {
            let pos = Vec3::new(p[0], p[1], p[2]);
            let q = validate_quat_xyzw([p[3], p[4], p[5], p[6]], &format!("poses[{bi}].quat"))?;
            poses.push((pos, q));
        }
        let geoms: Vec<[f64; 5]> = geoms_raw
            .chunks_exact(5)
            .map(|g| [g[0], g[1], g[2], g[3], g[4]])
            .collect();
        let obs: Vec<[f64; 16]> = obs_raw
            .chunks_exact(16)
            .map(|o| {
                let mut arr = [0.0; 16];
                arr.copy_from_slice(o);
                arr
            })
            .collect();

        let heights = sample_lidar_heightmap_batch(
            &cfg,
            &poses,
            &geoms,
            &obs,
            biases.as_deref(),
            noise != 0,
            rng_seed,
        );
        if heights.len() != out.len() {
            return Err(format!(
                "internal lidar output length mismatch: {} != {}",
                heights.len(),
                out.len()
            ));
        }
        out.copy_from_slice(&heights);
        Ok(())
    })
}

fn default_quat_xyzw() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

#[derive(Deserialize)]
struct VisuotactileEvalBvhReq {
    #[serde(default)]
    cfg: Option<VisuotactileCfg>,
    #[serde(default)]
    sensor_pos: [f64; 3],
    #[serde(default = "default_quat_xyzw", alias = "sensor_quat")]
    sensor_quat_xyzw: [f64; 4],
    #[serde(default)]
    motion: Option<TactileMotion>,
}

fn validate_visuotactile_cfg(cfg: &VisuotactileCfg) -> Result<(), String> {
    validate_visuotactile_budget(cfg)?;
    for (name, val) in [
        ("pad_width_m", cfg.pad_width_m),
        ("pad_height_m", cfg.pad_height_m),
        ("gel_thickness_m", cfg.gel_thickness_m),
        ("probe_back_m", cfg.probe_back_m),
        ("elastomer_sigma_px", cfg.elastomer_sigma_px),
        ("shear_compliance", cfg.shear_compliance),
        ("max_shear_m", cfg.max_shear_m),
        ("poisson_ratio", cfg.poisson_ratio),
        ("normal_gain", cfg.normal_gain),
        ("stiffness_n_per_m3", cfg.stiffness_n_per_m3),
        ("shear_force_scale", cfg.shear_force_scale),
        ("friction_mu", cfg.friction_mu),
        ("base_albedo[0]", cfg.base_albedo[0]),
        ("base_albedo[1]", cfg.base_albedo[1]),
        ("base_albedo[2]", cfg.base_albedo[2]),
        ("marker_radius_px", cfg.marker_radius_px),
    ] {
        ensure_finite_scalar(val, name)?;
    }
    if cfg.pad_width_m <= 0.0 || cfg.pad_height_m <= 0.0 || cfg.gel_thickness_m <= 0.0 {
        return Err(
            "visuotactile pad_width_m, pad_height_m, and gel_thickness_m must be > 0".into(),
        );
    }
    if cfg.probe_back_m < 0.0
        || cfg.elastomer_sigma_px < 0.0
        || cfg.max_shear_m < 0.0
        || cfg.friction_mu < 0.0
    {
        return Err(
            "visuotactile probe_back_m, elastomer_sigma_px, max_shear_m, and friction_mu must be >= 0"
                .into(),
        );
    }
    Ok(())
}

/// Evaluate a GelSight-style optical elastomer tactile pad against a loaded
/// [`FgTriMeshBvhHandle`] via [`eval_visuotactile_pad_mesh`] and return the serialized
/// `VisuotactileReading` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_visuotactile_eval_bvh_json(
    bvh: *const FgTriMeshBvhHandle,
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_visuotactile_eval_bvh_json", || {
        if bvh.is_null() {
            return Err("fg_visuotactile_eval_bvh_json: bvh pointer is null".into());
        }
        let raw = req_cstr(req_json, "req_json")?;
        let req: VisuotactileEvalBvhReq = serde_json::from_str(raw)
            .map_err(|e| format!("invalid VisuotactileEvalBvhReq: {e}"))?;
        let cfg = req.cfg.unwrap_or_default();
        validate_visuotactile_cfg(&cfg)?;
        let sensor_pos = validate_vec3_finite(req.sensor_pos, "sensor_pos")?;
        let sensor_quat = validate_quat_xyzw(req.sensor_quat_xyzw, "sensor_quat_xyzw")?;
        let motion = req.motion.unwrap_or_default();
        validate_vec3_finite(motion.sensor_lin_vel.0, "motion.sensor_lin_vel")?;
        validate_vec3_finite(motion.sensor_ang_vel.0, "motion.sensor_ang_vel")?;
        validate_vec3_finite(motion.obj_pos.0, "motion.obj_pos")?;
        validate_vec3_finite(motion.obj_lin_vel.0, "motion.obj_lin_vel")?;
        validate_vec3_finite(motion.obj_ang_vel.0, "motion.obj_ang_vel")?;

        let reading =
            try_eval_visuotactile_pad_mesh(&cfg, sensor_pos, sensor_quat, &motion, &(*bvh).bvh)?;
        let out = serde_json::to_string(&reading).map_err(|e| e.to_string())?;
        cstring_raw(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fg_ir::RigidFlexGraph;
    use fg_robots::encode_glb_bytes;
    use fg_solver::{build_go2_tree_rs, make_box_mesh, VisuotactileReading};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "fg_core_v4_abi_{label}_{}_{}_{}",
                std::process::id(),
                nanos,
                seq
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_encode_base64(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = chunk.get(1).copied().unwrap_or(0);
            let b2 = chunk.get(2).copied().unwrap_or(0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn minimal_triangle_gltf_json() -> String {
        let mut bin = Vec::with_capacity(44);
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for v in verts {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let inds: [u16; 3] = [0, 1, 2];
        for idx in inds {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        bin.extend_from_slice(&[0u8, 0u8]); // 4-byte align to 44 bytes
        let b64 = test_encode_base64(&bin);
        serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "tri_body", "mesh": 0 }],
            "meshes": [{
                "name": "tri_mesh",
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1,
                    "mode": 4
                }]
            }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "buffers": [{
                "byteLength": 44,
                "uri": format!("data:application/octet-stream;base64,{b64}")
            }]
        })
        .to_string()
    }

    unsafe fn last_err_string() -> String {
        let p = super::super::fg_last_error();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    unsafe fn take_c_string(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null(), "unexpected null output: {}", last_err_string());
        let txt = CStr::from_ptr(ptr).to_str().unwrap().to_string();
        super::super::fg_string_free(ptr);
        txt
    }

    #[test]
    fn test_core_v4_abi_null_and_scene_roundtrip() {
        unsafe {
            assert!(fg_narrowphase_detect_batch_json(std::ptr::null()).is_null());
            assert!(fg_mesh_decompose_json(std::ptr::null()).is_null());
            assert!(fg_gltf_to_graph_json(std::ptr::null()).is_null());
            assert!(fg_usda_to_graph_json(std::ptr::null()).is_null());
            assert!(fg_electromech_step_batch_json(std::ptr::null()).is_null());
            assert!(fg_sysid_identify_json(std::ptr::null()).is_null());
            assert_ne!(fg_scene_model_validate_json(std::ptr::null()), 0);
            assert!(fg_sim_state_alloc_json(std::ptr::null()).is_null());

            let model = SceneModelRs::default();
            let c_json = CString::new(serde_json::to_string(&model).unwrap()).unwrap();
            assert_eq!(fg_scene_model_validate_json(c_json.as_ptr()), 0);
            let p_state = fg_sim_state_alloc_json(c_json.as_ptr());
            assert!(!p_state.is_null());
            let s_txt = CStr::from_ptr(p_state).to_str().unwrap().to_string();
            super::super::fg_string_free(p_state);
            let st: SimStateRs = serde_json::from_str(&s_txt).unwrap();
            assert!(st.is_finite());

            let usda = CString::new(
                "#usda 1.0\n(\n    upAxis = \"Z\"\n)\ndef Xform \"Root\" {\n    def Sphere \"Ball\" (prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]) {\n        double radius = 0.1\n        float physics:mass = 1.0\n    }\n}\n",
            )
            .unwrap();
            let pg = fg_usda_to_graph_json(usda.as_ptr());
            assert!(!pg.is_null());
            super::super::fg_string_free(pg);
        }
    }

    #[test]
    fn test_bvh_handle_raycast_and_error_paths() {
        unsafe {
            // Free null handle is a safe no-op.
            fg_bvh_free(std::ptr::null_mut());

            // Error paths on creation.
            assert!(fg_bvh_create(std::ptr::null(), 3, std::ptr::null(), 1).is_null());
            let short_v = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            let tri_ok = [0u32, 1, 2];
            assert!(fg_bvh_create(short_v.as_ptr(), 2, tri_ok.as_ptr(), 1).is_null());
            assert!(!last_err_string().is_empty());

            let nan_v = [0.0, 0.0, 0.0, f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0];
            assert!(fg_bvh_create(nan_v.as_ptr(), 3, tri_ok.as_ptr(), 1).is_null());

            let ok_v = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let oob_tri = [0u32, 1, 3];
            assert!(fg_bvh_create(ok_v.as_ptr(), 3, oob_tri.as_ptr(), 1).is_null());
            assert!(fg_bvh_create(ok_v.as_ptr(), usize::MAX, tri_ok.as_ptr(), 1).is_null());
            assert!(fg_bvh_create(ok_v.as_ptr(), 3, std::ptr::null(), 1).is_null());

            // Empty BVH is valid and yields misses.
            let empty = fg_bvh_create(std::ptr::null(), 0, std::ptr::null(), 0);
            assert!(!empty.is_null());
            let o0 = [0.0, 0.0, 1.0];
            let d0 = [0.0, 0.0, -1.0];
            let mut h0 = [99.0; 9];
            assert_eq!(
                fg_bvh_raycast_batch(empty, o0.as_ptr(), d0.as_ptr(), 1, 5.0, h0.as_mut_ptr()),
                0
            );
            assert_eq!(h0[0], 0.0);
            assert!((h0[1] - 5.0).abs() < 1e-12);
            assert_eq!(h0[8], -1.0);
            fg_bvh_free(empty);

            // Watertight box centered at (1, 0, 0) with half-extents (0.5, 0.5, 0.5).
            let (verts, faces) = make_box_mesh(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.5, 0.5, 0.5));
            let bvh_ref = TriMeshBvh::build(&verts, &faces);
            let verts_flat: Vec<f64> = verts.iter().flat_map(|v| [v.x(), v.y(), v.z()]).collect();
            let tris_flat: Vec<u32> = faces
                .iter()
                .flat_map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
                .collect();
            let handle = fg_bvh_create(
                verts_flat.as_ptr(),
                verts.len(),
                tris_flat.as_ptr(),
                faces.len(),
            );
            assert!(!handle.is_null(), "{}", last_err_string());

            let origins = [
                -1.0, 0.1, -0.1, // hit at x = 0.5 (dist 1.5)
                -1.0, 2.0, 0.0,  // miss
                0.0, 0.0, 0.0,   // degenerate zero dir -> miss
            ];
            let dirs = [
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
            ];
            let mut out = [0.0; 27];
            assert_eq!(
                fg_bvh_raycast_batch(handle, origins.as_ptr(), dirs.as_ptr(), 3, 10.0, out.as_mut_ptr()),
                0
            );
            for ri in 0..3 {
                let ref_hit = bvh_ref.raycast_single(
                    Vec3::new(origins[ri * 3], origins[ri * 3 + 1], origins[ri * 3 + 2]),
                    Vec3::new(dirs[ri * 3], dirs[ri * 3 + 1], dirs[ri * 3 + 2]),
                    0.0,
                    10.0,
                );
                let rec = &out[ri * 9..(ri + 1) * 9];
                assert_eq!(rec[0], if ref_hit.hit { 1.0 } else { 0.0 });
                assert!((rec[1] - ref_hit.dist).abs() < 1e-12);
                assert!((rec[2] - ref_hit.point.x()).abs() < 1e-12);
                assert!((rec[3] - ref_hit.point.y()).abs() < 1e-12);
                assert!((rec[4] - ref_hit.point.z()).abs() < 1e-12);
                assert!((rec[5] - ref_hit.normal.x()).abs() < 1e-12);
                assert!((rec[6] - ref_hit.normal.y()).abs() < 1e-12);
                assert!((rec[7] - ref_hit.normal.z()).abs() < 1e-12);
                assert_eq!(rec[8], ref_hit.tri_idx as f64);
            }
            assert_eq!(out[0], 1.0);
            assert!((out[1] - 1.5).abs() < 1e-12);
            assert!((out[5] + 1.0).abs() < 1e-12);
            assert_eq!(out[9], 0.0);
            assert_eq!(out[17], -1.0);
            assert_eq!(out[18], 0.0);
            assert_eq!(out[26], -1.0);

            // n_rays == 0 with null buffers succeeds.
            assert_eq!(
                fg_bvh_raycast_batch(handle, std::ptr::null(), std::ptr::null(), 0, 5.0, std::ptr::null_mut()),
                0
            );
            // Error paths.
            assert_ne!(
                fg_bvh_raycast_batch(std::ptr::null(), origins.as_ptr(), dirs.as_ptr(), 1, 5.0, out.as_mut_ptr()),
                0
            );
            assert_ne!(
                fg_bvh_raycast_batch(handle, origins.as_ptr(), dirs.as_ptr(), 1, -1.0, out.as_mut_ptr()),
                0
            );
            assert_ne!(
                fg_bvh_raycast_batch(handle, origins.as_ptr(), dirs.as_ptr(), 1, f64::NAN, out.as_mut_ptr()),
                0
            );
            assert_ne!(
                fg_bvh_raycast_batch(handle, std::ptr::null(), dirs.as_ptr(), 1, 5.0, out.as_mut_ptr()),
                0
            );
            assert_ne!(
                fg_bvh_raycast_batch(handle, origins.as_ptr(), dirs.as_ptr(), usize::MAX, 5.0, out.as_mut_ptr()),
                0
            );
            assert_ne!(
                fg_bvh_raycast_batch(handle, origins.as_ptr(), dirs.as_ptr(), 1, 5.0, std::ptr::null_mut()),
                0
            );
            fg_bvh_free(handle);
        }
    }

    #[test]
    fn test_lidar_bvh_and_analytic_batch() {
        unsafe {
            // Quad at z = 0.05 covering forward (-X) region x in [-2.0, -0.05], y in [-1.0, 1.0].
            let verts = [
                -2.0, -1.0, 0.05,
                -0.05, -1.0, 0.05,
                -0.05, 1.0, 0.05,
                -2.0, 1.0, 0.05,
            ];
            let tris = [0u32, 1, 2, 0, 2, 3];
            let handle = fg_bvh_create(verts.as_ptr(), 4, tris.as_ptr(), 2);
            assert!(!handle.is_null());

            let cfg_str = CString::new(
                r#"{"rows":2,"cols":2,"x_range":[0.4,1.0],"y_half":0.2,"wheel_bot_z_rel_plate_m":0.0,"ray_start_z":1.0,"max_dist":3.0,"h_min":-0.5,"h_max":0.5,"forward_is_neg_x":true}"#,
            )
            .unwrap();
            let poses = [
                0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0, // yaw = 0 -> looks toward -X (hits z = 0.05)
                0.0, 0.0, 0.10, 0.0, 0.0, 1.0, 0.0, // yaw = pi -> looks toward +X (misses -> 0.0)
            ];
            let mut heights = [99.0; 8];
            assert_eq!(
                fg_lidar_sample_bvh_batch(
                    handle,
                    poses.as_ptr(),
                    2,
                    cfg_str.as_ptr(),
                    heights.as_mut_ptr(),
                    heights.len(),
                ),
                0
            );
            for &h in &heights[0..4] {
                assert!((h - (-0.05)).abs() < 1e-12, "expected -0.05, got {h}");
            }
            for &h in &heights[4..8] {
                assert!(h.abs() < 1e-12, "expected 0.0 on miss, got {h}");
            }

            // Short out_capacity rejected cleanly before touching buffer.
            let mut short_h = [42.0; 7];
            assert_ne!(
                fg_lidar_sample_bvh_batch(
                    handle,
                    poses.as_ptr(),
                    2,
                    cfg_str.as_ptr(),
                    short_h.as_mut_ptr(),
                    short_h.len(),
                ),
                0
            );
            assert!(short_h.iter().all(|&v| v == 42.0));

            // Null cfg_json falls back to default (12x8).
            let mut hm_def = vec![0.0; 12 * 8];
            assert_eq!(
                fg_lidar_sample_bvh_batch(
                    handle,
                    poses.as_ptr(),
                    1,
                    std::ptr::null(),
                    hm_def.as_mut_ptr(),
                    hm_def.len(),
                ),
                0
            );
            let expected_def = (0.05 - (0.10 + LidarHeightmapCfg::default().wheel_bot_z_rel_plate_m))
                .clamp(-0.25, 0.25);
            for &h in &hm_def {
                assert!((h - expected_def).abs() < 1e-12);
            }

            // BVH LiDAR error paths.
            assert_ne!(
                fg_lidar_sample_bvh_batch(std::ptr::null(), poses.as_ptr(), 1, std::ptr::null(), hm_def.as_mut_ptr(), hm_def.len()),
                0
            );
            let bad_quat = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            assert_ne!(
                fg_lidar_sample_bvh_batch(handle, bad_quat.as_ptr(), 1, std::ptr::null(), hm_def.as_mut_ptr(), hm_def.len()),
                0
            );
            let bad_cfg = CString::new(r#"{"h_min":0.5,"h_max":-0.5}"#).unwrap();
            assert_ne!(
                fg_lidar_sample_bvh_batch(handle, poses.as_ptr(), 1, bad_cfg.as_ptr(), hm_def.as_mut_ptr(), hm_def.len()),
                0
            );
            assert_ne!(
                fg_lidar_sample_bvh_batch(handle, poses.as_ptr(), usize::MAX, std::ptr::null(), hm_def.as_mut_ptr(), hm_def.len()),
                0
            );
            fg_bvh_free(handle);

            // Analytic batch bit-exact parity against `sample_lidar_heightmap_batch`.
            let cfg = LidarHeightmapCfg::default();
            let q0 = Quat::from_axis_angle(Vec3::EZ, 0.55);
            let q1 = Quat::IDENTITY;
            let p0 = Vec3::new(0.2, -0.1, 0.12);
            let p1 = Vec3::new(-0.3, 0.4, 0.15);
            let a_poses = [
                p0.x(), p0.y(), p0.z(), q0.0[0], q0.0[1], q0.0[2], q0.0[3],
                p1.x(), p1.y(), p1.z(), q1.0[0], q1.0[1], q1.0[2], q1.0[3],
            ];
            let g0 = [0.04, -0.02, 0.01, 2.0, 1.5];
            let g1 = [0.0; 5];
            let mut geoms = [0.0; 10];
            geoms[0..5].copy_from_slice(&g0);
            geoms[5..10].copy_from_slice(&g1);
            let mut obs0 = [0.0; 16];
            obs0[4] = 0.06;
            obs0[5] = -0.5;
            obs0[6] = 0.0;
            obs0[7] = 8.0;
            let obs1 = [0.0; 16];
            let mut obs = [0.0; 32];
            obs[0..16].copy_from_slice(&obs0);
            obs[16..32].copy_from_slice(&obs1);
            let biases = [0.01, -0.005, 0.0, 0.0];

            let mut out_a = vec![0.0; 2 * cfg.rows * cfg.cols];
            assert_eq!(
                fg_lidar_sample_analytic_batch(
                    a_poses.as_ptr(),
                    geoms.as_ptr(),
                    obs.as_ptr(),
                    biases.as_ptr(),
                    2,
                    std::ptr::null(),
                    1,
                    42,
                    out_a.as_mut_ptr(),
                    out_a.len(),
                ),
                0
            );
            let ref_a = sample_lidar_heightmap_batch(
                &cfg,
                &[(p0, q0), (p1, q1)],
                &[g0, g1],
                &[obs0, obs1],
                Some(&[[0.01, -0.005], [0.0, 0.0]]),
                true,
                42,
            );
            assert_eq!(out_a.len(), ref_a.len());
            for i in 0..out_a.len() {
                assert_eq!(out_a[i].to_bits(), ref_a[i].to_bits());
            }

            // Null optional bias, short capacity & n_envs == 0 paths.
            assert_ne!(
                fg_lidar_sample_analytic_batch(
                    a_poses.as_ptr(),
                    geoms.as_ptr(),
                    obs.as_ptr(),
                    std::ptr::null(),
                    2,
                    std::ptr::null(),
                    0,
                    0,
                    out_a.as_mut_ptr(),
                    out_a.len() - 1,
                ),
                0
            );
            assert_eq!(
                fg_lidar_sample_analytic_batch(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null_mut(),
                    0,
                ),
                0
            );
            assert_eq!(
                fg_lidar_sample_analytic_batch(
                    a_poses.as_ptr(),
                    geoms.as_ptr(),
                    obs.as_ptr(),
                    std::ptr::null(),
                    2,
                    std::ptr::null(),
                    0,
                    0,
                    out_a.as_mut_ptr(),
                    out_a.len(),
                ),
                0
            );
            assert_ne!(
                fg_lidar_sample_analytic_batch(
                    bad_quat.as_ptr(),
                    geoms.as_ptr(),
                    obs.as_ptr(),
                    std::ptr::null(),
                    1,
                    std::ptr::null(),
                    0,
                    0,
                    out_a.as_mut_ptr(),
                    out_a.len(),
                ),
                0
            );
        }
    }

    #[test]
    fn test_visuotactile_eval_bvh_json() {
        unsafe {
            let plane_v = [
                -0.05, -0.05, -0.0015,
                0.05, -0.05, -0.0015,
                0.05, 0.05, -0.0015,
                -0.05, 0.05, -0.0015,
            ];
            let plane_f = [0u32, 2, 1, 0, 3, 2];
            let bvh = fg_bvh_create(plane_v.as_ptr(), 4, plane_f.as_ptr(), 2);
            assert!(!bvh.is_null());

            let req_static = CString::new(
                serde_json::json!({
                    "cfg": {
                        "width": 16,
                        "height": 16,
                        "marker_rows": 4,
                        "marker_cols": 4
                    },
                    "sensor_pos": [0.0, 0.0, 0.0],
                    "sensor_quat_xyzw": [0.0, 0.0, 0.0, 1.0]
                })
                .to_string(),
            )
            .unwrap();
            let txt_static = take_c_string(fg_visuotactile_eval_bvh_json(bvh, req_static.as_ptr()));
            let r_static: VisuotactileReading = serde_json::from_str(&txt_static).unwrap();
            assert!((r_static.max_depth - 0.0015).abs() < 1e-6);
            assert!(r_static.total_normal_force > 0.0);
            assert!(r_static.total_shear_force[0].abs() < 1e-11);
            assert!(r_static.total_shear_force[1].abs() < 1e-11);
            assert_eq!(r_static.marker_disp.len(), 16);

            // Parity check with direct Rust call + tangential slip.
            let cfg = VisuotactileCfg {
                width: 16,
                height: 16,
                marker_rows: 4,
                marker_cols: 4,
                ..VisuotactileCfg::default()
            };
            let motion = TactileMotion {
                obj_lin_vel: Vec3::new(0.05, 0.0, 0.0),
                ..TactileMotion::default()
            };
            let ref_reading =
                fg_solver::eval_visuotactile_pad_mesh(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion, &(*bvh).bvh);
            let req_slip = CString::new(
                serde_json::json!({
                    "cfg": cfg,
                    "sensor_pos": [0.0, 0.0, 0.0],
                    "sensor_quat": [0.0, 0.0, 0.0, 1.0],
                    "motion": motion
                })
                .to_string(),
            )
            .unwrap();
            let txt_slip = take_c_string(fg_visuotactile_eval_bvh_json(bvh, req_slip.as_ptr()));
            let r_slip: VisuotactileReading = serde_json::from_str(&txt_slip).unwrap();
            assert!((r_slip.total_normal_force - ref_reading.total_normal_force).abs() < 1e-12);
            assert!((r_slip.total_shear_force[0] - ref_reading.total_shear_force[0]).abs() < 1e-12);
            assert!(r_slip.total_shear_force[0] > 0.0);
            assert!(r_slip.slip_ratio > 0.0);

            // Error paths.
            assert!(fg_visuotactile_eval_bvh_json(std::ptr::null(), req_static.as_ptr()).is_null());
            assert!(fg_visuotactile_eval_bvh_json(bvh, std::ptr::null()).is_null());
            let bad_q = CString::new(r#"{"sensor_quat_xyzw":[0,0,0,0]}"#).unwrap();
            assert!(fg_visuotactile_eval_bvh_json(bvh, bad_q.as_ptr()).is_null());
            let bad_gel = CString::new(r#"{"cfg":{"gel_thickness_m":-0.001}}"#).unwrap();
            assert!(fg_visuotactile_eval_bvh_json(bvh, bad_gel.as_ptr()).is_null());
            let bad_json = CString::new("{invalid").unwrap();
            assert!(fg_visuotactile_eval_bvh_json(bvh, bad_json.as_ptr()).is_null());

            fg_bvh_free(bvh);
        }
    }

    #[test]
    fn test_core_v4_abi_alignment_bldc_and_budget_guards() {
        unsafe {
            // Unaligned f64 and u32 pointers rejected cleanly (no UB).
            let raw_buf = [0u8; 256];
            let unaligned_f64 = raw_buf.as_ptr().add(1) as *const f64;
            let unaligned_u32 = raw_buf.as_ptr().add(1) as *const u32;
            let ok_v = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            let ok_t = [0u32, 1, 2];
            assert!(fg_bvh_create(unaligned_f64, 3, ok_t.as_ptr(), 1).is_null());
            assert!(last_err_string().contains("unaligned"));
            assert!(fg_bvh_create(ok_v.as_ptr(), 3, unaligned_u32, 1).is_null());
            assert!(last_err_string().contains("unaligned"));

            let mut out_raw = [0u8; 128];
            let unaligned_out = out_raw.as_mut_ptr().add(1) as *mut f64;
            let poses = [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0];
            let geoms = [0.0; 5];
            let obs = [0.0; 16];
            let cfg_1x1 = CString::new(r#"{"rows":1,"cols":1}"#).unwrap();
            assert_ne!(
                fg_lidar_sample_analytic_batch(
                    poses.as_ptr(),
                    geoms.as_ptr(),
                    obs.as_ptr(),
                    std::ptr::null(),
                    1,
                    cfg_1x1.as_ptr(),
                    0,
                    0,
                    unaligned_out,
                    1,
                ),
                0
            );
            assert!(last_err_string().contains("unaligned"));

            // Misaligned handle pointer rejected cleanly by fg_bvh_free.
            fg_bvh_free(raw_buf.as_ptr().add(1) as *mut FgTriMeshBvhHandle);
            assert!(last_err_string().contains("misaligned"));

            // BLDC pure torque-control semantics: +1 N*m -> positive torque, -1 N*m -> negative torque.
            let model = ElectroMechModel::new(ElectroMechActuatorCfg {
                backlash_rad: 0.0,
                tau_coulomb: 0.0,
                tau_static: 0.0,
                viscous: 0.0,
                ..ElectroMechActuatorCfg::default()
            });
            let st0 = model.reset_state();
            let req_bldc = CString::new(
                serde_json::json!({
                    "cfg": model.cfg(),
                    "states": [st0.clone(), st0],
                    "tau_des": [1.0, -1.0],
                    "q_joint": [0.5, -0.5],
                    "qd_joint": [0.0, 0.0],
                    "dt": 0.002
                })
                .to_string(),
            )
            .unwrap();
            let resp_txt = take_c_string(fg_electromech_step_batch_json(req_bldc.as_ptr()));
            let resp: serde_json::Value = serde_json::from_str(&resp_txt).unwrap();
            let t_pos = resp["outputs"][0]["tau_motor"].as_f64().unwrap();
            let t_neg = resp["outputs"][1]["tau_motor"].as_f64().unwrap();
            assert!(t_pos > 0.5 && t_pos < 1.5, "expected ~+1 N*m, got {t_pos}");
            assert!(t_neg < -0.5 && t_neg > -1.5, "expected ~-1 N*m, got {t_neg}");

            // Mismatched BLDC batch lengths return null + descriptive error (no panic).
            let bad_bldc = CString::new(
                serde_json::json!({
                    "states": [st0],
                    "tau_des": [1.0, 2.0],
                    "q_joint": [0.0],
                    "qd_joint": [0.0],
                    "dt": 0.002
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_electromech_step_batch_json(bad_bldc.as_ptr()).is_null());
            assert!(last_err_string().contains("tau_des length 2 != states length 1"));

            // Mesh decompose rejects OOB face index and huge resolution cleanly.
            let bad_face = CString::new(
                serde_json::json!({
                    "vertices": [[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],
                    "faces": [[0, 1, 99]]
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_mesh_decompose_json(bad_face.as_ptr()).is_null());
            assert!(last_err_string().contains("out of bounds"));

            let huge_res_cfg = MeshDecompConfig {
                resolution: 10000,
                ..MeshDecompConfig::default()
            };
            let huge_res = CString::new(
                serde_json::json!({
                    "vertices": [[0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],
                    "faces": [[0, 1, 2]],
                    "config": huge_res_cfg
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_mesh_decompose_json(huge_res.as_ptr()).is_null());
            let err_res = last_err_string();
            assert!(err_res.contains("budget"), "unexpected error: {err_res}");

            // Visuotactile rejects huge pixel/marker counts cleanly.
            let bvh = fg_bvh_create(ok_v.as_ptr(), 3, ok_t.as_ptr(), 1);
            assert!(!bvh.is_null());
            let huge_tac = CString::new(
                serde_json::json!({
                    "cfg": { "width": 10000, "height": 10000 }
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_visuotactile_eval_bvh_json(bvh, huge_tac.as_ptr()).is_null());
            let err_tac = last_err_string();
            assert!(err_tac.contains("budget"), "unexpected error: {err_tac}");
            fg_bvh_free(bvh);
        }
    }

    #[test]
    fn test_gltf_glb_and_usda_file_loaders() {
        let tmp = TempTestDir::new("asset_files");
        let gltf_text = minimal_triangle_gltf_json();
        let gltf_path = tmp.0.join("tri.gltf");
        std::fs::write(&gltf_path, &gltf_text).unwrap();

        let parsed = parse_gltf_json_str(&gltf_text).unwrap();
        let glb_bytes = encode_glb_bytes(&parsed, true).unwrap();
        let glb_path = tmp.0.join("tri.glb");
        std::fs::write(&glb_path, &glb_bytes).unwrap();

        let usda_text = "#usda 1.0\n(\n    upAxis = \"Z\"\n)\ndef Xform \"Root\" {\n    def Sphere \"Ball\" (prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]) {\n        double radius = 0.1\n        float physics:mass = 1.0\n    }\n}\n";
        let usda_path = tmp.0.join("ball.usda");
        std::fs::write(&usda_path, usda_text).unwrap();

        let usdc_path = tmp.0.join("binary.usdc");
        std::fs::write(&usdc_path, b"PXR-USDC\x00\x00\x00\x00").unwrap();

        unsafe {
            // Null / empty / missing error paths.
            assert!(fg_gltf_load_file_to_graph_json(std::ptr::null()).is_null());
            assert!(fg_usda_load_file_to_graph_json(std::ptr::null()).is_null());
            let empty_p = CString::new("   ").unwrap();
            assert!(fg_gltf_load_file_to_graph_json(empty_p.as_ptr()).is_null());
            assert!(fg_usda_load_file_to_graph_json(empty_p.as_ptr()).is_null());
            let missing_p = CString::new(tmp.0.join("does_not_exist.glb").to_str().unwrap()).unwrap();
            assert!(fg_gltf_load_file_to_graph_json(missing_p.as_ptr()).is_null());
            let missing_u = CString::new(tmp.0.join("does_not_exist.usda").to_str().unwrap()).unwrap();
            assert!(fg_usda_load_file_to_graph_json(missing_u.as_ptr()).is_null());

            // Valid .gltf load.
            let c_gltf = CString::new(gltf_path.to_str().unwrap()).unwrap();
            let g_gltf: RigidFlexGraph =
                serde_json::from_str(&take_c_string(fg_gltf_load_file_to_graph_json(c_gltf.as_ptr())))
                    .unwrap();
            assert_eq!(g_gltf.bodies.len(), 1);
            assert_eq!(g_gltf.mesh_colliders.len(), 1);

            // Valid .glb load.
            let c_glb = CString::new(glb_path.to_str().unwrap()).unwrap();
            let g_glb: RigidFlexGraph =
                serde_json::from_str(&take_c_string(fg_gltf_load_file_to_graph_json(c_glb.as_ptr())))
                    .unwrap();
            assert_eq!(g_glb.bodies.len(), 1);
            assert_eq!(g_glb.mesh_colliders.len(), 1);

            // Valid .usda load.
            let c_usda = CString::new(usda_path.to_str().unwrap()).unwrap();
            let g_usda: RigidFlexGraph =
                serde_json::from_str(&take_c_string(fg_usda_load_file_to_graph_json(c_usda.as_ptr())))
                    .unwrap();
            assert_eq!(g_usda.bodies.len(), 1);

            // Binary .usdc rejected cleanly.
            let c_usdc = CString::new(usdc_path.to_str().unwrap()).unwrap();
            assert!(fg_usda_load_file_to_graph_json(c_usdc.as_ptr()).is_null());
            assert!(!last_err_string().is_empty());
        }
    }

    #[test]
    fn test_sim_state_validate_bytes() {
        let model = SceneModelRs {
            name: "go2_ffi_state_test".into(),
            articulations: vec![build_go2_tree_rs(25.0, 0.5, 0.85)],
            ..SceneModelRs::default()
        };
        model.validate().unwrap();
        let state = SimStateRs::allocate_for_model(&model);
        let raw = state.to_bytes();
        let c_model = CString::new(model.to_json().unwrap()).unwrap();

        let empty_model_bytes = SimStateRs::allocate_for_model(&SceneModelRs::default()).to_bytes();

        let mut bad_magic = raw.clone();
        bad_magic[0] = b'X';

        let mut nan_state = state.clone();
        nan_state.qd[0] = f64::NAN;
        let nan_bytes = nan_state.to_bytes();

        let mut bad_quat_state = state;
        bad_quat_state.body_xquat[0] = [0.0, 0.0, 0.0, 2.0];
        let bad_quat_bytes = bad_quat_state.to_bytes();

        unsafe {
            assert_eq!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), raw.as_ptr(), raw.len()),
                0,
                "{}",
                last_err_string()
            );
            assert_ne!(
                fg_sim_state_validate_bytes(std::ptr::null(), raw.as_ptr(), raw.len()),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), std::ptr::null(), 0),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), raw.as_ptr(), 0),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), raw.as_ptr(), usize::MAX),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), raw.as_ptr(), raw.len() - 8),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), bad_magic.as_ptr(), bad_magic.len()),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(
                    c_model.as_ptr(),
                    empty_model_bytes.as_ptr(),
                    empty_model_bytes.len(),
                ),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(c_model.as_ptr(), nan_bytes.as_ptr(), nan_bytes.len()),
                0
            );
            assert_ne!(
                fg_sim_state_validate_bytes(
                    c_model.as_ptr(),
                    bad_quat_bytes.as_ptr(),
                    bad_quat_bytes.len(),
                ),
                0
            );
        }
    }
}
