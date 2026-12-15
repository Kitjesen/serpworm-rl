//! Phase-6 Rust Core C-ABI Exports for `fg-ffi`:
//! 1. Native Rust Zero-Fill Branching Sparse $L^T D L$ Topology Compiler (`fg_topo_*`)
//! 2. Native Rust FP64/FP32 Featherstone Solver & Rayon Multi-Env Batch Pool (`fg_fs_*`)
//! 3. Native Rust Zero-`nvcc` Dynamic NVRTC + CUDA Driver API (`fg_nvrtc_*`, `fg_bytes_free`)

use super::{
    build_world_sdf_from_spec, checked_f64_mut_slice, checked_f64_slice, ffi_catch, ffi_catch_ptr,
    FfiSdfWorldSpec,
};
use fg_sdf::{SdfField, WorldSdf};
use fg_solver::{
    compile_articulation_topology, probe_nvrtc_cuda, ArticulationTreeRs, CudaModule,
    FeatherstoneBatchPool, FeatherstoneBatchPoolF32, FeatherstoneConfig, FeatherstoneSolver,
    FeatherstoneSolverF32, FeatherstoneStepDiag, GraphTopologyInput, NvrtcCudaRuntime,
};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Arc;

// ============================================================================
// C-ABI Structs & Helpers
// ============================================================================

/// Dimensions of a Rust Featherstone solver handle.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgFsDims {
    pub n_bodies: u32,
    pub n_q: u32,
    pub n_v: u32,
    pub n_act: u32,
    pub n_feet: u32,
    pub n_colliders: u32,
    pub nnz_ltdl: u32,
    pub is_f32: u32,
}

/// Step summary diagnostics returned by `fg_fs_step`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FgFsStepDiag {
    pub active_contacts: usize,
    pub warm_start_hits: usize,
    pub max_penetration_m: f64,
    pub total_normal_impulse: f64,
}

impl From<FeatherstoneStepDiag> for FgFsStepDiag {
    fn from(d: FeatherstoneStepDiag) -> Self {
        Self {
            active_contacts: d.active_contacts,
            warm_start_hits: d.warm_start_hits,
            max_penetration_m: d.max_penetration_m,
            total_normal_impulse: d.total_normal_impulse,
        }
    }
}

enum FsSolverInner {
    F64(Box<FeatherstoneSolver>),
    F32(Box<FeatherstoneSolverF32>),
}

/// Opaque single-env Featherstone solver handle (`FP64` or `FP32`).
pub struct FgFsHandle {
    inner: FsSolverInner,
}

enum FsBatchInner {
    F64(Box<FeatherstoneBatchPool>),
    F32(Box<FeatherstoneBatchPoolF32>),
}

/// Opaque Rayon multi-env parallel Featherstone batch handle (`FP64` or `FP32`).
pub struct FgFsBatchHandle {
    inner: FsBatchInner,
}

/// Opaque CUDA module loaded via pure-Rust `cuModuleLoadData`.
pub struct FgCudaModuleHandle {
    runtime: NvrtcCudaRuntime,
    module: CudaModule,
}

unsafe fn opt_cstr_to_str<'a>(ptr: *const c_char) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|e| format!("invalid UTF-8 string argument: {e}"))
}

fn parse_tree_or_graph_json(raw: &str) -> Result<ArticulationTreeRs, String> {
    if let Ok(tree) = serde_json::from_str::<ArticulationTreeRs>(raw) {
        return Ok(tree);
    }
    let graph_in: GraphTopologyInput = serde_json::from_str(raw)
        .map_err(|e| format!("invalid ArticulationTreeRs or GraphTopologyInput JSON: {e}"))?;
    compile_articulation_topology(&graph_in)
}

fn parse_world_sdf_opt(raw_opt: Option<&str>) -> Result<Arc<dyn SdfField>, String> {
    match raw_opt {
        Some(s) if !s.trim().is_empty() => {
            let spec: FfiSdfWorldSpec = serde_json::from_str(s)
                .map_err(|e| format!("invalid world_sdf_json: {e}"))?;
            let w = build_world_sdf_from_spec(&spec)?;
            Ok(Arc::new(w))
        }
        _ => Ok(Arc::new(WorldSdf::flat_ground())),
    }
}

fn parse_fs_config_opt(raw_opt: Option<&str>) -> Result<FeatherstoneConfig, String> {
    match raw_opt {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("invalid FeatherstoneConfig JSON: {e}"))
        }
        _ => Ok(FeatherstoneConfig::default()),
    }
}

fn parse_search_dirs_opt(raw_opt: Option<&str>) -> Result<Vec<PathBuf>, String> {
    match raw_opt {
        Some(s) if !s.trim().is_empty() => {
            let items: Vec<String> = serde_json::from_str(s)
                .map_err(|e| format!("invalid extra_search_dirs_json: {e}"))?;
            Ok(items.into_iter().map(PathBuf::from).collect())
        }
        _ => Ok(Vec::new()),
    }
}

fn string_into_c_char(s: String) -> Result<*mut c_char, String> {
    CString::new(s)
        .map(CString::into_raw)
        .map_err(|_| "serialized JSON contained interior NUL".to_string())
}

/// Free a raw byte buffer returned by `fg_nvrtc_compile_cached_json`.
#[no_mangle]
pub unsafe extern "C" fn fg_bytes_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice));
    }
}

// ============================================================================
// 1. Topology Compiler C-ABI
// ============================================================================

/// Compile a `GraphTopologyInput` JSON string into `ArticulationTreeRs` JSON (free with `fg_string_free`).
#[no_mangle]
pub unsafe extern "C" fn fg_topo_compile_json(graph_topo_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_topo_compile_json", || {
        let raw = opt_cstr_to_str(graph_topo_json)?
            .ok_or_else(|| "graph_topo_json pointer is null".to_string())?;
        let graph_in: GraphTopologyInput = serde_json::from_str(raw)
            .map_err(|e| format!("failed to parse GraphTopologyInput JSON: {e}"))?;
        let tree = compile_articulation_topology(&graph_in)?;
        let json = serde_json::to_string(&tree)
            .map_err(|e| format!("failed to serialize ArticulationTreeRs: {e}"))?;
        string_into_c_char(json)
    })
}

// ============================================================================
// 2. Single-Env Rust Featherstone C-ABI
// ============================================================================

/// Create a native Rust Featherstone solver (`use_f32 != 0` selects FP32, `0` selects FP64).
#[no_mangle]
pub unsafe extern "C" fn fg_fs_create_from_json(
    tree_or_graph_json: *const c_char,
    world_sdf_json: *const c_char,
    config_json: *const c_char,
    use_f32: u8,
) -> *mut FgFsHandle {
    ffi_catch_ptr("fg_fs_create_from_json", || {
        let raw_tree = opt_cstr_to_str(tree_or_graph_json)?
            .ok_or_else(|| "tree_or_graph_json pointer is null".to_string())?;
        let tree = Arc::new(parse_tree_or_graph_json(raw_tree)?);
        let world = parse_world_sdf_opt(opt_cstr_to_str(world_sdf_json)?)?;
        let cfg = parse_fs_config_opt(opt_cstr_to_str(config_json)?)?;
        let inner = if use_f32 != 0 {
            FsSolverInner::F32(Box::new(FeatherstoneSolverF32::new(tree, world, cfg)?))
        } else {
            FsSolverInner::F64(Box::new(FeatherstoneSolver::new(tree, world, cfg)?))
        };
        Ok(Box::into_raw(Box::new(FgFsHandle { inner })))
    })
}

/// Destroy a native Rust Featherstone solver handle.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_free(handle: *mut FgFsHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

fn fill_dims(tree: &ArticulationTreeRs, is_f32: bool) -> FgFsDims {
    FgFsDims {
        n_bodies: tree.n_bodies as u32,
        n_q: tree.n_q as u32,
        n_v: tree.n_v as u32,
        n_act: tree.n_act as u32,
        n_feet: tree.n_feet as u32,
        n_colliders: tree.n_colliders as u32,
        nnz_ltdl: tree.ltdl_pairs.len() as u32,
        is_f32: u32::from(is_f32),
    }
}

/// Query dimensions of a Featherstone solver handle.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_dims(handle: *const FgFsHandle, out_dims: *mut FgFsDims) -> c_int {
    ffi_catch("fg_fs_dims", || {
        if handle.is_null() || out_dims.is_null() {
            return Err("null handle or out_dims pointer".into());
        }
        let h = &*handle;
        *out_dims = match &h.inner {
            FsSolverInner::F64(s) => fill_dims(&s.tree, false),
            FsSolverInner::F32(s) => fill_dims(&s.tree, true),
        };
        Ok(())
    })
}

/// Reset a Featherstone solver handle to default configuration and clear warm-start cache.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_reset(handle: *mut FgFsHandle) -> c_int {
    ffi_catch("fg_fs_reset", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        match &mut (*handle).inner {
            FsSolverInner::F64(s) => s.reset(),
            FsSolverInner::F32(s) => s.reset(),
        }
        Ok(())
    })
}

/// Set generalized state `(q, qd)` on a Featherstone solver handle.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_set_state(
    handle: *mut FgFsHandle,
    q_ptr: *const f64,
    n_q: usize,
    qd_ptr: *const f64,
    n_v: usize,
) -> c_int {
    ffi_catch("fg_fs_set_state", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        let q = checked_f64_slice(q_ptr, n_q, "q")?;
        let qd = checked_f64_slice(qd_ptr, n_v, "qd")?;
        match &mut (*handle).inner {
            FsSolverInner::F64(s) => s.set_state_f64(q, qd),
            FsSolverInner::F32(s) => s.set_state_f64(q, qd),
        }
    })
}

/// Set actuator position targets on a Featherstone solver handle.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_set_targets(
    handle: *mut FgFsHandle,
    tgt_ptr: *const f64,
    n_act: usize,
) -> c_int {
    ffi_catch("fg_fs_set_targets", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        let tgts = checked_f64_slice(tgt_ptr, n_act, "targets")?;
        match &mut (*handle).inner {
            FsSolverInner::F64(s) => s.set_targets_f64(tgts),
            FsSolverInner::F32(s) => s.set_targets_f64(tgts),
        }
        Ok(())
    })
}

/// Set domain-randomization scale multipliers `(mass, mu, kp, kd)`.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_set_scales(
    handle: *mut FgFsHandle,
    mass_scale: f64,
    mu_scale: f64,
    kp_scale: f64,
    kd_scale: f64,
) -> c_int {
    ffi_catch("fg_fs_set_scales", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        if !(mass_scale.is_finite()
            && mu_scale.is_finite()
            && kp_scale.is_finite()
            && kd_scale.is_finite())
        {
            return Err("non-finite scale parameter".into());
        }
        match &mut (*handle).inner {
            FsSolverInner::F64(s) => {
                s.mass_scale = mass_scale;
                s.mu_scale = mu_scale;
                s.kp_scale = kp_scale;
                s.kd_scale = kd_scale;
            }
            FsSolverInner::F32(s) => {
                s.mass_scale = mass_scale;
                s.mu_scale = mu_scale;
                s.kp_scale = kp_scale;
                s.kd_scale = kd_scale;
            }
        }
        Ok(())
    })
}

/// Step a Featherstone solver handle by `substeps` (`dt_override <= 0` uses config dt).
#[no_mangle]
pub unsafe extern "C" fn fg_fs_step(
    handle: *mut FgFsHandle,
    substeps: usize,
    dt_override: f64,
    out_diag: *mut FgFsStepDiag,
) -> c_int {
    ffi_catch("fg_fs_step", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        let dt_opt = if dt_override > 0.0 && dt_override.is_finite() {
            Some(dt_override)
        } else {
            None
        };
        let mut last = FeatherstoneStepDiag::default();
        match &mut (*handle).inner {
            FsSolverInner::F64(s) => {
                for _ in 0..substeps {
                    last = s.step_single(dt_opt)?;
                }
            }
            FsSolverInner::F32(s) => {
                for _ in 0..substeps {
                    last = s.step_single(dt_opt)?;
                }
            }
        }
        if !out_diag.is_null() {
            *out_diag = FgFsStepDiag::from(last);
        }
        Ok(())
    })
}

/// Read state & telemetry arrays from a Featherstone solver handle (any output pointer may be null).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_fs_get_state(
    handle: *const FgFsHandle,
    q_out: *mut f64,
    qd_out: *mut f64,
    x_graph_out: *mut f64,
    v_graph_out: *mut f64,
    foot_f_out: *mut f64,
    body_f_out: *mut f64,
    j_torq_out: *mut f64,
) -> c_int {
    ffi_catch("fg_fs_get_state", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        macro_rules! copy_state {
            ($s:expr) => {{
                let nb = $s.tree.n_bodies;
                let nq = $s.tree.n_q;
                let nv = $s.tree.n_v;
                let nf = $s.tree.n_feet;
                let na = $s.tree.n_act;
                if !q_out.is_null() {
                    $s.write_q_f64(checked_f64_mut_slice(q_out, nq, "q_out")?);
                }
                if !qd_out.is_null() {
                    $s.write_qd_f64(checked_f64_mut_slice(qd_out, nv, "qd_out")?);
                }
                if !x_graph_out.is_null() {
                    $s.write_x_graph_f64(checked_f64_mut_slice(x_graph_out, nb * 7, "x_graph_out")?);
                }
                if !v_graph_out.is_null() {
                    $s.write_v_graph_f64(checked_f64_mut_slice(v_graph_out, nb * 6, "v_graph_out")?);
                }
                if !foot_f_out.is_null() && nf > 0 {
                    let dst = checked_f64_mut_slice(foot_f_out, nf * 3, "foot_f_out")?;
                    for (i, f) in $s.foot_contact_forces.iter().enumerate() {
                        dst[3 * i] = f[0] as f64;
                        dst[3 * i + 1] = f[1] as f64;
                        dst[3 * i + 2] = f[2] as f64;
                    }
                }
                if !body_f_out.is_null() && nb > 0 {
                    let dst = checked_f64_mut_slice(body_f_out, nb * 3, "body_f_out")?;
                    for (i, f) in $s.body_contact_forces.iter().enumerate() {
                        dst[3 * i] = f[0] as f64;
                        dst[3 * i + 1] = f[1] as f64;
                        dst[3 * i + 2] = f[2] as f64;
                    }
                }
                if !j_torq_out.is_null() && na > 0 {
                    let dst = checked_f64_mut_slice(j_torq_out, na, "j_torq_out")?;
                    for (i, &t) in $s.joint_torque.iter().enumerate() {
                        dst[i] = t as f64;
                    }
                }
            }};
        }
        match &(*handle).inner {
            FsSolverInner::F64(s) => copy_state!(s),
            FsSolverInner::F32(s) => copy_state!(s),
        }
        Ok(())
    })
}

/// Evaluate `(c_bias, M, L_vals, D_vec)` at current `(q, qd)` for numerical parity auditing.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_eval_dynamics(
    handle: *mut FgFsHandle,
    c_bias_out: *mut f64,
    m_mat_out: *mut f64,
    l_vals_out: *mut f64,
    d_vec_out: *mut f64,
) -> c_int {
    ffi_catch("fg_fs_eval_dynamics", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        let (c_bias, m_mat, l_vals, d_vec) = match &mut (*handle).inner {
            FsSolverInner::F64(s) => s.eval_dynamics_snapshot()?,
            FsSolverInner::F32(s) => s.eval_dynamics_snapshot()?,
        };
        if !c_bias_out.is_null() {
            checked_f64_mut_slice(c_bias_out, c_bias.len(), "c_bias_out")?
                .copy_from_slice(&c_bias);
        }
        if !m_mat_out.is_null() {
            checked_f64_mut_slice(m_mat_out, m_mat.len(), "m_mat_out")?.copy_from_slice(&m_mat);
        }
        if !l_vals_out.is_null() && !l_vals.is_empty() {
            checked_f64_mut_slice(l_vals_out, l_vals.len(), "l_vals_out")?
                .copy_from_slice(&l_vals);
        }
        if !d_vec_out.is_null() {
            checked_f64_mut_slice(d_vec_out, d_vec.len(), "d_vec_out")?.copy_from_slice(&d_vec);
        }
        Ok(())
    })
}

// ============================================================================
// 3. Rayon Parallel Multi-Env Featherstone Batch Pool C-ABI
// ============================================================================

/// Create a Rayon multi-env parallel Featherstone batch pool.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_batch_create_from_json(
    tree_or_graph_json: *const c_char,
    world_sdf_json: *const c_char,
    config_json: *const c_char,
    n_envs: usize,
    use_f32: u8,
) -> *mut FgFsBatchHandle {
    ffi_catch_ptr("fg_fs_batch_create_from_json", || {
        let raw_tree = opt_cstr_to_str(tree_or_graph_json)?
            .ok_or_else(|| "tree_or_graph_json pointer is null".to_string())?;
        let tree = Arc::new(parse_tree_or_graph_json(raw_tree)?);
        let world = parse_world_sdf_opt(opt_cstr_to_str(world_sdf_json)?)?;
        let cfg = parse_fs_config_opt(opt_cstr_to_str(config_json)?)?;
        let inner = if use_f32 != 0 {
            FsBatchInner::F32(Box::new(FeatherstoneBatchPoolF32::new(
                tree, world, cfg, n_envs,
            )?))
        } else {
            FsBatchInner::F64(Box::new(FeatherstoneBatchPool::new(
                tree, world, cfg, n_envs,
            )?))
        };
        Ok(Box::into_raw(Box::new(FgFsBatchHandle { inner })))
    })
}

/// Destroy a Rayon Featherstone batch pool handle.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_batch_free(handle: *mut FgFsBatchHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Query batch size and per-env dimensions.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_batch_dims(
    handle: *const FgFsBatchHandle,
    out_batch_size: *mut usize,
    out_dims: *mut FgFsDims,
) -> c_int {
    ffi_catch("fg_fs_batch_dims", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        let (bsz, dims) = match &(*handle).inner {
            FsBatchInner::F64(p) => (p.batch_size(), fill_dims(&p.tree, false)),
            FsBatchInner::F32(p) => (p.batch_size(), fill_dims(&p.tree, true)),
        };
        if !out_batch_size.is_null() {
            *out_batch_size = bsz;
        }
        if !out_dims.is_null() {
            *out_dims = dims;
        }
        Ok(())
    })
}

/// Selectively reset environments in parallel where `mask[i] != 0`.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_batch_reset_mask(
    handle: *mut FgFsBatchHandle,
    mask_ptr: *const u8,
    mask_len: usize,
) -> c_int {
    ffi_catch("fg_fs_batch_reset_mask", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        if mask_ptr.is_null() && mask_len > 0 {
            return Err("null mask_ptr with non-zero length".into());
        }
        let mask = if mask_len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(mask_ptr, mask_len)
        };
        match &mut (*handle).inner {
            FsBatchInner::F64(p) => p.reset_mask(mask),
            FsBatchInner::F32(p) => p.reset_mask(mask),
        }
        Ok(())
    })
}

/// Set `(q, qd)` states across all `batch_size` environments.
#[no_mangle]
pub unsafe extern "C" fn fg_fs_batch_set_states(
    handle: *mut FgFsBatchHandle,
    q_ptr: *const f64,
    qd_ptr: *const f64,
) -> c_int {
    ffi_catch("fg_fs_batch_set_states", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        macro_rules! set_all {
            ($p:expr) => {{
                let bsz = $p.batch_size();
                let nq = $p.tree.n_q;
                let nv = $p.tree.n_v;
                let qs = checked_f64_slice(q_ptr, bsz * nq, "q_batch")?;
                let qds = checked_f64_slice(qd_ptr, bsz * nv, "qd_batch")?;
                for (i, env) in $p.envs.iter_mut().enumerate() {
                    env.set_state_f64(&qs[i * nq..(i + 1) * nq], &qds[i * nv..(i + 1) * nv])?;
                }
            }};
        }
        match &mut (*handle).inner {
            FsBatchInner::F64(p) => set_all!(p),
            FsBatchInner::F32(p) => set_all!(p),
        }
        Ok(())
    })
}

/// Step all environments in parallel via Rayon and gather optional `(q, qd, x_graph)` buffers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_fs_batch_step_parallel(
    handle: *mut FgFsBatchHandle,
    targets_ptr: *const f64,
    targets_len: usize,
    substeps: usize,
    q_out: *mut f64,
    qd_out: *mut f64,
    x_graph_out: *mut f64,
) -> c_int {
    ffi_catch("fg_fs_batch_step_parallel", || {
        if handle.is_null() {
            return Err("null handle".into());
        }
        let tgts_opt = if !targets_ptr.is_null() && targets_len > 0 {
            Some(checked_f64_slice(targets_ptr, targets_len, "targets")?)
        } else {
            None
        };
        macro_rules! run_pool {
            ($p:expr) => {{
                $p.step_batch_parallel(tgts_opt, substeps)?;
                let bsz = $p.batch_size();
                let nq = $p.tree.n_q;
                let nv = $p.tree.n_v;
                let nb = $p.tree.n_bodies;
                if !q_out.is_null() && !qd_out.is_null() {
                    let q_buf = checked_f64_mut_slice(q_out, bsz * nq, "q_out")?;
                    let qd_buf = checked_f64_mut_slice(qd_out, bsz * nv, "qd_out")?;
                    $p.write_states_f64(q_buf, qd_buf);
                } else if !q_out.is_null() {
                    let q_buf = checked_f64_mut_slice(q_out, bsz * nq, "q_out")?;
                    for (i, env) in $p.envs.iter().enumerate() {
                        env.write_q_f64(&mut q_buf[i * nq..(i + 1) * nq]);
                    }
                } else if !qd_out.is_null() {
                    let qd_buf = checked_f64_mut_slice(qd_out, bsz * nv, "qd_out")?;
                    for (i, env) in $p.envs.iter().enumerate() {
                        env.write_qd_f64(&mut qd_buf[i * nv..(i + 1) * nv]);
                    }
                }
                if !x_graph_out.is_null() {
                    let x_buf = checked_f64_mut_slice(x_graph_out, bsz * nb * 7, "x_graph_out")?;
                    $p.write_x_graph_f64(x_buf);
                }
            }};
        }
        match &mut (*handle).inner {
            FsBatchInner::F64(p) => run_pool!(p),
            FsBatchInner::F32(p) => run_pool!(p),
        }
        Ok(())
    })
}

// ============================================================================
// 4. Native Rust Dynamic NVRTC + CUDA Driver API C-ABI
// ============================================================================

/// Probe GPU & NVRTC availability purely from Rust; returns `NvrtcDeviceInfo` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_nvrtc_probe_json(
    extra_search_dirs_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_nvrtc_probe_json", || {
        let dirs = parse_search_dirs_opt(opt_cstr_to_str(extra_search_dirs_json)?)?;
        let info = probe_nvrtc_cuda(&dirs)?;
        let json = serde_json::to_string(&info)
            .map_err(|e| format!("failed to serialize NvrtcDeviceInfo: {e}"))?;
        string_into_c_char(json)
    })
}

/// Compile CUDA C++ source via pure-Rust NVRTC + SHA-256 disk cache.
/// Returns `CompiledKernelArtifact` JSON (free with `fg_string_free`) and optionally writes
/// owned binary bytes to `out_bin_ptr`/`out_bin_len` (free with `fg_bytes_free`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_nvrtc_compile_cached_json(
    source: *const c_char,
    name: *const c_char,
    arch_override: *const c_char,
    flags_json: *const c_char,
    cache_dir: *const c_char,
    extra_search_dirs_json: *const c_char,
    use_cache: u8,
    out_bin_ptr: *mut *mut u8,
    out_bin_len: *mut usize,
) -> *mut c_char {
    ffi_catch_ptr("fg_nvrtc_compile_cached_json", || {
        let src = opt_cstr_to_str(source)?.ok_or_else(|| "source pointer is null".to_string())?;
        let nm = opt_cstr_to_str(name)?.ok_or_else(|| "name pointer is null".to_string())?;
        let arch = opt_cstr_to_str(arch_override)?;
        let flags_vec: Vec<String> = match opt_cstr_to_str(flags_json)? {
            Some(s) if !s.trim().is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("invalid flags_json: {e}"))?
            }
            _ => Vec::new(),
        };
        let flag_refs: Vec<&str> = flags_vec.iter().map(String::as_str).collect();
        let cdir = opt_cstr_to_str(cache_dir)?
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let dirs = parse_search_dirs_opt(opt_cstr_to_str(extra_search_dirs_json)?)?;

        let rt = NvrtcCudaRuntime::init(0, &dirs)?;
        let art = rt.compile_cached(
            src,
            nm,
            arch,
            &flag_refs,
            cdir.as_deref(),
            use_cache != 0,
        )?;
        let json = serde_json::to_string(&art)
            .map_err(|e| format!("failed to serialize CompiledKernelArtifact: {e}"))?;

        if !out_bin_ptr.is_null() && !out_bin_len.is_null() {
            let boxed = art.binary.into_boxed_slice();
            let len = boxed.len();
            let raw_ptr = Box::into_raw(boxed) as *mut u8;
            *out_bin_ptr = raw_ptr;
            *out_bin_len = len;
        }
        string_into_c_char(json)
    })
}

/// Run the live pure-Rust NVRTC + CUDA SAXPY self-test on GPU 0; returns `NvrtcSelfTestReport` JSON.
#[no_mangle]
pub unsafe extern "C" fn fg_nvrtc_run_selftest_json(
    n_elements: usize,
    cache_dir: *const c_char,
    extra_search_dirs_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_nvrtc_run_selftest_json", || {
        let cdir = opt_cstr_to_str(cache_dir)?
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let dirs = parse_search_dirs_opt(opt_cstr_to_str(extra_search_dirs_json)?)?;
        let rt = NvrtcCudaRuntime::init(0, &dirs)?;
        let rep = rt.run_saxpy_selftest(n_elements, cdir.as_deref())?;
        let json = serde_json::to_string(&rep)
            .map_err(|e| format!("failed to serialize NvrtcSelfTestReport: {e}"))?;
        string_into_c_char(json)
    })
}

/// Load a compiled CUBIN/PTX binary into the active CUDA context via pure-Rust `cuModuleLoadData`.
#[no_mangle]
pub unsafe extern "C" fn fg_nvrtc_module_load(
    binary_ptr: *const u8,
    binary_len: usize,
    extra_search_dirs_json: *const c_char,
) -> *mut FgCudaModuleHandle {
    ffi_catch_ptr("fg_nvrtc_module_load", || {
        if binary_ptr.is_null() || binary_len == 0 {
            return Err("empty binary buffer".into());
        }
        let dirs = parse_search_dirs_opt(opt_cstr_to_str(extra_search_dirs_json)?)?;
        let rt = NvrtcCudaRuntime::init(0, &dirs)?;
        let bytes = std::slice::from_raw_parts(binary_ptr, binary_len);
        let module = rt.load_module(bytes)?;
        Ok(Box::into_raw(Box::new(FgCudaModuleHandle {
            runtime: rt,
            module,
        })))
    })
}

/// Unload and free a CUDA module handle.
#[no_mangle]
pub unsafe extern "C" fn fg_nvrtc_module_free(handle: *mut FgCudaModuleHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Launch a kernel inside a Rust-loaded CUDA module on `stream_ptr` via `cuLaunchKernel`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_nvrtc_module_launch(
    handle: *mut FgCudaModuleHandle,
    fn_name: *const c_char,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    smem_bytes: u32,
    stream_ptr: *mut c_void,
    arg_ptrs: *mut *mut c_void,
    n_args: usize,
    sync: u8,
) -> c_int {
    ffi_catch("fg_nvrtc_module_launch", || {
        if handle.is_null() {
            return Err("null module handle".into());
        }
        let name = opt_cstr_to_str(fn_name)?
            .ok_or_else(|| "fn_name pointer is null".to_string())?;
        let h = &*handle;
        let func = h.module.get_function(name)?;
        let mut params: Vec<*mut c_void> = if n_args == 0 || arg_ptrs.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(arg_ptrs, n_args).to_vec()
        };
        h.runtime
            .launch_kernel(func, [gx, gy, gz], [bx, by, bz], smem_bytes, stream_ptr, &mut params)?;
        if sync != 0 {
            if stream_ptr.is_null() {
                h.runtime.synchronize()?;
            } else {
                h.runtime.synchronize_stream(stream_ptr)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fg_solver::build_go2_tree_rs;
    use std::ptr;

    #[test]
    fn test_ffi_featherstone_topo_single_and_batch_roundtrip() {
        let go2 = build_go2_tree_rs(25.0, 0.5, 1.0);
        let tree_json = CString::new(serde_json::to_string(&go2).unwrap()).unwrap();
        let cfg_json = CString::new(r#"{"dt":0.005,"pgs_iters":8,"warm_start_factor":0.8}"#).unwrap();

        let h = unsafe {
            fg_fs_create_from_json(tree_json.as_ptr(), ptr::null(), cfg_json.as_ptr(), 0)
        };
        assert!(!h.is_null());

        let mut dims = FgFsDims::default();
        assert_eq!(unsafe { fg_fs_dims(h, &mut dims) }, 0);
        assert_eq!(dims.n_bodies, 13);
        assert_eq!(dims.n_q, 19);
        assert_eq!(dims.n_v, 18);
        assert_eq!(dims.n_act, 12);
        assert_eq!(dims.nnz_ltdl, 99);

        let mut diag = FgFsStepDiag::default();
        assert_eq!(unsafe { fg_fs_step(h, 10, -1.0, &mut diag) }, 0);
        assert!(diag.active_contacts > 0);
        assert!(diag.warm_start_hits > 0);

        let mut q = vec![0.0; 19];
        let mut qd = vec![0.0; 18];
        assert_eq!(
            unsafe {
                fg_fs_get_state(
                    h,
                    q.as_mut_ptr(),
                    qd.as_mut_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            0
        );
        assert!(q[2] > 0.20 && q[2] < 0.45, "Go2 standing z={}", q[2]);

        let bh = unsafe {
            fg_fs_batch_create_from_json(tree_json.as_ptr(), ptr::null(), cfg_json.as_ptr(), 4, 0)
        };
        assert!(!bh.is_null());
        let mut qb = vec![0.0; 4 * 19];
        let mut qdb = vec![0.0; 4 * 18];
        assert_eq!(
            unsafe {
                fg_fs_batch_step_parallel(
                    bh,
                    ptr::null(),
                    0,
                    10,
                    qb.as_mut_ptr(),
                    qdb.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            0
        );
        assert_eq!(&qb[..19], &q[..]);

        unsafe {
            fg_fs_batch_free(bh);
            fg_fs_free(h);
        }
    }
}
