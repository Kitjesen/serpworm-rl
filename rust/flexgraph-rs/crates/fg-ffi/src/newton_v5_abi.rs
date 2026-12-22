//! C-ABI exports for FlexGraph-Newton v5:
//! - Multi-world CPU collision pipeline (`fg_newton_pipeline_collide_json`)
//! - Maximal-coordinate closed-loop Kamino Proximal-ADMM solver (`fg_newton_kamino_step_json`)
//! - Matrix-free implicit Newton-PCG MLS-MPM solver (`fg_newton_implicit_mpm_step_json`)
//! - Colored VBD Cosserat cable & cable-rigid solver (`fg_newton_vbd_cable_step_json`)
//! - Sequential coupled multi-physics step (`fg_newton_coupled_step_json`)
//! - Stateful coupled world handle lifecycle
//!   (`FgNewtonWorldHandle`, `fg_newton_world_{create_json,step,get_state_json,free}`)
//! - Wave 2 SerpWorm V2 native rig, differentiable physics, SysId, and GPU benchmark exports
//!   (`fg_newton_serpworm_v2_run_json`, `fg_newton_serpworm_v2_hetero_batch_json`,
//!    `fg_newton_diff_grad_json`, `fg_newton_sysid_fit_json`, `fg_newton_gpu_bench_json`)
//! - Wave 3 zero-copy world views/raw stepping, stateful vectorized `FgNewtonV2BatchHandle`,
//!   reverse-mode Kamino active-set adjoint VJP, and full GPU benchmark exports

use super::{
    checked_f64_mut_slice, checked_f64_slice, checked_mul_slice_len, clear_last_error,
    ensure_finite_scalar, ffi_catch_ptr, set_last_error,
};
use fg_contact::{
    CollisionFilter, CollisionPipeline, ContactsBuffer, PipelineCollider, PipelineMaterial,
};
use fg_math::{Quat, Se3, Vec3, Vec6};
use fg_solver::{
    compute_newton_trajectory_grad, kamino_active_set_adjoint_vjp, kamino_active_set_ift_grad,
    run_newton_gpu_benchmark, run_newton_gpu_full_benchmark, run_newton_gpu_v4_benchmark,
    run_serpworm_v2_hetero_batch, CoupledMultiSolver, ImplicitMpmConfig, ImplicitMpmSolverRs,
    KaminoConfig, KaminoSolverRs, NewtonControl, NewtonDiffParam, NewtonModel, NewtonSeriesLoss,
    NewtonSerpWormV2Config, NewtonSerpWormV2Rig, NewtonSolverSpec, NewtonState, NewtonStepStats,
    NewtonSysIdConfig, NewtonSysIdOptimizer, NewtonTrajectoryLoss, NewtonV2BatchEnv,
    NewtonV2StepTelemetry, NewtonV2TopoSummary, PhysicsSolver, VbdCableConfig, VbdUnifiedSolverRs,
};
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, CStr, CString};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

// Compile-time soundness assertions guaranteeing `Se3` == `[f64; 7]`, `Vec6` == `[f64; 6]`,
// and `Vec3` == `[f64; 3]` with zero padding for zero-copy `*const f64` views.
const _: () = {
    assert!(size_of::<Se3>() == 7 * size_of::<f64>());
    assert!(align_of::<Se3>() == align_of::<f64>());
    assert!(size_of::<Vec6>() == 6 * size_of::<f64>());
    assert!(align_of::<Vec6>() == align_of::<f64>());
    assert!(size_of::<Vec3>() == 3 * size_of::<f64>());
    assert!(align_of::<Vec3>() == align_of::<f64>());
};

const DEFAULT_CELL_SIZE: f64 = 0.25;
const MAX_NEWTON_FFI_STEPS: usize = 10_000;
const MAX_HETERO_BATCH_CONFIGS: usize = 64;
const MAX_V2_BATCH_ENVS: usize = 4096;
const MAX_GPU_BENCH_WORLDS: usize = 16_384;
const MAX_GPU_BENCH_PARTICLES: usize = 200_000;
const MAX_GPU_BENCH_CABLES: usize = 4096;
const MAX_GPU_BENCH_ITERS: usize = 1000;
const MAX_FFI_SUBSTEPS: usize = 256;
const MAX_FFI_SOLVER_ITERS: usize = 10_000;
const MAX_FFI_SYSID_ITERS: usize = 2_000;
const MAX_FFI_SYSID_PARAMS: usize = 256;
const MAX_FFI_CHECKPOINTS: usize = 10_000;
const MAX_FFI_WORLDS: usize = 16_384;
const MIN_QUAT_NORM_SQ: f64 = 1e-24;
const V2_ACT_DIM: usize = 17;
const V2_OBS_DIM: usize = 71;
const V2_TELE_DIM: usize = 8;

// ============================================================================
// C-String & Validation Helpers
// ============================================================================

fn default_n_worlds() -> usize {
    1
}

fn default_cell_size() -> f64 {
    DEFAULT_CELL_SIZE
}

fn default_steps() -> usize {
    1
}

fn default_diff_mode() -> String {
    "fd".to_string()
}

fn default_rel_eps() -> f64 {
    1e-4
}

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.0.iter().all(|x| x.is_finite())
}

fn validate_implicit_mpm_config(cfg: &ImplicitMpmConfig) -> Result<(), String> {
    cfg.validate()?;
    if cfg.substeps > MAX_FFI_SUBSTEPS {
        return Err(format!(
            "implicit_mpm.substeps ({}) exceeds MAX_FFI_SUBSTEPS ({MAX_FFI_SUBSTEPS})",
            cfg.substeps
        ));
    }
    if cfg.newton_iters > MAX_FFI_SOLVER_ITERS {
        return Err(format!(
            "implicit_mpm.newton_iters ({}) exceeds MAX_FFI_SOLVER_ITERS ({MAX_FFI_SOLVER_ITERS})",
            cfg.newton_iters
        ));
    }
    if cfg.pcg_iters > MAX_FFI_SOLVER_ITERS {
        return Err(format!(
            "implicit_mpm.pcg_iters ({}) exceeds MAX_FFI_SOLVER_ITERS ({MAX_FFI_SOLVER_ITERS})",
            cfg.pcg_iters
        ));
    }
    Ok(())
}

fn validate_solver_spec(spec: &NewtonSolverSpec) -> Result<(), String> {
    validate_cell_size(spec.cell_size)?;
    if let Some(ref cfg) = spec.kamino {
        validate_kamino_config(cfg)?;
    }
    if let Some(ref cfg) = spec.implicit_mpm {
        validate_implicit_mpm_config(cfg)?;
    }
    if let Some(ref cfg) = spec.vbd_cable {
        validate_vbd_config(cfg)?;
    }
    Ok(())
}

fn validate_loss_spec(loss: &NewtonTrajectoryLoss) -> Result<(), String> {
    for (name, w) in [
        ("loss.w_body_pos", loss.w_body_pos),
        ("loss.w_body_vel", loss.w_body_vel),
        ("loss.w_cable_pos", loss.w_cable_pos),
        ("loss.w_mpm_com", loss.w_mpm_com),
    ] {
        ensure_finite_scalar(w, name)?;
    }
    for (i, &(_, p)) in loss.body_pos_targets.iter().enumerate() {
        if !vec3_is_finite(p) {
            return Err(format!("loss.body_pos_targets[{i}] contains non-finite value"));
        }
    }
    for (i, &(_, v)) in loss.body_vel_targets.iter().enumerate() {
        if !vec3_is_finite(v) {
            return Err(format!("loss.body_vel_targets[{i}] contains non-finite value"));
        }
    }
    for (i, &(_, p)) in loss.cable_pos_targets.iter().enumerate() {
        if !vec3_is_finite(p) {
            return Err(format!("loss.cable_pos_targets[{i}] contains non-finite value"));
        }
    }
    if let Some(com) = loss.mpm_com_target {
        if !vec3_is_finite(com) {
            return Err("loss.mpm_com_target contains non-finite value".to_string());
        }
    }
    Ok(())
}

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

fn cstring_raw(s: String) -> Result<*mut c_char, String> {
    CString::new(s)
        .map(CString::into_raw)
        .map_err(|e| format!("NUL byte in serialized output: {e}"))
}

fn to_json_cstr<T: Serialize>(value: &T) -> Result<*mut c_char, String> {
    let out = serde_json::to_string(value).map_err(|e| e.to_string())?;
    cstring_raw(out)
}

unsafe fn ensure_handle_ref<'a>(
    handle: *const FgNewtonWorldHandle,
    fn_name: &str,
) -> Result<&'a FgNewtonWorldHandle, String> {
    if handle.is_null() {
        return Err(format!("{fn_name}: handle pointer is null"));
    }
    if !handle.is_aligned() {
        return Err(format!(
            "{fn_name}: unaligned handle pointer (expected {}-byte alignment)",
            align_of::<FgNewtonWorldHandle>()
        ));
    }
    Ok(&*handle)
}

unsafe fn ensure_handle_mut<'a>(
    handle: *mut FgNewtonWorldHandle,
    fn_name: &str,
) -> Result<&'a mut FgNewtonWorldHandle, String> {
    if handle.is_null() {
        return Err(format!("{fn_name}: handle pointer is null"));
    }
    if !handle.is_aligned() {
        return Err(format!(
            "{fn_name}: unaligned handle pointer (expected {}-byte alignment)",
            align_of::<FgNewtonWorldHandle>()
        ));
    }
    Ok(&mut *handle)
}

fn validate_dt(dt: f64) -> Result<(), String> {
    ensure_finite_scalar(dt, "dt")?;
    if dt <= 0.0 {
        return Err(format!("dt must be > 0, got {dt}"));
    }
    Ok(())
}

fn validate_cell_size(cell_size: f64) -> Result<(), String> {
    ensure_finite_scalar(cell_size, "cell_size")?;
    if cell_size <= 0.0 {
        return Err(format!("cell_size must be > 0, got {cell_size}"));
    }
    Ok(())
}

fn validate_steps(steps: usize) -> Result<(), String> {
    if !(1..=MAX_NEWTON_FFI_STEPS).contains(&steps) {
        return Err(format!(
            "steps ({steps}) must be in 1..={MAX_NEWTON_FFI_STEPS}"
        ));
    }
    Ok(())
}

#[inline]
fn quat_is_valid(q: Quat) -> bool {
    q.0.iter().all(|v| v.is_finite()) && q.dot(q) > MIN_QUAT_NORM_SQ
}

#[inline]
fn se3_is_valid(p: Se3) -> bool {
    p.pos.0.iter().all(|v| v.is_finite()) && quat_is_valid(p.rot)
}

fn validate_kamino_config(cfg: &KaminoConfig) -> Result<(), String> {
    if !(1..=MAX_FFI_SUBSTEPS).contains(&cfg.substeps) {
        return Err(format!(
            "kamino.substeps ({}) must be in 1..={MAX_FFI_SUBSTEPS}",
            cfg.substeps
        ));
    }
    if !(1..=MAX_FFI_SOLVER_ITERS).contains(&cfg.max_iters) {
        return Err(format!(
            "kamino.max_iters ({}) must be in 1..={MAX_FFI_SOLVER_ITERS}",
            cfg.max_iters
        ));
    }
    for (name, val) in [
        ("kamino.rho", cfg.rho),
        ("kamino.alpha_overrelax", cfg.alpha_overrelax),
        ("kamino.tol_primal", cfg.tol_primal),
        ("kamino.tol_dual", cfg.tol_dual),
        ("kamino.erp", cfg.erp),
        ("kamino.cfm", cfg.cfm),
    ] {
        ensure_finite_scalar(val, name)?;
    }
    Ok(())
}

fn validate_vbd_config(cfg: &VbdCableConfig) -> Result<(), String> {
    if !(1..=MAX_FFI_SUBSTEPS).contains(&cfg.substeps) {
        return Err(format!(
            "vbd_cable.substeps ({}) must be in 1..={MAX_FFI_SUBSTEPS}",
            cfg.substeps
        ));
    }
    if !(1..=MAX_FFI_SOLVER_ITERS).contains(&cfg.vbd_iters) {
        return Err(format!(
            "vbd_cable.vbd_iters ({}) must be in 1..={MAX_FFI_SOLVER_ITERS}",
            cfg.vbd_iters
        ));
    }
    for (name, val) in [
        ("vbd_cable.chebyshev_rho", cfg.chebyshev_rho),
        ("vbd_cable.contact_k", cfg.contact_k),
        ("vbd_cable.contact_c", cfg.contact_c),
        ("vbd_cable.contact_mu", cfg.contact_mu),
        ("vbd_cable.ground_z", cfg.ground_z),
        ("vbd_cable.max_speed", cfg.max_speed),
        ("vbd_cable.attach_k", cfg.attach_k),
    ] {
        ensure_finite_scalar(val, name)?;
    }
    Ok(())
}

fn validate_state_for_model(state: &NewtonState, model: &NewtonModel) -> Result<(), String> {
    let nb = model.bodies.len();
    let np = model.total_mpm_particles;
    let ncv = model.total_cable_vertices;
    let nce = model.total_cable_edges;

    for (name, got, expected) in [
        ("state.body_pose", state.body_pose.len(), nb),
        ("state.body_vel", state.body_vel.len(), nb),
        ("state.body_ext_wrench", state.body_ext_wrench.len(), nb),
        ("state.particle_pos", state.particle_pos.len(), np),
        ("state.particle_vel", state.particle_vel.len(), np),
        ("state.particle_f", state.particle_f.len(), np),
        ("state.particle_c", state.particle_c.len(), np),
        ("state.particle_jp", state.particle_jp.len(), np),
        ("state.particle_vc", state.particle_vc.len(), np),
        ("state.cable_pos", state.cable_pos.len(), ncv),
        ("state.cable_vel", state.cable_vel.len(), ncv),
        ("state.cable_edge_quat", state.cable_edge_quat.len(), nce),
        ("state.cable_edge_omega", state.cable_edge_omega.len(), nce),
    ] {
        if got != expected {
            return Err(format!("{name} length {got} != expected {expected}"));
        }
    }

    if !state.is_finite() {
        return Err("state contains non-finite values".to_string());
    }
    for (bi, &pose) in state.body_pose.iter().enumerate() {
        if !quat_is_valid(pose.rot) {
            return Err(format!(
                "state.body_pose[{bi}].rot must be finite and non-zero"
            ));
        }
    }
    for (ei, &q) in state.cable_edge_quat.iter().enumerate() {
        if !quat_is_valid(q) {
            return Err(format!(
                "state.cable_edge_quat[{ei}] must be finite and non-zero"
            ));
        }
    }
    Ok(())
}

fn validate_control_for_model(ctrl: &NewtonControl, model: &NewtonModel) -> Result<(), String> {
    let nj = model.joints.len();
    let nb = model.bodies.len();

    for (name, got, expected) in [
        ("control.joint_target_pos", ctrl.joint_target_pos.len(), nj),
        ("control.joint_target_vel", ctrl.joint_target_vel.len(), nj),
        ("control.joint_torque_ff", ctrl.joint_torque_ff.len(), nj),
        ("control.body_wrench_ext", ctrl.body_wrench_ext.len(), nb),
    ] {
        if got != expected {
            return Err(format!("{name} length {got} != expected {expected}"));
        }
    }

    if ctrl.joint_target_pos.iter().any(|v| !v.is_finite()) {
        return Err("control.joint_target_pos contains non-finite value".to_string());
    }
    if ctrl.joint_target_vel.iter().any(|v| !v.is_finite()) {
        return Err("control.joint_target_vel contains non-finite value".to_string());
    }
    if ctrl.joint_torque_ff.iter().any(|v| !v.is_finite()) {
        return Err("control.joint_torque_ff contains non-finite value".to_string());
    }
    if ctrl
        .body_wrench_ext
        .iter()
        .any(|w| w.0.iter().any(|v| !v.is_finite()))
    {
        return Err("control.body_wrench_ext contains non-finite value".to_string());
    }
    Ok(())
}

fn validate_step_inputs(
    model: &NewtonModel,
    state: &NewtonState,
    control: Option<NewtonControl>,
    cell_size: f64,
    dt: f64,
    steps: usize,
) -> Result<NewtonControl, String> {
    validate_dt(dt)?;
    validate_cell_size(cell_size)?;
    validate_steps(steps)?;
    model.validate()?;
    validate_state_for_model(state, model)?;
    match control {
        Some(ctrl) => {
            validate_control_for_model(&ctrl, model)?;
            Ok(ctrl)
        }
        None => Ok(NewtonControl::zero_for(model)),
    }
}

fn build_coupled_solver(
    model: &NewtonModel,
    cell_size: f64,
    kamino: Option<KaminoConfig>,
    implicit_mpm: Option<ImplicitMpmConfig>,
    vbd_cable: Option<VbdCableConfig>,
) -> Result<CoupledMultiSolver, String> {
    validate_cell_size(cell_size)?;
    let use_default_kamino = kamino.is_none() && implicit_mpm.is_none() && vbd_cable.is_none();
    let mut solvers: Vec<Box<dyn PhysicsSolver>> = Vec::with_capacity(3);
    if let Some(cfg) = kamino.or_else(|| use_default_kamino.then(KaminoConfig::default)) {
        validate_kamino_config(&cfg)?;
        solvers.push(Box::new(KaminoSolverRs::new(cfg)));
    }
    if let Some(cfg) = implicit_mpm {
        validate_implicit_mpm_config(&cfg)?;
        solvers.push(Box::new(ImplicitMpmSolverRs::new(cfg)));
    }
    if let Some(cfg) = vbd_cable {
        validate_vbd_config(&cfg)?;
        solvers.push(Box::new(VbdUnifiedSolverRs::new(cfg)));
    }
    Ok(CoupledMultiSolver::new(
        model.build_collision_pipeline(cell_size),
        solvers,
    ))
}

// ============================================================================
// JSON Request / Response Types
// ============================================================================

#[derive(Deserialize)]
struct PipelineCollideReq {
    #[serde(default = "default_n_worlds")]
    n_worlds: usize,
    #[serde(default = "default_cell_size")]
    cell_size: f64,
    #[serde(default)]
    materials: Vec<PipelineMaterial>,
    #[serde(default)]
    colliders: Vec<PipelineCollider>,
    #[serde(default)]
    exclude_pairs: Vec<(u32, u32)>,
    #[serde(default)]
    body_poses: Vec<Se3>,
}

#[derive(Deserialize)]
struct KaminoStepReq {
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    control: Option<NewtonControl>,
    #[serde(default)]
    config: KaminoConfig,
    #[serde(default = "default_cell_size")]
    cell_size: f64,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
}

#[derive(Serialize)]
struct KaminoStepResp {
    state: NewtonState,
    stats: NewtonStepStats,
    contacts: usize,
}

#[derive(Deserialize)]
struct ImplicitMpmStepReq {
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    control: Option<NewtonControl>,
    #[serde(default)]
    config: ImplicitMpmConfig,
    #[serde(default = "default_cell_size")]
    cell_size: f64,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
}

#[derive(Serialize)]
struct ImplicitMpmStepResp {
    state: NewtonState,
    stats: NewtonStepStats,
    momentum_before: [Vec3; 2],
    momentum_after: [Vec3; 2],
}

#[derive(Deserialize)]
struct VbdCableStepReq {
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    control: Option<NewtonControl>,
    #[serde(default)]
    config: VbdCableConfig,
    #[serde(default = "default_cell_size")]
    cell_size: f64,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
}

#[derive(Serialize)]
struct VbdCableStepResp {
    state: NewtonState,
    stats: NewtonStepStats,
}

#[derive(Deserialize)]
struct CoupledStepReq {
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    control: Option<NewtonControl>,
    #[serde(default = "default_cell_size")]
    cell_size: f64,
    #[serde(default)]
    kamino: Option<KaminoConfig>,
    #[serde(default)]
    implicit_mpm: Option<ImplicitMpmConfig>,
    #[serde(default)]
    vbd_cable: Option<VbdCableConfig>,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
}

#[derive(Serialize)]
struct CoupledStepResp {
    state: NewtonState,
    stats: Vec<NewtonStepStats>,
}

#[derive(Deserialize)]
#[serde(default)]
struct NewtonWorldSolverCfg {
    cell_size: f64,
    kamino: Option<KaminoConfig>,
    implicit_mpm: Option<ImplicitMpmConfig>,
    vbd_cable: Option<VbdCableConfig>,
}

impl Default for NewtonWorldSolverCfg {
    fn default() -> Self {
        Self {
            cell_size: DEFAULT_CELL_SIZE,
            kamino: None,
            implicit_mpm: None,
            vbd_cable: None,
        }
    }
}

#[derive(Serialize)]
struct NewtonWorldStepResp {
    stats: Vec<NewtonStepStats>,
    time: f64,
    step_count: u64,
}

// ============================================================================
// Stateless Multi-World Collision & Solver C-ABI Entry Points
// ============================================================================

/// Run multi-world CPU broadphase + narrowphase collision detection from JSON and return
/// a `fg_string_free`-owned [`ContactsBuffer`] JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_pipeline_collide_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_pipeline_collide_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: PipelineCollideReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid PipelineCollideReq: {e}"))?;
        validate_cell_size(req.cell_size)?;
        if !(1..=MAX_FFI_WORLDS).contains(&req.n_worlds) {
            return Err(format!(
                "n_worlds ({}) must be in 1..={MAX_FFI_WORLDS}",
                req.n_worlds
            ));
        }
        for (mi, mat) in req.materials.iter().enumerate() {
            if !mat.mu_fwd.is_finite() || mat.mu_fwd < 0.0 {
                return Err(format!("materials[{mi}].mu_fwd must be finite and >= 0"));
            }
            if let Some(mu_bwd) = mat.mu_bwd {
                if !mu_bwd.is_finite() || mu_bwd < 0.0 {
                    return Err(format!("materials[{mi}].mu_bwd must be finite and >= 0"));
                }
            }
            if !mat.mu_lat.is_finite() || mat.mu_lat < 0.0 {
                return Err(format!("materials[{mi}].mu_lat must be finite and >= 0"));
            }
            if !mat.mu_torsion.is_finite() || mat.mu_torsion < 0.0 {
                return Err(format!("materials[{mi}].mu_torsion must be finite and >= 0"));
            }
            if !mat.restitution.is_finite() || !(0.0..=1.0).contains(&mat.restitution) {
                return Err(format!("materials[{mi}].restitution must be finite and in [0, 1]"));
            }
            if mat.solref.iter().any(|v| !v.is_finite()) {
                return Err(format!("materials[{mi}].solref contains non-finite value"));
            }
            if mat.solimp.iter().any(|v| !v.is_finite()) {
                return Err(format!("materials[{mi}].solimp contains non-finite value"));
            }
        }

        for (bi, &pose) in req.body_poses.iter().enumerate() {
            if !se3_is_valid(pose) {
                return Err(format!(
                    "body_poses[{bi}] must be finite with non-zero rotation"
                ));
            }
        }
        for (ci, col) in req.colliders.iter().enumerate() {
            if !col.shape.is_valid() {
                return Err(format!("colliders[{ci}] has invalid shape"));
            }
            if !se3_is_valid(col.local_pose) {
                return Err(format!(
                    "colliders[{ci}].local_pose must be finite with non-zero rotation"
                ));
            }
            if !col.margin.is_finite() || col.margin < 0.0 {
                return Err(format!(
                    "colliders[{ci}].margin must be finite and >= 0, got {}",
                    col.margin
                ));
            }
            if let Some(ax) = col.friction_axis_local {
                if !vec3_is_finite(ax) || ax.norm_sq() <= 1e-18 {
                    return Err(format!(
                        "colliders[{ci}].friction_axis_local must be finite and non-zero"
                    ));
                }
            }
            if col.world_id < req.n_worlds && col.body_id >= req.body_poses.len() {
                return Err(format!(
                    "colliders[{ci}].body_id ({}) >= body_poses len ({})",
                    col.body_id,
                    req.body_poses.len()
                ));
            }
        }

        let mut filter = CollisionFilter::new();
        for &(a, b) in &req.exclude_pairs {
            filter.exclude_pair(a, b);
        }

        let mut pipeline = CollisionPipeline::new(
            req.n_worlds,
            req.cell_size,
            filter,
            req.materials,
            req.colliders,
        );
        let mut contacts = ContactsBuffer::new();
        pipeline.collide_into(&req.body_poses, &mut contacts);
        to_json_cstr(&contacts)
    })
}

/// Step a [`NewtonModel`] using [`KaminoSolverRs`] for `steps` collide+step iterations.
/// Returns a `fg_string_free`-owned JSON object `{ state, stats, contacts }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_kamino_step_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_kamino_step_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: KaminoStepReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid KaminoStepReq: {e}"))?;
        let control = validate_step_inputs(
            &req.model,
            &req.state,
            req.control,
            req.cell_size,
            req.dt,
            req.steps,
        )?;
        validate_kamino_config(&req.config)?;

        let mut s0 = req.state;
        let mut s1 = s0.clone();
        let mut pipeline = req.model.build_collision_pipeline(req.cell_size);
        let mut contacts = ContactsBuffer::new();
        let mut solver = KaminoSolverRs::new(req.config);
        let mut last_stats = NewtonStepStats::default();

        for _ in 0..req.steps {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            last_stats = solver.step(&req.model, &s0, &mut s1, &control, &contacts, req.dt)?;
            s0.swap(&mut s1);
        }

        to_json_cstr(&KaminoStepResp {
            state: s0,
            stats: last_stats,
            contacts: contacts.contacts.len(),
        })
    })
}

/// Step a [`NewtonModel`] using [`ImplicitMpmSolverRs`] for `steps` collide+step iterations.
/// Returns a `fg_string_free`-owned JSON object
/// `{ state, stats, momentum_before: [Vec3; 2], momentum_after: [Vec3; 2] }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_implicit_mpm_step_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_implicit_mpm_step_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: ImplicitMpmStepReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid ImplicitMpmStepReq: {e}"))?;
        let control = validate_step_inputs(
            &req.model,
            &req.state,
            req.control,
            req.cell_size,
            req.dt,
            req.steps,
        )?;
        validate_implicit_mpm_config(&req.config)?;

        let mut s0 = req.state;
        let mut s1 = s0.clone();
        let mut pipeline = req.model.build_collision_pipeline(req.cell_size);
        let mut contacts = ContactsBuffer::new();
        let mut solver = ImplicitMpmSolverRs::new(req.config);
        let (p_before, l_before) = solver.total_momentum(&req.model, &s0);
        let mut last_stats = NewtonStepStats::default();

        for _ in 0..req.steps {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            last_stats = solver.step(&req.model, &s0, &mut s1, &control, &contacts, req.dt)?;
            s0.swap(&mut s1);
        }

        let (p_after, l_after) = solver.total_momentum(&req.model, &s0);
        to_json_cstr(&ImplicitMpmStepResp {
            state: s0,
            stats: last_stats,
            momentum_before: [p_before, l_before],
            momentum_after: [p_after, l_after],
        })
    })
}

/// Step a [`NewtonModel`] using [`VbdUnifiedSolverRs`] for `steps` collide+step iterations.
/// Returns a `fg_string_free`-owned JSON object `{ state, stats }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_vbd_cable_step_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_vbd_cable_step_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: VbdCableStepReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid VbdCableStepReq: {e}"))?;
        let control = validate_step_inputs(
            &req.model,
            &req.state,
            req.control,
            req.cell_size,
            req.dt,
            req.steps,
        )?;
        validate_vbd_config(&req.config)?;

        let mut s0 = req.state;
        let mut s1 = s0.clone();
        let mut pipeline = req.model.build_collision_pipeline(req.cell_size);
        let mut contacts = ContactsBuffer::new();
        let mut solver = VbdUnifiedSolverRs::new(req.config);
        let mut last_stats = NewtonStepStats::default();

        for _ in 0..req.steps {
            pipeline.collide_into(&s0.body_pose, &mut contacts);
            last_stats = solver.step(&req.model, &s0, &mut s1, &control, &contacts, req.dt)?;
            s0.swap(&mut s1);
        }

        to_json_cstr(&VbdCableStepResp {
            state: s0,
            stats: last_stats,
        })
    })
}

/// Step a [`NewtonModel`] using [`CoupledMultiSolver`] for `steps` coupled iterations.
/// When `kamino`, `implicit_mpm`, and `vbd_cable` are all `None`, defaults to
/// [`KaminoConfig::default`]. Returns a `fg_string_free`-owned JSON object `{ state, stats }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_coupled_step_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_coupled_step_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: CoupledStepReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid CoupledStepReq: {e}"))?;
        let control = validate_step_inputs(
            &req.model,
            &req.state,
            req.control,
            req.cell_size,
            req.dt,
            req.steps,
        )?;

        let mut coupled = build_coupled_solver(
            &req.model,
            req.cell_size,
            req.kamino,
            req.implicit_mpm,
            req.vbd_cable,
        )?;
        let mut s0 = req.state;
        let mut s1 = s0.clone();
        let mut last_stats = Vec::new();

        for _ in 0..req.steps {
            last_stats = coupled.step_coupled(&req.model, &mut s0, &mut s1, &control, req.dt)?;
        }

        to_json_cstr(&CoupledStepResp {
            state: s0,
            stats: last_stats,
        })
    })
}

// ============================================================================
// Stateful Coupled Newton World Handle Lifecycle
// ============================================================================

/// Opaque C-ABI handle owning a validated [`NewtonModel`], [`CoupledMultiSolver`],
/// and double-buffered [`NewtonState`] snapshots. Callers serialize access per handle.
pub struct FgNewtonWorldHandle {
    model: NewtonModel,
    coupled: CoupledMultiSolver,
    state_0: NewtonState,
    state_1: NewtonState,
}

/// Construct a stateful [`FgNewtonWorldHandle`] from a validated [`NewtonModel`] JSON
/// string and an optional solver configuration JSON string (nullable; defaults to
/// [`KaminoConfig::default`] with `cell_size = 0.25`).
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_create_json(
    model_json: *const c_char,
    solver_cfg_json: *const c_char,
) -> *mut FgNewtonWorldHandle {
    ffi_catch_ptr("fg_newton_world_create_json", || {
        let model_raw = req_cstr(model_json, "model_json")?;
        let model: NewtonModel =
            serde_json::from_str(model_raw).map_err(|e| format!("invalid NewtonModel JSON: {e}"))?;
        model.validate()?;

        let cfg: NewtonWorldSolverCfg = match opt_cstr(solver_cfg_json, "solver_cfg_json")? {
            Some(s) if !s.trim().is_empty() => serde_json::from_str(s)
                .map_err(|e| format!("invalid NewtonWorldSolverCfg JSON: {e}"))?,
            _ => NewtonWorldSolverCfg::default(),
        };

        let coupled = build_coupled_solver(
            &model,
            cfg.cell_size,
            cfg.kamino,
            cfg.implicit_mpm,
            cfg.vbd_cable,
        )?;
        let state_0 = NewtonState::allocate_for(&model);
        validate_state_for_model(&state_0, &model)?;
        let state_1 = state_0.clone();

        Ok(Box::into_raw(Box::new(FgNewtonWorldHandle {
            model,
            coupled,
            state_0,
            state_1,
        })))
    })
}

fn copy_vec_preserving_ptr<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    if dst.len() == src.len() {
        dst.copy_from_slice(src);
    } else {
        dst.clear();
        dst.extend_from_slice(src);
    }
}

fn step_world_preserving_state0_ptrs(
    world: &mut FgNewtonWorldHandle,
    control: &NewtonControl,
    dt: f64,
) -> Result<Vec<NewtonStepStats>, String> {
    let orig_body = world.state_0.body_pose.as_ptr();
    let orig_vel = world.state_0.body_vel.as_ptr();
    let orig_cable = world.state_0.cable_pos.as_ptr();
    let orig_part = world.state_0.particle_pos.as_ptr();

    let stats = world.coupled.step_coupled(
        &world.model,
        &mut world.state_0,
        &mut world.state_1,
        control,
        dt,
    )?;

    let ptr_moved = (!world.state_0.body_pose.is_empty()
        && world.state_0.body_pose.as_ptr() != orig_body)
        || (!world.state_0.body_vel.is_empty() && world.state_0.body_vel.as_ptr() != orig_vel)
        || (!world.state_0.cable_pos.is_empty()
            && world.state_0.cable_pos.as_ptr() != orig_cable)
        || (!world.state_0.particle_pos.is_empty()
            && world.state_0.particle_pos.as_ptr() != orig_part);

    if ptr_moved {
        std::mem::swap(&mut world.state_0, &mut world.state_1);
        copy_vec_preserving_ptr(&mut world.state_0.body_pose, &world.state_1.body_pose);
        copy_vec_preserving_ptr(&mut world.state_0.body_vel, &world.state_1.body_vel);
        copy_vec_preserving_ptr(
            &mut world.state_0.body_ext_wrench,
            &world.state_1.body_ext_wrench,
        );
        copy_vec_preserving_ptr(&mut world.state_0.particle_pos, &world.state_1.particle_pos);
        copy_vec_preserving_ptr(&mut world.state_0.particle_vel, &world.state_1.particle_vel);
        copy_vec_preserving_ptr(&mut world.state_0.particle_f, &world.state_1.particle_f);
        copy_vec_preserving_ptr(&mut world.state_0.particle_c, &world.state_1.particle_c);
        copy_vec_preserving_ptr(&mut world.state_0.particle_jp, &world.state_1.particle_jp);
        copy_vec_preserving_ptr(&mut world.state_0.particle_vc, &world.state_1.particle_vc);
        copy_vec_preserving_ptr(&mut world.state_0.cable_pos, &world.state_1.cable_pos);
        copy_vec_preserving_ptr(&mut world.state_0.cable_vel, &world.state_1.cable_vel);
        copy_vec_preserving_ptr(
            &mut world.state_0.cable_edge_quat,
            &world.state_1.cable_edge_quat,
        );
        copy_vec_preserving_ptr(
            &mut world.state_0.cable_edge_omega,
            &world.state_1.cable_edge_omega,
        );
        world.state_0.time = world.state_1.time;
        world.state_0.step_count = world.state_1.step_count;
    }

    Ok(stats)
}

/// Advance a stateful [`FgNewtonWorldHandle`] by `dt > 0` seconds using optional
/// `control_json` (nullable; defaults to [`NewtonControl::zero_for`]).
/// Returns a `fg_string_free`-owned JSON object `{ stats, time, step_count }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_step(
    handle: *mut FgNewtonWorldHandle,
    control_json: *const c_char,
    dt: f64,
) -> *mut c_char {
    ffi_catch_ptr("fg_newton_world_step", || {
        let world = ensure_handle_mut(handle, "fg_newton_world_step")?;
        validate_dt(dt)?;

        let control = match opt_cstr(control_json, "control_json")? {
            Some(s) if !s.trim().is_empty() => {
                let ctrl: NewtonControl = serde_json::from_str(s)
                    .map_err(|e| format!("invalid NewtonControl JSON: {e}"))?;
                validate_control_for_model(&ctrl, &world.model)?;
                ctrl
            }
            _ => NewtonControl::zero_for(&world.model),
        };

        let stats = step_world_preserving_state0_ptrs(world, &control, dt)?;

        to_json_cstr(&NewtonWorldStepResp {
            stats,
            time: world.state_0.time,
            step_count: world.state_0.step_count,
        })
    })
}

/// Serialize the authoritative [`NewtonState`] stored in `handle` as a
/// `fg_string_free`-owned JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_get_state_json(
    handle: *const FgNewtonWorldHandle,
) -> *mut c_char {
    ffi_catch_ptr("fg_newton_world_get_state_json", || {
        let world = ensure_handle_ref(handle, "fg_newton_world_get_state_json")?;
        to_json_cstr(&world.state_0)
    })
}

/// Free a [`FgNewtonWorldHandle`] previously allocated by [`fg_newton_world_create_json`]
/// (null- and alignment-safe).
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_free(handle: *mut FgNewtonWorldHandle) {
    if handle.is_null() {
        return;
    }
    if !handle.is_aligned() {
        set_last_error(format!(
            "fg_newton_world_free: refusing misaligned handle pointer (expected {}-byte alignment)",
            align_of::<FgNewtonWorldHandle>()
        ));
        return;
    }
    drop(Box::from_raw(handle));
}

// ============================================================================
// Wave 2: SerpWorm V2, Differentiable Physics, SysId & GPU Benchmark Exports
// ============================================================================

#[derive(Deserialize)]
struct SerpWormV2RunReq {
    config: NewtonSerpWormV2Config,
    steps: usize,
    #[serde(default)]
    dt: Option<f64>,
}

#[derive(Serialize)]
struct SerpWormV2RunResp {
    summary: NewtonV2TopoSummary,
    telemetry: NewtonV2StepTelemetry,
}

#[derive(Deserialize)]
struct SerpWormV2HeteroBatchReq {
    configs: Vec<NewtonSerpWormV2Config>,
    steps: usize,
    dt: f64,
}

#[derive(Serialize)]
struct SerpWormV2HeteroBatchResp {
    results: Vec<NewtonV2StepTelemetry>,
}

#[derive(Deserialize)]
struct NewtonDiffGradReq {
    #[serde(default = "default_diff_mode")]
    mode: String,
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    control: Option<NewtonControl>,
    #[serde(default)]
    controls: Option<Vec<NewtonControl>>,
    #[serde(default)]
    solver_spec: NewtonSolverSpec,
    params: Vec<NewtonDiffParam>,
    loss: NewtonTrajectoryLoss,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default = "default_rel_eps")]
    rel_eps: f64,
}

#[derive(Serialize)]
struct NewtonDiffGradResp {
    mode: String,
    loss: f64,
    grads: Vec<f64>,
    active_contacts: Option<usize>,
    active_motors: Option<usize>,
}

#[derive(Deserialize)]
struct NewtonSysIdFitReq {
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    controls: Vec<NewtonControl>,
    #[serde(default)]
    solver_spec: NewtonSolverSpec,
    params: Vec<NewtonDiffParam>,
    targets: NewtonTrajectoryLoss,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default)]
    config: NewtonSysIdConfig,
}

#[derive(Deserialize)]
#[serde(default)]
struct NewtonGpuBenchReq {
    n_particles: usize,
    n_cables: usize,
    iters: usize,
    fp64: bool,
}

impl Default for NewtonGpuBenchReq {
    fn default() -> Self {
        Self {
            n_particles: 512,
            n_cables: 32,
            iters: 20,
            fp64: true,
        }
    }
}

/// Build and run a native Newton v5 SerpWorm V2 rig for `steps` open-loop coupled steps.
/// Returns a `fg_string_free`-owned JSON object `{ summary, telemetry }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_serpworm_v2_run_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_serpworm_v2_run_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: SerpWormV2RunReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid SerpWormV2RunReq: {e}"))?;
        validate_steps(req.steps)?;
        req.config.validate()?;
        let dt = req.dt.unwrap_or(req.config.dt);
        validate_dt(dt)?;

        let mut rig = NewtonSerpWormV2Rig::new(req.config)?;
        let telemetry = rig.run_steps(req.steps, dt)?;
        to_json_cstr(&SerpWormV2RunResp {
            summary: rig.summary,
            telemetry,
        })
    })
}

/// Run a Rayon-parallel heterogeneous batch of SerpWorm V2 configurations (`1..=64`).
/// Returns a `fg_string_free`-owned JSON object `{ results }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_serpworm_v2_hetero_batch_json(
    req_json: *const c_char,
) -> *mut c_char {
    ffi_catch_ptr("fg_newton_serpworm_v2_hetero_batch_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: SerpWormV2HeteroBatchReq = serde_json::from_str(raw)
            .map_err(|e| format!("invalid SerpWormV2HeteroBatchReq: {e}"))?;
        if !(1..=MAX_HETERO_BATCH_CONFIGS).contains(&req.configs.len()) {
            return Err(format!(
                "configs length ({}) must be in 1..={MAX_HETERO_BATCH_CONFIGS}",
                req.configs.len()
            ));
        }
        validate_steps(req.steps)?;
        validate_dt(req.dt)?;
        for (idx, cfg) in req.configs.iter().enumerate() {
            cfg.validate()
                .map_err(|e| format!("configs[{idx}]: {e}"))?;
        }

        let results = run_serpworm_v2_hetero_batch(&req.configs, req.steps, req.dt)?;
        to_json_cstr(&SerpWormV2HeteroBatchResp { results })
    })
}

/// Compute trajectory loss and parameter gradients via either analytical Kamino active-set IFT
/// (`mode == "ift"`) or Rayon-parallel central FP64 finite differences (`mode == "fd"`).
/// Returns a `fg_string_free`-owned JSON object
/// `{ mode, loss, grads, active_contacts, active_motors }`.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_diff_grad_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_diff_grad_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonDiffGradReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NewtonDiffGradReq: {e}"))?;
        validate_dt(req.dt)?;
        validate_steps(req.steps)?;
        if req.params.is_empty() || req.params.len() > MAX_FFI_SYSID_PARAMS {
            return Err(format!(
                "params length ({}) must be in 1..={MAX_FFI_SYSID_PARAMS}",
                req.params.len()
            ));
        }
        req.model.validate()?;
        validate_state_for_model(&req.state, &req.model)?;
        validate_solver_spec(&req.solver_spec)?;
        validate_loss_spec(&req.loss)?;
        if let Some(ref ctrl) = req.control {
            validate_control_for_model(ctrl, &req.model)?;
        }
        if let Some(ref ctrls) = req.controls {
            for (ci, ctrl) in ctrls.iter().enumerate() {
                validate_control_for_model(ctrl, &req.model)
                    .map_err(|e| format!("controls[{ci}]: {e}"))?;
            }
        }

        let resp = match req.mode.trim().to_ascii_lowercase().as_str() {
            "ift" => {
                if req.steps != 1 {
                    return Err(format!(
                        "mode \"ift\" supports only single-step differentiation (steps == 1), got {}",
                        req.steps
                    ));
                }
                let kamino_cfg = req.solver_spec.kamino.clone().unwrap_or_default();
                let ctrl = match (req.control, req.controls) {
                    (Some(c), _) => c,
                    (None, Some(cs)) => cs
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| NewtonControl::zero_for(&req.model)),
                    (None, None) => NewtonControl::zero_for(&req.model),
                };
                let mut pipeline = req
                    .model
                    .build_collision_pipeline(req.solver_spec.cell_size);
                let mut contacts = ContactsBuffer::new();
                pipeline.collide_into(&req.state.body_pose, &mut contacts);
                let res = kamino_active_set_ift_grad(
                    &req.model,
                    &req.state,
                    &ctrl,
                    &contacts,
                    &kamino_cfg,
                    &req.params,
                    &req.loss,
                    req.dt,
                )?;
                ensure_finite_scalar(res.loss, "ift.loss")?;
                if res.grads.iter().any(|v| !v.is_finite()) {
                    return Err("ift.grads contains non-finite value".to_string());
                }
                NewtonDiffGradResp {
                    mode: "ift".to_string(),
                    loss: res.loss,
                    grads: res.grads,
                    active_contacts: Some(res.active_contacts),
                    active_motors: Some(res.active_motors),
                }
            }
            "fd" => {
                ensure_finite_scalar(req.rel_eps, "rel_eps")?;
                if req.rel_eps <= 0.0 {
                    return Err(format!("rel_eps must be > 0, got {}", req.rel_eps));
                }
                let controls = match (req.controls, req.control) {
                    (Some(cs), _) if !cs.is_empty() => cs,
                    (_, Some(c)) => vec![c],
                    _ => Vec::new(),
                };
                let (loss, grads) = compute_newton_trajectory_grad(
                    &req.model,
                    &req.state,
                    &controls,
                    &req.solver_spec,
                    &req.params,
                    &req.loss,
                    req.dt,
                    req.steps,
                    req.rel_eps,
                )?;
                ensure_finite_scalar(loss, "fd.loss")?;
                if grads.iter().any(|v| !v.is_finite()) {
                    return Err("fd.grads contains non-finite value".to_string());
                }
                NewtonDiffGradResp {
                    mode: "fd".to_string(),
                    loss,
                    grads,
                    active_contacts: None,
                    active_motors: None,
                }
            }
            other => {
                return Err(format!(
                    "unsupported diff mode '{other}' (expected \"fd\" or \"ift\")"
                ));
            }
        };

        to_json_cstr(&resp)
    })
}

/// Run projected Adam system identification via [`NewtonSysIdOptimizer::fit`].
/// Returns a `fg_string_free`-owned `NewtonSysIdResult` JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_sysid_fit_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_sysid_fit_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonSysIdFitReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NewtonSysIdFitReq: {e}"))?;
        validate_dt(req.dt)?;
        validate_steps(req.steps)?;
        if req.params.is_empty() || req.params.len() > MAX_FFI_SYSID_PARAMS {
            return Err(format!(
                "params length ({}) must be in 1..={MAX_FFI_SYSID_PARAMS}",
                req.params.len()
            ));
        }
        if req.config.max_iters > MAX_FFI_SYSID_ITERS {
            return Err(format!(
                "config.max_iters ({}) exceeds MAX_FFI_SYSID_ITERS ({MAX_FFI_SYSID_ITERS})",
                req.config.max_iters
            ));
        }
        req.model.validate()?;
        validate_state_for_model(&req.state, &req.model)?;
        for (ci, ctrl) in req.controls.iter().enumerate() {
            validate_control_for_model(ctrl, &req.model)
                .map_err(|e| format!("controls[{ci}]: {e}"))?;
        }
        validate_solver_spec(&req.solver_spec)?;
        validate_loss_spec(&req.targets)?;
        ensure_finite_scalar(req.config.fd_eps, "config.fd_eps")?;
        if req.config.fd_eps <= 0.0 {
            return Err(format!("config.fd_eps must be > 0, got {}", req.config.fd_eps));
        }
        ensure_finite_scalar(req.config.tol_loss, "config.tol_loss")?;

        let result = NewtonSysIdOptimizer::fit(
            &req.model,
            &req.state,
            &req.controls,
            &req.solver_spec,
            &req.params,
            &req.targets,
            req.dt,
            req.steps,
            &req.config,
        )?;
        ensure_finite_scalar(result.initial_loss, "result.initial_loss")?;
        ensure_finite_scalar(result.final_loss, "result.final_loss")?;
        to_json_cstr(&result)
    })
}

/// Run the Pillar 8 GPU coupled MPM + CUDA-Graph VBD benchmark from JSON.
/// Returns a `fg_string_free`-owned `NewtonGpuBenchReport` JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_gpu_bench_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_gpu_bench_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonGpuBenchReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NewtonGpuBenchReq: {e}"))?;
        if !(1..=MAX_GPU_BENCH_PARTICLES).contains(&req.n_particles) {
            return Err(format!(
                "n_particles ({}) must be in 1..={MAX_GPU_BENCH_PARTICLES}",
                req.n_particles
            ));
        }
        if !(1..=MAX_GPU_BENCH_CABLES).contains(&req.n_cables) {
            return Err(format!(
                "n_cables ({}) must be in 1..={MAX_GPU_BENCH_CABLES}",
                req.n_cables
            ));
        }
        if !(1..=MAX_GPU_BENCH_ITERS).contains(&req.iters) {
            return Err(format!(
                "iters ({}) must be in 1..={MAX_GPU_BENCH_ITERS}",
                req.iters
            ));
        }

        let report = run_newton_gpu_benchmark(req.n_particles, req.n_cables, req.iters, req.fp64)?;
        to_json_cstr(&report)
    })
}

// ============================================================================
// Wave 3: Zero-Copy World Handle, Vectorized V2 Batch, Adjoint VJP & Full GPU
// ============================================================================

fn ffi_catch_i32(name: &str, f: impl FnOnce() -> Result<(), String>) -> i32 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(_) => {
            set_last_error(format!("panic inside {name}"));
            -1
        }
    }
}

fn ffi_catch_const_ptr<T>(name: &str, f: impl FnOnce() -> Result<*const T, String>) -> *const T {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(p)) => p,
        Ok(Err(msg)) => {
            set_last_error(msg);
            ptr::null()
        }
        Err(_) => {
            set_last_error(format!("panic inside {name}"));
            ptr::null()
        }
    }
}

unsafe fn write_opt_usize(out: *mut usize, val: usize, name: &str) -> Result<(), String> {
    if !out.is_null() {
        if !out.is_aligned() {
            return Err(format!("unaligned output pointer '{name}'"));
        }
        *out = val;
    }
    Ok(())
}

unsafe fn ensure_batch_ref<'a>(
    handle: *const FgNewtonV2BatchHandle,
    fn_name: &str,
) -> Result<&'a FgNewtonV2BatchHandle, String> {
    if handle.is_null() {
        return Err(format!("{fn_name}: handle pointer is null"));
    }
    if !handle.is_aligned() {
        return Err(format!(
            "{fn_name}: unaligned handle pointer (expected {}-byte alignment)",
            align_of::<FgNewtonV2BatchHandle>()
        ));
    }
    Ok(&*handle)
}

unsafe fn ensure_batch_mut<'a>(
    handle: *mut FgNewtonV2BatchHandle,
    fn_name: &str,
) -> Result<&'a mut FgNewtonV2BatchHandle, String> {
    if handle.is_null() {
        return Err(format!("{fn_name}: handle pointer is null"));
    }
    if !handle.is_aligned() {
        return Err(format!(
            "{fn_name}: unaligned handle pointer (expected {}-byte alignment)",
            align_of::<FgNewtonV2BatchHandle>()
        ));
    }
    Ok(&mut *handle)
}

/// Write authoritative state dimensions `(n_bodies, n_cable_verts, n_particles)` for `handle`.
/// Any output pointer may be null to skip writing that field. Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_dims(
    handle: *const FgNewtonWorldHandle,
    out_n_bodies: *mut usize,
    out_n_cable_verts: *mut usize,
    out_n_particles: *mut usize,
) -> i32 {
    ffi_catch_i32("fg_newton_world_dims", || {
        let world = ensure_handle_ref(handle, "fg_newton_world_dims")?;
        write_opt_usize(out_n_bodies, world.state_0.body_pose.len(), "out_n_bodies")?;
        write_opt_usize(
            out_n_cable_verts,
            world.state_0.cable_pos.len(),
            "out_n_cable_verts",
        )?;
        write_opt_usize(
            out_n_particles,
            world.state_0.particle_pos.len(),
            "out_n_particles",
        )?;
        Ok(())
    })
}

/// Return a zero-copy read-only pointer to `state_0.body_pose` (`n_bodies * 7` FP64 `[pos, quat]`),
/// or null if `handle` is invalid or empty. Re-query after stepping because states are double-buffered.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_body_poses_ptr(
    handle: *const FgNewtonWorldHandle,
) -> *const f64 {
    ffi_catch_const_ptr("fg_newton_world_body_poses_ptr", || {
        let world = ensure_handle_ref(handle, "fg_newton_world_body_poses_ptr")?;
        if world.state_0.body_pose.is_empty() {
            Ok(ptr::null())
        } else {
            Ok(world.state_0.body_pose.as_ptr() as *const f64)
        }
    })
}

/// Return a zero-copy read-only pointer to `state_0.body_vel` (`n_bodies * 6` FP64 `[lin, ang]`),
/// or null if `handle` is invalid or empty. Re-query after stepping because states are double-buffered.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_body_vels_ptr(
    handle: *const FgNewtonWorldHandle,
) -> *const f64 {
    ffi_catch_const_ptr("fg_newton_world_body_vels_ptr", || {
        let world = ensure_handle_ref(handle, "fg_newton_world_body_vels_ptr")?;
        if world.state_0.body_vel.is_empty() {
            Ok(ptr::null())
        } else {
            Ok(world.state_0.body_vel.as_ptr() as *const f64)
        }
    })
}

/// Return a zero-copy read-only pointer to `state_0.cable_pos` (`n_cable_verts * 3` FP64 `[x, y, z]`),
/// or null if `handle` is invalid or empty. Re-query after stepping because states are double-buffered.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_cable_pos_ptr(
    handle: *const FgNewtonWorldHandle,
) -> *const f64 {
    ffi_catch_const_ptr("fg_newton_world_cable_pos_ptr", || {
        let world = ensure_handle_ref(handle, "fg_newton_world_cable_pos_ptr")?;
        if world.state_0.cable_pos.is_empty() {
            Ok(ptr::null())
        } else {
            Ok(world.state_0.cable_pos.as_ptr() as *const f64)
        }
    })
}

/// Return a zero-copy read-only pointer to `state_0.particle_pos` (`n_particles * 3` FP64 `[x, y, z]`),
/// or null if `handle` is invalid or empty. Re-query after stepping because states are double-buffered.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_particle_pos_ptr(
    handle: *const FgNewtonWorldHandle,
) -> *const f64 {
    ffi_catch_const_ptr("fg_newton_world_particle_pos_ptr", || {
        let world = ensure_handle_ref(handle, "fg_newton_world_particle_pos_ptr")?;
        if world.state_0.particle_pos.is_empty() {
            Ok(ptr::null())
        } else {
            Ok(world.state_0.particle_pos.as_ptr() as *const f64)
        }
    })
}

/// Advance a stateful [`FgNewtonWorldHandle`] by `dt > 0` seconds using raw FP64 control buffers
/// without JSON serialization overhead. Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_world_step_raw(
    handle: *mut FgNewtonWorldHandle,
    joint_target_pos_ptr: *const f64,
    n_joints: usize,
    body_wrench_ptr: *const f64,
    n_bodies: usize,
    dt: f64,
) -> i32 {
    ffi_catch_i32("fg_newton_world_step_raw", || {
        let world = ensure_handle_mut(handle, "fg_newton_world_step_raw")?;
        validate_dt(dt)?;

        let mut control = NewtonControl::zero_for(&world.model);
        if joint_target_pos_ptr.is_null() {
            if n_joints > 0 {
                return Err(format!(
                    "fg_newton_world_step_raw: joint_target_pos_ptr is null with n_joints={n_joints}"
                ));
            }
        } else {
            if n_joints != control.joint_target_pos.len() {
                return Err(format!(
                    "fg_newton_world_step_raw: n_joints ({n_joints}) != model joints ({})",
                    control.joint_target_pos.len()
                ));
            }
            if n_joints > 0 {
                let j_slice =
                    checked_f64_slice(joint_target_pos_ptr, n_joints, "joint_target_pos_ptr")?;
                control.joint_target_pos.copy_from_slice(j_slice);
            }
        }
        if body_wrench_ptr.is_null() {
            if n_bodies > 0 {
                return Err(format!(
                    "fg_newton_world_step_raw: body_wrench_ptr is null with n_bodies={n_bodies}"
                ));
            }
        } else {
            if n_bodies != control.body_wrench_ext.len() {
                return Err(format!(
                    "fg_newton_world_step_raw: n_bodies ({n_bodies}) != model bodies ({})",
                    control.body_wrench_ext.len()
                ));
            }
            if n_bodies > 0 {
                let flat_len = checked_mul_slice_len(&[n_bodies, 6], "body_wrench_ptr")?;
                let w_slice = checked_f64_slice(body_wrench_ptr, flat_len, "body_wrench_ptr")?;
                for i in 0..n_bodies {
                    let base = i * 6;
                    control.body_wrench_ext[i] = Vec6([
                        w_slice[base],
                        w_slice[base + 1],
                        w_slice[base + 2],
                        w_slice[base + 3],
                        w_slice[base + 4],
                        w_slice[base + 5],
                    ]);
                }
            }
        }

        step_world_preserving_state0_ptrs(world, &control, dt)?;
        Ok(())
    })
}

/// Opaque C-ABI handle owning a Rayon-parallel vectorized [`NewtonV2BatchEnv`] pool.
pub struct FgNewtonV2BatchHandle {
    env: NewtonV2BatchEnv,
}

/// Construct a stateful [`FgNewtonV2BatchHandle`] from a JSON array of
/// [`NewtonSerpWormV2Config`] objects (`1..=4096` environments).
#[no_mangle]
pub unsafe extern "C" fn fg_newton_v2_batch_create_json(
    configs_json: *const c_char,
) -> *mut FgNewtonV2BatchHandle {
    ffi_catch_ptr("fg_newton_v2_batch_create_json", || {
        let raw = req_cstr(configs_json, "configs_json")?;
        let configs: Vec<NewtonSerpWormV2Config> = serde_json::from_str(raw)
            .map_err(|e| format!("invalid Vec<NewtonSerpWormV2Config> JSON: {e}"))?;
        if !(1..=MAX_V2_BATCH_ENVS).contains(&configs.len()) {
            return Err(format!(
                "configs length ({}) must be in 1..={MAX_V2_BATCH_ENVS}",
                configs.len()
            ));
        }
        for (idx, cfg) in configs.iter().enumerate() {
            cfg.validate()
                .map_err(|e| format!("configs[{idx}]: {e}"))?;
        }
        let env = NewtonV2BatchEnv::new(configs)?;
        Ok(Box::into_raw(Box::new(FgNewtonV2BatchHandle { env })))
    })
}

/// Query environment count and per-environment render buffer counts for `env_idx`.
/// Any output pointer may be null to skip writing that field. Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_v2_batch_dims(
    handle: *const FgNewtonV2BatchHandle,
    env_idx: usize,
    out_n_envs: *mut usize,
    out_n_bodies: *mut usize,
    out_n_cable_verts: *mut usize,
    out_n_particles: *mut usize,
) -> i32 {
    ffi_catch_i32("fg_newton_v2_batch_dims", || {
        let batch = ensure_batch_ref(handle, "fg_newton_v2_batch_dims")?;
        let rig = batch.env.rig(env_idx).ok_or_else(|| {
            format!(
                "fg_newton_v2_batch_dims: env_idx ({env_idx}) out of range (n_envs={})",
                batch.env.n_envs()
            )
        })?;
        write_opt_usize(out_n_envs, batch.env.n_envs(), "out_n_envs")?;
        write_opt_usize(out_n_bodies, rig.body_poses_slice().len(), "out_n_bodies")?;
        write_opt_usize(
            out_n_cable_verts,
            rig.cable_pos_slice().len(),
            "out_n_cable_verts",
        )?;
        write_opt_usize(
            out_n_particles,
            rig.particle_pos_slice().len(),
            "out_n_particles",
        )?;
        Ok(())
    })
}

/// Reset environments selected by `mask_ptr` (`mask[i] != 0`), or reset all environments when
/// `mask_ptr` is null. Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_v2_batch_reset(
    handle: *mut FgNewtonV2BatchHandle,
    mask_ptr: *const u8,
    n_envs: usize,
) -> i32 {
    ffi_catch_i32("fg_newton_v2_batch_reset", || {
        let batch = ensure_batch_mut(handle, "fg_newton_v2_batch_reset")?;
        let total = batch.env.n_envs();
        let mask: Vec<bool> = if mask_ptr.is_null() {
            vec![true; total]
        } else {
            if n_envs != total {
                return Err(format!(
                    "fg_newton_v2_batch_reset: n_envs ({n_envs}) != batch size ({total})"
                ));
            }
            if n_envs > isize::MAX as usize {
                return Err(format!(
                    "fg_newton_v2_batch_reset: n_envs ({n_envs}) exceeds isize::MAX"
                ));
            }
            std::slice::from_raw_parts(mask_ptr, n_envs)
                .iter()
                .map(|&b| b != 0)
                .collect()
        };
        batch.env.reset_mask(&mask)
    })
}

/// Step all environments concurrently with raw FP64 buffers:
/// `actions_ptr` (`n_envs * 17`), `obs_out_ptr` (`n_envs * 71`), `rew_out_ptr` (`n_envs`),
/// `done_out_ptr` (`n_envs` `u8`), and optional `tele_out_ptr` (nullable or `n_envs * 8`).
/// Returns `0` on success, `-1` on error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_newton_v2_batch_step_raw(
    handle: *mut FgNewtonV2BatchHandle,
    actions_ptr: *const f64,
    n_envs: usize,
    dt: f64,
    v_cmd: f64,
    obs_out_ptr: *mut f64,
    rew_out_ptr: *mut f64,
    done_out_ptr: *mut u8,
    tele_out_ptr: *mut f64,
) -> i32 {
    ffi_catch_i32("fg_newton_v2_batch_step_raw", || {
        let batch = ensure_batch_mut(handle, "fg_newton_v2_batch_step_raw")?;
        validate_dt(dt)?;
        ensure_finite_scalar(v_cmd, "v_cmd")?;
        let total = batch.env.n_envs();
        if n_envs != total {
            return Err(format!(
                "fg_newton_v2_batch_step_raw: n_envs ({n_envs}) != batch size ({total})"
            ));
        }
        if n_envs > isize::MAX as usize {
            return Err(format!(
                "fg_newton_v2_batch_step_raw: n_envs ({n_envs}) exceeds isize::MAX"
            ));
        }

        let act_flat_len = checked_mul_slice_len(&[n_envs, V2_ACT_DIM], "actions_ptr")?;
        let obs_flat_len = checked_mul_slice_len(&[n_envs, V2_OBS_DIM], "obs_out_ptr")?;
        let act_slice = checked_f64_slice(actions_ptr, act_flat_len, "actions_ptr")?;
        let obs_out_slice = checked_f64_mut_slice(obs_out_ptr, obs_flat_len, "obs_out_ptr")?;
        let rew_out_slice = checked_f64_mut_slice(rew_out_ptr, n_envs, "rew_out_ptr")?;
        if done_out_ptr.is_null() {
            return Err("fg_newton_v2_batch_step_raw: done_out_ptr is null".to_string());
        }
        let done_out_slice = std::slice::from_raw_parts_mut(done_out_ptr, n_envs);
        let tele_out_opt = if !tele_out_ptr.is_null() {
            let tele_flat_len = checked_mul_slice_len(&[n_envs, V2_TELE_DIM], "tele_out_ptr")?;
            Some(checked_f64_mut_slice(
                tele_out_ptr,
                tele_flat_len,
                "tele_out_ptr",
            )?)
        } else {
            None
        };

        let mut actions = Vec::with_capacity(n_envs);
        for i in 0..n_envs {
            let mut a = [0.0_f64; V2_ACT_DIM];
            a.copy_from_slice(&act_slice[i * V2_ACT_DIM..(i + 1) * V2_ACT_DIM]);
            actions.push(a);
        }
        let mut obs_buf = vec![[0.0_f64; V2_OBS_DIM]; n_envs];
        let mut done_buf = vec![false; n_envs];
        let mut tele_buf = tele_out_opt
            .as_ref()
            .map(|_| vec![[0.0_f64; V2_TELE_DIM]; n_envs]);

        batch.env.step_batch_into(
            &actions,
            dt,
            v_cmd,
            &mut obs_buf,
            rew_out_slice,
            &mut done_buf,
            tele_buf.as_deref_mut(),
        )?;

        for (i, obs) in obs_buf.iter().enumerate() {
            obs_out_slice[i * V2_OBS_DIM..(i + 1) * V2_OBS_DIM].copy_from_slice(obs);
        }
        for (dst, &flag) in done_out_slice.iter_mut().zip(done_buf.iter()) {
            *dst = u8::from(flag);
        }
        if let (Some(tele_out_slice), Some(tele_vals)) = (tele_out_opt, tele_buf) {
            for (i, t) in tele_vals.iter().enumerate() {
                tele_out_slice[i * V2_TELE_DIM..(i + 1) * V2_TELE_DIM].copy_from_slice(t);
            }
        }
        Ok(())
    })
}

/// Copy live normalized 71D observations across all environments into `obs_out_ptr[..n_envs*71]`.
/// Returns `0` on success, `-1` on error.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_v2_batch_obs_raw(
    handle: *const FgNewtonV2BatchHandle,
    n_envs: usize,
    v_cmd: f64,
    obs_out_ptr: *mut f64,
    obs_len: usize,
) -> i32 {
    ffi_catch_i32("fg_newton_v2_batch_obs_raw", || {
        let batch = ensure_batch_ref(handle, "fg_newton_v2_batch_obs_raw")?;
        ensure_finite_scalar(v_cmd, "v_cmd")?;
        let total = batch.env.n_envs();
        if n_envs != total {
            return Err(format!(
                "fg_newton_v2_batch_obs_raw: n_envs ({n_envs}) != batch size ({total})"
            ));
        }
        let need = checked_mul_slice_len(&[n_envs, V2_OBS_DIM], "obs_out_ptr")?;
        if obs_len < need {
            return Err(format!(
                "fg_newton_v2_batch_obs_raw: obs_len ({obs_len}) < required ({need})"
            ));
        }
        let obs_out_slice = checked_f64_mut_slice(obs_out_ptr, need, "obs_out_ptr")?;
        let mut obs_buf = vec![[0.0_f64; V2_OBS_DIM]; n_envs];
        batch.env.observe_into(v_cmd, &mut obs_buf)?;
        for (i, obs) in obs_buf.iter().enumerate() {
            obs_out_slice[i * V2_OBS_DIM..(i + 1) * V2_OBS_DIM].copy_from_slice(obs);
        }
        Ok(())
    })
}

/// Copy render state buffers for `env_idx` into caller-provided FP64 arrays (`poses_out`:
/// `n_bodies * 7`, `cable_out`: `n_cable_verts * 3`, `particles_out`: `n_particles * 3`)
/// validated against caller-supplied element counts.
/// Any output pointer may be null (with length `0`) to skip copying that buffer.
/// Returns `0` on success, `-1` on error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fg_newton_v2_batch_copy_render_state(
    handle: *const FgNewtonV2BatchHandle,
    env_idx: usize,
    poses_out: *mut f64,
    poses_len: usize,
    cable_out: *mut f64,
    cable_len: usize,
    particles_out: *mut f64,
    particles_len: usize,
) -> i32 {
    ffi_catch_i32("fg_newton_v2_batch_copy_render_state", || {
        let batch = ensure_batch_ref(handle, "fg_newton_v2_batch_copy_render_state")?;
        let rig = batch.env.rig(env_idx).ok_or_else(|| {
            format!(
                "fg_newton_v2_batch_copy_render_state: env_idx ({env_idx}) out of range (n_envs={})",
                batch.env.n_envs()
            )
        })?;
        let poses_slice = if !poses_out.is_null() {
            let need = checked_mul_slice_len(&[rig.body_poses_slice().len(), 7], "poses_out")?;
            if poses_len < need {
                return Err(format!(
                    "fg_newton_v2_batch_copy_render_state: poses_len ({poses_len}) < required ({need})"
                ));
            }
            checked_f64_mut_slice(poses_out, need, "poses_out")?
        } else if poses_len > 0 {
            return Err(format!(
                "fg_newton_v2_batch_copy_render_state: poses_out is null with poses_len={poses_len}"
            ));
        } else {
            &mut []
        };
        let cable_slice = if !cable_out.is_null() {
            let need = checked_mul_slice_len(&[rig.cable_pos_slice().len(), 3], "cable_out")?;
            if cable_len < need {
                return Err(format!(
                    "fg_newton_v2_batch_copy_render_state: cable_len ({cable_len}) < required ({need})"
                ));
            }
            checked_f64_mut_slice(cable_out, need, "cable_out")?
        } else if cable_len > 0 {
            return Err(format!(
                "fg_newton_v2_batch_copy_render_state: cable_out is null with cable_len={cable_len}"
            ));
        } else {
            &mut []
        };
        let particles_slice = if !particles_out.is_null() {
            let need =
                checked_mul_slice_len(&[rig.particle_pos_slice().len(), 3], "particles_out")?;
            if particles_len < need {
                return Err(format!(
                    "fg_newton_v2_batch_copy_render_state: particles_len ({particles_len}) < required ({need})"
                ));
            }
            checked_f64_mut_slice(particles_out, need, "particles_out")?
        } else if particles_len > 0 {
            return Err(format!(
                "fg_newton_v2_batch_copy_render_state: particles_out is null with particles_len={particles_len}"
            ));
        } else {
            &mut []
        };
        batch
            .env
            .copy_render_state(env_idx, poses_slice, cable_slice, particles_slice)
    })
}

/// Sample the forward LiDAR elevation heightmap for `env_idx` into `out_ptr[..out_len]`.
/// Trailing elements beyond the heightmap length are zero-filled.
/// Returns `0` on success, `-1` on error (including buffer too small or `env_idx` out of range).
#[no_mangle]
pub unsafe extern "C" fn fg_newton_v2_batch_lidar(
    handle: *const FgNewtonV2BatchHandle,
    env_idx: usize,
    out_ptr: *mut f64,
    out_len: usize,
) -> i32 {
    ffi_catch_i32("fg_newton_v2_batch_lidar", || {
        let batch = ensure_batch_ref(handle, "fg_newton_v2_batch_lidar")?;
        let rig = batch.env.rig(env_idx).ok_or_else(|| {
            format!(
                "fg_newton_v2_batch_lidar: env_idx ({env_idx}) out of range (n_envs={})",
                batch.env.n_envs()
            )
        })?;
        let hm = rig.sample_lidar_heightmap();
        if out_len < hm.len() {
            return Err(format!(
                "fg_newton_v2_batch_lidar: out_len ({out_len}) < heightmap len ({})",
                hm.len()
            ));
        }
        let out_slice = checked_f64_mut_slice(out_ptr, out_len, "out_ptr")?;
        out_slice[..hm.len()].copy_from_slice(&hm);
        out_slice[hm.len()..].fill(0.0);
        Ok(())
    })
}

/// Free a [`FgNewtonV2BatchHandle`] previously allocated by [`fg_newton_v2_batch_create_json`]
/// (null- and alignment-safe).
#[no_mangle]
pub unsafe extern "C" fn fg_newton_v2_batch_free(handle: *mut FgNewtonV2BatchHandle) {
    if handle.is_null() {
        return;
    }
    if !handle.is_aligned() {
        set_last_error(format!(
            "fg_newton_v2_batch_free: refusing misaligned handle pointer (expected {}-byte alignment)",
            align_of::<FgNewtonV2BatchHandle>()
        ));
        return;
    }
    drop(Box::from_raw(handle));
}

#[derive(Deserialize)]
struct NewtonKaminoVjpReq {
    model: NewtonModel,
    init_state: NewtonState,
    #[serde(default)]
    controls: Vec<NewtonControl>,
    #[serde(default)]
    kamino: KaminoConfig,
    #[serde(default = "default_cell_size")]
    cell_size: f64,
    dt: f64,
    #[serde(default = "default_steps")]
    steps: usize,
    loss: NewtonTrajectoryLoss,
    #[serde(default)]
    params: Vec<NewtonDiffParam>,
}

#[derive(Deserialize)]
#[serde(default)]
struct NewtonGpuFullBenchReq {
    n_worlds: usize,
    n_particles: usize,
    n_cables: usize,
    iters: usize,
    fp64: bool,
}

impl Default for NewtonGpuFullBenchReq {
    fn default() -> Self {
        Self {
            n_worlds: 4096,
            n_particles: 512,
            n_cables: 32,
            iters: 20,
            fp64: true,
        }
    }
}

/// Run reverse-mode active-set adjoint VJP differentiation through [`KaminoSolverRs`].
/// Returns a `fg_string_free`-owned `NewtonKaminoVjpResult` JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_kamino_vjp_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_kamino_vjp_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonKaminoVjpReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NewtonKaminoVjpReq: {e}"))?;
        validate_dt(req.dt)?;
        validate_cell_size(req.cell_size)?;
        if req.steps > MAX_NEWTON_FFI_STEPS {
            return Err(format!(
                "steps ({}) must be <= {MAX_NEWTON_FFI_STEPS}",
                req.steps
            ));
        }
        req.model.validate()?;
        validate_state_for_model(&req.init_state, &req.model)?;
        for (ci, ctrl) in req.controls.iter().enumerate() {
            validate_control_for_model(ctrl, &req.model)
                .map_err(|e| format!("controls[{ci}]: {e}"))?;
        }
        validate_kamino_config(&req.kamino)?;
        validate_loss_spec(&req.loss)?;

        let res = kamino_active_set_adjoint_vjp(
            &req.model,
            &req.init_state,
            &req.controls,
            &req.kamino,
            req.cell_size,
            req.dt,
            req.steps,
            &req.loss,
            &req.params,
        )?;
        ensure_finite_scalar(res.loss, "vjp.loss")?;
        if res.d_params.iter().any(|v| !v.is_finite())
            || res
                .d_joint_target_pos
                .iter()
                .any(|row| row.iter().any(|v| !v.is_finite()))
            || res
                .d_body_wrench_ext
                .iter()
                .any(|row| row.iter().any(|w| w.0.iter().any(|v| !v.is_finite())))
            || res.d_init_pos.iter().any(|v| !vec3_is_finite(*v))
            || res
                .d_init_vel
                .iter()
                .any(|v| v.0.iter().any(|x| !x.is_finite()))
        {
            return Err("kamino_active_set_adjoint_vjp returned non-finite sensitivity".to_string());
        }
        to_json_cstr(&res)
    })
}

/// Run the unified Wave 3 GPU benchmark (batched Kamino + general MPM + batched VBD cables).
/// Returns a `fg_string_free`-owned `NewtonGpuFullBenchReport` JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_gpu_full_step_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_gpu_full_step_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonGpuFullBenchReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NewtonGpuFullBenchReq: {e}"))?;
        if !(1..=MAX_GPU_BENCH_WORLDS).contains(&req.n_worlds) {
            return Err(format!(
                "n_worlds ({}) must be in 1..={MAX_GPU_BENCH_WORLDS}",
                req.n_worlds
            ));
        }
        if !(1..=MAX_GPU_BENCH_PARTICLES).contains(&req.n_particles) {
            return Err(format!(
                "n_particles ({}) must be in 1..={MAX_GPU_BENCH_PARTICLES}",
                req.n_particles
            ));
        }
        if !(1..=MAX_GPU_BENCH_CABLES).contains(&req.n_cables) {
            return Err(format!(
                "n_cables ({}) must be in 1..={MAX_GPU_BENCH_CABLES}",
                req.n_cables
            ));
        }
        if !(1..=MAX_GPU_BENCH_ITERS).contains(&req.iters) {
            return Err(format!(
                "iters ({}) must be in 1..={MAX_GPU_BENCH_ITERS}",
                req.iters
            ));
        }

        let report = run_newton_gpu_full_benchmark(
            req.n_worlds,
            req.n_particles,
            req.n_cables,
            req.iters,
            req.fp64,
        )?;
        to_json_cstr(&report)
    })
}

// ============================================================================
// Wave 4: Multi-Timestamp Series SysId & Sparse Shared-VRAM Closed-Loop GPU v4
// ============================================================================

fn default_v4_particles() -> usize {
    512
}

fn default_v4_cables() -> usize {
    16
}

fn default_v4_iters() -> usize {
    20
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct NewtonSysIdSeriesFitReq {
    model: NewtonModel,
    state: NewtonState,
    #[serde(default)]
    controls: Vec<NewtonControl>,
    #[serde(default)]
    solver_spec: NewtonSolverSpec,
    params: Vec<NewtonDiffParam>,
    checkpoints: Vec<(usize, NewtonTrajectoryLoss)>,
    dt: f64,
    #[serde(default)]
    config: NewtonSysIdConfig,
}

#[derive(Deserialize)]
struct NewtonGpuV4BenchReq {
    #[serde(default = "default_v4_particles")]
    n_particles: usize,
    #[serde(default = "default_v4_cables")]
    n_cables: usize,
    #[serde(default = "default_v4_iters")]
    iters: usize,
    #[serde(default = "default_true")]
    fp64: bool,
}

/// Run projected Adam system identification over a multi-timestamp [`NewtonSeriesLoss`] via
/// [`NewtonSysIdOptimizer::fit_series`]. Returns a `fg_string_free`-owned `NewtonSysIdResult`
/// JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_sysid_series_fit_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_sysid_series_fit_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonSysIdSeriesFitReq = serde_json::from_str(raw)
            .map_err(|e| format!("invalid NewtonSysIdSeriesFitReq: {e}"))?;
        validate_dt(req.dt)?;
        if req.params.is_empty() || req.params.len() > MAX_FFI_SYSID_PARAMS {
            return Err(format!(
                "params length ({}) must be in 1..={MAX_FFI_SYSID_PARAMS}",
                req.params.len()
            ));
        }
        if req.checkpoints.is_empty() || req.checkpoints.len() > MAX_FFI_CHECKPOINTS {
            return Err(format!(
                "checkpoints length ({}) must be in 1..={MAX_FFI_CHECKPOINTS}",
                req.checkpoints.len()
            ));
        }
        if req.config.max_iters > MAX_FFI_SYSID_ITERS {
            return Err(format!(
                "config.max_iters ({}) exceeds MAX_FFI_SYSID_ITERS ({MAX_FFI_SYSID_ITERS})",
                req.config.max_iters
            ));
        }
        for (ci, (step_idx, loss)) in req.checkpoints.iter().enumerate() {
            if *step_idx > MAX_NEWTON_FFI_STEPS {
                return Err(format!(
                    "checkpoints[{ci}].step_idx ({step_idx}) must be <= {MAX_NEWTON_FFI_STEPS}"
                ));
            }
            validate_loss_spec(loss).map_err(|e| format!("checkpoints[{ci}]: {e}"))?;
        }
        req.model.validate()?;
        validate_state_for_model(&req.state, &req.model)?;
        for (ci, ctrl) in req.controls.iter().enumerate() {
            validate_control_for_model(ctrl, &req.model)
                .map_err(|e| format!("controls[{ci}]: {e}"))?;
        }
        validate_solver_spec(&req.solver_spec)?;
        ensure_finite_scalar(req.config.fd_eps, "config.fd_eps")?;
        if req.config.fd_eps <= 0.0 {
            return Err(format!("config.fd_eps must be > 0, got {}", req.config.fd_eps));
        }
        ensure_finite_scalar(req.config.tol_loss, "config.tol_loss")?;

        let series_loss = NewtonSeriesLoss {
            checkpoints: req.checkpoints,
        };
        let res = NewtonSysIdOptimizer::fit_series(
            &req.model,
            &req.state,
            &req.controls,
            &req.solver_spec,
            &req.params,
            &series_loss,
            req.dt,
            &req.config,
        )?;
        ensure_finite_scalar(res.initial_loss, "result.initial_loss")?;
        ensure_finite_scalar(res.final_loss, "result.final_loss")?;
        if res.recovered_params.iter().any(|v| !v.is_finite()) {
            return Err("result.recovered_params contains non-finite value".to_string());
        }
        if res.loss_history.iter().any(|v| !v.is_finite()) {
            return Err("result.loss_history contains non-finite value".to_string());
        }
        to_json_cstr(&res)
    })
}

/// Run the Wave 4 infinite-domain Sparse MPM and zero-host-roundtrip shared-VRAM closed-loop
/// GPU benchmark. Returns a `fg_string_free`-owned `NewtonGpuV4Report` JSON string.
#[no_mangle]
pub unsafe extern "C" fn fg_newton_gpu_v4_bench_json(req_json: *const c_char) -> *mut c_char {
    ffi_catch_ptr("fg_newton_gpu_v4_bench_json", || {
        let raw = req_cstr(req_json, "req_json")?;
        let req: NewtonGpuV4BenchReq =
            serde_json::from_str(raw).map_err(|e| format!("invalid NewtonGpuV4BenchReq: {e}"))?;
        if !(1..=MAX_GPU_BENCH_PARTICLES).contains(&req.n_particles) {
            return Err(format!(
                "n_particles ({}) must be in 1..={MAX_GPU_BENCH_PARTICLES}",
                req.n_particles
            ));
        }
        if !(1..=MAX_GPU_BENCH_CABLES).contains(&req.n_cables) {
            return Err(format!(
                "n_cables ({}) must be in 1..={MAX_GPU_BENCH_CABLES}",
                req.n_cables
            ));
        }
        if !(1..=MAX_GPU_BENCH_ITERS).contains(&req.iters) {
            return Err(format!(
                "iters ({}) must be in 1..={MAX_GPU_BENCH_ITERS}",
                req.iters
            ));
        }

        let report =
            run_newton_gpu_v4_benchmark(req.n_particles, req.n_cables, req.iters, req.fp64)?;
        to_json_cstr(&report)
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use fg_contact::filter::CollisionGroupMask;
    use fg_contact::narrowphase::NpShape;
    use fg_solver::{
        make_vec6, rollout_newton, vec6_lin_ang, MpmMaterialCfg, NewtonBodySpec, NewtonCableSpec,
        NewtonGpuV4Report, NewtonJointKind, NewtonJointSpec, NewtonKaminoVjpResult,
        NewtonModelBuilder, NewtonMpmCloudSpec, NewtonSysIdResult, NewtonV2TerrainPreset,
    };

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

    fn build_single_dynamic_body_model() -> NewtonModel {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
        builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "box".to_string(),
            mass: 1.0,
            i_body: [0.02, 0.02, 0.02],
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 1.0), Quat::IDENTITY),
            ..NewtonBodySpec::default()
        });
        builder.finalize().expect("valid single-body model")
    }

    #[test]
    fn test_newton_v5_abi_pipeline_and_invalid_inputs() {
        let mat = PipelineMaterial::default();
        let mk_sphere = |body_id: usize, world_id: usize, radius: f64| PipelineCollider {
            body_id,
            world_id,
            shape: NpShape::sphere(radius),
            local_pose: Se3::IDENTITY,
            filter: CollisionGroupMask::default(),
            material_id: 0,
            is_static: false,
            margin: 0.0,
            friction_axis_local: None,
        };

        unsafe {
            // Null inputs across all pointer-returning functions.
            assert!(fg_newton_pipeline_collide_json(std::ptr::null()).is_null());
            assert!(!last_err_string().is_empty());
            assert!(fg_newton_kamino_step_json(std::ptr::null()).is_null());
            assert!(fg_newton_implicit_mpm_step_json(std::ptr::null()).is_null());
            assert!(fg_newton_vbd_cable_step_json(std::ptr::null()).is_null());
            assert!(fg_newton_coupled_step_json(std::ptr::null()).is_null());
            assert!(fg_newton_world_create_json(std::ptr::null(), std::ptr::null()).is_null());
            assert!(fg_newton_world_step(std::ptr::null_mut(), std::ptr::null(), 0.01).is_null());
            assert!(fg_newton_world_get_state_json(std::ptr::null()).is_null());

            // Multi-world isolation: world 0 has overlapping bodies (0, 1); world 1 body 2 sits
            // at the exact same position as body 0 and body 3 is far away (no cross-world hit).
            let iso_req = CString::new(
                serde_json::json!({
                    "n_worlds": 2,
                    "cell_size": 0.25,
                    "materials": [mat],
                    "colliders": [
                        mk_sphere(0, 0, 0.08),
                        mk_sphere(1, 0, 0.08),
                        mk_sphere(2, 1, 0.08),
                        mk_sphere(3, 1, 0.08),
                    ],
                    "exclude_pairs": [],
                    "body_poses": [
                        Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
                        Se3::new(Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY),
                        Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
                        Se3::new(Vec3::new(5.0, 0.0, 0.0), Quat::IDENTITY),
                    ]
                })
                .to_string(),
            )
            .unwrap();
            let iso_buf: ContactsBuffer =
                serde_json::from_str(&take_c_string(fg_newton_pipeline_collide_json(iso_req.as_ptr())))
                    .unwrap();
            assert_eq!(iso_buf.world_ranges.len(), 2);
            assert_eq!(iso_buf.for_world(0).len(), 1);
            assert!(iso_buf.for_world(1).is_empty());
            assert_eq!(iso_buf.for_world(0)[0].world_id, 0);
            assert!((iso_buf.for_world(0)[0].penetration - 0.06).abs() < 1e-12);

            // Exclude pair suppresses overlapping contact in world 1 while leaving world 0 intact.
            let excl_req = CString::new(
                serde_json::json!({
                    "n_worlds": 2,
                    "cell_size": 0.25,
                    "materials": [mat],
                    "colliders": [
                        mk_sphere(0, 0, 0.08),
                        mk_sphere(1, 0, 0.08),
                        mk_sphere(2, 1, 0.08),
                        mk_sphere(3, 1, 0.08),
                    ],
                    "exclude_pairs": [[2, 3]],
                    "body_poses": [
                        Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
                        Se3::new(Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY),
                        Se3::new(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY),
                        Se3::new(Vec3::new(0.1, 0.0, 0.0), Quat::IDENTITY),
                    ]
                })
                .to_string(),
            )
            .unwrap();
            let excl_buf: ContactsBuffer =
                serde_json::from_str(&take_c_string(fg_newton_pipeline_collide_json(excl_req.as_ptr())))
                    .unwrap();
            assert_eq!(excl_buf.for_world(0).len(), 1);
            assert!(excl_buf.for_world(1).is_empty());

            // Malformed JSON and invalid cell_size / body_id rejected cleanly.
            let bad_json = CString::new("{invalid").unwrap();
            assert!(fg_newton_pipeline_collide_json(bad_json.as_ptr()).is_null());
            let bad_cs = CString::new(r#"{"n_worlds":1,"cell_size":-0.1}"#).unwrap();
            assert!(fg_newton_pipeline_collide_json(bad_cs.as_ptr()).is_null());
            let oob_body = CString::new(
                serde_json::json!({
                    "n_worlds": 1,
                    "cell_size": 0.25,
                    "materials": [mat],
                    "colliders": [mk_sphere(3, 0, 0.05)],
                    "body_poses": [Se3::IDENTITY]
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_pipeline_collide_json(oob_body.as_ptr()).is_null());

            // Invalid dt, steps cap, and control dimension mismatch on solver entry points.
            let model = build_single_dynamic_body_model();
            let state = NewtonState::allocate_for(&model);
            for bad_dt in [0.0, -0.01] {
                let req = CString::new(
                    serde_json::json!({
                        "model": model,
                        "state": state,
                        "dt": bad_dt,
                        "steps": 1
                    })
                    .to_string(),
                )
                .unwrap();
                assert!(fg_newton_kamino_step_json(req.as_ptr()).is_null());
            }
            for bad_steps in [0usize, MAX_NEWTON_FFI_STEPS + 1] {
                let req = CString::new(
                    serde_json::json!({
                        "model": model,
                        "state": state,
                        "dt": 0.005,
                        "steps": bad_steps
                    })
                    .to_string(),
                )
                .unwrap();
                assert!(fg_newton_kamino_step_json(req.as_ptr()).is_null());
            }
            let bad_ctrl = CString::new(
                serde_json::json!({
                    "model": model,
                    "state": state,
                    "control": {
                        "joint_target_pos": [],
                        "joint_target_vel": [],
                        "joint_torque_ff": [],
                        "body_wrench_ext": []
                    },
                    "dt": 0.005,
                    "steps": 1
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_kamino_step_json(bad_ctrl.as_ptr()).is_null());

            // Stateful handle rejects bad dt (including NaN/Inf) and misaligned pointers.
            let model_json = CString::new(serde_json::to_string(&model).unwrap()).unwrap();
            let handle = fg_newton_world_create_json(model_json.as_ptr(), std::ptr::null());
            assert!(!handle.is_null(), "{}", last_err_string());
            for bad_dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                assert!(fg_newton_world_step(handle, std::ptr::null(), bad_dt).is_null());
            }
            let bad_ctrl_only = CString::new(r#"{"body_wrench_ext":[]}"#).unwrap();
            assert!(fg_newton_world_step(handle, bad_ctrl_only.as_ptr(), 0.005).is_null());
            fg_newton_world_free(handle);

            let raw_buf = [0u64; 8];
            let unaligned = (raw_buf.as_ptr() as *const u8).add(1) as *mut FgNewtonWorldHandle;
            assert!(fg_newton_world_step(unaligned, std::ptr::null(), 0.005).is_null());
            assert!(last_err_string().contains("unaligned"));
            assert!(fg_newton_world_get_state_json(unaligned).is_null());
            assert!(last_err_string().contains("unaligned"));
            fg_newton_world_free(unaligned);
            assert!(last_err_string().contains("misaligned"));
        }
    }

    #[test]
    fn test_newton_v5_abi_kamino_four_bar() {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));

        let l1 = 0.30_f64;
        let l2 = 0.40_f64;
        let c = 60.0_f64.to_radians().cos();
        let s = 60.0_f64.to_radians().sin();
        let o2 = Vec3::new(0.0, 0.0, 0.0);
        let a = Vec3::new(l1 * c, 0.0, -l1 * s);
        let b = Vec3::new(l2 + l1 * c, 0.0, -l1 * s);
        let o4 = Vec3::new(l2, 0.0, 0.0);

        let ground = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "ground".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..Default::default()
        });
        let crank = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "crank".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new((o2 + a) * 0.5, Quat::IDENTITY),
            linear_damping: 0.01,
            angular_damping: 0.01,
            ..Default::default()
        });
        let coupler = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "coupler".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new((a + b) * 0.5, Quat::IDENTITY),
            linear_damping: 0.01,
            angular_damping: 0.01,
            ..Default::default()
        });
        let rocker = builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "rocker".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new((b + o4) * 0.5, Quat::IDENTITY),
            linear_damping: 0.01,
            angular_damping: 0.01,
            ..Default::default()
        });

        let half_crank = (a - o2) * 0.5;
        let half_coupler = (b - a) * 0.5;
        let half_rocker = (o4 - b) * 0.5;

        builder.add_joint(NewtonJointSpec {
            world_id: w,
            name: "j_o2".to_string(),
            kind: NewtonJointKind::Revolute,
            body_a: ground,
            body_b: Some(crank),
            local_anchor_a: o2,
            local_anchor_b: -half_crank,
            local_axis_a: Vec3::EY,
            local_axis_b: Vec3::EY,
            ..Default::default()
        });
        builder.add_joint(NewtonJointSpec {
            world_id: w,
            name: "j_a".to_string(),
            kind: NewtonJointKind::Revolute,
            body_a: crank,
            body_b: Some(coupler),
            local_anchor_a: half_crank,
            local_anchor_b: -half_coupler,
            local_axis_a: Vec3::EY,
            local_axis_b: Vec3::EY,
            ..Default::default()
        });
        builder.add_joint(NewtonJointSpec {
            world_id: w,
            name: "j_b".to_string(),
            kind: NewtonJointKind::Revolute,
            body_a: coupler,
            body_b: Some(rocker),
            local_anchor_a: half_coupler,
            local_anchor_b: -half_rocker,
            local_axis_a: Vec3::EY,
            local_axis_b: Vec3::EY,
            ..Default::default()
        });
        builder.add_joint(NewtonJointSpec {
            world_id: w,
            name: "j_o4".to_string(),
            kind: NewtonJointKind::Revolute,
            body_a: rocker,
            body_b: Some(ground),
            local_anchor_a: half_rocker,
            local_anchor_b: o4,
            local_axis_a: Vec3::EY,
            local_axis_b: Vec3::EY,
            ..Default::default()
        });

        let model = builder.finalize().expect("valid 4-bar model");
        let mut state = NewtonState::allocate_for(&model);
        let init_coupler_x = state.body_pose[coupler].pos.x();
        let mut max_anchor_err = 0.0_f64;
        let mut max_swing_dx = 0.0_f64;

        unsafe {
            for _ in 0..4 {
                let req = CString::new(
                    serde_json::json!({
                        "model": model,
                        "state": state,
                        "config": KaminoConfig::default(),
                        "cell_size": 0.25,
                        "dt": 0.005,
                        "steps": 100
                    })
                    .to_string(),
                )
                .unwrap();
                let val: serde_json::Value =
                    serde_json::from_str(&take_c_string(fg_newton_kamino_step_json(req.as_ptr())))
                        .unwrap();
                state = serde_json::from_value(val["state"].clone()).unwrap();
                let stats: NewtonStepStats = serde_json::from_value(val["stats"].clone()).unwrap();
                let contacts = val["contacts"].as_u64().unwrap();
                assert_eq!(contacts, 0);
                assert!(stats.kinetic_energy.is_finite());
                assert!(state.is_finite());

                for j in &model.joints {
                    let pa = state.body_pose[j.body_a].transform_point(j.local_anchor_a);
                    let pb = state.body_pose[j.body_b.unwrap()].transform_point(j.local_anchor_b);
                    max_anchor_err = max_anchor_err.max((pb - pa).norm());
                }
                max_swing_dx =
                    max_swing_dx.max((state.body_pose[coupler].pos.x() - init_coupler_x).abs());
            }
        }

        assert_eq!(state.step_count, 400);
        assert!((state.time - 2.0).abs() < 1e-12);
        assert!(
            max_swing_dx > 0.1,
            "4-bar linkage did not swing as expected: max_swing_dx={max_swing_dx}"
        );
        assert!(
            max_anchor_err < 1e-4,
            "4-bar closed-loop anchor error exceeded 1e-4 m: {max_anchor_err}"
        );
    }

    #[test]
    fn test_newton_v5_abi_implicit_mpm_momentum() {
        let m_body = 2.0_f64;
        let radius = 0.06_f64;
        let inertia = 0.4 * m_body * radius * radius;
        let mut positions = Vec::new();
        for ix in 0..3 {
            for iy in 0..3 {
                for iz in 0..3 {
                    positions.push(Vec3::new(
                        0.025 + f64::from(ix) * 0.01,
                        0.020 + f64::from(iy) * 0.008,
                        -0.010 + f64::from(iz) * 0.008,
                    ));
                }
            }
        }
        let n_p = positions.len();

        let mut builder = NewtonModelBuilder::new();
        builder.add_world(Vec3::ZERO);
        builder.add_material(PipelineMaterial::default());
        builder.add_body(NewtonBodySpec {
            world_id: 0,
            name: "sphere".to_string(),
            mass: m_body,
            i_body: [inertia; 3],
            initial_pose: Se3::new(Vec3::ZERO, Quat::IDENTITY),
            initial_vel: make_vec6(Vec3::ZERO, Vec3::ZERO),
            is_static: false,
            linear_damping: 0.0,
            angular_damping: 0.0,
        });
        builder.add_collider(PipelineCollider {
            body_id: 0,
            world_id: 0,
            shape: NpShape::sphere(radius),
            local_pose: Se3::IDENTITY,
            filter: CollisionGroupMask::default(),
            material_id: 0,
            is_static: false,
            margin: 0.0,
            friction_axis_local: None,
        });
        builder.add_mpm_cloud(NewtonMpmCloudSpec {
            world_id: 0,
            name: "cluster".to_string(),
            positions,
            volumes: vec![0.01_f64.powi(3); n_p],
            density: 1200.0,
            material: MpmMaterialCfg::corotated(5.0e4, 0.30),
        });
        let model = builder.finalize().expect("valid MPM coupling model");
        let mut state = NewtonState::allocate_for(&model);
        for v in &mut state.particle_vel {
            *v = Vec3::new(-2.0, 0.35, -0.15);
        }

        let cfg = ImplicitMpmConfig {
            dx: 0.02,
            substeps: 1,
            newton_iters: 2,
            pcg_iters: 25,
            pcg_tol: 1e-8,
            damping: 0.0,
            ground_z: -10.0,
            ground_mu: 0.0,
            rigid_mu: 0.5,
            max_active_nodes: 500_000,
            enforce_ground: false,
            advance_rigid_poses: false,
        };

        unsafe {
            let req = CString::new(
                serde_json::json!({
                    "model": model,
                    "state": state,
                    "config": cfg,
                    "cell_size": 0.25,
                    "dt": 0.002,
                    "steps": 1
                })
                .to_string(),
            )
            .unwrap();
            let val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_implicit_mpm_step_json(req.as_ptr()),
            ))
            .unwrap();
            let state_out: NewtonState = serde_json::from_value(val["state"].clone()).unwrap();
            let stats: NewtonStepStats = serde_json::from_value(val["stats"].clone()).unwrap();
            let mom_before: [Vec3; 2] =
                serde_json::from_value(val["momentum_before"].clone()).unwrap();
            let mom_after: [Vec3; 2] =
                serde_json::from_value(val["momentum_after"].clone()).unwrap();

            let (vb_out, wb_out) = vec6_lin_ang(state_out.body_vel[0]);
            assert!(stats.n_contacts > 0, "expected rigid-grid node impacts");
            assert!(vb_out.norm() > 1e-4, "body linear vel did not respond: {vb_out:?}");
            assert!(wb_out.norm() > 1e-4, "body angular vel did not respond: {wb_out:?}");
            assert!(
                (mom_after[0] - mom_before[0]).norm() < 1e-10,
                "linear momentum drift: {:?}",
                (mom_after[0] - mom_before[0]).norm()
            );
            assert!(
                (mom_after[1] - mom_before[1]).norm() < 1e-10,
                "angular momentum drift: {:?}",
                (mom_after[1] - mom_before[1]).norm()
            );
        }
    }

    #[test]
    fn test_newton_v5_abi_vbd_cable_and_world_lifecycle() {
        let mut builder = NewtonModelBuilder::new();
        let w = builder.add_world(Vec3::new(0.0, 0.0, -9.81));
        builder.add_body(NewtonBodySpec {
            world_id: w,
            name: "anchor".to_string(),
            mass: 0.0,
            i_body: [0.0; 3],
            is_static: true,
            ..Default::default()
        });
        let verts: Vec<Vec3> = (0..5)
            .map(|i| Vec3::new(0.1 * (i as f64), 0.0, 1.0))
            .collect();
        builder.add_cable(NewtonCableSpec {
            world_id: w,
            name: "hanging_cable".to_string(),
            vertices: verts,
            radius: 0.005,
            density: 1200.0,
            youngs_modulus: 2.0e7,
            shear_modulus: 8.0e6,
            damping: 2.0,
            pinned_vertices: vec![0],
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        });
        let cable_model = builder.finalize().expect("valid cable model");
        let cable_state = NewtonState::allocate_for(&cable_model);
        let init_pin = cable_state.cable_pos[0];
        let init_tip_z = cable_state.cable_pos[4].z();

        unsafe {
            // 1. Stateless VBD cable step.
            let vbd_req = CString::new(
                serde_json::json!({
                    "model": cable_model,
                    "state": cable_state,
                    "config": VbdCableConfig::default(),
                    "cell_size": 0.25,
                    "dt": 0.002,
                    "steps": 10
                })
                .to_string(),
            )
            .unwrap();
            let vbd_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_vbd_cable_step_json(vbd_req.as_ptr()),
            ))
            .unwrap();
            let vbd_state: NewtonState = serde_json::from_value(vbd_val["state"].clone()).unwrap();
            let vbd_stats: NewtonStepStats =
                serde_json::from_value(vbd_val["stats"].clone()).unwrap();
            assert!(vbd_state.is_finite());
            assert!(vbd_stats.converged);
            assert_eq!(vbd_state.step_count, 10);
            assert!((vbd_state.time - 0.02).abs() < 1e-12);
            assert!((vbd_state.cable_pos[0] - init_pin).norm() < 1e-12);
            assert!(vbd_state.cable_pos[4].z() < init_tip_z - 1e-4);

            // 2. Coupled step with all solver configs omitted defaults to Kamino.
            let fall_model = build_single_dynamic_body_model();
            let fall_state = NewtonState::allocate_for(&fall_model);
            let coupled_req = CString::new(
                serde_json::json!({
                    "model": fall_model,
                    "state": fall_state,
                    "cell_size": 0.25,
                    "dt": 0.005,
                    "steps": 5
                })
                .to_string(),
            )
            .unwrap();
            let coupled_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_coupled_step_json(coupled_req.as_ptr()),
            ))
            .unwrap();
            let coupled_state: NewtonState =
                serde_json::from_value(coupled_val["state"].clone()).unwrap();
            let coupled_stats: Vec<NewtonStepStats> =
                serde_json::from_value(coupled_val["stats"].clone()).unwrap();
            assert_eq!(coupled_stats.len(), 1);
            assert_eq!(coupled_stats[0].solver_name, "kamino_admm");
            assert_eq!(coupled_state.step_count, 5);
            assert!(coupled_state.body_pose[0].pos.z() < fall_state.body_pose[0].pos.z() - 1e-4);

            // 3. Stateful world lifecycle: create (Kamino + VBD), step, get_state, free.
            let model_json = CString::new(serde_json::to_string(&cable_model).unwrap()).unwrap();
            let cfg_json = CString::new(
                serde_json::json!({
                    "cell_size": 0.25,
                    "kamino": KaminoConfig::default(),
                    "vbd_cable": VbdCableConfig::default()
                })
                .to_string(),
            )
            .unwrap();
            let handle = fg_newton_world_create_json(model_json.as_ptr(), cfg_json.as_ptr());
            assert!(!handle.is_null(), "{}", last_err_string());

            for i in 1..=5u64 {
                let step_val: serde_json::Value = serde_json::from_str(&take_c_string(
                    fg_newton_world_step(handle, std::ptr::null(), 0.002),
                ))
                .unwrap();
                let stats: Vec<NewtonStepStats> =
                    serde_json::from_value(step_val["stats"].clone()).unwrap();
                assert_eq!(stats.len(), 2);
                assert_eq!(stats[0].solver_name, "kamino_admm");
                assert_eq!(stats[1].solver_name, "VbdUnified");
                assert_eq!(step_val["step_count"].as_u64().unwrap(), i);
                assert!((step_val["time"].as_f64().unwrap() - (i as f64) * 0.002).abs() < 1e-12);
            }

            let ctrl_json =
                CString::new(serde_json::to_string(&NewtonControl::zero_for(&cable_model)).unwrap())
                    .unwrap();
            let step6_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_world_step(handle, ctrl_json.as_ptr(), 0.002),
            ))
            .unwrap();
            assert_eq!(step6_val["step_count"].as_u64().unwrap(), 6);

            let live_state: NewtonState =
                serde_json::from_str(&take_c_string(fg_newton_world_get_state_json(handle)))
                    .unwrap();
            assert!(live_state.is_finite());
            assert_eq!(live_state.step_count, 6);
            assert!((live_state.time - 0.012).abs() < 1e-12);
            assert!((live_state.cable_pos[0] - init_pin).norm() < 1e-12);
            assert!(live_state.cable_pos[4].z() < init_tip_z - 1e-5);

            fg_newton_world_free(handle);
            // Null-safe free is a no-op.
            fg_newton_world_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn test_newton_v5_abi_serpworm_v2_and_sysid() {
        unsafe {
            // 1. Null inputs rejected cleanly across all 5 Wave 2 exports.
            assert!(fg_newton_serpworm_v2_run_json(std::ptr::null()).is_null());
            assert!(!last_err_string().is_empty());
            assert!(fg_newton_serpworm_v2_hetero_batch_json(std::ptr::null()).is_null());
            assert!(fg_newton_diff_grad_json(std::ptr::null()).is_null());
            assert!(fg_newton_sysid_fit_json(std::ptr::null()).is_null());
            assert!(fg_newton_gpu_bench_json(std::ptr::null()).is_null());

            // 2. SerpWorm V2 single-rig run: neutral zero preload with dt defaulting to config.dt.
            let neutral_cfg = NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::RigidFloor,
                rope_amp_deg: 0.0,
                yaw_amp_deg: 0.0,
                ..NewtonSerpWormV2Config::default()
            };
            let run_req = CString::new(
                serde_json::json!({
                    "config": neutral_cfg,
                    "steps": 5
                })
                .to_string(),
            )
            .unwrap();
            let run_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_serpworm_v2_run_json(run_req.as_ptr()),
            ))
            .unwrap();
            let summary: NewtonV2TopoSummary =
                serde_json::from_value(run_val["summary"].clone()).unwrap();
            let tele: NewtonV2StepTelemetry =
                serde_json::from_value(run_val["telemetry"].clone()).unwrap();
            assert_eq!(summary.n_plates, 12);
            assert_eq!(summary.n_mpm_particles, 0);
            assert!(
                (summary.live_weight_n - 36.76).abs() < 0.25,
                "unexpected live weight {}",
                summary.live_weight_n
            );
            assert!(tele.is_finite);
            assert_eq!(
                tele.max_tendon_tension_n, 0.0,
                "neutral pose must have exact 0.0 N tendon preload"
            );
            assert!(
                tele.min_plate_z > -0.02,
                "plates sank unexpectedly: {}",
                tele.min_plate_z
            );
            assert!((tele.time - 5.0 * neutral_cfg.dt).abs() < 1e-12);

            for bad_steps in [0usize, MAX_NEWTON_FFI_STEPS + 1] {
                let bad_req = CString::new(
                    serde_json::json!({
                        "config": neutral_cfg,
                        "steps": bad_steps
                    })
                    .to_string(),
                )
                .unwrap();
                assert!(fg_newton_serpworm_v2_run_json(bad_req.as_ptr()).is_null());
            }

            // 3. SerpWorm V2 hetero batch: empty & over-budget rejected, 2 terrains succeed.
            let empty_batch = CString::new(
                serde_json::json!({
                    "configs": [],
                    "steps": 2,
                    "dt": 0.004
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_serpworm_v2_hetero_batch_json(empty_batch.as_ptr()).is_null());
            assert!(!last_err_string().is_empty());

            let over_batch = CString::new(
                serde_json::json!({
                    "configs": vec![neutral_cfg.clone(); MAX_HETERO_BATCH_CONFIGS + 1],
                    "steps": 1,
                    "dt": 0.004
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_serpworm_v2_hetero_batch_json(over_batch.as_ptr()).is_null());

            let sand_cfg = NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::DrySand,
                rope_amp_deg: 25.0,
                yaw_amp_deg: 8.0,
                ..NewtonSerpWormV2Config::default()
            };
            let batch_req = CString::new(
                serde_json::json!({
                    "configs": [neutral_cfg, sand_cfg],
                    "steps": 4,
                    "dt": 0.004
                })
                .to_string(),
            )
            .unwrap();
            let batch_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_serpworm_v2_hetero_batch_json(batch_req.as_ptr()),
            ))
            .unwrap();
            let batch_results: Vec<NewtonV2StepTelemetry> =
                serde_json::from_value(batch_val["results"].clone()).unwrap();
            assert_eq!(batch_results.len(), 2);
            assert!(batch_results[0].is_finite && batch_results[1].is_finite);
            assert_eq!(batch_results[0].n_mpm_particles, 0);
            assert!(batch_results[1].n_mpm_particles > 0);
            assert!(batch_results[0].min_plate_z > -0.05);
            assert!(batch_results[1].min_plate_z > -0.05);

            // 4. Differentiable physics C-ABI: analytical active-set IFT vs central FD on ramp.
            let g = 9.81_f64;
            let slope_rad = 25.0_f64.to_radians();
            let q_slope = Quat::from_axis_angle(Vec3::EX, -slope_rad);
            let normal = q_slope.rotate(Vec3::EZ);
            let downhill = q_slope.rotate(Vec3::EY);
            let half_extents = Vec3::new(0.30, 0.20, 0.10);
            let mass = 2.0_f64;
            let (hx, hy, hz) = (half_extents.x(), half_extents.y(), half_extents.z());

            let mut b_ramp = NewtonModelBuilder::new();
            let w = b_ramp.add_world(Vec3::new(0.0, 0.0, -g));
            let mat = b_ramp.add_material(PipelineMaterial {
                mu_fwd: 0.15,
                mu_lat: 0.25,
                restitution: 0.0,
                ..Default::default()
            });
            let plane = b_ramp.add_body(NewtonBodySpec {
                world_id: w,
                name: "ramp".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                initial_pose: Se3::new(Vec3::ZERO, q_slope),
                is_static: true,
                ..Default::default()
            });
            let slider = b_ramp.add_body(NewtonBodySpec {
                world_id: w,
                name: "slider".to_string(),
                mass,
                i_body: [
                    mass * (hy * hy + hz * hz) / 3.0,
                    mass * (hx * hx + hz * hz) / 3.0,
                    mass * (hx * hx + hy * hy) / 3.0,
                ],
                initial_pose: Se3::new(normal * (hz - 0.0005), q_slope),
                initial_vel: make_vec6(downhill * 0.25 + Vec3::EX * 0.05, Vec3::ZERO),
                ..Default::default()
            });
            b_ramp.add_collider(PipelineCollider {
                body_id: plane,
                world_id: w,
                shape: NpShape::plane(Vec3::EZ, 0.0),
                material_id: mat,
                is_static: true,
                margin: 0.005,
                ..Default::default()
            });
            b_ramp.add_collider(PipelineCollider {
                body_id: slider,
                world_id: w,
                shape: NpShape::box_shape(half_extents),
                material_id: mat,
                margin: 0.005,
                ..Default::default()
            });
            let ramp_model = b_ramp.finalize().expect("valid ramp model");
            let ramp_state = NewtonState::allocate_for(&ramp_model);
            let ramp_ctrl = NewtonControl::zero_for(&ramp_model);
            let kamino_cfg = KaminoConfig {
                substeps: 2,
                max_iters: 300,
                tol_primal: 1e-11,
                tol_dual: 1e-11,
                adaptive_rho: true,
                erp: 0.2,
                cfm: 1e-8,
                use_gyroscopic: true,
                ..Default::default()
            };
            let solver_spec = NewtonSolverSpec {
                cell_size: 0.5,
                kamino: Some(kamino_cfg),
                ..Default::default()
            };
            let ramp_loss = NewtonTrajectoryLoss {
                body_pos_targets: vec![(slider, Vec3::ZERO)],
                body_vel_targets: vec![(slider, Vec3::ZERO)],
                w_body_pos: 1.0,
                w_body_vel: 1.0,
                ..Default::default()
            };
            let ramp_params = vec![
                NewtonDiffParam::MaterialMuFwd { material_id: mat },
                NewtonDiffParam::MaterialMuLat { material_id: mat },
                NewtonDiffParam::BodyMass { body_id: slider },
            ];

            let ift_req = CString::new(
                serde_json::json!({
                    "mode": "ift",
                    "model": ramp_model,
                    "state": ramp_state,
                    "control": ramp_ctrl,
                    "solver_spec": solver_spec,
                    "params": ramp_params,
                    "loss": ramp_loss,
                    "dt": 0.01,
                    "steps": 1
                })
                .to_string(),
            )
            .unwrap();
            let ift_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_diff_grad_json(ift_req.as_ptr()),
            ))
            .unwrap();
            assert_eq!(ift_val["mode"].as_str().unwrap(), "ift");
            let ift_loss = ift_val["loss"].as_f64().unwrap();
            let ift_grads: Vec<f64> = serde_json::from_value(ift_val["grads"].clone()).unwrap();
            assert!(ift_val["active_contacts"].as_u64().unwrap() >= 1);
            assert!(ift_val["active_motors"].is_u64());

            let fd_req = CString::new(
                serde_json::json!({
                    "mode": "fd",
                    "model": ramp_model,
                    "state": ramp_state,
                    "controls": [ramp_ctrl],
                    "solver_spec": solver_spec,
                    "params": ramp_params,
                    "loss": ramp_loss,
                    "dt": 0.01,
                    "steps": 1,
                    "rel_eps": 1e-4
                })
                .to_string(),
            )
            .unwrap();
            let fd_val: serde_json::Value = serde_json::from_str(&take_c_string(
                fg_newton_diff_grad_json(fd_req.as_ptr()),
            ))
            .unwrap();
            assert_eq!(fd_val["mode"].as_str().unwrap(), "fd");
            let fd_loss = fd_val["loss"].as_f64().unwrap();
            let fd_grads: Vec<f64> = serde_json::from_value(fd_val["grads"].clone()).unwrap();
            assert!(fd_val["active_contacts"].is_null());
            assert!(fd_val["active_motors"].is_null());

            assert!(
                (ift_loss - fd_loss).abs() < 1e-10,
                "ramp loss mismatch: ift={ift_loss} vs fd={fd_loss}"
            );
            assert_eq!(ift_grads.len(), ramp_params.len());
            assert_eq!(fd_grads.len(), ramp_params.len());
            for (i, param) in ramp_params.iter().enumerate() {
                if matches!(param, NewtonDiffParam::BodyMass { .. }) && fd_grads[i].abs() <= 1e-6 {
                    // Galileo equivalence: flat sliding under uniform gravity has dL/dm ≈ 0.
                    assert!(
                        (ift_grads[i] - fd_grads[i]).abs() < 1e-6,
                        "ramp BodyMass IFT vs FD mismatch: ift={}, fd={}",
                        ift_grads[i],
                        fd_grads[i]
                    );
                    continue;
                }
                assert!(
                    fd_grads[i].abs() > 1e-6,
                    "ramp gradient unexpectedly near zero for {param:?}: {}",
                    fd_grads[i]
                );
                let rel_err = (ift_grads[i] - fd_grads[i]).abs() / fd_grads[i].abs().max(1e-12);
                assert!(
                    rel_err < 1e-4,
                    "IFT vs FD mismatch for {param:?}: ift={}, fd={}, rel_err={rel_err:e}",
                    ift_grads[i],
                    fd_grads[i]
                );
            }

            // Invalid diff inputs rejected (empty params, unknown mode, IFT with steps > 1).
            let empty_params_req = CString::new(
                serde_json::json!({
                    "mode": "fd",
                    "model": ramp_model,
                    "state": ramp_state,
                    "solver_spec": solver_spec,
                    "params": [],
                    "loss": ramp_loss,
                    "dt": 0.01
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_diff_grad_json(empty_params_req.as_ptr()).is_null());
            let bad_mode_req = CString::new(
                serde_json::json!({
                    "mode": "bogus",
                    "model": ramp_model,
                    "state": ramp_state,
                    "solver_spec": solver_spec,
                    "params": ramp_params,
                    "loss": ramp_loss,
                    "dt": 0.01
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_diff_grad_json(bad_mode_req.as_ptr()).is_null());
            let ift_multistep_req = CString::new(
                serde_json::json!({
                    "mode": "ift",
                    "model": ramp_model,
                    "state": ramp_state,
                    "solver_spec": solver_spec,
                    "params": ramp_params,
                    "loss": ramp_loss,
                    "dt": 0.01,
                    "steps": 2
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_diff_grad_json(ift_multistep_req.as_ptr()).is_null());

            // 5. System identification fit via C-ABI on a driven revolute hinge.
            let mut b_hinge = NewtonModelBuilder::new();
            let wh = b_hinge.add_world(Vec3::new(0.0, 0.0, -g));
            let ground = b_hinge.add_body(NewtonBodySpec {
                world_id: wh,
                name: "ground".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                is_static: true,
                ..Default::default()
            });
            let arm = b_hinge.add_body(NewtonBodySpec {
                world_id: wh,
                name: "arm".to_string(),
                mass: 1.0,
                i_body: [0.05, 0.05, 0.05],
                initial_pose: Se3::new(Vec3::new(0.25, 0.0, 0.0), Quat::IDENTITY),
                ..Default::default()
            });
            let hinge = b_hinge.add_joint(NewtonJointSpec {
                world_id: wh,
                name: "motor_hinge".to_string(),
                kind: NewtonJointKind::Revolute,
                body_a: ground,
                body_b: Some(arm),
                local_anchor_a: Vec3::ZERO,
                local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
                local_axis_a: Vec3::EY,
                local_axis_b: Vec3::EY,
                motor_kp: 30.0,
                motor_kd: 2.0,
                motor_max_force: 50.0,
                ..Default::default()
            });
            let true_hinge_model = b_hinge.finalize().expect("valid hinge model");
            let hinge_state = NewtonState::allocate_for(&true_hinge_model);
            let mut hinge_ctrl = NewtonControl::zero_for(&true_hinge_model);
            hinge_ctrl.joint_target_pos[hinge] = 0.6;
            let target_state = rollout_newton(
                &true_hinge_model,
                &hinge_state,
                std::slice::from_ref(&hinge_ctrl),
                &solver_spec,
                0.02,
                1,
            )
            .expect("true hinge rollout");
            let mut init_hinge_model = true_hinge_model;
            init_hinge_model.joints[hinge].motor_kp = 10.0;
            let sysid_req = CString::new(
                serde_json::json!({
                    "model": init_hinge_model,
                    "state": hinge_state,
                    "controls": [hinge_ctrl],
                    "solver_spec": solver_spec,
                    "params": [NewtonDiffParam::JointMotorKp { joint_id: hinge }],
                    "targets": NewtonTrajectoryLoss {
                        body_pos_targets: vec![(arm, target_state.body_pose[arm].pos)],
                        w_body_pos: 1.0,
                        ..Default::default()
                    },
                    "dt": 0.02,
                    "steps": 1,
                    "config": NewtonSysIdConfig {
                        lr: 0.3,
                        max_iters: 3,
                        fd_eps: 1e-4,
                        param_bounds: vec![(1.0, 100.0)],
                        use_log_space: true,
                        ..NewtonSysIdConfig::default()
                    }
                })
                .to_string(),
            )
            .unwrap();
            let sysid_res: NewtonSysIdResult = serde_json::from_str(&take_c_string(
                fg_newton_sysid_fit_json(sysid_req.as_ptr()),
            ))
            .unwrap();
            assert!(sysid_res.initial_loss > 0.0);
            assert!(sysid_res.final_loss < sysid_res.initial_loss);
            assert_eq!(sysid_res.recovered_params.len(), 1);
            assert!(sysid_res.recovered_params[0] > 10.0);
            assert_eq!(sysid_res.loss_history.len(), sysid_res.iters_run + 1);

            // 6. GPU benchmark bounds rejection (without triggering GPU execution).
            for bad_json in [
                r#"{"n_particles":0}"#,
                r#"{"n_particles":200001}"#,
                r#"{"n_cables":0}"#,
                r#"{"n_cables":4097}"#,
                r#"{"iters":0}"#,
                r#"{"iters":1001}"#,
                "{invalid",
            ] {
                let c_req = CString::new(bad_json).unwrap();
                assert!(
                    fg_newton_gpu_bench_json(c_req.as_ptr()).is_null(),
                    "expected rejection for {bad_json}"
                );
                assert!(!last_err_string().is_empty());
            }
        }
    }

    #[test]
    fn test_newton_v5_abi_wave3_zerocopy_v2_batch_and_vjp() {
        unsafe {
            // 0. Null / bounds guards across Wave 3 entry points.
            assert_eq!(
                fg_newton_world_dims(
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                -1
            );
            assert!(fg_newton_world_body_poses_ptr(ptr::null()).is_null());
            assert!(fg_newton_world_body_vels_ptr(ptr::null()).is_null());
            assert!(fg_newton_world_cable_pos_ptr(ptr::null()).is_null());
            assert!(fg_newton_world_particle_pos_ptr(ptr::null()).is_null());
            assert_eq!(
                fg_newton_world_step_raw(ptr::null_mut(), ptr::null(), 0, ptr::null(), 0, 0.005),
                -1
            );
            assert!(fg_newton_v2_batch_create_json(ptr::null()).is_null());
            assert_eq!(
                fg_newton_v2_batch_dims(
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                -1
            );
            assert_eq!(fg_newton_v2_batch_reset(ptr::null_mut(), ptr::null(), 0), -1);
            assert_eq!(
                fg_newton_v2_batch_step_raw(
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    0.004,
                    0.0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                fg_newton_v2_batch_copy_render_state(
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0
                ),
                -1
            );
            assert_eq!(fg_newton_v2_batch_lidar(ptr::null(), 0, ptr::null_mut(), 0), -1);
            fg_newton_v2_batch_free(ptr::null_mut());
            assert!(fg_newton_kamino_vjp_json(ptr::null()).is_null());
            assert!(fg_newton_gpu_full_step_json(ptr::null()).is_null());
            for bad_gpu_json in [
                r#"{"n_worlds":0}"#,
                r#"{"n_worlds":16385}"#,
                r#"{"n_particles":0}"#,
                r#"{"n_cables":0}"#,
                r#"{"iters":0}"#,
            ] {
                let c_req = CString::new(bad_gpu_json).unwrap();
                assert!(fg_newton_gpu_full_step_json(c_req.as_ptr()).is_null());
                assert!(!last_err_string().is_empty());
            }

            // 1. Zero-copy FgNewtonWorldHandle dims, pointers, and raw stepping.
            let model = build_single_dynamic_body_model();
            let model_json = CString::new(serde_json::to_string(&model).unwrap()).unwrap();
            let handle = fg_newton_world_create_json(model_json.as_ptr(), ptr::null());
            assert!(!handle.is_null(), "{}", last_err_string());

            let (mut n_b, mut n_c, mut n_p) = (0usize, 0usize, 0usize);
            assert_eq!(fg_newton_world_dims(handle, &mut n_b, &mut n_c, &mut n_p), 0);
            assert_eq!((n_b, n_c, n_p), (1, 0, 0));

            let poses_p0 = fg_newton_world_body_poses_ptr(handle);
            let vels_p0 = fg_newton_world_body_vels_ptr(handle);
            assert!(!poses_p0.is_null());
            assert!(!vels_p0.is_null());
            assert!(fg_newton_world_cable_pos_ptr(handle).is_null());
            assert!(fg_newton_world_particle_pos_ptr(handle).is_null());
            let init_z = std::slice::from_raw_parts(poses_p0, 7)[2];

            let wrench = [2.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0];
            for _ in 0..5 {
                assert_eq!(
                    fg_newton_world_step_raw(handle, ptr::null(), 0, wrench.as_ptr(), 1, 0.005),
                    0,
                    "{}",
                    last_err_string()
                );
            }
            let poses_p = fg_newton_world_body_poses_ptr(handle);
            let vels_p = fg_newton_world_body_vels_ptr(handle);
            assert!(!poses_p.is_null() && !vels_p.is_null());
            let pose_slice = std::slice::from_raw_parts(poses_p, 7);
            let vel_slice = std::slice::from_raw_parts(vels_p, 6);
            assert!(pose_slice.iter().all(|v| v.is_finite()));
            assert!(vel_slice.iter().all(|v| v.is_finite()));
            assert!(pose_slice[0] > 0.0, "expected +X displacement under wrench");
            assert!(pose_slice[2] < init_z, "expected gravity drop along -Z");

            let live_state: NewtonState =
                serde_json::from_str(&take_c_string(fg_newton_world_get_state_json(handle)))
                    .unwrap();
            assert_eq!(
                pose_slice[0].to_bits(),
                live_state.body_pose[0].pos.x().to_bits()
            );
            assert_eq!(
                pose_slice[2].to_bits(),
                live_state.body_pose[0].pos.z().to_bits()
            );
            assert_eq!(vel_slice[0].to_bits(), live_state.body_vel[0].0[0].to_bits());
            fg_newton_world_free(handle);

            // 2. Vectorized FgNewtonV2BatchHandle: create, dims, lidar, step_raw, render copy, reset.
            let cfg_floor = NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::RigidFloor,
                rope_amp_deg: 0.0,
                yaw_amp_deg: 0.0,
                ..NewtonSerpWormV2Config::default()
            };
            let cfg_gravel = NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::GravelHeightfield {
                    amplitude_m: 0.008,
                    seed: 42,
                },
                rope_amp_deg: 0.0,
                yaw_amp_deg: 0.0,
                ..NewtonSerpWormV2Config::default()
            };
            let batch_json =
                CString::new(serde_json::to_string(&vec![cfg_floor, cfg_gravel]).unwrap()).unwrap();
            let batch = fg_newton_v2_batch_create_json(batch_json.as_ptr());
            assert!(!batch.is_null(), "{}", last_err_string());

            let (mut n_envs, mut nb0, mut nc0, mut np0) = (0usize, 0usize, 0usize, 0usize);
            assert_eq!(
                fg_newton_v2_batch_dims(batch, 0, &mut n_envs, &mut nb0, &mut nc0, &mut np0),
                0,
                "{}",
                last_err_string()
            );
            assert_eq!(n_envs, 2);
            assert_eq!(nb0, 13);
            assert!(nc0 > 0);
            assert_eq!(np0, 0);
            assert_eq!(
                fg_newton_v2_batch_dims(batch, 2, &mut n_envs, &mut nb0, &mut nc0, &mut np0),
                -1
            );

            let mut tiny_hm = [0.0_f64; 4];
            assert_eq!(
                fg_newton_v2_batch_lidar(batch, 0, tiny_hm.as_mut_ptr(), tiny_hm.len()),
                -1
            );
            let mut hm0 = [0.0_f64; 96];
            let mut hm1 = [0.0_f64; 96];
            assert_eq!(
                fg_newton_v2_batch_lidar(batch, 0, hm0.as_mut_ptr(), hm0.len()),
                0,
                "{}",
                last_err_string()
            );
            assert_eq!(
                fg_newton_v2_batch_lidar(batch, 1, hm1.as_mut_ptr(), hm1.len()),
                0,
                "{}",
                last_err_string()
            );
            assert!(hm0.iter().all(|v| v.is_finite()));
            assert!(hm1.iter().all(|v| v.is_finite()));

            let actions = vec![0.0_f64; 2 * V2_ACT_DIM];
            let mut obs = vec![0.0_f64; 2 * V2_OBS_DIM];
            let mut rew = vec![0.0_f64; 2];
            let mut done = vec![0u8; 2];
            let mut tele = vec![0.0_f64; 2 * V2_TELE_DIM];
            assert_eq!(
                fg_newton_v2_batch_step_raw(
                    batch,
                    actions.as_ptr(),
                    2,
                    0.004,
                    0.1,
                    obs.as_mut_ptr(),
                    rew.as_mut_ptr(),
                    done.as_mut_ptr(),
                    tele.as_mut_ptr(),
                ),
                0,
                "{}",
                last_err_string()
            );
            assert!(obs.iter().all(|v| v.is_finite()));
            assert!(rew.iter().all(|v| v.is_finite()));
            assert!(tele.iter().all(|v| v.is_finite()));
            assert!(tele[0] > 0.0 && tele[V2_TELE_DIM] > 0.0);

            let mut poses_buf = vec![0.0_f64; nb0 * 7];
            let mut cable_buf = vec![0.0_f64; nc0 * 3];
            assert_eq!(
                fg_newton_v2_batch_copy_render_state(
                    batch,
                    0,
                    poses_buf.as_mut_ptr(),
                    poses_buf.len(),
                    cable_buf.as_mut_ptr(),
                    cable_buf.len(),
                    ptr::null_mut(),
                    0,
                ),
                0,
                "{}",
                last_err_string()
            );
            assert!(poses_buf.iter().all(|v| v.is_finite()));
            assert!(cable_buf.iter().all(|v| v.is_finite()));
            let q_norm = (poses_buf[3] * poses_buf[3]
                + poses_buf[4] * poses_buf[4]
                + poses_buf[5] * poses_buf[5]
                + poses_buf[6] * poses_buf[6])
                .sqrt();
            assert!((q_norm - 1.0).abs() < 1e-6);

            let mask = [1u8, 0u8];
            assert_eq!(fg_newton_v2_batch_reset(batch, mask.as_ptr(), 2), 0);
            assert_eq!(fg_newton_v2_batch_reset(batch, ptr::null(), 0), 0);
            fg_newton_v2_batch_free(batch);

            // 3. Reverse-mode Kamino active-set adjoint VJP via C-ABI on a driven hinge.
            let mut b_hinge = NewtonModelBuilder::new();
            let wh = b_hinge.add_world(Vec3::new(0.0, 0.0, -9.81));
            let ground = b_hinge.add_body(NewtonBodySpec {
                world_id: wh,
                name: "ground".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                is_static: true,
                ..Default::default()
            });
            let arm = b_hinge.add_body(NewtonBodySpec {
                world_id: wh,
                name: "arm".to_string(),
                mass: 1.0,
                i_body: [0.05, 0.05, 0.05],
                initial_pose: Se3::new(Vec3::new(0.25, 0.0, 0.0), Quat::IDENTITY),
                ..Default::default()
            });
            let hinge = b_hinge.add_joint(NewtonJointSpec {
                world_id: wh,
                name: "motor_hinge".to_string(),
                kind: NewtonJointKind::Revolute,
                body_a: ground,
                body_b: Some(arm),
                local_anchor_a: Vec3::ZERO,
                local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
                local_axis_a: Vec3::EY,
                local_axis_b: Vec3::EY,
                motor_kp: 25.0,
                motor_kd: 2.0,
                motor_max_force: 50.0,
                ..Default::default()
            });
            let hinge_model = b_hinge.finalize().expect("valid hinge model");
            let hinge_state = NewtonState::allocate_for(&hinge_model);
            let mut hinge_ctrl = NewtonControl::zero_for(&hinge_model);
            hinge_ctrl.joint_target_pos[hinge] = 0.6;
            let kamino_cfg = KaminoConfig {
                substeps: 2,
                max_iters: 200,
                tol_primal: 1e-10,
                tol_dual: 1e-10,
                adaptive_rho: true,
                erp: 0.2,
                cfm: 1e-8,
                use_gyroscopic: true,
                ..Default::default()
            };
            let vjp_req = CString::new(
                serde_json::json!({
                    "model": hinge_model,
                    "init_state": hinge_state,
                    "controls": [hinge_ctrl],
                    "kamino": kamino_cfg,
                    "cell_size": 0.25,
                    "dt": 0.01,
                    "steps": 2,
                    "loss": NewtonTrajectoryLoss {
                        body_pos_targets: vec![(arm, Vec3::new(0.20, 0.0, -0.15))],
                        w_body_pos: 1.0,
                        ..Default::default()
                    },
                    "params": [
                        NewtonDiffParam::JointMotorKp { joint_id: hinge },
                        NewtonDiffParam::BodyMass { body_id: arm },
                    ]
                })
                .to_string(),
            )
            .unwrap();
            let vjp_res: NewtonKaminoVjpResult = serde_json::from_str(&take_c_string(
                fg_newton_kamino_vjp_json(vjp_req.as_ptr()),
            ))
            .unwrap();
            assert!(vjp_res.loss.is_finite() && vjp_res.loss > 0.0);
            assert_eq!(vjp_res.d_params.len(), 2);
            assert!(vjp_res.d_params.iter().all(|v| v.is_finite()));
            assert_eq!(vjp_res.d_joint_target_pos.len(), 2);
            assert!(vjp_res
                .d_joint_target_pos
                .iter()
                .all(|row| row.len() == 1 && row.iter().all(|v| v.is_finite())));
            assert_eq!(vjp_res.d_body_wrench_ext.len(), 2);
            assert!(vjp_res
                .d_body_wrench_ext
                .iter()
                .all(|row| row.len() == 2 && row.iter().all(|w| w.0.iter().all(|v| v.is_finite()))));
            assert_eq!(vjp_res.d_init_vel.len(), 2);
            assert!(vjp_res
                .d_init_vel
                .iter()
                .all(|v| v.0.iter().all(|x| x.is_finite())));
            assert!(
                vjp_res.d_params[0].abs() > 1e-8 || vjp_res.d_joint_target_pos[0][0].abs() > 1e-8,
                "expected nonzero adjoint sensitivity"
            );
        }
    }

    #[test]
    fn test_newton_v5_abi_wave4_series_sysid_and_gpu_v4() {
        unsafe {
            // 0. Null-pointer checks for both Wave 4 exports.
            assert!(fg_newton_sysid_series_fit_json(ptr::null()).is_null());
            assert!(!last_err_string().is_empty());
            assert!(fg_newton_gpu_v4_bench_json(ptr::null()).is_null());
            assert!(!last_err_string().is_empty());

            // 1. Build sliding-box fixture to recover MaterialMuFwd across 3 checkpoints.
            let g = 9.81_f64;
            let mu_true = 0.35_f64;
            let mu_init = 0.15_f64;
            let half_extents = Vec3::new(0.15, 0.15, 0.10);
            let (hx, hy, hz) = (half_extents.x(), half_extents.y(), half_extents.z());
            let box_i = [
                (hy * hy + hz * hz) / 3.0,
                (hx * hx + hz * hz) / 3.0,
                (hx * hx + hy * hy) / 3.0,
            ];

            let build_model = |mu_fwd: f64| -> NewtonModel {
                let mut b = NewtonModelBuilder::new();
                let w = b.add_world(Vec3::new(0.0, 0.0, -g));
                let mat = b.add_material(PipelineMaterial {
                    mu_fwd,
                    mu_lat: mu_true,
                    restitution: 0.0,
                    ..Default::default()
                });
                let ground = b.add_body(NewtonBodySpec {
                    world_id: w,
                    name: "ground".to_string(),
                    mass: 0.0,
                    i_body: [0.0; 3],
                    is_static: true,
                    ..Default::default()
                });
                let slider = b.add_body(NewtonBodySpec {
                    world_id: w,
                    name: "slider".to_string(),
                    mass: 1.0,
                    i_body: box_i,
                    // Slide along +EY so Kamino's default t1 = EX x EZ = -EY engages mu_fwd directly.
                    initial_pose: Se3::new(Vec3::new(0.0, 0.0, hz - 0.0005), Quat::IDENTITY),
                    initial_vel: make_vec6(Vec3::new(0.0, 1.5, 0.0), Vec3::ZERO),
                    ..Default::default()
                });
                b.add_collider(PipelineCollider {
                    body_id: ground,
                    world_id: w,
                    shape: NpShape::plane(Vec3::EZ, 0.0),
                    material_id: mat,
                    is_static: true,
                    margin: 0.005,
                    ..Default::default()
                });
                b.add_collider(PipelineCollider {
                    body_id: slider,
                    world_id: w,
                    shape: NpShape::box_shape(half_extents),
                    material_id: mat,
                    margin: 0.005,
                    ..Default::default()
                });
                b.finalize().expect("valid Wave 4 series SysId model")
            };

            let kamino_cfg = KaminoConfig {
                substeps: 2,
                max_iters: 200,
                tol_primal: 1e-10,
                tol_dual: 1e-10,
                adaptive_rho: true,
                erp: 0.2,
                cfm: 1e-8,
                use_gyroscopic: true,
                ..Default::default()
            };
            let solver_spec = NewtonSolverSpec {
                cell_size: 0.5,
                kamino: Some(kamino_cfg),
                ..Default::default()
            };
            let dt = 0.01_f64;
            let checkpoint_steps = [5usize, 10, 15];
            let slider_id = 1usize;

            let true_model = build_model(mu_true);
            let init_state = NewtonState::allocate_for(&true_model);
            let ctrl = NewtonControl::zero_for(&true_model);
            let mut coupled = solver_spec
                .build_coupled_solver(&true_model)
                .expect("build solver");
            let mut s0 = init_state.clone();
            let mut s1 = init_state.clone();
            let mut checkpoints = Vec::with_capacity(checkpoint_steps.len());
            for step in 1..=15 {
                coupled
                    .step_coupled(&true_model, &mut s0, &mut s1, &ctrl, dt)
                    .expect("true step");
                if checkpoint_steps.contains(&step) {
                    let (v_slider, _) = vec6_lin_ang(s0.body_vel[slider_id]);
                    checkpoints.push((
                        step,
                        NewtonTrajectoryLoss {
                            body_pos_targets: vec![(slider_id, s0.body_pose[slider_id].pos)],
                            body_vel_targets: vec![(slider_id, v_slider)],
                            w_body_pos: 100.0,
                            w_body_vel: 10.0,
                            ..Default::default()
                        },
                    ));
                }
            }

            let base_model = build_model(mu_init);
            let params = vec![NewtonDiffParam::MaterialMuFwd { material_id: 0 }];
            let fit_cfg = NewtonSysIdConfig {
                lr: 0.15,
                max_iters: 50,
                fd_eps: 1e-4,
                param_bounds: vec![(0.01, 2.0)],
                use_log_space: true,
                tol_loss: 1e-12,
                ..Default::default()
            };

            // 2. Empty-checkpoints, empty-params, invalid-dt, and over-budget step checks.
            let empty_ckpt_req = CString::new(
                serde_json::json!({
                    "model": base_model,
                    "state": init_state,
                    "solver_spec": solver_spec,
                    "params": params,
                    "checkpoints": [],
                    "dt": dt,
                    "config": fit_cfg
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_sysid_series_fit_json(empty_ckpt_req.as_ptr()).is_null());
            assert!(!last_err_string().is_empty());

            let empty_params_req = CString::new(
                serde_json::json!({
                    "model": base_model,
                    "state": init_state,
                    "solver_spec": solver_spec,
                    "params": [],
                    "checkpoints": checkpoints,
                    "dt": dt,
                    "config": fit_cfg
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_sysid_series_fit_json(empty_params_req.as_ptr()).is_null());

            let over_step_req = CString::new(
                serde_json::json!({
                    "model": base_model,
                    "state": init_state,
                    "solver_spec": solver_spec,
                    "params": params,
                    "checkpoints": [(MAX_NEWTON_FFI_STEPS + 1, NewtonTrajectoryLoss::default())],
                    "dt": dt,
                    "config": fit_cfg
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_sysid_series_fit_json(over_step_req.as_ptr()).is_null());

            let bad_dt_req = CString::new(
                serde_json::json!({
                    "model": base_model,
                    "state": init_state,
                    "solver_spec": solver_spec,
                    "params": params,
                    "checkpoints": checkpoints,
                    "dt": 0.0,
                    "config": fit_cfg
                })
                .to_string(),
            )
            .unwrap();
            assert!(fg_newton_sysid_series_fit_json(bad_dt_req.as_ptr()).is_null());

            for bad_gpu_json in [
                r#"{"n_particles":0}"#,
                r#"{"n_particles":200001}"#,
                r#"{"n_cables":0}"#,
                r#"{"n_cables":4097}"#,
                r#"{"iters":0}"#,
                r#"{"iters":1001}"#,
                "{invalid",
            ] {
                let c_req = CString::new(bad_gpu_json).unwrap();
                assert!(
                    fg_newton_gpu_v4_bench_json(c_req.as_ptr()).is_null(),
                    "expected rejection for {bad_gpu_json}"
                );
                assert!(!last_err_string().is_empty());
            }

            // 3. Multi-timestamp SysId recovery via C-ABI.
            let series_req = CString::new(
                serde_json::json!({
                    "model": base_model,
                    "state": init_state,
                    "controls": [ctrl],
                    "solver_spec": solver_spec,
                    "params": params,
                    "checkpoints": checkpoints,
                    "dt": dt,
                    "config": fit_cfg
                })
                .to_string(),
            )
            .unwrap();
            let series_res: NewtonSysIdResult = serde_json::from_str(&take_c_string(
                fg_newton_sysid_series_fit_json(series_req.as_ptr()),
            ))
            .unwrap();
            assert!(series_res.initial_loss > 0.0);
            assert!(
                series_res.final_loss < 0.01 * series_res.initial_loss,
                "expected >99% loss drop: init={}, final={}",
                series_res.initial_loss,
                series_res.final_loss
            );
            assert_eq!(series_res.recovered_params.len(), 1);
            assert_eq!(series_res.loss_history.len(), series_res.iters_run + 1);
            let mu_rec = series_res.recovered_params[0];
            let rel_err = (mu_rec - mu_true).abs() / mu_true;
            assert!(
                rel_err < 0.02,
                "recovered mu_fwd={mu_rec:.6} vs true={mu_true:.6}, rel_err={:.3}%",
                rel_err * 100.0
            );

            // 4. Wave 4 GPU v4 benchmark via C-ABI.
            let gpu_req = CString::new(
                serde_json::json!({
                    "n_particles": 256,
                    "n_cables": 8,
                    "iters": 10,
                    "fp64": true
                })
                .to_string(),
            )
            .unwrap();
            let report: NewtonGpuV4Report = serde_json::from_str(&take_c_string(
                fg_newton_gpu_v4_bench_json(gpu_req.as_ptr()),
            ))
            .unwrap();
            assert!(report.sparse_mpm_ok, "sparse_mpm_ok failed: {report:?}");
            assert!(report.vram_loop_ok, "vram_loop_ok failed: {report:?}");
            assert_eq!(report.host_bytes_per_step, 0);
            assert!(report.all_ok, "all_ok failed: {report:?}");
        }
    }

    #[test]
    fn test_newton_v5_wave5_ffi_hardening() {
        unsafe {
            // 1. DoS caps on worlds, substeps, solver iters, materials, params, checkpoints.
            for bad_collide in [
                r#"{"n_worlds":0}"#,
                r#"{"n_worlds":16385}"#,
                r#"{"n_worlds":1,"materials":[{"mu_fwd":-0.1}]}"#,
                r#"{"n_worlds":1,"materials":[{"restitution":1.5}]}"#,
                r#"{"n_worlds":1,"body_poses":[{"pos":[0,0,0],"rot":[0,0,0,1]}],"colliders":[{"world_id":0,"body_id":0,"shape":{"Sphere":{"radius":0.1}},"friction_axis_local":[0,0,0]}]}"#,
            ] {
                let c_req = CString::new(bad_collide).unwrap();
                assert!(
                    fg_newton_pipeline_collide_json(c_req.as_ptr()).is_null(),
                    "expected rejection for {bad_collide}"
                );
            }
            assert!(fg_newton_sysid_series_fit_json(
                CString::new(r#"{"dt":0.01,"params":[],"checkpoints":[],"model":{},"state":{}}"#)
                    .unwrap()
                    .as_ptr()
            )
            .is_null());

            // 2. Stable zero-copy view pointers across odd-solver world steps + empty raw rejection.
            let mut b = NewtonModelBuilder::new();
            let w = b.add_world(Vec3::new(0.0, 0.0, -9.81));
            let base = b.add_body(NewtonBodySpec {
                world_id: w,
                name: "base".to_string(),
                mass: 0.0,
                i_body: [0.0; 3],
                is_static: true,
                ..Default::default()
            });
            let link = b.add_body(NewtonBodySpec {
                world_id: w,
                name: "link".to_string(),
                mass: 1.0,
                i_body: [0.05, 0.05, 0.05],
                initial_pose: Se3::new(Vec3::new(0.25, 0.0, 0.5), Quat::IDENTITY),
                ..Default::default()
            });
            let _j = b.add_joint(NewtonJointSpec {
                world_id: w,
                name: "hinge".to_string(),
                kind: NewtonJointKind::Revolute,
                body_a: base,
                body_b: Some(link),
                local_anchor_a: Vec3::new(0.0, 0.0, 0.5),
                local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
                local_axis_a: Vec3::EY,
                local_axis_b: Vec3::EY,
                motor_kp: 20.0,
                motor_kd: 1.0,
                motor_max_force: 20.0,
                ..Default::default()
            });
            let model = b.finalize().expect("valid model");
            let model_c = CString::new(serde_json::to_string(&model).unwrap()).unwrap();
            let cfg_c = CString::new(r#"{"cell_size":0.25,"kamino":{"substeps":1,"max_iters":50}}"#)
                .unwrap();
            let handle = fg_newton_world_create_json(model_c.as_ptr(), cfg_c.as_ptr());
            assert!(!handle.is_null(), "{}", last_err_string());
            let pose_ptr_0 = fg_newton_world_body_poses_ptr(handle);
            let vel_ptr_0 = fg_newton_world_body_vels_ptr(handle);
            assert!(!pose_ptr_0.is_null() && !vel_ptr_0.is_null());

            // Non-null pointer with n_joints=0 must be rejected when model has 1 joint.
            let dummy = 0.0_f64;
            assert_eq!(
                fg_newton_world_step_raw(handle, &dummy, 0, ptr::null(), 0, 0.005),
                -1
            );
            assert_eq!(
                fg_newton_world_step_raw(handle, ptr::null(), 1, ptr::null(), 0, 0.005),
                -1
            );

            // Odd solver steps must preserve state_0 buffer addresses.
            for _ in 0..3 {
                let jt = [0.2_f64];
                assert_eq!(
                    fg_newton_world_step_raw(handle, jt.as_ptr(), 1, ptr::null(), 0, 0.005),
                    0,
                    "{}",
                    last_err_string()
                );
                assert_eq!(fg_newton_world_body_poses_ptr(handle), pose_ptr_0);
                assert_eq!(fg_newton_world_body_vels_ptr(handle), vel_ptr_0);
            }
            let step_json = take_c_string(fg_newton_world_step(handle, ptr::null(), 0.005));
            assert!(!step_json.is_empty());
            assert_eq!(fg_newton_world_body_poses_ptr(handle), pose_ptr_0);
            assert_eq!(fg_newton_world_body_vels_ptr(handle), vel_ptr_0);
            fg_newton_world_free(handle);

            // 3. fg_newton_v2_batch_obs_raw, copy_render_state length validation, lidar zero-fill.
            let cfgs = vec![NewtonSerpWormV2Config {
                terrain: NewtonV2TerrainPreset::RigidFloor,
                enable_mpm_bed: false,
                ..NewtonSerpWormV2Config::default()
            }];
            let cfgs_c = CString::new(serde_json::to_string(&cfgs).unwrap()).unwrap();
            let batch = fg_newton_v2_batch_create_json(cfgs_c.as_ptr());
            assert!(!batch.is_null(), "{}", last_err_string());
            let mut nb = 0usize;
            let mut nc = 0usize;
            assert_eq!(
                fg_newton_v2_batch_dims(batch, 0, ptr::null_mut(), &mut nb, &mut nc, ptr::null_mut()),
                0
            );
            let mut obs = vec![0.0_f64; V2_OBS_DIM];
            assert_eq!(
                fg_newton_v2_batch_obs_raw(batch, 1, 0.25, obs.as_mut_ptr(), V2_OBS_DIM - 1),
                -1
            );
            assert_eq!(
                fg_newton_v2_batch_obs_raw(batch, 1, 0.25, obs.as_mut_ptr(), V2_OBS_DIM),
                0,
                "{}",
                last_err_string()
            );
            assert!(obs.iter().all(|v| v.is_finite()));
            assert!(obs.iter().any(|&v| v.abs() > 1e-6));

            let mut short_poses = vec![0.0_f64; nb * 7 - 1];
            assert_eq!(
                fg_newton_v2_batch_copy_render_state(
                    batch,
                    0,
                    short_poses.as_mut_ptr(),
                    short_poses.len(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                ),
                -1
            );
            assert_eq!(
                fg_newton_v2_batch_copy_render_state(
                    batch,
                    0,
                    ptr::null_mut(),
                    1,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                ),
                -1
            );

            let mut lidar_buf = vec![99.0_f64; 104];
            assert_eq!(
                fg_newton_v2_batch_lidar(batch, 0, lidar_buf.as_mut_ptr(), lidar_buf.len()),
                0,
                "{}",
                last_err_string()
            );
            assert!(lidar_buf[96..].iter().all(|&v| v == 0.0));
            fg_newton_v2_batch_free(batch);
        }
    }
}
